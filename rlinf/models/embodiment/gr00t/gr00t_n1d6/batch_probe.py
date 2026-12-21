# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import NamedTuple

import torch
from transformers.feature_extraction_utils import BatchFeature


class BatchProbeTransition(NamedTuple):
    """Sample zero from the actual batched denoising forward."""

    idx: int
    x_t: torch.Tensor
    state: torch.Tensor
    v_t: torch.Tensor


def slice_eagle_input(inputs: BatchFeature) -> BatchFeature:
    """Select sample zero, preserving text padding and Eagle's media layout."""
    batch_size = inputs.input_ids.shape[0]
    sample = {
        "input_ids": inputs.input_ids[:1].contiguous(),
        "attention_mask": inputs.attention_mask[:1].contiguous(),
    }
    # Match the fixed media count per sample assumed by the PPO replay packing.
    for key, flat_ndim in (("pixel_values", 4), ("image_sizes", 2)):
        if key not in inputs:
            continue
        media = inputs[key]
        if isinstance(media, torch.Tensor) and media.ndim == flat_ndim + 1:
            assert media.shape[0] == batch_size, f"Unexpected {key} batch size"
            sample[key] = media[:1].contiguous()
        else:
            assert len(media) > 0 and len(media) % batch_size == 0, (
                f"Expected a fixed number of {key} entries per sample"
            )
            selected = media[: len(media) // batch_size]
            sample[key] = (
                selected.contiguous() if isinstance(selected, torch.Tensor) else selected
            )
    return BatchFeature(data=sample)


def replace_eagle_neighbors(inputs: BatchFeature) -> BatchFeature:
    """Perturb only neighbor pixels, leaving the original B=4 batch untouched."""
    batch_size = inputs.input_ids.shape[0]
    assert batch_size == 4, "Eagle neighbor probe requires exactly four samples"
    pixels = inputs.pixel_values
    if isinstance(pixels, torch.Tensor) and pixels.ndim == 5:
        assert pixels.shape[0] == batch_size, "Unexpected Eagle pixel batch size"
        first = 1
    else:
        assert len(pixels) > 0 and len(pixels) % batch_size == 0, (
            "Expected a fixed number of Eagle pixel entries per sample"
        )
        first = len(pixels) // batch_size

    def perturb(value: torch.Tensor) -> torch.Tensor:
        # A deterministic stress input: every finite pixel changes, even zero.
        result = value.neg()
        return result.masked_fill_(result == 0, 1)

    if isinstance(pixels, torch.Tensor):
        replacement = pixels.clone()
        replacement[first:] = perturb(pixels[first:])
    else:
        entries = list(pixels[:first])
        entries.extend(perturb(image) for image in pixels[first:])
        replacement = tuple(entries) if isinstance(pixels, tuple) else entries
    return BatchFeature(data={**inputs, "pixel_values": replacement})


def compare_batch_sample(
    raw: torch.Tensor,
    processed: BatchFeature,
    transition: BatchProbeTransition,
    single_raw: torch.Tensor,
    single_processed: BatchFeature,
    single_state: torch.Tensor,
    single_v_t: torch.Tensor,
) -> dict[str, float]:
    """Compare all valid feature elements and report mask mismatches separately."""
    mask = processed.backbone_attention_mask[:1].bool()
    single_mask = single_processed.backbone_attention_mask.bool()
    mask_diff = (mask != single_mask).sum().item()
    metrics = {
        "batch_size": float(processed.backbone_features.shape[0]),
        "denoise_idx": float(transition.idx),
        "attention_mask_mismatch_count": float(mask_diff),
        "image_mask_mismatch_count": float(
            (processed.image_mask[:1] != single_processed.image_mask).sum().item()
        ),
        "valid_tokens": float(mask.sum().item()),
    }
    pairs = {
        "state": (transition.state, single_state),
        "v_t": (transition.v_t, single_v_t),
    }
    if not mask_diff:
        pairs.update(
            raw_backbone=(raw[mask], single_raw[mask]),
            backbone=(
                processed.backbone_features[:1][mask],
                single_processed.backbone_features[mask],
            ),
        )
    for name, (full, single) in pairs.items():
        assert full.shape == single.shape, f"Shape mismatch for {name} probe"
        delta = (full.float() - single.float()).abs()
        finite = delta[torch.isfinite(delta)]
        metrics[f"{name}_finite_count"] = float(finite.numel())
        metrics[f"{name}_nonfinite_count"] = float(delta.numel() - finite.numel())
        if finite.numel():
            stats = torch.stack((finite.mean(), finite.max())).tolist()
            metrics[f"{name}_abs_mean"], metrics[f"{name}_abs_max"] = stats
    return metrics
