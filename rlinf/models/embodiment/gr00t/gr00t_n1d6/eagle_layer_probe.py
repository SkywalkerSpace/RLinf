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

from contextlib import ExitStack

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


class EagleLayerProbe:
    """Compare sample zero in two Eagle3 SigLIP2/Qwen forwards without altering them."""

    def __init__(self, comparison: str = "single") -> None:
        self.metrics: dict[str, float] = {}
        self._batch: dict[str, torch.Tensor] = {}
        self._comparison = comparison

    def for_neighbors(self) -> "EagleLayerProbe":
        """Reuse the original batch reference without duplicating CPU snapshots."""
        probe = EagleLayerProbe(comparison="neighbor")
        probe._batch = self._batch.copy()
        probe.metrics = self.metrics.copy()
        return probe

    def _record(
        self,
        stage: str,
        value: torch.Tensor,
        capture: bool,
        token_positions: torch.Tensor | None = None,
        image_tokens: torch.Tensor | None = None,
    ) -> None:
        if capture:
            # Retain only this sample, on the host, not the full CUDA activation.
            self._batch[stage] = value.detach().to("cpu", copy=True)
            return

        reference = self._batch.pop(stage, None)
        prefix = f"eagle/{stage}"
        if reference is None or reference.shape != value.shape:
            self.metrics[f"{prefix}/shape_mismatch"] = 1.0
            return
        if not value.numel():
            return

        width = value.shape[-1]
        reference = reference.to(value.device).float().flatten()
        value = value.float().flatten()
        delta = (reference - value).abs()
        finite = delta.isfinite()
        count = finite.sum()
        safe = torch.where(finite, delta, -torch.inf)
        peak, flat_idx = safe.max(dim=0)
        total = delta.masked_fill(~finite, 0).sum()
        # One device sync per stage. Host-side peak coordinates aren't needed
        # until the comparison has produced the statistics.
        stats = [count, total / count.clamp_min(1), peak]
        if token_positions is not None and image_tokens is not None:
            token_idx = flat_idx // width
            stats.extend(
                (
                    token_positions[token_idx],
                    flat_idx % width,
                    image_tokens[token_idx],
                    reference[flat_idx],
                    value[flat_idx],
                )
            )
        good, mean, maximum, *position = torch.stack(stats).tolist()
        self.metrics[f"{prefix}/nonfinite_count"] = value.numel() - good
        if good:
            self.metrics[f"{prefix}/abs_mean"] = mean
            self.metrics[f"{prefix}/abs_max"] = maximum
        if good and maximum > 0 and position:
            names = (
                "peak_token",
                "peak_channel",
                "peak_is_image",
                "peak_batch",
                f"peak_{self._comparison}",
            )
            for key, val in zip(names, position, strict=True):
                self.metrics[f"{prefix}/{key}"] = val

    def forward(
        self, backbone: nn.Module, inputs: BatchFeature, *, capture: bool
    ) -> BatchFeature:
        """Run the regular backbone with temporary, read-only forward hooks."""
        eagle = getattr(backbone, "model", None)
        vision = getattr(getattr(eagle, "vision_model", None), "vision_model", None)
        vision_layers = getattr(getattr(vision, "encoder", None), "layers", None)
        lm = getattr(eagle, "language_model", None)
        lm_layers = getattr(getattr(lm, "model", None), "layers", None)
        projector = getattr(eagle, "mlp1", None)
        image_id = getattr(eagle, "image_token_index", None)
        embeddings = getattr(vision, "embeddings", None)
        ratio = getattr(eagle, "downsample_ratio", None)
        if any(
            x is None
            for x in (embeddings, vision_layers, lm_layers, projector, image_id, ratio)
        ):
            self.metrics["eagle/supported"] = 0.0
            return backbone(inputs)
        self.metrics["eagle/supported"] = 1.0
        for name, module in (("vision", vision), ("text", lm)):
            config = getattr(module, "config", None)
            backend = getattr(config, "_attn_implementation", None)
            for impl in ("eager", "sdpa", "flash_attention_2"):
                self.metrics[f"eagle/{name}/backend_{impl}"] = float(backend == impl)

        valid = inputs.attention_mask[0].bool()
        positions = valid.nonzero().flatten()
        image_mask = inputs.input_ids == image_id
        image_flags = image_mask[0, positions]
        token_counts = image_mask.sum(dim=1)
        project_rows = int(token_counts[0].item())
        total_project_rows = int(token_counts.sum().item())
        batch_size = inputs.input_ids.shape[0]
        side = "batch" if capture else self._comparison
        vision_rows = 0
        mismatched_samples = 0
        patches = None

        def on_patch_embedding(_module, args, output):
            nonlocal patches
            patches = (args[0], output)

        def packed(stage, value, rows):
            # SigLIP2 packs the sorted windows of all images on one token axis;
            # reconstructed vision/projector outputs also use packed image order.
            self._record(stage, value.flatten(0, -2)[:rows], capture)

        def on_embeddings(_module, _args, output):
            nonlocal vision_rows, mismatched_samples, patches
            tokens, _, spatial_shapes, _ = output
            images, remainder = divmod(spatial_shapes.shape[0], batch_size)
            assert remainder == 0, "Uneven Eagle image counts"
            vision_rows = int(spatial_shapes[:images].prod(dim=1).sum().item())
            projected = (spatial_shapes * ratio).to(torch.int64).prod(dim=1)
            per_sample = projected.reshape(batch_size, images).sum(dim=1)
            mismatched_samples = int(
                (per_sample != token_counts.to(per_sample.device)).sum().item()
            )
            self.metrics[f"eagle/projector/{side}_mismatched_samples"] = float(
                mismatched_samples
            )
            if patches is not None:
                packed("vision/patch_input", patches[0], vision_rows)
                packed("vision/patch_embedding", patches[1], vision_rows)
                patches = None
            packed("vision/embeddings", tokens, vision_rows)

        def on_vision_layer(stage):
            def hook(_module, _args, output):
                value = output[0] if isinstance(output, tuple) else output
                packed(stage, value, vision_rows)

            return hook

        def on_vision_output(_module, _args, output):
            packed("vision/output", output.last_hidden_state, vision_rows)

        def on_projector(_module, args, output):
            actual = output.numel() // output.shape[-1]
            self.metrics[f"eagle/projector/{side}_token_delta"] = float(
                actual - total_project_rows
            )
            if actual == total_project_rows and not mismatched_samples:
                packed("projector/input", args[0], project_rows)
                packed("projector/output", output, project_rows)
            elif not capture:
                self._batch.pop("projector/input", None)
                self._batch.pop("projector/output", None)

        def text(stage, value):
            features = value[0, positions]
            self._record(stage, features, capture, positions, image_flags)

        def on_text_layer(stage):
            def hook(_module, _args, output):
                text(stage, output[0] if isinstance(output, tuple) else output)

            return hook

        def on_lm(_module, _args, output):
            text("text/input", output.hidden_states[0])
            text("text/output", output.hidden_states[-1])

        with ExitStack() as stack:
            def add(module, hook):
                stack.callback(module.register_forward_hook(hook).remove)

            patch_embedding = getattr(embeddings, "patch_embedding", None)
            if patch_embedding is not None:
                add(patch_embedding, on_patch_embedding)
            add(embeddings, on_embeddings)
            for idx, layer in enumerate(vision_layers):
                add(layer, on_vision_layer(f"vision/layer_{idx:02d}"))
            add(vision, on_vision_output)
            add(projector, on_projector)
            for idx, layer in enumerate(lm_layers):
                add(layer, on_text_layer(f"text/layer_{idx:02d}"))
            add(lm, on_lm)
            return backbone(inputs)
