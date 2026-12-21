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

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from rlinf.models.embodiment.gr00t.gr00t_n1d6.eagle_layer_probe import EagleLayerProbe


class _Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Identity()

    def forward(self, pixels):
        patches = self.patch_embedding(pixels.flatten(0, 1))
        shapes = torch.full((len(pixels), 2), 2)
        return patches.unsqueeze(0), None, shapes, None


class _ShiftPacked(nn.Module):
    def forward(self, hidden):
        return (hidden + (hidden.shape[1] > 4),)


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = _Embeddings()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Identity(), _ShiftPacked()])

    def forward(self, pixels):
        hidden, *_ = self.embeddings(pixels)
        hidden = self.encoder.layers[0](hidden)
        (hidden,) = self.encoder.layers[1](hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Identity(), nn.Identity()])

    def forward(self, merged):
        hidden = merged
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(hidden_states=(merged, hidden * 2))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.image_token_index = 9
        self.model.downsample_ratio = 0.5
        self.model.vision_model = nn.Module()
        self.model.vision_model.vision_model = _Vision()
        self.model.mlp1 = nn.Identity()
        self.model.language_model = _LM()

    def forward(self, inputs):
        eagle = self.model
        vision = eagle.vision_model.vision_model(inputs.pixel_values)
        projected = eagle.mlp1(vision.last_hidden_state[:, ::4]).flatten(0, 1)
        img = inputs.input_ids == eagle.image_token_index
        merged = inputs.input_ids.unsqueeze(-1).expand(-1, -1, 2).float().clone()
        merged[img] = projected.to(merged.dtype)
        text = eagle.language_model(merged)
        return BatchFeature(data={"backbone_features": text.hidden_states[-1]})


class EagleLayerProbeTest(unittest.TestCase):
    def test_matches_packed_prefix_and_reports_first_difference(self):
        backbone = _Backbone()
        pixels = torch.arange(16).reshape(2, 4, 2)
        ids = torch.tensor([[0, 9, 3], [0, 9, 4]])
        batch = BatchFeature(
            data={"input_ids": ids, "attention_mask": ids != 0, "pixel_values": pixels}
        )
        single = BatchFeature(
            data={
                "input_ids": ids[:1],
                "attention_mask": ids[:1] != 0,
                "pixel_values": pixels[:1],
            }
        )
        probe = EagleLayerProbe()
        full_output = probe.forward(backbone, batch, capture=True)
        single_output = probe.forward(backbone, single, capture=False)
        torch.testing.assert_close(
            full_output.backbone_features, backbone(batch).backbone_features
        )
        torch.testing.assert_close(
            single_output.backbone_features, backbone(single).backbone_features
        )
        stats = probe.metrics
        for stage in ("patch_input", "patch_embedding", "embeddings", "layer_00"):
            self.assertEqual(stats[f"eagle/vision/{stage}/abs_max"], 0)
        self.assertEqual(stats["eagle/vision/layer_01/abs_max"], 1)
        self.assertEqual(stats["eagle/projector/output/abs_max"], 1)
        self.assertEqual(stats["eagle/projector/batch_mismatched_samples"], 0)
        self.assertEqual(stats["eagle/text/input/peak_token"], 1)
        self.assertEqual(stats["eagle/text/input/peak_is_image"], 1)
        self.assertEqual(stats["eagle/text/input/peak_batch"], 1)
        self.assertEqual(stats["eagle/text/input/peak_single"], 0)
        self.assertEqual(stats["eagle/text/output/abs_max"], 2)
        self.assertFalse(probe._batch)
        self.assertTrue(all(not module._forward_hooks for module in backbone.modules()))

    def test_projector_checks_per_sample_even_when_total_matches(self):
        backbone = _Backbone()
        pixels = torch.arange(16).reshape(2, 4, 2)
        ids = torch.tensor([[0, 0, 3], [9, 9, 4]])
        inputs = BatchFeature(
            data={"input_ids": ids, "attention_mask": ids != 0, "pixel_values": pixels}
        )
        probe = EagleLayerProbe()
        probe.forward(backbone, inputs, capture=True)
        self.assertEqual(probe.metrics["eagle/projector/batch_token_delta"], 0)
        self.assertEqual(probe.metrics["eagle/projector/batch_mismatched_samples"], 2)
        self.assertNotIn("projector/output", probe._batch)

    def test_hooks_are_removed_when_backbone_raises(self):
        backbone = _Backbone()
        ids = torch.tensor([[0, 9, 3]])
        inputs = BatchFeature(data={"input_ids": ids, "attention_mask": ids != 0})
        with self.assertRaises(AttributeError):
            EagleLayerProbe().forward(backbone, inputs, capture=True)
        self.assertTrue(all(not module._forward_hooks for module in backbone.modules()))
