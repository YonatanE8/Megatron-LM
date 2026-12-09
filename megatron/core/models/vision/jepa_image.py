# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Flexible-grid image encoder and last-two-layer CLS probe for JEPA."""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.models.jepa.multiview import Encoding
from megatron.core.models.jepa.packing import run_block
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.models.vision.vit_model import PatchEmbedding
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.transformer_block import TransformerBlock


class JepaImageEncoder(JepaModule):
    """Bidirectional Core blocks, separate CLS and interpolated image patch positions."""

    def __init__(
        self,
        config,
        layer_spec,
        *,
        patch_size,
        base_grid,
        pg_collection,
        batch_by_shape=False,
        fp32_embedding=False,
    ):
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        if (
            type(patch_size) is not int
            or patch_size < 1
            or len(base_grid) != 2
            or any(type(x) is not int or x < 1 for x in base_grid)
        ):
            raise ValueError("image patch size and grid must be positive integers")
        self.pg_collection = pg_collection
        self.batch_by_shape = batch_by_shape
        self.patch_size = patch_size
        width = config.hidden_size
        self.patch = PatchEmbedding(3, width, patch_size, bias=True)
        self.patch_position = nn.Parameter(torch.empty(1, width, *base_grid))
        self.class_token = nn.Parameter(torch.empty(1, 1, width))
        self.class_position = nn.Parameter(torch.empty(1, 1, width))
        for tensor in (self.patch_position, self.class_token, self.class_position):
            nn.init.trunc_normal_(tensor, std=0.02)
        if fp32_embedding:
            for tensor in (
                *self.patch.parameters(),
                self.patch_position,
                self.class_token,
                self.class_position,
            ):
                mark_keep_in_fp32(tensor)
        self.block = TransformerBlock(config, layer_spec, pg_collection=pg_collection)

    def embed(self, images):
        """Patchify and add positions on the actual crop grid."""
        if (
            images.ndim != 4
            or images.size(1) != 3
            or any(dim < self.patch_size or dim % self.patch_size for dim in images.shape[-2:])
        ):
            raise ValueError("RGB images must be divisible by the encoder patch size")
        patches, height, width = self.patch(images)
        position = self.patch_position
        if position.shape[-2:] != (height, width):
            position = F.interpolate(
                position.float(), (height, width), mode="bicubic", align_corners=False
            ).to(patches.dtype)
        patches = patches + position.flatten(2).transpose(1, 2)
        cls = (self.class_token + self.class_position).expand(images.size(0), -1, -1)
        return torch.cat((cls, patches), dim=1).transpose(0, 1).contiguous()

    def encode_images(self, images, *, probe=False):
        """Return [batch, token, width], and optional concatenated CLS probe features."""
        hidden = self.embed(images)
        if not probe:
            mask = None
            if self.config.sequence_parallel:
                mask = torch.zeros(
                    (hidden.size(1), 1, 1, hidden.size(0)), dtype=torch.bool, device=hidden.device
                )
            return run_block(self.block, hidden, mask).transpose(0, 1), None
        if self.config.sequence_parallel:
            raise ValueError("export to one tensor rank before extracting probe features")
        if self.config.num_layers < 2:
            raise ValueError("last-two-layer CLS features require at least two layers")
        hidden, (penultimate,) = self.block(
            hidden, attention_mask=None, extract_layer_indices={self.config.num_layers - 2}
        )
        features = torch.cat((penultimate[0], hidden[0]), dim=-1)
        return hidden.transpose(0, 1), F.layer_norm(features, (features.size(-1),))

    def forward(self, view):
        """Encode one unpadded view through the common learner API."""
        tokens, _ = self.encode_images(view.payload.unsqueeze(0))
        return Encoding(tokens[0, 1:], tokens[0, 0])

    def encode_batch(self, views):
        """Batch independent crops by actual resolution and restore keyed ordering."""
        if not self.batch_by_shape:
            return tuple(self(view) for view in views)
        return self.encode_by_shape(views)

    def encode_by_shape(self, views):
        """Run each distinct crop shape once and return encodings in the original order."""
        groups = defaultdict(list)
        for i, view in enumerate(views):
            groups[view.payload.shape].append((i, view.payload))
        results = [None] * len(views)
        for group in groups.values():
            tokens, _ = self.encode_images(torch.stack([image for _, image in group]))
            for (i, _), encoded in zip(group, tokens, strict=True):
                results[i] = Encoding(encoded[1:], encoded[0])
        return tuple(results)
