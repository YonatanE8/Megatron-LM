# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Regular-row TS-JEPA tokenizer, masked predictor and detached target encoder."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from megatron.core.models.jepa.model import copy_ema_state
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32


def _positions(count, width):
    if width % 2:
        raise ValueError("sinusoidal position width must be even")
    period = torch.pow(10_000.0, -torch.arange(width // 2, dtype=torch.float64) / (width // 2))
    phase = torch.arange(count, dtype=torch.float64)[:, None] * period
    return torch.cat((phase.sin(), phase.cos()), dim=-1).float()


def _init_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
        nn.init.trunc_normal_(module.in_proj_weight, std=0.02)
        nn.init.zeros_(module.in_proj_bias)


def _block(width, heads):
    return nn.TransformerEncoderLayer(
        width,
        heads,
        dim_feedforward=4 * width,
        dropout=0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class RegularPatchTokenizer(nn.Module):
    """Convolve non-overlapping within-patch triples, flatten and project."""

    def __init__(self, width, patch_length=32, kernel_size=3):
        super().__init__()
        self.patch_length = patch_length
        self.conv = nn.Conv1d(1, width, kernel_size=kernel_size, stride=kernel_size)
        self.projection = nn.Linear(width * (patch_length // kernel_size), width)

    def forward(self, patches):
        if patches.ndim != 3 or patches.size(-1) != self.patch_length:
            raise ValueError("regular patches require [batch, patch, declared patch length]")
        batch, tokens, _ = patches.shape
        values = patches.reshape(-1, 1, self.patch_length).to(self.conv.weight.dtype)
        projected = self.projection(self.conv(values).flatten(1))
        return projected.reshape(batch, tokens, self.projection.out_features)


class RegularGridEncoder(nn.Module):
    """Regular-grid encoder with a fixed absolute position table."""

    def __init__(self, width, heads, depth, patches=10):
        super().__init__()
        self.tokenizer = RegularPatchTokenizer(width)
        self.register_buffer("positions", _positions(patches, width))
        mark_keep_in_fp32(self.positions)
        self.layers = nn.Sequential(*(_block(width, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.apply(_init_linear)

    def forward(self, patches, positions=None):
        tokens = self.tokenizer(patches)
        if positions is None:
            indices = self.positions[: patches.size(1)]
        else:
            indices = self.positions[positions]
        if indices.shape[-2] != patches.size(1):
            raise ValueError("one absolute position is required for each regular patch")
        return self.norm(self.layers(tokens + indices.to(tokens.dtype)))


class RegularMaskPredictor(nn.Module):
    """Coded visible patches followed by learned mask tokens at public positions."""

    def __init__(self, encoder_width, width, heads, depth, patches=10):
        super().__init__()
        self.context = nn.Linear(encoder_width, width)
        self.mask = nn.Parameter(torch.zeros(1, 1, width))
        self.register_buffer("positions", _positions(patches, width))
        mark_keep_in_fp32(self.positions)
        self.layers = nn.Sequential(*(_block(width, heads) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, encoder_width)
        self.apply(_init_linear)
        nn.init.trunc_normal_(self.mask, std=0.02)

    def forward(self, context, visible, masked):
        x = self.context(context)
        x = x + self.positions[visible].to(x.dtype)
        query = self.mask + self.positions[masked].to(x.dtype)
        tokens = self.norm(self.layers(torch.cat((x, query), dim=1)))
        return self.output(tokens[:, x.size(1) :])


def _take(rows, indices):
    return torch.gather(rows, dim=1, index=indices[..., None].expand(-1, -1, rows.size(-1)))


class RegularGridJEPA(MegatronModule):
    """Separate online/predictor and full-window or masked-only EMA target graphs."""

    def __init__(self, config, *, pg_collection, teacher_policy, momentum=0.998, vectorized=True):
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        if teacher_policy not in ("full_window", "masked_only"):
            raise ValueError("unknown regular-grid teacher visibility policy")
        self.pg_collection = pg_collection
        self.teacher_policy = teacher_policy
        self.momentum = momentum
        self.vectorized = vectorized
        width, heads, depth = config.hidden_size, config.num_attention_heads, config.num_layers
        self.online = RegularGridEncoder(width, heads, depth)
        self.predictor = RegularMaskPredictor(width, width, heads, 1)
        self.target_ema = RegularGridEncoder(width, heads, depth).requires_grad_(False).eval()
        for value in (*self.target_ema.parameters(), *self.target_ema.buffers()):
            mark_keep_in_fp32(value)
        self.register_buffer("committed_updates", torch.tensor(-1, dtype=torch.int64))

    def set_input_tensor(self, input_tensor):
        """Accept the no-preceding-activation placeholder."""
        tensors = input_tensor if isinstance(input_tensor, (list, tuple)) else (input_tensor,)
        if any(tensor is not None for tensor in tensors):
            raise ValueError("regular-grid dense model requires PP=1")

    def train(self, mode=True):
        super().train(mode)
        self.target_ema.eval()
        return self

    @torch.no_grad()
    def initialize_from_online(self):
        """Copy synchronized online parameters before the first step."""
        if self.committed_updates.item() < 0:
            copy_ema_state(self.online, self.target_ema, 0)
            self.committed_updates.zero_()

    @torch.no_grad()
    def update_after_success(self):
        """Move the teacher once after the ordinary optimizer accepts a step."""
        copy_ema_state(self.online, self.target_ema, self.momentum)
        self.committed_updates.add_(1)

    @torch.no_grad()
    def target(self, evidence, masked):
        """Normalize teacher features before gathering only observed masked rows."""
        online = dict(self.online.named_parameters())
        weights = {
            name: value.to(online[name].dtype) for name, value in self.target_ema.named_parameters()
        }
        if self.teacher_policy == "full_window":
            full = functional_call(self.target_ema, weights, (evidence,))
            return _take(F.layer_norm(full.float(), (full.size(-1),)), masked)
        target = functional_call(self.target_ema, weights, (_take(evidence, masked), masked))
        return F.layer_norm(target.float(), (target.size(-1),))

    def forward(self, evidence, visible, masked):
        """Return live masked predictions and separately detached target vectors."""
        if evidence.ndim != 3 or evidence.shape[1:] != (10, 32):
            raise ValueError("Weather JEPA expects [batch,10,32] windows")
        if self.vectorized:
            return self._forward_batch(evidence, visible, masked)
        rows = [
            self._forward_batch(row, show, hide)
            for row, show, hide in zip(
                evidence.split(1), visible.split(1), masked.split(1), strict=True
            )
        ]
        return tuple(torch.cat(group) for group in zip(*rows, strict=True))

    def _forward_batch(self, evidence, visible, masked):
        context = self.online(_take(evidence, visible), visible)
        return self.predictor(context, visible, masked), self.target(evidence, masked)


def import_reference_weights(model, source, *, component):
    """Strictly bind pinned TS-JEPA encoder or predictor keys to a dense module."""
    if component == "encoder":
        translation = {
            "tokenizer.proj.": "tokenizer.conv.",
            "tokenizer.fc.": "tokenizer.projection.",
            "encoder_norm.": "norm.",
        }
    elif component == "predictor":
        translation = {
            "predictor_embed.": "context.",
            "predictor_norm.": "norm.",
            "predictor_proj.": "output.",
        }
    else:
        raise ValueError("regular reference component must be encoder or predictor")
    block_translation = {
        "norm1.": "norm1.",
        "norm2.": "norm2.",
        "attn.qkv.weight": "self_attn.in_proj_weight",
        "attn.qkv.bias": "self_attn.in_proj_bias",
        "attn.proj.": "self_attn.out_proj.",
        "mlp.fc1.": "linear1.",
        "mlp.fc2.": "linear2.",
    }

    def translate(key, table):
        for old, new in table.items():
            if key.startswith(old):
                return new + key[len(old) :]
        raise ValueError(f"unmapped TS-JEPA reference key {key}")

    mapped = {}
    for key, tensor in source.items():
        if key == "pos_embed":
            if tensor.ndim != 3 or tensor.size(0) != 1:
                raise ValueError("invalid TS-JEPA reference position layout")
            name, tensor = "positions", tensor[0]
        elif key == "mask_token" and component == "predictor":
            name = "mask"
        elif key.startswith("predictor_blocks."):
            _, depth, leaf = key.split(".", 2)
            name = f"layers.{depth}.{translate(leaf, block_translation)}"
        else:
            name = translate(key, translation)
        if name in mapped:
            raise ValueError(f"duplicate TS-JEPA reference destination {name}")
        mapped[name] = tensor
    model.load_state_dict(mapped, strict=True)
