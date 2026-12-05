# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense LeVJEPA vision blocks with original-frame coordinates."""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

from megatron.core.models.jepa.multiview import Encoding
from megatron.core.transformer.module import MegatronModule


def video_mask(frame_ids, frames, *, profile, window):
    """Use an unrotated prefix CLS in v1 and a read-only last-frame query in v2."""
    if profile == "v1":
        patch_mask = frame_ids[..., :, None] >= frame_ids[..., None, :]
        result = F.pad(patch_mask, (1, 0, 1, 0))
        result[..., 0, :] = True
        return result
    last = frame_ids.new_full((*frame_ids.shape[:-1], 1), frames - 1)
    times = torch.cat((frame_ids, last), dim=-1)
    keys, queries = times[..., None, :], times[..., :, None]
    result = (keys <= queries) & (keys > queries - window)
    result[..., :, -1] = False
    return result


def _rope_tables(positions, width, profile):
    if profile == "v1":
        per_axis = 2 * ((width // 3) // 2)
        sections = (per_axis,) * 3
    else:
        sections = (width // 2, width // 4, width // 4)
    angles = []
    for coordinate, section in zip(positions.unbind(-1), sections, strict=True):
        base = torch.arange(section // 2, device=positions.device, dtype=torch.float32)
        freq = coordinate[..., None] * torch.pow(10000.0, -base / max(1, section // 2))
        if profile == "v1":
            freq = torch.cat((freq, freq), dim=-1)
        else:
            freq = freq.repeat_interleave(2, dim=-1)
        angles.append(freq)
    phase = F.pad(torch.cat(angles, dim=-1), (0, width - sum(sections)))
    return phase.cos(), phase.sin()


def _rotate(tensor, cos, sin):
    pairs = tensor.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return tensor * cos.to(tensor.dtype) + rotated * sin.to(tensor.dtype)


class _VideoAttention(nn.Module):
    def __init__(self, width, heads, profile):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=profile == "v1")
        self.output = nn.Linear(width, width, bias=profile == "v1")
        norm = nn.RMSNorm if profile == "v2" else nn.Identity
        self.query_norm = norm(self.head_dim)
        self.key_norm = norm(self.head_dim)

    def forward(self, x, rope, mask):
        batch, length, _ = x.shape
        q, k, v = (
            self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        query = _rotate(self.query_norm(q), *rope)
        key = _rotate(self.key_norm(k), *rope)
        values = F.scaled_dot_product_attention(query, key, v, attn_mask=mask)
        return self.output(values.transpose(1, 2).reshape_as(x))


class _VideoBlock(nn.Module):
    def __init__(self, width, heads, profile, eps):
        super().__init__()
        norm = (
            (lambda: nn.LayerNorm(width, eps=eps))
            if profile == "v1"
            else (lambda: nn.RMSNorm(width))
        )
        self.attention_norm = norm()
        self.mlp_norm = norm()
        self.attention = _VideoAttention(width, heads, profile)
        if profile == "v1":
            self.mlp_input = nn.Linear(width, 4 * width)
            self.mlp_output = nn.Linear(4 * width, width)
            self.gate = None
        else:
            inner = int(8 * width / 3)
            self.mlp_input = nn.Linear(width, inner, bias=False)
            self.mlp_output = nn.Linear(inner, width, bias=False)
            self.gate = nn.Linear(width, inner, bias=False)

    def forward(self, inputs, rope, mask):
        x = inputs + self.attention(self.attention_norm(inputs), rope, mask)
        normalized = self.mlp_norm(x)
        mapped = self.mlp_input(normalized)
        hidden = F.gelu(mapped) if self.gate is None else mapped * F.silu(self.gate(normalized))
        return x + self.mlp_output(hidden)


class JepaVideoEncoder(MegatronModule):
    """One independent video prefix with either source profile's mask and rotary positions."""

    def __init__(
        self,
        config,
        *,
        profile,
        patch_size,
        attention_window=16,
        pg_collection,
        batch_by_shape=False,
    ):
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        width, heads = config.hidden_size, config.num_attention_heads
        if profile not in ("v1", "v2") or type(patch_size) is not int or patch_size < 1:
            raise ValueError("video requires a supported profile and positive patch size")
        divisor = 8 if profile == "v2" else 2
        if (
            width % heads
            or width // heads % divisor
            or width // heads < (8 if profile == "v2" else 6)
        ):
            raise ValueError("video attention head width is incompatible with rotary sections")
        if type(attention_window) is not int or attention_window < 1:
            raise ValueError("video attention window must be a positive integer")
        self.pg_collection = pg_collection
        self.profile = profile
        self.batch_by_shape = batch_by_shape
        self.patch_size = patch_size
        self.window = attention_window
        self.head_width = width // heads
        self.patch = nn.Linear(3 * patch_size**2, width)
        self.readout = nn.Parameter(torch.empty(1, width))
        self.blocks = nn.ModuleList(
            _VideoBlock(width, heads, profile, config.layernorm_epsilon)
            for _ in range(config.num_layers)
        )
        self.norm = (
            nn.LayerNorm(width, eps=config.layernorm_epsilon)
            if profile == "v1"
            else nn.RMSNorm(width)
        )
        if profile == "v1":
            self.apply(self._initialize_v1)
            nn.init.trunc_normal_(self.readout, std=0.02)
            with torch.no_grad():
                for index, block in enumerate(self.blocks, start=1):
                    scale = math.sqrt(2 * index)
                    block.attention.output.weight.div_(scale)
                    block.mlp_output.weight.div_(scale)
        else:
            nn.init.normal_(self.readout, std=0.02)

    @staticmethod
    def _initialize_v1(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode_clip(self, pixels, retained):
        """Patchify [frame,C,H,W], gather original coordinates, and execute causal blocks."""
        if pixels.ndim != 4 or pixels.size(1) != 3:
            raise ValueError("video expects [frame,channel,height,width] RGB")
        tokens, readouts = self._encode_group(pixels[None], (retained,))
        return Encoding(tokens[0], readouts[0])

    def _encode_group(self, pixels, retained):
        batch, frames, channels, height, width = pixels.shape
        patch_size = self.patch_size
        gh, gw = height // patch_size, width // patch_size
        if channels != 3 or not min(frames, gh, gw) or height % patch_size or width % patch_size:
            raise ValueError("video dimensions must be divisible by patch size")
        for row in retained:
            if (
                not row
                or len(set(row)) != len(row)
                or any(type(i) is not int or not 0 <= i < frames * gh * gw for i in row)
            ):
                raise ValueError("retained video coordinates must be distinct and inside the clip")
        grid = pixels.reshape(batch, frames, channels, gh, patch_size, gw, patch_size).permute(
            0, 1, 3, 5, 2, 4, 6
        )
        ids = torch.tensor(retained, device=pixels.device, dtype=torch.int64)
        frame_id, within = ids // (gh * gw), ids % (gh * gw)
        y, x = within // gw, within % gw
        patch_positions = torch.stack((frame_id, y, x), dim=-1)
        owners = torch.arange(batch, device=pixels.device)[:, None]
        kept = grid[owners, frame_id, y, x].flatten(2)
        patches = self.patch(kept.to(self.patch.weight.dtype))
        readout = self.readout.expand(batch, 1, -1)
        if self.profile == "v1":
            x = torch.cat((readout, patches), dim=1)
            positions = F.pad(patch_positions, (0, 0, 1, 0))
        else:
            x = torch.cat((patches, readout), dim=1)
            end = ids.new_tensor([frames - 1, gh, 0]).expand(batch, 1, 3)
            positions = torch.cat((patch_positions, end), dim=1)
        mask = video_mask(frame_id, frames, profile=self.profile, window=self.window)[:, None]
        rope = tuple(
            table[:, None] for table in _rope_tables(positions, self.head_width, self.profile)
        )
        for block in self.blocks:
            x = block(x, rope, mask)
        x = self.norm(x)
        if self.profile == "v1":
            return x[:, 1:], x[:, 0]
        return x[:, :-1], x[:, -1]

    def encode_batch(self, views):
        """Batch independent clip views with identical geometry and retained length."""
        if not self.batch_by_shape:
            return tuple(self(view) for view in views)
        groups = defaultdict(list)
        for index, view in enumerate(views):
            groups[(view.payload.shape, len(view.token_ids))].append((index, view))
        result = [None] * len(views)
        for group in groups.values():
            pixels = torch.stack([view.payload for _, view in group])
            retained = tuple(tuple(key[0] for key in view.token_ids) for _, view in group)
            tokens, readouts = self._encode_group(pixels, retained)
            for row, (index, _) in enumerate(group):
                result[index] = Encoding(tokens[row], readouts[row])
        return tuple(result)

    def forward(self, view):
        """Encode using the input builder's original flattened patch ordinals."""
        retained = tuple(key[0] for key in view.token_ids)
        return self.encode_clip(view.payload, retained)
