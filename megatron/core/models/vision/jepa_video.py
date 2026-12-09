# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense LeVJEPA vision blocks with original-frame coordinates."""

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from megatron.core.models.jepa.multiview import Encoding
from megatron.core.models.jepa.parallel_linear import BatchFirstParallelLinear
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group


def _patch_grid(pixels, patch_size):
    batch, frames, channels, height, width = pixels.shape
    gh, gw = height // patch_size, width // patch_size
    if channels != 3 or not min(frames, gh, gw) or height % patch_size or width % patch_size:
        raise ValueError("video dimensions must be divisible by patch size")
    grid = pixels.reshape(batch, frames, channels, gh, patch_size, gw, patch_size).permute(
        0, 1, 3, 5, 2, 4, 6
    )
    return grid, gh, gw


def _patch_positions(retained, frames, gh, gw, device):
    for row in retained:
        if (
            not row
            or len(set(row)) != len(row)
            or any(type(i) is not int or not 0 <= i < frames * gh * gw for i in row)
        ):
            raise ValueError("retained video coordinates must be distinct and inside the clip")
    ids = torch.tensor(retained, device=device, dtype=torch.int64)
    frame, within = ids // (gh * gw), ids % (gh * gw)
    return torch.stack((frame, within // gw, within % gw), dim=-1)


@dataclass(frozen=True)
class RetainedVideoPatches:
    """RGB patch values and original coordinates for one admitted crop."""

    pixels: torch.Tensor
    positions: torch.Tensor
    frames: int
    grid_height: int

    @classmethod
    def from_clip(cls, pixels, retained, patch_size):
        """Collect retained pixels on the crop's current device."""
        if pixels.ndim != 4 or type(patch_size) is not int or patch_size < 1:
            raise ValueError("retained video patches require an RGB clip and positive patch size")
        grid, gh, gw = _patch_grid(pixels.unsqueeze(0), patch_size)
        frames = pixels.size(0)
        positions = _patch_positions((retained,), frames, gh, gw, pixels.device)[0]
        frame, y, x = positions.unbind(-1)
        return cls(grid[0, frame, y, x].flatten(1), positions, frames, gh)

    def to(self, device):
        """Transfer only the selected RGB values and coordinates."""
        return replace(self, pixels=self.pixels.to(device), positions=self.positions.to(device))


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


def _rotate_query_key(query, key, cos, sin):
    return _rotate(query, cos, sin), _rotate(key, cos, sin)


class _VideoAttention(nn.Module):
    def __init__(self, width, heads, profile, parallel, group, rotate_query_key):
        super().__init__()
        self.rotate_query_key = rotate_query_key
        self.heads = heads if group is None else heads // group.size()
        self.head_dim = width // heads
        bias = profile == "v1"
        if parallel is None:
            self.qkv = nn.Linear(width, 3 * width, bias=bias)
            self.output = nn.Linear(width, width, bias=bias)
        else:
            self.qkv = parallel(width, 3 * width, bias=bias, parts=3)
            self.output = parallel(width, width, bias=bias, row=True)
        norm = nn.RMSNorm if profile == "v2" else nn.Identity
        self.query_norm = norm(self.head_dim)
        self.key_norm = norm(self.head_dim)
        if group is not None and profile == "v2":
            self.query_norm.weight.sum_gradients_across_tp_domain = True
            self.key_norm.weight.sum_gradients_across_tp_domain = True

    def forward(self, x, rope, mask):
        projections = self.qkv(x)
        batch, length, _ = projections.shape
        q, k, v = projections.reshape(batch, length, 3, self.heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )
        query, key = self.rotate_query_key(self.query_norm(q), self.key_norm(k), *rope)
        values = F.scaled_dot_product_attention(query, key, v, attn_mask=mask)
        return self.output(values.transpose(1, 2).reshape(batch, length, -1))


class _VideoBlock(nn.Module):
    def __init__(self, width, heads, profile, eps, *, rotate_query_key, group=None, sequence=False):
        super().__init__()
        norm = (
            (lambda: nn.LayerNorm(width, eps=eps))
            if profile == "v1"
            else (lambda: nn.RMSNorm(width))
        )
        self.attention_norm = norm()
        self.mlp_norm = norm()
        parallel = (
            None
            if group is None
            else partial(
                BatchFirstParallelLinear, group=group, sequence=sequence, accumulate_fp32=True
            )
        )
        self.attention = _VideoAttention(width, heads, profile, parallel, group, rotate_query_key)
        first_profile = profile == "v1"
        inner = 4 * width if first_profile else int(8 * width / 3)
        if parallel is None:
            self.mlp_input = nn.Linear(width, inner, bias=first_profile)
            self.mlp_output = nn.Linear(inner, width, bias=first_profile)
            self.gate = None if first_profile else nn.Linear(width, inner, bias=False)
        else:
            self.mlp_input = parallel(width, inner, bias=first_profile)
            self.mlp_output = parallel(inner, width, bias=first_profile, row=True)
            self.gate = None if first_profile else parallel(width, inner, bias=False)
        if sequence:
            for layer in (self.attention_norm, self.mlp_norm):
                for param in layer.parameters():
                    param.sequence_parallel = True

    def forward(self, inputs, rope, mask):
        x = inputs + self.attention(self.attention_norm(inputs), rope, mask)
        normalized = self.mlp_norm(x)
        mapped = self.mlp_input(normalized)
        hidden = F.gelu(mapped) if self.gate is None else mapped * F.silu(self.gate(normalized))
        return x + self.mlp_output(hidden)


class JepaVideoEncoder(JepaModule):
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
        fp32_backbone=False,
        compile_rope=False,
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
        self.tensor_group = (
            pg_collection.tp if getattr(config, "tensor_model_parallel_size", 1) > 1 else None
        )
        self.sequence_parallel = getattr(config, "sequence_parallel", False)
        if self.sequence_parallel and self.tensor_group is None:
            raise ValueError("video sequence sharding requires a tensor parallel group")
        self.patch = nn.Linear(3 * patch_size**2, width)
        self.readout = nn.Parameter(torch.empty(1, width))
        # Keep the two rounded products in each rotary sum, including in
        # backward. Fusing those into an FMA would change BF16 trajectories.
        rotate_query_key = (
            torch.compile(
                _rotate_query_key,
                fullgraph=True,
                dynamic=True,
                options={
                    "emulate_precision_casts": True,
                    "cpp.enable_floating_point_contract_flag": "off",
                },
            )
            if compile_rope
            else _rotate_query_key
        )
        self.blocks = nn.ModuleList(
            _VideoBlock(
                width,
                heads,
                profile,
                config.layernorm_epsilon,
                rotate_query_key=rotate_query_key,
                group=self.tensor_group,
                sequence=self.sequence_parallel,
            )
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
        if fp32_backbone:
            for parameter in self.parameters():
                mark_keep_in_fp32(parameter)

    @staticmethod
    def _initialize_v1(module):
        if isinstance(module, BatchFirstParallelLinear):
            module.initialize(truncated=True)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Keep the usual dense checkpoint keys for local projection shards."""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self.tensor_group is not None:
            for name, layer in self.named_modules():
                if isinstance(layer, BatchFirstParallelLinear):
                    state.update(
                        layer.sharded_state_dict(f"{prefix}{name}.", sharded_offsets, metadata)
                    )
        return state

    def encode_clip(self, pixels, retained):
        """Patchify [frame,C,H,W], gather original coordinates, and execute causal blocks."""
        if pixels.ndim != 4 or pixels.size(1) != 3:
            raise ValueError("video expects [frame,channel,height,width] RGB")
        tokens, readouts = self._encode_group(pixels[None], (retained,))
        return Encoding(tokens[0], readouts[0])

    def _encode_group(self, pixels, retained):
        batch, frames = pixels.shape[:2]
        grid, gh, gw = _patch_grid(pixels, self.patch_size)
        patch_positions = _patch_positions(retained, frames, gh, gw, pixels.device)
        frame_id, y, x = patch_positions.unbind(-1)
        owners = torch.arange(batch, device=pixels.device)[:, None]
        kept = grid[owners, frame_id, y, x].flatten(2)
        return self._encode_patches(kept, patch_positions, frames, gh)

    def _encode_patches(self, kept, patch_positions, frames, gh):
        batch = kept.size(0)
        patches = self.patch(kept.to(self.patch.weight.dtype))
        readout = self.readout.expand(batch, 1, -1)
        if self.profile == "v1":
            x = torch.cat((readout, patches), dim=1)
            positions = F.pad(patch_positions, (0, 0, 1, 0))
        else:
            x = torch.cat((patches, readout), dim=1)
            end = patch_positions.new_tensor([frames - 1, gh, 0]).expand(batch, 1, 3)
            positions = torch.cat((patch_positions, end), dim=1)
        mask = video_mask(
            patch_positions[..., 0], frames, profile=self.profile, window=self.window
        )[:, None]
        rope = tuple(
            table[:, None] for table in _rope_tables(positions, self.head_width, self.profile)
        )
        length = x.size(1)
        if self.sequence_parallel:
            group = self.tensor_group
            padding = -length % group.size()
            if padding:
                x = F.pad(x, (0, 0, 0, padding))
                mask = F.pad(mask, (0, padding, 0, padding), value=False)
                rope = tuple(F.pad(table, (0, 0, 0, padding)) for table in rope)
            x = scatter_to_sequence_parallel_region(x.transpose(0, 1).contiguous(), group=group)
            x = x.transpose(0, 1)
        for block in self.blocks:
            x = block(x, rope, mask)
        if self.sequence_parallel:
            x = gather_from_sequence_parallel_region(
                x.transpose(0, 1).contiguous(),
                tensor_parallel_output_grad=False,
                group=self.tensor_group,
            )[:length].transpose(0, 1)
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
        if isinstance(view.payload, RetainedVideoPatches):
            payload = view.payload
            tokens, readouts = self._encode_patches(
                payload.pixels.unsqueeze(0),
                payload.positions.unsqueeze(0),
                payload.frames,
                payload.grid_height,
            )
            return Encoding(tokens[0], readouts[0])
        retained = tuple(key[0] for key in view.token_ids)
        return self.encode_clip(view.payload, retained)
