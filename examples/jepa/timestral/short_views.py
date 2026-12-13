# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Pack views by length and keep channel and timestamp boundaries inside attention."""

import torch
from torch.nn import functional as F

from .parallel import project_views
from .temporal_attention import TemporalAttention
from .variate_attention import ShortAttention


def _read_cls(rows, batch, channels, global_length, local_length):
    split = batch * channels * global_length
    width = rows.size(-1)
    global_cls = rows[:split].reshape(batch, channels, global_length, width)[:, :, -1]
    local_cls = rows[split:].reshape(-1, channels, local_length, width)[:, :, -1]
    return torch.cat((global_cls.flatten(0, 1), local_cls.flatten(0, 1)))


def _time_output(attention, rows, rotary, layout):
    batch, channels, global_length, local_length, final = layout
    width, heads = rows.size(-1), attention.heads
    # The weights remain separate optimizer parameters. One GEMM serves both projections.
    weights = torch.cat((attention.qkv.weight, attention.gate.weight))
    qkv, gate = F.linear(rows, weights).split((3 * width, width), dim=-1)
    if final:
        # Only the CLS query of each view can reach the loss after the final time attention.
        cos, sin = rotary
        query, key, value = qkv.reshape(-1, 3, heads, width // heads).unbind(1)

        def rotate(tensor):
            left, right = tensor.chunk(2, dim=-1)
            return tensor * cos + torch.cat((-right, left), dim=-1) * sin

        query, key = rotate(query), rotate(key)
        outputs = []
        for start, sequences, length in (
            (0, batch * channels, global_length),
            (batch * channels * global_length, batch * 6 * channels, local_length),
        ):
            q, k, v = [
                tensor.narrow(0, start, sequences * length)
                .reshape(sequences, length, heads, -1)
                .transpose(1, 2)
                for tensor in (query, key, value)
            ]
            output = F.scaled_dot_product_attention(q[:, :, -1:], k, v)
            outputs.append(output.transpose(1, 2).reshape(-1, width))
        attended = torch.cat(outputs)
        gate = _read_cls(gate, batch, channels, global_length, local_length)
    else:
        attended = TemporalAttention.apply(
            qkv, *rotary, batch, channels, global_length, local_length, heads
        )
    return attention.out(attended * gate.sigmoid())


def _across_channels(rows, batch, channels, global_length, local_length, inverse=False):
    width = rows.size(-1)
    split = batch * global_length * (1 if inverse else channels)
    result = []
    for group, length in ((rows[:split], global_length), (rows[split:], local_length)):
        if inverse:
            group = group.reshape(-1, length, channels, width).transpose(1, 2).reshape(-1, width)
        else:
            group = (
                group.reshape(-1, channels, length, width)
                .transpose(1, 2)
                .reshape(-1, channels, width)
            )
        result.append(group)
    return torch.cat(result)


def run_block(block, rows, rotary, layout):
    batch, channels, global_length, local_length, final = layout
    time_output = _time_output(block.time, block.time_norm(rows), rotary, layout)
    if final:
        rows = _read_cls(rows, batch, channels, global_length, local_length)
    rows = rows + time_output
    if block.variate is not None:
        normalized = block.variate_norm(rows)
        if final:
            normalized = normalized.reshape(-1, channels, rows.size(-1))
        else:
            normalized = _across_channels(normalized, *layout[:4])
        attention = block.variate
        attended = ShortAttention.apply(attention.qkv(normalized), attention.heads)
        projected = attention.out(attended * attention.gate(normalized).sigmoid())
        if final:
            projected = projected.reshape_as(rows)
        else:
            projected = _across_channels(projected, *layout[:4], inverse=True)
        rows = rows + projected
    gate, up = block.gate_up(block.mlp_norm(rows)).chunk(2, dim=-1)
    return rows + block.down(gate * F.silu(up))


def encode_views(model, features, indices, *, selected_views=None):
    hopper = selected_views is not None
    if hopper:
        batch, _, channels = selected_views[0].shape[:3]
    else:
        batch, channels = features.shape[:2]
    global_length, local_length = (index.size(-1) + 1 for index in indices)
    tokens, positions = [], []
    for slot, index in enumerate(indices):
        if hopper:
            selected = selected_views[slot].flatten(0, 1)
        else:
            batch_index = torch.arange(batch, device=features.device)[:, None, None]
            selected = (
                features.transpose(1, 2)[batch_index, index].permute(0, 1, 3, 2, 4).flatten(0, 1)
            )
        embedded = model.encoder.tokens(selected).reshape(-1, model.encoder.c.width)
        if hopper and (
            torch.get_autocast_dtype("cuda") == torch.float16 or model.encoder.bf16_fp16_residual
        ):
            embedded = embedded.to(torch.float16)
        tokens.append(embedded)
        coords = F.pad(index, (0, 1)).reshape(-1, index.size(-1) + 1)
        positions.append(coords.repeat_interleave(channels, dim=0).flatten())
    rows = torch.cat(tokens)
    head_dim = model.encoder.c.width // model.encoder.c.heads
    if (
        rows.device.type != "cuda"
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") not in (torch.float16, torch.bfloat16)
        or head_dim != 64
        or not 1 <= channels <= 8
        or not 1 <= min(global_length, local_length) <= max(global_length, local_length) <= 64
        or indices[0].size(1) != 1
        or indices[1].size(1) != 6
    ):
        raise ValueError(
            "short-view kernels require CUDA FP16 or BF16, head dim 64, 1–8 variates, one global and six local views of at most 64 tokens"
        )
    angles = torch.cat(positions).float().unsqueeze(-1) * model.encoder.frequencies
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    rotary = angles.cos().to(rows.dtype), angles.sin().to(rows.dtype)
    previous = None
    for i, block in enumerate(model.encoder.blocks):
        final = i + 1 == len(model.encoder.blocks)
        layout = (batch, channels, global_length, local_length, final)
        if hopper:
            rows, previous = block(rows, rotary, layout, hopper=True, previous=previous)
        else:
            rows = block(rows, rotary, layout)
    if hopper:
        rows = rows + previous
    pooled = model.encoder.norm(rows.reshape(-1, channels, rows.size(-1))).mean(1)
    readouts = torch.cat((pooled[:batch].unsqueeze(1), pooled[batch:].reshape(batch, 6, -1)), dim=1)
    return project_views(model, readouts)
