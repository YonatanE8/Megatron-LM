# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Single-tile causal attention for the 27- and 52-token Timestral views."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotated(x, xhalf, cos, sin, dims, HEAD_DIM: tl.constexpr):
    return (
        x.to(tl.float32) * cos
        + tl.where(dims[None, :] < HEAD_DIM // 2, -xhalf, xhalf).to(tl.float32) * sin
    ).to(x.dtype)


@triton.jit
def _time_attention(
    qkv,
    cos,
    sin,
    y,
    dy,
    dqkv,
    START_ROW: tl.constexpr,
    LENGTH: tl.constexpr,
    HEADS: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QKV_ROW_STRIDE: tl.constexpr,
    TILE_LENGTH: tl.constexpr,
    BACKWARD: tl.constexpr,
    GROUPS: tl.constexpr = 1,
    TOTAL_ROWS: tl.constexpr = 0,
):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    rows = tl.arange(0, TILE_LENGTH)
    dims = tl.arange(0, HEAD_DIM)
    tokens = START_ROW + sequence * LENGTH + rows
    valid = rows < LENGTH
    address = tokens[:, None] * QKV_ROW_STRIDE + head * HEAD_DIM + dims[None, :]
    cosine = tl.load(cos + tokens[:, None] * HEAD_DIM + dims[None, :], valid[:, None], 0).to(
        tl.float32
    )
    sine = tl.load(sin + tokens[:, None] * HEAD_DIM + dims[None, :], valid[:, None], 0).to(
        tl.float32
    )
    if INTERLEAVE:
        packed_addr = (
            tokens[:, None] * QKV_ROW_STRIDE
            + head * HEAD_DIM * 4
            + tl.arange(0, 4 * HEAD_DIM)[None, :]
        )
        output_addr = packed_addr
        if GROUPS != 1:
            heads_per_group: tl.constexpr = HEADS // GROUPS
            group = head // heads_per_group
            within = head % heads_per_group
            packed_addr = (
                (group * TOTAL_ROWS + tokens[:, None]) * (heads_per_group * HEAD_DIM * 4)
                + within * HEAD_DIM * 4
                + tl.arange(0, 4 * HEAD_DIM)[None, :]
            )
        packed = tl.load(qkv + packed_addr, valid[:, None], 0)
        qv, kg = tl.split(tl.reshape(packed, (TILE_LENGTH, 2 * HEAD_DIM, 2)))
        raw_query, v = tl.split(tl.reshape(qv, (TILE_LENGTH, HEAD_DIM, 2)))
        raw_key, raw_gate = tl.split(tl.reshape(kg, (TILE_LENGTH, HEAD_DIM, 2)))
    else:
        raw_query = tl.load(qkv + address, valid[:, None], 0)
        raw_key = tl.load(qkv + address + HEADS * HEAD_DIM, valid[:, None], 0)
        v = tl.load(qkv + address + 2 * HEADS * HEAD_DIM, valid[:, None], 0)
    query_half = tl.gather(
        raw_query,
        tl.broadcast_to(((dims + HEAD_DIM // 2) % HEAD_DIM)[None, :], (TILE_LENGTH, HEAD_DIM)),
        1,
    )
    q = _rotated(raw_query, query_half, cosine, sine, dims, HEAD_DIM)
    key_half = tl.gather(
        raw_key,
        tl.broadcast_to(((dims + HEAD_DIM // 2) % HEAD_DIM)[None, :], (TILE_LENGTH, HEAD_DIM)),
        1,
    )
    k = _rotated(raw_key, key_half, cosine, sine, dims, HEAD_DIM)
    logits = tl.dot(q, tl.trans(k)) * (1.0 / (HEAD_DIM**0.5))
    mask = (rows[:, None] >= rows[None, :]) & valid[None, :]
    logits = tl.where(mask, logits, -float('inf'))
    p = tl.exp(logits - tl.max(logits, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    yaddr = tokens[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
    if INTERLEAVE:
        gate = tl.sigmoid(raw_gate.to(tl.float32)).to(v.dtype)
        attended = tl.dot(p.to(v.dtype), v).to(v.dtype)
    if not BACKWARD:
        if INTERLEAVE:
            tl.store(y + yaddr, attended * gate, valid[:, None])
        else:
            tl.store(y + yaddr, tl.dot(p.to(v.dtype), v), valid[:, None])
    else:
        upstream = tl.load(dy + yaddr, valid[:, None], 0)
        if INTERLEAVE:
            grad_gate = (
                (upstream * attended).to(v.dtype).to(tl.float32)
                * gate.to(tl.float32)
                * (1.0 - gate.to(tl.float32))
            )
            upstream = (upstream * gate).to(v.dtype)
        dv = tl.dot(tl.trans(p.to(v.dtype)), upstream)
        grad_probs = tl.dot(upstream, tl.trans(v))
        grad_scores = (
            p * (grad_probs - tl.sum(p * grad_probs, axis=1)[:, None]) * (1.0 / (HEAD_DIM**0.5))
        ).to(v.dtype)
        dq = tl.dot(grad_scores, k)
        dk = tl.dot(tl.trans(grad_scores), q)
        other_half = tl.broadcast_to(
            ((dims + HEAD_DIM // 2) % HEAD_DIM)[None, :], (TILE_LENGTH, HEAD_DIM)
        )
        # The two halves share the same angles.
        sign = tl.where(dims < HEAD_DIM // 2, 1.0, -1.0)
        dq = dq * cosine + tl.gather(dq, other_half, 1) * sine * sign[None, :]
        dk = dk * cosine + tl.gather(dk, other_half, 1) * sine * sign[None, :]
        out_addr = (
            tokens[:, None] * ((4 if INTERLEAVE else 3) * HEADS * HEAD_DIM)
            + head * HEAD_DIM
            + dims[None, :]
        )
        if INTERLEAVE:
            qv = tl.reshape(tl.join(dq.to(v.dtype), dv.to(v.dtype)), (TILE_LENGTH, 2 * HEAD_DIM))
            kg = tl.reshape(
                tl.join(dk.to(v.dtype), grad_gate.to(v.dtype)), (TILE_LENGTH, 2 * HEAD_DIM)
            )
            packed = tl.reshape(tl.join(qv, kg), (TILE_LENGTH, 4 * HEAD_DIM))
            tl.store(dqkv + output_addr, packed, valid[:, None])
        else:
            tl.store(dqkv + out_addr, dq, valid[:, None])
            tl.store(dqkv + out_addr + HEADS * HEAD_DIM, dk, valid[:, None])
            tl.store(dqkv + out_addr + 2 * HEADS * HEAD_DIM, dv, valid[:, None])


class TemporalAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, qkv, cos, sin, batch, channels, global_length, local_length, heads, interleave=False
    ):
        head_dim = qkv.size(-1) // ((4 if interleave else 3) * heads)
        y = qkv.new_empty((qkv.size(0), heads * head_dim))
        for offset, sequences, length in (
            (0, batch * channels, global_length),
            (batch * channels * global_length, batch * 6 * channels, local_length),
        ):
            _time_attention[(sequences, heads)](
                qkv,
                cos,
                sin,
                y,
                y,
                qkv,
                offset,
                length,
                heads,
                interleave,
                head_dim,
                qkv.stride(0),
                max(16, triton.next_power_of_2(length)),
                False,
                num_warps=4,
                maxnreg=128 if interleave and length == 52 else None,
            )
        ctx.save_for_backward(qkv, cos, sin)
        ctx.layout = (batch, channels, global_length, local_length, heads, interleave)
        return y

    @staticmethod
    def backward(ctx, dy):
        qkv, cos, sin = ctx.saved_tensors
        batch, channels, global_length, local_length, heads, interleave = ctx.layout
        head_dim = qkv.size(-1) // ((4 if interleave else 3) * heads)
        dqkv = torch.empty(qkv.shape, device=qkv.device, dtype=qkv.dtype)
        dy = dy.contiguous()
        for offset, sequences, length in (
            (0, batch * channels, global_length),
            (batch * channels * global_length, batch * 6 * channels, local_length),
        ):
            _time_attention[(sequences, heads)](
                qkv,
                cos,
                sin,
                dy,
                dy,
                dqkv,
                offset,
                length,
                heads,
                interleave,
                head_dim,
                qkv.stride(0),
                max(16, triton.next_power_of_2(length)),
                True,
                num_warps=2 if interleave and length == 27 else 4,
            )
        return (dqkv,) + (None,) * (len(ctx.needs_input_grad) - 1)
