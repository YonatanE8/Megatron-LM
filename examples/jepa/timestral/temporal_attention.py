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
    HEAD_DIM: tl.constexpr,
    QKV_ROW_STRIDE: tl.constexpr,
    TILE_LENGTH: tl.constexpr,
    BACKWARD: tl.constexpr,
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
    raw_query = tl.load(qkv + address, valid[:, None], 0)
    query_half = tl.gather(
        raw_query,
        tl.broadcast_to(((dims + HEAD_DIM // 2) % HEAD_DIM)[None, :], (TILE_LENGTH, HEAD_DIM)),
        1,
    )
    q = _rotated(raw_query, query_half, cosine, sine, dims, HEAD_DIM)
    raw_key = tl.load(qkv + address + HEADS * HEAD_DIM, valid[:, None], 0)
    key_half = tl.gather(
        raw_key,
        tl.broadcast_to(((dims + HEAD_DIM // 2) % HEAD_DIM)[None, :], (TILE_LENGTH, HEAD_DIM)),
        1,
    )
    k = _rotated(raw_key, key_half, cosine, sine, dims, HEAD_DIM)
    v = tl.load(qkv + address + 2 * HEADS * HEAD_DIM, valid[:, None], 0)
    logits = tl.dot(q, tl.trans(k)) * (1.0 / (HEAD_DIM**0.5))
    mask = (rows[:, None] >= rows[None, :]) & valid[None, :]
    logits = tl.where(mask, logits, -float('inf'))
    p = tl.exp(logits - tl.max(logits, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    yaddr = tokens[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
    if not BACKWARD:
        tl.store(y + yaddr, tl.dot(p.to(v.dtype), v), valid[:, None])
    else:
        upstream = tl.load(dy + yaddr, valid[:, None], 0)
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
        out_addr = tokens[:, None] * (3 * HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
        tl.store(dqkv + out_addr, dq, valid[:, None])
        tl.store(dqkv + out_addr + HEADS * HEAD_DIM, dk, valid[:, None])
        tl.store(dqkv + out_addr + 2 * HEADS * HEAD_DIM, dv, valid[:, None])


class TemporalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin, batch, channels, global_length, local_length, heads):
        head_dim = qkv.size(-1) // (3 * heads)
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
                head_dim,
                qkv.stride(0),
                max(16, triton.next_power_of_2(length)),
                False,
                num_warps=4,
            )
        ctx.save_for_backward(qkv, cos, sin)
        ctx.layout = (batch, channels, global_length, local_length, heads)
        return y

    @staticmethod
    def backward(ctx, dy):
        qkv, cos, sin = ctx.saved_tensors
        batch, channels, global_length, local_length, heads = ctx.layout
        head_dim = qkv.size(-1) // (3 * heads)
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
                head_dim,
                qkv.stride(0),
                max(16, triton.next_power_of_2(length)),
                True,
                num_warps=4,
            )
        return dqkv, None, None, None, None, None, None, None
