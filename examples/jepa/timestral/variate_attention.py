# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Short, noncausal variate attention. Each program owns complete independent heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    qkv,
    output,
    prob,
    V: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TILE_V: tl.constexpr,
    TILE_H: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)
    v = tl.arange(0, TILE_V)
    d = tl.arange(0, D)
    # QKV is produced by a single linear layer, with shape [batch, variate, 3, head, dim].
    base = ((b * V + v[None, :, None]) * (3 * H) + h[:, None, None]) * D + d[None, None, :]
    mask = (h[:, None, None] < H) & (v[None, :, None] < V)
    k = tl.load(qkv + base + H * D, mask, 0).to(tl.float32)
    val = tl.load(qkv + base + 2 * H * D, mask, 0).to(tl.float32)
    for row in tl.static_range(V):
        qoff = ((b * V + row) * 3 * H + h[:, None]) * D + d[None, :]
        q = tl.load(qkv + qoff, h[:, None] < H, 0).to(tl.float32)
        scores = tl.sum(k * q[:, None, :], 2) * (1.0 / (D**0.5))
        scores = tl.where(v[None, :] < V, scores, -float("inf"))
        exp = tl.exp(scores - tl.max(scores, 1)[:, None])
        probs = exp / tl.sum(exp, 1)[:, None]
        poff = ((b * H + h[:, None]) * V + row) * V + v[None, :]
        tl.store(prob + poff, probs, (h[:, None] < H) & (v[None, :] < V))
        y = tl.sum(val * probs[:, :, None], 1)
        yoff = ((b * V + row) * H + h[:, None]) * D + d[None, :]
        tl.store(output + yoff, y, h[:, None] < H)


@triton.jit
def _backward(
    qkv,
    dy,
    prob,
    dqkv,
    V: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TILE_V: tl.constexpr,
    TILE_H: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)
    v = tl.arange(0, TILE_V)
    d = tl.arange(0, D)
    base = ((b * V + v[None, :, None]) * (3 * H) + h[:, None, None]) * D + d[None, None, :]
    mask = (h[:, None, None] < H) & (v[None, :, None] < V)
    k = tl.load(qkv + base + H * D, mask, 0).to(tl.float32)
    val = tl.load(qkv + base + 2 * H * D, mask, 0).to(tl.float32)
    dk = tl.full((TILE_H, TILE_V, D), 0, tl.float32)
    dv = tl.full((TILE_H, TILE_V, D), 0, tl.float32)
    for row in tl.static_range(V):
        qoff = ((b * V + row) * 3 * H + h[:, None]) * D + d[None, :]
        q = tl.load(qkv + qoff, h[:, None] < H, 0).to(tl.float32)
        yoff = ((b * V + row) * H + h[:, None]) * D + d[None, :]
        dout = tl.load(dy + yoff, h[:, None] < H, 0).to(tl.float32)
        poff = ((b * H + h[:, None]) * V + row) * V + v[None, :]
        p = tl.load(prob + poff, (h[:, None] < H) & (v[None, :] < V), 0)
        dp = tl.sum(val * dout[:, None, :], 2)
        ds = p * (dp - tl.sum(p * dp, 1)[:, None]) * (1.0 / (D**0.5))
        tl.store(dqkv + qoff, tl.sum(k * ds[:, :, None], 1), h[:, None] < H)
        dk += ds[:, :, None] * q[:, None, :]
        dv += p[:, :, None] * dout[:, None, :]
    tl.store(dqkv + base + H * D, dk, mask)
    tl.store(dqkv + base + 2 * H * D, dv, mask)


class ShortAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, heads):
        batch, variates, width3 = qkv.shape
        dim = width3 // (3 * heads)
        y = qkv.new_empty((batch, variates, heads * dim))
        p = torch.empty((batch, heads, variates, variates), device=qkv.device, dtype=torch.float32)
        _forward[(batch, triton.cdiv(heads, 4))](
            qkv, y, p, variates, heads, dim, triton.next_power_of_2(variates), 4
        )
        ctx.save_for_backward(qkv, p)
        return y

    @staticmethod
    def backward(ctx, dy):
        qkv, p = ctx.saved_tensors
        batch, heads, variates, _ = p.shape
        dim = qkv.size(-1) // (3 * heads)
        grad = torch.empty_like(qkv)
        _backward[(batch, triton.cdiv(heads, 4))](
            qkv, dy.contiguous(), p, grad, variates, heads, dim, triton.next_power_of_2(variates), 4
        )
        return grad, None
