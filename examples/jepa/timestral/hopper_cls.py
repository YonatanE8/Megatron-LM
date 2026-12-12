# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Only the final CLS query in each view reaches the representation loss."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cls(
    kv,
    qg,
    cos,
    sin,
    p,
    upstream,
    out,
    dqg,
    START_ROW: tl.constexpr,
    FIRST_SEQUENCE: tl.constexpr,
    L: tl.constexpr,
    MAX_LENGTH: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    seq = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.arange(0, B)
    d = tl.arange(0, D)
    rows = START_ROW + seq * L + t
    sequence = FIRST_SEQUENCE + seq
    kv_offset = rows[:, None] * (2 * H * D) + 2 * (h * D + d[None, :])
    half_offsets = tl.broadcast_to(((d + D // 2) % D)[None, :], (B, D))
    raw = tl.load(kv + kv_offset, t[:, None] < L, 0).to(tl.float32)
    val = tl.load(kv + kv_offset + 1, t[:, None] < L, 0).to(tl.float32)
    cosine = tl.load(cos + rows[:, None] * D + d[None, :], t[:, None] < L, 0).to(tl.float32)
    sine = tl.load(sin + rows[:, None] * D + d[None, :], t[:, None] < L, 0).to(tl.float32)
    signs = tl.where(d < D // 2, -1.0, 1.0)
    key = (
        (raw * cosine + tl.gather(raw, half_offsets, 1) * sine * signs[None, :])
        .to(kv.dtype.element_ty)
        .to(tl.float32)
    )
    query_offset = sequence * (2 * H * D) + 2 * (h * D + d)
    q = tl.load(qg + query_offset).to(tl.float32)
    gate = (
        tl.sigmoid(tl.load(qg + query_offset + 1).to(tl.float32))
        .to(qg.dtype.element_ty)
        .to(tl.float32)
    )
    prob_offset = (sequence * H + h) * MAX_LENGTH + t
    if BACKWARD:
        probs = tl.load(p + prob_offset, t < L, 0.0)
    else:
        score = tl.where(t < L, tl.sum(key * q[None, :], 1) * (1.0 / D**0.5), -float('inf'))
        e = tl.exp(score - tl.max(score, 0))
        probs = e / tl.sum(e, 0)
        tl.store(p + prob_offset, probs, t < L)
    y = tl.sum(probs[:, None] * val, 0).to(kv.dtype.element_ty).to(tl.float32)
    output_offset = sequence * H * D + h * D + d
    if BACKWARD:
        dy = tl.load(upstream + output_offset).to(tl.float32)
        dgate = (dy * y).to(kv.dtype.element_ty).to(tl.float32) * gate * (1.0 - gate)
        dattention = (dy * gate).to(kv.dtype.element_ty).to(tl.float32)
        dp = tl.sum(val * dattention[None, :], 1)
        dscores = probs * (dp - tl.sum(probs * dp, 0)) * (1.0 / D**0.5)
        dk = dscores[:, None] * q[None, :]
        dk = dk * cosine - tl.gather(dk, half_offsets, 1) * sine * signs[None, :]
        tl.store(out + kv_offset, dk, t[:, None] < L)
        tl.store(out + kv_offset + 1, probs[:, None] * dattention[None, :], t[:, None] < L)
        tl.store(dqg + query_offset, tl.sum(dscores[:, None] * key, 0))
        tl.store(dqg + query_offset + 1, dgate)
    else:
        tl.store(out + output_offset, y * gate)


class FinalCLSAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv, qg, cos, sin, b, c, g, l, h):
        width = kv.size(1) // 2
        y = qg.new_empty((qg.size(0), width))
        probs = torch.empty((qg.size(0), h, max(g, l)), device=qg.device, dtype=torch.float32)
        layouts = ((0, 0, b * c, g), (b * c * g, b * c, b * 6 * c, l))
        for start, first, n, length in layouts:
            _cls[(n, h)](
                kv,
                qg,
                cos,
                sin,
                probs,
                y,
                y,
                qg,
                start,
                first,
                length,
                max(g, l),
                h,
                width // h,
                triton.next_power_of_2(length),
                False,
                num_warps=4,
            )
        ctx.save_for_backward(kv, qg, cos, sin, probs)
        ctx.layout = layouts, max(g, l), h, width
        return y

    @staticmethod
    def backward(ctx, dy):
        kv, qg, cos, sin, p = ctx.saved_tensors
        layouts, max_length, h, width = ctx.layout
        dkv = torch.empty_like(kv)
        dqg = torch.empty_like(qg)
        dy = dy.contiguous()
        for start, first, n, length in layouts:
            _cls[(n, h)](
                kv,
                qg,
                cos,
                sin,
                p,
                dy,
                dkv,
                dqg,
                start,
                first,
                length,
                max_length,
                h,
                width // h,
                triton.next_power_of_2(length),
                True,
                num_warps=4,
            )
        return dkv, dqg, None, None, None, None, None, None, None
