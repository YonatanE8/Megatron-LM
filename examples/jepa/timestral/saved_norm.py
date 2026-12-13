# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""FP32 row statistics and partial weight-gradient reductions for the mixed-precision encoder."""

import os
import torch
import triton
import triton.language as tl


@triton.jit
def _addnorm(
    skip,
    update,
    w,
    res,
    y,
    rstd,
    saved,
    PACKED: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    dim = tl.arange(0, B)
    offset = rows[:, None] * D + dim[None, :]
    valid = (rows[:, None] < N) & (dim[None, :] < D)
    left = tl.load(skip + offset, valid, 0)
    right = tl.load(update + offset, valid, 0)
    x = (left.to(tl.float32) + right.to(tl.float32)).to(left.dtype).to(tl.float32)
    weight = tl.load(w + dim, dim < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + 1.0e-6)
    tl.store(res + offset, x, valid)
    tl.store(rstd + rows, inv, rows < N)
    normalized=x*inv[:,None]
    tl.store(y + offset, normalized * weight[None, :], valid)
    if PACKED:
        tl.store(saved + offset, normalized, valid)


@triton.jit
def _addnorm_b(
    x,
    w,
    ds,
    dy,
    rstd,
    dx,
    partial,
    MODE: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    dim = tl.arange(0, B)
    offset = rows[:, None] * D + dim[None, :]
    valid = (rows[:, None] < N) & (dim[None, :] < D)
    row = tl.load(x + offset, valid, 0).to(tl.float32)
    skip = tl.load(ds + offset, valid, 0).to(tl.float32)
    grad = tl.load(dy + offset, valid, 0).to(tl.float32)
    inv = tl.load(rstd + rows, rows < N, 0.0)
    weight = tl.load(w + dim, dim < D, 0.0).to(tl.float32)
    if MODE == 2:
        normalized=row / tl.where(dim < D, weight, 1.)[None,:]
    elif MODE == 1:
        normalized=row
    else:
        normalized=row*inv[:,None]
    weighted = grad * weight[None, :]
    proj = tl.sum(normalized * weighted, 1) / D
    dnorm = (
        (inv[:, None] * (weighted - normalized * proj[:, None]))
        .to(dx.dtype.element_ty)
        .to(tl.float32)
    )
    tl.store(dx + offset, skip + dnorm, valid)
    tl.store(partial + pid * D + dim, tl.sum(grad * normalized, 0), dim < D)


class ResidualRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, update, w):
        n, d = x.shape
        row = torch.empty_like(x)
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        y = torch.empty_like(x, dtype=dtype)
        r = torch.empty((n,), device=x.device, dtype=torch.float32)
        mode={"full":0,"norm16":1,"ratio":2}[os.environ.get("SAVED_NORM","full")]
        saved=torch.empty_like(x,dtype=torch.bfloat16) if mode==1 else (y if mode==2 else row)
        _addnorm[(triton.cdiv(n, 8),)](
            x, update, w, row, y, r, saved, mode==1, n, d, triton.next_power_of_2(d), 8, num_warps=4
        )
        ctx.save_for_backward(saved, w, r)
        ctx.origin=x.dtype
        ctx.mode=mode
        return row, y

    @staticmethod
    def backward(ctx, ds, dy):
        x, w, r = ctx.saved_tensors
        n, d = x.shape
        dx = torch.empty_like(x,dtype=ctx.origin)
        tiles = triton.cdiv(n, 16)
        part = torch.empty((tiles, d), device=x.device, dtype=torch.float32)
        _addnorm_b[(tiles,)](
            x,
            w,
            ds.contiguous(),
            dy.contiguous(),
            r,
            dx,
            part,
            ctx.mode,
            n,
            d,
            triton.next_power_of_2(d),
            16,
            num_warps=8,
        )
        return dx, dx, part.sum(0)
