# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Group independent Muon matrices by shape for batched Newton–Schulz updates."""

import math
import os
from collections import defaultdict

import torch


class MatrixMuon(torch.optim.Optimizer):
    def __init__(self, matrices, lr, dtype):
        by_shape = defaultdict(list)
        for p in matrices:
            by_shape[p.shape].append(p)
        super().__init__([{"params": group} for group in by_shape.values()], {"lr": lr})
        self.compute_dtype = dtype

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = group["params"]
            gradients = [p.grad for p in params]
            buffers = []
            for p in params:
                if not self.state[p]:
                    self.state[p]["momentum"] = torch.zeros_like(p)
                buffers.append(self.state[p]["momentum"])
            torch._foreach_lerp_(buffers, gradients, 0.05)
            updates = torch._foreach_lerp(gradients, buffers, 0.95)
            lr = group["lr"]
            m, n = params[0].shape
            # Bound temporary storage without partitioning any individual matrix.
            for i in range(0, len(params), 8):
                x = torch.stack(updates[i : i + 8])
                if m > n:
                    x = x.transpose(1, 2)
                if self.compute_dtype == torch.float16:
                    # Normalize before casting so tiny unscaled gradients survive FP16.
                    x = (x / x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)).half()
                else:
                    x = x.to(self.compute_dtype)
                    x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)
                if os.environ.get("GRAM","0")=="1" and max(m,n)>=2*min(m,n):
                    x=gram_iteration(x)
                else:
                    for _ in range(5):
                        gram = torch.bmm(x, x.transpose(1, 2))
                        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                        x = torch.baddbmm(x, poly, x, beta=3.4445)
                if m > n:
                    x = x.transpose(1, 2)
                chunk = params[i : i + 8]
                torch._foreach_mul_(chunk, 1 - lr * 0.04)
                torch._foreach_add_(chunk, x.unbind(), alpha=-lr * 0.2 * math.sqrt(max(m, n)))


def optimizers(model, lr, dtype):
    # The timestamp patch stem contains continuous linear projections, not lookup embeddings.
    matrices = [p for p in model.parameters() if p.ndim == 2]
    other = [p for p in model.parameters() if p.ndim != 2]
    adam = torch.optim.AdamW(
        [
            {"params": [p for p in other if p.ndim <= 1], "weight_decay": 0.0},
            {"params": [p for p in other if p.ndim > 1], "weight_decay": 0.04},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=matrices[0].is_cuda,
    )
    return MatrixMuon(matrices, lr, dtype), adam

def gram_iteration(x):
    # Five Newton-Schulz iterations; refresh X and its Gram after two iterations.
    # Gram reassociation only changes the rounding of intermediate products.
    r=x@x.mT
    ident=torch.eye(x.shape[-2],device=x.device,dtype=x.dtype).expand_as(r)
    q=None
    for i in range(5):
        if i==2:
            x=q@x
            r=x@x.mT
            q=None
        z=torch.baddbmm(r,r,r,alpha=2.0315,beta=-4.775)
        q=z+3.4445*ident if q is None else torch.baddbmm(q,z,q,beta=3.4445)
        if i not in (1,4):
            rz=torch.baddbmm(r,r,z,beta=3.4445)
            r=torch.baddbmm(rz,z,rz,beta=3.4445)
    return q@x
