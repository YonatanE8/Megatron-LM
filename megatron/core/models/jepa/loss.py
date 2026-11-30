# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Identity-checked sparse target pooling and unnormalized latent prediction losses."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Alignment:
    """CPU-validated maps from paired evidence to compact predictions and teacher rows."""

    predictions: np.ndarray
    teachers: np.ndarray
    inverse: np.ndarray

    @classmethod
    def from_keys(
        cls, query_keys, teacher_keys, prediction_rows, teacher_rows, *, pool_cells=False
    ):
        """Validate segment-qualified identities before transfer or indexing, including empty rows."""
        q = [tuple(k) for k in query_keys]
        t = [tuple(k) for k in teacher_keys]
        if len(set(q)) != len(q) or len(set(t)) != len(t):
            raise ValueError("duplicate query or teacher identity")
        p = np.asarray(prediction_rows)
        h = np.asarray(teacher_rows)
        if (
            p.ndim != 1
            or h.shape != p.shape
            or p.dtype.kind not in "iu"
            or h.dtype.kind not in "iu"
        ):
            raise ValueError("alignment must consist of paired integer vectors")
        if (
            np.any(p < 0)
            or np.any(p >= len(q))
            or np.any(h < 0)
            or np.any(h >= len(t))
            or len(np.unique(h)) != len(h)
        ):
            raise ValueError("out-of-range or repeated teacher alignment")
        for i, j in zip(p, h):
            if q[i][:-1] != t[j][:-1] if pool_cells else q[i] != t[j]:
                raise ValueError("alignment crosses query or segment identity")
        unique, inverse = np.unique(p, return_inverse=True)
        if not pool_cells and len(unique) != len(p):
            raise ValueError("duplicate prediction alignment")
        return cls(unique.astype("<i8"), h.astype("<i8"), inverse.astype("<i8"))

    def to(self, device):
        """Transfer the validated selection maps once alongside a microbatch."""
        return tuple(
            torch.as_tensor(x, device=device)
            for x in (self.predictions, self.teachers, self.inverse)
        )


def latent_loss_sum(pred, teacher, alignment, *, grouped_terms=()):
    """Sum per-query FP32 latent MAE after equally pooling observed teacher subpatches.

    Each optional (weight, contiguous group indices, number of groups) adds a
    token-weighted pooled residual. Groups must be complete on this loss owner.
    """
    p_idx, t_idx, owners = alignment
    p = pred.index_select(0, p_idx).float()
    evidence = teacher.detach().index_select(0, t_idx).float()
    target = p.new_zeros(p.shape).index_add_(0, owners, evidence)
    counts = p.new_zeros(p.shape[0]).index_add_(0, owners, torch.ones_like(owners, dtype=p.dtype))
    target = target / counts[:, None]
    residual = p - target
    total = residual.abs().mean(dim=-1).sum()
    for weight, groups, size in grouped_terms:
        pooled = residual.new_zeros((size, p.shape[-1])).index_add_(0, groups, residual)
        # Multiplying each group's mean absolute residual by its size cancels its divisor.
        total = total + weight * pooled.abs().mean(dim=-1).sum()
    count = torch.tensor(p.shape[0], dtype=torch.int32, device=p.device)
    return total, count, {"latent_mae": (total.detach().double(), count.detach().long())}


@torch.no_grad()
def representation_metrics(rows):
    """Population covariance participation ratio and mean feature variance on fixed rows."""
    x = rows.detach().double()
    if len(x) == 0:
        return x.new_zeros(()), x.new_zeros(())
    centered = x - x.mean(0)
    cov = centered.T @ centered / len(x)
    trace = cov.diag().sum()
    norm = cov.square().sum()
    return torch.where(norm > 0, trace.square() / norm, 0.0), trace / x.size(1)
