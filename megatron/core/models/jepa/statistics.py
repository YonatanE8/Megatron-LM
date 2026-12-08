# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Differentiable, counted moments of projected views."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.functional import normalize
from torch.utils.checkpoint import checkpoint

from megatron.core.models.jepa.objectives import Reduction, TermDefinition
from megatron.core.models.jepa.terms import loss_precision


@dataclass(frozen=True)
class ScalarAndSupport:
    """Equal-view mean over supported view ordinals and their sample counts."""

    value: torch.Tensor
    supported_views: torch.Tensor
    view_counts: torch.Tensor


def _average_supported(values, counts, minimum):
    supported = counts >= minimum
    total = torch.where(supported, values, 0).sum()
    return ScalarAndSupport(total / supported.sum().clamp_min(1), supported.sum(), counts)


def _valid_rows(projected, valid):
    values = loss_precision(projected.values).transpose(0, 1)
    if valid is None:
        valid = torch.ones(projected.values.shape[:2], device=values.device, dtype=torch.bool)
    if valid.dtype != torch.bool or valid.shape != projected.values.shape[:2]:
        raise ValueError("expected a Boolean [sample, view] inclusion mask")
    return values, valid.T


def sample_directions(width, directions, *, seed, device, group=None, dtype=torch.float32):
    """Use a private generator and broadcast from the first explicit sample owner."""
    if min(width, directions) < 1:
        raise ValueError("SIGReg requires positive feature and direction counts")
    if group is None or dist.get_rank(group) == 0:
        generator = torch.Generator(device=device).manual_seed(seed)
        values = torch.randn(width, directions, generator=generator, device=device, dtype=dtype)
        values = normalize(values, dim=0)
    else:
        values = torch.empty(width, directions, device=device, dtype=dtype)
    if group is not None and group.size() > 1:
        dist.broadcast(values, src=dist.get_global_rank(group, 0), group=group)
    return values


@dataclass(frozen=True)
class CharacteristicSums:
    """Unnormalized real/imaginary ECF components and per-view sample counts."""

    real: torch.Tensor
    imaginary: torch.Tensor
    counts: torch.Tensor


def _characteristic_chunk(values, valid, directions, knots):
    with torch.autocast(device_type=values.device.type, enabled=False):
        phase = (values @ directions).unsqueeze(-1) * knots
        if valid is None:
            return phase.cos().sum(dim=1), phase.sin().sum(dim=1)
        mask = valid[..., None, None]
        real = phase.cos().masked_fill(~mask, 0).sum(dim=1)
        imaginary = phase.sin().masked_fill(~mask, 0).sum(dim=1)
    return real, imaginary


class SIGReg(nn.Module):
    """Integrate the per-view empirical characteristic function against a Gaussian."""

    def __init__(self, *, multiply_by_n, min_support=2, chunk_size=64, compile_chunks=False):
        super().__init__()
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("SIGReg direction chunk must be a positive integer")
        self.multiply_by_n = multiply_by_n
        self.min_support = min_support
        self.chunk_size = chunk_size
        self.chunk = (
            torch.compile(_characteristic_chunk, fullgraph=True)
            if compile_chunks
            else _characteristic_chunk
        )

    def statistics(self, projected, valid=None, *, directions):
        """Compute additive ECF sufficient statistics in bounded direction chunks."""
        if valid is None:
            # Keep the matrix layout of the masked path without allocating an all-true mask.
            values = loss_precision(projected.values).transpose(0, 1).contiguous()
            counts = values.new_full((values.size(0),), values.size(1), dtype=torch.int64)
        else:
            values, valid = _valid_rows(projected, valid)
            values = values.masked_fill(~valid[..., None], 0)
            counts = valid.sum(1)
        if directions.ndim != 2 or directions.size(0) != values.size(-1) or not directions.size(1):
            raise ValueError("SIGReg directions must have shape [feature, num_directions]")
        knots = torch.linspace(0, 3, 17, dtype=values.dtype, device=values.device)
        sums = []
        directions = directions.to(values)
        for chunk in directions.split(self.chunk_size, dim=1):
            args = (values, valid, chunk, knots)
            if (
                values.requires_grad
                and torch.is_grad_enabled()
                and self.chunk_size < directions.size(1)
            ):
                sums.append(
                    checkpoint(self.chunk, *args, use_reentrant=False, preserve_rng_state=False)
                )
            else:
                sums.append(self.chunk(*args))
        real, imaginary = zip(*sums, strict=True)
        return CharacteristicSums(torch.cat(real, dim=1), torch.cat(imaginary, dim=1), counts)

    def finalize(self, statistics):
        """Apply the chosen count convention after reducing sums and counts."""
        real, imaginary, counts = statistics.real, statistics.imaginary, statistics.counts
        knots = torch.linspace(0, 3, 17, dtype=real.dtype, device=real.device)
        phi = (-0.5 * knots.square()).exp()
        weights = torch.full_like(knots, 6 / 16)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        divisor = counts.clamp_min(1)[:, None, None]
        residual = (real / divisor - phi).square() + (imaginary / divisor).square()
        penalty = (residual * phi * weights).sum(dim=-1).mean(dim=-1)
        if self.multiply_by_n:
            penalty = penalty * counts
        return _average_supported(penalty, counts, self.min_support)


@dataclass(frozen=True)
class CenteredMoments:
    """Mergeable per-view centered sums and means."""

    counts: torch.Tensor
    mean: torch.Tensor
    centered_sum: torch.Tensor


def merge_moments(a, b):
    """Combine disjoint populations with the parallel centered-moment recurrence."""
    count = a.counts + b.counts
    divisor = count.clamp_min(1).to(a.mean.dtype)
    delta = b.mean - a.mean
    fraction = b.counts / divisor
    ratio = a.counts * fraction
    mean = a.mean + delta * fraction[:, None]
    if a.centered_sum.ndim == a.mean.ndim:
        correction = delta.square() * ratio[:, None]
    else:
        correction = delta.unsqueeze(-1) * delta.unsqueeze(-2) * ratio[:, None, None]
    return CenteredMoments(count, mean, a.centered_sum + b.centered_sum + correction)


class ViewMomentPenalty(nn.Module):
    """Variance floor or off-diagonal covariance over distinct samples per view."""

    def __init__(self, *, covariance, min_support=2, covariance_max_width=1024):
        super().__init__()
        if min_support < 2:
            raise ValueError("sample moments require at least two rows")
        if type(covariance_max_width) is not int or covariance_max_width < 1:
            raise ValueError("covariance width limit must be a positive integer")
        self.covariance = covariance
        self.min_support = min_support
        self.covariance_max_width = covariance_max_width

    def statistics(self, projected, valid=None):
        """Form centered moments without subtracting large raw second moments."""
        values, valid = _valid_rows(projected, valid)
        width = values.size(-1)
        if self.covariance and width > self.covariance_max_width:
            raise ValueError(f"covariance width {width} exceeds limit {self.covariance_max_width}")
        means, accumulators = [], []
        with torch.autocast(device_type=values.device.type, enabled=False):
            for view, mask in zip(values, valid, strict=True):
                rows = view[mask]
                if len(rows):
                    reference = rows[0]
                    shifted = rows - reference
                    mean = shifted.mean(dim=0)
                    centered = shifted - mean
                    means.append(reference + mean)
                else:
                    centered = rows
                    means.append(rows.sum(dim=0))
                accumulators.append(
                    centered.T @ centered if self.covariance else centered.square().sum(dim=0)
                )
        return CenteredMoments(valid.sum(dim=1), torch.stack(means), torch.stack(accumulators))

    def finalize(self, statistics):
        """Calculate unbiased covariance and report support per view."""
        counts = statistics.counts
        denominator = (counts - 1).clamp_min(1)
        if self.covariance:
            cov = statistics.centered_sum / denominator[:, None, None]
            offdiag = cov - torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1))
            value = offdiag.square().sum(dim=(-1, -2)) / cov.size(-1)
        else:
            variance = statistics.centered_sum / denominator[:, None]
            value = (1 - (variance + 1e-4).sqrt()).clamp_min(0).mean(dim=-1)
        return _average_supported(value, counts, self.min_support)


def statistic_definitions(*, sigreg_chunk_size=64, covariance_max_width=1024, compile_sigreg=False):
    """Build the default registrations, with explicit resource limits."""
    return {
        ("sigreg_n", 1): TermDefinition(
            lambda spec: SIGReg(
                multiply_by_n=True,
                min_support=spec.min_support,
                chunk_size=sigreg_chunk_size,
                compile_chunks=compile_sigreg,
            ),
            Reduction.STATISTICS,
            "projected",
            "views",
        ),
        ("sigreg_mean", 1): TermDefinition(
            lambda spec: SIGReg(
                multiply_by_n=False,
                min_support=spec.min_support,
                chunk_size=sigreg_chunk_size,
                compile_chunks=compile_sigreg,
            ),
            Reduction.STATISTICS,
            "projected",
            "views",
        ),
        ("variance_hinge", 1): TermDefinition(
            lambda spec: ViewMomentPenalty(covariance=False, min_support=spec.min_support),
            Reduction.STATISTICS,
            "projected",
            "views",
            min_support=2,
        ),
        ("offdiag_cov", 1): TermDefinition(
            lambda spec: ViewMomentPenalty(
                covariance=True,
                min_support=spec.min_support,
                covariance_max_width=covariance_max_width,
            ),
            Reduction.STATISTICS,
            "projected",
            "views",
            min_support=2,
        ),
    }
