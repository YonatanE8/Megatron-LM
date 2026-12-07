# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Counted objective composition for Megatron's SUM-reducing trainer."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from megatron.core.models.jepa.objectives import Reduction
from megatron.core.models.jepa.statistics import CenteredMoments, CharacteristicSums, merge_moments

STEP_SUPPORT = "objective_step_support"


class ConditionalAdamWHeads:
    """Keep each private head's AdamW clock tied to its supported logical steps."""

    def __init__(self, optimizer, names, updates, *, shared_updates=None):
        self.updates = updates
        self.shared_updates = shared_updates
        self.positions = {name: i for i, name in enumerate(names)}
        self.active = set()
        self.groups = [
            (group["update_clock"], group)
            for group in optimizer.param_groups
            if group.get("update_clock") is not None
        ]
        self.common = next(
            (
                group
                for group in optimizer.param_groups
                if group.get("update_clock") is None and group["params"]
            ),
            None,
        )
        if (
            type(optimizer).__name__ != "FusedAdam"
            or (self.common is None and shared_updates is None)
            or {name for name, _ in self.groups} != set(names)
        ):
            raise ValueError(
                "conditional head clocks require ordinary fused AdamW and private parameter groups"
            )
        optimizer.register_step_pre_hook(self._before)
        optimizer.register_step_post_hook(self._after)

    def _before(self, _optimizer, _args, _kwargs):
        for name, group in self.groups:
            group["step"] = int(self.updates[self.positions[name]])
            if name not in self.active:
                for parameter in group["params"]:
                    parameter.grad = None

    def _after(self, _optimizer, _args, _kwargs):
        for name in self.active:
            self.updates[self.positions[name]].add_(1)
        # Core's ordinary DCP optimizer representation uses a common group clock.
        # The actual per-head clocks live in the model's replicated int64 buffer.
        # A distributed optimizer shard can have no local parameters in a head group.
        step = self.common["step"] if self.shared_updates is None else int(self.shared_updates) + 1
        for _, group in self.groups:
            group["step"] = step


def _global_sum(value, group):
    result = value.detach().clone()
    if group is not None and group.size() > 1:
        dist.all_reduce(result, group=group)
    return result


def _global_sum_local_derivative(value, group):
    # The numerator is globally visible. Each owner contributes only its own derivative.
    return _global_sum(value, group) + (value - value.detach())


def _gather_local_derivative(value, group):
    if group is None or group.size() == 1:
        return [value]
    replicas = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
    dist.all_gather(replicas, value.detach().contiguous(), group=group)
    replicas[dist.get_rank(group)] = value
    return replicas


def reduce_statistics(statistics, group):
    """Compute statistics of the union and retain each caller's local derivative."""
    if isinstance(statistics, CharacteristicSums):
        return CharacteristicSums(
            _global_sum_local_derivative(statistics.real, group),
            _global_sum_local_derivative(statistics.imaginary, group),
            _global_sum(statistics.counts, group),
        )
    if isinstance(statistics, CenteredMoments):
        lanes = [
            CenteredMoments(*parts)
            for parts in zip(
                _gather_local_derivative(statistics.counts, group),
                _gather_local_derivative(statistics.mean, group),
                _gather_local_derivative(statistics.centered_sum, group),
                strict=True,
            )
        ]
        result, *others = lanes
        for lane in others:
            result = merge_moments(result, lane)
        return result
    raise TypeError("provider requires a registered statistics reduction")


@dataclass(frozen=True)
class CountedStep:
    """Denominators and coefficients frozen across every replay microbatch."""

    additive_terms: tuple
    coefficients: dict
    denominators: tuple
    windows: torch.Tensor
    owner: bool

    @classmethod
    def preflight(
        cls,
        program,
        *,
        local_counts,
        local_windows,
        successful_updates,
        group,
        device,
        coupled_names=(),
    ):
        """Reduce all additive support and real windows before any model forward."""
        additive = tuple(
            t.spec
            for t in program.terms
            if t.definition.reduction == Reduction.ADDITIVE and t.spec.name not in coupled_names
        )
        if set(local_counts) != {term.name for term in additive}:
            raise ValueError("preflight must include counts for every additive term")
        counts = [local_windows, *(local_counts[term.name] for term in additive)]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("preflight counts must be nonnegative integers")
        global_counts = _global_sum(torch.tensor(counts, dtype=torch.int64, device=device), group)
        coefficients = {t.spec.name: t.spec.coefficient(successful_updates) for t in program.terms}
        return cls(
            additive,
            coefficients,
            tuple(global_counts[1:]),
            global_counts[0],
            group is None or dist.get_rank(group) == 0,
        )

    def transport(
        self,
        anchor,
        *,
        additive,
        local_windows,
        coupled=None,
        coupled_value=None,
        coupled_supported=False,
        report_step=False,
    ):
        """Return an ordinary Core loss closure result.

        Coupled replay gradients are already normalized. Supply their detached
        global scalar once on the canonical owner for reporting. Emit the local
        windows as Core's transport count to cancel the transport multiplier.
        """
        windows = torch.as_tensor(local_windows, dtype=torch.int64, device=anchor.device)
        total = anchor.reshape(-1)[:0].sum()
        metrics = {"_samples_seen": windows}
        active = torch.as_tensor(coupled_supported, dtype=torch.bool, device=anchor.device)
        for term, denominator in zip(self.additive_terms, self.denominators, strict=True):
            result = additive[term.name]
            weight = self.coefficients[term.name]
            supported = (denominator >= term.min_support) & (weight > 0)
            contribution = result.total * weight / denominator.clamp_min(1)
            total = total + torch.where(supported, contribution, 0)
            active = active | supported
            metrics[term.name] = torch.stack((result.total.detach().double(), result.count))
        reported = total.detach().double()
        if coupled is not None:
            total = total + coupled
        if coupled_value is not None and self.owner and report_step:
            reported = reported + coupled_value.detach().double()
        report_count = (active & (self.owner and report_step)).long()
        zero = reported.new_zeros(())
        metrics["objective"] = torch.stack((reported, report_count))
        metrics[STEP_SUPPORT] = (zero, report_count)
        return self.windows * total, windows, metrics


@dataclass(frozen=True)
class ReadoutReplay:
    """Compact exact VJP of one globally coupled projector/loss graph."""

    readout_gradients: tuple
    parameter_gradients: tuple

    @classmethod
    def differentiate(cls, cached, parameters, objective, *, max_bytes):
        """Differentiate the readout graph once before replaying backbone activations.

        The caller supplies the domain-aware projector and reduction. The objective
        can include global BN, all enabled coupled statistics, and several view shapes.
        The detached cache is bounded before the projector graph is constructed.
        """
        elements = sum(readout.nbytes for readout in cached)
        if elements > max_bytes:
            raise ValueError(
                f"readout replay cache requires {elements} bytes, limit is {max_bytes}"
            )
        leaves = tuple(readout.detach().requires_grad_(True) for readout in cached)
        params = tuple(parameters)
        loss = objective(leaves)
        derivatives = torch.autograd.grad(loss, (*leaves, *params), allow_unused=True)
        return cls(derivatives[: len(leaves)], tuple(zip(params, derivatives[len(leaves) :])))

    def surrogate(self, index, readouts, *, include_parameters=False):
        """Send saved derivatives through an ordinary scaled backward exactly once."""
        gradient = self.readout_gradients[index]
        result = readouts.reshape(-1)[:0].sum()
        if gradient is not None:
            result = result + (gradient.detach() * readouts).sum()
        if include_parameters:
            for parameter, derivative in self.parameter_gradients:
                if derivative is not None:
                    result = result + (derivative.detach() * parameter).sum()
        # The forward scalar is reserved for the true objective report.
        return result - result.detach()


def reduce_additive(result, group):
    """Reduce an additive term while retaining each owner's local derivative."""
    from megatron.core.models.jepa.objectives import LocalSumAndCount

    return LocalSumAndCount(
        _global_sum_local_derivative(result.total, group), _global_sum(result.count, group)
    )


def synchronized_preflight(build, group, device):
    """Raise the same source or capacity failure on all participating data lanes."""
    error, result = None, None
    try:
        result = build()
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        error = f"lane {group.rank()} {type(exc).__name__}: {exc}"
    if group.size() == 1:
        if error is not None:
            raise ValueError("JEPA input preflight failed: " + error)
        return result
    failed = torch.tensor(error is not None, dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if failed.item():
        reasons = [None] * group.size()
        dist.all_gather_object(reasons, error, group=group)
        raise ValueError("JEPA input preflight failed: " + "; ".join(x for x in reasons if x))
    return result
