# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Counted agreement and sparse prediction over the public JEPA graph."""

import torch
from torch import nn

from megatron.core.models.jepa.loss import latent_loss_sum
from megatron.core.models.jepa.multiview import ViewRole
from megatron.core.models.jepa.objectives import (
    LocalSumAndCount,
    Reduction,
    TargetSource,
    TermDefinition,
)


def loss_precision(tensor):
    """Keep loss arithmetic in FP32 with FP64 allowed for mathematical checks."""
    return tensor if tensor.dtype == torch.float64 else tensor.float()


class ViewAgreement(nn.Module):
    """Compare projected views to a differentiable same-sample global readout."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def additive(self, projected):
        """Return the per-view MSE sum and count for complete sample groups."""
        values = loss_precision(projected.values)
        globals_ = [i for i, role in enumerate(projected.roles) if role == ViewRole.GLOBAL]
        locals_ = [i for i, role in enumerate(projected.roles) if role == ViewRole.LOCAL]
        if not globals_:
            raise ValueError("view agreement requires a global view")
        if self.mode == "global_center_mse":
            center = values[:, globals_].mean(dim=1, keepdim=True)
        else:
            if len(globals_) != 1 or not locals_:
                raise ValueError(
                    "global/local agreement requires one global and at least one local"
                )
            center = values[:, globals_]
        targets = values[:, locals_] if self.mode == "global_to_locals_mse" else values
        total = (targets - center).square().mean(dim=-1).sum()
        count = torch.tensor(
            targets.size(0) * targets.size(1), device=total.device, dtype=torch.int64
        )
        return LocalSumAndCount(total, count)


class SparseLatentMAE(nn.Module):
    """Use the existing sparse alignment and pooling for eligible latent rows."""

    def additive(self, predicted, target, alignment):
        """Apply a validated query/teacher match and detach the target branch."""
        total, count, _ = latent_loss_sum(predicted, target, alignment)
        return LocalSumAndCount(total, count.long())


def additive_definitions():
    """The built-in provider declarations accepted by the objective compiler."""
    agreement = {
        (name, 1): TermDefinition(
            lambda spec: ViewAgreement(spec.kind), Reduction.ADDITIVE, "projected", "views"
        )
        for name in ("global_center_mse", "global_to_all_mse", "global_to_locals_mse")
    }
    regression = {
        (name, 1): TermDefinition(
            lambda spec: MaskedRegression(spec.kind),
            Reduction.ADDITIVE,
            space,
            "elements",
            frozenset({TargetSource.RAW}),
        )
        for name, space in (("raw_mse", "scalar"), ("raw_mae", "scalar"), ("raw_bce", "binary"))
    }
    return {
        **agreement,
        **regression,
        ("latent_mae", 1): TermDefinition(
            lambda _: SparseLatentMAE(),
            Reduction.ADDITIVE,
            "latent",
            "queries",
            frozenset({TargetSource.ONLINE_DETACHED, TargetSource.EMA, TargetSource.FROZEN}),
        ),
    }


class MaskedRegression(nn.Module):
    """An element-counted continuous or binary loss with detached target evidence."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def additive(self, predicted, target, valid):
        """Select eligible scalar elements before computing any residual."""
        if predicted.shape != target.shape or valid.dtype != torch.bool:
            raise ValueError(
                "regression requires equivalent output and target layouts with validity"
            )
        if valid.shape == predicted.shape[:1] and predicted.ndim > 1:
            valid = valid.reshape((-1,) + (1,) * (predicted.ndim - 1)).expand_as(predicted)
        if valid.shape != predicted.shape:
            raise ValueError("regression validity must name every row or scalar element")
        predicted = loss_precision(predicted[valid])
        target = loss_precision(target.detach()[valid])
        if self.kind == "raw_bce":
            total = nn.functional.binary_cross_entropy_with_logits(
                predicted, target, reduction="sum"
            )
        else:
            residual = predicted - target
            total = (residual.square() if self.kind == "raw_mse" else residual.abs()).sum()
        return LocalSumAndCount(total, valid.sum())
