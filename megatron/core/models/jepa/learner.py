# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Shared online view graph with independent evaluation averaging."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from megatron.core.models.jepa.model import JointEmbeddingModel, copy_ema_state
from megatron.core.models.jepa.multiview import EncodedViews, GroupedReadouts, ViewRole
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.transformer.module import mark_keep_in_fp32


@dataclass(frozen=True)
class EvaluationAverage:
    """Encoder-only evaluation average updated on successful optimizer steps."""

    decay: float
    interval: int = 1

    def __post_init__(self):
        if (
            type(self.decay) not in (int, float)
            or not math.isfinite(self.decay)
            or not 0 <= self.decay < 1
            or type(self.interval) is not int
            or self.interval < 1
        ):
            raise ValueError("invalid evaluation average decay or update interval")


class SharedViewLearner(JepaModule):
    """Encode every public view through the same online module."""

    def __init__(
        self,
        config,
        program,
        encoder_factory,
        *,
        projector_factory,
        projection_width,
        readout_width,
        roles,
        head_factories,
        pg_collection,
        evaluation_average=None,
        owns_objectives=True,
    ):
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        self.pg_collection = pg_collection
        self.program = program
        self.roles = tuple(roles)
        if not self.roles or ViewRole.GLOBAL not in self.roles:
            raise ValueError("shared views require at least one global role")
        self.online = encoder_factory()
        self.heads = nn.ModuleDict(
            {name: head_factories[name]() for name in program.heads} if owns_objectives else {}
        )
        self.terms = program.build_terms() if owns_objectives else nn.ModuleDict()
        if owns_objectives and "projected_views" in program.inputs:
            if (
                projector_factory is None
                or type(projection_width) is not int
                or projection_width < 1
                or type(readout_width) is not int
                or readout_width < 1
            ):
                raise ValueError(
                    "projected views require a projector and positive readout and projection widths"
                )
            self.projector = projector_factory()
        else:
            self.projector = None
        self.projection_width = projection_width
        self.readout_width = readout_width
        self.evaluation_average = evaluation_average
        if evaluation_average is not None:
            self.eval_ema = encoder_factory()
            if self.eval_ema is self.online or set(self.online.parameters()) & set(
                self.eval_ema.parameters()
            ):
                raise ValueError("evaluation EMA requires an independent encoder")
            self.eval_ema.float().requires_grad_(False).eval()
            for tensor in (*self.eval_ema.parameters(), *self.eval_ema.buffers()):
                if tensor.is_floating_point():
                    mark_keep_in_fp32(tensor)
            self.register_buffer("committed_updates", torch.tensor(-1, dtype=torch.int64))
            self.register_buffer("eval_average_updates", torch.tensor(0, dtype=torch.int64))

    def set_input_tensor(self, input_tensor):
        """Accept the first-stage placeholder supplied by the normal Core schedule."""
        tensors = input_tensor if isinstance(input_tensor, (list, tuple)) else (input_tensor,)
        if any(tensor is not None for tensor in tensors):
            raise ValueError("dense shared-view model requires PP=1")

    def train(self, mode=True):
        super().train(mode)
        if self.evaluation_average is not None:
            self.eval_ema.eval()
        teacher = getattr(self, "forecast_ema", None)
        if teacher is not None:
            teacher.eval()
        return self

    @torch.no_grad()
    def initialize_from_online(self):
        """Initialize the EMA after replica synchronization, or preserve restored state."""
        if self.evaluation_average is not None and self.committed_updates.item() < 0:
            copy_ema_state(self.online, self.eval_ema, 0)
            self.committed_updates.zero_()

    @torch.no_grad()
    def update_after_success(self):
        """Commit one successful update to the independently scheduled evaluation EMA."""
        if self.evaluation_average is not None:
            self.committed_updates.add_(1)
            if int(self.committed_updates) % self.evaluation_average.interval == 0:
                copy_ema_state(self.online, self.eval_ema, self.evaluation_average.decay)
                self.eval_average_updates.add_(1)

    def encode_views(self, public, *, encoder=None, encode_batch=None):
        """Encode valid views in key order, optionally supplying a batched encoding method."""
        if encoder is None:
            encoder = self.online
        views = tuple(view for view in public.views if view.valid)
        if encode_batch is None:
            encode_batch = getattr(encoder, "encode_batch", None)
        outputs = (
            encode_batch(views)
            if encode_batch is not None
            else tuple(encoder(view) for view in views)
        )
        return EncodedViews(tuple(view.key for view in views), outputs)

    def project_views(self, grouped):
        """Apply the shared projector once to the admitted projector population."""
        values = grouped.values
        batch, views, width = values.shape
        if batch == 0:
            output = values[..., :0].reshape(0, views, self.projection_width)
        else:
            output = self.projector(values.reshape(batch * views, width))
            output = output.reshape(batch, views, self.projection_width)
        return GroupedReadouts(output, grouped.roles)

    def readouts(self, encoded):
        """Group independently admitted views by their stable sample identity."""
        return encoded.group(
            self.roles, anchor=next(self.online.parameters()), width=self.readout_width
        )

    def forward(self, public, *, project=True):
        """Emit online features and optional shared projections, without reading targets."""
        encoded = self.encode_views(public)
        projected = None
        if project and self.projector is not None:
            projected = self.project_views(self.readouts(encoded))
        return encoded, projected


def build_learner(
    config,
    program,
    *,
    encoder_factory,
    pg_collection,
    roles=(),
    projector_factory=None,
    projection_width=None,
    readout_width=None,
    head_factories=None,
    masked_predictor_factory=None,
    momentum=0.99,
    evaluation_average=None,
):
    """Bind a shared-view graph or the existing masked-prediction graph."""
    if masked_predictor_factory is not None:
        if (
            roles
            or program.heads
            or projector_factory is not None
            or evaluation_average is not None
        ):
            raise ValueError("legacy masked binding is reserved for masked-only profiles")
        if program.inputs != ("masked_predictions",):
            raise ValueError("legacy masked binding requires masked predictions")
        return JointEmbeddingModel(
            config,
            encoder_factory,
            masked_predictor_factory(),
            pg_collection=pg_collection,
            momentum=momentum,
        )
    return SharedViewLearner(
        config,
        program,
        encoder_factory,
        projector_factory=projector_factory,
        projection_width=projection_width,
        readout_width=readout_width,
        roles=roles,
        head_factories=head_factories or {},
        pg_collection=pg_collection,
        evaluation_average=evaluation_average,
    )
