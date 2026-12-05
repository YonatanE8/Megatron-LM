# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Trainable public-query heads and read-only detached forward targets."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call


@dataclass(frozen=True)
class ForecastRows:
    """Keyed predictions originating solely from public inputs."""

    keys: tuple
    values: torch.Tensor


class OriginForecastHead(nn.Module):
    """Linear prediction from one prefix, public horizon and channel coordinates."""

    def __init__(self, width, *, channels, embedding_width, horizon_unit, output_shape):
        super().__init__()
        if type(horizon_unit) is not int or horizon_unit < 1:
            raise ValueError("forecast horizon unit must be positive")
        self.channels = {channel: i for i, channel in enumerate(sorted(set(channels)))}
        self.channel = nn.Embedding(len(self.channels), embedding_width)
        self.horizon_unit = horizon_unit
        self.output_shape = tuple(output_shape)
        self.projection = nn.Linear(
            width + embedding_width + 1, int(torch.tensor(output_shape).prod())
        )

    def forward(self, readouts, queries):
        """Select public query/source coordinates independent of joined target validity."""
        keys = tuple(query for query in queries if query.sample in readouts)
        if not keys:
            reference = self.projection.weight
            size = self.projection.out_features
            values = reference.flatten()[:0].reshape(0, size)
        else:
            prefix = torch.stack([readouts[key.sample] for key in keys]).to(
                dtype=self.projection.weight.dtype
            )
            channel_ids = torch.tensor(
                [self.channels[key.coordinate[0]] for key in keys], device=prefix.device
            )
            horizons = prefix.new_tensor([[key.horizon / self.horizon_unit] for key in keys])
            features = torch.cat((prefix, self.channel(channel_ids), horizons), dim=-1)
            values = self.projection(features)
        return ForecastRows(keys, values.reshape(len(keys), *self.output_shape))


@torch.no_grad()
def detached_encoding(encoder, view):
    """Evaluate pre-update weights and private copies of buffers for a latent target."""
    modes = {module: module.training for module in encoder.modules()}
    buffers = {name: buffer.detach().clone() for name, buffer in encoder.named_buffers()}
    parameters = {name: weight.detach() for name, weight in encoder.named_parameters()}
    try:
        encoder.eval()
        return functional_call(encoder, (parameters, buffers), (view,))
    finally:
        for module, training in modes.items():
            module.training = training


class FixedQueryForecastHead(nn.Linear):
    """Map a public prefix directly to one fixed-shape future output."""

    def __init__(self, width, output_shape):
        self.output_shape = tuple(output_shape)
        super().__init__(width, int(torch.tensor(output_shape).prod()))

    def forward(self, readouts, queries):
        keys = tuple(key for key in queries if key.sample in readouts)
        if keys:
            features = torch.stack([readouts[key.sample] for key in keys]).to(self.weight.dtype)
        else:
            features = self.weight.new_empty((0, self.in_features))
        values = super().forward(features)
        return ForecastRows(keys, values.reshape(len(keys), *self.output_shape))
