# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Ordered continuous patches projected into a bidirectional Core TransformerBlock."""

from dataclasses import dataclass

import torch
from torch import nn

from megatron.core.models.jepa.packing import SegmentedTokens, run_block
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_block import TransformerBlock


@dataclass(frozen=True)
class EncodedViewInput:
    """Dense single-window inputs containing only admissible slots and coordinates."""

    slots: torch.Tensor
    geometry: torch.Tensor
    channel: torch.Tensor
    modality: torch.Tensor
    lengths: tuple[int, ...] | None = None
    layout: str = "padded"
    context_layout: object = None

    @classmethod
    def from_numpy(cls, features, device):
        """Batch and transfer an independently materialized context or teacher view."""
        return cls(
            *(
                torch.as_tensor(x, device=device)
                for x in (features.slots, features.geometry, features.channel, features.modality)
            )
        )

    @classmethod
    def concatenate(cls, views, layout):
        """Combine already-admissible single-window inputs in their scheduled order."""
        fields = ("slots", "geometry", "channel", "modality")
        return cls(
            *(torch.cat([getattr(view, name) for view in views]) for name in fields),
            lengths=tuple(len(view.channel) for view in views),
            layout=layout,
        )


class TemporalPatchEmbedding(nn.Module):
    """Flatten ordered finite slots and add physical-time, channel and modality features."""

    def __init__(self, slot_dim, geometry_dim, channels, modalities, hidden) -> None:
        super().__init__()
        self.slots = nn.Sequential(
            nn.Linear(slot_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.geometry = nn.Linear(geometry_dim, hidden)
        self.channel = nn.Embedding(channels, hidden)
        self.modality = nn.Embedding(modalities, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, view):
        """Project ordered observation slots, time geometry and channel identity."""
        dtype = self.geometry.weight.dtype
        return self.norm(
            self.slots(view.slots.flatten(1).to(dtype))
            + self.geometry(view.geometry.to(dtype))
            + self.channel(view.channel)
            + self.modality(view.modality)
        )


class TemporalEncoder(MegatronModule):
    """Sequence-first continuous encoder for one independent compact recording window."""

    def __init__(
        self,
        config,
        layer_spec,
        *,
        slot_dim,
        geometry_dim,
        channels,
        modalities,
        pg_collection,
        pre_process=True,
        post_process=True,
    ) -> None:
        super().__init__(config=config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        self.pg_collection = pg_collection
        self.embedding = (
            TemporalPatchEmbedding(slot_dim, geometry_dim, channels, modalities, config.hidden_size)
            if pre_process
            else None
        )
        self.block = TransformerBlock(
            config, layer_spec, pg_collection=pg_collection, post_process=post_process
        )

    def forward(self, view):
        """Encode a compact window or independently delimited window segments."""
        x = self.embedding(view) if self.embedding is not None else view
        if isinstance(view, EncodedViewInput) and view.context_layout is not None:
            return view.context_layout.run(self.block, x)
        if isinstance(view, EncodedViewInput) and view.lengths is not None:
            stream = SegmentedTokens(x, view.lengths, view.layout)
            return SegmentedTokens(stream.transform(self.block), stream.lengths, stream.layout)
        length = len(x)
        if length == 0:
            x = torch.cat((x, x.new_zeros((1, x.size(-1)))), dim=0)
        padding = torch.zeros((1, 1, 1, len(x)), dtype=torch.bool, device=x.device)
        return run_block(self.block, x[:, None, :].contiguous(), padding)[:length, 0]


@dataclass(frozen=True)
class PrefixInput:
    """An already-filtered temporal view with exact token visibility ticks."""

    encoded: EncodedViewInput
    ticks: tuple[int, ...]
    origin: int


def prefix_attention_mask(ticks, origin, *, device):
    """Mask later evidence and keep the learned end-of-prefix summary read-only."""
    visibility = torch.tensor((*ticks, origin), dtype=torch.int64, device=device)
    mask = visibility[None, :] > visibility[:, None]
    mask[:-1, -1] = True
    return mask[None, None]


class TemporalPrefixEncoder(TemporalEncoder):
    """Shared-view adapter supporting mean readout or exact physical-time causality."""

    def __init__(self, config, layer_spec, *, causal, **kwargs):
        super().__init__(config, layer_spec, **kwargs)
        self.causal = causal
        if causal:
            self.summary = nn.Parameter(torch.empty(1, config.hidden_size))
            nn.init.trunc_normal_(self.summary, std=0.02)

    def forward(self, view):
        """Encode only admissible slots with the configured readout visibility."""
        from megatron.core.models.jepa.multiview import Encoding

        data = view.payload
        if not self.causal:
            tokens = super().forward(data.encoded)
            return Encoding(tokens, tokens.mean(dim=0))
        hidden = self.embedding(data.encoded)
        if len(data.ticks) != len(hidden) or any(tick > data.origin for tick in data.ticks):
            raise ValueError("causal token visibility exceeds the public prefix")
        mask = prefix_attention_mask(data.ticks, data.origin, device=hidden.device)
        sequence = torch.cat((hidden, self.summary))
        tokens = run_block(self.block, sequence[:, None].contiguous(), mask)[:, 0]
        return Encoding(tokens[:-1], tokens[-1])
