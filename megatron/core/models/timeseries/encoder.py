# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Ordered continuous patches projected into a bidirectional Core TransformerBlock."""

from collections import defaultdict
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.models.jepa.packing import SegmentedTokens, run_block
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.transformer.module import mark_keep_in_fp32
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

    def to(self, device):
        """Transfer one unpartitioned public view to a receiver's device."""
        return replace(
            self,
            **{
                name: getattr(self, name).to(device)
                for name in ("slots", "geometry", "channel", "modality")
            },
        )


class FP32OutputLayerNorm(nn.LayerNorm):
    """Reduce replicated affine gradients in FP32 while emitting the input dtype."""

    def __init__(self, *, config, hidden_size, eps):
        if config.normalization != "LayerNorm":
            raise ValueError("FP32 context projection precision requires LayerNorm")
        super().__init__(hidden_size, eps=eps)
        self.zero_centered = config.layernorm_zero_centered_gamma
        if self.zero_centered:
            nn.init.zeros_(self.weight)
        for parameter in self.parameters():
            mark_keep_in_fp32(parameter)
            parameter.sequence_parallel = config.sequence_parallel

    def forward(self, inputs):
        weight = self.weight + 1 if self.zero_centered else self.weight
        return F.layer_norm(inputs.float(), self.normalized_shape, weight, self.bias, self.eps).to(
            inputs.dtype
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
        self.fp32_replicated = False
        self.slot_output_dtype = None

    def keep_replicated_gradients_in_fp32(self):
        """Keep embeddings and normalization precise until context gradients are merged."""
        for module in (self.channel, self.modality, self.norm):
            for parameter in module.float().parameters():
                mark_keep_in_fp32(parameter)
        self.fp32_replicated = True

    def keep_slot_parameters_in_fp32(self, output_dtype):
        """Accumulate slot projection gradients in FP32 while keeping the activation dtype."""
        for parameter in self.slots.float().parameters():
            mark_keep_in_fp32(parameter)
        self.slot_output_dtype = output_dtype

    def forward(self, view):
        """Project ordered observation slots, time geometry and channel identity."""
        slot_dtype = self.slots[0].weight.dtype
        dtype = self.slot_output_dtype or slot_dtype
        projected = self.slots(view.slots.flatten(1).to(slot_dtype)).to(dtype)
        geometry = self.geometry(view.geometry.to(self.geometry.weight.dtype)).to(dtype)
        values = projected + geometry
        channel = self.channel(view.channel)
        values = values + (channel.to(dtype) if self.fp32_replicated else channel)
        modality = self.modality(view.modality)
        if self.fp32_replicated:
            # CUDA LayerNorm requires the activation dtype to match its affine parameters.
            return self.norm((values + modality.to(dtype)).float()).to(dtype)
        return self.norm(values + modality)


class TemporalEncoder(JepaModule):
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

    def __init__(
        self,
        config,
        layer_spec,
        *,
        causal,
        batch_views=False,
        context_fp32_replicated=False,
        context_fp32_projections=False,
        context_fp32_slots=False,
        context_fp32_affines=False,
        **kwargs,
    ):
        super().__init__(config, layer_spec, **kwargs)
        self.causal = causal
        self.batch_views = batch_views
        if context_fp32_replicated and self.embedding is not None:
            self.embedding.keep_replicated_gradients_in_fp32()
        if context_fp32_projections and self.embedding is not None:
            for parameter in self.embedding.geometry.float().parameters():
                mark_keep_in_fp32(parameter)
        if context_fp32_slots and self.embedding is not None:
            dtype = torch.float32 if context_fp32_affines else config.params_dtype
            self.embedding.keep_slot_parameters_in_fp32(dtype)
        if causal and self.embedding is not None:
            self.summary = nn.Parameter(torch.empty(1, config.hidden_size))
            nn.init.trunc_normal_(self.summary, std=0.02)
            if context_fp32_affines:
                mark_keep_in_fp32(self.summary)

    def _causal_input(self, data):
        hidden = self.embedding(data.encoded)
        if len(data.ticks) != len(hidden) or any(tick > data.origin for tick in data.ticks):
            raise ValueError("causal token visibility exceeds the public prefix")
        mask = prefix_attention_mask(data.ticks, data.origin, device=hidden.device)
        return torch.cat((hidden, self.summary)), mask

    def stage(self, view, activation=None, *, final):
        """Transform one temporal view on its assigned fixed pipeline stage."""
        from megatron.core.models.jepa.multiview import Encoding

        data = view.payload
        if self.causal:
            if activation is None:
                hidden, mask = self._causal_input(data)
            else:
                if len(activation) != len(data.ticks) + 1:
                    raise ValueError("causal pipeline activation has inconsistent rows")
                hidden = activation
                mask = prefix_attention_mask(data.ticks, data.origin, device=hidden.device)
            rows = run_block(self.block, hidden[:, None].contiguous(), mask)[:, 0]
            return Encoding(rows[:-1], rows[-1]) if final else rows
        rows = super().forward(data.encoded if activation is None else activation)
        return Encoding(rows, rows.mean(dim=0)) if final else rows

    def forward(self, view):
        """Encode only admissible slots with the configured readout visibility."""
        from megatron.core.models.jepa.multiview import Encoding

        data = view.payload
        if not self.causal:
            group = self.pg_collection.cp
            if group is not None and group.size() > 1:
                from megatron.core.models.jepa.context import ContextLayout, pool_context

                layout = ContextLayout(len(data.encoded.channel), group, data.encoded.slots.device)
                local = super().forward(layout.view(data.encoded))
                semantic = layout.local[layout.owner == group.rank()]
                rows = local.index_select(0, layout.long(semantic))
                # Match the dense mean's output dtype after summing in FP32.
                return Encoding(rows, pool_context(local, layout)[0].to(local.dtype))
            tokens = super().forward(data.encoded)
            return Encoding(tokens, tokens.mean(dim=0))
        sequence, mask = self._causal_input(data)
        tokens = run_block(self.block, sequence[:, None].contiguous(), mask)[:, 0]
        return Encoding(tokens[:-1], tokens[-1])

    def encode_batch(self, views):
        """Use independent segments or equal-length causal batches for several views."""
        from megatron.core.models.jepa.multiview import Encoding

        if not self.batch_views or len(views) < 2:
            return tuple(self(view) for view in views)
        if not self.causal:
            features = EncodedViewInput.concatenate(
                [view.payload.encoded for view in views], "auto"
            )
            tokens = super().forward(features).split()
            return tuple(Encoding(rows, rows.mean(dim=0)) for rows in tokens)
        groups = defaultdict(list)
        for index, view in enumerate(views):
            groups[len(view.payload.ticks)].append((index, view.payload))
        output = [None] * len(views)
        for group in groups.values():
            sequences, masks = zip(*(self._causal_input(data) for _, data in group), strict=True)
            hidden = run_block(self.block, torch.stack(sequences, dim=1), torch.cat(masks))
            for lane, (index, _) in enumerate(group):
                output[index] = Encoding(hidden[:-1, lane], hidden[-1, lane])
        return tuple(output)
