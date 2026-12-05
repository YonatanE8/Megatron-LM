# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Window-local bidirectional attention over flattened tokens with independent stream layouts."""

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch.nn.utils.rnn import pad_sequence

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import AttnBackend


def run_block(block, hidden, mask, packed=None):
    """Keep replicated frontend/head gradients while Core shards the Transformer sequence."""
    if not block.config.sequence_parallel:
        return block(hidden, attention_mask=mask, packed_seq_params=packed)
    group = block.tp_group
    length = hidden.size(0)
    padding = -length % group.size()
    if padding:
        if packed is not None:
            raise ValueError("packed physical layout must be divisible by the tensor group")
        hidden = torch.cat((hidden, hidden.new_zeros(padding, *hidden.shape[1:])), dim=0)
        if mask.size(-2) == 1:
            mask = torch.nn.functional.pad(mask, (0, padding), value=True)
        else:
            mask = torch.nn.functional.pad(mask, (0, padding, 0, padding), value=True)
            rows = torch.arange(length, length + padding, device=mask.device)
            mask[..., rows, rows] = False
    local = scatter_to_sequence_parallel_region(hidden.contiguous(), group=group)
    encoded = block(local, attention_mask=mask, packed_seq_params=packed)
    return gather_from_sequence_parallel_region(
        encoded, tensor_parallel_output_grad=False, group=group
    )[:length]


@dataclass(frozen=True)
class SegmentedTokens:
    """Contiguous rows in window order. Empty segments retain their position in lengths."""

    values: torch.Tensor
    lengths: tuple[int, ...]
    layout: str

    def __post_init__(self):
        if (
            self.values.ndim != 2
            or not self.lengths
            or min(self.lengths) < 0
            or sum(self.lengths) != self.values.size(0)
            or sum(self.lengths) >= 2**31
        ):
            raise ValueError("invalid segmented stream dimensions or int32 boundaries")
        if self.layout not in ("padded", "thd", "auto"):
            raise ValueError(f"unknown attention layout {self.layout}")

    def split(self):
        """Return zero-copy per-window views, including empty segments."""
        return self.values.split(self.lengths, dim=0)

    def transform(self, block):
        """Apply a native Core block with independent noncausal attention for each window."""
        active = tuple(n for n in self.lengths if n)
        h = self.values
        if not active:
            # Execute all trainable modules and return a connected empty view to the loss.
            h = torch.cat((h, h.new_zeros(1, h.size(-1))), dim=0)
            padding = torch.zeros((1, 1, 1, 1), device=h.device, dtype=torch.bool)
            return run_block(block, h[:, None, :], padding)[:0, 0]
        backend = block.config.attention_backend
        packable = (
            h.is_cuda
            and h.dtype in (torch.float16, torch.bfloat16)
            and backend in (AttnBackend.auto, AttnBackend.flash, AttnBackend.fused)
        )
        if self.layout == "thd" and not packable:
            raise ValueError("THD requires half precision and a fused or flash attention backend")
        if self.layout == "thd" or (self.layout == "auto" and packable):
            offsets = torch.tensor(
                list(accumulate(active, initial=0)), dtype=torch.int32, device=h.device
            )
            quantum = block.tp_group.size() if block.config.sequence_parallel else 1
            physical = tuple(n + (-n % quantum) for n in active)
            padded_offsets = offsets
            if physical != active:
                h = torch.cat(
                    [
                        torch.nn.functional.pad(segment, (0, 0, 0, p - n))
                        for segment, n, p in zip(h.split(active), active, physical)
                    ]
                )
                padded_offsets = torch.tensor(
                    list(accumulate(physical, initial=0)), dtype=torch.int32, device=h.device
                )
            params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=offsets,
                cu_seqlens_kv=offsets,
                cu_seqlens_q_padded=padded_offsets,
                cu_seqlens_kv_padded=padded_offsets,
                max_seqlen_q=max(active),
                max_seqlen_kv=max(active),
                pad_between_seqs=physical != active,
            )
            out = run_block(block, h[:, None, :].contiguous(), None, params)[:, 0]
            if physical != active:
                out = torch.cat([segment[:n] for segment, n in zip(out.split(physical), active)])
            return out
        lengths = torch.tensor(active, device=h.device)
        padded = pad_sequence(h.split(active, dim=0))
        padding = torch.arange(max(active), device=h.device)[None, :] >= lengths[:, None]
        out = run_block(block, padded.contiguous(), padding[:, None, None, :])
        return torch.cat([out[:n, i] for i, n in enumerate(active)], dim=0)
