# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Window-local bidirectional attention over flattened tokens with independent stream layouts."""

from dataclasses import dataclass
from itertools import accumulate

import torch
from torch.nn.utils.rnn import pad_sequence

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnBackend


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
            return block(h[:, None, :], attention_mask=padding)[:0, 0]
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
            params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=offsets,
                cu_seqlens_kv=offsets,
                cu_seqlens_q_padded=offsets,
                cu_seqlens_kv_padded=offsets,
                max_seqlen_q=max(active),
                max_seqlen_kv=max(active),
                pad_between_seqs=False,
            )
            return block(h[:, None, :].contiguous(), attention_mask=None, packed_seq_params=params)[
                :, 0
            ]
        lengths = torch.tensor(active, device=h.device)
        padded = pad_sequence(h.split(active, dim=0))
        padding = torch.arange(max(active), device=h.device)[None, :] >= lengths[:, None]
        out = block(padded.contiguous(), attention_mask=padding[:, None, None, :])
        return torch.cat([out[:n, i] for i, n in enumerate(active)], dim=0)
