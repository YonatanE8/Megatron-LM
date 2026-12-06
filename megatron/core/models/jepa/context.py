# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fixed context-parallel layouts and sparse transport for one independent temporal window."""

from dataclasses import replace

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from megatron.core.models.jepa.model import JointEmbeddingModel
from megatron.core.models.multimodal.context_parallel import gather_from_context_parallel_ranks
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.utils import tex


class FP32Attention(nn.Module):
    """Compare dense and partitioned full attention using the same FP32 arithmetic."""

    def __init__(
        self,
        *,
        config,
        layer_number,
        attn_mask_type,
        attention_type,
        cp_comm_type,
        softmax_scale,
        pg_collection,
    ):
        super().__init__()
        if (
            attention_type != "self"
            or config.attention_dropout
            or config.num_query_groups != config.num_attention_heads
            or config.window_size is not None
        ):
            raise ValueError("FP32 attention requires ungrouped self-attention without dropout or sliding windows")
        self.group = pg_collection.cp
        self.scale = softmax_scale

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        attn_mask_type,
        attention_bias,
        packed_seq_params,
    ):
        packed = packed_seq_params is not None
        explicit_mask = not packed and attention_mask is not None
        if attention_bias is not None or not (
            attn_mask_type in (AttnMaskType.no_mask, AttnMaskType.padding)
            or (explicit_mask and attn_mask_type == AttnMaskType.arbitrary)
        ):
            raise ValueError("FP32 attention requires padding or an explicit dense mask")
        if packed:
            if (
                packed_seq_params.qkv_format != "thd"
                or packed_seq_params.cu_seqlens_kv.numel() != 2
                or self.group.size() != 2
                or attention_mask is not None
                or query.size(0) % 2
            ):
                raise ValueError("FP32 context attention requires one fixed CP2 sequence")
            local = torch.stack((key.float(), value.float()), dim=1).unsqueeze(0)
            gathered = gather_from_context_parallel_ranks(local, 0, cp_group=self.group)[0]
            chunks = gathered.unflatten(0, (2, 2, query.size(0) // 2))
            ordered = torch.cat((chunks[:, 0].flatten(0, 1), chunks.flip(0)[:, 1].flatten(0, 1)))
            logical = int(packed_seq_params.cu_seqlens_kv[-1])
            key, value = ordered[:logical].unbind(1)
            query, key, value = (tensor.unsqueeze(1) for tensor in (query, key, value))
        mask = None if attention_mask is None else ~attention_mask
        with torch.autocast(query.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            output = F.scaled_dot_product_attention(
                query.permute(1, 2, 0, 3).float(),
                key.permute(1, 2, 0, 3).float(),
                value.permute(1, 2, 0, 3).float(),
                attn_mask=mask,
                scale=self.scale,
            )
        hidden = output.permute(2, 0, 1, 3).flatten(2).to(query.dtype).contiguous()
        return hidden[:, 0] if packed else hidden


class ContextLayout:
    """TE's two-chunk zigzag partition with separate logical/physical lengths and row owners."""

    def __init__(self, rows, group, device):
        self.rows, self.group, self.device = rows, group, device
        size = group.size()
        effective = max(1, rows)
        chunk = (effective + 2 * size - 1) // (2 * size)
        self.physical = chunk * 2 * size
        if rows < 0 or self.physical >= 2**31:
            raise ValueError("context-parallel stream exceeds int32 boundaries")
        logical = torch.tensor([0, effective], dtype=torch.int32, device=device)
        physical = torch.tensor([0, self.physical], dtype=torch.int32, device=device)
        self.params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=logical,
            cu_seqlens_kv=logical,
            cu_seqlens_q_padded=physical,
            cu_seqlens_kv_padded=physical,
            max_seqlen_q=self.physical,
            max_seqlen_kv=self.physical,
            pad_between_seqs=self.physical != effective,
        )
        self.indices = tex.thd_get_partitioned_indices(physical, self.physical, size, group.rank())
        # Metadata for sparse exchanges is known before attention and has no hidden dimension.
        indices = np.arange(rows, dtype=np.int64)
        chunks = indices // chunk
        self.owner = np.minimum(chunks, 2 * size - 1 - chunks)
        self.local = indices % chunk + (chunks >= size) * chunk
        self.local_capacity = 2 * chunk

    def index(self, values):
        """Gather raw features using the same TE partition indices consumed by attention."""
        shape = (self.physical - self.rows, *values.shape[1:])
        return torch.cat((values, values.new_zeros(shape)), dim=0).index_select(0, self.indices)

    def owned_token_rows(self, token_rows):
        """Return label positions owned here and the corresponding local hidden rows."""
        owner = self.long(self.owner).index_select(0, token_rows)
        positions = torch.nonzero(owner == self.group.rank(), as_tuple=True)[0]
        local = self.long(self.local).index_select(0, token_rows.index_select(0, positions))
        return positions, local

    def view(self, features):
        """Partition all feature columns using the attention row ownership map."""
        return replace(
            features,
            **{
                name: self.index(getattr(features, name))
                for name in ("slots", "geometry", "channel", "modality")
            },
            context_layout=self,
        )

    def run(self, block, local):
        """Apply the bidirectional block on the locally owned physical rows."""
        return block(
            local[:, None, :].contiguous(), attention_mask=None, packed_seq_params=self.params
        )[:, 0]

    def long(self, rows):
        """Place integer row indices on the process-local device."""
        return torch.as_tensor(rows, device=self.device, dtype=torch.long)


def route_rows(values, source, source_rows, destination, destination_rows):
    """Exchange only requested rows. Backward sums all uses of a repeated source index."""
    src, dst = np.asarray(source_rows, dtype=np.int64), np.asarray(destination_rows, dtype=np.int64)
    if (
        src.ndim != 1
        or src.shape != dst.shape
        or np.any(src < 0)
        or np.any(src >= source.rows)
        or np.any(dst < 0)
        or np.any(dst >= destination.rows)
    ):
        raise ValueError("invalid sparse context-parallel row correspondence")
    group = source.group
    if destination.group is not group:
        raise ValueError("sparse row layouts must use the same context-parallel group")
    rank, size = group.rank(), group.size()
    send = [
        np.flatnonzero((source.owner[src] == rank) & (destination.owner[dst] == p))
        for p in range(size)
    ]
    receive = [
        np.flatnonzero((source.owner[src] == p) & (destination.owner[dst] == rank))
        for p in range(size)
    ]
    outgoing = values.index_select(0, source.long(source.local[src[np.concatenate(send)]]))
    incoming = all_to_all(group, outgoing, list(map(len, receive)), list(map(len, send)))
    return incoming.index_select(0, source.long(np.argsort(np.concatenate(receive))))


def pool_context(rows, layout):
    """Pool only semantic rows in FP32 and return gradients from the unique sequence-label owner."""
    local = layout.local[layout.owner == layout.group.rank()]
    selected = rows.index_select(0, layout.long(local))
    sums = selected.float().sum(0)[None, None, :]
    combined = gather_from_context_parallel_ranks(sums, 0, cp_group=layout.group).sum(dim=1)
    count = torch.tensor(len(local), dtype=torch.int64, device=rows.device)
    dist.all_reduce(count, group=layout.group)
    return combined / count.clamp_min(1)


class ContextJointEmbeddingModel(JointEmbeddingModel):
    """Route student rows to the predictor layout and predict on query owners."""

    def forward(self, context, queries, teacher):
        group, device = self.pg_collection.cp, queries.device
        c = ContextLayout(len(context.channel), group, device)
        t = ContextLayout(len(teacher.channel), group, device)
        p = ContextLayout(c.rows + len(queries), group, device)
        student = self.online(c.view(context))
        shadow = self.target(t.view(teacher))
        ctx_rows = np.arange(c.rows)
        routed = route_rows(self.predictor.context(student), c, ctx_rows, p, ctx_rows)
        c_local = p.local[: c.rows][p.owner[: c.rows] == group.rank()]
        q_ids = np.flatnonzero(p.owner[c.rows :] == group.rank())
        q_local = p.local[c.rows + q_ids]
        q = self.predictor.query(
            queries.index_select(0, p.long(q_ids)).to(self.predictor.query.weight.dtype)
        )
        stream = q.new_zeros(p.local_capacity, q.shape[-1]).index_copy(0, p.long(c_local), routed)
        stream = stream.index_copy(0, p.long(q_local), q)
        output = p.run(self.predictor.block, stream)
        return self.predictor.output(output.index_select(0, p.long(q_local))), shadow


def align_context_targets(teacher, alignment, context_count, query_count, teacher_count, group):
    """Join eligible teacher rows to prediction owners after all scheduled queries have run."""
    p = ContextLayout(context_count + query_count, group, teacher.device)
    t = ContextLayout(teacher_count, group, teacher.device)
    predictions, teachers, owners = (v.detach().cpu().numpy() for v in alignment)
    scheduled = context_count + predictions
    destinations = scheduled[owners]
    matched = route_rows(teacher.detach(), t, teachers, p, destinations)
    owned = p.owner[scheduled] == group.rank()
    local_q = np.flatnonzero(p.owner[context_count:] == group.rank())
    p_idx = np.searchsorted(local_q, predictions[owned])
    inverse = np.searchsorted(np.flatnonzero(owned), owners[p.owner[destinations] == group.rank()])
    indices = p.long(p_idx), p.long(np.arange(len(inverse))), p.long(inverse)
    return matched, indices


def document_causal_edges(documents, ticks, readouts, *, window=None, allow_readout_self=False):
    """Compute same-document causal edges on absolute token ticks."""
    if (
        documents.ndim != 1
        or ticks.shape != documents.shape
        or readouts.shape != ticks.shape
        or documents.dtype != torch.int64
        or ticks.dtype != torch.int64
        or readouts.dtype != torch.bool
    ):
        raise ValueError("causal edges require typed document, tick and readout vectors")
    if window is not None and (
        type(window) is not int or not 0 < window <= torch.iinfo(torch.int64).max
    ):
        raise ValueError("context causal window must be a positive int64")
    same_document = documents[:, None] == documents[None, :]
    latest = ticks[:, None]
    earlier = ticks[None, :]
    allowed = same_document & (earlier <= latest) & ~readouts[None, :]
    if window is not None:
        first_tick = torch.iinfo(torch.int64).min
        underflow = latest < first_tick + window
        allowed &= underflow | (earlier > latest.clamp_min(first_tick + window) - window)
    if allow_readout_self:
        allowed |= torch.diag(readouts)
    return allowed


def owned_document_means(values, document_ids, owners, group):
    """Pool disjoint context rows and expose labels exactly once per document."""
    if (
        values.ndim != 2
        or document_ids.shape != values.shape[:1]
        or document_ids.dtype != torch.long
    ):
        raise ValueError("context readouts require one integer document per token row")
    n = len(owners)
    if n < 1 or any(type(owner) is not int or not 0 <= owner < group.size() for owner in owners):
        raise ValueError("every context-parallel readout requires a unique valid owner")
    if (document_ids < 0).any() or (document_ids >= n).any():
        raise ValueError("context token has an unknown document")
    from torch.distributed.nn.functional import all_reduce

    membership = document_ids == torch.arange(n, device=values.device)[:, None]
    sums = torch.stack([values[select].float().sum(dim=0) for select in membership])
    counts = membership.sum(dim=1)
    pooled = all_reduce(sums, group=group)
    dist.all_reduce(counts, group=group)
    select = torch.tensor(owners, dtype=torch.long, device=values.device) == group.rank()
    return pooled[select] / counts[select, None].clamp_min(1), counts[select]
