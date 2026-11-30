# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fixed-size two-stream transport for non-interleaved temporal pipeline stages."""

import torch
from torch.nn.functional import pad

from megatron.core.models.jepa.model import JointEmbeddingModel


def envelope(first, second, capacity):
    """Pack independently bounded row streams for the fixed-shape Core P2P schedule."""
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]:
        raise ValueError("pipeline streams must have equal feature width")
    if max(len(first), len(second)) > capacity:
        raise ValueError("pipeline stream exceeds declared transport capacity")
    a = pad(first, (0, 0, 0, capacity - len(first)))
    b = pad(second, (0, 0, 0, capacity - len(second)))
    # The pipeline schedule pseudo-deallocates this allocation after the send.
    return torch.cat((a.unsqueeze(1), b.unsqueeze(1)), dim=0)


def received(tensor, capacity, n_first, n_second):
    """Recover the two semantic views of a received padded activation."""
    if (
        tensor is None
        or tensor.ndim != 3
        or tensor.shape[:2] != (2 * capacity, 1)
        or not 0 <= n_first <= capacity
        or not 0 <= n_second <= capacity
    ):
        raise ValueError("invalid temporal pipeline envelope or stream lengths")
    return tensor[:n_first, 0], tensor[capacity : capacity + n_second, 0]


class PipelineJointEmbeddingModel(JointEmbeddingModel):
    """Each stage owns its online and EMA layers. Only the last stage owns a predictor."""

    def __init__(self, *args, capacity, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity = capacity
        self.incoming = None

    def set_input_tensor(self, input_tensor):
        if isinstance(input_tensor, list):
            (input_tensor,) = input_tensor
        self.incoming = input_tensor

    def sharded_state_dict(self, prefix="", *args, **kwargs):
        shards = super().sharded_state_dict(prefix, *args, **kwargs)
        # Lifecycle buffers are replicated across stages; take a single checkpoint writer.
        for shard in shards.values():
            if getattr(shard, "key", None) in (
                prefix + "committed_updates",
                prefix + "input_contract",
            ):
                replica = shard.replica_id
                replica = replica if isinstance(replica, tuple) else (replica,)
                shard.replica_id = (*replica, self.pg_collection.pp.rank())
        return shards

    def forward(self, context, queries, teacher, *, stream_lengths=None):
        if self.pg_collection.pp.rank() == 0:
            student = self.online(context)
            target = self.target(teacher)
            return envelope(student, target.detach(), self.capacity), None
        if stream_lengths is None:
            stream_lengths = (len(context.channel), len(teacher.channel))
        ctx, tgt = received(self.incoming, self.capacity, *stream_lengths)
        # Detach before the teacher stage. The predictor can only access student rows.
        return self.predict(self.online(ctx), queries), self.target(tgt.detach())
