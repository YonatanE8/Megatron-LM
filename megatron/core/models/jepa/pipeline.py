# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fixed-size two-stream transport for non-interleaved temporal pipeline stages."""

import torch
from torch.nn.functional import pad

from megatron.core.models.jepa.learner import SharedViewLearner
from megatron.core.models.jepa.model import JointEmbeddingModel
from megatron.core.models.jepa.multiview import EncodedViews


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


class MultiviewEnvelope:
    """A fixed-shape activation tensor carrying independently bounded view streams."""

    def __init__(self, capacities, width):
        self.capacities = tuple(capacities)
        self.width = width
        if (
            not self.capacities
            or any(type(n) is not int or n < 1 for n in self.capacities)
            or type(width) is not int
            or width < 1
            or sum(self.capacities) >= 2**31
        ):
            raise ValueError("invalid multiview pipeline activation bounds")

    def pack(self, streams):
        """Pack live activations without dropping any stream's backward dependence."""
        if len(streams) != len(self.capacities):
            raise ValueError("incorrect number of pipeline activation streams")
        lengths = tuple(len(tensor) for tensor in streams)
        if any(
            not 0 <= length <= capacity or tensor.ndim != 2 or tensor.size(-1) != self.width
            for length, capacity, tensor in zip(lengths, self.capacities, streams, strict=True)
        ):
            raise ValueError("multiview activation exceeds its preflight capacity")
        result = torch.cat(
            [
                pad(tensor, (0, 0, 0, capacity - length))[:, None, :]
                for length, capacity, tensor in zip(lengths, self.capacities, streams, strict=True)
            ]
        )
        return result, lengths

    def unpack(self, received, lengths):
        """Recover labeled streams and return gradients only to their real rows."""
        if (
            received.shape != (sum(self.capacities), 1, self.width)
            or len(lengths) != len(self.capacities)
            or any(
                type(n) is not int or not 0 <= n <= capacity
                for n, capacity in zip(lengths, self.capacities, strict=True)
            )
        ):
            raise ValueError("invalid multiview pipeline envelope or semantic lengths")
        return tuple(
            chunk[:length, 0]
            for chunk, length in zip(received.split(self.capacities), lengths, strict=True)
        )


class PipelineSharedLearner(SharedViewLearner):
    """Own stage-local encoder layers and send one independently bounded stream per view."""

    def __init__(self, config, *args, capacity, pg_collection, **kwargs):
        self.first = pg_collection.pp.rank() == 0
        super().__init__(
            config, *args, pg_collection=pg_collection, owns_objectives=not self.first, **kwargs
        )
        self.pre_process = self.first
        self.post_process = not self.first
        self.share_embeddings_and_output_weights = False
        self.transport = MultiviewEnvelope((capacity,) * len(self.roles), config.hidden_size)
        self.incoming = None

    def set_input_tensor(self, input_tensor):
        if isinstance(input_tensor, (tuple, list)):
            (input_tensor,) = input_tensor
        self.incoming = input_tensor

    def sharded_state_dict(self, prefix="", *args, **kwargs):
        """Write each replicated lifecycle counter from one stage."""
        state = super().sharded_state_dict(prefix, *args, **kwargs)
        replica_keys = {prefix + "accepted_updates", prefix + "unproductive_steps"}
        for shard in state.values():
            if getattr(shard, "key", None) in replica_keys:
                indices = shard.replica_id
                if not isinstance(indices, tuple):
                    indices = (indices,)
                shard.replica_id = (*indices, self.pg_collection.pp.rank())
        return state

    def _view_map(self, public):
        if public.real_count > 1:
            raise ValueError("fixed pipeline supports one public sample per forward")
        by_role = {view.key.ordinal: view for view in public.views}
        slots = tuple(by_role.get(i) for i in range(len(self.roles)))
        lengths = tuple(
            len(view.token_ids) + int(self.online.causal) if view is not None and view.valid else 0
            for view in slots
        )
        if any(n > cap for n, cap in zip(lengths, self.transport.capacities, strict=True)):
            raise ValueError("multiview pipeline preflight capacity exceeded")
        return slots, lengths

    def validate_batch(self, public):
        """Check every stream bound before any peer starts to receive activations."""
        self._view_map(public)

    def encode_stage(self, public):
        """Encode all admitted views and build one live activation tensor."""
        views, lengths = self._view_map(public)
        anchor = next(self.online.parameters())
        streams = tuple(
            (
                self.online.stage(view, final=False)
                if n
                else anchor.flatten()[:0].reshape(0, self.readout_width)
            )
            for view, n in zip(views, lengths, strict=True)
        )
        return self.transport.pack(streams)[0]

    def finish_stage(self, public, tensor):
        """Finish each view independently after receiving its assigned rows."""
        views, lengths = self._view_map(public)
        streams = self.transport.unpack(tensor, lengths)
        present = tuple((v, x) for v, x in zip(views, streams, strict=True) if len(x))
        return EncodedViews(
            tuple(v.key for v, _ in present),
            tuple(self.online.stage(v, x, final=True) for v, x in present),
        )

    def forward(self, public, *, project=False):
        """Use Core's pipeline schedule for live forward and return gradients."""
        if self.first:
            return self.encode_stage(public)
        encoded = self.finish_stage(public, self.incoming)
        if project:
            return encoded, self.project_views(self.readouts(encoded))
        return encoded, None
