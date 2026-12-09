# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Encoder-independent joint embedding prediction using bidirectional Core blocks."""

from collections import defaultdict

import torch
from torch import nn
from torch.func import functional_call

from megatron.core.models.jepa.packing import SegmentedTokens, run_block
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_block import TransformerBlock


def _ema_state(module):
    state = dict(module.named_parameters())
    for name, value in module.named_buffers():
        path, _, leaf = name.rpartition(".")
        if leaf not in module.get_submodule(path)._non_persistent_buffers_set:
            state[name] = value
    return state


@torch.no_grad()
def copy_ema_state(online_encoder, target_encoder, momentum):
    """Update matching persistent parameters and buffers on local FP32 EMA shards."""
    online = _ema_state(online_encoder)
    targets = _ema_state(target_encoder)
    if online.keys() != targets.keys():
        raise ValueError("encoder and EMA state keys differ")
    groups = defaultdict(list)
    for name, target in targets.items():
        src = online[name]
        if src.shape != target.shape:
            raise ValueError(f"shard shape mismatch for {name}")
        if target.is_floating_point() and target.dtype != torch.float32:
            raise ValueError(f"EMA lost FP32 precision: {name}")
        groups[target.device, target.dtype, src.dtype].append((target, src))
    for (_, dtype, src_dtype), pairs in groups.items():
        if not dtype.is_floating_point or momentum == 0:
            dst, src = zip(*pairs)
            torch._foreach_copy_(dst, src)
            continue
        # Cast only local source shards. Bound temporary FP32 storage to 16 MiB
        # per group or one larger parameter, including on the distributed optimizer.
        dst, src, cast_bytes = [], [], 0
        for target, online_value in pairs:
            extra = 0 if src_dtype == dtype else target.nbytes
            if dst and cast_bytes + extra > 16 * 1024**2:
                torch._foreach_lerp_(dst, src, 1 - momentum)
                dst, src, cast_bytes = [], [], 0
            dst.append(target)
            src.append(online_value.float())
            cast_bytes += extra
        torch._foreach_lerp_(dst, src, 1 - momentum)


class Predictor(MegatronModule):
    """Predict a whole public query grid, including its currently unsupervised coordinates."""

    def __init__(self, config, layer_spec, *, encoder_width, query_width, pg_collection) -> None:
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        self.context = nn.Linear(encoder_width, config.hidden_size)
        self.query = nn.Linear(query_width, config.hidden_size)
        self.block = TransformerBlock(config, layer_spec, pg_collection=pg_collection)
        self.output = nn.Linear(config.hidden_size, encoder_width)

    def forward(self, context, queries):
        """Predict a latent for every query alongside its own window context."""
        if isinstance(context, SegmentedTokens):
            if not isinstance(queries, SegmentedTokens) or context.layout != queries.layout:
                raise ValueError("context and queries require matching attention layouts")
            ctx = self.context(context.values).split(context.lengths)
            qry = self.query(queries.values.to(self.query.weight.dtype)).split(queries.lengths)
            windows = [torch.cat((c, q)) for c, q in zip(ctx, qry, strict=True)]
            lengths = tuple(len(window) for window in windows)
            combined = SegmentedTokens(torch.cat(windows), lengths, context.layout)
            encoded = combined.transform(self.block).split(lengths)
            return self.output(torch.cat([h[n:] for h, n in zip(encoded, context.lengths)]))
        q = self.query(queries.to(self.query.weight.dtype))
        h = torch.cat((self.context(context), q))
        if len(h) == 0:
            h = torch.cat((h, h.new_zeros(1, h.size(-1))))
        padding = torch.zeros((1, 1, 1, len(h)), dtype=torch.bool, device=h.device)
        out = run_block(self.block, h[:, None, :].contiguous(), padding)[:, 0, :]
        return self.output(out[len(context) : len(context) + len(q)])


class JointEmbeddingModel(JepaModule):
    """Online encoder, predictor and frozen FP32 target. Only the loss joins supervision."""

    def __init__(self, config, encoder_factory, predictor, *, pg_collection, momentum=0.99) -> None:
        super().__init__(config)
        if pg_collection is None:
            raise ValueError("explicit process groups required")
        self.momentum_steps = 0
        if isinstance(momentum, dict):
            if set(momentum) != {"version", "start", "end", "updates"} or momentum["version"] != 1:
                raise ValueError("unknown EMA schedule version or fields")
            start, end, steps = momentum["start"], momentum["end"], momentum["updates"]
            if not 0 <= start <= end < 1 or type(steps) is not int or steps <= 0:
                raise ValueError("invalid linear EMA schedule")
            self.momentum, self.momentum_end, self.momentum_steps = start, end, steps
        else:
            if not 0 <= momentum < 1:
                raise ValueError("EMA momentum must be in [0,1)")
            self.momentum = momentum
        self.pg_collection = pg_collection
        self.online = encoder_factory()
        self.predictor = predictor
        self.target_ema = encoder_factory()
        if self.online is self.target_ema or set(self.online.parameters()) & set(
            self.target_ema.parameters()
        ):
            raise ValueError(
                "encoder factory must create independent online and teacher parameters"
            )
        self.target_ema.float().requires_grad_(False).eval()
        for x in (*self.target_ema.parameters(), *self.target_ema.buffers()):
            if x.is_floating_point():
                mark_keep_in_fp32(x)
        self.register_buffer("committed_updates", torch.tensor(-1, dtype=torch.int64))

    def set_input_tensor(self, input_tensor):
        """Accept the first-stage placeholder supplied by the ordinary Core schedule."""
        if any(
            t is not None
            for t in (input_tensor if isinstance(input_tensor, list) else [input_tensor])
        ):
            raise ValueError("this dense encoder expects PP=1")

    def train(self, mode=True):
        super().train(mode)
        self.target_ema.eval()
        return self

    _ema_state = staticmethod(_ema_state)

    @torch.no_grad()
    def _copy_online(self, momentum):
        copy_ema_state(self.online, self.target_ema, momentum)

    def _shard_layout(self, module):
        if not hasattr(module, "sharded_state_dict"):
            return None
        shards = module.sharded_state_dict(metadata={"dp_cp_group": self.pg_collection.dp_cp})
        return {
            name: (
                shard.key,
                getattr(shard, "global_shape", None),
                getattr(shard, "global_offset", None),
                getattr(shard, "axis_fragmentations", None),
            )
            for name, shard in shards.items()
            if hasattr(shard, "key")
        }

    @torch.no_grad()
    def initialize_from_online(self):
        """Bootstrap once after trainable replica synchronization; preserve restored state."""
        if self._shard_layout(self.online) != self._shard_layout(self.target_ema):
            raise ValueError("online and teacher shard names, shapes or global offsets differ")
        if self.committed_updates.item() < 0:
            self._copy_online(0)
            self.committed_updates.zero_()

    @torch.no_grad()
    def update_after_success(self):
        """Apply EMA exactly once at the trainer's successful-step callback."""
        momentum = self.momentum
        if self.momentum_steps:
            fraction = min(int(self.committed_updates) / self.momentum_steps, 1.0)
            momentum += (self.momentum_end - momentum) * fraction
        self._copy_online(momentum)
        self.committed_updates.add_(1)

    def encode(self, view):
        """Encode admissible evidence with the trainable student."""
        return self.online(view)

    def predict(self, context, queries):
        """Map encoded context and public query coordinates to latent predictions."""
        return self.predictor(context, queries)

    @torch.no_grad()
    def target(self, view):
        """Evaluate the FP32 EMA teacher in the online encoder compute dtype."""
        # The registered target is the sole checkpoint copy. Cast only the forward values.
        named = dict(self.online.named_parameters())
        weights = {n: t.to(named[n].dtype) for n, t in self.target_ema.named_parameters()}
        return functional_call(self.target_ema, weights, (view,))

    def forward(self, context, queries, teacher):
        """Return scheduled predictions and detached teacher rows to the sparse objective."""
        pred = self.predict(self.encode(context), queries)
        target = self.target(teacher)
        return pred, target.values if isinstance(target, SegmentedTokens) else target
