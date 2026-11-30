# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Supervised prediction at visible tokens, on whole windows or on a public forecast grid."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from megatron.core.models.jepa.context import ContextLayout, pool_context
from megatron.core.transformer.module import MegatronModule


class TemporalHead(MegatronModule):
    """Affine prediction from a compact prefix, visible rows or horizon/channel features."""

    def __init__(
        self, config, encoder, *, mode, granularity, outputs, horizon_width, pg_collection
    ):
        super().__init__(config)
        if mode not in ("full", "frozen") or granularity not in ("sequence", "token", "forecast"):
            raise ValueError("unknown head policy")
        self.pg_collection = pg_collection
        self.encoder = encoder
        self.frozen = mode == "frozen"
        self.granularity = granularity
        width = config.hidden_size
        self.head = nn.Linear(
            2 * width + horizon_width if granularity == "forecast" else width, outputs
        )
        if self.frozen:
            self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def set_input_tensor(self, input_tensor):
        """Accept the single-stage schedule input placeholder."""
        if any(
            t is not None
            for t in (input_tensor if isinstance(input_tensor, list) else [input_tensor])
        ):
            raise ValueError("dense supervised head expects PP1")

    def forward(self, prefix, query_channels=None, horizons=None, token_rows=None):
        """Apply the fitted affine head to each owned label or forecast query."""
        cp = getattr(self.pg_collection, "cp", None)
        layout = None
        if cp is not None and cp.size() > 1:
            layout = ContextLayout(len(prefix.channel), cp, prefix.channel.device)
            prefix = layout.view(prefix)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            h = self.encoder(prefix)
            channel = (
                self.encoder.embedding.channel(query_channels)
                if self.granularity == "forecast"
                else None
            )
        if self.granularity == "token":
            if token_rows is None:
                raise ValueError("a token head requires explicit logical row indices")
            if layout is not None:
                _, token_rows = layout.owned_token_rows(token_rows)
            return self.head(h.index_select(0, token_rows).to(self.head.weight.dtype))
        pooled = (
            pool_context(h, layout)
            if layout is not None
            else h.float().sum(0, keepdim=True) / max(1, len(h))
        )
        if self.granularity == "forecast":
            x = torch.cat((pooled.expand(len(channel), -1), channel, horizons), dim=-1)
        else:
            x = pooled
        return self.head(x.to(self.head.weight.dtype))


class PipelineTemporalHead(TemporalHead):
    """Fit a forecast head on the last stage of a fixed two-stage encoder."""

    def __init__(self, *args, capacity, num_channels, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity = capacity
        self.incoming = None
        group = self.pg_collection.pp
        self.pre_process = group.rank() == 0
        self.post_process = not self.pre_process
        forecast = self.granularity == "forecast"
        self.share_embeddings_and_output_weights = forecast and not self.frozen
        if self.pre_process:
            del self.head
        elif forecast:
            self.query_channel = nn.Embedding(num_channels, self.config.hidden_size)
            self.query_channel.requires_grad_(not self.frozen)
        if forecast:
            weight = self.shared_embedding_or_output_weight()
            weight.shared_embedding = True
            if not self.pre_process:
                weight.shared = True
            with torch.no_grad():
                weight.data = weight.data.to(torch.cuda.current_device())
                dist.broadcast(weight, src=dist.get_global_rank(group, 0), group=group)

    def shared_embedding_or_output_weight(self):
        """Expose the channel table to Core's first/last-stage gradient reduction."""
        return (
            self.encoder.embedding.channel.weight if self.pre_process else self.query_channel.weight
        )

    def set_input_tensor(self, input_tensor):
        if isinstance(input_tensor, list):
            (input_tensor,) = input_tensor
        self.incoming = input_tensor

    def forward(
        self, prefix, query_channels=None, horizons=None, token_rows=None, *, prefix_length=None
    ):
        if prefix_length is None:
            prefix_length = len(prefix.channel)
        forecast = self.granularity == "forecast"
        if not 0 <= prefix_length <= self.capacity:
            raise ValueError("supervised prefix exceeds declared transport capacity")
        if self.pre_process:
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
                h = self.encoder(prefix)
                return F.pad(h.unsqueeze(1), (0, 0, 0, 0, 0, self.capacity - prefix_length))
        rx = self.incoming
        if rx is None or rx.ndim != 3 or rx.shape[:2] != (self.capacity, 1):
            raise ValueError("invalid single-stream supervised pipeline envelope")
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            h = self.encoder(rx[:prefix_length, 0])
            if self.granularity == "token":
                features = h.index_select(0, token_rows)
            else:
                features = h.float().sum(0, keepdim=True) / max(1, len(h))
                if forecast:
                    channel = self.query_channel(query_channels)
                    features = torch.cat(
                        (features.expand(len(channel), -1), channel, horizons), dim=-1
                    )
        if self.frozen:
            # The first stage is waiting for a real gradient message on every microbatch.
            features = features.detach() + rx.narrow(0, 0, 0).sum()
        return self.head(features.to(self.head.weight.dtype))


def supervised_loss_sum(predictions, labels, valid, task):
    """Select visible labels before arithmetic and preserve a zero-gradient edge on empty input."""
    p = predictions[valid].float()
    y = labels[valid]
    if task == "binary":
        total = F.binary_cross_entropy_with_logits(
            p.reshape(-1), y.float().reshape(-1), reduction="sum"
        )
    elif task == "multiclass":
        total = F.cross_entropy(p, y.long().reshape(-1), reduction="sum")
    elif task in ("mae", "mse", "forecast"):
        err = p - y.float().reshape_as(p)
        residual = err.square() if task == "mse" else err.abs()
        total = residual.mean(dim=-1).sum()
    else:
        raise ValueError(f"unknown supervised task {task}")
    count = torch.tensor(len(p), dtype=torch.int32, device=p.device)
    return total, count, {"supervised": (total.detach().double(), count.long())}
