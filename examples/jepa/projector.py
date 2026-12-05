# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Globally synchronized projector normalization without gathering readouts."""

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_reduce

from megatron.core.models.jepa.multiview import GroupedReadouts


def project_global(projector, views, group):
    """Apply logical-batch BN and differentiate through the cross-lane moments."""
    linear, bn, activation, output = projector
    rows = views.values.reshape(-1, views.values.size(-1)).float()
    z = linear(rows)
    if not bn.training:
        projected = output(activation(bn(z)))
        return GroupedReadouts(
            projected.reshape(*views.values.shape[:2], output.out_features), views.roles
        )

    count = torch.tensor(z.size(0), device=z.device, dtype=torch.int64)
    dist.all_reduce(count, group=group)
    # Unsupported projector groups emit connected zeros and leave the running state alone.
    if int(count) < 2:
        projected = output(z[:0])
        return GroupedReadouts(
            projected.reshape(0, views.values.size(1), output.out_features), views.roles
        )
    mean = all_reduce(z.sum(dim=0), group=group) / count
    centered = z - mean
    variance = all_reduce(centered.square().sum(dim=0), group=group) / count
    normalized = centered * torch.rsqrt(variance + bn.eps)
    with torch.no_grad():
        bn.num_batches_tracked.add_(1)
        weight = bn.momentum if bn.momentum is not None else 1 / int(bn.num_batches_tracked)
        bn.running_mean.lerp_(mean.detach(), weight)
        bn.running_var.lerp_(variance.detach() * count / (count - 1), weight)
    normalized = normalized * bn.weight + bn.bias
    projected = output(activation(normalized))
    return GroupedReadouts(
        projected.reshape(*views.values.shape[:2], output.out_features), views.roles
    )
