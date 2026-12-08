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
    lanes = dist.get_world_size(group) if bn.training else 1
    if not bn.training or (lanes == 1 and len(z) >= 2):
        projected = output(activation(bn(z)))
        return GroupedReadouts(
            projected.reshape(*views.values.shape[:2], output.out_features), views.roles
        )

    rank = dist.get_rank(group)
    inventory = torch.tensor([len(z), int(len(z) > 0), rank if len(z) else 0], device=z.device)
    if lanes > 1:
        dist.all_reduce(inventory, group=group)
    total, contributors, owner = inventory.tolist()
    # Unsupported projector groups emit connected zeros and leave the running state alone.
    if total < 2:
        projected = output(z[:0])
        return GroupedReadouts(
            projected.reshape(0, views.values.size(1), output.out_features), views.roles
        )
    if contributors == 1:
        # A single lane already holds the complete population. Use the native dense
        # BN forward and backward there so a redundant affine shift has the same
        # floating-point derivative as the dense training reference.
        normalized = bn(z) if len(z) else z * bn.weight + bn.bias
        with torch.no_grad():
            for buffer in bn.buffers():
                # Native BN saves its buffers for backward. Broadcast a copy on the owner.
                shared = buffer.detach().clone() if rank == owner else buffer
                dist.broadcast(shared, group_src=owner, group=group)
        projected = output(activation(normalized))
        return GroupedReadouts(
            projected.reshape(*views.values.shape[:2], output.out_features), views.roles
        )
    count = inventory[0]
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
