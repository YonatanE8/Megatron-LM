# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Distribute encoder windows and use one global batch for the projector and SIGReg."""

import os

import torch
import torch.distributed as dist


def initialize(device):
    """Use torchrun's local device and a data-parallel group when multiple ranks are requested."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size == 1:
        return device, None
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    if dist.get_world_size() != world_size:
        raise ValueError("process group size differs from the launcher")
    return device, dist.group.WORLD


class GatherWindows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, group):
        ctx.group = group
        ctx.local_shape = local.shape
        full = local.new_empty((local.size(0) * dist.get_world_size(group), *local.shape[1:]))
        dist.all_gather_into_tensor(full, local.contiguous(), group=group)
        return full

    @staticmethod
    def backward(ctx, grad):
        # Every rank evaluates the same global loss. The reducer averages parameter
        # gradients after this sum returns each encoder's local contribution.
        local = grad.new_empty(ctx.local_shape)
        dist.reduce_scatter_tensor(local, grad.contiguous(), group=ctx.group)
        return local, None


def project_views(model, readouts):
    if model.window_group is not None:
        readouts = GatherWindows.apply(readouts, model.window_group)
    batch, views = readouts.shape[:2]
    return model.projector(readouts.flatten(0, 1)).reshape(batch, views, -1).float()


class GradientReducer:
    """Use fixed parameter buckets so fresh processes reduce each gradient in the same order."""

    def __init__(self, parameters, group, bucket_bytes=32 << 20):
        self.group = group
        self.world = dist.get_world_size(group)
        self.buckets = []
        bucket = []
        size = 0
        for parameter in parameters:
            storage = parameter.numel() * parameter.element_size()
            if bucket and (parameter.dtype != bucket[0].dtype or size + storage > bucket_bytes):
                self.buckets.append(bucket)
                bucket, size = [], 0
            bucket.append(parameter)
            size += storage
        if bucket:
            self.buckets.append(bucket)

    @torch.no_grad()
    def average(self):
        pending = []
        for bucket in self.buckets:
            grads = [parameter.grad for parameter in bucket]
            if any(grad is None for grad in grads):
                raise RuntimeError("a distributed trainable parameter has no gradient")
            flat = torch.cat([grad.reshape(-1) for grad in grads])
            work = dist.all_reduce(flat, group=self.group, async_op=True)
            pending.append((work, flat, grads))
        for work, flat, grads in pending:
            work.wait()
            flat.div_(self.world)
            chunks = flat.split([grad.numel() for grad in grads])
            torch._foreach_copy_(grads, [chunk.view_as(grad) for chunk, grad in zip(chunks, grads)])
