# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Synchronous FP32 gradient reduction for the rank-ordered dense JEPA presets."""

import torch
import torch.distributed as dist


def rank_ordered_sum(buffer, group, *, average=False):
    """Sum each shard in ascending rank order and replicate the result."""
    world = group.size()
    if world == 1 or not buffer.numel():
        return
    flat = buffer.view(-1)
    pad = -flat.numel() % world
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    pieces = torch.empty_like(padded)
    dist.all_to_all_single(pieces, padded, group=group)
    first, *remaining = pieces.view(world, -1).unbind()
    for contribution in remaining:
        first.add_(contribution)
    if average:
        first.div_(world)
    dist.all_gather_into_tensor(padded, first.contiguous(), group=group)
    if pad:
        flat.copy_(padded[: flat.numel()])


def validate_ordered_ddp(config):
    """This reducer owns only the synchronous replicated dense gradient layout."""
    if (
        not config.grad_reduce_in_fp32
        or config.overlap_grad_reduce
        or config.use_distributed_optimizer
        or config.use_megatron_fsdp
        or config.num_distributed_optimizer_instances != 1
    ):
        raise ValueError(
            "rank-ordered gradient reduction requires synchronous replicated FP32 gradients"
        )


@torch.no_grad()
def finalize_ordered_gradients(model, num_tokens=None, pg_collection=None, force_all_reduce=False):
    """Finalize the dense DP-only, counted objective using its existing Core hook."""
    # These recipes have no pipeline, tensor, context or expert partition and
    # use one model chunk. Every sample and gradient has a single data owner.
    (chunk,) = model
    config = chunk.ddp_config
    validate_ordered_ddp(config)
    if chunk.expert_parallel_bucket_groups:
        raise ValueError("rank-ordered JEPA requires dense gradient buckets")
    for group in chunk.bucket_groups:
        group.param_gather_dispatched = False
        for bucket in group.buckets:
            for param in bucket.params_with_extra_main_grads:
                if getattr(param, "main_grad_copy_in_grad_buffer", None) is not None:
                    param.main_grad_copy_in_grad_buffer.copy_(param.main_grad)
        if config.check_for_nan_in_grad or config.check_for_large_grads:
            group.check_grads(
                check_for_nan_or_inf=config.check_for_nan_in_grad,
                check_for_large=config.check_for_large_grads,
            )
        for bucket in group.buckets:
            if bucket.gradient_scaling_factor != 1.0:
                bucket.grad_data.mul_(bucket.gradient_scaling_factor)
            rank_ordered_sum(
                bucket.grad_data, group.data_parallel_group, average=config.average_in_collective
            )
        group._copy_back_extra_main_grads()
    if num_tokens is not None:
        dist.all_reduce(num_tokens, group=chunk.dp_cp_group)
        chunk.scale_gradients(1.0 / num_tokens.clamp_min(1))
