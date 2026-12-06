# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tensor-sharded projections for batch-first token streams."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint


class BatchFirstParallelLinear(nn.Linear):
    """Map batch-first tokens using Megatron's tensor and sequence collective derivatives."""

    def __init__(
        self,
        input_width,
        output_width,
        *,
        bias,
        group,
        sequence,
        row=False,
        parts=1,
        accumulate_fp32=False,
        zero_key_bias=False,
    ):
        ranks = group.size()
        if (row and (input_width % ranks or parts != 1)) or (
            not row and output_width % (ranks * parts)
        ):
            raise ValueError("projection geometry is not divisible by the tensor group")
        super().__init__(
            input_width // ranks if row else input_width,
            output_width if row else output_width // ranks,
            bias=bias,
        )
        self.group, self.sequence, self.row, self.parts = group, sequence, row, parts
        self.accumulate_fp32 = accumulate_fp32
        if zero_key_bias and (parts != 3 or not bias):
            raise ValueError("zero key bias requires a biased QKV projection")
        self.zero_key_bias = zero_key_bias
        self.source_fan_in = input_width
        set_tensor_model_parallel_attributes(self.weight, True, int(row), parts)
        if self.bias is not None:
            if row:
                self.bias.sequence_parallel = sequence
                if accumulate_fp32 and sequence:
                    mark_keep_in_fp32(self.bias)
            else:
                set_tensor_model_parallel_attributes(self.bias, True, 0, parts)
        draw = int(torch.randint(0, 2**31 - 1, (), device="cpu"))
        self.init_seed = draw + 2**31 * group.rank()
        self.initialize()

    @torch.no_grad()
    def initialize(self, *, truncated=False):
        """Initialize replicated geometry and distinct actual parameter shards."""
        generator = torch.Generator(device=self.weight.device).manual_seed(self.init_seed)
        if truncated:
            nn.init.trunc_normal_(self.weight, std=0.02, generator=generator)
        else:
            bound = 1 / math.sqrt(self.source_fan_in)
            nn.init.uniform_(self.weight, -bound, bound, generator=generator)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, inputs):
        dtype = inputs.dtype
        weight, bias = self.weight, self.bias
        if self.zero_key_bias:
            query, key, value = bias.chunk(3)
            bias = torch.cat((query, torch.zeros_like(key), value))
        if self.accumulate_fp32 and dtype == torch.bfloat16:
            # Round only the complete row output and complete input gradient.
            inputs = inputs.float()
            weight = weight.float()
            bias = bias.float() if bias is not None else None
        if self.row:
            partial = F.linear(inputs, weight)
            if self.sequence:
                result = reduce_scatter_to_sequence_parallel_region(
                    partial.transpose(0, 1).contiguous(), group=self.group
                ).transpose(0, 1)
            else:
                result = reduce_from_tensor_model_parallel_region(partial, group=self.group)
            if bias is not None:
                result = result + bias
            return result.to(dtype)
        if self.sequence:
            inputs = gather_from_sequence_parallel_region(
                inputs.transpose(0, 1).contiguous(), group=self.group
            ).transpose(0, 1)
        else:
            inputs = copy_to_tensor_model_parallel_region(inputs, group=self.group)
        return F.linear(inputs, weight, bias).to(dtype)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Save local Q, K and V stripes into their distinct dense row ranges."""
        axes = {"weight": int(self.row)}
        if not self.row and self.bias is not None:
            axes["bias"] = 0
        state = make_sharded_tensors_for_checkpoint(
            self.state_dict(keep_vars=True),
            prefix,
            axes,
            sharded_offsets,
            tp_group=self.group,
            dp_cp_group=metadata["dp_cp_group"],
        )
        if self.parts == 1:
            return state
        rank, ranks = self.group.rank(), self.group.size()
        axis = len(sharded_offsets)
        parts = self.parts

        @torch.no_grad()
        def split(key, tensor, replica, flattened_range):
            if flattened_range is not None:
                raise ValueError("grouped QKV requires model-space optimizer sharding")
            return [
                ShardedTensor.from_rank_offsets(
                    key,
                    chunk,
                    *sharded_offsets,
                    (axis, i * ranks + rank, parts * ranks),
                    replica_id=replica,
                    prepend_axis_num=axis,
                )
                for i, chunk in enumerate(tensor.chunk(parts, dim=0))
            ]

        return {
            key: ShardedTensorFactory(key, shard.data, split, torch.cat, shard.replica_id)
            for key, shard in state.items()
        }
