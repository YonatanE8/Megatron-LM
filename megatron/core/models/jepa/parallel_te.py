# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Transformer Engine layer specs with FP32 tensor-parallel row reductions."""

from dataclasses import replace
from functools import partial

from torch.nn import functional as F

from megatron.core.extensions.transformer_engine import TERowParallelLinear
from megatron.core.tensor_parallel.mappings import (
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)


class FP32ReducingRowParallelLinear(TERowParallelLinear):
    """Round only after summing the partial projections from all tensor lanes."""

    def forward(self, inputs):
        partial_output = F.linear(inputs.float(), self.weight.float())
        if self.config.sequence_parallel:
            output = reduce_scatter_to_sequence_parallel_region(
                partial_output, group=self._tp_group
            )
        else:
            output = reduce_from_tensor_model_parallel_region(partial_output, group=self._tp_group)
        bias = self.bias if self.use_bias else None
        return self._bi_finish_bias(output.to(inputs.dtype), bias)


def with_fp32_row_reduction(spec):
    """Keep dense-compatible parameter names and shard only the reduction arithmetic."""
    layer = spec.submodules
    attention = layer.self_attention
    attention = replace(
        attention,
        submodules=replace(attention.submodules, linear_proj=FP32ReducingRowParallelLinear),
    )
    mlp = layer.mlp
    options = {
        **mlp.keywords,
        "submodules": replace(mlp.keywords["submodules"], linear_fc2=FP32ReducingRowParallelLinear),
    }
    return replace(
        spec,
        submodules=replace(
            layer, self_attention=attention, mlp=partial(mlp.func, *mlp.args, **options)
        ),
    )
