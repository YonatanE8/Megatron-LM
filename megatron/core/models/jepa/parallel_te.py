# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Transformer Engine layer specs with FP32 tensor-parallel reductions."""

from dataclasses import replace
from functools import partial

from torch.nn import functional as F

from megatron.core.extensions.transformer_engine import (
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import mark_keep_in_fp32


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


class FP32ReducingLayerNormColumnParallelLinear(TELayerNormColumnParallelLinear):
    """Accumulate each input's complete gradient before the BF16 cast."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.sequence_parallel:
            # Core sums the independently owned sequence gradients after local backward.
            for parameter in (self.layer_norm_weight, getattr(self, "layer_norm_bias", None)):
                if parameter is not None:
                    parameter.data = parameter.data.float()
                    mark_keep_in_fp32(parameter)

    def forward(self, inputs):
        dtype = inputs.dtype
        width = (inputs.size(-1),)
        gamma = self.layer_norm_weight.float()
        if self.config.layernorm_zero_centered_gamma:
            gamma = gamma + 1
        if self.config.normalization == "RMSNorm":
            norm = F.rms_norm(inputs.float(), width, gamma, self.config.layernorm_epsilon)
        else:
            norm = F.layer_norm(
                inputs.float(),
                width,
                gamma,
                self.layer_norm_bias.float(),
                self.config.layernorm_epsilon,
            )
        norm = norm.to(dtype).float()
        if self.config.sequence_parallel:
            norm = gather_from_sequence_parallel_region(norm, group=self._tp_group)
        else:
            norm = copy_to_tensor_model_parallel_region(norm, group=self._tp_group)
        bias = self.bias if self.use_bias else None
        if self.te_return_bias:
            return F.linear(norm, self.weight.float()).to(dtype), bias
        return (
            F.linear(norm, self.weight.float(), bias.float() if bias is not None else None).to(
                dtype
            ),
            None,
        )


def with_fp32_tensor_reductions(spec, *, reduce_input_gradient=True):
    """Keep dense-compatible parameter names and shard only the reduction arithmetic."""
    layer = spec.submodules
    attention = layer.self_attention
    attention_modules = attention.submodules
    qkv = (
        FP32ReducingLayerNormColumnParallelLinear
        if reduce_input_gradient
        else attention_modules.linear_qkv
    )
    attention = replace(
        attention,
        submodules=replace(
            attention_modules, linear_qkv=qkv, linear_proj=FP32ReducingRowParallelLinear
        ),
    )
    mlp = layer.mlp
    mlp_modules = mlp.keywords["submodules"]
    fc1 = (
        FP32ReducingLayerNormColumnParallelLinear
        if reduce_input_gradient
        else mlp_modules.linear_fc1
    )
    options = {
        **mlp.keywords,
        "submodules": replace(
            mlp_modules, linear_fc1=fc1, linear_fc2=FP32ReducingRowParallelLinear
        ),
    }
    return replace(
        spec,
        submodules=replace(
            layer, self_attention=attention, mlp=partial(mlp.func, *mlp.args, **options)
        ),
    )
