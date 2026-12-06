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

    keep_sequence_norm_in_fp32 = False
    normalize_full_sequence = False

    def forward(self, inputs):
        gather_before_norm = self.normalize_full_sequence and self.config.sequence_parallel
        if gather_before_norm:
            inputs = gather_from_sequence_parallel_region(
                inputs, tensor_parallel_output_grad=False, group=self._tp_group
            )
        dtype = (
            inputs.dtype
            if self.keep_sequence_norm_in_fp32 and self.config.sequence_parallel
            else self.layer_norm_weight.dtype
        )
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
        rounded = norm.to(dtype).float()
        if gather_before_norm:
            # Preserve the quantized activation while keeping its complete adjoint in FP32.
            norm = rounded.detach() + (norm - norm.detach())
        else:
            norm = rounded
        if self.config.sequence_parallel and not gather_before_norm:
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


class FP32SequenceNormColumnParallelLinear(FP32ReducingLayerNormColumnParallelLinear):
    """Retain FP32 gradients for normalization across separately owned sequence rows."""

    keep_sequence_norm_in_fp32 = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.sequence_parallel:
            for parameter in (self.layer_norm_weight, getattr(self, "layer_norm_bias", None)):
                if parameter is not None:
                    parameter.data = parameter.data.float()
                    mark_keep_in_fp32(parameter)
                    if self.normalize_full_sequence:
                        parameter.sequence_parallel = False


class FP32GatheredSequenceNormColumnParallelLinear(FP32SequenceNormColumnParallelLinear):
    """Normalize the complete sequence and accumulate each affine gradient once per lane."""

    normalize_full_sequence = True


class FP32WeightRowParallelLinear(FP32ReducingRowParallelLinear):
    """Keep replicated projection gradients in FP32 across context lanes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight.data = self.weight.data.float()
        mark_keep_in_fp32(self.weight)


class FP32WeightColumnParallelLinear(FP32ReducingLayerNormColumnParallelLinear):
    """Keep replicated projection gradients in FP32 across context lanes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight.data = self.weight.data.float()
        mark_keep_in_fp32(self.weight)


def with_fp32_tensor_reductions(
    spec, *, reduce_input_gradient=True, sequence_norm_in_fp32=False, fp32_weights=False
):
    """Keep dense-compatible parameter names and shard only the reduction arithmetic."""
    layer = spec.submodules
    attention = layer.self_attention
    attention_modules = attention.submodules
    column_type = (
        FP32SequenceNormColumnParallelLinear
        if sequence_norm_in_fp32
        else FP32ReducingLayerNormColumnParallelLinear
    )
    row_type = FP32ReducingRowParallelLinear
    if fp32_weights:
        column_type, row_type = FP32WeightColumnParallelLinear, FP32WeightRowParallelLinear
    qkv = attention_modules.linear_qkv
    if reduce_input_gradient:
        qkv = FP32GatheredSequenceNormColumnParallelLinear if sequence_norm_in_fp32 else column_type
    attention = replace(
        attention, submodules=replace(attention_modules, linear_qkv=qkv, linear_proj=row_type)
    )
    mlp = layer.mlp
    mlp_modules = mlp.keywords["submodules"]
    fc1 = column_type if reduce_input_gradient else mlp_modules.linear_fc1
    options = {
        **mlp.keywords,
        "submodules": replace(mlp_modules, linear_fc1=fc1, linear_fc2=row_type),
    }
    return replace(
        spec,
        submodules=replace(
            layer, self_attention=attention, mlp=partial(mlp.func, *mlp.args, **options)
        ),
    )
