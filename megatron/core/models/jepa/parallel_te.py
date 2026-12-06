# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Transformer Engine layer specs with FP32 tensor-parallel reductions."""

from dataclasses import replace
from functools import partial

import torch
import torch.distributed as dist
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
        return self._finish_bias(output.to(inputs.dtype))

    def _finish_bias(self, output):
        return self._bi_finish_bias(output, self.bias if self.use_bias else None)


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
        norm = norm.to(dtype).float()
        if self.config.sequence_parallel and not gather_before_norm:
            norm = gather_from_sequence_parallel_region(norm, group=self._tp_group)
        else:
            norm = copy_to_tensor_model_parallel_region(norm, group=self._tp_group)
        bias = self._projection_bias()
        if self.te_return_bias:
            return F.linear(norm, self.weight.float()).to(dtype), bias
        return (
            F.linear(norm, self.weight.float(), bias.float() if bias is not None else None).to(
                dtype
            ),
            None,
        )

    def _projection_bias(self):
        return self.bias if self.use_bias else None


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


class _ReplicatedRowBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, bias, sequence_group):
        ctx.sequence_group = sequence_group
        ctx.bias_dtype = bias.dtype
        return output + bias

    @staticmethod
    def backward(ctx, grad_output):
        bias_grad = grad_output.sum(dim=tuple(range(grad_output.ndim - 1)), dtype=torch.float64)
        if ctx.sequence_group is not None:
            dist.all_reduce(bias_grad, group=ctx.sequence_group)
        return grad_output, bias_grad.to(ctx.bias_dtype), None


class FP32AffineRowParallelLinear(FP32WeightRowParallelLinear):
    """Accumulate the replicated output bias in the same precision as the matrix gradient."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bias is not None:
            self.bias.data = self.bias.data.float()
            mark_keep_in_fp32(self.bias)


class FP32SequenceBiasRowParallelLinear(FP32AffineRowParallelLinear):
    """Use a common FP64 bias-gradient reduction in the matched TP and dense controls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bias is not None:
            # The autograd function reduces the bias exactly once in FP64.
            self.bias.sequence_parallel = False

    def _finish_bias(self, output):
        if not self.use_bias:
            return output, None
        group = self._tp_group if self.config.sequence_parallel else None
        return _ReplicatedRowBias.apply(output, self.bias, group), None


class FP32AffineColumnParallelLinear(FP32WeightColumnParallelLinear):
    """Keep normalization and projection affines in FP32 on every lane."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for parameter in (self.layer_norm_weight, self.layer_norm_bias, self.bias):
            if parameter is not None:
                parameter.data = parameter.data.float()
                mark_keep_in_fp32(parameter)


class FP32TemporalQKVParallelLinear(FP32AffineColumnParallelLinear):
    """Omit the key offset that cancels in masked temporal softmax."""

    def _projection_bias(self):
        bias = super()._projection_bias()
        if bias is None:
            return None
        head_width = self.config.kv_channels
        query, key, value = bias.reshape(-1, 3, head_width).unbind(dim=1)
        # Every key receives the same offset in this attention without rotary
        # position embeddings. It adds the same constant to every allowed logit.
        return torch.stack((query, torch.zeros_like(key), value), dim=1).reshape_as(bias)


def with_fp32_tensor_reductions(
    spec,
    *,
    reduce_input_gradient=True,
    sequence_norm_in_fp32=False,
    fp32_weights=False,
    fp32_affines=False,
    fp64_sequence_bias=False,
    temporal_causal_qkv=False,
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
    if fp32_affines:
        column_type, row_type = FP32AffineColumnParallelLinear, FP32AffineRowParallelLinear
        if fp64_sequence_bias:
            row_type = FP32SequenceBiasRowParallelLinear
    qkv = attention_modules.linear_qkv
    if temporal_causal_qkv:
        qkv = FP32TemporalQKVParallelLinear
    elif fp32_affines:
        qkv = column_type
    elif reduce_input_gradient:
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
