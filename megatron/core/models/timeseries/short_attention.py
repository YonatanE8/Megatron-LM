# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Three-token BF16 self-attention for the Weather online encoder."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _attention_forward(
    query,
    key,
    value,
    output,
    probabilities,
    heads: tl.constexpr,
    width: tl.constexpr,
    batch_stride: tl.constexpr,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
):
    lane = tl.program_id(0)
    token = tl.arange(0, 16)
    channel = tl.arange(0, width)
    base = (lane // heads) * batch_stride + (lane % heads) * head_stride
    source = base + token[:, None] * token_stride + channel[None, :]
    valid = token < 3
    q = tl.load(query + source, mask=valid[:, None], other=0)
    k = tl.load(key + source, mask=valid[:, None], other=0)
    v = tl.load(value + source, mask=valid[:, None], other=0)
    scores = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
    maxima = tl.max(scores, 1)
    scale: tl.constexpr = 0.125  # 1 / sqrt(64)
    log2e: tl.constexpr = 1.4426950408889634
    numerators = tl.exp2(scores * (scale * log2e) - maxima[:, None] * (scale * log2e))
    denominators = tl.sum(numerators, 1)
    # Match BF16 flash attention's rounding before P @ V and FP32 normalization after it.
    values = tl.dot(numerators.to(tl.bfloat16), v) * (1.0 / denominators[:, None])
    packed = (lane * 3 + token[:, None]) * width + channel[None, :]
    tl.store(output + packed, values, mask=valid[:, None])
    logsumexp = maxima * scale + tl.log(denominators)
    backward_prob = tl.exp2(scores * (scale * log2e) - logsumexp[:, None] * log2e)
    pairs = lane * 9 + token[:, None] * 3 + token[None, :]
    tl.store(probabilities + pairs, backward_prob, mask=valid[:, None] & valid[None, :])


@triton.jit
def _attention_backward(
    query,
    key,
    value,
    output,
    probabilities,
    grad_output,
    grad_query,
    grad_key,
    grad_value,
    heads: tl.constexpr,
    width: tl.constexpr,
    batch_stride: tl.constexpr,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
):
    lane = tl.program_id(0)
    token = tl.arange(0, 16)
    channel = tl.arange(0, width)
    valid = token < 3
    base = (lane // heads) * batch_stride + (lane % heads) * head_stride
    source = base + token[:, None] * token_stride + channel[None, :]
    packed = (lane * 3 + token[:, None]) * width + channel[None, :]
    q = tl.load(query + source, mask=valid[:, None], other=0)
    k = tl.load(key + source, mask=valid[:, None], other=0)
    v = tl.load(value + source, mask=valid[:, None], other=0)
    upstream = tl.load(grad_output + packed, mask=valid[:, None], other=0)
    out = tl.load(output + packed, mask=valid[:, None], other=0)
    pairs = lane * 9 + token[:, None] * 3 + token[None, :]
    prob = tl.load(probabilities + pairs, mask=valid[:, None] & valid[None, :], other=0)
    delta = tl.sum(upstream.to(tl.float32) * out.to(tl.float32), 1)
    grad_prob = tl.dot(upstream, tl.trans(v))
    grad_scores = (prob * (grad_prob - delta[:, None])).to(tl.bfloat16)
    tl.store(grad_query + packed, tl.dot(grad_scores, k) * 0.125, mask=valid[:, None])
    tl.store(grad_key + packed, tl.dot(tl.trans(grad_scores), q) * 0.125, mask=valid[:, None])
    tl.store(
        grad_value + packed, tl.dot(tl.trans(prob.to(tl.bfloat16)), upstream), mask=valid[:, None]
    )


class _ThreeTokenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value):
        batch, heads, _, width = query.shape
        output = torch.empty_like(query, memory_format=torch.contiguous_format)
        prob = torch.empty((batch, heads, 3, 3), device=query.device, dtype=torch.float32)
        _attention_forward[(batch * heads,)](
            query, key, value, output, prob, heads, width, *query.stride()[:3], num_warps=4
        )
        ctx.save_for_backward(query, key, value, output, prob)
        return output

    @staticmethod
    def backward(ctx, upstream):
        query, key, value, output, prob = ctx.saved_tensors
        batch, heads, _, width = query.shape
        dq, dk, dv = (torch.empty_like(output) for _ in range(3))
        _attention_backward[(batch * heads,)](
            query,
            key,
            value,
            output,
            prob,
            upstream.contiguous(),
            dq,
            dk,
            dv,
            heads,
            width,
            *query.stride()[:3],
            num_warps=4,
        )
        return dq, dk, dv


class ThreePatchEncoderLayer(nn.TransformerEncoderLayer):
    """Keep the dense layer's parameters, QKV projection order and state-dict keys."""

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        attention = self.self_attn
        if (
            not self.training
            or not torch.is_grad_enabled()
            or not x.is_cuda
            or not 0 < x.numel() <= 2**31 - 1
            or x.dtype != torch.bfloat16
            or x.size(1) != 3
            or attention.head_dim != 64
            or attn_mask is not None
            or key_padding_mask is not None
            or is_causal
            or attention.dropout != 0
        ):
            return super()._sa_block(x, attn_mask, key_padding_mask, is_causal=is_causal)
        batch, length, width = x.shape
        # The dense MHA projects sequence-first and stores Q, K and V in separate slabs.
        projected = F.linear(x.transpose(0, 1), attention.in_proj_weight, attention.in_proj_bias)
        slabs = projected.view(length, batch, 3, width).permute(2, 0, 1, 3).contiguous()
        q, k, v = (
            slab.view(length, batch, attention.num_heads, 64).permute(1, 2, 0, 3)
            for slab in slabs.unbind()
        )
        attended = _ThreeTokenAttention.apply(q, k, v)
        dense = attended.permute(2, 0, 1, 3).contiguous().view(length * batch, width)
        dense = F.linear(dense, attention.out_proj.weight, attention.out_proj.bias)
        return self.dropout1(dense.view(length, batch, width).transpose(0, 1))
