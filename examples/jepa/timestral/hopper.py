# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""FP16 Hopper execution for a complete four-channel, seven-view Timestral update."""

import os
from .bfloat_attention import FlashTime
import torch
from quack.gemm_config import GemmConfig
fast_bwd=GemmConfig(tile_m=64,tile_n=192,pingpong=False,cluster_m=1,cluster_n=1,is_dynamic_persistent=False,device_capacity=9)
from quack.gemm_interface import gemm_dgated, gemm_gated

from .four_variate import FourVariateAttention
from .hopper_cls import FinalCLSAttention
from .bulk_rms import DenseSplit, InitialPatches
from .cls_carry import normalize as split_normalize
from .saved_norm import ResidualRMS as SavedNorm
from .short_views import _read_cls
from .temporal_attention import TemporalAttention


class _Projection(torch.autograd.Function):
    """Keep the parameter in FP32 and use FP16 operands for all three dense products."""

    @staticmethod
    def forward(ctx, rows, weight):
        x, w = rows.to(torch.get_autocast_dtype('cuda')), weight.to(torch.get_autocast_dtype('cuda'))
        ctx.save_for_backward(x, w)
        return torch.mm(x, w.T)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        # The H100 shape survey favored column-major square weights at this row count.
        if x.size(0) == 123264 and weight.shape == (768, 768):
            weight = weight.T.contiguous().T
        return torch.mm(grad, weight), torch.mm(grad.T, x)


class _GatedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_up, down):
        x, gate_up, down = x.to(torch.get_autocast_dtype('cuda')), gate_up.to(torch.get_autocast_dtype('cuda')), down.to(torch.get_autocast_dtype('cuda'))
        preactivation, hidden = gemm_gated(
            x, gate_up.T, activation="swiglu", store_preact=True, tuned=False
        )
        ctx.save_for_backward(x, gate_up, down, preactivation)
        return torch.mm(hidden, down.T)

    @staticmethod
    def backward(ctx, grad):
        x, gate_up, down, preactivation = ctx.saved_tensors
        grad = grad.contiguous()
        # The backward epilogue produces both the activation gradient and the hidden
        # values required by the down-projection weight gradient.
        dpre, hidden = gemm_dgated(grad, down, preactivation, activation="swiglu", tuned=False,config=fast_bwd)
        return torch.mm(dpre, gate_up), torch.mm(dpre.T, x), torch.mm(grad.T, hidden)


def _gated_attention_weight(attention):
    width = attention.gate.in_features
    weights = torch.cat((attention.qkv.weight, attention.gate.weight))
    return weights.reshape(4, width, width).transpose(0, 1).reshape(4 * width, width)


def _time_output(attention, normalized, rotary, layout):
    batch, channels, global_length, local_length, final = layout
    heads = attention.heads
    if final:
        # Every key and value contributes. Only each view's terminal CLS is queried.
        query, key, value = attention.qkv.weight.chunk(3, dim=0)
        kv = _Projection.apply(normalized, torch.stack((key, value), dim=1).flatten(0, 1))
        cls = _read_cls(normalized, batch, channels, global_length, local_length)
        qg = _Projection.apply(
            cls, torch.stack((query, attention.gate.weight), dim=1).flatten(0, 1)
        )
        attended = FinalCLSAttention.apply(
            kv, qg, *rotary, batch, channels, global_length, local_length, heads
        )
    else:
        width=attention.gate.in_features
        w=torch.cat((attention.qkv.weight,attention.gate.weight)).reshape(4,heads,64,width).transpose(0,1).reshape(4*width,width)
        packed=_Projection.apply(normalized,w)
        attended=FlashTime.apply(packed,*rotary,batch,channels,global_length,local_length,heads,os.environ.get("SAVE_RAW","0")=="1")
    return _Projection.apply(attended, attention.out.weight)


def normalize(rows,update,weight,layout):
    if isinstance(rows,tuple):
        b,c,g,l,_=layout
        x,xc,y=DenseSplit.apply(*rows,update,weight,b*c,g,l)
        return (x,xc),y
    if os.environ["PURE_CARRY"]=="split" or layout[-1]:
        return split_normalize(rows,update,weight,layout)
    return SavedNorm.apply(rows,update,weight)

def run_hopper_block(block, rows, previous, rotary, layout):
    batch, channels, global_length, local_length, final = layout
    if previous is None:
        normalized = block.time_norm(rows)
        if os.environ['PURE_CARRY']=='split':rows=(InitialPatches.apply(rows,batch*channels,global_length,local_length),_read_cls(rows,batch,channels,global_length,local_length).contiguous())
    else:
        rows, normalized = normalize(rows, previous, block.time_norm.weight, layout)
    update = _time_output(block.time, normalized, rotary, layout)
    if final:
        rows = rows[1] if isinstance(rows,tuple) else _read_cls(rows,batch,channels,global_length,local_length)
    if block.variate is not None:
        rows, normalized = normalize(rows, update, block.variate_norm.weight, layout)
        packed = _Projection.apply(normalized, _gated_attention_weight(block.variate))
        attended = FourVariateAttention.apply(
            packed, batch, global_length, local_length, block.variate.heads, final
        )
        update = _Projection.apply(attended, block.variate.out.weight)

    rows, normalized = normalize(rows, update, block.mlp_norm.weight, layout)
    if final:
        gate, up = _Projection.apply(normalized, block.gate_up.weight).chunk(2, dim=-1)
        update = _Projection.apply(gate * torch.nn.functional.silu(up), block.down.weight)
    else:
        linear_half, silu_half = block.gate_up.weight.chunk(2, dim=0)
        interleaved = torch.stack((silu_half, linear_half), dim=1).flatten(0, 1)
        update = _GatedMLP.apply(normalized, interleaved, block.down.weight)
    return rows, update
