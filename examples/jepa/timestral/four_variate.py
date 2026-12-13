# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Four-channel gated attention with interleaved FP16 or BF16 projections and an explicit adjoint."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=None)
def _kernel(device_index, dtype):
    with torch.cuda.device(device_index):
        source = Path(__file__).with_suffix(".cu").read_text()
        return torch.cuda._compile_kernel(
            source,
            "gated_four_variate",
            nvcc_options=[f"-DTIMESTRAL_BF16={int(dtype == torch.bfloat16)}"],
        )


def _launch(
    packed,
    upstream,
    output,
    probabilities,
    grad,
    batch,
    global_length,
    local_length,
    heads,
    final,
    backward,
):
    groups = packed.size(0) // 4
    threads = 128
    blocks = (groups * heads * 32 + threads - 1) // threads
    _kernel(packed.device.index, packed.dtype)(
        grid=(blocks, 1, 1),
        block=(threads, 1, 1),
        args=[
            packed,
            upstream,
            output,
            probabilities,
            grad,
            groups,
            heads,
            batch,
            global_length,
            local_length,
            int(final),
            int(backward),
        ],
    )


def _output_shapes(packed, heads):
    return packed.new_empty((packed.size(0), packed.size(1) // 4)), packed.new_empty(
        (packed.size(0) // 4, heads, 16), dtype=torch.float32
    )


@torch.library.custom_op("timestral::four_variate_forward", mutates_args=())
def _forward(
    packed: torch.Tensor, batch: int, global_length: int, local_length: int, heads: int, final: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    output, probabilities = _output_shapes(packed, heads)
    _launch(
        packed,
        output,
        output,
        probabilities,
        packed,
        batch,
        global_length,
        local_length,
        heads,
        final,
        False,
    )
    return output, probabilities


@_forward.register_fake
def _forward_fake(packed, batch, global_length, local_length, heads, final):
    return _output_shapes(packed, heads)


@torch.library.custom_op("timestral::four_variate_backward", mutates_args=())
def _backward(
    packed: torch.Tensor,
    upstream: torch.Tensor,
    probabilities: torch.Tensor,
    batch: int,
    global_length: int,
    local_length: int,
    heads: int,
    final: bool,
) -> torch.Tensor:
    grad = torch.empty_like(packed)
    _launch(
        packed,
        upstream.contiguous(),
        upstream,
        probabilities,
        grad,
        batch,
        global_length,
        local_length,
        heads,
        final,
        True,
    )
    return grad


@_backward.register_fake
def _backward_fake(
    packed, upstream, probabilities, batch, global_length, local_length, heads, final
):
    return torch.empty_like(packed)


class FourVariateAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, batch, global_length, local_length, heads, final):
        rows = batch * 4 * (7 if final else global_length + 6 * local_length)
        if (
            min(batch, heads, global_length, local_length) < 1
            or packed.ndim != 2
            or packed.size(0) != rows
            or packed.dtype not in (torch.float16, torch.bfloat16)
            or not packed.is_contiguous()
            or packed.size(1) != 4 * heads * 64
        ):
            raise ValueError(
                "four-variate attention requires contiguous interleaved FP16 or BF16 projections and head dimension 64"
            )
        output, probabilities = _forward(packed, batch, global_length, local_length, heads, final)
        ctx.save_for_backward(packed, probabilities)
        ctx.layout = (batch, global_length, local_length, heads, final)
        return output

    @staticmethod
    def backward(ctx, upstream):
        packed, probabilities = ctx.saved_tensors
        grad = _backward(packed, upstream, probabilities, *ctx.layout)
        return grad, None, None, None, None, None
