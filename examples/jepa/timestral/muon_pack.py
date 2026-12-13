# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Update Muon momentum in FP32 and pack equal-shaped matrix directions in BF16."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_momentum(
    gradients, buffers, output, SIZE: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    matrix = tl.program_id(1)
    valid = offsets < SIZE
    momentum_weight = tl.full((), 0.95, tl.float32)
    for i in tl.static_range(COUNT):
        if matrix == i:
            grad = tl.load(gradients[i] + offsets, valid, 0)
            previous = tl.load(buffers[i] + offsets, valid, 0)
            momentum = tl.fma(0.05, grad - previous, previous)
            # Match FP32 torch.lerp(grad, momentum, 0.95), including the
            # complementary weight used when the interpolation weight exceeds 0.5.
            direction = tl.fma(-(1.0 - momentum_weight), momentum - grad, momentum)
            tl.store(buffers[i] + offsets, momentum, valid)
            tl.store(output + i * SIZE + offsets, direction, valid)


def pack_momentum(gradients, buffers):
    first = gradients[0]
    output = first.new_empty((len(gradients), *first.shape), dtype=torch.bfloat16)
    size = first.numel()
    _pack_momentum[(triton.cdiv(size, 1024), len(gradients))](
        tuple(gradients), tuple(buffers), output, size, len(gradients), 1024, num_warps=4
    )
    return output
