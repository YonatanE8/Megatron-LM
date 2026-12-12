# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Replay the fused kernels and compare their attention outputs and adjoints to PyTorch."""

import pytest
import torch
from torch.nn import functional as F

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 CUDA attention")
@pytest.mark.parametrize("axis", ["time", "variate"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_short_view_attention(axis, dtype):
    from examples.jepa.timestral.temporal_attention import TemporalAttention
    from examples.jepa.timestral.variate_attention import ShortAttention

    batch, channels, heads, dim = 2, 4, 3, 64
    global_length, local_length = 52, 27
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(411)

    def sample(*shape):
        return torch.randn(*shape, device=device, generator=rng, dtype=dtype)

    if axis == "variate":
        packed = sample(37, channels, 3 * heads * dim).requires_grad_()

        def fused(x):
            return ShortAttention.apply(x, heads)

        def reference(x):
            q, k, v = x.reshape(-1, channels, 3, heads, dim).permute(2, 0, 3, 1, 4).unbind()
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(37, channels, -1)

    else:
        total = batch * channels * (global_length + 6 * local_length)
        # The real QKV tensor is a slice of a four-projection GEMM with a larger row stride.
        packed = sample(total, 4 * heads * dim)[:, : 3 * heads * dim].requires_grad_()
        theta = sample(total, 1, dim // 2).float().repeat(1, 1, 2)
        cos, sin = theta.cos().to(dtype), theta.sin().to(dtype)

        def fused(x):
            return TemporalAttention.apply(
                x, cos, sin, batch, channels, global_length, local_length, heads
            )

        def reference(x):
            q, k, v = x.reshape(-1, 3, heads, dim).unbind(1)

            def rotate(tensor):
                left, right = tensor.chunk(2, -1)
                return tensor * cos + torch.cat((-right, left), -1) * sin

            q, k = rotate(q), rotate(k)
            out = []
            split = batch * channels * global_length
            for start, end, length in ((0, split, global_length), (split, total, local_length)):
                group = [
                    t[start:end].reshape(-1, length, heads, dim).transpose(1, 2) for t in (q, k, v)
                ]
                attended = F.scaled_dot_product_attention(*group, is_causal=True)
                out.append(attended.transpose(1, 2).reshape(-1, heads * dim))
            return torch.cat(out)

    expected = reference(packed)
    adjoint = sample(*expected.shape)
    outputs, gradients = assert_replays_bit_exact(
        fused, (packed,), grad_outputs={"out": adjoint}, what=f"Timestral {axis} attention"
    )
    (expected_grad,) = torch.autograd.grad(expected, packed, adjoint)
    for actual, control in [
        (outputs["out"], expected),
        *zip(gradients["in[0]"].chunk(3, -1), expected_grad.chunk(3, -1)),
    ]:
        relative = (actual.float() - control.float()).norm() / control.float().norm()
        assert relative.item() < 0.01
