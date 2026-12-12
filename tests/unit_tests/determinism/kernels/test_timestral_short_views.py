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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "operation", ["gated_time", "final_cls", "four_variate", "residual_norm", "swiglu"]
)
def test_hopper_training_kernels(operation):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper-only FP16 execution path")
    from examples.jepa.timestral.four_variate import FourVariateAttention
    from examples.jepa.timestral.hopper_cls import FinalCLSAttention
    from examples.jepa.timestral.hopper_norm import ResidualRMS
    from examples.jepa.timestral.temporal_attention import TemporalAttention

    b, c, h, d, g, l = 2, 4, 3, 64, 52, 27
    w = h * d
    n = b * c * (g + 6 * l)
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(113)

    def sample(*shape, dtype=torch.float16):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator).requires_grad_()

    if operation == "residual_norm":
        args = (sample(521, 768), sample(521, 768), sample(768, dtype=torch.float32))

        def fused(x, update, weight):
            residual, norm = ResidualRMS.apply(x, update, weight)
            return residual.float() * 0.5 + norm.float()

        def reference(x, update, weight):
            residual = x + update
            norm = F.rms_norm(residual.float(), (768,), weight, 1e-6).half()
            return residual.float() * 0.5 + norm.float()

    elif operation == "swiglu":
        pytest.importorskip("quack.gemm_interface")
        from examples.jepa.timestral.hopper import _GatedMLP

        args = (sample(512, 256), sample(1024, 256), sample(256, 512))

        def fused(x, weight, down):
            return _GatedMLP.apply(x, weight, down)

        def reference(x, weight, down):
            z = F.linear(x, weight)
            return F.linear(F.silu(z[:, ::2]) * z[:, 1::2], down)

    elif operation == "four_variate":
        args = (sample(n, 4 * w),)

        def fused(x):
            return FourVariateAttention.apply(x, b, g, l, h, False)

        def reference(x):
            groups = []
            for chunk, length in zip(x.split((b * c * g, b * 6 * c * l)), (g, l)):
                z = chunk.reshape(-1, c, length, h, d, 4).permute(0, 2, 3, 1, 4, 5)
                q, k, v, gate = z.unbind(-1)
                out = F.scaled_dot_product_attention(q, k, v) * gate.sigmoid()
                groups.append(out.permute(0, 3, 1, 2, 4).reshape(-1, w))
            return torch.cat(groups)

    else:
        theta = torch.randn(n, 1, d // 2, device=device, generator=generator).repeat(1, 1, 2)
        cos, sin = theta.cos().half(), theta.sin().half()
        if operation == "gated_time":
            args = (sample(n, 4 * w),)

            def fused(x):
                return TemporalAttention.apply(x, cos, sin, b, c, g, l, h, True)

        else:
            args = (sample(n, 2 * w), sample(b * 7 * c, 2 * w))

            def fused(kv, qg):
                return FinalCLSAttention.apply(kv, qg, cos, sin, b, c, g, l, h)

        def rotate(z):
            left, right = z.chunk(2, -1)
            return (z.float() * cos + torch.cat((-right, left), -1).float() * sin).half()

        def reference(*inputs):
            if operation == "gated_time":
                q, k, v, gate = inputs[0].reshape(n, h, d, 4).unbind(-1)
                q = rotate(q)
            else:
                k, v = inputs[0].reshape(n, h, d, 2).unbind(-1)
                q, gate = inputs[1].reshape(-1, h, d, 2).unbind(-1)
            k = rotate(k)
            groups = []
            for offset, first, sequences, length in (
                (0, 0, b * c, g),
                (b * c * g, b * c, b * 6 * c, l),
            ):

                def each(t):
                    return (
                        t.narrow(0, offset, sequences * length)
                        .reshape(sequences, length, h, d)
                        .transpose(1, 2)
                    )

                if operation == "gated_time":
                    out = F.scaled_dot_product_attention(each(q), each(k), each(v), is_causal=True)
                    z = out * each(gate).sigmoid()
                else:
                    query = q[first : first + sequences].unsqueeze(2)
                    out = F.scaled_dot_product_attention(query, each(k), each(v))
                    z = out * gate[first : first + sequences].unsqueeze(2).sigmoid()
                groups.append(z.transpose(1, 2).reshape(-1, w))
            return torch.cat(groups)

    expected = reference(*args)
    dy = sample(*expected.shape, dtype=expected.dtype).detach()
    outputs, gradients = assert_replays_bit_exact(
        fused, args, grad_outputs={"out": dy}, what=operation
    )
    expected_grads = torch.autograd.grad(expected, args, dy)
    checks = [(outputs["out"], expected)]
    for i, control in enumerate(expected_grads):
        actual = gradients[f"in[{i}]"]
        if operation in ("gated_time", "four_variate", "final_cls"):
            parts = 2 if operation == "final_cls" else 4
            checks.extend(
                zip(
                    actual.unflatten(-1, (-1, parts)).unbind(-1),
                    control.unflatten(-1, (-1, parts)).unbind(-1),
                )
            )
        else:
            checks.append((actual, control))
    for actual, control in checks:
        assert (actual.float() - control.float()).norm() < 0.01 * control.float().norm()
