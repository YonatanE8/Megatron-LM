# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bitwise replay for JEPA context sharding and short time-series attention."""

import os

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native BF16 Triton attention")
def test_three_patch_attention_replays():
    from megatron.core.models.timeseries.short_attention import _ThreeTokenAttention

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(121)
    projection = torch.randn(
        3, 3, 17, 4, 64, device=device, dtype=torch.bfloat16, generator=generator
    )
    qkv = tuple(slab.permute(1, 2, 0, 3).requires_grad_() for slab in projection.unbind())
    adjoint = torch.randn(qkv[0].shape, device=device, dtype=torch.bfloat16, generator=generator)
    _, gradients = assert_replays_bit_exact(
        _ThreeTokenAttention.apply, qkv, grad_outputs={"out": adjoint}, what="three-patch attention"
    )
    assert len(gradients) == 3


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", 1)) % 2 != 0,
    reason="requires an even distributed CUDA world for CP2",
)
def test_context_partition_replays():
    from megatron.core.models.jepa.context import ContextLayout
    from megatron.core.parallel_state import get_context_parallel_group
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        group = get_context_parallel_group()
        device = torch.device("cuda", torch.cuda.current_device())
        rows = torch.arange(21, device=device, dtype=torch.float32).reshape(7, 3).requires_grad_()
        indices = ((0, 1, 6, 7), (2, 3, 4, 5))[group.rank()]
        expected = torch.tensor(indices, device=device)
        adjoint = torch.arange(1, 13, device=device, dtype=rows.dtype).reshape(4, 3)

        def partition(values):
            layout = ContextLayout(len(values), group, device)
            assert torch.equal(layout.indices.long(), expected)
            return layout.index(values)

        outputs, gradients = assert_replays_bit_exact(
            partition, (rows,), grad_outputs={"out": adjoint}, what="CP2 padded row exchange"
        )
        padded = torch.cat((rows.detach(), rows.new_zeros(1, 3)))
        torch.testing.assert_close(outputs["out"], padded[expected], rtol=0, atol=0)
        reference = torch.zeros_like(rows)
        keep = expected < len(rows)
        reference[expected[keep]] = adjoint[keep]
        (gradient,) = gradients.values()
        torch.testing.assert_close(gradient, reference, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA kernel replay harness")
def test_sparse_latent_target_pooling_replays():
    from megatron.core.models.jepa.loss import latent_loss_sum

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(123)
    pred = torch.randn(32, 17, generator=generator, device=device, requires_grad=True)
    teacher = torch.randn(128, 17, generator=generator, device=device, requires_grad=True)
    p_idx = torch.arange(32, device=device)
    t_idx = torch.randperm(128, generator=generator, device=device)
    owners = p_idx.repeat(4)
    groups = p_idx % 4

    def loss(p, t):
        total, count, _ = latent_loss_sum(
            p, t, (p_idx, t_idx, owners), grouped_terms=((0.25, groups, 4),)
        )
        return total, count

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        outputs, grads = assert_replays_bit_exact(loss, (pred, teacher), what="sparse latent MAE")
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    residual = pred - teacher.detach()[t_idx].reshape(4, 32, 17).mean(0)
    pooled = residual.reshape(8, 4, 17).sum(0)
    reference = residual.abs().mean(-1).sum() + 0.25 * pooled.abs().mean(-1).sum()
    (gradient,) = torch.autograd.grad(reference, pred)
    assert outputs["out[1]"].item() == 32
    torch.testing.assert_close(outputs["out[0]"], reference)
    assert set(grads) == {"in[0]"}
    torch.testing.assert_close(grads["in[0]"], gradient)
