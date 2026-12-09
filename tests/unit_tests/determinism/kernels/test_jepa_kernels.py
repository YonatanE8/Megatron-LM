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
