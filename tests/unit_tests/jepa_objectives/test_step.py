# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X08: exact coupled adjoints across uneven accumulation microbatches."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch import nn

from examples.jepa.step import ConditionalAdamWHeads, ReadoutReplay
from megatron.core.models.jepa.multiview import GroupedReadouts, ViewRole
from megatron.core.models.jepa.statistics import SIGReg, sample_directions
from megatron.core.optimizer import Adam as FusedAdam
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("partition", [(8,), (2, 6), (2, 1, 3, 2)])
def test_accumulated_readout_adjoint(partition):
    torch.manual_seed(17)
    online = nn.Linear(5, 4).double()
    projector = nn.Sequential(
        nn.Linear(4, 6), nn.BatchNorm1d(6), nn.GELU(), nn.Linear(6, 3)
    ).double()
    reference_online = copy.deepcopy(online)
    reference_projector = copy.deepcopy(projector)
    inputs = torch.randn(8, 3, 5, dtype=torch.float64)
    targets = torch.randn(8, 3, 4, dtype=torch.float64)
    roles = (ViewRole.GLOBAL, ViewRole.LOCAL, ViewRole.LOCAL)
    directions = sample_directions(3, 13, seed=77, device="cpu", dtype=torch.float64)
    term = SIGReg(multiply_by_n=True)

    def objective(activations, projection):
        z = projection(activations.flatten(0, 1)).reshape(8, 3, 3)
        stats = term.statistics(GroupedReadouts(z, roles), directions=directions)
        return term.finalize(stats).value

    partitions = inputs.split(partition)
    with torch.no_grad():
        cached = tuple(online(x) for x in partitions)
    replay = ReadoutReplay.differentiate(
        cached,
        projector.parameters(),
        lambda xs: objective(torch.cat(xs), projector),
        max_bytes=1_024,
    )
    with pytest.raises(ValueError, match="cache requires"):
        ReadoutReplay.differentiate(cached, projector.parameters(), lambda _: None, max_bytes=1)
    for index, (x, y) in enumerate(zip(partitions, targets.split(partition), strict=True)):
        rows = online(x)
        aux = (rows - y).square().sum() / targets.numel()
        surrogate = replay.surrogate(index, rows, include_parameters=index == 0)
        (surrogate + aux).backward()

    expected = reference_online(inputs)
    (objective(expected, reference_projector) + (expected - targets).square().mean()).backward()
    actual_params = [*online.parameters(), *projector.parameters()]
    expected_params = [*reference_online.parameters(), *reference_projector.parameters()]
    for actual, reference in zip(actual_params, expected_params, strict=True):
        torch.testing.assert_close(actual.grad, reference.grad, atol=1e-9, rtol=1e-7)
    assert projector[1].num_batches_tracked.item() == 1
    for actual, reference in zip(projector.buffers(), reference_projector.buffers(), strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.optim.AdamW(actual_params).step()
    torch.optim.AdamW(expected_params).step()
    for actual, reference in zip(actual_params, expected_params, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-7)


def test_conditional_adamw_with_empty_local_head_group():
    """Sharding leaves a declared head group empty on some optimizer owners."""
    Utils.initialize_model_parallel(1, 1)
    try:
        owns_head = dist.get_rank() % 2 == 0
        device = torch.device("cuda", torch.cuda.current_device())
        common, head = (nn.Parameter(torch.ones(4, device=device)) for _ in range(2))
        optimizer = FusedAdam(
            [
                {"params": [common]},
                {"params": [head] if owns_head else [], "update_clock": "power"},
            ],
            lr=0.01,
            weight_decay=0.01,
            adam_w_mode=True,
        )
        shared_updates = torch.zeros((), dtype=torch.int64, device=device)
        head_updates = torch.zeros(1, dtype=torch.int64, device=device)
        clock = ConditionalAdamWHeads(
            optimizer, ("power",), head_updates, shared_updates=shared_updates
        )
        expected = nn.Parameter(head.detach().clone())
        # Give the same optimizer kernel only the head updates it ought to see.
        oracle = FusedAdam([expected], lr=0.01, weight_decay=0.01, adam_w_mode=True)
        moments = ("exp_avg", "exp_avg_sq")
        zeros = torch.zeros_like(head)
        for attempt, active in enumerate((False, True, False, True)):
            previous_weight = head.detach().clone()
            previous_moments = {
                key: optimizer.state.get(head, {}).get(key, zeros).clone() for key in moments
            }
            clock.active = {"power"} if active else set()
            common.grad = torch.ones_like(common)
            head.grad = torch.full_like(head, attempt + 1)
            if active and owns_head:
                expected.grad = head.grad.clone()
                oracle.step()
            optimizer.step()
            shared_updates.add_(1)
            assert all(group["step"] == attempt + 1 for group in optimizer.param_groups)
            assert int(head_updates) == (attempt + 1) // 2
            torch.testing.assert_close(head, expected, atol=0, rtol=0)
            if not owns_head:
                assert head not in optimizer.state
                continue
            if not active:
                torch.testing.assert_close(head, previous_weight, atol=0, rtol=0)
            for key in moments:
                actual = optimizer.state.get(head, {}).get(key, zeros)
                reference = oracle.state.get(expected, {}).get(key, zeros)
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                if not active:
                    torch.testing.assert_close(actual, previous_moments[key], atol=0, rtol=0)
    finally:
        Utils.destroy_model_parallel()
