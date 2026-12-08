# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X19: rank-owned exact projector/statistics gradients on real GPU process groups."""

import copy
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from examples.jepa.config import read_profile
from examples.jepa.projector import project_global
from examples.jepa.shared_training import SharedProfile, SharedTraining, _projector
from examples.jepa.step import reduce_additive, reduce_statistics
from megatron.core.models.jepa.learner import build_learner
from megatron.core.models.jepa.multiview import GroupedReadouts, ViewRole
from megatron.core.models.jepa.statistics import SIGReg, sample_directions
from megatron.core.models.jepa.terms import ViewAgreement
from tests.unit_tests.test_utilities import Utils


def _match_partition(group, counts):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(17)
    values = torch.randn(sum(counts), 3, 4, device=device)
    global_values = values.clone().requires_grad_()
    rank = dist.get_rank(group)
    local_values = values[sum(counts[:rank]) : sum(counts[: rank + 1])].clone().requires_grad_()
    roles = (ViewRole.GLOBAL, ViewRole.LOCAL, ViewRole.LOCAL)
    projector = nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.GELU(), nn.Linear(6, 3)).to(
        device
    )
    reference = copy.deepcopy(projector)
    directions = sample_directions(3, 13, seed=31 + rank, device=device, group=group)
    regularizer = SIGReg(multiply_by_n=True, chunk_size=7)
    agreement = ViewAgreement("global_to_locals_mse")

    def measure(projected, reduce):
        result = agreement.additive(projected)
        sums = regularizer.statistics(projected, directions=directions)
        if reduce:
            result = reduce_additive(result, group)
            sums = reduce_statistics(sums, group)
        scalar = regularizer.finalize(sums)
        return result.total / result.count + 0.02 * scalar.value

    actual = project_global(projector, GroupedReadouts(local_values, roles), group)
    expected = GroupedReadouts(reference(global_values.flatten(0, 1)).reshape(-1, 3, 3), roles)
    value, oracle = measure(actual, True), measure(expected, False)
    torch.testing.assert_close(value, oracle, atol=1e-5, rtol=1e-4)
    value.backward()
    oracle.backward()
    torch.testing.assert_close(
        local_values.grad,
        global_values.grad[sum(counts[:rank]) : sum(counts[: rank + 1])],
        atol=1e-5,
        rtol=1e-4,
    )
    for p, q in zip(projector.parameters(), reference.parameters(), strict=True):
        dist.all_reduce(p.grad, group=group)
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
    for p, q in zip(projector.buffers(), reference.buffers(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)


def test_logical_projector_dp_partitions():
    Utils.initialize_model_parallel(1, 1)
    subgroups = []
    try:
        ranks = dist.get_world_size()
        for width in (1, 2, 4):
            if width > ranks:
                continue
            selected = None
            for start in range(0, ranks, width):
                members = list(range(start, min(start + width, ranks)))
                group = dist.new_group(members)
                if dist.get_rank() in members:
                    selected = group
                    subgroups.append(group)
            counts = {1: [6], 2: [0, 6], 4: [2, 0, 3, 1]}[width]
            _match_partition(selected, counts)
    finally:
        for group in subgroups:
            dist.destroy_process_group(group)
        Utils.destroy_model_parallel()


def test_single_contributor_matches_native_projector_and_adamw():
    Utils.initialize_model_parallel(1, 1)
    try:
        group = dist.group.WORLD
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(29)
        rows = torch.randn(6, 2, 4, device=device)
        adjoint = torch.randn(6, 2, 3, device=device)
        owns = group.rank() == group.size() - 1
        local = rows[: len(rows) if owns else 0].detach().requires_grad_()
        dense = rows.detach().requires_grad_()
        roles = (ViewRole.GLOBAL, ViewRole.LOCAL)
        projector = nn.Sequential(
            nn.Linear(4, 6), nn.BatchNorm1d(6, momentum=None), nn.GELU(), nn.Linear(6, 3)
        ).to(device)
        reference = copy.deepcopy(projector)
        actual = project_global(projector, GroupedReadouts(local, roles), group).values
        expected = reference(dense.flatten(0, 1)).reshape(6, 2, 3)
        torch.testing.assert_close(actual, expected[: len(local)], atol=0, rtol=0)
        (actual * adjoint[: len(local)]).sum().backward()
        (expected * adjoint).sum().backward()
        torch.testing.assert_close(local.grad, dense.grad[: len(local)], atol=0, rtol=0)
        for p, q in zip(projector.parameters(), reference.parameters(), strict=True):
            dist.all_reduce(p.grad, group=group)
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
        for p, q in zip(projector.buffers(), reference.buffers(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
        actual_opt = torch.optim.AdamW(projector.parameters())
        expected_opt = torch.optim.AdamW(reference.parameters())
        actual_opt.step()
        expected_opt.step()
        for p, q in zip(projector.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            torch.testing.assert_close(actual_opt.state[p], expected_opt.state[q], atol=0, rtol=0)

        before = [buffer.clone() for buffer in projector.buffers()]
        single = GroupedReadouts(local[:1, :1], roles[:1])
        assert project_global(projector, single, group).values.shape == (0, 1, 3)
        for buffer, saved in zip(projector.buffers(), before, strict=True):
            torch.testing.assert_close(buffer, saved, atol=0, rtol=0)
    finally:
        Utils.destroy_model_parallel()


def _check_empty_readout_replay(group, device):
    profile = SharedProfile(**read_profile("examples/jepa/configs/lejepa_image_ci.yaml"))
    runner = SharedTraining.__new__(SharedTraining)
    runner.profile, runner.device, runner.group = profile, device, group
    runner.roles = (ViewRole.GLOBAL,) * 2 + (ViewRole.LOCAL,) * 6
    program = runner._program()
    runner.coupled = program.terms
    runner.model = build_learner(
        None,
        program,
        encoder_factory=nn.Identity,
        roles=runner.roles,
        projector_factory=lambda: _projector(profile),
        readout_width=profile.width,
        projection_width=profile.projection_width,
        pg_collection=group,
    ).to(device)
    plan = SimpleNamespace(coefficients={t.spec.name: t.spec.coefficient(0) for t in program.terms})
    shape = (0, len(runner.roles), profile.width)
    cached = tuple(torch.empty(shape, device=device) for _ in range(2))
    replay, (value, reports, supported) = runner._readout_replay(cached, plan, 0)
    assert not supported and value.item() == 0
    assert all(report.tolist() == [0, 0] for report in reports.values())
    assert all(grad is None for _, grad in replay.parameter_gradients)
    assert runner.model.projector[1].num_batches_tracked.item() == 0
    for i, (rows, grad) in enumerate(zip(cached, replay.readout_gradients, strict=True)):
        assert grad is not None and grad.shape == rows.shape
        rows.requires_grad_()
        replay.surrogate(i, rows, include_parameters=i == 0).backward()
        torch.testing.assert_close(rows.grad, grad, atol=0, rtol=0)

    rows = torch.randn(2, len(runner.roles), profile.width, device=device)
    _, (value, _, supported) = runner._readout_replay((rows,), plan, 0)
    assert supported and torch.isfinite(value)
    assert runner.model.projector[1].num_batches_tracked.item() == 1


def test_replay_when_every_data_rank_has_no_admitted_readouts():
    Utils.initialize_model_parallel(1, 1)
    try:
        _check_empty_readout_replay(
            dist.group.WORLD, torch.device("cuda", torch.cuda.current_device())
        )
    finally:
        Utils.destroy_model_parallel()
