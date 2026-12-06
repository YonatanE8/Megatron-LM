# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X16: reduce additive and nonlinear validation terms over distinct populations."""

import json
import math
from statistics import variance
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from examples.jepa.shared_training import SharedTraining
from megatron.core.models.jepa.multiview import ViewRole
from megatron.core.models.jepa.objectives import LocalSumAndCount, TermSpec
from megatron.core.models.jepa.statistics import statistic_definitions
from tests.unit_tests.test_utilities import Utils


class ReadoutFixture(nn.Module):
    """Expose known decoder errors and readouts without substituting the reduction code."""

    def __init__(self, variance_term):
        super().__init__()
        self.accepted_updates = 0
        self.terms = nn.ModuleDict({"variance": variance_term})
        self.projector = nn.Sequential(
            nn.Linear(1, 1, bias=False),
            nn.BatchNorm1d(1, eps=0),
            nn.Identity(),
            nn.Linear(1, 1, bias=False),
        )
        with torch.no_grad():
            self.projector[0].weight.fill_(1)
            self.projector[-1].weight.fill_(1)

    def encode_views(self, indices):
        return indices

    def readouts(self, indices):
        values = self.projector[0].weight.new_tensor([-0.1, 0.0, 0.1, 0.0, 4.0, 4.2])
        return SimpleNamespace(values=values[indices, None, None].expand(-1, 2, 1))


def _score(group, capsys):
    moment = TermSpec("variance", "variance_hinge", 1, "projected_views", 0.25, min_support=2)
    raw = TermSpec("raw", "scalar_l1", 1, "prefix", 0.5, min_support=1)
    definition = statistic_definitions()[("variance_hinge", 1)]
    model = ReadoutFixture(definition.factory(moment)).cuda()
    device = next(model.parameters()).device
    coupled = SimpleNamespace(spec=moment, definition=definition)
    additive = SimpleNamespace(spec=raw)

    def auxiliary(indices, _batch, _records):
        errors = torch.tensor([1, 1, 1, 0, 0, 5], dtype=torch.float32, device=device)
        selected = errors[indices]
        return {"raw": LocalSumAndCount(selected.sum(), (selected > 0).sum())}

    runner = SimpleNamespace(
        model=model,
        group=group,
        profile=SimpleNamespace(
            profile="lejepa_temporal", global_batch=4, distributed_stats=True, seed=17
        ),
        device=device,
        local_bn=False,
        roles=(ViewRole.GLOBAL, ViewRole.LOCAL),
        program=SimpleNamespace(terms=(additive, coupled)),
        coupled=(coupled,),
        auxiliary=(additive,),
        sources={"validation": range(6)},
        reader_owner=True,
        loss_owner=True,
        audit_owner=True,
        io_group=group,
        loss_group=group,
        pipeline_group=None,
        reader_group=None,
        state=SimpleNamespace(consumed_valid_samples=0),
        _microbatch=lambda _, indices, *args, **kwargs: [i for i, _ in indices],
        _targets=lambda *args: None,
        _share_batches=lambda batches, records: (batches, records),
        _aux_losses=auxiliary,
    )
    runner._objective = SharedTraining._objective.__get__(runner)
    capsys.readouterr()
    SharedTraining.run_eval(runner, prefix="test", iteration=0)
    assert model.training and runner.state.consumed_valid_samples == 6
    output = capsys.readouterr().out
    if group.rank() == 0:
        report = json.loads(output)

        def penalty(rows):
            return max(0, 1 - math.sqrt(variance(rows) + 1e-4))

        rows = [-0.1, 0.0, 0.1, 0.0, 4.0, 4.2]
        batchwise = (penalty(rows[:4]) + penalty(rows[4:])) / 2
        assert abs(batchwise - penalty(rows)) > 0.5
        assert report["terms"]["raw"] == {"value": 2, "count": 4}
        assert report["terms"]["variance"]["count"] == 2
        assert report["terms"]["variance"]["value"] == pytest.approx(batchwise, abs=1e-6)
        assert report["objective"] == pytest.approx(0.5 * 2 + 0.25 * batchwise, abs=1e-6)


def test_fixed_batch_validation_aggregation(capsys):
    Utils.initialize_model_parallel(1, 1)
    groups = []
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        assert world == 4
        for width in (1, 2):
            for start in range(0, world, width):
                members = list(range(start, start + width))
                group = dist.new_group(members)
                if rank in members:
                    groups.append(group)
            _score(groups[-1], capsys)
    finally:
        for group in groups:
            dist.destroy_process_group(group)
        Utils.destroy_model_parallel()
