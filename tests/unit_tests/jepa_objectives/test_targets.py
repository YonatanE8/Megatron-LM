# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X14: loss-only joins with deterministic ties and retained unsupported queries."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from examples.jepa.targets import (
    ScalarTarget,
    latent_interval,
    next_video_query,
    scalar_supervision,
)
from megatron.core.models.jepa.forecast import FixedQueryForecastHead
from megatron.core.models.jepa.multiview import (
    EncodedViews,
    Encoding,
    PublicViews,
    QueryKey,
    SampleKey,
    Supervision,
    ViewKey,
    ViewRole,
)
from megatron.core.models.jepa.objectives import TargetSource
from megatron.core.models.jepa.terms import MaskedRegression
from megatron.temporal_data.schema import EventBatch


def test_future_join():
    sample = SampleKey("series", "1", "train", "entity", "source", "prefix", 0, 100, 100)
    query = QueryKey(sample, 10, (0,))
    values = np.array([100, 1, 7, 0, 2, 9], dtype="<f4")
    times = np.array([100, 108, 108, 110, 112, 113], dtype="<i8")
    issue = np.array([100, 108, 115, 110, 112, 113], dtype="<i8")
    known = np.ones(6, dtype=bool)
    flags = np.empty((6, 0), dtype=bool)
    batch = EventBatch(
        times, np.zeros_like(times), np.arange(6), issue, known, known, values, flags, flags
    )
    declaration = ScalarTarget(0, 2, "kW")

    def join(indices, **kw):
        return scalar_supervision(
            query, batch.select(np.array(indices)), declaration, split_end=kw.get("split_end", 120)
        )

    assert join([1, 4]).values.item() == 1
    revised = join([1, 2, 4])
    assert revised.values.item() == 7
    assert not join([5]).valid.item()
    observed_zero = join([3])
    assert observed_zero.keys == (query,) and observed_zero.valid.item()
    assert observed_zero.values.item() == 0
    assert not join([0, 3], split_end=110).valid.item()
    assert latent_interval(query, duration=4, split_end=113) is None
    assert latent_interval(query, duration=4, split_end=114) == (110, 114)
    assert next_video_query(
        replace(sample, origin=30), start=0, frames=16, stride=2
    ).coordinate == (31,)


def test_partial_rgb_support_reaches_trainer():
    from examples.jepa.shared_training import SharedTraining

    origin = SampleKey("clip", "1", "train", "entity", "video", "prefix", 0, 16, 15)
    samples = (origin, replace(origin, draw=1))
    queries = tuple(QueryKey(sample, 1, (16,)) for sample in samples)
    readouts = torch.tensor(((1.0, 2.0), (3.0, -1.0)), dtype=torch.float64, requires_grad=True)
    encoded = EncodedViews(
        tuple(ViewKey(sample, 0, ViewRole.GLOBAL, "observed") for sample in samples),
        tuple(Encoding(row[None], row) for row in readouts),
    )
    head = FixedQueryForecastHead(2, (3, 1, 2)).double()
    with torch.no_grad():
        head.weight.copy_(torch.arange(12, dtype=torch.float64).reshape(6, 2) / 8)
        head.bias.zero_()
    recipe = SharedTraining.__new__(SharedTraining)
    recipe.context_group = None
    recipe.device = torch.device("cpu")
    recipe.target_channels = {}
    term = SimpleNamespace(name="pixels", head="rgb", kind="raw_mse", target="next_frame")
    recipe.auxiliary = (
        SimpleNamespace(spec=term, target=SimpleNamespace(source=TargetSource.RAW)),
    )
    recipe.model = SimpleNamespace(
        terms={"pixels": MaskedRegression("raw_mse")}, heads={"rgb": head}
    )
    values = torch.arange(12, dtype=torch.float64).reshape(2, 3, 1, 2) / 3
    partial = torch.zeros_like(values[:1], dtype=torch.bool)
    partial[0, 0, 0, 1] = partial[0, 2, 0, 0] = True
    values[:1][~partial] = float("nan")
    evidence = {
        queries[0]: (Supervision(queries[:1], values[:1], partial, "RGB/255", 1), None),
        queries[1]: (
            Supervision(queries[1:], values[1:], torch.tensor([True]), "RGB/255", 1),
            None,
        ),
    }
    batch = PublicViews(samples, (), queries)
    actual = recipe._aux_losses(encoded, batch, evidence)["pixels"]
    mask = torch.cat((partial, torch.ones_like(partial)))
    prediction = (readouts @ head.weight.T + head.bias).reshape_as(values)
    expected = (prediction[mask] - values[mask]).square().sum()
    assert actual.count.item() == 8
    torch.testing.assert_close(actual.total, expected, atol=1e-9, rtol=1e-7)
    params = [readouts, *head.parameters()]
    for measured, oracle in zip(
        torch.autograd.grad(actual.total, params),
        torch.autograd.grad(expected, params),
        strict=True,
    ):
        torch.testing.assert_close(measured, oracle, atol=1e-9, rtol=1e-7)
