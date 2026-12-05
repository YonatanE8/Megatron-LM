# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X14: loss-only joins with deterministic ties and retained unsupported queries."""

from dataclasses import replace

import numpy as np

from examples.jepa.targets import (
    ScalarTarget,
    latent_interval,
    next_video_query,
    scalar_supervision,
)
from megatron.core.models.jepa.multiview import QueryKey, SampleKey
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
