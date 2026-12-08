# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X03: keyed view identities are stable across storage, workers and restarts."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from megatron.core.models.jepa.multiview import (
    PublicView,
    PublicViews,
    QueryKey,
    SampleKey,
    ViewKey,
    ViewRole,
)
from megatron.temporal_data.schema import Window


def plans(sample, epoch, reverse=False):
    views = []
    tokens = tuple((t,) for t in range(16))
    if reverse:
        tokens = tokens[::-1]
    for ordinal, role in enumerate((ViewRole.GLOBAL, ViewRole.LOCAL, ViewRole.LOCAL)):
        key = ViewKey(sample, ordinal, role, "same_span")
        count = 16 if ordinal == 0 else 8
        if sample.window == "empty_local" and ordinal == 2:
            count = 0
        ids = key.retain(tokens, count, run_seed=17, epoch=epoch)
        views.append((sample.window, ordinal, key.seed(17, epoch, "crop"), ids))
    return views


def make_plans(samples, workers, epoch, reverse=False):
    # Map and materialize in data-worker processes. The result never uses a process-local hash.
    from functools import partial

    return sorted(
        plan
        for group in DataLoader(
            samples,
            batch_size=None,
            num_workers=workers,
            collate_fn=partial(plans, epoch=epoch, reverse=reverse),
        )
        for plan in group
    )


def public_samples():
    legacy = Window("fixture", "entity", "", "r1", "complete", 0, 16, 16, "train")
    first = SampleKey.from_temporal_window(legacy, "v1")
    return [first, replace(first, recording="r2", window="empty_local")]


@pytest.mark.parametrize("ids", (range(19), range(31, 2, -3), range(-4, 13, 2), range(0)))
def test_range_retention_matches_materialized_ids(ids):
    key = ViewKey(public_samples()[0], 0, ViewRole.GLOBAL, "range")
    for epoch in (0, 1):
        for count in {0, len(ids) // 2, len(ids)}:
            kwargs = dict(run_seed=17, epoch=epoch, transform="patches", admission_attempt=3)
            actual = key.retain(ids, count, **kwargs)
            assert type(actual) is tuple
            assert actual == key.retain(list(ids), count, **kwargs)


def test_keyed_view_identity():
    samples = public_samples()
    base = make_plans(samples, 0, 0)
    assert base == make_plans(samples[::-1], 2, 0, reverse=True)
    assert base == sorted(make_plans(samples[:1], 0, 0) + make_plans(samples[1:], 0, 0))
    assert base != make_plans(samples, 0, 1)
    assert json.loads(subprocess.check_output([sys.executable, str(Path(__file__))])) == json.loads(
        json.dumps(base)
    )
    public = [
        PublicView(
            ViewKey(sample, ordinal, ViewRole.GLOBAL if ordinal == 0 else ViewRole.LOCAL, "crop"),
            ids,
            payload=None,
        )
        for sample in samples
        for window, ordinal, _, ids in base
        if window == sample.window
    ]
    queries = tuple(QueryKey(sample, 5, (0,)) for sample in samples)
    batch = PublicViews((*samples, None), tuple(public[::-1]), queries[::-1])
    assert batch.real_count == 2
    assert [v.valid for v in batch.views] == [True, True, True, True, True, False]
    assert batch.queries == queries
    assert len({(v.key, token) for v in batch.views for token in v.token_ids}) == 56
    foreign = replace(samples[0], split="test")
    with pytest.raises(ValueError, match="unowned sample"):
        PublicViews(tuple(samples), tuple(public), (QueryKey(foreign, 5, (0,)),))
    with pytest.raises(ValueError, match="duplicate view ordinal"):
        PublicViews(tuple(samples), (*public, public[0]))


if __name__ == "__main__":
    print(json.dumps(make_plans(public_samples(), 0, 0)))
