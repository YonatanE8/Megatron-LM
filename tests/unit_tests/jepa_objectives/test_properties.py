# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Seeded independent oracles for ragged JEPA inputs and split statistics."""

from collections import defaultdict
from dataclasses import replace
from functools import reduce
from os import environ
from random import Random

import numpy as np
import pytest
import torch

from examples.jepa.targets import ScalarTarget, scalar_supervision
from megatron.core.models.jepa.multiview import GroupedReadouts, QueryKey, SampleKey, ViewRole
from megatron.core.models.jepa.statistics import ViewMomentPenalty, merge_moments
from megatron.temporal_data.features import materialize
from megatron.temporal_data.patches import PatchPolicy
from megatron.temporal_data.schema import ChannelSpec, EventBatch, TemporalBatch, Window
from megatron.temporal_data.views import asof_prefix, prefix_visibility


@pytest.mark.parametrize("seed", range(64))
def test_ragged_admission_and_forecast(seed):
    rng = Random(seed)
    width, slots = rng.randint(1, 8), rng.randint(1, 4)
    length, channels = rng.randint(0, 32), rng.randint(1, 5)
    specs = {
        c: ChannelSpec(
            c, 0, str(c), "1", "binary", "event", "known_future" if c % 2 else "target", str(c), "s"
        )
        for c in range(channels)
    }
    window = Window("fuzz", "entity", "", "series", str(seed), 0, 20, 19, "train")
    rows = []
    for i in range(length):
        tick, channel = rng.randrange(-2, 32), rng.randrange(channels)
        issued = tick + rng.randrange(-8 if channel % 2 else 0, 8)
        known, observed, flag = (bool(rng.getrandbits(1)) for _ in range(3))
        rows.append((tick, channel, i, issued, known, observed, rng.getrandbits(1), flag))
    rows.sort()

    def column(i, dtype):
        return np.array([row[i] for row in rows], dtype=dtype)

    flags = column(7, bool)[:, None]
    events = EventBatch(
        *(column(i, "<i8") for i in range(4)),
        column(4, bool),
        column(5, bool),
        column(6, "<f4"),
        np.ones_like(flags),
        flags,
    )
    policy = PatchPolicy(dict.fromkeys(specs, width), slots, 32)
    batch = TemporalBatch(window, events)
    schedule_stop = 27
    index = asof_prefix(batch, specs, policy, schedule_stop=schedule_stop)
    cells = defaultdict(list)
    for i, (tick, channel, _, issue, known, *_rest) in enumerate(rows):
        if 0 <= tick < schedule_stop and known and issue <= 19 and (tick < 20 or channel % 2):
            cells[(tick // width * width, channel)].append(i)
    expected = {}
    for (start, channel), indices in sorted(cells.items()):
        for i in range(0, len(indices), slots):
            expected[(start, channel, i // slots)] = indices[i : i + slots]
    assert tuple(map(tuple, index.keys)) == tuple(expected)
    assert [list(row[row >= 0]) for row in index.rows] == list(expected.values())
    visibility = [
        max(rows[i][3] if channel % 2 else max(rows[i][0], rows[i][3]) for i in indices)
        for (_, channel, _), indices in expected.items()
    ]
    assert prefix_visibility(index, events, specs).tolist() == visibility

    excluded = set(range(length)).difference(i for token in expected.values() for i in token)
    labels = events.value.copy()
    changed_flags = events.flag_value.copy()
    labels[sorted(excluded)] = np.nan
    changed_flags[sorted(excluded)] ^= True
    changed = replace(batch, events=replace(events, value=labels, flag_value=changed_flags))
    initial = materialize(batch, index, specs, {}, policy, [1, 4])
    perturbed = materialize(changed, index, specs, {}, policy, [1, 4])
    assert np.array_equal(initial.slots, perturbed.slots)
    assert np.array_equal(initial.geometry, perturbed.geometry)

    horizon, tolerance = rng.randint(1, 10), rng.randint(0, 5)
    query = QueryKey(SampleKey.from_temporal_window(window, "1"), horizon, (0,))
    expected_tick = 19 + horizon
    split_end = 26
    choices = sorted(
        (abs(tick - expected_tick), tick, -issue, seq, value)
        for tick, ch, seq, issue, known, observed, value, _ in rows
        if ch == 0
        and 19 < tick < split_end
        and known
        and issue < split_end
        and observed
        and abs(tick - expected_tick) <= tolerance
        and expected_tick < split_end
    )
    target = ScalarTarget(0, tolerance, "1", mean=0.5, scale=0.25)
    for ordering in (np.arange(length), np.array(rng.sample(range(length), length), dtype=int)):
        result = scalar_supervision(query, events.select(ordering), target, split_end=split_end)
        assert result.keys == (query,)
        assert result.valid.tolist() == [bool(choices)]
        assert result.values.item() == ((choices[0][-1] - 0.5) / 0.25 if choices else 0)


def _partitioned_moments(seed, device):
    rng = Random(seed)
    length, nviews, width = rng.randint(0, 32), rng.randint(1, 4), rng.randint(1, 5)
    nlanes = rng.randint(1, 4)
    roles = (ViewRole.GLOBAL,) + (ViewRole.LOCAL,) * (nviews - 1)
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randn(length, nviews, width, generator=generator, dtype=torch.float64)
    valid = torch.rand(length, nviews, generator=generator) >= 0.5
    rows = rows.masked_fill(~valid[..., None], float("nan")).to(device).requires_grad_()
    valid = valid.to(device)
    # Draw one common permutation, then assign each row to exactly one logical lane.
    order = rng.sample(range(length), length)
    partitions = [
        torch.tensor(order[lane::nlanes], dtype=torch.long, device=device) for lane in range(nlanes)
    ]
    penalty = ViewMomentPenalty(covariance=True)
    states = [
        penalty.statistics(GroupedReadouts(rows[ids], roles), valid[ids]) for ids in partitions
    ]
    supported = []
    counts = []
    for view, mask in zip(rows.unbind(1), valid.unbind(1), strict=True):
        clean = view[mask]
        counts.append(len(clean))
        if len(clean) >= 2:
            centered = clean - clean.mean(dim=0)
            covariance = centered.T @ centered / (len(clean) - 1)
            supported.append(
                sum(covariance[i, j].square() for i in range(width) for j in range(width) if i != j)
                / width
                if width > 1
                else clean.sum() * 0
            )
    expected = torch.stack(supported).mean() if supported else rows[:0].sum()
    expected_grad = torch.autograd.grad(expected, rows)[0]
    for order in (states, states[::-1]):
        actual = penalty.finalize(reduce(merge_moments, order))
        assert actual.view_counts.tolist() == counts
        assert actual.supported_views.item() == len(supported)
        torch.testing.assert_close(actual.value, expected, atol=1e-9, rtol=1e-7)
        actual_grad = torch.autograd.grad(actual.value, rows, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("seed", range(64))
def test_ragged_partition_invariance(seed):
    _partitioned_moments(seed, "cpu")


@pytest.fixture
def gpu_device():
    return torch.device("cuda", int(environ.get("LOCAL_RANK", "0")))


@pytest.mark.parametrize("seed", (0, 17, 63))
def test_gpu_ragged_partition_invariance(seed, gpu_device):
    _partitioned_moments(seed, gpu_device)


@pytest.mark.parametrize("seed", (0, 17, 63))
def test_gpu_document_edges(seed, gpu_device):
    from megatron.core.models.jepa.context import document_causal_edges

    rng = Random(seed)
    samples = [
        (rng.randint(0, 3), rng.randint(-5, 5), rng.random() < 0.25)
        for _ in range(rng.randint(0, 32))
    ]
    samples.extend(((0, -(2**63), False), (0, -(2**63) + 1, True)))
    documents, ticks, readouts = zip(*samples, strict=True)
    args = (
        torch.tensor(documents, dtype=torch.int64, device=gpu_device),
        torch.tensor(ticks, dtype=torch.int64, device=gpu_device),
        torch.tensor(readouts, dtype=torch.bool, device=gpu_device),
    )
    for window in (None, 1, 4, 2**63 - 1):
        for self_read in (False, True):
            expected = [
                [
                    (self_read and i == j and ri)
                    or (di == dj and not rj and tj <= ti and (window is None or ti - tj < window))
                    for j, (dj, tj, rj) in enumerate(samples)
                ]
                for i, (di, ti, ri) in enumerate(samples)
            ]
            result = document_causal_edges(*args, window=window, allow_readout_self=self_read)
            assert result.tolist() == expected
