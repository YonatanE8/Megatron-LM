# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent geometry, cutoff and future-evidence perturbation oracles."""

from dataclasses import replace

import numpy as np
import pytest

from megatron.temporal_data.features import coordinates, materialize
from megatron.temporal_data.patches import PatchPolicy, index_patches
from megatron.temporal_data.schema import (
    ChannelSpec,
    EventBatch,
    SchemaError,
    TemporalBatch,
    Window,
)
from megatron.temporal_data.views import ViewPolicy, make_views


def timeline(ticks, cids, *, epoch=0):
    ticks = np.asarray(ticks, dtype="<i8") + epoch
    cids = np.array(cids, dtype="<i8")
    n = len(ticks)
    order = np.lexsort((np.arange(n), cids, ticks))
    flags = np.zeros((n, 1), dtype=bool)
    e = EventBatch(
        ticks,
        cids,
        np.arange(n, dtype="<i8"),
        ticks.copy(),
        np.ones(n, dtype=bool),
        np.ones(n, dtype=bool),
        np.arange(n, dtype="<f4"),
        flags,
        flags.copy(),
    ).select(order)
    channels = {
        i: ChannelSpec(
            i,
            int(i == 3),
            str(i),
            "V",
            "continuous",
            "event",
            "target",
            "pair" if i in (1, 2) else "third",
            str(i),
        )
        for i in (1, 2, 3)
    }
    stats = {str(i): {"mean": 0.0, "scale": 1.0, "count": 1, "unit": "V"} for i in channels}
    w = Window("d", "a", "", "r", "w", epoch, epoch + 40, epoch + 40, "train")
    return TemporalBatch(w, e), channels, stats


def test_patch_slots_and_inverse():
    batch, _, _ = timeline([0, 1, 1, 9, 10, 40], [1, 1, 3, 1, 1, 1])
    p = PatchPolicy({1: 10, 3: 10}, 2, 4)
    idx = index_patches(batch.events, batch.window, p)
    np.testing.assert_array_equal(idx.keys, [[0, 1, 0], [0, 1, 1], [0, 3, 0], [10, 1, 0]])
    np.testing.assert_array_equal(idx.rows, [[0, 1], [3, -1], [2, -1], [4, -1]])
    np.testing.assert_array_equal(idx.inverse, [[0, 0], [0, 1], [2, 0], [1, 0], [3, 0], [-1, -1]])
    with pytest.raises(SchemaError, match="budget"):
        index_patches(batch.events, batch.window, replace(p, max_tokens=3))


@pytest.mark.parametrize("mode", ["independent", "modality", "family", "block"])
def test_deterministic_view_policies(mode):
    ticks = np.repeat(np.arange(0, 40, 5), 3)
    batch, channels, _ = timeline(ticks, np.tile([1, 2, 3], 8))
    p = ViewPolicy(PatchPolicy({i: 10 for i in channels}, 2, 48), mode=mode, block_us=9)
    a = make_views(batch, channels, p, seed=17)
    b = make_views(batch, dict(reversed(channels.items())), p, seed=17)
    np.testing.assert_array_equal(a.context.keys, b.context.keys)
    np.testing.assert_array_equal(a.teacher.keys[a.teacher_rows], a.queries)
    assert len(a.queries) and len(a.context.keys) and not a.reason
    for start, cid, _ in a.queries:
        assert not any(
            t == start and channels[c].family == channels[cid].family for t, c, _ in a.context.keys
        )
    if mode == "independent":
        assert any(
            not np.array_equal(a.queries, make_views(batch, channels, p, seed=s).queries)
            for s in range(8)
        )


def test_overlapping_family_cells_do_not_expand_the_query_grid():
    ticks = np.repeat(np.arange(40), 3)
    batch, channels, _ = timeline(ticks, np.tile([1, 2, 3], 40))
    widths = {1: 6, 2: 10, 3: 4}
    policy = ViewPolicy(PatchPolicy(widths, 16, 64), mode="block", block_us=1)
    for seed in range(32):
        plan = make_views(batch, channels, policy, seed=seed)
        assert len(set(plan.queries[:, 0])) == 1
        for start, cid, _ in plan.queries:
            for other, sibling, _ in plan.context.keys:
                if channels[cid].family == channels[sibling].family:
                    assert start + widths[cid] <= other or other + widths[sibling] <= start


def test_only_admissible_evidence_reaches_student():
    prefix = [0, 4, 8, 10, 20, 30]
    p = ViewPolicy(
        PatchPolicy({1: 10, 2: 10, 3: 10}, 2, 16),
        mode="future",
        future_cells=((0, 1), (10, 1)),
        teacher_subpatch_cap=3,
    )
    outputs = []
    for epoch, future in [(0, []), (0, [40, 41, 42, 51]), (10**17, [40, 41, 42, 51])]:
        batch, ch, stats = timeline(prefix + future, [1] * (6 + len(future)), epoch=epoch)
        batch.events.available_time_us[5] += 100
        batch.events.flag_known[4, 0] = False
        batch.events.flag_value[4, 0] = bool(future)
        batch.events.value[5:] += 1000 * bool(future)
        plan = make_views(batch, ch, p, seed=17)
        x = materialize(batch, plan.context, ch, stats, p.patches, [5, 20])
        np.testing.assert_array_equal(plan.queries, [[40, 1, 0], [50, 1, 0]])
        np.testing.assert_array_equal(plan.prediction_rows, [0, 0, 1] if future else [])
        outputs.append((x.slots, x.geometry))
    for slots, geom in outputs[1:]:
        np.testing.assert_array_equal(slots, outputs[0][0])
        np.testing.assert_array_equal(geom, outputs[0][1])


def test_ragged_invariants_and_rejections():
    rng = np.random.default_rng(729)
    for n in (0, 1, 2, 9, 31, 58):
        ticks = rng.integers(0, 50, n)
        ids = rng.integers(1, 4, n)
        batch, channels, _ = timeline(ticks, ids, epoch=10**15)
        widths = {1: 7, 2: 11, 3: 3}
        index = index_patches(batch.events, batch.window, PatchPolicy(widths, 3, 80))
        groups = {}
        for row, (tick, cid) in enumerate(zip(batch.events.event_time_us, batch.events.channel_id)):
            offset = int(tick) - batch.window.a_us
            if offset < 40:
                groups.setdefault((offset - offset % widths[cid], int(cid)), []).append(row)
        expected = [
            (key + (j // 3,), rows[j : j + 3])
            for key, rows in sorted(groups.items())
            for j in range(0, len(rows), 3)
        ]
        assert [tuple(key) for key in index.keys] == [key for key, _ in expected]
        assert [row[row >= 0].tolist() for row in index.rows] == [rows for _, rows in expected]


def test_unseen_channel_requires_registered_scale_and_emits_indicator():
    batch, channels, stats = timeline([1, 2, 3], [1, 2, 2])
    policy = PatchPolicy({1: 10, 2: 10}, 4, 8)
    index = index_patches(batch.events, batch.window, policy)
    stats["2"].update(count=0, scale=None)
    with pytest.raises(SchemaError, match="unknown training statistics"):
        materialize(batch, index, channels, stats, policy, [10])
    stats["2"]["fallback_scale"] = 0.5
    feat = materialize(batch, index, channels, stats, policy, [10])
    np.testing.assert_array_equal(feat.geometry[:, -1], [0, 1])
    np.testing.assert_array_equal(feat.slots[1, :2, 0], [2.0, 4.0])
    stats["2"].update(count=1, mean=1, scale=1e-6)
    feat = materialize(batch, index, channels, stats, policy, [10])
    np.testing.assert_array_equal(feat.geometry[:, -1], [0, 0])
    np.testing.assert_array_equal(feat.slots[1, :2, 0], [0.0, 1e6])


def test_task_allowlist_hides_siblings_and_never_predicts_covariates():
    batch, channels, _ = timeline(np.repeat(np.arange(0, 40, 5), 3), np.tile([1, 2, 3], 8))
    channels[2] = replace(channels[2], role="past_only")
    p = ViewPolicy(
        PatchPolicy({1: 10, 2: 20, 3: 5}, 8, 64),
        target_channels=(1, 2),
        target_families=("pair",),
        target_groups=2,
        min_target_cells=2,
    )
    plan = make_views(batch, channels, p, seed=17)
    assert plan.target_group_count == len(plan.queries) == 2
    assert set(plan.queries[:, 1]) == {1}
    for start, _, _ in plan.queries:
        assert all(
            other + 20 <= start or other >= start + 10
            for other, cid, _ in plan.context.keys
            if cid == 2
        )
    excluded = {i: replace(c, role="past_only") for i, c in channels.items()}
    empty = make_views(batch, excluded, p, seed=17)
    assert empty.reason == "insufficient_target_groups" and not len(empty.queries)
    assert empty.attempts == 0


def test_retrospective_retries_are_bounded_and_replayable():
    batch, channels, _ = timeline([0, 0, 10, 20, 30], [1, 2, 3, 3, 3])
    p = ViewPolicy(
        PatchPolicy({1: 10, 2: 10, 3: 10}, 4, 8),
        target_groups=1,
        min_target_cells=2,
        max_attempts=8,
    )
    plans = [make_views(batch, channels, p, seed=s) for s in range(32)]
    seed, result = next((s, v) for s, v in enumerate(plans) if not v.reason and v.attempts > 1)
    replay = make_views(batch, channels, p, seed=seed)
    np.testing.assert_array_equal(result.queries, replay.queries)
    assert replay.attempts == result.attempts
    first = make_views(batch, channels, replace(p, max_attempts=1), seed=seed)
    assert first.reason == "insufficient_target_cells" and first.attempts == 1
    failed = make_views(batch, channels, replace(p, min_context_cells=99), seed=seed)
    assert failed.reason and not len(failed.queries) and failed.attempts == 8


def test_future_reports_capped_rows_per_scheduled_cell():
    batch, channels, _ = timeline([0, 40, 41, 42, 50], [1] * 5)
    policy = ViewPolicy(PatchPolicy({1: 10}, 1, 5), mode="future", future_cells=((0, 1), (10, 1)))
    plan = make_views(batch, channels, policy, seed=3)
    assert plan.omitted_teacher_rows == 2 and plan.omitted_per_query == (2, 0)
    np.testing.assert_array_equal(plan.queries[:, 0], [40, 50])
    np.testing.assert_array_equal(plan.teacher.rows[:, 0], [1, 4])


def test_fourier_phase_preserves_large_integer_offsets():
    _, channels, _ = timeline([], [])
    starts = [2**60 + 5, 2**60 + 6]
    keys = np.array([(t, 1, 0) for t in starts], dtype="<i8")
    geometry, _, _ = coordinates(keys, channels, [10, 37])
    phases = np.array([[2 * np.pi * (t % period) / period for period in (10, 37)] for t in starts])
    np.testing.assert_allclose(
        geometry[:, :4], np.column_stack((np.sin(phases), np.cos(phases))), atol=1e-7
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_only_retained_normalized_values_must_fit_float32(fallback):
    batch, channels, stats = timeline([1, 2, 3], [1, 2, 2])
    batch.events.value[1] = 3e38
    if fallback:
        stats["2"].update(count=0, scale=None, fallback_scale=1e-300)
    else:
        stats["2"].update(scale=1e-6)
    # A valid zero and an excluded extreme value must leave only finite encoder inputs.
    batch.events.value[2] = 0
    policy = PatchPolicy({1: 10, 2: 10}, 4, 8)
    subset = index_patches(
        batch.events, batch.window, policy, include=np.array([True, False, True])
    )
    assert np.isfinite(materialize(batch, subset, channels, stats, policy, [10]).slots).all()
    index = index_patches(batch.events, batch.window, policy)
    with pytest.raises(SchemaError, match="w: normalized observations.*channel 2"):
        materialize(batch, index, channels, stats, policy, [10])


def test_source_budget_precedes_index_allocation(monkeypatch):
    batch, _, _ = timeline([1] * 128, [1] * 128)
    policy = PatchPolicy({1: 10}, 2, 1)
    allocate = np.arange

    def bounded_range(*args, **kwargs):
        if len(range(*args)) > 2:
            pytest.fail("allocated row indices for an over-capacity window")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(np, "arange", bounded_range)
    with pytest.raises(SchemaError, match="128 rows"):
        index_patches(batch.events, batch.window, policy)
    include = np.zeros(128, dtype=bool)
    include[[3, 75]] = True
    index = index_patches(batch.events, batch.window, policy, include=include)
    np.testing.assert_array_equal(index.rows, [[3, 75]])
