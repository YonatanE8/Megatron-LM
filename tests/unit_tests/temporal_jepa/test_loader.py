# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Finite-pass ownership and trainer-authoritative cursor tests."""

import multiprocessing
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.timeseries.data import TemporalDataset, publish
from examples.timeseries.prepare import prepare_events, prepare_uci
from examples.timeseries.runner import PrefetchedViews, RecipeData, SmokeConfig, WindowSchedule
from megatron.temporal_data.schema import SchemaError
from tests.unit_tests.temporal_jepa.test_data import source_dir


def test_logical_cursor_and_finite_evaluation():
    committed = [0]

    def lanes(progress):
        return [
            WindowSchedule(
                range(9), rank=r, size=2, global_batch=4, committed=progress, eval_batches=3
            )
            for r in (0, 1)
        ]

    train = lanes(lambda: committed[0])
    assert [next(train[r]) for r in (0, 1, 0, 1)] == [0, 1, 2, 3]
    committed[0] = 4
    resumed = lanes(lambda: committed[0])
    assert (
        [next(train[r]) for r in (0, 1, 0, 1)]
        == [next(resumed[r]) for r in (0, 1, 0, 1)]
        == [4, 5, 6, 7]
    )
    committed[0] = 8
    assert [next(train[r]) for r in (0, 1, 0, 1)] == [8, None, None, None]
    committed[0] = 9
    with pytest.raises(StopIteration):
        next(train[0])
    evaluation = lanes(None)
    for _ in range(2):
        assert [next(evaluation[r]) for r in (0, 1) * 6] == [*range(9), None, None, None]


def test_grouped_microbatches_preserve_each_data_lanes_window_order():
    for rank in (0, 1):
        common = dict(rank=rank, size=2, global_batch=8, eval_batches=2)
        single = WindowSchedule(range(13), **common)
        grouped = WindowSchedule(range(13), **common, micro_batch=2)
        for _ in range(2):
            assert [next(single) for _ in range(8)] == [
                window for _ in range(4) for window in next(grouped)
            ]


def test_prospective_public_reader_uses_schedule_to_bound_teacher_horizon(tmp_path):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if archive is None:
        pytest.skip("provision the public UCI archive")
    manifest = prepare_uci(Path(archive), tmp_path / "data", irregular=True)
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    cfg = replace(
        cfg,
        view={
            "mode": "future",
            "future_cells": [[0, 0], [240_000_000, 0]],
            "teacher_subpatch_cap": 2,
        },
    )
    data = RecipeData(manifest, cfg)
    for i in data.indices["train"]:
        x, q, teacher, plan = data.views(i)
        if len(plan.teacher_rows):
            break
    else:
        pytest.fail("public prospective schedule returned no eligible training teacher")
    w = data.ds.windows[i]
    assert data.ds[i].events.event_time_us.max() < w.b_us
    batch = data.ds.read_window(i, evidence_end_us=data.evidence_end(w))
    student_rows = plan.context.rows[plan.context.rows >= 0]
    teacher_rows = plan.teacher.rows[plan.teacher.rows >= 0]
    assert np.all(batch.events.event_time_us[student_rows] < w.b_us)
    assert np.all(batch.events.event_time_us[teacher_rows] >= w.origin_us)
    assert len(q) == 2 and len(teacher.channel) and len(x.channel)
    with pytest.raises(SchemaError, match="crosses split"):
        data.ds.read_window(i, evidence_end_us=data.ds.splits["intervals"]["train"][1] + 1)


def test_two_spawned_workers_preserve_views_across_prefetch_and_replay(tmp_path):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if not archive:
        pytest.skip("provision the public UCI ZIP for the worker replay test")
    path = prepare_uci(Path(archive), tmp_path / "public", True)
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    ds = RecipeData(path, cfg)
    ids = ds.indices["train"][:12:2]
    workers = PrefetchedViews(ds, 2)
    try:
        for i in [*ids[:2], ids[1], *ids[2:], ds.indices["validation"][1], None]:
            expected = ds.views(i)
            observed = workers.get(i, 2)
            for a, b in zip(expected[:3], observed[:3], strict=True):
                if isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                else:
                    for name in ("slots", "geometry", "channel", "modality"):
                        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
            np.testing.assert_array_equal(expected[3].queries, observed[3].queries)
            np.testing.assert_array_equal(expected[3].prediction_rows, observed[3].prediction_rows)
            assert len(workers.pending) <= 3
    finally:
        workers.close()


def test_length_buckets_preserve_bounded_membership_and_restore_order(tmp_path):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if not archive:
        pytest.skip("provision the public UCI ZIP for the bucket test")
    path = prepare_uci(Path(archive), tmp_path / "public", True)
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    original = RecipeData(path, cfg)
    bucketed = RecipeData(path, replace(cfg, bucket_windows=9))
    before, after = (d.indices["train"] for d in (original, bucketed))
    assert len(before) == len(after) == len(set(after))
    for start in range(0, len(before), 9):
        group = before[start : start + 9]
        expected = sorted(group, key=lambda i: len(original.views(i)[0].channel))
        assert after[start : start + 9] == expected
    for split in ("test", "validation"):
        assert original.indices[split] == bucketed.indices[split]
    assert RecipeData(path, replace(cfg, bucket_windows=9)).contract == bucketed.contract
    for rank in (0, 1):
        loader = WindowSchedule(after, rank=rank, size=2, global_batch=4, committed=lambda: 8)
        assert [next(loader), next(loader)] == [after[8 + rank], after[10 + rank]]


def test_cross_epoch_tail_and_view_replay(tmp_path, monkeypatch):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if not archive:
        pytest.skip("provision the public UCI ZIP for the epoch test")
    path = prepare_uci(Path(archive), tmp_path / "public", False)
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    monkeypatch.setenv("MEGATRON_TEMPORAL_INDEX_DIR", str(tmp_path / "indices"))
    data = RecipeData(path, cfg)
    peer = RecipeData(path, cfg)
    assert not peer.ds.records
    n = len(data.indices["train"])
    start = [n - 1]

    def lanes(source):
        return [
            WindowSchedule(
                source.indices["train"],
                rank=r,
                size=2,
                global_batch=4,
                committed=lambda: start[0],
                epoch_order=source.train_order,
            )
            for r in (0, 1)
        ]

    loaders = lanes(data)
    assert [next(loaders[r]) for r in (0, 1, 0, 1)] == [data.indices["train"][-1], None, None, None]
    start[0] = n
    restored = lanes(peer)
    ids = [next(loaders[r]) for r in (0, 1, 0, 1)]
    assert ids == [next(restored[r]) for r in (0, 1, 0, 1)]
    assert {i % len(data.ds) for i in data.train_order(1)} == set(data.indices["train"])
    assert all(i // len(data.ds) == 1 for i in ids)
    workers = PrefetchedViews(peer, 2)
    try:
        for i in ids:
            v = data.views(i)[3]
            np.testing.assert_array_equal(workers.get(i, 2)[3].queries, v.queries)
            assert not np.array_equal(data.views(i % len(data.ds))[3].queries, v.queries)
    finally:
        workers.close()
    limited = RecipeData(path, replace(cfg, attention_budget=1))
    assert not limited.indices["train"] and limited.rejected["train/attention_budget"] >= n


def _admit_on_rank(rank, manifest, cfg, cache, output):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="2",
        MASTER_ADDR="localhost",
        MASTER_PORT="1",
        MEGATRON_TEMPORAL_INDEX_DIR=str(cache),
    )
    try:
        source = RecipeData(manifest, cfg, distributed_launch=True)
        output.put((rank, bool(source.ds.records), source.contract["schedule"]))
    except Exception as exc:
        output.put((rank, False, str(exc)))


def test_cold_distributed_index_opens_records_only_on_rank_zero(tmp_path):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if not archive:
        pytest.skip("provision the public UCI ZIP for the distributed admission test")
    pytest.importorskip("torch.distributed")
    manifest = prepare_uci(Path(archive), tmp_path / "public", False)
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    ctx = multiprocessing.get_context("spawn")
    output = ctx.Queue()
    processes = [
        ctx.Process(target=_admit_on_rank, args=(rank, manifest, cfg, tmp_path / "cache", output))
        for rank in (1, 0)
    ]
    try:
        for proc in processes:
            proc.start()
        first, peer = sorted(output.get(timeout=75) for _ in processes)
        assert first[:2] == (0, True) and peer[:2] == (1, False)
        assert first[-1] == peer[-1] and len(first[-1]) == 64
    finally:
        for proc in processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        output.close()


def test_held_out_order_uses_prediction_time_in_a_shuffled_manifest(tmp_path):
    dataset = TemporalDataset(prepare_events(source_dir(tmp_path / "source"), tmp_path / "input"))
    a, b = dataset.windows
    windows = [
        a,
        *(
            replace(b, window_id=name, origin_us=t)
            for name, t in [("last", 150), ("first-b", 90), ("middle", 120), ("first-a", 90)]
        ),
    ]
    manifest = publish(
        tmp_path / "shuffled",
        dataset.registry,
        windows,
        dataset.records.items(),
        splits=dataset.splits,
    )
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    for supervised in (False, True):
        data = RecipeData(manifest, cfg, supervised=supervised)
        assert [windows[i].window_id for i in data.indices["test"]] == [
            "first-a",
            "first-b",
            "middle",
            "last",
        ]


def test_per_channel_duration_reaches_reader_views_and_feature_contract(tmp_path):
    manifest = prepare_events(source_dir(tmp_path / "source"), tmp_path / "input")
    cfg = SmokeConfig.read(
        Path(__file__).resolve().parents[3] / "examples/timeseries/configs/smoke.yaml"
    )
    default = RecipeData(manifest, cfg)
    data = RecipeData(manifest, replace(cfg, channel_widths_us={"2": 100}))
    assert "channel_widths_us" not in default.contract["geometry"]
    assert data.contract["geometry"]["channel_widths_us"] == {"2": 100}
    assert data.patches.widths_us == {1: 240_000_000, 2: 100}
    plan = data.views(0)[3]
    assert (100, 2, 0) in set(map(tuple, plan.context.keys))
    np.testing.assert_array_equal(
        data.views(0)[1][:, -len(data.ds.channels) :].sum(axis=1), np.ones(len(plan.queries))
    )
    with pytest.raises(SchemaError, match="registered channel"):
        RecipeData(manifest, replace(cfg, channel_widths_us={"99": 5}))
