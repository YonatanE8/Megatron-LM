# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent sparse task and label oracles for different supervised heads."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.timeseries.tasks import LabelTable, SupervisedTask


@pytest.mark.parametrize(
    "kind,loss,outputs,unit",
    [
        ("sequence", "multiclass", 3, "class"),
        ("token", "binary", 1, "bit"),
        ("forecast", "mae", 2, "kW"),
        ("forecast", "mse", 2, "kW"),
    ],
)
def test_fixed_grid_is_independent_of_sparse_supervised_labels(kind, loss, outputs, unit):
    w = SimpleNamespace(window_id="w", origin_us=80, b_us=80, a_us=0)
    ds = SimpleNamespace(windows=[w], channels={3: None, 8: None}, splits={"mode": "entity"})
    prefix = np.array([[0, 3, 0], [10, 8, 0], [20, 3, 0]])
    task = SupervisedTask(
        1,
        kind,
        loss,
        outputs,
        unit,
        () if kind == "sequence" else (3,),
        (5, 10) if kind == "forecast" else (),
    )
    fields = {
        "sequence": {},
        "token": {"start_us": 20, "channel_id": 3, "ordinal": 0},
        "forecast": {"horizon_us": 10, "target_id": 3},
    }[kind]
    value = {"sequence": 2, "token": 0, "forecast": [1.5, -3]}[kind]
    payload = {
        "version": 1,
        "granularity": kind,
        "unit": unit,
        "manifest_sha256": "digest",
        "labels": [],
    }
    with pytest.raises(ValueError, match="label version"):
        LabelTable(task, {**payload, "version": True}, ds, "digest")
    with pytest.raises(ValueError, match="task version"):
        SupervisedTask(True, "sequence", "binary", 1, "bit")
    grid, rows = task.grid(prefix)
    empty = LabelTable(task, payload, ds, "digest")
    assert not empty.join(w.window_id, grid)[1].any()
    if kind == "token":
        assert rows.tolist() == [0, 2] and grid == [(0, 3, 0), (20, 3, 0)]
    if kind == "forecast":
        assert grid == [(5, 3), (10, 3)]
    payload["labels"].append(
        {"window_id": "w", "origin_us": 80, "label_valid": True, "value": value, **fields}
    )
    y, valid = LabelTable(task, payload, ds, "digest").join("w", grid)
    assert valid.tolist() == [False] * (len(grid) - 1) + [True]
    np.testing.assert_array_equal(y[-1].reshape(-1), np.array(value).reshape(-1))
    payload["labels"].append(payload["labels"][0].copy())
    with pytest.raises(ValueError, match="duplicate"):
        LabelTable(task, payload, ds, "digest")


def test_forecast_labels_respect_half_open_split_without_removing_queries():
    window = SimpleNamespace(window_id="history", origin_us=80, split="train")
    dataset = SimpleNamespace(
        windows=[window],
        channels={3: None},
        splits={"mode": "chronological", "intervals": {"train": [0, 90]}},
    )
    task = SupervisedTask(1, "forecast", "mae", 1, "kW", (3,), (9, 10, 20))
    grid, _ = task.grid(None)
    rows = [
        {
            "window_id": "history",
            "origin_us": 80,
            "horizon_us": h,
            "target_id": 3,
            "label_valid": h == 9,
            "value": 0.0,
        }
        for h in (9, 10)
    ]
    payload = {
        "manifest_sha256": "digest",
        "version": 1,
        "unit": "kW",
        "granularity": "forecast",
        "labels": rows,
    }
    labels = LabelTable(task, payload, dataset, "digest")
    assert grid == [(9, 3), (10, 3), (20, 3)]
    assert labels.join("history", grid)[1].tolist() == [True, False, False]
    rows[1]["label_valid"] = True
    with pytest.raises(ValueError, match="crosses its chronological split"):
        LabelTable(task, payload, dataset, "digest")


@pytest.mark.parametrize("width,value", [(2, [[1.0, 2.0]]), (1, [[0.0]]), (1, "0")])
def test_label_payload_has_declared_numeric_dimensions(width, value):
    window = SimpleNamespace(window_id="w", origin_us=80)
    dataset = SimpleNamespace(windows=[window], channels={}, splits={"mode": "entity"})
    task = SupervisedTask(1, "sequence", "mae", width, "V")
    row = {"window_id": "w", "origin_us": 80, "label_valid": True, "value": value}
    payload = {
        "manifest_sha256": "digest",
        "version": 1,
        "unit": "V",
        "granularity": "sequence",
        "labels": [row],
    }
    with pytest.raises(ValueError, match="label"):
        LabelTable(task, payload, dataset, "digest")
