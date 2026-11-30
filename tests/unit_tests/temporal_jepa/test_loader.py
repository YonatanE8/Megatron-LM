# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Finite-pass ownership and trainer-authoritative cursor tests."""

import pytest

from examples.timeseries.runner import WindowSchedule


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
