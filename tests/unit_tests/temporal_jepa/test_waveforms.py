# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent per-sample oracle for block-native waveform reads."""

from dataclasses import fields, replace

import numpy as np
import pytest

from megatron.temporal_data.patches import PatchPolicy, index_patches
from megatron.temporal_data.schema import COLUMN_TYPES, ChannelSpec, EventBatch, SchemaError, Window
from megatron.temporal_data.waveforms import WaveformBlock, WaveformRecording


def test_bounded_waveform_matches_event_oracle(tmp_path):
    epoch = 2**60 + 7
    channels = {
        cid: ChannelSpec(
            cid, cid, str(cid), "V", "continuous", "waveform", "target", str(cid), str(cid)
        )
        for cid in (1, 2)
    }
    blocks, oracle = [], []
    for cid, start, period, count, seq in (
        (1, 0, 2, 20000, 10),
        (1, 40300, 3, 8, 80000),
        (2, 39980, 149, 4, 4),
    ):
        path = tmp_path / f"values-{cid}-{start}.npy"
        tick = epoch + start + np.arange(count, dtype=np.int64) * period
        obs = np.arange(count) % 7 != 0
        known = np.arange(count) % 5 != 0
        flags = known[:, None]
        bits = np.ones((count, 1), dtype=bool)
        value = np.asarray(np.arange(count) % 13, dtype=np.float32)
        value[~obs] = np.nan
        np.save(path, value)
        block = WaveformBlock(
            cid,
            epoch + start,
            period,
            seq,
            np.load(path, mmap_mode="r"),
            obs,
            tick + 2,
            known,
            flags,
            bits,
        )
        blocks.append(block)
        for j in range(count):
            if 39970 <= int(tick[j]) - epoch < 40400:
                oracle.append(
                    (
                        int(tick[j]),
                        cid,
                        seq + j,
                        int(tick[j]) + 2 if known[j] else 0,
                        known[j],
                        obs[j],
                        value[j] if obs[j] else 0,
                        [known[j]],
                        [known[j]],
                    )
                )
    index = WaveformRecording(("fixture", "r"), list(reversed(blocks)), channels, 1)
    w = Window("fixture", "e", "", "r", "w", epoch + 39970, epoch + 40400, epoch + 40400, "test")
    actual = index.read(w, max_events=len(oracle))
    rows = sorted(oracle)
    expected = EventBatch(
        **{
            name: np.asarray(column, dtype=COLUMN_TYPES[name])
            for name, column in zip(COLUMN_TYPES, zip(*rows))
        }
    )
    for field in fields(expected):
        np.testing.assert_array_equal(
            getattr(actual.events, field.name), getattr(expected, field.name)
        )
    p = PatchPolicy({1: 23, 2: 150}, 3, 80)
    native = index_patches(actual.events, w, p)
    expanded = index_patches(expected, w, p)
    for field in fields(native):
        np.testing.assert_array_equal(getattr(native, field.name), getattr(expanded, field.name))
    with pytest.raises(SchemaError, match="budget"):
        index.read(w, max_events=len(oracle) - 1)
    gap = replace(w, a_us=epoch + 40140, b_us=epoch + 40200)
    assert len(index.read(gap, max_events=0).events.value) == 0
    with pytest.raises(SchemaError, match="overlapping"):
        WaveformRecording(("fixture", "r"), [blocks[0], blocks[0]], channels, 1)
