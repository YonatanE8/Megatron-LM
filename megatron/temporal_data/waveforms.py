# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bounded reads from regularly sampled waveform blocks, including multirate records with gaps."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from .schema import COLUMN_TYPES, EventBatch, SchemaError, TemporalBatch, int64


@dataclass(frozen=True)
class WaveformBlock:
    """One contiguous run on an integer clock. Arrays can be read-only NumPy memory maps."""

    channel_id: int
    start_us: int
    period_us: int
    first_source_seq: int
    value: np.ndarray
    observed: np.ndarray
    available_time_us: np.ndarray
    available_time_known: np.ndarray
    flag_known: np.ndarray
    flag_value: np.ndarray
    source_seq_step: int = 1

    def validate(self, nflags):
        """Validate the typed samples, flags, chunk offsets and physical time bounds."""
        n = len(self.value)
        for name in (
            "value",
            "observed",
            "available_time_us",
            "available_time_known",
            "flag_known",
            "flag_value",
        ):
            col = getattr(self, name)
            expected = (n, nflags) if name.startswith("flag_") else (n,)
            if col.shape != expected or col.dtype != np.dtype(COLUMN_TYPES[name]):
                raise SchemaError(f"invalid waveform {name} dimensions or dtype")
        start = int64(self.start_us, "start_us")
        period = int64(self.period_us, "period_us")
        first = int64(self.first_source_seq, "first_source_seq")
        seq_step = int64(self.source_seq_step, "source_seq_step")
        if seq_step <= 0:
            raise SchemaError("waveform source sequence step must be positive")
        if period <= 0 or n == 0:
            raise SchemaError("waveform blocks require a positive period and at least one sample")
        int64(start + (n - 1) * period, "last acquisition")
        int64(first + (n - 1) * seq_step, "last source sequence")

    @property
    def last_us(self):
        """Last measured tick, inclusive, independent of the next block's sampling rate."""
        return self.start_us + (len(self.value) - 1) * self.period_us


class WaveformRecording:
    """Index native blocks once and materialize only requested half-open sample ranges."""

    def __init__(self, record_key, blocks, channels, nflags):
        self.record_key = record_key
        self.channels = channels
        self.nflags = nflags
        by_channel = {}
        for block in blocks:
            block.validate(nflags)
            if block.channel_id not in channels:
                raise SchemaError(f"unregistered waveform channel {block.channel_id}")
            by_channel.setdefault(block.channel_id, []).append(block)
        self.series = {}
        for cid, runs in by_channel.items():
            runs.sort(key=lambda b: b.start_us)
            if any(a.last_us >= b.start_us for a, b in zip(runs, runs[1:])):
                raise SchemaError(f"overlapping waveform blocks on channel {cid}")
            self.series[cid] = ([b.start_us for b in runs], [b.last_us for b in runs], runs)

    def read(self, window, *, max_events, evidence_end_us=None):
        """Reconstruct typed event rows in source identity order within the bounded window."""
        if window.record_key != self.record_key or int64(max_events, "max_events") < 0:
            raise SchemaError("waveform record or window capacity mismatch")
        stop = window.b_us if evidence_end_us is None else int64(evidence_end_us, "evidence_end_us")
        if stop < window.b_us or stop - window.a_us >= 1 << 63:
            raise SchemaError("invalid waveform evidence boundary")
        selections, count = [], 0
        for cid, (starts, ends, runs) in self.series.items():
            for j in range(bisect_left(ends, window.a_us), bisect_left(starts, stop)):
                b = runs[j]
                lo = max(0, -((b.start_us - window.a_us) // b.period_us))
                hi = min(len(b.value), -((b.start_us - stop) // b.period_us))
                count += hi - lo
                if count > max_events:
                    raise SchemaError(f"{window.window_id}: waveform event budget exceeded")
                if hi > lo:
                    selections.append((b, lo, hi))
        arrays = {
            name: np.empty((count, self.nflags) if name.startswith("flag_") else count, dtype=dtype)
            for name, dtype in COLUMN_TYPES.items()
        }
        offset = 0
        for b, lo, hi in selections:
            n = hi - lo
            dst = slice(offset, offset + n)
            sample = slice(lo, hi)
            # Relative ticks span at most the checked window width, even for huge source epochs.
            step = np.arange(n, dtype=np.int64)
            arrays["event_time_us"][dst] = step * b.period_us + (b.start_us + lo * b.period_us)
            arrays["source_seq"][dst] = step * b.source_seq_step + (
                b.first_source_seq + lo * b.source_seq_step
            )
            arrays["channel_id"][dst] = b.channel_id
            for name in (
                "value",
                "observed",
                "available_time_us",
                "available_time_known",
                "flag_known",
                "flag_value",
            ):
                arrays[name][dst] = getattr(b, name)[sample]
            offset += n
        arrays["value"][~arrays["observed"]] = 0
        arrays["available_time_us"][~arrays["available_time_known"]] = 0
        arrays["flag_value"] &= arrays["flag_known"]
        order = np.lexsort((arrays["source_seq"], arrays["channel_id"], arrays["event_time_us"]))
        events = EventBatch(**arrays).select(order)
        events.validate(self.channels, self.nflags)
        return TemporalBatch(window, events)
