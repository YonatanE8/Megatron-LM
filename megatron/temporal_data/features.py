# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""View-local patch preparation. The predictor never receives source indices or target masks."""

from dataclasses import dataclass

import numpy as np

from .schema import SchemaError


@dataclass(frozen=True)
class PatchFeatures:
    """Frontend inputs for one independent stream with compact channel and modality indices."""

    slots: np.ndarray
    geometry: np.ndarray
    channel: np.ndarray
    modality: np.ndarray


def coordinates(keys, channels, periods_us):
    """Materialize view-independent physical coordinates for context or scheduled queries."""
    periods = np.asarray(periods_us)
    if (
        periods.ndim != 1
        or not len(periods)
        or not np.isfinite(periods).all()
        or np.any(periods <= 0)
    ):
        raise SchemaError("Fourier periods must be finite positive durations")
    # Reduce integer microseconds before promotion so adjacent ticks remain distinct
    # even for relative times above the exact integer range of binary64.
    ticks = keys[:, 0]
    phase = (ticks[:, None] % periods) * (2 * np.pi / periods)
    start = ticks.astype(np.float64)
    geometry = np.column_stack(
        (np.sin(phase), np.cos(phase), np.log1p(np.abs(start) / 1e6))
    ).astype("<f4")
    channel_order = {cid: i for i, cid in enumerate(sorted(channels))}
    modality_order = {
        mid: i for i, mid in enumerate(sorted({ch.modality_id for ch in channels.values()}))
    }
    cids = keys[:, 1]
    return (
        geometry,
        np.array([channel_order[c] for c in cids], dtype="<i8"),
        np.array([modality_order[channels[c].modality_id] for c in cids], dtype="<i8"),
    )


def history_gap_features(events, index):
    """Compute preceding-observation timing from the rows of one retained view."""
    rows, keys = index.rows, index.keys
    gap = np.zeros((len(keys), 2), dtype="<f4")
    for c in np.unique(keys[:, 1]):
        last = None
        for i in np.flatnonzero(keys[:, 1] == c):
            selected = rows[i, rows[i] >= 0]
            first = int(events.event_time_us[selected[0]])
            gap[i, 0] = np.log1p((first - last) / 1e6) if last is not None else 0
            gap[i, 1] = last is None
            observed = selected[events.observed[selected]]
            if observed.size:
                last = int(events.event_time_us[observed[-1]])
    return gap


def materialize(batch, index, channels, normalizer, policy, periods_us, *, history_gaps=True):
    """Project only retained source rows to canonical slot values and elapsed-time features."""
    rows = index.rows
    events = batch.events
    valid = rows >= 0
    token, slot = np.nonzero(valid)
    source = rows[valid]
    n, k = rows.shape
    f = events.flag_known.shape[1]
    slots = np.zeros((n, k, 4 + 2 * f), dtype="<f4")
    geom, cid, mid = coordinates(index.keys, channels, periods_us)
    obs = events.observed[source]
    # Never fetch an excluded, missing or padding payload into an arithmetic operation.
    slots[token, slot, 1] = 1
    slots[token, slot, 2] = obs
    actual = events.event_time_us[source] - batch.window.a_us
    widths = np.array([policy.widths_us[c] for c in index.keys[:, 1]], dtype="<i8")
    slots[token, slot, 3] = (actual - index.keys[token, 0]) / widths[token]
    known = events.flag_known[source]
    slots[token, slot, 4 : 4 + f] = known
    slots[token, slot, 4 + f :] = events.flag_value[source] & known
    indicator = any("fallback_scale" in stats for stats in normalizer.values())
    gap = np.zeros((n, 3 + int(indicator)), dtype="<f4")
    gap[:, 2] = np.log1p(widths / 1e6)
    for c in np.unique(index.keys[:, 1]):
        take = (index.keys[token, 1] == c) & obs
        values = events.value[source[take]]
        if channels[c].kind == "continuous":
            stats = normalizer[str(c)]
            if indicator:
                gap[index.keys[:, 1] == c, 3] = stats["count"] == 0
            if len(values):
                scale = stats["scale"] if stats["count"] else stats.get("fallback_scale")
                if scale is None or stats["unit"] != channels[c].unit:
                    raise SchemaError(f"unknown training statistics for channel {c}")
                center = stats["mean"] if stats["count"] else 0.0
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    values = ((values.astype("float64") - center) / scale).astype("<f4")
                if not np.isfinite(values).all():
                    raise SchemaError(
                        f"{batch.window.window_id}: normalized observations exceed float32 "
                        f"range for channel {c}"
                    )
        slots[token[take], slot[take], 0] = values
    if history_gaps:
        gap[:, :2] = history_gap_features(events, index)
    return PatchFeatures(slots, np.column_stack((geom, gap)), cid, mid)
