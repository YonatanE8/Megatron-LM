# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Select admissible temporal evidence before computing any learned features."""

import hashlib
from dataclasses import dataclass, replace

import numpy as np

from .patches import PatchIndex, PatchPolicy, index_patches
from .schema import SchemaError, TemporalBatch, int64


@dataclass(frozen=True)
class ViewPolicy:
    """Stable, epoch-replayable view policy; future query cells are supplied at issuance."""

    patches: PatchPolicy
    mode: str = "independent"
    fraction: float = 0.5
    block_us: int = 0
    epoch: int = 0
    view_id: int = 0
    version: str = "temporal-v1"
    enclosing_teacher: bool = False
    future_cells: tuple[tuple[int, int], ...] = ()  # (offset from origin, channel)
    teacher_subpatch_cap: int = 1

    def __post_init__(self):
        if self.mode not in ("independent", "block", "modality", "family", "future"):
            raise SchemaError(f"unknown view policy {self.mode}")
        if not 0 < self.fraction < 1 or (self.mode == "block" and self.block_us <= 0):
            raise SchemaError("invalid mask fraction or block duration")
        if self.teacher_subpatch_cap <= 0:
            raise SchemaError("teacher_subpatch_cap must be positive")


@dataclass(frozen=True)
class ViewPlan:
    """Predictor coordinates are public. Only the objective consumes the two alignment maps."""

    context: PatchIndex
    teacher: PatchIndex
    queries: np.ndarray
    prediction_rows: np.ndarray
    teacher_rows: np.ndarray
    reason: str = ""
    omitted_teacher_rows: int = 0


def selection_seed(seed, epoch, window_id, view_id, version):
    """Derive PCG64's seed from the v1 length-prefixed encoding."""
    digest = hashlib.sha256()
    for value in (seed, epoch, window_id, view_id, version):
        data = str(value).encode()
        digest.update(len(data).to_bytes(4, "little"))
        digest.update(data)
    return int.from_bytes(digest.digest()[:8], "little")


def _take(index, mask):
    keys, rows = index.keys[mask], index.rows[mask]
    inverse = np.full_like(index.inverse, -1)
    t, s = np.nonzero(rows >= 0)
    inverse[rows[t, s], 0], inverse[rows[t, s], 1] = t, s
    return PatchIndex(keys, rows, inverse)


def _observed(index, events):
    valid = index.rows >= 0
    result = np.zeros(valid.shape, dtype=bool)
    result[valid] = events.observed[index.rows[valid]]
    return result.any(axis=1)


def _future(batch, channels, policy):
    w, events, p = batch.window, batch.events, policy.patches
    requested = sorted(
        (int64(w.origin_us - w.a_us + int64(dt, "query offset"), "relative query time"), cid, 0)
        for dt, cid in policy.future_cells
    )
    keys = np.array(requested, dtype="<i8").reshape(-1, 3)
    if (
        len(set(requested)) != len(requested)
        or len(keys) * policy.teacher_subpatch_cap > p.max_tokens
    ):
        raise SchemaError("duplicate or over-budget scheduled queries")
    for start, cid, _ in requested:
        if (
            cid not in channels
            or channels[cid].role != "target"
            or start % p.widths_us[cid]
            or start < w.origin_us - w.a_us
        ):
            raise SchemaError("future schedule must name an aligned future target cell")
    issued = events.available_time_known & (events.available_time_us <= w.origin_us)
    scheduled = np.isin(
        events.channel_id, [cid for cid, c in channels.items() if c.role == "known_future"]
    )
    past = (events.event_time_us < w.b_us) & (events.event_time_us <= w.origin_us)
    allowed = issued & (past | scheduled)
    # Restrict measurement history to the declared half-open interval. Known-future schedules
    # may have later acquisition ticks inside explicitly declared evidence bounds.
    for start, cid, _ in requested:
        lo = int64(w.a_us + start, "cell start")
        hi = int64(lo + p.widths_us[cid], "cell end")
        relatives = [other for other, c in channels.items() if c.family == channels[cid].family]
        allowed &= ~(
            (events.event_time_us >= lo)
            & (events.event_time_us < hi)
            & np.isin(events.channel_id, relatives)
        )
    end = max([w.b_us, *(w.a_us + start + p.widths_us[cid] for start, cid, _ in requested)])
    context = index_patches(events, replace(w, b_us=end), p, include=allowed)
    rows, teacher_keys, prediction, omitted = [], [], [], 0
    for q, (start, cid, _) in enumerate(requested):
        lo = int64(w.a_us + start, "cell start")
        hi = int64(lo + p.widths_us[cid], "cell end")
        left, right = np.searchsorted(events.event_time_us, [lo, hi])
        evidence = np.flatnonzero(events.channel_id[left:right] == cid) + left
        omitted += max(0, len(evidence) - policy.teacher_subpatch_cap * p.slots)
        for ordinal, k in enumerate(
            range(0, min(len(evidence), policy.teacher_subpatch_cap * p.slots), p.slots)
        ):
            selected = evidence[k : k + p.slots]
            if not events.observed[selected].any():
                continue
            row = np.full(p.slots, -1, dtype="<i4")
            row[: len(selected)] = selected
            rows.append(row)
            teacher_keys.append((start, cid, ordinal))
            prediction.append(q)
    # Build inverse ownership on the supervision side only.
    trows = np.array(rows, dtype="<i4").reshape(-1, p.slots)
    ti = PatchIndex(
        np.array(teacher_keys, dtype="<i8").reshape(-1, 3),
        trows,
        np.full((len(events.value), 2), -1, dtype="<i4"),
    )
    teacher = _take(ti, slice(None))
    return ViewPlan(
        context,
        teacher,
        keys,
        np.array(prediction, dtype="<i4"),
        np.arange(len(prediction), dtype="<i4"),
        omitted_teacher_rows=omitted,
    )


def make_views(batch: TemporalBatch, channels, policy: ViewPolicy, *, seed: int):
    """Plan retrospective or origin-scheduled prediction for one independent recording window."""
    if policy.mode == "future":
        return _future(batch, channels, policy)
    w, events = batch.window, batch.events
    index = index_patches(events, w, policy.patches)
    observed = _observed(index, events)
    rng = np.random.Generator(
        np.random.PCG64(
            selection_seed(seed, policy.epoch, w.window_id, policy.view_id, policy.version)
        )
    )
    groups = [(int(start), channels[cid].family) for start, cid, _ in index.keys]
    candidates = sorted({group for group, valid in zip(groups, observed) if valid})
    hidden = np.zeros(len(groups), dtype=bool)
    selected = np.zeros(len(groups), dtype=bool)
    if len(candidates) >= 2:
        if policy.mode == "independent":
            n = max(1, min(len(candidates) - 1, int(len(candidates) * policy.fraction)))
            chosen = {candidates[i] for i in rng.choice(len(candidates), n, replace=False)}
        elif policy.mode == "block":
            t = candidates[rng.integers(len(candidates))][0]
            chosen = {group for group in candidates if t <= group[0] < t + policy.block_us}
        else:
            families = sorted({f for _, f in candidates})
            if policy.mode == "modality":
                mods = sorted(
                    {
                        channels[cid].modality_id
                        for (_, cid, _), ok in zip(index.keys, observed)
                        if ok
                    }
                )
                mod = mods[rng.integers(len(mods))]
                families = {c.family for c in channels.values() if c.modality_id == mod}
            else:
                families = {families[rng.integers(len(families))]}
            chosen = {g for g in groups if g[1] in families}
        selected = np.asarray([group in chosen for group in groups], dtype=bool)
        # Expand overlap in physical time across every channel in the selected derivation family,
        # including siblings with a different grid width or an all-missing patch.
        intervals = {}
        for (start, cid, _), group in zip(index.keys, groups):
            if group in chosen:
                intervals.setdefault(group[1], []).append(
                    (int(start), int(start) + policy.patches.widths_us[cid])
                )
        hidden = np.array(
            [
                any(
                    int(start) < hi and int(start) + policy.patches.widths_us[cid] > lo
                    for lo, hi in intervals.get(channels[cid].family, ())
                )
                for start, cid, _ in index.keys
            ]
        )
    # Overlapping sibling cells can extend beyond the selected interval. They are
    # excluded from context but must not introduce new queries outside that interval.
    eligible = selected & observed
    reason = ""
    if not eligible.any() or not (observed & ~hidden).any():
        reason = "insufficient target or context"
        eligible[:] = False
    context = _take(index, ~hidden)
    teacher = _take(index, slice(None) if policy.enclosing_teacher else eligible)
    queries = index.keys[eligible]
    target_map = {tuple(k): i for i, k in enumerate(teacher.keys)}
    return ViewPlan(
        context,
        teacher,
        queries,
        np.arange(len(queries), dtype="<i4"),
        np.array([target_map[tuple(k)] for k in queries], dtype="<i4"),
        reason,
    )
