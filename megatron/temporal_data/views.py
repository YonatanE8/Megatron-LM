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

    target_channels: tuple[int, ...] | None = None
    target_families: tuple[str, ...] | None = None
    target_groups: int | None = None
    min_context_cells: int = 1
    min_target_cells: int = 1
    max_attempts: int = 1

    def __post_init__(self):
        if self.mode not in ("independent", "block", "modality", "family", "future"):
            raise SchemaError(f"unknown view policy {self.mode}")
        if not 0 < self.fraction < 1 or (self.mode == "block" and self.block_us <= 0):
            raise SchemaError("invalid mask fraction or block duration")
        for name, kind in (("target_channels", int), ("target_families", str)):
            values = getattr(self, name)
            if values is not None:
                if not isinstance(values, (tuple, list)) or any(
                    type(v) is not kind for v in values
                ):
                    raise SchemaError(f"invalid {name}")
                object.__setattr__(self, name, tuple(values))
        if self.target_groups is not None and (
            self.mode != "independent"
            or type(self.target_groups) is not int
            or self.target_groups < 1
        ):
            raise SchemaError("target_groups must be positive and requires independent masking")
        if any(
            type(n) is not int or n < 1
            for n in (self.max_attempts, self.min_context_cells, self.min_target_cells)
        ):
            raise SchemaError("invalid retrospective coverage or attempt limit")
        if self.mode == "future" and (
            self.target_channels is not None
            or self.target_families is not None
            or (self.max_attempts, self.min_context_cells, self.min_target_cells) != (1, 1, 1)
        ):
            raise SchemaError("future queries must be specified by the fixed schedule")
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
    attempts: int = 1
    target_group_count: int = 0
    omitted_per_query: tuple[int, ...] = ()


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


def scheduled_context(batch, channels, policy):
    """Index only origin-admissible evidence and the issued prediction grid."""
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
    return context, keys


def _future(batch, channels, policy):
    context, keys = scheduled_context(batch, channels, policy)
    w, events, p = batch.window, batch.events, policy.patches
    rows, teacher_keys, prediction, omissions = [], [], [], []
    for q, (start, cid, _) in enumerate(keys.tolist()):
        lo = int64(w.a_us + start, "cell start")
        hi = int64(lo + p.widths_us[cid], "cell end")
        left, right = np.searchsorted(events.event_time_us, [lo, hi])
        evidence = np.flatnonzero(events.channel_id[left:right] == cid) + left
        omissions.append(max(0, len(evidence) - policy.teacher_subpatch_cap * p.slots))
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
        omitted_teacher_rows=sum(omissions),
        omitted_per_query=tuple(omissions),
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
    if policy.target_channels is not None and set(policy.target_channels) - channels.keys():
        raise SchemaError("unknown target channel")
    if policy.target_families is not None and set(policy.target_families) - {
        c.family for c in channels.values()
    }:
        raise SchemaError("unknown target family")
    allowed = (
        np.array(
            [
                channels[cid].role == "target"
                and (policy.target_channels is None or cid in policy.target_channels)
                and (
                    policy.target_families is None or channels[cid].family in policy.target_families
                )
                for _, cid, _ in index.keys
            ],
            dtype=bool,
        )
        & observed
    )
    candidates = sorted({group for group, ok in zip(groups, allowed) if ok})
    hidden = np.zeros(len(groups), dtype=bool)
    eligible = np.zeros(len(groups), dtype=bool)
    attempts = group_count = 0
    reason = "insufficient_target_groups"
    if len(candidates) >= max(2, policy.target_groups or 0):
        families = sorted({family for _, family in candidates})
        mods = sorted(
            {channels[cid].modality_id for (_, cid, _), ok in zip(index.keys, allowed) if ok}
        )
        for attempts in range(1, policy.max_attempts + 1):
            if policy.mode == "independent":
                n = policy.target_groups or max(
                    1, min(len(candidates) - 1, int(len(candidates) * policy.fraction))
                )
                chosen = {candidates[i] for i in rng.choice(len(candidates), n, replace=False)}
            elif policy.mode == "block":
                t = candidates[rng.integers(len(candidates))][0]
                chosen = {g for g in candidates if t <= g[0] < t + policy.block_us}
            elif policy.mode == "modality":
                mod = mods[rng.integers(len(mods))]
                chosen = {
                    g
                    for g, (_, cid, _), ok in zip(groups, index.keys, allowed)
                    if ok and channels[cid].modality_id == mod
                }
            else:
                family = families[rng.integers(len(families))]
                chosen = {g for g in candidates if g[1] == family}
            eligible = allowed & np.array([group in chosen for group in groups])
            intervals = {}
            for (start, cid, _), group, selected in zip(index.keys, groups, eligible):
                if selected:
                    intervals.setdefault(group[1], set()).add(
                        (int(start), int(start) + policy.patches.widths_us[cid])
                    )
            hidden = np.array(
                [
                    any(
                        int(start) < hi and int(start) + policy.patches.widths_us[cid] > lo
                        for lo, hi in intervals.get(channels[cid].family, ())
                    )
                    for start, cid, _ in index.keys
                ],
                dtype=bool,
            )
            group_count = len(chosen)
            if len(set(map(tuple, index.keys[eligible, :2]))) < policy.min_target_cells:
                reason = "insufficient_target_cells"
            elif (
                len(set(map(tuple, index.keys[observed & ~hidden, :2]))) < policy.min_context_cells
            ):
                reason = "insufficient_context_cells"
            else:
                reason = ""
                break
    if reason:
        eligible[:] = False
        hidden[:] = False
        group_count = 0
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
        attempts=attempts,
        target_group_count=group_count,
    )


def asof_prefix(batch, channels, patches, *, schedule_stop=None):
    """Index a strictly as-of measurement prefix and optional issued future inputs.

    `schedule_stop` is an exclusive, recipe-defined public bound. A later
    scheduled timestamp is admissible only for a known-future channel whose
    value was available by the origin.
    """
    window, events = batch.window, batch.events
    stop = window.b_us
    if schedule_stop is not None:
        stop = max(stop, int64(schedule_stop, "known-future stop"))
    issued = events.available_time_known & (events.available_time_us <= window.origin_us)
    measured = (events.event_time_us < window.b_us) & (events.event_time_us <= window.origin_us)
    future = np.isin(
        events.channel_id, [i for i, channel in channels.items() if channel.role == "known_future"]
    )
    return index_patches(
        events, replace(window, b_us=stop), patches, include=issued & (measured | future)
    )


def select_prefix_tokens(index, rows):
    """Select already-admissible tokens while retaining their original coordinates."""
    mask = np.zeros(len(index.keys), dtype=bool)
    mask[rows] = True
    return _take(index, mask)


def prefix_visibility(index, events, channels):
    """Latest availability/acquisition of the actual ordered slots in each patch."""
    result = np.empty(len(index.rows), dtype="<i8")
    for i, (key, rows) in enumerate(zip(index.keys, index.rows, strict=True)):
        selected = rows[rows >= 0]
        availability = events.available_time_us[selected]
        channel = channels[int(key[1])]
        if channel.role in ("known_future", "static"):
            result[i] = availability.max()
        else:
            result[i] = np.maximum(availability, events.event_time_us[selected]).max()
    return result
