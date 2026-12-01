# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bounded source-native patch indices. Cell identity uses integer physical time."""

from dataclasses import dataclass

import numpy as np

from .schema import EventBatch, SchemaError, Window, int64


@dataclass(frozen=True)
class PatchPolicy:
    """Per-channel cell widths, maximum ordered samples per token and token capacity."""

    widths_us: dict[int, int]
    slots: int
    max_tokens: int

    def __post_init__(self):
        if not self.widths_us or any(int64(w, "width_us") <= 0 for w in self.widths_us.values()):
            raise SchemaError("patch widths must be positive")
        if (
            not 0 < int64(self.slots, "slots") <= 1024
            or not 0 < int64(self.max_tokens, "max_tokens") < (1 << 31) // self.slots
        ):
            raise SchemaError("invalid int32 patch capacity")


@dataclass(frozen=True)
class PatchIndex:
    """(Cell start relative to window, channel, ordinal), ordered slot rows and inverse map."""

    keys: np.ndarray
    rows: np.ndarray
    inverse: np.ndarray


def index_patches(events: EventBatch, window: Window, policy: PatchPolicy, *, include=None):
    """Index half-open source rows, preserving ties, gaps, explicit missingness and slot order."""
    ticks = events.event_time_us
    left, right = np.searchsorted(ticks, (window.a_us, window.b_us))
    if include is not None and (include.dtype != bool or include.shape != ticks.shape):
        raise SchemaError("source selection shape mismatch")
    selection = None if include is None else include[left:right]
    count = right - left if selection is None else np.count_nonzero(selection)
    if count > policy.slots * policy.max_tokens or right >= 1 << 31:
        raise SchemaError(f"{window.window_id}: event budget exceeded ({count} rows)")
    eligible = (
        np.arange(left, right, dtype=np.int64)
        if selection is None
        else np.flatnonzero(selection) + left
    )
    # Indices are local to the supplied recording slice. Preserve the inverse for excluded rows.
    inverse = np.full((len(ticks), 2), -1, dtype=np.int32)
    cells, owners = [], []
    for cid in np.unique(events.channel_id[eligible]):
        if cid not in policy.widths_us:
            raise SchemaError(f"undeclared patch width for channel {cid}")
        selected = eligible[events.channel_id[eligible] == cid]
        width = policy.widths_us[cid]
        starts = ((ticks[selected] - window.a_us) // width) * width
        boundaries = np.r_[0, np.flatnonzero(np.diff(starts)) + 1, len(selected)]
        for begin, end in zip(boundaries[:-1], boundaries[1:]):
            for k in range(begin, end, policy.slots):
                cells.append((int(starts[k]), int(cid), int((k - begin) // policy.slots)))
                owners.append(selected[k : min(k + policy.slots, end)])
                if len(cells) > policy.max_tokens:
                    raise SchemaError(f"{window.window_id}: token budget exceeded")
    order = sorted(range(len(cells)), key=cells.__getitem__)
    keys = np.array([cells[t] for t in order], dtype="<i8").reshape(-1, 3)
    rows = np.full((len(keys), policy.slots), -1, dtype="<i4")
    for token, original in enumerate(order):
        source = owners[original]
        rows[token, : len(source)] = source
        inverse[source, 0] = token
        inverse[source, 1] = np.arange(len(source), dtype="<i4")
    return PatchIndex(keys, rows, inverse)
