# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Immutable local-filesystem storage for typed temporal observations."""

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from megatron.temporal_data.schema import (
    COLUMN_TYPES,
    EventBatch,
    SchemaError,
    TemporalBatch,
    Window,
    int64,
    validate_registry,
)


def json_bytes(value):
    """Canonical UTF-8 encoding used for version identity."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    """Hash a file without loading the full shard into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _link(source, destination, sha):
    try:
        os.link(source, destination)
    except FileExistsError:
        if digest(destination) != sha:
            raise SchemaError(f"immutable version collision: {destination.name}") from None


def _describe(path):
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def _blob(stage, root, name, data):
    """Flush a complete candidate before publishing its content-addressed name."""
    path = stage / name
    with path.open("wb") as stream:
        if isinstance(data, np.ndarray):
            np.save(stream, data, allow_pickle=False)
        else:
            stream.write(json_bytes(data))
        stream.flush()
        os.fsync(stream.fileno())
    info = _describe(path)
    if isinstance(data, np.ndarray):
        info.update(dtype=data.dtype.str, shape=list(data.shape))
    info["path"] = f"objects/{info['sha256']}{path.suffix}"
    _link(path, root / info["path"], info["sha256"])
    path.unlink()
    return info


def _checked_path(root, info):
    path = root / info["path"]
    if (
        Path(info["path"]).is_absolute()
        or ".." in Path(info["path"]).parts
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise SchemaError(f"unsafe manifest path: {info['path']}")
    if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
        raise SchemaError(f"shard length or hash mismatch: {path.name}")
    return path


def _check_windows(windows, splits):
    """Validate entity ownership or explicit disjoint chronological split boundaries."""
    owners, entities, seen = {}, {}, set()
    chronological = splits["mode"] == "chronological"
    if not chronological and splits["mode"] != "entity":
        raise SchemaError("unknown split mode")
    entity_groups = {}
    for row in splits.get("entity_groups", []):
        key = (row["dataset_id"], row["entity_id"])
        group = row["group_id"]
        if not all(isinstance(k, str) and k for k in (*key, group)):
            raise SchemaError("invalid source-supplied split group")
        if key in entity_groups and entity_groups[key] != group:
            raise SchemaError("entity belongs to conflicting split groups")
        entity_groups[key] = group
    if chronological:
        intervals = splits["intervals"]
        prev = None
        for split in ("train", "validation", "test"):
            lo, hi = intervals[split]
            if int64(lo, "start") >= int64(hi, "end") or (prev is not None and lo < prev):
                raise SchemaError("overlapping or inverted chronological splits")
            prev = hi
    for w in windows:
        identity = (w.entity_id, w.encounter_id)
        if owners.setdefault(w.record_key, identity) != identity or w.window_id in seen:
            raise SchemaError(f"conflicting record or window identity: {w.window_id}")
        seen.add(w.window_id)
        if chronological:
            lo, hi = intervals[w.split]
            if not lo <= w.a_us < w.b_us <= hi or not lo <= w.origin_us < hi:
                raise SchemaError(f"{w.window_id}: history or origin crosses split")
        else:
            key = (w.dataset_id, w.entity_id)
            owner = entity_groups.get(key, key)
            if entities.setdefault(owner, w.split) != w.split:
                raise SchemaError(f"{w.entity_id}: entity crosses splits")
    return owners


def _availability(rows, record_keys, channels):
    revisions = {}
    for row in rows:
        ds, record, cid, lo, hi, issue, seq, state = row
        if (ds, record) not in record_keys or cid not in channels:
            raise SchemaError("unknown availability record or channel")
        if int64(lo, "start_us") >= int64(hi, "end_us") or state not in (
            "available",
            "unavailable",
            "unknown",
        ):
            raise SchemaError("invalid availability interval or state")
        if issue is not None:
            int64(issue, "issued_us")
        key = (ds, record, cid, lo, hi, issue, int64(seq, "source_seq"))
        if revisions.setdefault(key, state) != state:
            raise SchemaError("conflicting availability revision")
    by_revision = defaultdict(list)
    for (ds, rec, cid, lo, hi, issue, seq), state in revisions.items():
        by_revision[(ds, rec, cid, issue, seq)].append((lo, hi, state))
    for intervals in by_revision.values():
        end, active = None, None
        for lo, hi, state in sorted(intervals):
            if end is None or lo >= end:
                end, active = hi, state
            elif state != active:
                raise SchemaError("conflicting overlapping availability revision")
            else:
                end = max(end, hi)
    return sorted([list(k) + [v] for k, v in revisions.items()], key=json_bytes)


def publish(root, registry, windows, records, *, splits, availability=(), provenance=None):
    """Publish validated recording batches, then atomically link the version manifest.

    Args:
        records: Iterable of ((dataset ID, record ID), EventBatch) for all indexed records.
        root: Directory identifying exactly one immutable dataset version.
        splits: Entity-disjoint policy or explicit chronological intervals in microseconds.
    """
    root = Path(root)
    channels = validate_registry(registry)
    windows = list(windows)
    owners = _check_windows(windows, splits)
    by_record = defaultdict(list)
    for w in windows:
        by_record[w.record_key].append(w)
    rows = _availability(availability, owners, channels)
    root.mkdir(parents=True, exist_ok=True)
    (root / "objects").mkdir(exist_ok=True)
    totals = {cid: (0, 0.0, 0.0) for cid in channels}
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)

        def blob(name, obj):
            return _blob(stage, root, name, obj)

        indexed = {}
        for key, batch in records:
            if key not in owners or key in indexed:
                raise SchemaError(f"unexpected recording: {key}")
            batch.validate(channels, len(registry["flags"]))
            indexed[key] = {
                name: blob(name + ".npy", getattr(batch, name)) for name in COLUMN_TYPES
            }
            start, stop = 0, len(batch.value)
            if splits["mode"] == "chronological":
                start, stop = np.searchsorted(batch.event_time_us, splits["intervals"]["train"])
            elif by_record[key][0].split != "train":
                stop = 0
            for j in range(start, stop, 262144):
                part = batch.select(slice(j, min(j + 262144, stop)))
                for cid in channels:
                    sample = part.value[part.observed & (part.channel_id == cid)].astype("float64")
                    if sample.size:
                        n, avg, m2 = totals[cid]
                        count = n + sample.size
                        delta = sample.mean() - avg
                        totals[cid] = (
                            count,
                            avg + delta * sample.size / count,
                            m2 + sample.var() * sample.size + delta**2 * n * sample.size / count,
                        )
        if set(owners) != set(indexed):
            raise SchemaError("missing indexed record, including an explicit empty recording")
        stats = {
            str(cid): {
                "count": n,
                "mean": mean,
                "scale": max((m2 / n) ** 0.5, 1e-6) if n else None,
                "unit": channels[cid].unit,
            }
            for cid, (n, mean, m2) in totals.items()
        }
        for cid, scale in registry.get("unseen_channel_scales", {}).items():
            stats[cid]["fallback_scale"] = scale
        ordered = sorted(indexed)
        counts = [indexed[key]["value"]["shape"][0] for key in ordered]
        manifest = {
            "major": 1,
            "minor": 0,
            "time_unit": "us",
            "availability_rule": "latest-issued-v1",
            "registry": blob("registry.json", registry),
            "normalizer": blob("normalizer.json", stats),
            "splits": blob("splits.json", splits),
            "windows": blob("windows.json", [asdict(w) for w in windows]),
            "availability": blob("availability.json", rows),
            "record_offsets": blob("record_offsets.npy", np.cumsum([0, *counts], dtype="<i8")),
            "records": [{"key": key, "columns": indexed[key]} for key in ordered],
            "provenance": provenance or {},
        }
        candidate = stage / "manifest.json"
        with candidate.open("wb") as stream:
            stream.write(json_bytes(manifest))
            stream.flush()
            os.fsync(stream.fileno())
        TemporalDataset(candidate, object_root=root)
        _fsync_dir(root / "objects")
        _link(candidate, root / "manifest.json", digest(candidate))
        _fsync_dir(root)
    return root / "manifest.json"


class TemporalDataset:
    """Hash-checked immutable mmap reader with indexed, half-open time slicing."""

    def __init__(self, manifest_path, *, object_root=None, lazy_records=False) -> None:
        path = Path(manifest_path)
        self.manifest = m = json.loads(path.read_bytes())
        root = Path(object_root) if object_root is not None else path.parent
        if (
            int64(m.get("major"), "manifest major") != 1
            or m["time_unit"] != "us"
            or m["availability_rule"] != "latest-issued-v1"
        ):
            raise SchemaError("unsupported observation manifest")

        def load(name):
            return json.loads(_checked_path(root, m[name]).read_bytes())

        def array(info):
            col = np.load(_checked_path(root, info), mmap_mode="r", allow_pickle=False)
            if list(col.shape) != info["shape"] or col.dtype.str != info["dtype"]:
                raise SchemaError("column header disagrees with manifest")
            return col

        self.registry = load("registry")
        self.channels = validate_registry(self.registry)
        self.normalizer = load("normalizer")
        if self.normalizer.keys() != {str(cid) for cid in self.channels}:
            raise SchemaError("normalizer channel identities disagree with the registry")
        for cid, channel in self.channels.items():
            stats = self.normalizer[str(cid)]
            count, mean, scale = (stats.get(k) for k in ("count", "mean", "scale"))
            if (
                type(count) is not int
                or count < 0
                or stats.get("unit") != channel.unit
                or type(mean) not in (int, float)
                or not np.isfinite(mean)
                or (count == 0 and (scale is not None or mean != 0))
                or (
                    count > 0
                    and (type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0)
                )
            ):
                raise SchemaError(f"invalid training normalizer for channel {cid}")
        supplied = {
            cid: v["fallback_scale"] for cid, v in self.normalizer.items() if "fallback_scale" in v
        }
        if supplied != self.registry.get("unseen_channel_scales", {}):
            raise SchemaError("normalizer fallback scales disagree with the registry")
        self.splits = load("splits")
        self.windows = [Window.from_mapping(w) for w in load("windows")]
        owners = _check_windows(self.windows, self.splits)
        rows = load("availability") if "availability" in m else ()
        self.availability = _availability(rows, owners, self.channels)
        records = {tuple(rec["key"]): rec["columns"] for rec in m["records"]}
        offsets = array(m["record_offsets"])
        if (
            len(records) != len(m["records"])
            or set(records) != set(owners)
            or offsets.dtype != "<i8"
            or offsets.shape != (len(records) + 1,)
            or offsets[0] != 0
        ):
            raise SchemaError("record offsets or identities disagree with index")
        self.records = {}
        self._sources = {}
        for (key, columns), count in zip(records.items(), np.diff(offsets), strict=True):
            if columns["value"]["shape"] != [int(count)]:
                raise SchemaError("record offsets disagree with column length")
            self._sources[key] = columns
        self._root = root
        if not lazy_records:
            for key in records:
                self._record(key)

    def _record(self, key):
        if key not in self.records:
            columns = {}
            for field in fields(EventBatch):
                info = self._sources[key][field.name]
                col = np.load(_checked_path(self._root, info), mmap_mode="r", allow_pickle=False)
                if list(col.shape) != info["shape"] or col.dtype.str != info["dtype"]:
                    raise SchemaError("column header disagrees with manifest")
                columns[field.name] = col
            batch = EventBatch(**columns)
            batch.validate(self.channels, len(self.registry["flags"]))
            self.records[key] = batch
        return self.records[key]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.read_window(index)

    def read_window(self, index, *, evidence_end_us=None):
        """Read a bounded teacher horizon while preserving the student origin and history."""
        w = self.windows[index]
        stop = self.checked_evidence_end(w, evidence_end_us)
        batch = self._record(w.record_key)
        lo, hi = np.searchsorted(batch.event_time_us, [w.a_us, stop])
        return TemporalBatch(w, batch.select(slice(lo, hi)))

    def checked_evidence_end(self, w, evidence_end_us):
        """Check evidence bounds for either a native or event recording before reading it."""
        stop = w.b_us if evidence_end_us is None else int64(evidence_end_us, "evidence_end_us")
        if stop < w.b_us:
            raise SchemaError("evidence boundary precedes the end of the history")
        if stop - w.a_us >= 1 << 63:
            raise SchemaError("overflowing evidence horizon")
        if self.splits["mode"] == "chronological" and stop > self.splits["intervals"][w.split][1]:
            raise SchemaError(f"{w.window_id}: evidence horizon crosses split")
        return stop

    def channel_status(self, window, channel_id, tick):
        """Return the last issued channel-status revision known at the window origin."""
        eligible = [
            (issue, seq, state)
            for ds, rec, cid, lo, hi, issue, seq, state in self.availability
            if (ds, rec) == window.record_key
            and cid == channel_id
            and lo <= tick < hi
            and issue is not None
            and issue <= window.origin_us
        ]
        return max(eligible)[2] if eligible else "unknown"
