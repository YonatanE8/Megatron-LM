# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Versioned supervised tasks and sparse label joins on public query coordinates."""

from dataclasses import dataclass

import numpy as np

from megatron.temporal_data.schema import int64


@dataclass(frozen=True)
class SupervisedTask:
    """A query layout and its output semantics, fixed for both frozen and full fitting."""

    version: int
    granularity: str
    loss: str
    outputs: int
    unit: str
    channels: tuple = ()
    horizons_us: tuple = ()

    def __post_init__(self):
        if int64(self.version, "task version") != 1 or self.granularity not in (
            "forecast",
            "sequence",
            "token",
        ):
            raise ValueError("unsupported supervised task")
        if (
            self.loss not in ("binary", "multiclass", "mae", "mse")
            or not isinstance(self.unit, str)
            or not self.unit
        ):
            raise ValueError("invalid supervised loss or label unit")
        if (
            type(self.outputs) is not int
            or self.outputs < 1
            or (self.loss == "multiclass" and self.outputs < 2)
            or (self.loss == "binary" and self.outputs != 1)
        ):
            raise ValueError("incorrect supervised output width")
        for key in ("channels", "horizons_us"):
            values = getattr(self, key)
            if (
                not isinstance(values, (tuple, list))
                or any(type(v) is not int or not 0 <= v < 2**63 for v in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f"invalid supervised {key}")
            object.__setattr__(self, key, tuple(values))
        if self.granularity == "forecast" and (not self.channels or not self.horizons_us):
            raise ValueError("forecast requires channel and horizon coordinates")
        if (self.granularity != "forecast" and self.horizons_us) or (
            self.granularity == "sequence" and self.channels
        ):
            raise ValueError("unexpected coordinates for task granularity")

    def grid(self, prefix_keys):
        """Return public join keys and visible token rows without reading the label table."""
        if self.granularity == "token":
            rows = np.arange(len(prefix_keys), dtype="<i8")
            if self.channels:
                rows = rows[np.isin(prefix_keys[:, 1], self.channels)]
            return list(map(tuple, prefix_keys[rows])), rows
        if self.granularity == "forecast":
            return [(h, c) for h in self.horizons_us for c in self.channels], None
        return [()], None


class LabelTable:
    """Validate labels once and join only after the predictor grid is fixed."""

    def __init__(self, task, payload, dataset, manifest_digest, *, legacy=False):
        self.task = task
        if payload["manifest_sha256"] != manifest_digest:
            raise ValueError("label manifest is incompatible with the selected dataset")
        if set(task.channels) - dataset.channels.keys():
            raise ValueError("task references unknown channels")
        if legacy:
            if payload["task"] != "forecast":
                raise ValueError("invalid legacy forecast table")
        elif (
            int64(payload.get("version"), "label version") != 1
            or payload.get("unit") != task.unit
            or payload.get("granularity") != task.granularity
        ):
            raise ValueError("incompatible label version, granularity or unit")
        windows = {w.window_id: w for w in dataset.windows}
        self.values = {}
        for row in payload["labels"]:
            wid = row["window_id"]
            if wid not in windows or row["origin_us"] != windows[wid].origin_us:
                raise ValueError("unknown label window or incorrect origin")
            if task.granularity == "forecast":
                key = row["horizon_us"], row["target_id"]
                if key[0] not in task.horizons_us or key[1] not in task.channels:
                    raise ValueError("label outside forecast task grid")
            elif task.granularity == "token":
                key = row["start_us"], row["channel_id"], row["ordinal"]
                if (
                    key[0] < 0
                    or key[0] >= windows[wid].b_us - windows[wid].a_us
                    or key[2] < 0
                    or key[1] not in dataset.channels
                    or (task.channels and key[1] not in task.channels)
                ):
                    raise ValueError("invalid visible-token label key")
            else:
                key = ()
            if (
                any(type(v) is not int for v in key)
                or (wid, key) in self.values
                or type(row["label_valid"]) is not bool
            ):
                raise ValueError("invalid or duplicate supervised label key")
            value = None
            if row["label_valid"]:
                if task.granularity == "forecast" and dataset.splits["mode"] == "chronological":
                    window = windows[wid]
                    _, end = dataset.splits["intervals"][window.split]
                    if window.origin_us + key[0] >= end:
                        raise ValueError("forecast label crosses its chronological split")
                raw = row["value"]
                if task.loss == "multiclass":
                    if type(raw) is not int or not 0 <= raw < task.outputs:
                        raise ValueError("invalid multiclass label")
                    value = raw
                else:
                    numeric = np.asarray(raw)
                    if numeric.dtype.kind not in ("biuf" if task.loss == "binary" else "iuf"):
                        raise ValueError("label must contain numeric values")
                    if numeric.ndim == 0 and task.outputs == 1:
                        numeric = numeric.reshape(1)
                    with np.errstate(over="ignore"):
                        value = numeric.astype("<f4")
                    if (
                        value.shape != (task.outputs,)
                        or not np.isfinite(value).all()
                        or (task.loss == "binary" and numeric[0] not in (0, 1))
                    ):
                        raise ValueError("invalid continuous or binary label")
            self.values[wid, key] = value
        if legacy and len(self.values) != len(windows):
            raise ValueError("incomplete legacy forecast table")

    def join(self, window, keys):
        """Join fixed predictor rows to valid labels by physical target identity."""
        if self.task.loss == "multiclass":
            y = np.zeros(len(keys), dtype="<i8")
        else:
            y = np.zeros((len(keys), self.task.outputs), dtype="<f4")
        valid = np.zeros(len(keys), dtype=bool)
        for i, key in enumerate(keys):
            v = self.values.get((window, key))
            if v is not None:
                y[i], valid[i] = v, True
        return y, valid
