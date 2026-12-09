# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bounded row-grid data for TS-JEPA and next-patch evaluation."""

import json
from pathlib import Path

import numpy as np
import torch

from examples.jepa.dataset import checked_object


class RegularGridDataset:
    """Memory-map one immutable regular-grid split and use its declared row geometry."""

    def __init__(self, manifest, split):
        self.manifest = Path(manifest)
        data = self.document = json.loads(self.manifest.read_text())
        version = data.get("version")
        if (
            data.get("format") != "jepa_regular_grid"
            or type(version) is not int
            or version not in (1, 2)
            or (data["patches_per_window"], data["patch_length"]) != (10, 32)
        ):
            raise ValueError("unsupported regular-grid data version or patch geometry")
        stride = 320 if version == 1 else data.get("train_window_stride")
        if (
            type(stride) is not int
            or not 1 <= stride <= 320
            or (version == 1 and "train_window_stride" in data)
        ):
            raise ValueError("invalid regular-grid training window stride")
        if split != "train":
            stride = 320
        self.values = np.load(
            checked_object(self.manifest, data["values"]), mmap_mode="r", allow_pickle=False
        )
        self.observed = np.load(
            checked_object(self.manifest, data["observed"]), mmap_mode="r", allow_pickle=False
        )
        bounds = sorted((entry["start"], entry["stop"]) for entry in data["splits"].values())
        if (
            self.values.ndim != 1
            or self.observed.shape != self.values.shape
            or self.values.dtype != np.dtype("<f4")
            or self.observed.dtype != np.dtype("bool")
            or bounds[0][0] != 0
            or bounds[-1][1] != len(self.values)
            or any(a[1] != b[0] for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError("regular-grid source has inconsistent split bounds or array layout")
        entry = data["splits"][split]
        self.start, self.stop = entry["start"], entry["stop"]
        self.windows = tuple(entry["windows"])
        if self.windows != tuple(sorted(set(self.windows))) or any(
            type(i) is not int
            or not self.start <= i <= self.stop - 320
            or (i - self.start) % stride
            for i in self.windows
        ):
            raise ValueError("regular-grid window inventory crosses a split or is duplicated")

    def __len__(self):
        return len(self.windows)

    def rows(self, start, length):
        """Read a bounded public or target row interval with explicit validity."""
        if (
            type(start) is not int
            or type(length) is not int
            or length < 1
            or not (self.start <= start < start + length <= self.stop)
        ):
            raise ValueError("regular-grid read crosses its split boundary")
        return (
            torch.from_numpy(self.values[start : start + length].copy()),
            torch.from_numpy(self.observed[start : start + length].copy()),
        )

    def __getitem__(self, index):
        start = self.windows[index]
        values, valid = self.rows(start, 320)
        if not bool(valid.all()):
            raise ValueError("pretraining window includes invalid Weather observations")
        return start, values.reshape(10, 32)

    def read_windows(self, indices):
        """Gather admitted windows in request order, including repeated indices."""
        starts = tuple(self.windows[index] for index in indices)
        if not starts:
            return starts, torch.empty(0, 10, 32, dtype=torch.float32)
        offsets = np.asarray(starts, dtype=np.intp)
        observed = np.lib.stride_tricks.sliding_window_view(self.observed, 320)
        if not observed[offsets].all():
            raise ValueError("pretraining window includes invalid Weather observations")
        values = np.lib.stride_tricks.sliding_window_view(self.values, 320)
        return starts, torch.from_numpy(values[offsets]).reshape(-1, 10, 32)

    def forecast_origins(self, context=10):
        """Enumerate scheduled next patches without consulting validity or values."""
        return range(self.start + context * 32, self.stop - 31, 32)


def forecast_history(dataset, origin):
    """Return the measured prefix with missing slots filled by the standardized training mean."""
    values, valid = dataset.rows(origin - 320, 320)
    return values.masked_fill(~valid, 0).reshape(10, 32), int((~valid).sum())


def weather_clock(epoch, *, epochs=5001, peak_lr=1e-7):
    """Match the source epoch-start LinearLR and the successful-step momentum."""
    if type(epoch) is not int or not 0 <= epoch < epochs:
        raise ValueError("Weather epoch falls outside the training schedule")
    return peak_lr * (1 - 0.5 * (epoch + 1) / epochs), 0.998 + epoch * 0.002 / (epochs * 1.25)
