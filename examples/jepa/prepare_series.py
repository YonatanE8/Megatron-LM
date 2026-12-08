# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Publish train-fitted row-grid Weather data and existing temporal input formats."""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from examples.jepa.dataset import DatasetPublication, checked_object
from examples.timeseries.data import TemporalDataset, digest
from examples.timeseries.prepare import prepare_uci

SPLITS = ("train", "validation", "test")


def _write_array(publication, array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    stream.seek(0)
    return publication.write_object(stream, ".npy")


def prepare_weather(source, output, *, preserve_sentinel=False, train_window_stride=320):
    """Keep original ordinal spacing, with explicitly masked missing OT values."""
    if type(train_window_stride) is not int or not 1 <= train_window_stride <= 320:
        raise ValueError("Weather training window stride must be an integer from 1 to 320 rows")
    source = Path(source)
    with source.open(newline="", encoding="utf-8") as stream:
        rows = [(row["date"], float(row["OT"])) for row in csv.DictReader(stream)]
    rows.sort(key=lambda row: row[0])
    values = np.asarray([value for _, value in rows], dtype="<f8")
    n = len(values)
    validation_size, test_size = int(n * 0.05), int(n * 0.30)
    sizes = (n - validation_size - test_size, validation_size, test_size)
    observed = np.isfinite(values)
    if not preserve_sentinel:
        observed &= values != -9999
    train = values[: sizes[0]][observed[: sizes[0]]]
    if len(train) < 2:
        raise ValueError("Weather train split requires at least two observations")
    mean, sd = float(train.mean()), float(train.std(ddof=1))
    if not math.isfinite(mean) or not math.isfinite(sd) or sd <= 0:
        raise ValueError("Weather train standardization requires finite nonzero sample deviation")
    result = np.zeros(n, dtype="<f4")
    result[observed] = (values[observed] - mean) / sd
    if not np.isfinite(result).all():
        raise ValueError("standardized Weather observations exceed float32 range")
    bounds = [0, *np.cumsum(sizes).tolist()]
    with DatasetPublication(output) as pub:
        splits = {}
        for name, start, stop in zip(SPLITS, bounds[:-1], bounds[1:], strict=True):
            stride = train_window_stride if name == "train" else 320
            starts = range(start, stop - 319, stride)
            valid_starts = [i for i in starts if observed[i : i + 320].all()]
            splits[name] = {
                "start": start,
                "stop": stop,
                "windows": valid_starts,
                "observed": int(observed[start:stop].sum()),
            }
        return pub.publish(
            {
                "format": "jepa_regular_grid",
                "version": 1 if train_window_stride == 320 else 2,
                **(
                    {"train_window_stride": train_window_stride}
                    if train_window_stride != 320
                    else {}
                ),
                "axis": "stable timestamp-sorted row ordinal",
                "channel": "OT",
                "patch_length": 32,
                "patches_per_window": 10,
                "source_sha256": digest(source),
                "missingness": "sentinel_preserving" if preserve_sentinel else "mask_minus_9999",
                "normalizer": {"mean": mean, "sample_sd": sd, "count": len(train)},
                "splits": splits,
                "values": _write_array(pub, result),
                "observed": _write_array(pub, observed),
            }
        )


def prepare_temporal(source, output, *, irregular=False):
    """Read a legacy manifest or convert the public archive through its existing publisher."""
    source = Path(source)
    if source.suffix != ".json":
        return prepare_uci(source, Path(output), irregular=irregular)
    TemporalDataset(source)
    manifest = json.loads(source.read_text())
    descriptors = {}
    pending = [manifest]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            path = value.get("path")
            if isinstance(path, str) and Path(path).parent == Path("objects") and "sha256" in value:
                descriptors[path] = value
            else:
                pending.extend(value.values())
    with DatasetPublication(output) as pub:
        for relative, descriptor in sorted(descriptors.items()):
            path = checked_object(source, descriptor)
            with path.open("rb") as stream:
                info = pub.write_object(stream, path.suffix)
            if info["path"] != relative:
                raise ValueError("existing temporal data has a mismatched content address")
        return pub.publish(manifest)
