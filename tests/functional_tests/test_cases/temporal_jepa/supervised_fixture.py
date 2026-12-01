# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare reproducible nonclinical tasks and a nine-window epoch for trainer tests."""

import argparse
from dataclasses import asdict
from pathlib import Path

from examples.timeseries.data import TemporalDataset, digest, json_bytes, publish
from examples.timeseries.runner import RecipeData, SmokeConfig
from megatron.temporal_data.patches import index_patches


def prepare(manifest, config, destination):
    destination.mkdir(parents=True, exist_ok=True)
    data = RecipeData(manifest, SmokeConfig.read(config))
    fit_config = {**asdict(data.cfg), "train_iters": 2}
    (destination / "fit-config.json").write_bytes(json_bytes(fit_config))
    ds = TemporalDataset(manifest)
    windows = [
        ds.windows[i]
        for split, count in (("train", 9), ("validation", 2), ("test", 2))
        for i in data.indices[split][:count]
    ]
    publish(
        destination / "nine",
        ds.registry,
        windows,
        ds.records.items(),
        splits=ds.splits,
        provenance={
            "parent_sha256": digest(manifest),
            "description": "nine admitted training histories",
        },
    )
    tasks = {
        "sequence": {"loss": "multiclass", "outputs": 3, "unit": "power bin"},
        "token": {"loss": "binary", "outputs": 1, "unit": "above 1 kW", "channels": [0]},
        "forecast": {
            "loss": "mse",
            "outputs": 1,
            "unit": "kW",
            "channels": [0],
            "horizons_us": [60_000_000, 300_000_000],
        },
    }
    for kind, spec in tasks.items():
        labels = []
        for i, w in enumerate(ds.windows):
            pairs = []
            if kind == "forecast":
                batch = ds.read_window(i, evidence_end_us=w.b_us + 300_000_001)
                for horizon in spec["horizons_us"]:
                    e = batch.events
                    rows = (
                        (e.channel_id == 0)
                        & (e.event_time_us == w.origin_us + horizon)
                        & e.observed
                    )
                    if rows.any():
                        pairs.append(
                            ({"horizon_us": horizon, "target_id": 0}, float(e.value[rows][0]))
                        )
            else:
                e = ds[i].events
                idx = index_patches(e, w, data.patches)
                values = e.value[(e.channel_id == 0) & e.observed]
                if kind == "sequence" and len(values):
                    pairs.append(({}, int(values.mean() > 1) + int(values.mean() > 2)))
                elif kind == "token":
                    for (start, channel, ordinal), row in zip(idx.keys, idx.rows):
                        valid = row[row >= 0]
                        observed = valid[e.observed[valid]]
                        if channel == 0 and len(observed):
                            pairs.append(
                                (
                                    {
                                        "start_us": int(start),
                                        "channel_id": 0,
                                        "ordinal": int(ordinal),
                                    },
                                    int(e.value[observed].mean() > 1),
                                )
                            )
            for fields, value in pairs:
                labels.append(
                    {
                        "window_id": w.window_id,
                        "origin_us": w.origin_us,
                        "label_valid": True,
                        "value": value,
                        **fields,
                    }
                )
        task = {"version": 1, "granularity": kind, **spec}
        (destination / f"{kind}-task.json").write_bytes(json_bytes(task))
        (destination / f"{kind}-labels.json").write_bytes(
            json_bytes(
                {
                    "version": 1,
                    "granularity": kind,
                    "manifest_sha256": digest(manifest),
                    "unit": spec["unit"],
                    "labels": labels,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
