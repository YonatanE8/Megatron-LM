# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Materialize regularly clocked waveform blocks for the public reader benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.timeseries.data import TemporalDataset, digest
from megatron.temporal_data.waveforms import WaveformBlock, WaveformRecording

ARRAYS = (
    "value",
    "observed",
    "available_time_us",
    "available_time_known",
    "flag_known",
    "flag_value",
)


def write_native(manifest, directory):
    """Construct a private benchmark input from the measured public example's single recording."""
    ds = TemporalDataset(manifest)
    ((key, batch),) = ds.records.items()
    directory.mkdir(parents=True, exist_ok=False)
    channels = {}
    for cid in sorted(ds.channels):
        rows = np.flatnonzero(batch.channel_id == cid)
        channels[str(cid)] = {"runs": [], "arrays": {}}
        spec = channels[str(cid)]
        for name in ARRAYS:
            path = directory / f"{cid}-{name}.npy"
            np.save(path, getattr(batch, name)[rows], allow_pickle=False)
            spec["arrays"][name] = digest(path)
        ticks, seq = batch.event_time_us[rows], batch.source_seq[rows]
        lo = 0
        while lo < len(rows):
            hi = lo + 1
            period = step = 1
            if hi < len(rows):
                period, step = int(ticks[hi] - ticks[lo]), int(seq[hi] - seq[lo])
                while (
                    hi < len(rows)
                    and ticks[hi] - ticks[hi - 1] == period
                    and seq[hi] - seq[hi - 1] == step
                ):
                    hi += 1
            spec["runs"].append([lo, hi, int(ticks[lo]), period, int(seq[lo]), step])
            lo = hi
    (directory / "index.json").write_text(
        json.dumps(
            {"source_sha256": digest(manifest), "record": key, "channels": channels}, sort_keys=True
        )
    )


def open_native(directory, data):
    """Open the per-channel waveform shards and reconstruct the recording timeline."""
    info = json.loads((directory / "index.json").read_bytes())
    if info["source_sha256"] != data.contract["manifest"]:
        raise ValueError("native benchmark input differs from event manifest")
    blocks = []
    for cid, spec in info["channels"].items():
        values = []
        for name in ARRAYS:
            path = directory / f"{int(cid)}-{name}.npy"
            if digest(path) != spec["arrays"][name]:
                raise ValueError(f"native benchmark array failed its digest: {path.name}")
            values.append(np.load(path, mmap_mode="r", allow_pickle=False))
        for lo, hi, start, period, first, step in spec["runs"]:
            blocks.append(
                WaveformBlock(
                    int(cid),
                    start,
                    period,
                    first,
                    *(v[lo:hi] for v in values),
                    source_seq_step=step,
                )
            )
    return WaveformRecording(
        tuple(info["record"]), blocks, data.ds.channels, len(data.ds.registry["flags"])
    )


def main():
    """Convert public event shards to the bounded waveform fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    write_native(opts.manifest, opts.output)


if __name__ == "__main__":
    main()
