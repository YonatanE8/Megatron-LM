# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Profile bounded waveform and event reads through identical measured-data optimizer steps."""

import argparse
import hashlib
import json
import resource
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import RecipeData, SmokeConfig
from examples.timeseries.transport import share_fields
from examples.timeseries.waveform_fixture import ARRAYS, open_native
from megatron.temporal_data.schema import EventBatch
from megatron.training.callbacks import Callback


def hash_arrays(arrays):
    h = hashlib.sha256()
    for value in arrays:
        h.update(value.dtype.str.encode())
        h.update(np.asarray(value.shape, dtype="<i8").tobytes())
        h.update(value.tobytes())
    return h.hexdigest()


class SourceProfile(RecipeData):
    def views(self, index):
        if not self.measuring:
            return super().views(index)
        if index is None:
            raise AssertionError("source profile expects real training windows")
        t = time.perf_counter()
        w = self.ds.windows[index]
        batch = self.native.read(w, max_events=self.max_events) if self.native else self.ds[index]
        self.read_seconds += time.perf_counter() - t
        t = time.perf_counter()
        x, q, teacher, plan = self.views_for_batch(batch)
        self.collate_seconds += time.perf_counter() - t
        arrays = [getattr(batch.events, f.name) for f in fields(EventBatch)]
        payload_bytes = sum(
            getattr(batch.events, k).nbytes
            for k in (ARRAYS if self.native else [f.name for f in fields(EventBatch)])
        )
        self.windows.append(
            {
                "id": w.window_id,
                "events": len(batch.events.value),
                "logical_payload_bytes": payload_bytes,
                "source_sha256": hash_arrays(arrays),
                "model_sha256": hash_arrays(
                    [
                        x.slots,
                        x.geometry,
                        x.channel,
                        x.modality,
                        q,
                        teacher.slots,
                        teacher.geometry,
                        teacher.channel,
                        teacher.modality,
                        plan.prediction_rows,
                        plan.teacher_rows,
                    ]
                ),
            }
        )
        return x, q, teacher, plan


class TimedTransfer(Pretraining):
    def transfer_fields(self, fields, schema, group, device):
        if not self.data.measuring:
            return share_fields(fields, schema, group, device)
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        result = share_fields(fields, schema, group, device)
        b.record()
        self.data.transfers.append((a, b))
        return result


def physical_read_bytes():
    with open("/proc/self/io", encoding="ascii") as stream:
        return next(int(line.split()[1]) for line in stream if line.startswith("read_bytes:"))


class Profile(Callback):
    def __init__(self, data, directory):
        self.data, self.directory = data, directory
        self.steps = []

    def on_train_step_start(self, context):
        self.data.measuring = True
        torch.cuda.synchronize()
        self.bytes_before = physical_read_bytes()
        self.begin = time.perf_counter()

    def on_train_step_end(self, context):
        torch.cuda.synchronize()
        self.steps.append(
            {
                "seconds": time.perf_counter() - self.begin,
                "process_block_read_bytes": physical_read_bytes() - self.bytes_before,
                "eligible": int(context.loss_dict["latent_mae-count"]),
                "loss": float(context.loss_dict["latent_mae"]),
            }
        )
        self.data.measuring = False

    def on_train_end(self, context):
        d = self.data
        report = {
            "format": "waveform" if d.native else "events",
            "steps": self.steps,
            "read_s": d.read_seconds,
            "collate_s": d.collate_seconds,
            "transfer_ms": sum(a.elapsed_time(b) for a, b in d.transfers),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "windows": d.windows,
        }
        with (self.directory / f"rank-{dist.get_rank()}.json").open("x") as f:
            json.dump(report, f, sort_keys=True, allow_nan=False)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--source-profile", choices=("waveform", "events"), required=True)
    p.add_argument("--data-manifest", type=Path, required=True)
    p.add_argument("--native-dir", type=Path, required=True)
    p.add_argument("--run-config", type=Path)
    p.add_argument("--output-dir", type=Path)
    opts, rest = p.parse_known_args()
    if not opts.run_config or not opts.output_dir:
        p.error("a timing run requires the run configuration and output directory")
    data = SourceProfile(opts.data_manifest, SmokeConfig.read(opts.run_config))
    data.native = open_native(opts.native_dir, data) if opts.source_profile == "waveform" else None
    data.max_events = 65536
    data.measuring = False
    data.read_seconds = data.collate_seconds = 0.0
    data.transfers, data.windows = [], []
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    launch(
        TimedTransfer(data),
        data,
        opts,
        rest,
        callbacks=[MomentumCallback(), Profile(data, opts.output_dir)],
    )


if __name__ == "__main__":
    main()
