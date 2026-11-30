# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify real replay attempts, durable windows and optimizer state against the control."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch.distributed as dist

from examples.timeseries.verify_resume import compare, load_generation


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(control, control_trace, candidate, trace):
    cfg = json.loads((control / "temporal.json").read_bytes())
    lanes = cfg["dp"]
    batch = cfg["input"]["geometry"]["global_batch_size"]
    for rank in range(lanes):
        views = read(trace / f"train-rank-{rank}.jsonl")
        phases = read(trace / f"attempt-{rank}.jsonl")
        assert len(views) == len(phases)
        initial, replayed, first = [], [], []
        for v, attempt in zip(views, phases, strict=True):
            assert attempt["teacher_update"] == attempt["cursor"] // batch
            assert v["cursor"] == attempt["cursor"]
            if attempt["phase"] == "RERUNNING_IN_PLACE":
                assert v["cursor"] == batch
                replayed.append(v)
            else:
                assert attempt["phase"] == "INITIAL_RUN"
                initial.append(v)
                if v["cursor"] == batch:
                    first.append(v)
        assert first == replayed and len(first) == batch // lanes
        assert initial == read(control_trace / f"train-rank-{rank}.jsonl")
    left, right = load_generation(control), load_generation(candidate)
    assert int(right["committed_updates"]) == 8
    errors = {}
    compare(left, right, "after nonfatal replay", errors)
    return {
        "committed_updates": 8,
        "real_windows": 8 * batch,
        "replayed_windows": batch,
        "floating_tensors": len(errors),
        "max_absolute_error": max(errors.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "control-trace", "candidate", "trace"):
        parser.add_argument("--" + name, type=Path, required=True)
    opts = parser.parse_args()
    with TemporaryDirectory() as temp:
        dist.init_process_group("nccl", rank=0, world_size=1, init_method=f"file://{temp}/verify")
        try:
            print(json.dumps(verify(**vars(opts)), sort_keys=True))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
