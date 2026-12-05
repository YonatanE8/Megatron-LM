# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare strict Megatron generations and optionally their actual data traces."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch.distributed as dist

from examples.timeseries.verify_resume import compare, load_generation


def verify(control, resumed, *, control_trace=None, resumed_trace=None):
    """Require same-layout exact state, including the optimizer and all RNG tensors."""
    left_descriptor = (control / "jepa.json").read_bytes()
    if left_descriptor != (resumed / "jepa.json").read_bytes():
        raise ValueError("JEPA restart descriptors differ")
    descriptor = json.loads(left_descriptor)
    left, right = load_generation(control), load_generation(resumed)
    required = ["online.", "optimizer.", "rng_state"]
    if descriptor["profile"]["profile"] == "ts_jepa_weather":
        required.extend(("target_ema.", "predictor."))
    else:
        required.append("projector.")
    for prefix in required:
        if not any(name.startswith(prefix) for name in left):
            raise ValueError(f"missing checkpoint state family {prefix}")
    if (control_trace is None) != (resumed_trace is None):
        raise ValueError("compare either two trace directories or neither")
    if control_trace is not None:
        lanes = descriptor["topology"]["dp"]
        for rank in range(lanes):
            name = f"rank-{rank}.jsonl"
            if (control_trace / name).read_bytes() != (resumed_trace / name).read_bytes():
                raise ValueError(f"actual sample/view trace differs on data lane {rank}")
    errors = {}
    compare(left, right, "checkpoint", errors)
    return {
        "attempts": int(left["iteration"]),
        "real_windows": int(left["train_state"]["consumed_train_samples"]),
        "successful_updates": int(left.get("accepted_updates", left.get("committed_updates", -1))),
        "float_tensors_compared": len(errors),
        "max_absolute_error": max(errors.values(), default=0),
        "actual_traces_compared": control_trace is not None,
    }


def main():
    """Open the full generations in a process that never trained either arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--resumed", required=True, type=Path)
    parser.add_argument("--control-trace", type=Path)
    parser.add_argument("--resumed-trace", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{scratch}/verify"
        )
        try:
            print(json.dumps(verify(**vars(args)), sort_keys=True))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
