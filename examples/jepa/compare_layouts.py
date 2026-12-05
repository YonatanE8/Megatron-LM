# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare trained JEPA tensors from two verified Megatron layouts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from examples.timeseries.verify_resume import load_generation


def compare_layouts(control, candidate, *, precision):
    """Audit every model and optimizer tensor against the agreed precision limits."""
    lhs, rhs = load_generation(control), load_generation(candidate)
    # RNG and metadata are bound to the selected execution layout. Same-layout
    # strict comparison remains the responsibility of verify_resume.
    keys = {
        key
        for key, tensor in lhs.items()
        if isinstance(tensor, torch.Tensor) and not key.startswith("rng_state")
    }
    if keys != {
        key
        for key, tensor in rhs.items()
        if isinstance(tensor, torch.Tensor) and not key.startswith("rng_state")
    }:
        raise ValueError("checkpoint tensor key coverage differs between layouts")
    atol, rtol = (0.02, 0.02) if precision == "bf16" else (1e-5, 1e-4)
    if (
        lhs["iteration"] != rhs["iteration"]
        or lhs["train_state"]["consumed_train_samples"].item()
        != rhs["train_state"]["consumed_train_samples"].item()
    ):
        raise ValueError("layout comparison requires the same attempt and real sample counts")
    result = {}
    for key in sorted(keys):
        a, b = lhs[key], rhs[key]
        if not a.is_floating_point():
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            continue
        a, b = a.float(), b.float()
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=lambda text: f"{key}: {text}")
        norm = a.norm().item()
        delta = (a - b).norm().item()
        if precision == "bf16" and norm >= 1e-2 and delta / norm > 0.03:
            raise ValueError(f"{key}: BF16 relative L2 error {delta / norm} exceeds 0.03")
        result[key] = {
            "max_absolute_error": (a - b).abs().max().item() if a.numel() else 0,
            "relative_l2": delta / norm if norm else None,
        }
    return {"precision": precision, "attempt": lhs["iteration"], "tensors": result}


def main():
    """Read comparable dense and candidate generations in an independent process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--precision", required=True, choices=("fp32", "bf16"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{scratch}/compare"
        )
        try:
            report = json.dumps(
                compare_layouts(args.control, args.candidate, precision=args.precision),
                sort_keys=True,
            )
        finally:
            dist.destroy_process_group()
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")


if __name__ == "__main__":
    main()
