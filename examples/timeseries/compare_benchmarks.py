# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check paired captures and summarize useful work, throughput and memory on a fixed node."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def compare(root, profile):
    """Compare the five matched timing pairs and check their effective workloads."""
    pairs = []
    for packed_path in sorted(root.glob(f"{profile}-pair-*-thd.json")):
        padded_path = Path(str(packed_path).replace("-thd.json", "-padded.json"))
        packed, padded = (json.loads(path.read_bytes()) for path in (packed_path, padded_path))
        for run in (packed, padded):
            if (run["steps"], run["warmup"], run["world_size"], run["global_batch"]) != (
                100,
                20,
                1,
                32,
            ):
                raise ValueError(f"unexpected benchmark shape for {packed_path.name}")
        for key in ("eligible_queries", "captured_observations", "seed", "lengths"):
            if packed[key] != padded[key]:
                raise ValueError(f"paired inputs disagree for {key}")
        if packed["raw"][0]["capture"] != padded["raw"][0]["capture"]:
            raise ValueError("paired captures differ")
        pairs.append(
            {
                "name": packed_path.name,
                "throughput_ratio": packed["targets_per_second"] / padded["targets_per_second"],
                "peak_memory_ratio": packed["peak_allocated"] / padded["peak_allocated"],
                "thd_targets_s": packed["targets_per_second"],
                "padded_targets_s": padded["targets_per_second"],
                "thd_p95_ms": packed["p95_step_ms"],
                "padded_p95_ms": padded["p95_step_ms"],
            }
        )
    if len(pairs) not in (5, 10):
        raise ValueError(f"{profile} requires five or ten completed pairs")
    ratios = [p["throughput_ratio"] for p in pairs]
    rate = float(np.median(ratios))
    memory = float(np.median([p["peak_memory_ratio"] for p in pairs]))
    dispersion = float(np.std(ratios, ddof=1) / rate)
    return {
        "profile": profile,
        "pairs": pairs,
        "throughput_ratio": rate,
        "peak_memory_ratio": memory,
        "relative_standard_deviation": dispersion,
        "more_pairs": len(pairs) == 5 and dispersion > 0.05,
        "passes_budget": bool(
            rate >= 0.95 if profile == "low" else rate >= 1.20 or (rate >= 0.95 and memory <= 0.80)
        ),
    }


def main():
    """Write the paired-run comparison as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", choices=("high", "low"), required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(compare(args.directory, args.profile), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
