# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare trainer-reported service times for the same post-checkpoint updates."""

import json
import re
import sys
from pathlib import Path


def steps(path):
    pattern = re.compile(
        r"iteration\s+(\d+)/\s*\d+ .*?elapsed time per iteration \(ms\):\s*([\d.]+).*?global batch size:\s*(\d+)"
    )
    return {
        int(i): (float(ms), int(batch)) for i, ms, batch in pattern.findall(Path(path).read_text())
    }


if __name__ == "__main__":
    control, resumed = map(steps, sys.argv[1:])
    matched = sorted(resumed)
    if matched != list(range(4, 9)) or any(
        i not in control or control[i][1] != resumed[i][1] for i in matched
    ):
        raise ValueError("missing matched updates for resume throughput")
    report: dict[str, object] = {"iterations": matched, "unit": "real windows per trainer second"}
    for name, run in (("uninterrupted", control), ("restored", resumed)):
        report[name] = {
            "iteration_ms": [run[i][0] for i in matched],
            "windows_per_second": sum(run[i][1] for i in matched)
            * 1000
            / sum(run[i][0] for i in matched),
        }
    print(json.dumps(report))
