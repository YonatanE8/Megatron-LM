# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Convert the public UCI household power archive to chronological FP32 training rows."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np


def prepare(archive, output):
    with zipfile.ZipFile(archive) as src, src.open("household_power_consumption.txt") as raw:
        lines = io.TextIOWrapper(raw, encoding="ascii")
        header = next(lines).strip().split(";")
        if header[:3] != ["Date", "Time", "Global_active_power"]:
            raise ValueError("unexpected UCI file layout")
        # Preserve minute order and retain missing readings as NaN.
        rows = np.loadtxt(
            (line.replace("?", "nan") for line in lines),
            delimiter=";",
            usecols=range(2, 9),
            dtype=np.float32,
            ndmin=2,
            converters=lambda field: float(field or "nan"),
        )
    np.save(output, rows[: int(0.8 * len(rows))], allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
