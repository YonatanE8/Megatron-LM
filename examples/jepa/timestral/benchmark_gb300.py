# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Qualify synchronous training on one four-GB300 node with per-device dense peaks."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

from .compare_checkpoints import compare

PEAK_TFLOPS = {"bf16": 2500, "fp32": 80}
TARGET_MFU = {"bf16": 40, "fp32": 50}


def write_result(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def run(
    root,
    label,
    data,
    precision,
    batch,
    steps,
    warmup,
    *,
    fused=False,
    count=4,
    save=None,
    resume=None,
    recompute=False,
    compiled=True,
    allow_oom=False,
):
    log = root / f"{label}.log"
    args = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={count}",
        "--module",
        "examples.jepa.timestral.train",
        "--data",
        str(data),
        "--precision",
        precision,
        "--batch",
        str(batch),
        "--channels",
        "4",
        "--packed",
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
        "--peak-tflops",
        str(PEAK_TFLOPS[precision]),
    ]
    if compiled:
        args.append("--compile")
    if fused:
        args.extend(["--short-views", "--fused-bf16"])
    if recompute:
        args.append("--reference-recompute")
    if save is not None:
        args.extend(["--save", str(save)])
    if resume is not None:
        args.extend(["--resume", str(resume)])
    env = os.environ.copy()
    if precision == "fp32":
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    with log.open("x") as handle:
        process = subprocess.run(args, stdout=handle, stderr=subprocess.STDOUT, env=env)
    output = log.read_text()
    if process.returncode:
        if allow_oom and "out of memory" in output.lower():
            return None
        raise RuntimeError(f"{label} failed with exit code {process.returncode}; see {log}")
    entries = []
    for line in output.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if "useful_flops_per_update" in record:
                entries.append(record)
    if len(entries) != 1:
        raise ValueError(f"{label} expected exactly one rank-zero measurement")
    result = entries[0]
    identity = (
        result["data_parallel_size"],
        result["batch"],
        result["timed_updates"],
        result["peak_tflops"],
        result["precision"],
    )
    if identity != (
        count,
        batch * count,
        steps - warmup,
        count * PEAK_TFLOPS[precision],
        precision,
    ):
        raise ValueError(f"{label} has inconsistent ranks, batch, timing window, precision or peak")
    return result


def verify_tensors(root, label, reference, candidate, *, exact=False):
    result = compare(reference, candidate, exact=exact)
    write_result(root / f"{label}.json", result)
    if not result["passed"]:
        raise RuntimeError(f"{label} exceeded the checkpoint tolerance")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", required=True, choices=PEAK_TFLOPS)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-per-rank", type=int, nargs="+", required=True)
    p.add_argument("--phase", choices=["layout", "survey", "qualify"], required=True)
    a = p.parse_args()
    if torch.cuda.device_count() != 4:
        raise ValueError("expose the four GPUs on one GB300 tray")
    devices = [torch.cuda.get_device_properties(i) for i in range(4)]
    if any("GB300" not in d.name.upper() or (d.major, d.minor) != (10, 3) for d in devices):
        raise ValueError(f"verify the GPU model and dense peaks for {[d.name for d in devices]}")
    if min(a.batch_per_rank) < 2:
        raise ValueError("each rank requires at least two windows")
    a.output.mkdir(parents=True, exist_ok=True)
    fused = a.precision == "bf16"
    peak = 4 * PEAK_TFLOPS[a.precision]
    if a.phase == "survey":
        for batch in a.batch_per_rank:
            name = f"survey-{a.precision}-{batch}"
            result = run(
                a.output, name, a.data, a.precision, batch, 10, 5, fused=fused, allow_oom=True
            )
            if result is None:
                result = {"status": "out_of_memory", "windows_per_rank": batch}
            write_result(a.output / f"{name}.json", result)
        return
    if len(a.batch_per_rank) != 1:
        raise ValueError("use exactly one local batch for a layout check or qualification")
    batch = a.batch_per_rank[0]
    root = a.output / f"{a.phase}-{a.precision}-{batch}"
    root.mkdir()

    def train(label, steps, warmup, **options):
        return run(root, label, a.data, a.precision, batch, steps, warmup, **options)

    if a.phase == "layout":
        one = root / "one-rank.pt"
        four = root / "four-ranks.pt"
        # Match the global draw, the projector batch and optimizer updates across layouts.
        run(
            root,
            "one-rank",
            a.data,
            a.precision,
            4 * batch,
            8,
            4,
            count=1,
            save=one,
            recompute=True,
            compiled=False,
        )
        train("four-ranks", 8, 4, save=four, compiled=False)
        verify_tensors(root, "layout", one, four)
        return
    control = root / "stock.pt"
    direct = root / "eight.pt"
    partition = root / "three.pt"
    resumed = root / "resumed.pt"
    first = train("candidate", 8, 4, fused=fused, save=direct)
    if train("control", 8, 4, save=control, compiled=False, allow_oom=True) is None:
        train("control-recompute", 8, 4, save=control, compiled=False, recompute=True)
    parity = verify_tensors(root, "accuracy", control, direct)
    train("first-three", 3, 0, fused=fused, save=partition)
    train("next-five", 5, 0, fused=fused, resume=partition, save=resumed)
    restart = verify_tensors(root, "restart", direct, resumed, exact=True)
    runs = [train(f"timing-{i}", 35, 5, fused=fused) for i in range(3)]
    for result in runs:
        if (
            result["data_sha256"] != first["data_sha256"]
            or result["useful_flops_per_update"] != first["useful_flops_per_update"]
        ):
            raise ValueError("timing windows disagree on data or useful work")
    seconds = sum(result["seconds"] for result in runs)
    total_steps = sum(result["timed_updates"] for result in runs)
    mfu = 100 * first["useful_flops_per_update"] * total_steps / (seconds * peak * 1e12)
    target = TARGET_MFU[a.precision]
    result = dict(
        precision=a.precision,
        gpu_names=[d.name for d in devices],
        global_batch=4 * batch,
        dense_peak_tflops=peak,
        aggregate_mfu_pct=mfu,
        target_mfu_pct=target,
        each_mfu_pct=[r["mfu_pct"] for r in runs],
        seconds=seconds,
        windows_per_second=4 * batch * total_steps / seconds,
        accuracy=parity,
        restart=restart,
        passed=math.isfinite(mfu) and mfu >= target,
    )
    write_result(root / "qualification.json", result)
    if not result["passed"]:
        raise SystemExit(f"{mfu:.3f}% MFU fell below {target}%")


if __name__ == "__main__":
    main()
