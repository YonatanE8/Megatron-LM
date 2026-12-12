# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bounded one-device survey, then independently repeat the best end-to-end setting."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .compare_checkpoints import compare


def confirmation_result(runs, peak, precision=None):
    """Use the total useful work and total wall time of the three fresh processes."""
    if len(runs) != 3 or any(r is None or r["timed_updates"] != 30 for r in runs):
        raise RuntimeError("confirmation needs three completed 30-update timing windows")
    seconds = sum(r["seconds"] for r in runs)
    operations = sum(r["timed_updates"] * r["useful_flops_per_update"] for r in runs)
    mfu = 100 * operations / (seconds * peak * 1e12)
    target = {"fp16": 40.0, "fp32": 50.0}.get(precision, 30.0)
    passed = mfu >= target if precision in ("fp16", "fp32") else mfu > target
    return {
        "target_mfu_pct": target,
        "mfu_pct": mfu,
        "passed": math.isfinite(mfu) and passed,
        "total_seconds": seconds,
        "per_repeat_mfu_pct": [r["mfu_pct"] for r in runs],
    }


def main():
    args = argparse.ArgumentParser()
    args.add_argument(
        "--phase", choices=("ladder", "compile", "short", "hopper", "confirm"), required=True
    )
    args.add_argument("--precision", choices=("bf16", "fp16", "fp32"), required=True)
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    a = args.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError("expose exactly one H100 SXM device")
    props = torch.cuda.get_device_properties(0)
    name = props.name

    # H100 SXM5 80 GB, dense (unstructured/sparse peaks do not apply).
    if (
        "H100" not in name
        or "HBM3" not in name
        or "MIG" in name
        or not 75e9 < props.total_memory < 90e9
    ):
        raise ValueError(
            f"verify dense throughput peaks for {name} before running this SXM benchmark"
        )
    peak = 67.0 if a.precision == 'fp32' else 989.5
    root = a.output
    root.mkdir(parents=True, exist_ok=True)

    def run(batch, mode, steps, warmup, rep=0, save=None):
        prefix = "accuracy" if save is not None else a.phase
        out = root / f'{prefix}-{a.precision}-b{batch}-{mode}-r{rep}.log'
        if out.exists():
            raise FileExistsError(f"use a new output directory or the next phase: {out}")
        command = [
            sys.executable,
            '-m',
            'examples.jepa.timestral.train',
            '--data',
            str(a.data),
            '--precision',
            a.precision,
            '--batch',
            str(batch),
            '--channels',
            '4',
            '--steps',
            str(steps),
            '--warmup',
            str(warmup),
            '--peak-tflops',
            str(peak),
        ]
        if 'pack' in mode:
            command += ['--packed']
        if 'compile' in mode:
            command += ['--compile']
        if 'recompute' in mode:
            command += ['--reference-recompute']
        if 'hopper' in mode:
            command += ['--hopper-fp16']
        if 'short' in mode:
            command += ['--short-views']
        if save is not None:
            command += ["--save", str(save)]
        env = os.environ.copy()
        env['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
        with out.open('w') as h:
            proc = subprocess.run(command, stdout=h, stderr=h, env=env)
        if proc.returncode:
            err = out.read_text()
            if 'out of memory' in err.lower():
                print(out.name, 'out of memory', flush=True)
                return
            raise RuntimeError(f'{out} failed with {proc.returncode}')
        data = json.loads(out.read_text().splitlines()[-1])
        print(out.name, data['mfu_pct'], data['seconds_per_update'], flush=True)
        return data

    if a.phase == 'ladder':
        for b in [4, 8, 16, 32]:
            run(b, 'packed', 8, 3)
        run(8, 'grouped', 8, 3)
    elif a.phase == 'compile':
        for b in [4, 8, 16, 32]:
            run(b, 'packed-compile', 10, 5)
    elif a.phase == 'hopper':
        if a.precision != 'fp16':
            raise ValueError("Hopper four-variate fusion uses FP16")
        for b in (128, 144):
            run(b, 'packed-short-hopper-compile', 12, 5)
    elif a.phase == 'short':
        if a.precision == 'fp32':
            raise ValueError("the short-view CUDA kernels use FP16 or BF16")
        for b in [4, 8, 16, 32, 48, 64, 80]:
            run(b, 'packed-short-compile', 10, 5)
    else:
        candidates = []
        with a.data.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        logs = [
            log
            for phase in ("ladder", "compile", "short", "hopper")
            for log in root.glob(f"{phase}-{a.precision}-b*.log")
        ]
        for log in logs:
            try:
                d = json.loads(log.read_text().splitlines()[-1])
            except (ValueError, IndexError):
                continue
            if (
                d["data_sha256"] != digest
                or d["gpu"] != name
                or d["precision"] != a.precision
                or d["peak_tflops"] != peak
                or d["torch"] != str(torch.__version__)
                or d.get("readout", "legacy") != "fp32"
            ):
                raise ValueError(f"survey input or runtime differs from confirmation: {log}")
            mode = 'packed' if d['packed'] else 'grouped'
            if d.get('short_views', False):
                mode += '-short'
            if d.get("hopper_fp16", False):
                mode += "-hopper"
            if d['compiled']:
                mode += '-compile'
            candidates.append((d['mfu_pct'], d['batch'], mode))
        if not candidates:
            raise ValueError("run the ladder in this output directory before confirmation")
        accuracy = None
        for _, b, mode in sorted(candidates, reverse=True):
            if "short" not in mode:
                accuracy = None
                break
            with tempfile.TemporaryDirectory(dir=root) as directory:
                reference = Path(directory) / "reference.pt"
                candidate = Path(directory) / "candidate.pt"
                reference_mode = (
                    "packed-compile-recompute" if "hopper" in mode else "packed-compile"
                )
                control_run = run(b, reference_mode, 8, 4, save=reference)
                if control_run is None and "recompute" not in reference_mode:
                    reference_mode = "packed-compile-recompute"
                    control_run = run(b, "packed-compile-recompute", 8, 4, save=reference)
                if control_run is None:
                    accuracy = {"passed": False, "reason": "reference out of memory"}
                elif run(b, mode, 8, 4, save=candidate) is None:
                    accuracy = {"passed": False, "reason": "candidate out of memory"}
                else:
                    accuracy = compare(reference, candidate)
                    accuracy["reference_mode"] = reference_mode
            (root / f"accuracy-{a.precision}-b{b}.json").write_text(
                json.dumps(accuracy, indent=2, allow_nan=False) + "\n"
            )
            if accuracy["passed"]:
                break
        else:
            raise RuntimeError("none of the measured settings passed the checkpoint comparison")
        runs = [run(b, mode, 35, 5, rep) for rep in range(3)]
        result = confirmation_result(runs, peak, a.precision)
        result.update(
            precision=a.precision,
            batch=b,
            mode=mode,
            data_sha256=digest,
            gpu=name,
            dense_peak_tflops=peak,
            timed_updates=90,
            accuracy=accuracy,
        )
        receipt = json.dumps(result, indent=2, allow_nan=False)
        (root / f"confirmation-{a.precision}.json").write_text(receipt + "\n")
        print(receipt, flush=True)
        if not result["passed"]:
            raise SystemExit(f"measured MFU missed the {result['target_mfu_pct']:.0f}% target")


if __name__ == '__main__':
    main()
