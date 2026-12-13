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
    target = {"fp16": 40.0, "fp32": 50.0, "bf16": 50.0}.get(precision, 30.0)
    passed = mfu >= target if precision in ("fp16", "fp32", "bf16") else mfu > target
    return {
        "target_mfu_pct": target,
        "mfu_pct": mfu,
        "passed": math.isfinite(mfu) and passed,
        "total_seconds": seconds,
        "per_repeat_mfu_pct": [r["mfu_pct"] for r in runs],
    }


def measurement(path):
    """Find the trainer receipt even when a CUDA library emits a shutdown message."""
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("{"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and "mfu_pct" in record and "timed_updates" in record:
                return record
    raise ValueError(f"missing training measurement in {path}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument(
        "--phase", choices=("ladder", "compile", "short", "hopper", "confirm"), required=True
    )
    args.add_argument("--precision", choices=("bf16", "fp16", "fp32"), required=True)
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    residual = args.add_mutually_exclusive_group()
    residual.add_argument("--bf16-patch-residual", action="store_true")
    residual.add_argument("--bf16-fp16-residual", action="store_true")
    a = args.parse_args()
    if (a.bf16_fp16_residual or a.bf16_patch_residual) and (
        a.precision != "bf16" or a.phase not in {"hopper", "confirm"}
    ):
        raise ValueError("the residual precision survey uses the BF16 hopper and confirm phases")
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
    root = a.output / "bf16-fp16-residual" if a.bf16_fp16_residual else a.output
    if a.bf16_patch_residual:
        root = a.output / "bf16-patch-residual"
    root.mkdir(parents=True, exist_ok=True)

    def run(batch, mode, steps, warmup, rep=0, save=None, resume=None, label=None):
        prefix = label or ("accuracy" if save is not None else a.phase)
        out = root / f"{prefix}-{a.precision}-b{batch}-{mode}-r{rep}.log"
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
            command += ['--fused-bf16' if a.precision == 'bf16' else '--hopper-fp16']
        if 'fp16res' in mode:
            command += ['--bf16-fp16-residual']
        if "patchres" in mode:
            command += ["--bf16-patch-residual"]
        if 'short' in mode:
            command += ['--short-views']
        if save is not None:
            command += ["--save", str(save)]
        if resume is not None:
            command += ["--resume", str(resume)]
        env = os.environ.copy()
        env['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
        with out.open('w') as h:
            proc = subprocess.run(command, stdout=h, stderr=h, env=env)
        if proc.returncode:
            err = out.read_text()
            if 'out of memory' in err.lower():
                print(out.name, 'out of memory', flush=True)
                return
            raise RuntimeError(f"{out} failed with {proc.returncode}")
        data = measurement(out)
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
        if a.precision not in ('fp16', 'bf16'):
            raise ValueError('four-variate fusion requires FP16 or BF16')
        batches = (80, 104, 112, 128) if a.precision == 'bf16' else (128, 144)
        mode = 'packed-short-hopper-compile'
        if a.bf16_fp16_residual:
            batches = (136, 144, 152)
            mode = 'packed-short-hopper-fp16res-compile'
        if a.bf16_patch_residual:
            batches = (128, 144, 152, 160)
            mode = "packed-short-hopper-patchres-compile"
        for b in batches:
            run(b, mode, 12, 5)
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
                d = measurement(log)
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
            if d.get("hopper_fp16", False) or d.get("fused_bf16", False):
                mode += "-hopper"
            if d.get("bf16_fp16_residual", False) != a.bf16_fp16_residual:
                raise ValueError(f"survey residual precision differs from confirmation: {log}")
            if d.get("bf16_patch_residual", False) != a.bf16_patch_residual:
                raise ValueError(f"survey patch precision differs from confirmation: {log}")
            if a.bf16_fp16_residual:
                mode += "-fp16res"
            if a.bf16_patch_residual:
                mode += "-patchres"
            if d['compiled']:
                mode += '-compile'
            candidates.append((d['mfu_pct'], d['batch'], mode))
        if not candidates:
            raise ValueError("run the ladder in this output directory before confirmation")
        for trial, (_, b, mode) in enumerate(sorted(set(candidates), reverse=True)):
            accuracy = None
            if "short" in mode or (a.precision == "bf16" and "compile" in mode):
                with tempfile.TemporaryDirectory(dir=root) as directory:
                    reference = Path(directory) / "reference.pt"
                    candidate = Path(directory) / "candidate.pt"
                    # In BF16, the compiled stock backward can diverge from eager at
                    # some batch sizes. Use eager arithmetic as the independent oracle.
                    reference_mode = "packed" if a.precision == "bf16" else "packed-compile"
                    if "hopper" in mode:
                        reference_mode += "-recompute"
                    control_run = run(b, reference_mode, 8, 4, rep=trial, save=reference)
                    if control_run is None and "recompute" not in reference_mode:
                        reference_mode += "-recompute"
                        control_run = run(b, reference_mode, 8, 4, rep=trial, save=reference)
                    if control_run is None:
                        accuracy = {"passed": False, "reason": "reference out of memory"}
                    elif run(b, mode, 8, 4, rep=trial, save=candidate) is None:
                        accuracy = {"passed": False, "reason": "candidate out of memory"}
                    else:
                        accuracy = compare(reference, candidate)
                        accuracy["reference_mode"] = reference_mode
                (root / f"accuracy-{a.precision}-b{b}-{mode}.json").write_text(
                    json.dumps(accuracy, indent=2, allow_nan=False) + "\n"
                )
                if not accuracy["passed"]:
                    continue
            with tempfile.TemporaryDirectory(dir=root) as directory:
                full = Path(directory) / "eight.pt"
                partial = Path(directory) / "three.pt"
                resumed = Path(directory) / "resumed.pt"
                restart = {"passed": False, "reason": "restart out of memory"}
                for label, steps, warmup, source, target in (
                    ("restart-eight", 8, 4, None, full),
                    ("restart-three", 3, 0, None, partial),
                    ("restart-resumed", 5, 0, partial, resumed),
                ):
                    receipt = run(
                        b, mode, steps, warmup, rep=trial, save=target, resume=source, label=label
                    )
                    if receipt is None:
                        restart["phase"] = label
                        break
                else:
                    restart = compare(full, resumed, exact=True)
            (root / f"restart-{a.precision}-b{b}-{mode}.json").write_text(
                json.dumps(restart, indent=2, allow_nan=False) + "\n"
            )
            if restart["passed"]:
                break
        else:
            raise RuntimeError("no surveyed configuration passed accuracy and fresh-process restart")
        runs = [run(b, mode, 35, 5, rep) for rep in range(3)]
        result = confirmation_result(runs, peak, a.precision)
        result.update(
            precision=a.precision,
            bf16_fp16_residual=a.bf16_fp16_residual,
            bf16_patch_residual=a.bf16_patch_residual,
            batch=b,
            mode=mode,
            data_sha256=digest,
            gpu=name,
            dense_peak_tflops=peak,
            timed_updates=90,
            accuracy=accuracy,
            restart=restart,
        )
        receipt = json.dumps(result, indent=2, allow_nan=False)
        (root / f"confirmation-{a.precision}.json").write_text(receipt + "\n")
        print(receipt, flush=True)
        if not result["passed"]:
            raise SystemExit(f"measured MFU missed the {result['target_mfu_pct']:.0f}% target")


if __name__ == '__main__':
    main()
