# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare and score a bounded TS-JEPA Weather batch-size benchmark."""

import argparse
import json
import statistics
from pathlib import Path

import yaml

from examples.jepa.mfu import measured_mfu, weather_model_flops
from examples.timeseries.data import digest

MODELS = {"reference": (128, 2, 1), "larger": (768, 12, 12)}
LOCAL_BATCHES = (4, 8, 16, 32)


def prepare(root, devices):
    """Write matched profiles with a common inventory divisible by every global batch."""
    from examples.jepa.regular import RegularGridDataset

    data = RegularGridDataset(root / "input/manifest.json", "train")
    largest_batch = devices * max(LOCAL_BATCHES)
    count = len(data) // largest_batch * largest_batch
    if count == 0:
        raise ValueError("the Weather training split has fewer windows than the largest batch")
    for size, (width, heads, layers) in MODELS.items():
        for local_batch in LOCAL_BATCHES:
            cell = root / f"{size}-{local_batch}"
            cell.mkdir()
            for arm in ("control", "candidate"):
                profile = {
                    "extends": f"ts_jepa_weather_bf16_{arm}",
                    "width": width,
                    "heads": heads,
                    "layers": layers,
                    "micro_batch": local_batch,
                    "global_batch": local_batch * devices,
                    "predictor_fp32": True,
                    "prefix_limit": count,
                }
                (cell / f"{arm}.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")


def report(root, devices, device, peak, peak_source):
    """Verify identities, useful work and paired sample/mask traces for the two geometries."""
    from examples.jepa.config import read_profile

    manifest = root / "input/manifest.json"
    data = json.loads(manifest.read_bytes())
    if data["version"] != 2 or data["train_window_stride"] != 32:
        raise ValueError("the scaling case requires a train-only 32-row stride")
    largest_batch = devices * max(LOCAL_BATCHES)
    count = len(data["splits"]["train"]["windows"]) // largest_batch * largest_batch
    report = {
        "dense_bf16_tflops_per_gpu": peak,
        "peak_source": peak_source,
        "manifest_sha256": digest(manifest),
        "source_sha256": data["source_sha256"],
        "train_window_stride": data["train_window_stride"],
        "eligible_train_windows": len(data["splits"]["train"]["windows"]),
        "cells": {},
    }
    rank_devices = None
    traces = {}
    for size, (width, heads, layers) in MODELS.items():
        for local_batch in LOCAL_BATCHES:
            name = f"{size}-{local_batch}"
            cell = root / name
            profile = read_profile(cell / "candidate.yaml")
            timing = json.loads((cell / "timing.json").read_bytes())
            checkpoint = cell / "timed"
            descriptor = json.loads((checkpoint / "jepa.json").read_bytes())
            batch = local_batch * devices
            identity = timing["identity"]["profile"]
            expected = dict(
                width=width,
                heads=heads,
                layers=layers,
                global_batch=batch,
                micro_batch=local_batch,
                precision="bf16",
                teacher="full_window",
                predictor_fp32=True,
                prefix_limit=count,
            )
            for record in (profile, identity, descriptor["profile"]):
                if {key: record[key] for key in expected} != expected:
                    raise ValueError(f"{name} does not match its scaling profile")
            if descriptor["purpose"] != "benchmark" or not descriptor["profile"]["vectorized"]:
                raise ValueError(f"{name} requires the vectorized benchmarking trainer")
            if {descriptor["input_sha256"], timing["identity"]["manifest_sha256"]} != {
                report["manifest_sha256"]
            }:
                raise ValueError(f"{name} has a different input manifest")
            last = int((checkpoint / "latest_checkpointed_iteration.txt").read_text())
            if (last, timing["warmup"], len(timing["steps"]), timing["devices"]) != (
                120,
                20,
                100,
                devices,
            ):
                raise ValueError(f"{name} has incomplete timing or checkpoint evidence")
            if rank_devices is None:
                rank_devices = timing["rank_devices"]
            if timing["rank_devices"] != rank_devices:
                raise ValueError("all scaling measurements require the same physical devices")
            steps = timing["steps"]
            flops = weather_model_flops(
                batch, width, layers, "full_window", patch_length=32, kernel=3
            )
            for step in steps:
                if (
                    step["windows"],
                    step["kept_tokens"],
                    step["target_elements"],
                    step["model_flops"],
                ) != (batch, 3 * batch, 7 * batch * width, flops):
                    raise ValueError(f"{name} contains an incomplete batch or incorrect work count")
            sequence = [step["work_digest"] for step in steps]
            if sequence != traces.setdefault(local_batch, sequence):
                raise ValueError(f"{name} used different windows or masks at the same batch size")
            times = [step["seconds"] for step in steps]
            mfu = measured_mfu(timing, device, peak, field="model_flops")
            parity = json.loads((cell / "parity.json").read_bytes())
            passed = float(parity["max_relative_l2"]) < 0.01 and not parity["elementwise_failures"]
            if parity["attempt"] != 8 or parity["passed"] != passed or not parity["tensors"]:
                raise ValueError(f"{name} has an inconsistent accuracy receipt")
            report["cells"][name] = {
                "width": width,
                "heads": heads,
                "encoder_layers": layers,
                "predictor_layers": 1,
                "unique_training_windows": identity["prefix_limit"],
                "windows_per_gpu": local_batch,
                "global_batch": batch,
                "timed_updates": len(steps),
                "timed_window_visits": batch * len(steps),
                "timing_sha256": digest(cell / "timing.json"),
                "median_ms": statistics.median(times) * 1000,
                "p95_ms": sorted(times)[94] * 1000,
                "windows_per_second": batch * len(steps) / sum(times),
                "kept_tokens_per_second": 3 * batch * len(steps) / sum(times),
                "target_elements_per_second": 7 * width * batch * len(steps) / sum(times),
                "median_input_ms": statistics.median(s["input_seconds"] for s in steps) * 1000,
                "peak_allocated_bytes": max(s["allocated_bytes"] for s in steps),
                "peak_reserved_bytes": max(s["reserved_bytes"] for s in steps),
                "model_mfu_percent": mfu * 100,
                "above_20_percent": mfu > 0.2,
                "eight_update_accuracy_pass": passed,
                "worst_tensor": parity["worst_tensor"],
                "worst_relative_l2": parity["max_relative_l2"],
                "parity_sha256": digest(cell / "parity.json"),
            }
    report["rank_devices"] = rank_devices
    (root / "scaling.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--device")
    parser.add_argument("--peak", type=float)
    parser.add_argument("--peak-source")
    args = parser.parse_args()
    if args.devices < 1:
        parser.error("--devices must be positive")
    if args.action == "prepare":
        prepare(args.root, args.devices)
    else:
        if not (args.device and args.peak and args.peak_source):
            parser.error("supply --device, --peak and --peak-source for the hardware measured")
        results = report(args.root, args.devices, args.device, args.peak, args.peak_source)
        if not all(
            cell["eight_update_accuracy_pass"] and cell["above_20_percent"]
            for cell in results["cells"].values()
        ):
            raise SystemExit(3)
