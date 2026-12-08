# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Summarize JEPA GPU traces and compare three matched timing pairs."""

import argparse
import json
import math
import statistics
from pathlib import Path

from examples.jepa.mfu import measured_mfu, projection_mfu


def collective_activity(events):
    """Measure NCCL device time and its overlap with other CUDA kernels."""
    boundaries = []
    kernels = {}
    collectives = 0
    for event in events:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        collective = "nccl" in event["name"].lower()
        start, end = event["ts"], event["ts"] + event["dur"]
        if end <= start:
            continue
        name = event["name"]
        calls, duration = kernels.get(name, (0, 0.0))
        kernels[name] = (calls + 1, duration + end - start)
        boundaries.extend(((start, collective, 1), (end, collective, -1)))
        collectives += int(collective)
    active = [0, 0]
    previous = 0.0
    total = uncovered = busy = 0.0
    for tick, collective, delta in sorted(boundaries):
        if any(active):
            busy += tick - previous
        if active[1]:
            total += tick - previous
            if not active[0]:
                uncovered += tick - previous
        active[collective] += delta
        previous = tick
    return {
        "kernel_active_us": busy,
        "kernels_by_device_time": [
            {"name": name, "calls": calls, "sum_us": duration}
            for name, (calls, duration) in sorted(kernels.items(), key=lambda item: -item[1][1])
        ],
        "nccl_kernels": collectives,
        "nccl_active_us": total,
        "nccl_without_other_kernel_us": uncovered,
    }


def compare_pairs(paths, *, device=None, dense_bf16_tflops=None, peak_source=None):
    """Verify matched per-step work and apply the reviewed threshold to three pairs."""
    if len(paths) != 6:
        raise ValueError("supply six files as three ordered control/candidate pairs")
    reports = [json.loads(Path(path).read_text()) for path in paths]

    measure_mfu = dense_bf16_tflops is not None
    if measure_mfu != bool(device) or measure_mfu != bool(peak_source):
        raise ValueError("supply the exact device, dense BF16 peak and its source together")
    if len({Path(path).resolve() for path in paths}) != 6:
        raise ValueError("each timed arm needs a distinct receipt")
    model_counts = {"model_flops" in row for report in reports for row in report["steps"]}
    if len(model_counts) > 1:
        raise ValueError("model FLOPs must be recorded for all timed updates or none")
    mfu_basis = "model_mfu" if model_counts == {True} else "projection_mfu_lower_bound"
    for report in reports[1:]:
        for key in ("identity", "warmup", "device", "devices"):
            if report[key] != reports[0][key]:
                raise ValueError(f"benchmark suite differs in {key}")
        if report.get("rank_devices") != reports[0].get("rank_devices"):
            raise ValueError("benchmark suite differs in physical devices")

    def summarize(report):
        if report.get("collective_diagnostic"):
            raise ValueError("collective diagnostics must be run separately from paired timing")
        steps = report["steps"]
        if report["warmup"] < 20 or len(steps) < 100:
            raise ValueError("incomplete paired measurement")
        times = [row["seconds"] for row in steps]
        work = [row["windows"] for row in steps]
        if any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("benchmark step time must be positive")
        summary = {
            "windows_per_second": statistics.median(
                n / t for n, t in zip(work, times, strict=True)
            ),
            "kept_tokens_per_second": statistics.median(
                row["kept_tokens"] / row["seconds"] for row in steps
            ),
            "targets_per_second": statistics.median(
                row["target_elements"] / row["seconds"] for row in steps
            ),
            "median_seconds": statistics.median(times),
            "p95_seconds": sorted(times)[int(len(times) * 0.95) - 1],
            "median_preflight_seconds": statistics.median(
                row["preflight_seconds"] for row in steps
            ),
            "total_windows": sum(work),
            "total_kept_tokens": sum(row["kept_tokens"] for row in steps),
            "total_target_elements": sum(row["target_elements"] for row in steps),
            "peak_allocated": max(row["allocated_bytes"] for row in steps),
            "peak_reserved": max(row["reserved_bytes"] for row in steps),
        }
        if all("input_seconds" in row for row in steps):
            summary["median_input_seconds"] = statistics.median(
                row["input_seconds"] for row in steps
            )
        if measure_mfu:
            summary["projection_mfu_lower_bound"] = projection_mfu(
                report, device, dense_bf16_tflops
            )
            if mfu_basis == "model_mfu":
                summary["model_mfu"] = measured_mfu(
                    report, device, dense_bf16_tflops, field="model_flops"
                )
        return summary

    pairs = []
    for control, candidate in zip(reports[::2], reports[1::2], strict=True):
        for left, right in zip(control["steps"], candidate["steps"], strict=True):
            if left.get("block_projection_flops") != right.get("block_projection_flops"):
                raise ValueError("paired measurements differ in projection FLOPs")
            if left.get("model_flops") != right.get("model_flops"):
                raise ValueError("paired measurements differ in model FLOPs")
            for field in ("windows", "kept_tokens", "target_elements", "work_digest"):
                if left[field] != right[field]:
                    raise ValueError(f"paired measurements differ in {field}")
        a, b = summarize(control), summarize(candidate)
        pairs.append(
            {
                "control": a,
                "candidate": b,
                "throughput_ratio": b["windows_per_second"] / a["windows_per_second"],
                "memory_ratio": b["peak_allocated"] / a["peak_allocated"],
            }
        )
    throughput = statistics.median(pair["throughput_ratio"] for pair in pairs)
    memory = statistics.median(pair["memory_ratio"] for pair in pairs)
    wins_speed = (
        throughput >= 1.10
        and memory <= 1.05
        and all(pair["throughput_ratio"] > 1 and pair["memory_ratio"] <= 1.05 for pair in pairs)
    )
    wins_memory = (
        memory <= 0.85
        and throughput >= 0.95
        and all(pair["memory_ratio"] < 1 and pair["throughput_ratio"] >= 0.95 for pair in pairs)
    )
    result = {
        "pairs": pairs,
        "median_throughput_ratio": throughput,
        "median_memory_ratio": memory,
        "performance_threshold_met": wins_speed or wins_memory,
    }
    if measure_mfu:
        result.update(
            device=device,
            dense_bf16_tflops_per_gpu=dense_bf16_tflops,
            peak_source=peak_source,
            mfu_basis=mfu_basis,
            mfu_threshold_met=all(pair["candidate"][mfu_basis] > 0.20 for pair in pairs),
        )
    return result


def main():
    """Compare three matched pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs=6, type=Path)
    parser.add_argument("--device", help="exact device name from the timing receipts")
    parser.add_argument("--dense-bf16-tflops", type=float, help="published dense peak per GPU")
    parser.add_argument("--peak-source", help="hardware specification used for the dense BF16 peak")
    args = parser.parse_args()
    result = compare_pairs(
        args.pairs,
        device=args.device,
        dense_bf16_tflops=args.dense_bf16_tflops,
        peak_source=args.peak_source,
    )
    print(json.dumps(result, sort_keys=True))
    if result.get("mfu_threshold_met") is False:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
