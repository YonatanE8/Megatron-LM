# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Time matched useful work under the ordinary Megatron objective trainer."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

from examples.timeseries.data import json_bytes
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


def collective_activity(events):
    """Measure NCCL device time and its overlap with other CUDA kernels."""
    boundaries = []
    collectives = 0
    for event in events:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        collective = "nccl" in event["name"].lower()
        start, end = event["ts"], event["ts"] + event["dur"]
        if end <= start:
            continue
        boundaries.extend(((start, collective, 1), (end, collective, -1)))
        collectives += int(collective)
    active = [0, 0]
    previous = 0.0
    total = uncovered = 0.0
    for tick, collective, delta in sorted(boundaries):
        if active[1]:
            total += tick - previous
            if not active[0]:
                uncovered += tick - previous
        active[collective] += delta
        previous = tick
    return {
        "nccl_kernels": collectives,
        "nccl_active_us": total,
        "nccl_without_other_kernel_us": uncovered,
    }


class Benchmark(Callback):
    """Measure the slowest rank from input preparation through a completed update."""

    def __init__(self, destination, descriptor, *, warmup=20, measured=100, collective_trace=None):
        if warmup < 20 or measured < 100:
            raise ValueError("benchmark requires at least 20 warmup and 100 measured steps")
        self.destination, self.descriptor = destination, descriptor
        self.warmup, self.measured = warmup, measured
        self.steps = []
        self.collective_trace = collective_trace
        self.trace_attempt = warmup + 4
        self.profiler = None

    def on_data_init_start(self, context):
        model = unwrap_model(context.model[0])
        self.group = model.pg_collection.dp
        self.device = next(model.parameters()).device

    def start(self, index, build, iterator):
        if index >= self.warmup:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            if self.collective_trace is not None and index == self.trace_attempt:
                self.profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                self.profiler.start()
            self.started = time.perf_counter()
        result = build(index, iterator)
        self.prepared = time.perf_counter()
        return result

    def read_inputs(self, read):
        """Time data admission, transforms and the synchronized input check."""
        start = time.perf_counter()
        result = read()
        self.input_seconds = time.perf_counter() - start
        return result

    def record(self, context, attempt, work, trace):
        if attempt < self.warmup or attempt >= self.warmup + self.measured:
            return
        if context.skipped_iter:
            raise ValueError("benchmark work includes a skipped optimizer attempt")
        torch.cuda.synchronize(self.device)
        end = time.perf_counter()
        if self.profiler is not None:
            self.profiler.stop()
        maxima = torch.tensor(
            [
                end - self.started,
                self.prepared - self.started,
                self.input_seconds,
                torch.cuda.max_memory_allocated(self.device),
                torch.cuda.max_memory_reserved(self.device),
            ],
            dtype=torch.float64,
            device=self.device,
        )
        counts = torch.tensor(work, dtype=torch.int64, device=self.device)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self.group)
        dist.all_reduce(counts, group=self.group)
        traces = [None] * self.group.size()
        dist.all_gather_object(traces, trace, group=self.group)
        work_digest = hashlib.sha256(json_bytes(traces)).hexdigest()
        timing, preparation, input_time, allocated, reserved = maxima.tolist()
        windows, kept, targets = counts.tolist()
        self.steps.append(
            {
                "seconds": timing,
                "preflight_seconds": preparation,
                "input_seconds": input_time,
                "allocated_bytes": int(allocated),
                "reserved_bytes": int(reserved),
                "windows": windows,
                "kept_tokens": kept,
                "target_elements": targets,
                "work_digest": work_digest,
            }
        )
        if self.profiler is not None:
            self.write_collective_trace(attempt)

    def write_collective_trace(self, attempt):
        """Summarize one steady update before adding any timing-report collectives."""
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "cuda.json"
            self.profiler.export_chrome_trace(str(trace))
            activity = collective_activity(json.loads(trace.read_text())["traceEvents"])
        self.profiler = None
        if self.group.size() > 1 and activity["nccl_kernels"] == 0:
            raise ValueError("the requested trace captured no NCCL kernels")
        self.collective_trace.mkdir(parents=True, exist_ok=True)
        path = self.collective_trace / f"rank-{dist.get_rank()}.json"
        with path.open("xb") as stream:
            stream.write(json_bytes({"attempt": attempt, **activity}) + b"\n")

    def on_train_end(self, _context):
        if len(self.steps) != self.measured:
            raise ValueError("benchmark did not reach its measured endpoint")
        if self.group.rank() == 0:
            with self.destination.open("xb") as stream:
                stream.write(
                    json_bytes(
                        {
                            "identity": self.descriptor,
                            "warmup": self.warmup,
                            "steps": self.steps,
                            "device": torch.cuda.get_device_name(self.device),
                            "devices": self.group.size(),
                            "collective_diagnostic": self.collective_trace is not None,
                        }
                    )
                    + b"\n"
                )


def compare_pairs(paths):
    """Verify matched per-step work and apply the reviewed threshold to three pairs."""
    if len(paths) != 6:
        raise ValueError("supply six files as three ordered control/candidate pairs")
    reports = [json.loads(Path(path).read_text()) for path in paths]

    def summarize(report):
        if report.get("collective_diagnostic"):
            raise ValueError("collective diagnostics must be run separately from paired timing")
        steps = report["steps"]
        if report["warmup"] < 20 or len(steps) < 100:
            raise ValueError("incomplete paired measurement")
        times = [row["seconds"] for row in steps]
        work = [row["windows"] for row in steps]
        if any(t <= 0 for t in times):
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
        return summary

    pairs = []
    for control, candidate in zip(reports[::2], reports[1::2], strict=True):
        for key in ("identity", "warmup", "device", "devices"):
            if control[key] != candidate[key]:
                raise ValueError(f"paired measurements differ in {key}")
        for left, right in zip(control["steps"], candidate["steps"], strict=True):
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
    return {
        "pairs": pairs,
        "median_throughput_ratio": throughput,
        "median_memory_ratio": memory,
        "performance_threshold_met": wins_speed or wins_memory,
    }


def main():
    """Compare three matched pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs=6, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_pairs(args.pairs), sort_keys=True))


if __name__ == "__main__":
    main()
