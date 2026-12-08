# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Time matched useful work under the ordinary Megatron objective trainer."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

from examples.jepa.benchmark_report import collective_activity, compare_pairs, main
from examples.timeseries.data import json_bytes
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback

__all__ = ["Benchmark", "collective_activity", "compare_pairs"]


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
        properties = torch.cuda.get_device_properties(self.device)
        local_device = (properties.name, str(getattr(properties, "uuid", "") or ""))
        self.rank_devices = [local_device]
        if self.group.size() > 1:
            self.rank_devices = [None] * self.group.size()
            dist.all_gather_object(self.rank_devices, local_device, group=self.group)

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

    def record(self, context, attempt, work, trace, model_flops=None):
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
        # Irregular attention and target eligibility are counted outside the timed window.
        if model_flops is not None:
            total = model_flops()
            if total is not None:
                work = (*work, total)
        counts = torch.tensor(work, dtype=torch.int64, device=self.device)
        traces = [trace]
        if self.group.size() > 1:
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self.group)
            dist.all_reduce(counts, group=self.group)
            traces = [None] * self.group.size()
            dist.all_gather_object(traces, trace, group=self.group)
        work_digest = hashlib.sha256(json_bytes(traces)).hexdigest()
        timing, preparation, input_time, allocated, reserved = maxima.tolist()
        windows, kept, targets, flops, *model_work = counts.tolist()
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
                "block_projection_flops": flops,
                **({"model_flops": model_work[0]} if model_work else {}),
                "work_digest": work_digest,
            }
        )
        if self.profiler is not None:
            self.write_collective_trace(attempt, end - self.started)

    def write_collective_trace(self, attempt, elapsed):
        """Summarize one steady update before adding any timing-report collectives."""
        with tempfile.TemporaryDirectory() as temporary:
            trace = Path(temporary) / "cuda.json"
            self.profiler.export_chrome_trace(str(trace))
            activity = collective_activity(json.loads(trace.read_text())["traceEvents"])
            if not activity["kernels_by_device_time"]:
                raise ValueError("the requested trace captured no GPU kernels")
        self.profiler = None
        if self.group.size() > 1 and activity["nccl_kernels"] == 0:
            raise ValueError("the requested trace captured no NCCL kernels")
        self.collective_trace.mkdir(parents=True, exist_ok=True)
        path = self.collective_trace / f"rank-{dist.get_rank()}.json"
        with path.open("xb") as stream:
            stream.write(
                json_bytes(
                    {
                        "attempt": attempt,
                        "rank_elapsed_seconds": elapsed,
                        "kernel_active_fraction": activity["kernel_active_us"] / (elapsed * 1e6),
                        **activity,
                    }
                )
                + b"\n"
            )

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
                            "rank_devices": self.rank_devices,
                            "collective_diagnostic": self.collective_trace is not None,
                        }
                    )
                    + b"\n"
                )


if __name__ == "__main__":
    main()
