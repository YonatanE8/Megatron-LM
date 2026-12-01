# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Measure paired fixed-work temporal JEPA layouts under the ordinary Megatron optimizer."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import SmokeConfig, WindowSchedule
from megatron.core import parallel_state
from megatron.core.models.jepa.context import align_context_targets
from megatron.core.models.jepa.loss import latent_loss_sum
from megatron.core.models.jepa.packing import SegmentedTokens
from megatron.core.models.timeseries.encoder import EncodedViewInput
from megatron.core.utils import unwrap_model
from megatron.temporal_data.schema import ChannelSpec
from megatron.training.global_vars import get_train_state


class CapturedWindows:
    """Fixed, seeded observation slots with public channel/time queries and an enclosing teacher."""

    def __init__(self, profile, global_batch, updates, seed):
        self.lengths = (64, 128, 256, 1024) if profile == "high" else (960, 992, 1008, 1024)
        self.cfg = SmokeConfig(
            1,
            4,
            16,
            1024,
            [1, 4, 16, 64],
            8,
            512,
            8,
            256,
            4,
            4,
            0.99,
            0.5,
            seed,
            global_batch,
            updates,
        )
        channels = {
            i: ChannelSpec(
                i, i % 4, str(i), "1", "continuous", "waveform", "target", str(i), str(i)
            )
            for i in range(8)
        }
        registry = {"flags": [], "channels": [asdict(c) for c in channels.values()]}
        self.ds = SimpleNamespace(channels=channels, registry=registry)
        self.periods = self.cfg.period_minutes
        self.query_width = 18
        self.eval_batches = 0
        self.contract = {
            "format": 1,
            "registry": registry,
            "normalizer": {},
            "geometry": asdict(self.cfg),
            "schedule": {"seed": seed, "lengths": self.lengths},
        }

    def window(self, i):
        """Generate the deterministic window shared by the two attention layouts."""
        n = self.lengths[i % 4]
        rng = np.random.Generator(np.random.PCG64(self.cfg.seed + i))
        slots = np.ones((n, 16, 4), dtype="float32")
        slots[:, :, 0] = rng.standard_normal((n, 16), dtype=np.float32)
        slots[:, :, 3] = np.arange(16) / 16
        geom = rng.standard_normal((n, 12), dtype=np.float32)
        cid = np.arange(n, dtype=np.int64) % 8
        query = rng.standard_normal((n // 2, self.query_width), dtype=np.float32)
        return (slots, geom, cid, cid % 4), query


class CapturedTraining(Pretraining):
    """Replay captured inputs through the standard pretraining schedule."""

    def __init__(self, data):
        super().__init__(data)
        self.batches = {}
        self.hashes = {}
        self.physical = {}
        self.modality_counts = {}
        self.lookup_seconds = 0.0

    def datasets(self, _):
        cfg = self.data.cfg
        rank, size = (
            parallel_state.get_data_parallel_rank(),
            parallel_state.get_data_parallel_world_size(),
        )
        schedule = WindowSchedule(
            range(cfg.train_iters * cfg.global_batch_size),
            rank=rank,
            size=size,
            global_batch=cfg.global_batch_size,
            micro_batch=self.micro_batch,
            committed=lambda: get_train_state().consumed_train_samples,
        )
        return schedule, None, None

    def materialize(self, ids):
        """Build device tensors and target alignment for one scheduled batch."""
        device = torch.device("cuda", torch.cuda.current_device())
        contexts, teachers, queries, targets = [], [], [], []
        start = 0
        for i in ids:
            fields, q = self.data.window(i)
            sig = hashlib.sha256()
            for array in (*fields, q):
                sig.update(array.tobytes())
            self.hashes[i] = sig.hexdigest()
            modality = fields[3]
            self.modality_counts[i] = {
                "observations": (np.bincount(modality, minlength=4) * self.data.cfg.slots).tolist(),
                "target_queries": np.bincount(modality[len(q) :], minlength=4).tolist(),
            }
            full = [torch.as_tensor(x, device=device) for x in fields]
            teachers.append(EncodedViewInput(*full))
            half = len(q)
            contexts.append(EncodedViewInput(*(x[:half] for x in full)))
            queries.append(torch.as_tensor(q, device=device))
            targets.append(torch.arange(start + half, start + 2 * half, device=device))
            start += 2 * half
        idx = torch.arange(sum(map(len, queries)), device=device)
        mapping = (idx, torch.cat(targets), idx)
        if self.layout == "dense":
            n = len(queries[0])
            self.physical[ids] = {"online": n, "teacher": 2 * n, "predictor": 2 * n}
            return contexts[0], queries[0], teachers[0], mapping
        ctx = EncodedViewInput.concatenate(contexts, self.layout)
        teacher = EncodedViewInput.concatenate(teachers, self.layout)
        qry = SegmentedTokens(torch.cat(queries), tuple(map(len, queries)), self.layout)

        def capacity(lengths):
            return sum(lengths) if self.layout == "thd" else max(lengths) * len(lengths)

        self.physical[ids] = {
            "online": capacity(ctx.lengths),
            "teacher": capacity(teacher.lengths),
            "predictor": capacity(teacher.lengths),
        }
        return ctx, qry, teacher, mapping

    def forward_step(self, iterator, model):
        fetch = time.perf_counter()
        size = parallel_state.get_data_parallel_world_size()
        batch = self.data.cfg.global_batch_size
        # Give each lane all four lengths, including with constant per-device weak scaling.
        windows = next(iterator)
        windows = windows if isinstance(windows, tuple) else (windows,)
        ids = tuple((i % size) * (batch // size) + (i % batch) // size for i in windows)
        if ids not in self.batches:
            self.batches[ids] = self.materialize(ids)
        ctx, q, t, mapping = self.batches[ids]
        self.lookup_seconds += time.perf_counter() - fetch
        y, teacher = model(ctx, q, t)
        group = parallel_state.get_context_parallel_group()
        if group.size() > 1:
            teacher, mapping = align_context_targets(
                teacher, mapping, len(ctx.channel), len(q), len(t.channel), group
            )

        def loss(output):
            total, count, reports = latent_loss_sum(output, teacher, mapping)
            reports["_samples_seen"] = torch.tensor(len(ids), device=y.device)
            return total, count, reports

        return y, loss


class Measurements(MomentumCallback):
    """Collect update timings, useful work and memory across the participating ranks."""

    def __init__(self, options, recipe):
        self.opts, self.recipe = options, recipe
        self.step = 0
        self.events, self.counts = [], []
        self.branches = {}
        self.branch_memory = {}
        self.peaks = [0, 0]
        self.ema_bytes = {}

    def capture_peak(self):
        """Record and return the maximum allocated and reserved CUDA memory."""
        peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        self.peaks = [max(previous, value) for previous, value in zip(self.peaks, peak)]
        return peak

    def on_train_start(self, context):
        super().on_train_start(context)
        if self.opts.profile_branches:
            (model,) = unwrap_model(context.model)
            online, target = model._ema_state(model.online), model._ema_state(model.target_ema)

            def size(tensor):
                return tensor.numel() * tensor.element_size()

            self.ema_bytes = {
                "persistent_fp32_shadow": sum(
                    size(v) for v in target.values() if v.is_floating_point()
                ),
                "forward_compute_copy": sum(
                    size(v)
                    for n, v in model.online.named_parameters()
                    if v.dtype != target[n].dtype
                ),
                "online_read_per_update": sum(map(size, online.values())),
                "target_read_per_update": sum(
                    size(v) for v in target.values() if v.is_floating_point()
                ),
                "target_write_per_update": sum(map(size, target.values())),
            }
            for name in ("online", "target_ema", "predictor"):
                if getattr(model, name) is None:
                    continue
                pairs = self.branches[name] = []

                memory = self.branch_memory[name] = []

                def begin(_, inputs, pairs=pairs, memory=memory):
                    if self.step < self.opts.warmup:
                        return
                    self.capture_peak()
                    torch.cuda.reset_peak_memory_stats()
                    memory.append([torch.cuda.memory_allocated(), 0, 0])
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    pairs.append([event, None])

                def end(_, inputs, output, pairs=pairs, memory=memory):
                    if self.step < self.opts.warmup:
                        return
                    allocated, reserved = self.capture_peak()
                    memory[-1][1:] = [allocated, reserved]
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    pairs[-1][1] = event

                module = getattr(model, name)
                module.register_forward_pre_hook(begin)
                module.register_forward_hook(end)

    def on_train_step_start(self, context):
        if self.step == self.opts.warmup:
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            self.recipe.lookup_seconds = 0.0
            self.peaks = [0, 0]
            self.start = time.perf_counter()
        if self.step >= self.opts.warmup:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            self.events.append((begin, end))

    def on_train_step_end(self, context):
        if context.skipped_iter:
            raise RuntimeError("benchmark optimizer skipped an update")
        if self.opts.profile_branches:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        super().on_train_step_end(context)
        if self.opts.profile_branches:
            stop.record()
            self.branches.setdefault("ema_update", []).append((start, stop))
        if self.step >= self.opts.warmup:
            self.events[-1][1].record()
            if "latent_mae-count" in context.loss_dict:
                self.counts.append(context.loss_dict["latent_mae-count"].detach().reshape(()))
        self.step += 1

    def on_train_end(self, context):
        torch.cuda.synchronize()
        wall = time.perf_counter() - self.start
        opts, data = self.opts, self.recipe.data
        lengths = [data.lengths[i % 4] for i in range(data.cfg.global_batch_size)]
        support = (
            torch.stack(self.counts).sum()
            if self.counts
            else torch.zeros((), dtype=torch.int64, device="cuda")
        )
        group = parallel_state.get_pipeline_model_parallel_group()
        if group.size() > 1:
            dist.broadcast(support, src=dist.get_global_rank(group, group.size() - 1), group=group)
        targets = int(support)
        if targets != sum(lengths) // 2 * opts.steps:
            raise AssertionError("timed updates did not process the intended eligible rows")
        peak, reserved = self.capture_peak()
        row = {
            "rank": dist.get_rank(),
            "groups": {
                name: dist.get_process_group_ranks(
                    getattr(parallel_state, f"get_{kind}_parallel_group")()
                )
                for name, kind in (
                    ("tp", "tensor_model"),
                    ("pp", "pipeline_model"),
                    ("cp", "context"),
                    ("dp", "data"),
                )
            },
            "seconds": wall,
            "step_ms": [a.elapsed_time(b) for a, b in self.events],
            "peak_allocated": max(self.peaks[0], peak),
            "peak_reserved": max(self.peaks[1], reserved),
            "forward_branch_memory_bytes": {
                name: {
                    "peak_allocated": max((v[1] for v in samples), default=0),
                    "peak_reserved": max((v[2] for v in samples), default=0),
                    "peak_above_entry": max((v[1] - v[0] for v in samples), default=0),
                }
                for name, samples in self.branch_memory.items()
            },
            "ema_tensor_bytes": self.ema_bytes,
            "capture": self.recipe.hashes,
            "counts_by_window_and_modality": self.recipe.modality_counts,
            "eligible_queries": targets,
            "physical_tokens_per_global_update": {
                name: sum(p[name] for p in self.recipe.physical.values())
                for name in ("online", "teacher", "predictor")
            },
            "captured_data_lookup_seconds": self.recipe.lookup_seconds,
            "branch_ms": {
                k: [a.elapsed_time(b) for a, b in pairs] for k, pairs in self.branches.items()
            },
        }
        all_rows = [None] * dist.get_world_size()
        dist.all_gather_object(all_rows, row)
        if dist.get_rank() == 0:
            worst = np.asarray([r["step_ms"] for r in all_rows]).max(axis=0)
            wall = max(r["seconds"] for r in all_rows)
            obs = sum(lengths) * 16 * opts.steps
            report = {
                "profile": opts.profile,
                "layout": opts.layout,
                "warmup": opts.warmup,
                "steps": opts.steps,
                "world_size": len(all_rows),
                "global_batch": len(lengths),
                "lengths": data.lengths,
                "attention_backend": "fused",
                "seed": data.cfg.seed,
                "raw": all_rows,
                "eligible_queries": targets,
                "captured_observations": obs,
                "targets_per_second": targets / wall,
                "observations_per_second": obs / wall,
                "median_step_ms": float(np.median(worst)),
                "p95_step_ms": float(np.percentile(worst, 95)),
                "peak_allocated": max(r["peak_allocated"] for r in all_rows),
            }
            with opts.output.open("x") as stream:
                json.dump(report, stream, sort_keys=True)


def main():
    """Run the selected layout and record per-rank benchmark measurements."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--profile", choices=("high", "low"), required=True)
    parser.add_argument("--layout", choices=("dense", "padded", "thd"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--global-windows", type=int, default=32)
    parser.add_argument("--seed-for-capture", type=int, default=17)
    parser.add_argument("--profile-branches", action="store_true")
    options, rest = parser.parse_known_args()
    if options.steps <= 0 or options.warmup < 0 or options.global_windows % 4:
        raise ValueError("steps must be positive and window count a multiple of four")
    data = CapturedWindows(
        options.profile,
        options.global_windows,
        options.warmup + options.steps,
        options.seed_for_capture,
    )
    recipe = CapturedTraining(data)
    launch(
        recipe,
        data,
        options,
        [
            "--micro-batch-size",
            "1" if options.layout == "dense" else "4",
            "--bf16",
            "--attention-backend",
            "fused",
            "--log-interval",
            "10",
            *rest,
        ],
        callbacks=[Measurements(options, recipe)],
    )


if __name__ == "__main__":
    main()
