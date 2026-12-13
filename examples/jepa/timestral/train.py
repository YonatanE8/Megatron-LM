# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Window-parallel LeVJEPA representation training on a numeric [time, channel] NPY."""

import argparse
import copy
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .model import Architecture, TrainingModel, objective, patch_features, view_indices
from .optim import optimizers
from .parallel import GradientReducer, initialize


def flops_per_update(c, batch, channels, counts):
    # A conservative numerator: omit the entire last layer, stem, projector,
    # attention score products, nonlinearities, optimizer, EMA, and loss.
    # Count each active hidden linear weight for every actual retained token.
    layers = c.layers - 1
    weights = layers * (5 * c.width**2 + 3 * c.width * c.hidden) + (layers // 4) * 5 * c.width**2
    return 6 * weights * batch * channels * sum(views * (n + 1) for views, n in counts)


def train(a, c=Architecture()):
    from .head_groups import GROUPS

    device, group = initialize(torch.device(a.device))
    world = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    global_batch = a.batch * world
    owned = slice(rank * a.batch, (rank + 1) * a.batch)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.precision]
    if min(a.batch, a.patches, a.steps, a.directions) < 1 or a.batch < 2 or not 0 < a.keep <= 1:
        raise ValueError("require batch >= 2, positive dimensions and keep in (0,1]")
    if a.patches > 1024 or not 0 <= a.warmup < a.steps:
        raise ValueError("at most 1024 patches and at least one measured update are required")
    if a.short_views and (
        not a.packed or a.precision not in ("bf16", "fp16") or device.type != "cuda"
    ):
        raise ValueError("short-view kernels require packed CUDA BF16 or FP16 training")
    if (a.bf16_fp16_residual or a.bf16_patch_residual) and not a.fused_bf16:
        raise ValueError("the BF16 residual options require --fused-bf16")
    scale_gradients = dtype == torch.float16 or a.bf16_fp16_residual
    fused = a.hopper_fp16 or a.fused_bf16
    if a.fused_bf16 and (
        a.precision != "bf16"
        or not (a.short_views and a.compile)
        or a.channels != 4
        or torch.cuda.get_device_capability(device) not in ((9, 0), (10, 3))
    ):
        raise ValueError("--fused-bf16 requires compiled packed four-channel BF16 on H100 or GB300")
    if a.hopper_fp16 and (
        a.precision != "fp16"
        or not (a.short_views and a.compile)
        or a.channels != 4
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise ValueError(
            "--hopper-fp16 requires compiled packed short views on Hopper and four FP16 input channels"
        )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    data = np.load(a.data, mmap_mode="r", allow_pickle=False)
    if data.ndim != 2 or data.dtype != np.float32 or not 1 <= a.channels <= data.shape[1]:
        raise ValueError("expected float32 [time,channel] and a valid channel count")
    length = a.patches * c.patch
    if len(data) < length:
        raise ValueError("series is shorter than the sampling window")
    with a.data.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    # The bounded benchmark stages the continuous training series once.
    series = torch.tensor(np.array(data[:, : a.channels], copy=True), device=device)
    state = (
        torch.load(a.resume, map_location="cpu", weights_only=True, mmap=True) if a.resume else None
    )
    # Preserve the kernel selected by old checkpoints. New small batches use
    # the stock eager reference after the short-view gradient comparison.
    if state is None:
        ordinary_short = a.batch >= 32
    else:
        ordinary_short = a.batch >= 16 and not state.get("small_bf16_eager", False)
    short_views = a.short_views and (fused or a.precision != "bf16" or ordinary_short)
    small_bf16_eager = (
        bool(state.get("small_bf16_eager", False))
        if state is not None
        else a.precision == "bf16" and a.short_views and not short_views
    )
    compiled = a.compile and not small_bf16_eager
    readout = a.readout
    if readout is None:
        readout = state["recipe"].get("readout", "legacy") if state is not None else "fp32"
    if a.short_views and readout == "legacy":
        raise ValueError("legacy checkpoint arithmetic requires the stock PyTorch attention path")
    model = TrainingModel(c, readout=readout).to(device)
    model.window_group = group
    model.encoder.bf16_fp16_residual = a.bf16_fp16_residual
    model.encoder.blocks[0].bf16_patch_residual = a.bf16_patch_residual
    ema = copy.deepcopy(model.encoder).requires_grad_(False).eval()
    muon, adam = optimizers(model, 4e-4, dtype, fused_bf16=a.fused_bf16)
    identity = dict(
        arch=asdict(c),
        data_sha256=source_hash,
        seed=a.seed,
        batch=global_batch,
        channels=a.channels,
        patches=a.patches,
        keep=a.keep,
        directions=a.directions,
        precision=a.precision,
        schedule=a.schedule,
    )
    if readout != "legacy":
        identity["readout"] = readout
    if device.type == "cuda" and dtype == torch.bfloat16:
        # A BF16 partial reduction can corrupt long matrix products in compiled
        # backward at particular batch sizes. Keep partial sums in FP32 for new
        # training and retain the arithmetic of existing checkpoints on resume.
        reduction = state["recipe"].get("bf16_reduction", "legacy") if state is not None else "fp32"
        if reduction not in {"legacy", "fp32"}:
            raise ValueError(f"unsupported BF16 reduction policy: {reduction}")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduction == "legacy"
        if reduction != "legacy":
            identity["bf16_reduction"] = reduction
    if a.phase_timings and device.type != "cuda":
        raise ValueError("phase timings require CUDA events")
    if a.peak_tflops is not None and (device.type != "cuda" or a.peak_tflops <= 0):
        raise ValueError("MFU requires CUDA and the positive dense peak for this precision")
    start = 0
    scaling = {"scale": 256.0, "growth": 0}
    overflow_retries = 0
    saved_optimizers = None
    if state is not None:
        if state.get("mlp_weight_overlap", 0) != int(
            os.environ.get("TIMESTRAL_WEIGHT_OVERLAP", "0")
        ):
            raise ValueError("resume with the saved weight-gradient schedule")
        if state.get("time_projection_head_groups", 1) != GROUPS:
            raise ValueError("resume with the saved time-projection head layout")
        if state.get("data_parallel_size", 1) != world:
            raise ValueError("resume the checkpoint with its saved data-parallel size")
        if (
            state.get("bf16_fp16_residual", False) != a.bf16_fp16_residual
            or state.get("bf16_patch_residual", False) != a.bf16_patch_residual
        ):
            raise ValueError("resume using the saved BF16 residual precision")
        if state.get("fused_bf16", False) != a.fused_bf16:
            raise ValueError("resume using the checkpoint's BF16 execution setting")
        if state.get("hopper_fp16", False) != a.hopper_fp16:
            raise ValueError("resume using the checkpoint's Hopper execution setting")
        if state["recipe"] != identity:
            raise ValueError("checkpoint recipe differs from requested training settings")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        # Match the fresh trainer's allocation order. The first backward needs
        # its full activation workspace before Muon materializes momentum.
        saved_optimizers = state["muon"], state["adam"]
        start = state["step"]
        if scale_gradients:
            scaling = state["loss_scaling"]
        del state
    if start + a.steps > a.schedule:
        raise ValueError("requested steps exceed the WSD schedule")
    overlap_depth = int(os.environ.get("TIMESTRAL_WEIGHT_OVERLAP", "0"))
    if overlap_depth:
        if not a.fused_bf16 or world != 1:
            raise ValueError("weight overlap is an experimental single-GPU fused BF16 path")
        from . import weight_overlap

        weight_overlap.configure(model, overlap_depth)
    encoder = model.encoder
    encoder.recompute_blocks = a.reference_recompute
    if a.reference_recompute and a.short_views:
        raise ValueError("reference recomputation requires the stock attention implementation")
    if compiled:
        for block in encoder.blocks:
            block.compile(dynamic=False)
    reducer = GradientReducer(model.parameters(), group) if group is not None else None
    loss_fn = torch.compile(objective, dynamic=False) if compiled else objective
    offsets = torch.arange(length, device=device)
    online, averaged = list(encoder.parameters()), list(ema.parameters())

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    events = []

    def mark(name):
        if a.phase_timings and i >= a.warmup:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append((name, event))

    staging_seconds = None
    if fused:
        from .retained_data import retained_patch_features, rolling_patch_statistics

        sync()
        stage_start = time.perf_counter()
        statistics = rolling_patch_statistics(series, c.patch)
        sample_views = torch.compile(retained_patch_features, dynamic=False)
        sync()
        staging_seconds = time.perf_counter() - stage_start
    i = 0
    began = None
    measurement_start_ns = None
    while i < a.steps:
        if i == a.warmup and began is None:
            sync()
            if group is not None:
                dist.barrier(group)
            if a.phase_timings:
                measurement_start_ns = time.time_ns()
            began = time.perf_counter()
        mark("begin")
        step = start + i
        torch.manual_seed(a.seed + step + 1)
        origins = torch.randint(len(series) - length + 1, (global_batch,), device=device)
        indices = view_indices(global_batch, a.patches, device, a.keep)
        if group is not None:
            origins = origins[owned]
            indices = tuple(index[owned] for index in indices)
        if fused:
            selected = sample_views(series, statistics, origins, indices, c.patch, a.patches)
        else:
            raw = series[origins[:, None] + offsets].transpose(1, 2)
            frames = patch_features(raw, c.patch)
        mark("window_and_views")
        if scale_gradients:
            # A rejected gradient must not advance BatchNorm or either optimizer.
            buffers = list(model.projector.buffers())
            previous_buffers = [buffer.clone() for buffer in buffers]
        with torch.autocast(
            device.type,
            dtype=dtype if dtype != torch.float32 else torch.bfloat16,
            enabled=dtype != torch.float32,
        ):
            if fused:
                z = model(None, indices, selected_views=selected)
            else:
                z = model(frames, indices, packed=a.packed, short_views=short_views)
        mark("encoder_and_projector")
        directions = torch.randn(c.projection, a.directions, device=device)
        loss, msr, reg = loss_fn(z, directions)
        mark("objective")
        if scale_gradients:
            (loss * scaling["scale"]).backward()
        else:
            loss.backward()
        if overlap_depth:
            weight_overlap.finish()
        mark("backward")
        if reducer is not None:
            reducer.average()
            mark("gradient_synchronization")
        if scale_gradients:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads, foreach=True) / scaling["scale"]
            if not torch.isfinite(norm).item():
                if not torch.isfinite(loss).item() or scaling["scale"] <= 2**-16:
                    raise FloatingPointError(
                        "nonfinite objective or persistent gradient overflow with FP16 storage"
                    )
                model.zero_grad(set_to_none=True)
                for buffer, previous in zip(buffers, previous_buffers):
                    buffer.copy_(previous)
                scaling = {"scale": scaling["scale"] / 2, "growth": 0}
                overflow_retries += 1
                continue
            # Combine unscaling and global norm clipping in a single multi-tensor pass.
            torch._foreach_mul_(grads, (1.0 / (norm + 1e-6)).clamp(max=1.0) / scaling["scale"])
        else:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite training objective")
        mark("clip_and_finite_checks")
        if saved_optimizers is not None:
            muon.load_state_dict(saved_optimizers[0])
            adam.load_state_dict(saved_optimizers[1])
            saved_optimizers = None
        ramp = max(1, a.schedule // 6)
        lr = 4e-4 * min(0.25 + 0.75 * step / ramp, 1.0, (a.schedule - step) / ramp)
        for name, opt in (("muon", muon), ("adamw", adam)):
            for param_group in opt.param_groups:
                param_group["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            mark(name)
        with torch.no_grad():
            torch._foreach_lerp_(averaged, online, 0.01)
        mark("ema")
        if scale_gradients:
            scaling["growth"] += 1
            if scaling["growth"] == 2000:
                scaling = {"scale": min(65536.0, scaling["scale"] * 2), "growth": 0}
        i += 1
    sync()
    seconds = time.perf_counter() - began
    measurement_end_ns = time.time_ns() if a.phase_timings else None
    if group is not None:
        elapsed = torch.tensor(seconds, dtype=torch.float64, device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
        seconds = elapsed.item()
    measured = a.steps - a.warmup
    counts = [(idx.shape[1], idx.shape[2]) for idx in indices]
    work = flops_per_update(c, global_batch, a.channels, counts)
    result = dict(
        **identity,
        data_parallel_size=world,
        windows_per_rank=a.batch,
        time_projection_head_groups=GROUPS,
        mlp_weight_overlap=overlap_depth,
        device=str(device),
        torch=str(torch.__version__),
        model_parameters=sum(p.numel() for p in model.parameters()),
        compiled=compiled,
        compile_requested=a.compile,
        small_bf16_eager=small_bf16_eager,
        hopper_fp16=a.hopper_fp16,
        fused_bf16=a.fused_bf16,
        bf16_fp16_residual=a.bf16_fp16_residual,
        bf16_patch_residual=a.bf16_patch_residual,
        patch_statistics_staging_seconds=staging_seconds,
        packed=a.packed,
        short_views=short_views,
        short_views_requested=a.short_views,
        reference_recompute=a.reference_recompute,
        steps=a.steps,
        step=start + a.steps,
        warmup=a.warmup,
        timed_updates=measured,
        seconds=seconds,
        seconds_per_update=seconds / measured,
        counts=counts,
        useful_flops_per_update=work,
        achieved_tflops=work * measured / seconds / 1e12,
        loss=loss.item(),
        msr=msr.item(),
        sigreg=reg.item(),
        grad_norm=norm.item(),
    )
    if device.type == "cuda":
        result.update(
            gpu=torch.cuda.get_device_name(device),
            peak_allocated=torch.cuda.max_memory_allocated(device),
        )
    if scale_gradients:
        result.update(loss_scale=scaling["scale"], overflow_retries=overflow_retries)
    if events:
        result["measured_interval_unix_ns"] = [measurement_start_ns, measurement_end_ns]
        totals = {}
        for (_, previous), (name, event) in zip(events, events[1:]):
            if name != "begin":
                totals[name] = totals.get(name, 0.0) + previous.elapsed_time(event)
        result["instrumented_phase_ms_per_update"] = {k: v / measured for k, v in totals.items()}
    if a.peak_tflops:
        result.update(
            peak_per_device_tflops=a.peak_tflops,
            peak_tflops=a.peak_tflops * world,
            mfu_pct=100 * result["achieved_tflops"] / (a.peak_tflops * world),
        )
    if a.save and rank == 0:
        state = dict(
            recipe=identity,
            step=start + a.steps,
            model=model.state_dict(),
            ema=ema.state_dict(),
            muon=muon.state_dict(),
            adam=adam.state_dict(),
        )
        if overlap_depth:
            state["mlp_weight_overlap"] = overlap_depth
        if GROUPS != 1:
            state["time_projection_head_groups"] = GROUPS
        if world > 1:
            state["data_parallel_size"] = world
        if small_bf16_eager:
            state["small_bf16_eager"] = True
        if a.bf16_patch_residual:
            state["bf16_patch_residual"] = True
        if a.bf16_fp16_residual:
            state["bf16_fp16_residual"] = True
        if a.fused_bf16:
            state["fused_bf16"] = True
        if a.hopper_fp16:
            state["hopper_fp16"] = True
        if scale_gradients:
            state["loss_scaling"] = scaling
        temp = a.save.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(a.save)
    if rank == 0:
        print(json.dumps(result), flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--patches", type=int, default=1024)
    p.add_argument("--keep", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--schedule", type=int, default=120)
    p.add_argument("--directions", type=int, default=1024)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--fused-bf16", action="store_true", help="use fused four-channel BF16 with FP32 residuals"
    )
    p.add_argument(
        "--hopper-fp16", action="store_true", help="use the fused four-variate Hopper training path"
    )
    p.add_argument(
        "--reference-recompute",
        action="store_true",
        help="recompute stock encoder blocks during backward to fit a matched reference batch",
    )
    p.add_argument(
        "--readout",
        choices=("fp32", "legacy"),
        help="default to the FP32 projector for new runs and the saved recipe when resuming",
    )
    p.add_argument(
        "--short-views",
        action="store_true",
        help="use fused short-view attention on CUDA BF16 or FP16",
    )
    p.add_argument(
        "--packed", action="store_true", help="combine all seven views in shared projection GEMMs"
    )
    p.add_argument(
        "--phase-timings", action="store_true", help="instrument measured steps with CUDA events"
    )
    p.add_argument("--save", type=Path)
    p.add_argument("--resume", type=Path)
    residual = p.add_mutually_exclusive_group()
    residual.add_argument(
        "--bf16-patch-residual",
        action="store_true",
        help="use BF16 patch residuals and FP32 CLS residuals",
    )
    residual.add_argument(
        "--bf16-fp16-residual",
        action="store_true",
        help="use BF16 matrix products with an FP16 residual stream and dynamic loss scaling",
    )
    p.add_argument("--peak-tflops", type=float)
    return p


if __name__ == "__main__":
    try:
        train(parser().parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
