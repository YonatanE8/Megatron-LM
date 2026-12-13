# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Single-device LeVJEPA representation training on a numeric [time, channel] NPY."""

import argparse
import copy
import hashlib
import json
import time
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .model import Architecture, TrainingModel, objective, patch_features, view_indices
from .optim import optimizers


def flops_per_update(c, batch, channels, counts):
    # A conservative numerator: omit the entire last layer, stem, projector,
    # attention score products, nonlinearities, optimizer, EMA, and loss.
    # Count each active hidden linear weight for every actual retained token.
    layers = c.layers - 1
    weights = layers * (5 * c.width**2 + 3 * c.width * c.hidden) + (layers // 4) * 5 * c.width**2
    return 6 * weights * batch * channels * sum(views * (n + 1) for views, n in counts)


def train(a, c=Architecture()):
    device = torch.device(a.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.precision]
    if min(a.batch, a.patches, a.steps, a.directions) < 1 or a.batch < 2 or not 0 < a.keep <= 1:
        raise ValueError("require batch >= 2, positive dimensions and keep in (0,1]")
    if a.patches > 1024 or not 0 <= a.warmup < a.steps:
        raise ValueError("at most 1024 patches and at least one measured update are required")
    if a.short_views and (
        not a.packed or a.precision not in ("bf16", "fp16") or device.type != "cuda"
    ):
        raise ValueError("short-view kernels require packed CUDA BF16 or FP16 training")
    if a.hopper_fp16 and (
        a.precision not in ("fp16","bf16")
        or not (a.short_views and a.compile)
        or a.channels != 4
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise ValueError(
            "--hopper-fp16 requires compiled packed short views on Hopper and four FP16 input channels"
        )
    # At small BF16 batches the fused trajectory exceeds the per-tensor tolerance.
    short_views = a.short_views and (a.precision != "bf16" or a.batch >= 16)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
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
    readout = a.readout
    if readout is None:
        readout = state["recipe"].get("readout", "legacy") if state is not None else "fp32"
    if a.short_views and readout == "legacy":
        raise ValueError("legacy checkpoint arithmetic requires the stock PyTorch attention path")
    model = TrainingModel(c, readout=readout).to(device)
    ema = copy.deepcopy(model.encoder).requires_grad_(False).eval()
    muon, adam = optimizers(model, 4e-4, dtype)
    identity = dict(
        arch=asdict(c),
        data_sha256=source_hash,
        seed=a.seed,
        batch=a.batch,
        channels=a.channels,
        patches=a.patches,
        keep=a.keep,
        directions=a.directions,
        precision=a.precision,
        schedule=a.schedule,
    )
    if readout != "legacy":
        identity["readout"] = readout
    if a.phase_timings and device.type != "cuda":
        raise ValueError("phase timings require CUDA events")
    if a.peak_tflops is not None and (device.type != "cuda" or a.peak_tflops <= 0):
        raise ValueError("MFU requires CUDA and the positive dense peak for this precision")
    start = 0
    scaling = {"scale": 256.0, "growth": 0}
    overflow_retries = 0
    if state is not None:
        if state.get("hopper_fp16", False) != a.hopper_fp16:
            raise ValueError("resume using the checkpoint's Hopper execution setting")
        if state["recipe"] != identity:
            raise ValueError("checkpoint recipe differs from requested training settings")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        muon.load_state_dict(state["muon"])
        adam.load_state_dict(state["adam"])
        start = state["step"]
        if dtype == torch.float16:
            scaling = state["loss_scaling"]
        del state
    if start + a.steps > a.schedule:
        raise ValueError("requested steps exceed the WSD schedule")
    encoder = model.encoder
    encoder.recompute_blocks = a.reference_recompute
    if a.reference_recompute and a.short_views:
        raise ValueError("reference recomputation requires the stock attention implementation")
    if a.compile:
        for block in encoder.blocks:
            block.compile(dynamic=False)
    loss_fn = torch.compile(objective, dynamic=False) if a.compile else objective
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
    if a.hopper_fp16:
        from .retained_data import retained_patch_features, rolling_patch_statistics
        from .short_views import encode_views

        sync()
        stage_start = time.perf_counter()
        statistics = rolling_patch_statistics(series, c.patch)
        sample_views = torch.compile(retained_patch_features, dynamic=False)
        sync()
        staging_seconds = time.perf_counter() - stage_start
    i = 0
    began = None
    while i < a.steps:
        if i == a.warmup and began is None:
            sync()
            began = time.perf_counter()
        mark("begin")
        step = start + i
        torch.manual_seed(a.seed + step + 1)
        origins = torch.randint(len(series) - length + 1, (a.batch,), device=device)
        indices = view_indices(a.batch, a.patches, device, a.keep)
        if a.hopper_fp16:
            selected = sample_views(series, statistics, origins, indices, c.patch, a.patches)
        else:
            raw = series[origins[:, None] + offsets].transpose(1, 2)
            frames = patch_features(raw, c.patch)
        if os.environ.get("PURE_CARRY")=="saved" and os.environ.get("SAVED_NORM")=="ratio":
            scales=[p for name,p in model.encoder.named_parameters() if name.endswith("norm.weight")]
            if torch.cat(scales).abs().amin().item()<1e-4:raise ArithmeticError("unsafe inverse normalization scale")
        mark("window_and_views")
        if dtype == torch.float16:
            # A rejected gradient must not advance BatchNorm or either optimizer.
            buffers = list(model.projector.buffers())
            previous_buffers = [buffer.clone() for buffer in buffers]
        with torch.autocast(
            device.type,
            dtype=dtype if dtype != torch.float32 else torch.bfloat16,
            enabled=dtype != torch.float32,
        ):
            if a.hopper_fp16:
                z = encode_views(model, None, indices, selected_views=selected)
            else:
                z = model(frames, indices, packed=a.packed, short_views=short_views)
        mark("encoder_and_projector")
        directions = torch.randn(c.projection, a.directions, device=device)
        loss, msr, reg = loss_fn(z, directions)
        mark("objective")
        if dtype == torch.float16:
            (loss * scaling["scale"]).backward()
        else:
            factor=float(os.environ.get("BF16_SCALE","1"))
            (loss*factor).backward()
            if factor!=1.:
                torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None],1./factor)
        mark("backward")
        if dtype == torch.float16:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads, foreach=True) / scaling["scale"]
            if not torch.isfinite(norm).item():
                if not torch.isfinite(loss).item() or scaling["scale"] <= 2**-16:
                    raise FloatingPointError(
                        "nonfinite FP16 objective or persistent gradient overflow"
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
        ramp = max(1, a.schedule // 6)
        lr = 4e-4 * min(0.25 + 0.75 * step / ramp, 1.0, (a.schedule - step) / ramp)
        for name, opt in (("muon", muon), ("adamw", adam)):
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            mark(name)
        with torch.no_grad():
            torch._foreach_lerp_(averaged, online, 0.01)
        mark("ema")
        if dtype == torch.float16:
            scaling["growth"] += 1
            if scaling["growth"] == 2000:
                scaling = {"scale": min(65536.0, scaling["scale"] * 2), "growth": 0}
        i += 1
    sync()
    seconds = time.perf_counter() - began
    measured = a.steps - a.warmup
    counts = [(idx.shape[1], idx.shape[2]) for idx in indices]
    work = flops_per_update(c, a.batch, a.channels, counts)
    result = dict(
        **identity,
        device=str(device),
        torch=str(torch.__version__),
        model_parameters=sum(p.numel() for p in model.parameters()),
        compiled=a.compile,
        hopper_fp16=a.hopper_fp16,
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
    if dtype == torch.float16:
        result.update(loss_scale=scaling["scale"], overflow_retries=overflow_retries)
    if events:
        totals = {}
        for (_, previous), (name, event) in zip(events, events[1:]):
            if name != "begin":
                totals[name] = totals.get(name, 0.0) + previous.elapsed_time(event)
        result["instrumented_phase_ms_per_update"] = {k: v / measured for k, v in totals.items()}
    if a.peak_tflops:
        result.update(
            peak_tflops=a.peak_tflops, mfu_pct=100 * result["achieved_tflops"] / a.peak_tflops
        )
    if a.save:
        state = dict(
            recipe=identity,
            step=start + a.steps,
            model=model.state_dict(),
            ema=ema.state_dict(),
            muon=muon.state_dict(),
            adam=adam.state_dict(),
        )
        if a.hopper_fp16:
            state["hopper_fp16"] = True
        if dtype == torch.float16:
            state["loss_scaling"] = scaling
        temp = a.save.with_suffix(".partial")
        torch.save(state, temp)
        temp.replace(a.save)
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
    p.add_argument("--peak-tflops", type=float)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
