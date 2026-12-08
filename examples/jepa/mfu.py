# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Useful model matrix operations for JEPA data-parallel benchmarks."""

import math
from bisect import bisect_right
from collections import Counter


def block_projection_flops(tokens, width, layers, *, gated=False, training=True):
    """Count QKV, output and MLP GEMMs. A multiply-add counts as two FLOPs."""
    inner = 8 * width // 3 if gated else 4 * width
    matrix_elements = 4 * width**2 + (3 if gated else 2) * width * inner
    # One forward product. Live linear layers also compute dX and dW.
    return (6 if training else 2) * tokens * layers * matrix_elements


def shared_projection_flops(batches, profile, roles):
    """Credit retained tokens in complete shared-view groups, once per update."""
    if profile.terms is not None:
        # A custom program can disable branches or select a different gradient path.
        return 0
    tokens = 0
    for batch in batches:
        counts = Counter(view.key.sample for view in batch.views if view.valid)
        tokens += sum(
            len(view.token_ids) for view in batch.views if counts[view.key.sample] == len(roles)
        )
    return block_projection_flops(
        tokens, profile.width, profile.layers, gated=profile.profile == "levjepa_video_v2"
    )


def weather_projection_flops(windows, width, layers, teacher):
    """Count the online, mask-predictor and forward-only teacher transformer blocks."""
    teacher_tokens = {"full_window": 10, "masked_only": 7}[teacher]
    return windows * (
        block_projection_flops(3, width, layers)
        + block_projection_flops(10, width, 1)
        + block_projection_flops(teacher_tokens, width, layers, training=False)
    )


def weather_model_flops(windows, width, layers, teacher, *, patch_length, kernel):
    """Include visible encoder, predictor and forward-only teacher attention and tokenizers."""
    visible, masked = 3, 7
    total = visible + masked
    teacher_rows = {"full_window": total, "masked_only": masked}[teacher]
    positions = patch_length // kernel
    attention = width * (12 * (visible**2 * layers + total**2) + 4 * teacher_rows**2 * layers)
    # Raw patches require a weight gradient only. The trainable tokenizer projection also needs dX.
    convolution = (4 * visible + 2 * teacher_rows) * positions * kernel * width
    tokenizer = (6 * visible + 2 * teacher_rows) * positions * width**2
    predictor_io = 6 * total * width**2
    return weather_projection_flops(windows, width, layers, teacher) + windows * (
        attention + convolution + tokenizer + predictor_io
    )


def _visible_edges(times, readout_time, *, window=None, readout_is_key=True):
    """Count eligible query-key products from coordinates, including the summary query."""
    keys = sorted(times)

    def visible(query):
        count = bisect_right(keys, query)
        if window is not None:
            count -= bisect_right(keys, query - window)
        return count

    edges = sum(count * visible(query) for query, count in Counter(keys).items())
    return edges + visible(readout_time) + int(readout_is_key)


def _view_flops(view, profile, video_window, *, training=True):
    length, width = len(view.token_ids), profile.width
    factor = 6 if training else 2
    v2 = profile.profile == "levjepa_video_v2"
    if profile.modality == "temporal":
        payload = view.payload
        causal = profile.profile != "lejepa_temporal"
        length_with_readout = length + int(causal)
        edges = _visible_edges(payload.ticks, payload.origin) if causal else length**2
        inputs = payload.encoded.slots[0].numel() + payload.encoded.geometry.shape[-1]
        embedding = (4 if training else 2) * length * width * inputs + factor * length * width**2
    else:
        length_with_readout = length + 1
        embedding = (4 if training else 2) * length * width * 3 * profile.patch_size**2
        edges = length_with_readout**2
        if profile.modality == "video":
            side = profile.global_size if view.key.ordinal == 0 else profile.local_size
            patches_per_frame = (side // profile.patch_size) ** 2
            times = [index // patches_per_frame for (index,) in view.token_ids]
            edges = _visible_edges(
                times,
                profile.frames - 1,
                window=video_window if v2 else None,
                readout_is_key=not v2,
            )
    projections = block_projection_flops(
        length_with_readout, width, profile.layers, gated=v2, training=training
    )
    return projections + 2 * factor * edges * width * profile.layers + embedding


def shared_model_flops(batches, evidence, profile, roles, *, video_window=None, heads=None):
    """Count each useful encoder path once, including heads and eligible detached targets."""
    if profile.terms is not None:
        # Custom objectives may have different supervised paths and support requirements.
        return None
    if profile.profile == "levjepa_video_v2" and video_window is None:
        raise ValueError("video v2 requires the encoder's actual attention window")
    flops = 0
    projector = 6 * (profile.width + profile.projection_width) * profile.projection_hidden
    for batch, targets in zip(batches, evidence, strict=True):
        valid = Counter(view.key.sample for view in batch.views if view.valid)
        supervised = set()
        for query, (raw, target) in targets.items():
            if query.coordinate != (0,):
                continue
            if raw is not None and raw.element_validity().any():
                supervised.add(query.sample)
                flops += 6 * heads["power_5m"].projection.weight.numel()
            if target is not None:
                supervised.add(query.sample)
                flops += 6 * heads["state_5m"].projection.weight.numel()
                flops += _view_flops(target, profile, video_window, training=False)
        for view in batch.views:
            if not view.valid:
                continue
            complete = valid[view.key.sample] == len(roles)
            if complete:
                flops += projector
            if complete or (view.key.ordinal == 0 and view.key.sample in supervised):
                flops += _view_flops(view, profile, video_window)
    return flops


def measured_mfu(report, device, dense_bf16_tflops, *, field):
    """Divide total useful FLOPs by the dense BF16 capacity over the measured wall time."""
    if report["device"] != device or report["identity"]["profile"]["precision"] != "bf16":
        raise ValueError("MFU requires a matching device and a BF16 recipe")
    if not math.isfinite(dense_bf16_tflops) or dense_bf16_tflops <= 0:
        raise ValueError("dense BF16 peak TFLOP/s per GPU must be finite and positive")
    if type(report["devices"]) is not int or report["devices"] < 1:
        raise ValueError("MFU requires a positive data-parallel device count")
    rank_devices = report.get("rank_devices", [])
    uuids = {
        uuid for name, uuid in rank_devices if name == device and isinstance(uuid, str) and uuid
    }
    if len(rank_devices) != report["devices"] or len(uuids) != report["devices"]:
        raise ValueError("MFU requires distinct physical GPU identities for every data rank")
    steps = report["steps"]
    if report["collective_diagnostic"] or report["warmup"] < 20 or len(steps) < 100:
        raise ValueError("MFU requires a complete unprofiled timing run")
    if any(
        not math.isfinite(step["seconds"])
        or step["seconds"] <= 0
        or type(step.get(field)) is not int
        or step[field] < 0
        for step in steps
    ):
        raise ValueError(f"missing or invalid per-update {field} or rank-max time")
    work = sum(step[field] for step in steps)
    if work == 0:
        raise ValueError("no supported useful projection work was measured")
    capacity = sum(step["seconds"] for step in steps) * report["devices"] * dense_bf16_tflops * 1e12
    return work / capacity


def projection_mfu(report, device, dense_bf16_tflops):
    """Read the transformer projection lower bound from current or archived receipts."""
    return measured_mfu(report, device, dense_bf16_tflops, field="block_projection_flops")
