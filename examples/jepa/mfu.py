# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Useful transformer projection FLOPs for JEPA data-parallel benchmarks."""

import math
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


def projection_mfu(report, device, dense_bf16_tflops):
    """Compute a conservative BF16-peak MFU from total useful work and wall time."""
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
        or type(step.get("block_projection_flops")) is not int
        or step["block_projection_flops"] < 0
        for step in steps
    ):
        raise ValueError("missing or invalid per-update projection FLOPs or rank-max time")
    work = sum(step["block_projection_flops"] for step in steps)
    if work == 0:
        raise ValueError("no supported useful projection work was measured")
    capacity = sum(step["seconds"] for step in steps) * report["devices"] * dense_bf16_tflops * 1e12
    return work / capacity
