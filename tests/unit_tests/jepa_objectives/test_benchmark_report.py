# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check MFU evidence, matched hardware and overlapping kernel intervals."""

import json
from types import SimpleNamespace

import pytest

from examples.jepa.benchmark_report import collective_activity, compare_pairs
from examples.jepa.mfu import (
    block_projection_flops,
    shared_projection_flops,
    weather_projection_flops,
)


def test_block_and_teacher_work():
    # Enumerate the shapes of fused QKV, output and the two dense MLP matrices.
    dense = 4 * 12 + 4 * 4 + 4 * 16 + 16 * 4
    gated = 4 * 12 + 4 * 4 + 2 * (4 * 10) + 10 * 4
    assert block_projection_flops(5, 4, 2) == 5 * 2 * 6 * dense
    assert block_projection_flops(5, 4, 2, gated=True) == 5 * 2 * 6 * gated
    assert (
        weather_projection_flops(2, 4, 2, "full_window")
        == 2 * (6 * (3 * 2 + 10) + 2 * 10 * 2) * dense
    )
    assert (
        weather_projection_flops(1, 4, 2, "full_window")
        - weather_projection_flops(1, 4, 2, "masked_only")
        == 2 * 3 * 2 * dense
    )


def test_shared_flops_exclude_incomplete_groups_and_custom_terms():
    def view(sample, n):
        return SimpleNamespace(key=SimpleNamespace(sample=sample), valid=n > 0, token_ids=range(n))

    batch = SimpleNamespace(views=[view("a", 2), view("a", 3), view("b", 7), view("b", 0)])
    profile = SimpleNamespace(profile="levjepa_video_v2", terms=None, width=4, layers=2)
    assert shared_projection_flops([batch], profile, ("global", "local")) == block_projection_flops(
        5, 4, 2, gated=True
    )
    profile.terms = ["forecast"]
    assert shared_projection_flops([batch], profile, ("global", "local")) == 0


def test_timing_gate_rejects_one_pair_at_twenty_percent(tmp_path):
    paths = [tmp_path / str(index) for index in range(6)]
    for index, path in enumerate(paths):
        row = dict(
            windows=1,
            kept_tokens=1,
            target_elements=1,
            work_digest="x",
            block_projection_flops=400_000_000_000,
            allocated_bytes=32,
            reserved_bytes=32,
            preflight_seconds=0,
            seconds=2 if index % 2 == 0 else 0.8,
        )
        report = dict(
            steps=[row] * 100,
            devices=2,
            device="fixture",
            rank_devices=[("fixture", "GPU-a"), ("fixture", "GPU-b")],
            identity={"profile": {"precision": "bf16"}},
            warmup=20,
            collective_diagnostic=False,
        )
        path.write_text(json.dumps(report))
    peak = dict(device="fixture", dense_bf16_tflops=1.0, peak_source="fixture")
    result = compare_pairs(paths, **peak)
    assert result["mfu_threshold_met"] and result["performance_threshold_met"]
    assert result["pairs"][0]["candidate"]["projection_mfu_lower_bound"] == pytest.approx(0.25)
    for step in report["steps"]:
        step["seconds"] = 1.0
    paths[-1].write_text(json.dumps(report))
    assert not compare_pairs(paths, **peak)["mfu_threshold_met"]
    with pytest.raises(ValueError, match="distinct"):
        compare_pairs(paths[:2] * 3, **peak)
    report["device"] = "different"
    paths[-1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="differs in device"):
        compare_pairs(paths, **peak)


def test_kernel_active_time_excludes_double_counting_overlap():
    def kernel(name, start, duration):
        return {"cat": "kernel", "ph": "X", "ts": start, "dur": duration, "name": name}

    activity = collective_activity(
        [kernel("gemm", 1, 5), kernel("nccl", 4, 4), kernel("gemm", 9, 2)]
    )
    assert activity["kernel_active_us"] == 9
    assert activity["nccl_without_other_kernel_us"] == 2
    assert activity["kernels_by_device_time"][0] == {"name": "gemm", "calls": 2, "sum_us": 7}
