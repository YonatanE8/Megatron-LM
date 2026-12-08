# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check MFU evidence, matched hardware and overlapping kernel intervals."""

import json
import os
import subprocess
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from examples.jepa.benchmark_report import collective_activity, compare_pairs
from examples.jepa.mfu import (
    block_projection_flops,
    shared_model_flops,
    shared_projection_flops,
    weather_model_flops,
    weather_projection_flops,
)


@pytest.mark.parametrize("workflow", ["benchmark_only", "benchmark_full", "weather_scaling"])
def test_benchmark_requires_peak_before_preparing_inputs(workflow, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("MEGATRON_JEPA_DEVICE", "fixture")
    monkeypatch.delenv("MEGATRON_JEPA_DENSE_BF16_TFLOPS", raising=False)
    output = tmp_path / "benchmark"
    result = subprocess.run(
        [
            "bash",
            "tests/functional_tests/test_cases/jepa_objectives/workflow.sh",
            workflow,
            str(tmp_path),
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "MEGATRON_JEPA_DENSE_BF16_TFLOPS" in result.stderr
    assert not (output / "input").exists()


@pytest.mark.parametrize("override", [False, True])
def test_image_benchmark_selects_readout_prepass(tmp_path, monkeypatch, override):
    launcher = tmp_path / "python"
    launcher.write_text(
        '#!/bin/sh\nwhile [ "$#" -gt 1 ]; do\n'
        '  if [ "$1" = "--run-config" ]; then echo "$2"; break; fi\n'
        '  shift\ndone\n'
    )
    launcher.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("MEGATRON_JEPA_PROFILE", "lejepa_image")
    monkeypatch.delenv("MEGATRON_JEPA_BENCHMARK_CONTROL", raising=False)
    monkeypatch.delenv("MEGATRON_JEPA_BENCHMARK_CANDIDATE", raising=False)
    stem = "examples/jepa/configs/lejepa_image_bf16"
    candidate = f"{stem}_prepass_candidate.yaml"
    if override:
        candidate = f"{stem}_candidate.yaml"
        monkeypatch.setenv("MEGATRON_JEPA_BENCHMARK_CANDIDATE", candidate)
    run = subprocess.run(
        [
            "bash",
            "tests/functional_tests/test_cases/jepa_objectives/workflow.sh",
            "benchmark_collectives",
            str(tmp_path),
            str(tmp_path / "output"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert run.stdout.splitlines() == [f"{stem}_control.yaml", candidate]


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


@pytest.mark.parametrize(
    "family", ["lejepa_image", "levjepa_video_v1", "levjepa_video_v16", "levjepa_video_v2"]
)
def test_media_model_flops_use_only_visible_edges(family):
    profile = SimpleNamespace(
        terms=None,
        width=12,
        layers=2,
        projection_width=4,
        projection_hidden=8,
        modality="image" if family == "lejepa_image" else "video",
        profile=family,
        global_size=4,
        local_size=4,
        patch_size=2,
        frames=5,
    )
    # Two tokens in frame 0, one in frame 1 and one in frame 4.
    view = SimpleNamespace(
        key=SimpleNamespace(sample=0, ordinal=0),
        valid=True,
        token_ids=(
            ((0, 0), (0, 1), (1, 0), (1, 1))
            if profile.modality == "image"
            else ((0,), (1,), (4,), (16,))
        ),
    )
    batch = SimpleNamespace(views=[view])
    # Full image attention admits 25 edges. V1 has five CLS edges and 2*2+3+4 patch edges.
    # V2 with a two-frame window has 2*2+3+1 patch edges and one last-frame readout edge.
    edges = 25 if profile.modality == "image" else (9 if family.endswith("_v2") else 16)
    projections = block_projection_flops(5, 12, 2, gated=family.endswith("_v2"))
    embedding = 4 * 4 * 12 * (3 * 2**2)
    projector = 6 * (12 + 4) * 8
    assert (
        shared_model_flops([batch], [{}], profile, ("global",), video_window=2)
        == projections + 12 * edges * 12 * 2 + embedding + projector
    )


def test_weather_full_model_work_matches_native_reference():
    assert weather_model_flops(8, 128, 1, "full_window", patch_length=32, kernel=3) == 214_544_384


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

    for path in paths:
        data = json.loads(path.read_text())
        data["device"] = "fixture"
        for row in data["steps"]:
            row["model_flops"] = 500_000_000_000
        path.write_text(json.dumps(data))
    result = compare_pairs(paths, **peak)
    assert result["mfu_threshold_met"] and result["mfu_basis"] == "model_mfu"
    assert result["pairs"][-1]["candidate"]["model_mfu"] == pytest.approx(0.25)
    assert result["pairs"][-1]["candidate"]["projection_mfu_lower_bound"] == pytest.approx(0.20)
    data["steps"][0]["model_flops"] += 1
    paths[-1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differ in model FLOPs"):
        compare_pairs(paths, **peak)
    del data["steps"][0]["model_flops"]
    paths[-1].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="all timed updates"):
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


def test_forecast_counts_supported_heads_teacher_and_shared_encoder_once():
    profile = SimpleNamespace(
        terms=None,
        modality="temporal",
        profile="shared_temporal_forecast",
        width=4,
        layers=1,
        projection_hidden=8,
        projection_width=3,
    )

    def view(sample, ordinal, ticks):
        encoded = SimpleNamespace(
            slots=torch.empty(len(ticks), 2, 3), geometry=torch.empty(len(ticks), 5)
        )
        return SimpleNamespace(
            key=SimpleNamespace(sample=sample, ordinal=ordinal),
            token_ids=tuple(range(len(ticks))),
            valid=bool(ticks),
            payload=SimpleNamespace(ticks=ticks, origin=3, encoded=encoded),
        )

    Query = namedtuple("Query", "sample coordinate")
    complete, partial = "grouped", "partial"
    grouped = [view(complete, i, (1, 2, 2)) for i in range(2)]
    incomplete = [view(partial, 0, (1, 2, 2)), view(partial, 1, ())]
    batch = SimpleNamespace(views=grouped + incomplete)
    label = SimpleNamespace(element_validity=lambda: torch.tensor([True]))
    teacher = view(complete, 0, (1,))
    targets = {Query(complete, (0,)): (label, teacher), Query(partial, (0,)): (label, None)}
    heads = {
        name: SimpleNamespace(projection=torch.nn.Linear(13, out))
        for name, out in (("power_5m", 1), ("state_5m", 4))
    }
    # Each of two equal-time queries sees all three evidence tokens, and the
    # end-of-prefix summary sees all four keys. The earlier query sees one.
    online = block_projection_flops(4, 4, 1) + 12 * 11 * 4 + 4 * 3 * 4 * 11 + 6 * 3 * 4**2
    detached = block_projection_flops(2, 4, 1, training=False) + 4 * 3 * 4 + 2 * 4 * 11 + 2 * 4**2
    assert shared_model_flops([batch], [targets], profile, range(2), heads=heads) == (
        3 * online + 2 * 6 * (4 + 3) * 8 + 6 * 13 * (2 + 4) + detached
    )
