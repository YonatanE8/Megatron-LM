# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check cross-layout numerical tolerances and same-layout exact recovery."""

import numpy as np
import pytest
import torch

from examples.jepa.compare_layouts import _compare_generations, require_layout_tensor
from examples.timeseries.verify_resume import compare


@pytest.mark.parametrize(
    "positive,negative",
    [
        (torch.tensor(0.0, dtype=torch.bfloat16), torch.tensor(-0.0, dtype=torch.bfloat16)),
        (torch.tensor(complex(2, 0.0)), torch.tensor(complex(2, -0.0))),
        (np.array([0.0], dtype=np.float32), np.array([-0.0], dtype=np.float32)),
        (np.float32(0.0), np.float32(-0.0)),
        (0.0, -0.0),
        (complex(0, 0.0), complex(0, -0.0)),
    ],
)
def test_restart_detects_signed_zero(positive, negative):
    compare({"value": negative}, {"value": negative}, "state", {})
    with pytest.raises(AssertionError, match="state/value: floating-point bit patterns differ"):
        compare({"value": positive}, {"value": negative}, "state", {})


def test_restart_compares_logical_elements_across_strides():
    view = torch.tensor([[-0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64).T
    compare(view, view.contiguous(), "state", {})
    compare(view[:0], view[:0].clone(), "empty", {})


@pytest.mark.parametrize(
    "expected,actual",
    [(100.0, 101.0), (100.0, 101.1), (1e-12, 2e-12), (0.0, 1e-12), (float("inf"), float("inf"))],
)
def test_layout_tolerance_rejects_at_least_one_percent(expected, actual):
    with pytest.raises(AssertionError, match="must be < 0.01"):
        require_layout_tensor(
            torch.tensor([actual], dtype=torch.float64),
            torch.tensor([expected], dtype=torch.float64),
            "gradient",
        )


@pytest.mark.parametrize("expected,actual", [(100.0, 100.99), (1e-12, 1.009e-12), (0.0, 0.0)])
def test_layout_tolerance_accepts_below_one_percent(expected, actual):
    require_layout_tensor(torch.tensor([actual]), torch.tensor([expected]), "gradient")


def test_checkpoint_gate_reports_worst_tensor():
    control = {
        "iteration": 8,
        "train_state": {"consumed_train_samples": torch.tensor(64)},
        "online.weight": torch.tensor([100.0], dtype=torch.float64),
        "optimizer.moment": torch.tensor([1e-12], dtype=torch.float64),
    }
    candidate = {**control, "online.weight": torch.tensor([100.5], dtype=torch.float64)}
    report = _compare_generations(control, candidate, "bf16")
    assert report["worst_tensor"] == "online.weight"
    assert report["max_relative_l2"] == 0.005
    candidate["online.weight"] *= 1.01
    candidate["optimizer.moment"] = control["optimizer.moment"] * 2
    with pytest.raises(ValueError, match=r"2/2.*Largest deviation: optimizer.moment: 1"):
        _compare_generations(control, candidate, "bf16")
    rejected = _compare_generations(control, candidate, "bf16", report_rejection=True)
    assert not rejected["passed"] and rejected["max_relative_l2"] == 1
    assert rejected["worst_tensor"] == "optimizer.moment"
    control["optimizer.moment"].zero_()
    rejected = _compare_generations(control, candidate, "bf16", report_rejection=True)
    assert not rejected["passed"] and rejected["max_relative_l2"] == "inf"
    assert rejected["tensors"]["optimizer.moment"]["relative_l2"] == "inf"


def test_checkpoint_gate_compares_regular_and_resharded_masters():
    control = {
        "iteration": 8,
        "train_state": {"consumed_train_samples": torch.tensor(64)},
        "online.weight": torch.tensor([1.0], dtype=torch.float32),
        "optimizer.state.exp_avg.online.weight": torch.tensor([0.0]),
        "optimizer.state.exp_avg_sq.online.weight": torch.tensor([0.0]),
    }
    candidate = {**control, "optimizer.state.param.online.weight": torch.tensor([1.0])}
    report = _compare_generations(control, candidate, "bf16")
    assert report["tensors"]["optimizer.state.fp32_param.online.weight"]["relative_l2"] == 0.0
    candidate["optimizer.state.param.online.weight"] = torch.tensor([1.02])
    with pytest.raises(
        ValueError, match=r"Largest deviation: optimizer.state.fp32_param.online.weight"
    ):
        _compare_generations(control, candidate, "bf16")


def test_stacked_layers_cannot_hide_a_small_layer_error():
    key = "optimizer.state.exp_avg.online.block.layers.mlp.linear_fc1.bias"
    dense = torch.tensor([[10.0], [0.01]])
    actual = dense.clone()
    actual[1] *= 1.02
    state = {"iteration": 8, "train_state": {"consumed_train_samples": torch.tensor(64)}}
    with pytest.raises(ValueError, match=r"1/2.*layers\.1\.mlp"):
        _compare_generations({**state, key: dense}, {**state, key: actual}, "bf16")
    with pytest.raises(AssertionError, match=r"layers\.1\.mlp"):
        require_layout_tensor(actual, dense, "SP=True block.layers.mlp.linear_fc1.bias")
    indexed = {key.replace("layers.", f"layers.{i}."): v for i, v in enumerate(dense)}
    report = _compare_generations({**state, key: dense}, {**state, **indexed}, "bf16")
    assert report["tensors"].keys() == indexed.keys()
    assert report["max_relative_l2"] == 0


def test_stacked_layers_preserve_opaque_transformer_engine_state():
    key = "online.block.layers.self_attention.linear_qkv._extra_state/shard_0_2"
    state = {
        "iteration": 8,
        "train_state": {"consumed_train_samples": torch.tensor(64)},
        "online.weight": torch.ones(4),
        key: torch.empty(0, dtype=torch.uint8),
    }
    assert _compare_generations(state, dict(state), "bf16")["max_relative_l2"] == 0
    state[key] = torch.tensor([1, 2], dtype=torch.uint8)
    with pytest.raises(AssertionError):
        _compare_generations(state, {**state, key: torch.tensor([1, 3], dtype=torch.uint8)}, "bf16")


def test_checkpoint_gate_requires_a_real_bf16_master():
    control = {
        "iteration": 8,
        "train_state": {"consumed_train_samples": torch.tensor(64)},
        "online.weight": torch.tensor([1.0], dtype=torch.bfloat16),
        "optimizer.state.exp_avg.online.weight": torch.tensor([0.0]),
        "optimizer.state.exp_avg_sq.online.weight": torch.tensor([0.0]),
    }
    candidate = {**control, "optimizer.state.param.online.weight": torch.tensor([1.0])}
    with pytest.raises(ValueError, match="tensor key coverage differs"):
        _compare_generations(control, candidate, "bf16")
