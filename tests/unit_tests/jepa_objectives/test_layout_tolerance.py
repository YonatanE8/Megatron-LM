# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Test the per-tensor topology gate at and around the strict cutoff."""

import pytest
import torch

from examples.jepa.compare_layouts import _compare_generations, require_layout_tensor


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
