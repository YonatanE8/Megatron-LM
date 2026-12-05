# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X13: Weather data counts, reference patch geometry and teacher policies."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.jepa.prepare_series import prepare_weather
from examples.jepa.regular import RegularGridDataset, weather_clock
from megatron.core.models.timeseries.regular_grid import RegularGridJEPA


def test_weather_reference(tmp_path):
    root = os.environ.get("MEGATRON_JEPA_INPUT_ROOT")
    if not root:
        pytest.fail("X13 requires the pinned Weather CSV in MEGATRON_JEPA_INPUT_ROOT")
    csv = Path(root) / "weather.csv"
    clean = prepare_weather(csv, tmp_path / "clean")
    preserving = prepare_weather(csv, tmp_path / "preserving", preserve_sentinel=True)
    clean_again = prepare_weather(csv, tmp_path / "again")
    assert clean.read_bytes() == clean_again.read_bytes()
    splits = ("train", "validation", "test")
    data = [RegularGridDataset(clean, s) for s in splits]
    reference = [RegularGridDataset(preserving, s) for s in splits]
    assert [len(d) for d in data] == [105, 8, 49]
    assert [len(d) for d in reference] == [107, 8, 49]
    assert [int((~d.observed[d.start : d.stop]).sum()) for d in data] == [50, 0, 0]
    assert len(list(data[-1].forecast_origins())) == 484
    assert weather_clock(0) == (1e-7 * (1 - 0.5 / 5001), 0.998)
    assert weather_clock(5000)[0] == 5e-8

    cfg = SimpleNamespace(hidden_size=128, num_attention_heads=2, num_layers=1)
    full = RegularGridJEPA(cfg, pg_collection=object(), teacher_policy="full_window")
    restricted = RegularGridJEPA(cfg, pg_collection=object(), teacher_policy="masked_only")
    full.initialize_from_online()
    restricted.load_state_dict(full.state_dict(), strict=True)
    x = torch.stack([data[0][i][1] for i in range(32)])
    visible = torch.tensor([0, 4, 8]).expand(32, -1)
    mask = torch.tensor([1, 2, 3, 5, 6, 7, 9]).expand(32, -1)
    prediction, target = full(x, visible, mask)
    assert prediction.shape == target.shape == (32, 7, 128)
    assert prediction.requires_grad and not target.requires_grad
    changed = x.clone()
    changed[:, 0] += 10
    assert not torch.equal(full.target(x, mask), full.target(changed, mask))
    torch.testing.assert_close(
        restricted.target(x, mask), restricted.target(changed, mask), atol=0, rtol=0
    )
    remainder = x.clone()
    remainder[..., -2:] += 1000
    torch.testing.assert_close(
        full.online.tokenizer(x), full.online.tokenizer(remainder), atol=0, rtol=0
    )
    (prediction - target).abs().mean().backward()
    assert all(parameter.grad is None for parameter in full.target_ema.parameters())
    assert full.online.tokenizer.conv.weight.grad.norm().item() > 0
    with pytest.raises(ValueError, match="expects"):
        full(x[:, :-1], visible, mask)
