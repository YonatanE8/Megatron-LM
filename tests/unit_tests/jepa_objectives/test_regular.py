# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X13: Weather data counts, reference patch geometry and teacher policies."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.jepa.config import read_profile
from examples.jepa.evaluate import _accumulate, score_weather
from examples.jepa.fit import WeatherFit
from examples.jepa.prepare_series import prepare_weather
from examples.jepa.regular import RegularGridDataset, weather_clock
from examples.jepa.weather_training import WeatherProfile
from megatron.core.models.timeseries import regular_grid
from megatron.core.models.timeseries.regular_grid import RegularGridJEPA
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_three_patch_attention_profile():
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    base = WeatherProfile(**read_profile(configs / "ts_jepa_weather_bf16_candidate.yaml"))
    assert not base.three_patch_attention
    candidate = replace(base, three_patch_attention=True)
    for override in ({"heads": 4}, {"precision": "fp32"}, {"layout_fp32": True}):
        with pytest.raises(ValueError, match="three-patch attention"):
            replace(candidate, **override)


def test_three_patch_attention_gradients():
    from megatron.core.models.timeseries.short_attention import _ThreeTokenAttention

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(17)
    projection = torch.randn(
        3, 3, 17, 4, 64, device=device, dtype=torch.bfloat16, generator=generator
    )
    qkv = tuple(slab.permute(1, 2, 0, 3).requires_grad_() for slab in projection.unbind())
    upstream = torch.randn(qkv[0].shape, device=device, dtype=torch.bfloat16, generator=generator)
    native = torch.nn.functional.scaled_dot_product_attention(*qkv)
    candidate = _ThreeTokenAttention.apply(*qkv)
    expected = (native, *torch.autograd.grad(native, qkv, upstream))
    actual = (candidate, *torch.autograd.grad(candidate, qkv, upstream))
    for value, control in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, control, rtol=0.02, atol=0.02)
        assert (value.double() - control.double()).norm() < 0.01 * control.double().norm()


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
    previous = full.target_ema.tokenizer.conv.weight.detach().clone()
    torch.optim.AdamW(full.online.parameters(), lr=0.01).step()
    full.update_after_success()
    torch.testing.assert_close(
        full.target_ema.tokenizer.conv.weight,
        previous.lerp(full.online.tokenizer.conv.weight.detach(), 0.002),
    )
    assert int(full.committed_updates) == 1


@pytest.mark.parametrize("policy", ("full_window", "masked_only"))
def test_weather_samplewise_teacher_snapshot(policy, monkeypatch):
    cfg = SimpleNamespace(hidden_size=32, num_attention_heads=2, num_layers=1)
    model = RegularGridJEPA(cfg, pg_collection=object(), teacher_policy=policy, vectorized=False)
    model.online.bfloat16()
    inputs = torch.randn(4, 10, 32)
    order = torch.stack([torch.randperm(10) for _ in inputs])
    visible, masked = order[:, :3], order[:, 3:]
    calls = []
    apply_weights = regular_grid.functional_call

    def record(module, weights, args):
        calls.append(len(weights))
        return apply_weights(module, weights, args)

    monkeypatch.setattr(regular_grid, "functional_call", record)
    for _ in range(2):
        predictions, targets = [], []
        rows = zip(inputs.split(1), visible.split(1), masked.split(1), strict=True)
        for row, show, hide in rows:
            context = model.online(regular_grid._take(row, show), show)
            predictions.append(model.predictor(context, show, hide))
            targets.append(model.target(row, hide))
        control, target = torch.cat(predictions), torch.cat(targets)
        calls.clear()
        candidate, actual = model(inputs, visible, masked)
        assert calls == [len(list(model.target_ema.parameters()))]
        assert torch.equal(actual, target) and not actual.requires_grad
        assert torch.equal(candidate, control)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        expected_grads = torch.autograd.grad((control - target).abs().mean(), params)
        actual_grads = torch.autograd.grad((candidate - actual).abs().mean(), params)
        assert all(torch.equal(a, b) for a, b in zip(actual_grads, expected_grads, strict=True))
        with torch.no_grad():
            model.target_ema.tokenizer.conv.weight.add_(0.25)


def test_weather_rollout():
    values = torch.zeros(12, 32)
    values[8:] = torch.arange(4).new_tensor([1, 2, 9, 7])[:, None]
    observed = torch.ones_like(values, dtype=torch.bool)
    observed[0, 0] = False
    observed[10, :2] = False
    values[~observed] = float("nan")

    class Grid:
        document = {"normalizer": {"sample_sd": 1}}

        def forecast_origins(self):
            return (320, 352)

        def rows(self, start, length):
            return (
                values.flatten()[start : start + length],
                observed.flatten()[start : start + length],
            )

    def decoder(history):
        assert torch.isfinite(history).all()
        return history[:, -2:].sum(dim=1)

    grid = Grid()
    recipe = WeatherFit.__new__(WeatherFit)
    recipe.device = "cpu"
    origins = grid.forecast_origins()
    history, _, valid = recipe._batch(grid, origins)
    assert origins == (320, 352)
    assert history[0, 0, 0] == 0 and torch.isfinite(history).all()
    assert valid.sum(dim=1).tolist() == [30, 32]
    result = score_weather(decoder, grid, device="cpu")
    assert result["direct"]["origins"] == result["recursive"]["origins"] == 2
    assert result["direct"]["elements"] == result["recursive"]["elements"] == 62
    assert result["direct"]["mae"] == (30 * 6 + 30 * 4 + 2 * 5) / 62
    assert result["recursive"]["mae"] == (30 * 6 + 32 * 2) / 62
    assert result["recursive"]["mse"] == (30 * 36 + 32 * 4) / 62
    assert result["direct"]["imputed_context_elements"] == 3
    assert result["recursive"]["imputed_context_elements"] == 1

    error = torch.tensor([1.0, 3.0])[:, None].expand(2, 32)
    zero = torch.zeros_like(error)
    absolute, squared, _, _, support = _accumulate(
        error, zero, torch.ones_like(error).bool(), zero, 1
    )
    assert absolute / support == 2
    assert squared / support == 5


def test_weather_bf16_preserves_ema_precision():
    Utils.initialize_model_parallel(1, 1)
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=2,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        model = RegularGridJEPA(config, pg_collection=object(), teacher_policy="full_window")
        original_positions = model.target_ema.positions.clone()
        Float16Module(config, model.cuda())
        model.initialize_from_online()
        assert model.online.tokenizer.conv.weight.dtype == torch.bfloat16
        assert all(p.dtype == torch.float32 for p in model.target_ema.parameters())
        for positions in (
            model.target_ema.positions,
            model.online.positions,
            model.predictor.positions,
        ):
            torch.testing.assert_close(positions.cpu(), original_positions, atol=0, rtol=0)
        values = torch.rand(2, 10, 32, device="cuda")
        visible = torch.tensor([[0, 4, 8], [1, 5, 9]], device="cuda")
        hidden = torch.tensor([[1, 2, 3, 5, 6, 7, 9], [0, 2, 3, 4, 6, 7, 8]], device="cuda")
        predicted, target = model(values, visible, hidden)
        assert predicted.dtype == torch.bfloat16 and target.dtype == torch.float32
        (predicted.float() - target).abs().mean().backward()
        assert model.online.tokenizer.conv.weight.grad is not None
    finally:
        Utils.destroy_model_parallel()
