# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X02: compile a typed program and use an independent loss provider."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from examples.jepa.config import load_objectives, read_profile
from megatron.core.models.jepa.objectives import (
    AdapterCapabilities,
    HeadSpec,
    LocalSumAndCount,
    Reduction,
    TargetSource,
    TargetSpec,
    TensorSpec,
    TermDefinition,
    compile_objectives,
)


class IndependentSmoothL1(nn.Module):
    """An application-defined scalar regression term."""

    def additive(self, predicted, target, valid):
        residual = (predicted[valid] - target[valid]).abs()
        numerator = torch.where(residual < 1, 0.5 * residual.square(), residual - 0.5).sum()
        return LocalSumAndCount(numerator, valid.sum())


@pytest.mark.parametrize(
    ("method", "allowed"),
    [
        ("levjepa_video_v1", True),
        ("levjepa_video_v2", True),
        ("lejepa_temporal", True),
        ("levjepa_temporal", True),
        ("levjepa_video_v16", False),
        ("lejepa_image", False),
        ("shared_temporal_forecast", False),
    ],
)
def test_rank_ordered_dp_profile(method, allowed):
    from examples.jepa.shared_training import SharedProfile

    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    profile = SharedProfile(**read_profile(configs / f"{method}_ci.yaml"))
    assert not profile.uses_ordered_dp
    if allowed:
        assert replace(profile, rank_ordered_dp=True).uses_ordered_dp
        with pytest.raises(ValueError, match="rank-ordered"):
            replace(profile, rank_ordered_dp=True, distributed_stats=True)
    else:
        with pytest.raises(ValueError, match="rank-ordered"):
            replace(profile, rank_ordered_dp=True)
    if method in ("levjepa_video_v1", "levjepa_video_v2"):
        assert replace(profile, rank_ordered_video_dp=True).uses_ordered_dp
    else:
        with pytest.raises(ValueError, match="rank-ordered"):
            replace(profile, rank_ordered_video_dp=True)


@pytest.mark.parametrize(
    ("mode", "sequence", "sharded"),
    [("tp2", False, False), ("tp2_sp", True, False), ("tp2_sp_sharded", True, True)],
)
def test_raw_tensor_presets_use_complete_base(mode, sequence, sharded):
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    raw = read_profile(configs / f"shared_temporal_forecast_{mode}_raw_ci.yaml")
    assert (raw["version"], raw["precision"], raw["tensor_parallel"]) == (2, "bf16", 2)
    assert raw.get("sequence_parallel", False) is sequence
    assert raw.get("distributed_optimizer", False) is sharded
    assert [term["name"] for term in raw["terms"]] == ["agreement", "gaussian", "forecast_power"]


@pytest.mark.parametrize(
    ("profile", "precision_keys"),
    [
        ("lejepa_image", ("image_fp32_affines", "image_fp32_reductions")),
        ("levjepa_video_v1", ("video_fp32_backbone",)),
        ("levjepa_video_v2", ("video_fp32_backbone",)),
        ("ts_jepa_weather", ("layout_fp32",)),
        ("lejepa_temporal", ("temporal_fp32_affines",)),
        ("levjepa_temporal", ("temporal_fp32_affines",)),
        ("shared_temporal_forecast", ("temporal_fp32_affines",)),
    ],
)
def test_tensor_layout_presets_share_qualified_precision(profile, precision_keys):
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    suffix = "_raw" if profile == "shared_temporal_forecast" else ""
    base = read_profile(configs / f"{profile}_tp2{suffix}_ci.yaml")
    assert base["precision"] == "bf16" and base["tensor_parallel"] == 2
    assert base["sequence_parallel"] is False and not base.get("distributed_optimizer", False)
    for key in precision_keys:
        assert base[key] is True

    sequence = read_profile(configs / f"{profile}_tp2_sp{suffix}_ci.yaml")
    sharded = read_profile(configs / f"{profile}_tp2_sp_sharded{suffix}_ci.yaml")
    assert sequence == {**base, "sequence_parallel": True}
    assert sharded == {**sequence, "distributed_optimizer": True}


@pytest.mark.parametrize("suffix", ("", "_raw"))
def test_context_presets_use_qualified_exchange_and_precision(suffix):
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    short = read_profile(configs / f"lejepa_temporal_cp2{suffix}_ci.yaml")
    qualified = read_profile(
        configs / f"lejepa_temporal_context_bf16_fp32_affines_cp2{suffix}_ci.yaml"
    )
    assert short == qualified
    assert (short["context_parallel"], short["context_communication"]) == (2, "all_gather")
    for method in ("replicated", "projections", "attention", "slots", "affines"):
        assert short[f"context_fp32_{method}"] is True


def test_objective_program(tmp_path):
    scalar = TensorSpec("scalar", (1,), "kW")
    adapter = AdapterCapabilities(
        name="test_vector",
        outputs={"prefix": TensorSpec("latent", (3,), "1")},
        heads={"power": HeadSpec("prefix", scalar), "other": HeadSpec("prefix", scalar)},
        targets={
            "next_power": TargetSpec(scalar, TargetSource.RAW),
            "wrong_units": TargetSpec(TensorSpec("scalar", (1,), "V"), TargetSource.RAW),
        },
    )
    factory_calls = []

    def factory(term):
        factory_calls.append(term.name)
        torch.rand(())
        return IndependentSmoothL1()

    factories = {
        ("smooth_l1", 1): TermDefinition(
            factory, Reduction.ADDITIVE, "scalar", "elements", frozenset({TargetSource.RAW})
        )
    }
    terms = [
        dict(
            name="regression",
            kind="smooth_l1",
            version=1,
            input="prefix",
            weight=0.5,
            head="power",
            target="next_power",
        ),
        dict(
            name="disabled",
            kind="smooth_l1",
            version=1,
            input="prefix",
            weight=0,
            head="other",
            target="next_power",
        ),
    ]
    defaults = {"version": 2, "terms": terms, "model": {"width": 3, "seed": 17}}
    profiles = {"vector": (defaults, adapter)}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"extends": "vector", **defaults}, sort_keys=False))
    program = load_objectives(path, profiles=profiles, factories=factories)
    path.write_text(yaml.safe_dump({"extends": "vector", **defaults}, sort_keys=True))
    assert load_objectives(path, profiles=profiles, factories=factories).digest == program.digest
    path.write_text(yaml.safe_dump({"extends": "vector", "terms": terms[:1]}))
    assert len(load_objectives(path, profiles=profiles, factories=factories).terms) == 1
    path.write_text("extends: vector\nversion: 2\nversion: 2\n")
    with pytest.raises(ValueError, match="duplicate objective mapping key"):
        load_objectives(path, profiles=profiles, factories=factories)

    for change, error in [
        ({"version": True}, "integer 2"),
        ({"layout": "pp_cp"}, "unsupported layout"),
        ({"terms": [terms[0], terms[0]]}, "duplicate term names"),
        ({"terms": []}, "all objective coefficients are zero"),
        ({"typo": True}, "unknown fields"),
    ]:
        with pytest.raises(ValueError, match=error):
            compile_objectives(
                {"profile": "vector", **defaults, **change},
                adapter_capabilities=adapter,
                factories=factories,
            )
    for change, error in [
        ({"version": True}, "unknown loss kind or version"),
        ({"kind": "unregistered"}, "unknown loss kind or version"),
        ({"weight": float("nan")}, "finite and nonnegative"),
        ({"weight": -1.0}, "finite and nonnegative"),
        ({"target": "wrong_units"}, "incompatible target"),
        ({"schedule": {"end": 1.0, "updates": True}}, "positive integer"),
    ]:
        with pytest.raises(ValueError, match=error):
            compile_objectives(
                {"profile": "vector", **defaults, "terms": [{**terms[0], **change}]},
                adapter_capabilities=adapter,
                factories=factories,
            )

    assert program.heads == ("power",) and program.inputs == ("prefix",)
    state = torch.random.get_rng_state()
    modules = program.build_terms()
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(state)
    torch.rand(())
    assert torch.equal(torch.random.get_rng_state(), after)
    assert tuple(modules) == tuple(factory_calls) == ("regression",)

    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1)).double()
    oracle = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters())
    reference_optimizer = torch.optim.AdamW(oracle.parameters())
    rows = torch.tensor([[1.0, -2.0], [4.0, 2.0], [-1.0, 3.0]], dtype=torch.float64)
    target = torch.tensor([[0.125], [float("nan")], [2.75]], dtype=torch.float64)
    valid = torch.isfinite(target)
    actual = modules["regression"].additive(model(rows), target, valid)
    expected = F.huber_loss(oracle(rows)[valid], target[valid], delta=1, reduction="none")
    assert actual.count.item() == 2 and actual.count.dtype == torch.int64
    torch.testing.assert_close(actual.total, expected.sum())
    (program.terms[0].spec.coefficient(0) * actual.total / actual.count).backward()
    (0.5 * expected.mean()).backward()
    for parameter, reference in zip(model.parameters(), oracle.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference.grad)
    optimizer.step()
    reference_optimizer.step()
    for parameter, reference in zip(model.parameters(), oracle.parameters(), strict=True):
        torch.testing.assert_close(parameter, reference)
