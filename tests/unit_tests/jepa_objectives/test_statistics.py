# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X06 and X07: independent value and gradient oracles for per-view penalties."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.core.models.jepa.multiview import GroupedReadouts, ViewRole
from megatron.core.models.jepa.objectives import AdapterCapabilities, TensorSpec, compile_objectives
from megatron.core.models.jepa.statistics import (
    SIGReg,
    ViewMomentPenalty,
    merge_moments,
    sample_directions,
    statistic_definitions,
)


def grouped(x):
    return GroupedReadouts(x, (ViewRole.GLOBAL,) + (ViewRole.LOCAL,) * (x.size(1) - 1))


def complex_integral(x, directions, knots):
    frequencies = torch.linspace(-3, 3, knots, dtype=x.dtype)
    phase = (x @ directions)[..., None] * frequencies
    gaussian = torch.exp(-0.5 * frequencies.square())
    ecf = torch.exp(1j * phase).mean(dim=0)
    return torch.trapezoid((ecf - gaussian).abs().square() * gaussian, frequencies).mean()


def test_characteristic_function():
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(6, 3, 4, dtype=torch.float64, generator=generator, requires_grad=True)
    directions = sample_directions(4, 13, seed=7, device="cpu", dtype=x.dtype)
    torch.testing.assert_close(directions.norm(dim=0), torch.ones(13, dtype=x.dtype))
    expected = complex_integral(x, directions, 33)
    grad = torch.autograd.grad(expected, x)[0]
    for chunk_size in (1, 7, 13):
        loss = SIGReg(multiply_by_n=False, chunk_size=chunk_size)
        stats = loss.statistics(grouped(x), directions=directions)
        assert torch.equal(stats.real[..., 0], stats.counts[:, None].expand(3, 13).double())
        assert torch.count_nonzero(stats.imaginary[..., 0]) == 0
        result = loss.finalize(stats)
        assert result.supported_views.item() == 3
        torch.testing.assert_close(result.value, expected, atol=1e-9, rtol=1e-7)
        torch.testing.assert_close(
            torch.autograd.grad(result.value, x)[0], grad, atol=1e-9, rtol=1e-7
        )

    def evaluate(rows, multiply_by_n=False):
        loss = SIGReg(multiply_by_n=multiply_by_n)
        return loss.finalize(loss.statistics(grouped(rows), directions=directions)).value

    halves = torch.cat((x.detach()[:3] - 2, x.detach()[3:] + 2))
    assert abs(evaluate(halves) - (evaluate(halves[:3]) + evaluate(halves[3:])) / 2) > 0.05
    torch.testing.assert_close(evaluate(x.repeat(2, 1, 1)), expected)
    torch.testing.assert_close(evaluate(x.repeat(2, 1, 1), True), 12 * expected)
    delta = torch.zeros_like(x)
    delta[2, 1, 0] = 1e-5
    finite_difference = (evaluate(x + delta) - evaluate(x - delta)) / (2e-5)
    torch.testing.assert_close(finite_difference, grad[2, 1, 0], atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("samples", (0, 1, 7))
def test_sigreg_unmasked_rows_match_explicit_mask(samples):
    generator = torch.Generator().manual_seed(19)
    rows = torch.randn(samples, 3, 10, dtype=torch.float64, generator=generator)
    rows = rows[..., ::2].requires_grad_()
    directions = torch.randn(5, 11, dtype=rows.dtype, generator=generator, requires_grad=True)
    term = SIGReg(multiply_by_n=True, chunk_size=4)

    def evaluate(mask):
        sums = term.statistics(grouped(rows), mask, directions=directions)
        value = term.finalize(sums).value
        first = torch.autograd.grad(value, (rows, directions), create_graph=True)
        curvature = torch.autograd.grad(sum(g.square().sum() for g in first), (rows, directions))
        return sums.real, sums.imaginary, sums.counts, value, *first, *curvature

    expected = evaluate(torch.ones(samples, 3, dtype=torch.bool))
    for actual, control in zip(evaluate(None), expected, strict=True):
        torch.testing.assert_close(actual, control, rtol=0, atol=0)


def test_regularizer_composition():
    floor = ViewMomentPenalty(covariance=False)
    covariance = ViewMomentPenalty(covariance=True, covariance_max_width=4)

    def evaluate(term, rows, valid=None):
        return term.finalize(term.statistics(grouped(rows), valid))

    diag = torch.tensor([[[-1.0, 0.0]], [[1.0, 0.0]]])
    corr = torch.tensor([[[-1.0, -1.0]], [[1.0, 1.0]]])
    assert evaluate(covariance, diag).value.item() == 0
    assert evaluate(covariance, corr).value.item() == 4
    torch.testing.assert_close(evaluate(floor, diag).value, torch.tensor(0.495))
    with pytest.raises(ValueError, match="exceeds limit"):
        evaluate(covariance, torch.ones(2, 1, 5))

    padded = torch.full((3, 3, 2), float("nan"))
    padded[:2, :1, :] = corr + 100_000
    padded[2, 1, :] = 0
    valid = torch.isfinite(padded).all(-1)
    stats = evaluate(covariance, padded, valid)
    torch.testing.assert_close(stats.view_counts, torch.tensor([2, 1, 0]))
    assert stats.supported_views.item() == 1 and stats.value.item() == 4
    assert evaluate(floor, padded[:, 1:, :], valid[:, 1:]).value.item() == 0

    capability = AdapterCapabilities(
        "moments", {"projected_views": TensorSpec("projected", (2,), "1")}, {}, {}
    )
    factories = statistic_definitions(covariance_max_width=4)
    directions = sample_directions(2, 13, seed=7, device="cpu", dtype=torch.float64)
    torch.manual_seed(31)
    features = torch.randn(6, 2, 3, dtype=torch.float64) * 0.25
    projector = nn.Linear(3, 2).double()

    def independent(projection):
        y = projection - projection.mean(dim=0, keepdim=True)
        cov = torch.einsum("bvd,bve->vde", y, y) / (len(y) - 1)
        floor = (1 - (cov.diagonal(dim1=1, dim2=2) + 1e-4).sqrt()).clamp_min(0).mean()
        offdiag = cov[:, 0, 1].square().mean()
        return floor, offdiag, len(y) * complex_integral(projection, directions, 33)

    for weights in ((1.0, 0.04, 0.0), (0.0, 0.04, 0.02), (1.0, 0.04, 0.02)):
        kinds = ("variance_hinge", "offdiag_cov", "sigreg_n")
        program = compile_objectives(
            {
                "version": 2,
                "profile": "moments",
                "terms": [
                    {
                        "name": kind,
                        "kind": kind,
                        "version": 1,
                        "input": "projected_views",
                        "weight": weight,
                    }
                    for kind, weight in zip(kinds, weights, strict=True)
                ],
            },
            adapter_capabilities=capability,
            factories=factories,
        )
        projection = projector(features)
        terms = program.build_terms()
        value = 0
        for resolved in program.terms:
            spec = resolved.spec
            term = terms[spec.name]
            kwargs = {"directions": directions} if spec.kind == "sigreg_n" else {}
            statistics = term.statistics(grouped(projection), **kwargs)
            if spec.kind != "sigreg_n":
                statistics = merge_moments(
                    term.statistics(grouped(projection[:2])),
                    term.statistics(grouped(projection[2:])),
                )
            result = term.finalize(statistics)
            assert result.supported_views.item() == 2
            assert result.view_counts.tolist() == [6, 6]
            value = value + spec.weight * result.value
        expected = sum(a * b for a, b in zip(weights, independent(projection), strict=True))
        torch.testing.assert_close(value, expected, atol=1e-9, rtol=1e-7)
        grads = torch.autograd.grad(value, tuple(projector.parameters()), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, tuple(projector.parameters()))
        for actual, reference in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-7)


def test_compiled_sigreg_matches_eager_gradients():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(117)
    data = torch.randn(7, 3, 5, device=device, generator=generator)
    valid = torch.rand(7, 3, device=device, generator=generator) > 0.25
    directions = sample_directions(5, 11, seed=27, device=device)
    terms = [SIGReg(multiply_by_n=True, chunk_size=4, compile_chunks=c) for c in (False, True)]
    for mask in (valid, None):
        values = data.masked_fill(~mask[..., None], torch.nan) if mask is not None else data
        values = values.requires_grad_()
        results = []
        eager, compiled = terms
        for term in (eager, compiled, compiled):
            sums = term.statistics(grouped(values), mask, directions=directions)
            loss = term.finalize(sums).value
            (gradient,) = torch.autograd.grad(loss, values)
            results.append((loss.detach(), gradient))
        torch.testing.assert_close(results[1], results[0], rtol=2e-5, atol=2e-6)
        for actual, replay in zip(results[1], results[2], strict=True):
            assert torch.equal(
                actual.contiguous().reshape(-1).view(torch.uint8),
                replay.contiguous().reshape(-1).view(torch.uint8),
            )
        if mask is not None:
            assert torch.count_nonzero(results[1][1][~mask]) == 0


@pytest.mark.parametrize(
    "recipe", ("lejepa_temporal", "levjepa_temporal", "shared_temporal_forecast")
)
def test_temporal_sigreg_direction_batches(recipe):
    from examples.jepa.config import read_profile
    from examples.jepa.shared_training import SharedProfile, SharedTraining

    configs = Path(__file__).resolve().parents[3] / "examples/jepa/configs"
    control = SharedProfile(**read_profile(configs / f"{recipe}_bf16_forward_candidate.yaml"))
    candidate = SharedProfile(**read_profile(configs / f"{recipe}_bf16_sigreg_candidate.yaml"))
    assert control.sigreg_chunk_size == 64
    assert candidate == replace(control, compile_sigreg=True, sigreg_chunk_size=1024)
    runner = SharedTraining.__new__(SharedTraining)
    runner.temporal = SimpleNamespace(channels={})
    for profile in (control, candidate):
        runner.profile = profile
        term = next(t for t in runner._program().terms if t.spec.kind == "sigreg_n")
        assert term.definition.factory(term.spec).chunk_size == profile.sigreg_chunk_size
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            replace(control, sigreg_chunk_size=invalid)
