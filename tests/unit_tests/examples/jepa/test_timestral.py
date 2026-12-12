# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import numpy as np
import pytest
import torch

from examples.jepa.timestral.model import Architecture, objective, patch_features
from examples.jepa.timestral.optim import MatrixMuon
from examples.jepa.timestral.train import parser, train


def test_scaling_missing_and_causal():
    x = torch.tensor([[[float("nan"), 2.0, 3.0, 4.0, 7.0, 8.0, 9.0, 10.0]]])
    y = patch_features(x, 4)
    for i in range(2):
        observed = x.flatten()[: 4 * (i + 1)]
        observed = observed[observed.isfinite()]
        raw = x.flatten()[4 * i : 4 * (i + 1)]
        expected = ((raw - observed.mean()) / observed.std()).asinh().nan_to_num()
        torch.testing.assert_close(y[0, 0, i, :4], expected)
        assert torch.equal(y[0, 0, i, 4:].bool(), raw.isnan())


def test_objective_and_gradients():
    torch.manual_seed(7)
    z = torch.randn(5, 7, 8, requires_grad=True)
    dirs = torch.randn(8, 9)
    total, agreement, reg = objective(z, dirs)
    grid = torch.linspace(-3, 3, 33)
    target = (-grid.square() / 2).exp()
    parts = []
    for view in z.unbind(1):
        projected = view @ (dirs / dirs.norm(dim=0))
        empirical = torch.exp(1j * projected.unsqueeze(-1) * grid).mean(0)
        parts.append(5 * torch.trapezoid((empirical - target).abs().square() * target, grid).mean())
    expected = torch.stack(parts).mean()
    torch.testing.assert_close(reg, expected)
    torch.testing.assert_close(total, agreement + 0.06 * expected)
    for grad in torch.autograd.grad(total, z):
        assert grad.abs().sum(dim=(0, 2)).min() > 0


def test_grouped_muon_matches_pytorch():
    torch.manual_seed(4)
    params = [torch.nn.Parameter(torch.randn(s)) for s in [(8, 16), (8, 16), (16, 8)]]
    copies = [torch.nn.Parameter(p.detach().clone()) for p in params]
    grouped = MatrixMuon(params, 4e-4, torch.bfloat16)
    reference = torch.optim.Muon(copies, lr=4e-4, weight_decay=0.04, adjust_lr_fn="match_rms_adamw")
    for _ in range(3):
        for p, q in zip(params, copies):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        grouped.step()
        reference.step()
    for p, q in zip(params, copies):
        torch.testing.assert_close(p, q, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "precision,readout", [("fp32", None), ("bf16", None), ("fp16", None), ("bf16", "legacy")]
)
def test_training_resume(tmp_path, precision, readout):
    c = Architecture(
        width=32, layers=4, heads=4, hidden=64, patch=4, projection=8, projector_hidden=16
    )
    path = tmp_path / "series.npy"
    data = np.random.default_rng(42).normal(size=(400, 3)).astype("float32")
    data[::9, 1] = np.nan
    np.save(path, data)
    checkpoint = tmp_path / "checkpoint.pt"
    args = parser().parse_args(
        [
            "--data",
            str(path),
            "--device",
            "cpu",
            "--precision",
            precision,
            "--batch",
            "3",
            "--channels",
            "2",
            "--patches",
            "12",
            "--keep",
            ".5",
            "--directions",
            "12",
            "--warmup",
            "0",
            "--steps",
            "2",
            "--save",
            str(checkpoint),
        ]
    )
    args.readout = readout
    args.steps = 1
    train(args, c)
    args.resume = checkpoint
    args.readout = None  # recover the policy from the checkpoint, including older recipes
    resumed = train(args, c)
    after = torch.load(checkpoint, weights_only=True)
    args.resume = None
    args.readout = readout
    args.steps = 2
    direct = train(args, c)
    assert resumed["loss"] == direct["loss"]
    for scope in ("model", "ema"):
        for name, value in torch.load(checkpoint, weights_only=True)[scope].items():
            assert torch.equal(after[scope][name], value)


def test_packed_views_preserve_outputs_and_gradients():
    from examples.jepa.timestral.model import TrainingModel, view_indices

    torch.manual_seed(24)
    c = Architecture(
        width=32, layers=4, heads=4, hidden=64, patch=4, projection=8, projector_hidden=16
    )
    model = TrainingModel(c).double().eval()
    features = torch.randn(3, 2, 16, 8, dtype=torch.float64, requires_grad=True)
    ids = view_indices(3, 16, "cpu", 0.5)
    results = [model(features, ids, packed=packed) for packed in (False, True)]
    torch.testing.assert_close(*results, atol=1e-7, rtol=1e-6)
    dz = torch.randn_like(results[0])
    params = [features, *model.parameters()]
    gradients = [torch.autograd.grad(z, params, dz) for z in results]
    for a, b in zip(*gradients):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)


def test_fp16_overflow_retries_without_advancing_state(tmp_path, monkeypatch):
    from examples.jepa.timestral.model import TrainingModel

    c = Architecture(
        width=32, layers=4, heads=4, hidden=64, patch=4, projection=8, projector_hidden=16
    )
    path = tmp_path / "series.npy"
    np.save(path, np.random.default_rng(5).normal(size=(256, 2)).astype("float32"))
    opts = parser().parse_args(
        [
            "--precision",
            "fp16",
            "--data",
            str(path),
            "--device",
            "cpu",
            "--batch",
            "3",
            "--channels",
            "2",
            "--patches",
            "12",
            "--steps",
            "1",
            "--warmup",
            "0",
            "--save",
            str(tmp_path / "result.pt"),
        ]
    )
    batches = []
    init = TrainingModel.__init__

    def inject_overflow(model, *args, **kwargs):
        init(model, *args, **kwargs)

        def record_batch(module, inputs):
            frames, indices = inputs
            batches.append((frames.clone(), *(index.clone() for index in indices)))

        model.register_forward_pre_hook(record_batch)

        def overflow_once(grad):
            hook.remove()
            return torch.full_like(grad, float("inf"))

        hook = model.encoder.cls.register_hook(overflow_once)

    with monkeypatch.context() as patch:
        patch.setattr(TrainingModel, "__init__", inject_overflow)
        trial = train(opts, c)
    saved = torch.load(opts.save, weights_only=True)
    assert trial["overflow_retries"] == 1 and trial["loss_scale"] == 128
    assert saved["step"] == 1 and saved["loss_scaling"]["growth"] == 1
    assert saved["model"]["projector.1.num_batches_tracked"].item() == 1
    assert all(v["step"].item() == 1 for v in saved["adam"]["state"].values())
    assert len(batches) == 2
    assert all(torch.equal(left, right) for left, right in zip(*batches))
    train(opts, c)
    direct = torch.load(opts.save, weights_only=True)
    assert torch.equal(
        saved["model"]["projector.1.running_mean"], direct["model"]["projector.1.running_mean"]
    )
    opts.reference_recompute = True
    train(opts, c)
    reference = torch.load(opts.save, weights_only=True)
    for scope in ("model", "ema"):
        for name, value in direct[scope].items():
            assert torch.equal(value, reference[scope][name]), name


@pytest.mark.parametrize("offset", [0.0, 1.0e7])
def test_retained_patch_statistics_match_causal_windows(offset):
    from examples.jepa.timestral.model import view_indices
    from examples.jepa.timestral.retained_data import (
        retained_patch_features,
        rolling_patch_statistics,
    )

    torch.manual_seed(42)
    series = torch.randn(10000, 4) + offset
    series[14::23, 2] = float("nan")
    series[:64, 1] = float("nan")
    series[:, 3] = float("nan")
    origins = torch.tensor([0, 7, 21, 8143, 8192, 9488])
    patch, patches = 8, 64
    indices = view_indices(len(origins), patches, "cpu", 0.25)
    sampled = series[origins[:, None] + torch.arange(patch * patches)].transpose(1, 2)
    full = patch_features(sampled, patch)
    retained = retained_patch_features(
        series, rolling_patch_statistics(series, patch), origins, indices, patch, patches
    )
    for index, actual in zip(indices, retained):
        expected = full.transpose(1, 2)[torch.arange(len(origins))[:, None, None], index].permute(
            0, 1, 3, 2, 4
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
