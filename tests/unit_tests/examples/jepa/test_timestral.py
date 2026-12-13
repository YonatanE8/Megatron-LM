# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import numpy as np
import pytest
import torch

from examples.jepa.timestral.compare_checkpoints import compare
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
    resumed_checkpoint = tmp_path / "resumed.pt"
    checkpoint.rename(resumed_checkpoint)
    args.resume = None
    args.readout = readout
    args.steps = 2
    direct = train(args, c)
    assert resumed["loss"] == direct["loss"]
    assert compare(checkpoint, resumed_checkpoint, exact=True)["passed"]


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


def _compare_window_parallel_gradients(rank, rendezvous):
    import copy

    import torch.distributed as dist

    from examples.jepa.timestral.model import TrainingModel, view_indices
    from examples.jepa.timestral.parallel import GradientReducer

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(24)
        config = Architecture(
            width=32, layers=4, heads=4, hidden=64, patch=4, projection=8, projector_hidden=16
        )
        reference = TrainingModel(config).double()
        distributed = copy.deepcopy(reference)
        distributed.window_group = dist.group.WORLD
        features = torch.randn(4, 2, 16, 8, dtype=torch.float64)
        views = view_indices(4, 16, "cpu", 0.5)
        directions = torch.randn(8, 13)
        expected = reference(features, views, packed=True)
        owned = slice(2 * rank, 2 * (rank + 1))
        actual = distributed(features[owned], tuple(view[owned] for view in views), packed=True)
        torch.testing.assert_close(expected, actual)
        objective(expected, directions)[0].backward()
        objective(actual, directions)[0].backward()
        GradientReducer(distributed.parameters(), dist.group.WORLD, bucket_bytes=32768).average()
        for (name, left), right in zip(reference.named_parameters(), distributed.parameters()):
            torch.testing.assert_close(left.grad, right.grad, atol=1e-8, rtol=1e-6, msg=name)
        for left, right in zip(reference.projector.buffers(), distributed.projector.buffers()):
            torch.testing.assert_close(left, right)
    finally:
        dist.destroy_process_group()


def test_window_parallel_backward_matches_global_objective(tmp_path):
    torch.multiprocessing.spawn(
        _compare_window_parallel_gradients, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


def test_benchmark_reads_measurement_before_driver_shutdown_message(tmp_path):
    from examples.jepa.timestral.benchmark_h100 import measurement

    log = tmp_path / "run.log"
    log.write_text('{"timed_updates": 30, "mfu_pct": 40.0}\nCUDA allocator shutdown message\n')
    assert measurement(log) == {"timed_updates": 30, "mfu_pct": 40.0}


def test_confirmation_tries_next_batch_when_checkpoint_continuation_exhausts_memory(
    tmp_path, monkeypatch
):
    import hashlib
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from examples.jepa.timestral import benchmark_h100 as benchmark

    data = tmp_path / "power.npy"
    data.write_bytes(b"test series")
    name = "NVIDIA H100 80GB HBM3"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name=name, total_memory=80e9)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--precision",
            "fp32",
            "--phase",
            "confirm",
            "--data",
            str(data),
            "--output",
            str(tmp_path),
        ],
    )
    for batch in (32, 64):
        result = dict(
            precision="fp32",
            gpu=name,
            torch=str(torch.__version__),
            batch=batch,
            data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            peak_tflops=67.0,
            readout="fp32",
            mfu_pct=batch,
            timed_updates=5,
            compiled=False,
            packed=True,
        )
        (tmp_path / f"ladder-fp32-b{batch}-packed-r0.log").write_text(json.dumps(result))

    def run(command, stdout, **kwargs):
        batch = int(command[command.index("--batch") + 1])
        if batch == 64 and "--resume" in command:
            stdout.write("CUDA out of memory")
            return SimpleNamespace(returncode=1)
        if "--save" in command:
            Path(command[command.index("--save") + 1]).touch()
        stdout.write(
            json.dumps(
                dict(
                    mfu_pct=60.0,
                    timed_updates=30,
                    seconds=30.0,
                    seconds_per_update=1.0,
                    useful_flops_per_update=40.2e12,
                )
            )
        )
        return SimpleNamespace(returncode=0)

    def compare(left, right, exact):
        assert left.is_file() and right.is_file() and exact
        return {"exact": True, "passed": True}

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    monkeypatch.setattr(benchmark, "compare", compare)
    benchmark.main()
    rejected = json.loads((tmp_path / "restart-fp32-b64-packed.json").read_text())
    assert not rejected["passed"] and rejected["phase"] == "restart-resumed"
    accepted = json.loads((tmp_path / "confirmation-fp32.json").read_text())
    assert accepted["batch"] == 32 and accepted["passed"] and accepted["restart"]["exact"]
