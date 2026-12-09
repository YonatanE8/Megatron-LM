# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Version-specific video views, causal edges and ordered input preparation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.jepa import shared_training
from examples.jepa.config import read_profile
from examples.jepa.video_views import retained_patches, video_views
from megatron.core.models.jepa.multiview import PublicView, SampleKey, ViewKey, ViewRole
from megatron.core.models.vision.jepa_video import (
    JepaVideoEncoder,
    RetainedVideoPatches,
    video_mask,
)


@pytest.mark.parametrize("version", ("v1", "v16", "v2"))
def test_dense_video_single_forward_profile(version):
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    options = read_profile(configs / f"levjepa_video_{version}_ci.yaml")
    profile = shared_training.SharedProfile(**options)
    single = replace(profile, reuse_single_forward=True, micro_batch=profile.global_batch)
    with pytest.raises(ValueError, match="single-forward readouts require a dense"):
        replace(single, tensor_parallel=2)


def test_rank_ordered_video_dp_preserves_whole_microbatches():
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    profile = shared_training.SharedProfile(**read_profile(configs / "levjepa_video_v1_ci.yaml"))
    runner = shared_training.SharedTraining.__new__(shared_training.SharedTraining)
    runner.profile = replace(profile, rank_ordered_video_dp=True, micro_batch=2)
    runner.size, runner.epoch_attempts = 11, 2
    for attempt, expected_count in ((0, 8), (1, 3)):
        runner.group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        _, canonical = runner._training_schedule(attempt)
        assert len(canonical) == expected_count
        lanes = []
        for rank in range(4):
            runner.group = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
            _, lane = runner._training_schedule(attempt)
            assert lane == canonical[rank * 2 : (rank + 1) * 2]
            lanes.extend(lane)
        assert lanes == canonical
    with pytest.raises(ValueError, match="rank-ordered DP"):
        replace(runner.profile, distributed_stats=True)


def test_scaling_video_profile():
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    profile = shared_training.SharedProfile(**read_profile(configs / "levjepa_video_v16_ci.yaml"))
    runner = shared_training.SharedTraining.__new__(shared_training.SharedTraining)
    runner.profile = profile
    assert [runner._lr(0, step) for step in (0, 1, 2, 6, 7, 8)] == pytest.approx(
        [0.0001, 0.00025, 0.0004, 0.0004, 0.0002, 0.0]
    )
    assert [(term.spec.kind, term.spec.weight) for term in runner._program().terms] == [
        ("global_to_locals_mse", 1.0),
        ("sigreg_n", 0.06),
    ]
    frames = np.random.default_rng(17).integers(0, 256, (16, 35, 33, 3), dtype=np.uint8)
    sample = SampleKey("clip", "1", "train", "source", "record", "window", 0, 16, 15)
    views = video_views(
        frames,
        sample,
        profile="v16",
        seed=17,
        epoch=0,
        global_size=224,
        local_size=96,
        local_views=6,
    )
    assert [view.key.role for view in views] == [ViewRole.GLOBAL] + [ViewRole.LOCAL] * 6
    assert [len(view.token_ids) for view in views] == [157] + [29] * 6
    assert all(view.readout_position == 0 and view.payload.shape[0] == 16 for view in views)
    assert all(view.key.policy == profile.profile for view in views)


@pytest.mark.parametrize("source_ranks", [True, False])
def test_scaling_video_optimizer_groups(source_ranks):
    from megatron.core.optimizer.emerging_optimizers import _is_muon_excluded

    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    profile = shared_training.SharedProfile(**read_profile(configs / "levjepa_video_v16_ci.yaml"))
    assert profile.muon_source_ranks
    config = SimpleNamespace(
        hidden_size=profile.width,
        num_attention_heads=profile.heads,
        num_layers=profile.layers,
        layernorm_epsilon=1e-6,
    )
    model = shared_training.build_shared_encoder(
        {"profile": profile.profile, "patch_size": profile.patch_size},
        config,
        object(),
        muon_source_ranks=source_ranks,
    )
    for name, param in model.named_parameters():
        source_nonmatrix = source_ranks and name in ("readout", "patch.weight")
        assert _is_muon_excluded(param) == (param.ndim != 2 or source_nonmatrix), name
    for name, param in shared_training._projector(profile).named_parameters():
        assert _is_muon_excluded(param) == (param.ndim != 2), name


def test_scaling_video_stats_draw_locally_and_reduce_before_finalizing(monkeypatch):
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    profile = shared_training.SharedProfile(**read_profile(configs / "levjepa_video_v16_ci.yaml"))
    runner = shared_training.SharedTraining.__new__(shared_training.SharedTraining)
    runner.profile = profile
    runner.device = torch.device("cpu")
    runner.roles = (ViewRole.GLOBAL,) + (ViewRole.LOCAL,) * 6
    program = runner._program()
    runner.coupled = program.terms
    runner.model = SimpleNamespace(projector=None, terms=program.build_terms())
    values = torch.randn(2, 7, profile.projection_width, generator=torch.Generator().manual_seed(9))
    coefficients = {term.spec.name: term.spec.weight for term in program.terms}
    reduced = []

    def reduce_statistics(statistics, group):
        reduced.append((group.rank(), statistics.real.clone()))
        return replace(statistics, real=statistics.real * 0, imaginary=statistics.imaginary * 0)

    monkeypatch.setattr(shared_training, "project_global", lambda projector, views, group: views)
    monkeypatch.setattr(shared_training, "reduce_additive", lambda result, group: result)
    monkeypatch.setattr(shared_training, "reduce_statistics", reduce_statistics)
    losses = []
    for rank in (0, 1, 0):
        runner.group = SimpleNamespace(rank=lambda: rank)
        loss, _, supported = runner._objective(values, coefficients, seed=17)
        assert supported and torch.isfinite(loss)
        losses.append(loss)
    assert [rank for rank, _ in reduced] == [0, 1, 0]
    torch.testing.assert_close(reduced[0][1], reduced[2][1], atol=0, rtol=0)
    assert (reduced[0][1] - reduced[1][1]).abs().max() > 0
    torch.testing.assert_close(torch.stack(losses), losses[0].expand(3), atol=0, rtol=0)


@pytest.mark.parametrize(
    "profile,per_frame", [("v1", False), ("v16", False), ("v2", False), ("v2", True)]
)
def test_video_drop_preserves_patch_ids(profile, per_frame):
    sample = SampleKey("clip", "1", "train", "source", "record", "window", 0, 16, 15)
    key = ViewKey(sample, 1, ViewRole.LOCAL, profile)
    for epoch in (0, 3):
        draw = dict(run_seed=17, epoch=epoch)
        if per_frame:
            expected = tuple(
                patch
                for frame in range(3)
                for patch in key.retain(
                    [(i,) for i in range(frame * 6, (frame + 1) * 6)],
                    2,
                    transform=f"video_drop_frame_{frame}",
                    **draw,
                )
            )
        else:
            count = 6 if profile == "v2" else 4
            expected = key.retain([(i,) for i in range(18)], count, **draw)
        actual = retained_patches(
            key,
            frames=3,
            grid=(2, 3),
            keep=0.25,
            profile=profile,
            seed=17,
            epoch=epoch,
            per_frame=per_frame,
        )
        assert actual == expected


@pytest.mark.parametrize("profile,counts", [("v1", (157, 29)), ("v2", (160, 32))])
def test_reference_profiles(profile, counts):
    torch.manual_seed(17)
    sample = SampleKey("clip", "1", "train", "source", "record", "window", 0, 16, 15)
    key = ViewKey(sample, 0, ViewRole.GLOBAL, profile)
    for grid, count in zip(((14, 14), (6, 6)), counts, strict=True):
        tokens = retained_patches(
            key, frames=16, grid=grid, keep=0.05, profile=profile, seed=17, epoch=0
        )
        assert len(tokens) == len(set(tokens)) == count
    if profile == "v2":
        values = retained_patches(
            key,
            frames=16,
            grid=(6, 6),
            keep=0.05,
            profile=profile,
            seed=17,
            epoch=0,
            per_frame=True,
        )
        assert torch.bincount(torch.tensor(values).flatten() // 36).tolist() == [2] * 16

    config = SimpleNamespace(
        hidden_size=64, num_attention_heads=4, num_layers=2, layernorm_epsilon=1e-6
    )
    model = JepaVideoEncoder(
        config, profile=profile, patch_size=8, attention_window=2, pg_collection=object()
    )
    pixels = torch.randn(4, 3, 16, 16, requires_grad=True)
    retained = (0, 3, 8, 10, 12, 15)
    frames = torch.tensor(retained) // 4
    actual = model.encode_clip(pixels, retained)
    kept = RetainedVideoPatches.from_clip(pixels, retained, 8)
    selected = model(PublicView(key, tuple((index,) for index in retained), kept))
    torch.testing.assert_close(selected.tokens, actual.tokens, atol=0, rtol=0)
    torch.testing.assert_close(selected.readout, actual.readout, atol=0, rtol=0)
    change = torch.zeros_like(pixels)
    change[-1, :, :8] = 3
    perturbed = model.encode_clip(pixels + change, retained)
    torch.testing.assert_close(actual.tokens[:4], perturbed.tokens[:4], atol=0, rtol=0)
    assert (actual.readout - perturbed.readout).norm() > 0
    target = actual.readout[:2].square().sum()
    gradient = torch.autograd.grad(target, pixels)[0]
    packed_gradient = torch.autograd.grad(selected.readout[:2].square().sum(), pixels)[0]
    torch.testing.assert_close(packed_gradient, gradient, atol=0, rtol=0)
    assert gradient[-1].abs().sum() > 0
    if profile == "v2":
        assert gradient[1].count_nonzero() == 0
    single = model.encode_clip(pixels[:1], (0, 1, 2, 3))
    assert single.tokens.shape == (4, 64)
    mask = video_mask(frames, 4, profile=profile, window=2)
    reference = []
    frame_order = (None, *frames.tolist()) if profile == "v1" else (*frames.tolist(), None)
    for query in frame_order:
        row = []
        for k in frame_order:
            if profile == "v1":
                allow = query is None or (k is not None and k <= query)
            else:
                moment = 3 if query is None else query
                allow = k is not None and moment - 2 < k <= moment
            row.append(allow)
        reference.append(row)
    assert mask.tolist() == reference

    other = torch.randn_like(pixels, requires_grad=True)
    second = tuple(reversed(retained))
    expected = model.encode_clip(other, second)
    views = (
        PublicView(key, tuple((i,) for i in retained), pixels),
        PublicView(key, tuple((i,) for i in second), other),
    )
    model.batch_by_shape = True
    batched = model.encode_batch(views)
    for a, b in zip(batched, (actual, expected), strict=True):
        torch.testing.assert_close(a.tokens, b.tokens, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(a.readout, b.readout, atol=1e-5, rtol=1e-4)
    first = model.encode_batch((views[0], PublicView(key, views[1].token_ids, other + 3)))[0]
    torch.testing.assert_close(first.readout, batched[0].readout, atol=0, rtol=0)
    g1 = torch.autograd.grad(batched[0].readout[:2].square().sum(), (pixels, other))
    torch.testing.assert_close(g1[0], gradient, atol=1e-5, rtol=1e-4)
    assert not g1[1].count_nonzero()


@pytest.mark.parametrize("profile", ("v1", "v2"))
def test_compiled_rotary_encoder_matches_eager(profile):
    """Compare retained-token/readout trajectories and every parameter gradient."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(17)
    config = SimpleNamespace(
        hidden_size=64, num_attention_heads=4, num_layers=2, layernorm_epsilon=1e-6
    )
    settings = dict(profile=profile, patch_size=8, attention_window=2, pg_collection=object())
    control = JepaVideoEncoder(config, **settings).to(device=device, dtype=torch.bfloat16)
    candidate = JepaVideoEncoder(config, compile_rope=True, **settings).to(
        device=device, dtype=torch.bfloat16
    )
    candidate.load_state_dict(control.state_dict(), strict=True)
    pixels = torch.randn(4, 3, 16, 16, device=device, requires_grad=True)
    retained = (0, 3, 8, 10, 12, 15)

    def evaluate(model):
        encoding = model.encode_clip(pixels, retained)
        # Nonuniform adjoints exercise both signs of the rotation.
        objective = encoding.tokens[:, ::2].float().sum() + encoding.readout[1::2].float().sum()
        gradients = torch.autograd.grad(objective, (pixels, *model.parameters()))
        return (encoding.tokens, encoding.readout, *gradients)

    expected, actual, replay = evaluate(control), evaluate(candidate), evaluate(candidate)
    for reference, output, repeated in zip(expected, actual, replay, strict=True):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        assert torch.equal(
            output.contiguous().reshape(-1).view(torch.uint8),
            repeated.contiguous().reshape(-1).view(torch.uint8),
        )


@pytest.mark.parametrize("profile", ("v1", "v2"))
def test_reuse_source_pixel_parity(profile):
    frames = np.random.default_rng(17).integers(0, 256, (4, 35, 33, 3), dtype=np.uint8)
    sample = SampleKey("clip", "1", "train", "source", "record", "window", 0, 4, 3)
    options = dict(
        profile=profile,
        seed=17,
        epoch=1,
        global_size=24,
        local_size=16,
        local_views=4,
        patch_size=8,
    )
    for a, b in zip(
        video_views(frames, sample, **options),
        video_views(frames, sample, reuse_source=True, **options),
        strict=True,
    ):
        assert (a.key, a.token_ids, a.coordinates) == (b.key, b.token_ids, b.coordinates)
        torch.testing.assert_close(a.payload, b.payload, atol=0, rtol=0)


@pytest.mark.parametrize("profile", ("v1", "v2"))
@pytest.mark.parametrize("pack_patches", (False, True))
def test_prefetch_preserves_attempt_order_and_view_payloads(
    profile, pack_patches, tmp_path, monkeypatch
):
    class Clips:
        version = "fixed"

        def __len__(self):
            return 5

        def __getitem__(self, index):
            frames = np.random.default_rng(index).integers(0, 256, (4, 20, 24, 3), dtype=np.uint8)
            return ("clip", index), frames, tuple(range(4))

    monkeypatch.setattr(shared_training, "ClipDataset", lambda *args, **kwargs: Clips())
    configs = Path(__file__).resolve().parents[3] / "examples" / "jepa" / "configs"
    variant = "patches" if pack_patches else "prefetch"
    options = read_profile(configs / f"levjepa_video_{profile}_bf16_{variant}_candidate.yaml")
    options.update(
        epochs=3,
        updates=None,
        micro_batch=2,
        global_batch=4,
        frames=4,
        stride=1,
        patch_size=8,
        global_size=16,
        local_size=8,
    )
    config = shared_training.SharedProfile(**options)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    reference = shared_training.SharedTraining(
        manifest,
        replace(config, prefetch_video_views=False, pack_video_patches=False, view_threads=0),
    )
    candidate = shared_training.SharedTraining(manifest, config)
    try:
        for runner in (reference, candidate):
            runner.group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
            runner.device = torch.device("cpu")
        for attempt in (0, 1, 3, 4, 5):
            epoch, local = reference._training_schedule(attempt)
            expected = reference._training_batches(attempt, epoch, local, 2, reference.device)
            actual = candidate._prefetched_training_batches(attempt, epoch, local, 2)
            for a, b in zip(actual, expected, strict=True):
                assert (a.samples, a.queries) == (b.samples, b.queries)
                for x, y in zip(a.views, b.views, strict=True):
                    assert (x.key, x.token_ids, x.coordinates) == (
                        y.key,
                        y.token_ids,
                        y.coordinates,
                    )
                    if pack_patches:
                        size = config.patch_size
                        expected = torch.stack(
                            [
                                y.payload[frame]
                                .narrow(1, row * size, size)
                                .narrow(2, col * size, size)
                                .flatten()
                                for frame, row, col in y.coordinates
                            ]
                        )
                        torch.testing.assert_close(x.payload.pixels, expected, atol=0, rtol=0)
                        assert x.payload.positions.tolist() == [list(row) for row in y.coordinates]
                    else:
                        torch.testing.assert_close(x.payload, y.payload, atol=0, rtol=0)
        assert candidate._pending_views is None
    finally:
        candidate.prefetch_pool.shutdown(cancel_futures=True)
        candidate.transform_pool.shutdown(cancel_futures=True)
