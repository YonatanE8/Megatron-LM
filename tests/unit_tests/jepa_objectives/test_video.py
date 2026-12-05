# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X11: version-specific token counts, causal edges and gradient isolation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.jepa.video_views import retained_patches, video_views
from megatron.core.models.jepa.multiview import PublicView, SampleKey, ViewKey, ViewRole
from megatron.core.models.vision.jepa_video import JepaVideoEncoder, video_mask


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
    change = torch.zeros_like(pixels)
    change[-1, :, :8] = 3
    perturbed = model.encode_clip(pixels + change, retained)
    torch.testing.assert_close(actual.tokens[:4], perturbed.tokens[:4], atol=0, rtol=0)
    assert (actual.readout - perturbed.readout).norm() > 0
    target = actual.readout[:2].square().sum()
    gradient = torch.autograd.grad(target, pixels)[0]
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
