# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X10: source crop coordinates and grouped versus per-crop Core execution."""

from unittest.mock import patch

import numpy as np
import torch

from examples.jepa.image_views import ImageCrop, image_views, transform
from megatron.core.models.jepa.multiview import SampleKey
from megatron.core.models.vision.jepa_image import JepaImageEncoder
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_multicrop_encoder():
    ramp = np.zeros((32, 32, 3), dtype=np.uint8)
    ramp[..., 0] = np.arange(32)[:, None]
    ramp[..., 1] = np.arange(32)[None, :]
    crops = [(3, 4), (8, 9)]
    for left, top in crops:
        image = transform(ramp, ImageCrop(left, top, left + 16, top + 16), 16, normalize=False)
        torch.testing.assert_close((image[:, 0, 0] * 255).round(), torch.tensor([top, left, 0.0]))
    sample = SampleKey("fixture", "1", "train", "image", "image", "image", 0, 1, 1)
    views = image_views(ramp, sample, seed=17, epoch=0, global_size=32, local_size=16, patch_size=8)
    assert len({view.coordinates for view in views}) > 2
    reused = image_views(
        ramp,
        sample,
        seed=17,
        epoch=0,
        global_size=32,
        local_size=16,
        patch_size=8,
        reuse_source=True,
    )
    for actual, expected in zip(reused, views, strict=True):
        assert (actual.key, actual.coordinates) == (expected.key, expected.coordinates)
        torch.testing.assert_close(actual.payload, expected.payload, atol=0, rtol=0)
    from dataclasses import replace

    Utils.initialize_model_parallel(1, 1)
    try:
        views = tuple(replace(view, payload=view.payload.cuda()) for view in views)
        model_parallel_cuda_manual_seed(17)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        model = JepaImageEncoder(
            config,
            get_vit_layer_with_transformer_engine_spec(),
            patch_size=8,
            base_grid=(4, 4),
            pg_collection=groups,
        ).cuda()
        normal = tuple(model(view) for view in views)
        normal_grad = torch.autograd.grad(
            sum(view.readout[:3].square().sum() for view in normal), tuple(model.parameters())
        )
        with (
            torch.no_grad(),
            patch.object(model, "encode_images", wraps=model.encode_images) as run,
        ):
            prepass = model.encode_by_shape(views)
            assert run.call_count == len({view.payload.shape for view in views})
        assert not model.batch_by_shape
        model.batch_by_shape = True
        grouped = model.encode_batch(views)
        grouped_grad = torch.autograd.grad(
            sum(view.readout[:3].square().sum() for view in grouped), tuple(model.parameters())
        )
        for expected, actual, cached in zip(normal, grouped, prepass, strict=True):
            torch.testing.assert_close(actual.tokens, expected.tokens, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(actual.readout, expected.readout, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(cached.readout, expected.readout, atol=1e-5, rtol=1e-4)
        for expected, actual in zip(normal_grad, grouped_grad, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        _, probe = model.encode_images(views[0].payload.unsqueeze(0), probe=True)
        assert probe.shape == (1, 128)
        assert torch.isfinite(probe).all()
    finally:
        Utils.destroy_model_parallel()
