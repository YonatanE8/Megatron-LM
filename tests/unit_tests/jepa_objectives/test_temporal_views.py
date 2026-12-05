# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X12: independent event access bounds and per-token visibility."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from examples.jepa.shared_training import build_shared_encoder
from examples.jepa.temporal_views import prepare_prefix, temporal_views
from megatron.core.models.jepa.multiview import PublicView, SampleKey, ViewKey, ViewRole
from megatron.core.models.timeseries.encoder import (
    EncodedViewInput,
    PrefixInput,
    prefix_attention_mask,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.temporal_data.patches import PatchPolicy
from megatron.temporal_data.schema import ChannelSpec, EventBatch, TemporalBatch, Window
from tests.unit_tests.test_utilities import Utils


def test_same_span_asof():
    def vector(values):
        return np.asarray(values, dtype="<i8")

    window = Window("data", "entity", "", "record", "sample", 0, 20, 19, "train")
    available = vector((1, 14, 12, 20, 10, 21))
    ticks = vector((1, 4, 12, 18, 22, 23))
    channels = {
        i: ChannelSpec(i, 0, str(i), "1", "binary", "event", role, str(i), "s")
        for i, role in enumerate(("target", "known_future"))
    }
    known = np.ones((6, 1), dtype=bool)
    data = EventBatch(
        ticks,
        vector((0, 0, 0, 0, 1, 1)),
        vector(range(6)),
        available,
        np.ones(6, dtype=bool),
        np.ones(6, dtype=bool),
        np.asarray((0, 1, 1, 1, 0, 1), dtype="<f4"),
        known,
        known.copy(),
    )
    sample = SampleKey.from_temporal_window(window, "same")
    policy = PatchPolicy({0: 8, 1: 8}, 4, 16)
    original = TemporalBatch(window, data)
    cached = prepare_prefix(original, channels, {}, policy, [1], schedule_stop=24)

    def views(events, *, causal=True, reuse_features=False, prepared_prefix=None, epoch=0):
        return temporal_views(
            original if events is data else TemporalBatch(window, events),
            sample,
            channels,
            {},
            policy,
            [1],
            seed=17,
            epoch=epoch,
            global_keep=(1,),
            local_keep=(0.5, 0.5),
            causal=causal,
            future=((5, 0),),
            schedule_stop=24,
            reuse_features=reuse_features,
            prepared_prefix=prepared_prefix,
        )

    before = views(data)
    changed = data.value.copy()
    changed[[3, 5]] = 0
    flags = data.flag_value.copy()
    flags[[3, 5]] = False
    after = views(replace(data, value=changed, flag_value=flags))
    assert before.queries == after.queries
    assert before.views[0].visibility == (14, 12, 10)
    for lhs, rhs in zip(before.views, after.views, strict=True):
        assert lhs.token_ids == rhs.token_ids
        assert torch.equal(lhs.payload.encoded.slots, rhs.payload.encoded.slots)
        assert torch.equal(lhs.payload.encoded.geometry, rhs.payload.encoded.geometry)
    changed[0] = 1
    positive = views(replace(data, value=changed))
    assert not torch.equal(
        before.views[0].payload.encoded.slots, positive.views[0].payload.encoded.slots
    )
    expected = [
        [False, False, False, True],
        [True, False, False, True],
        [True, True, False, True],
        [False, False, False, False],
    ]
    assert (
        prefix_attention_mask(before.views[0].visibility, 19, device="cpu")[0, 0].tolist()
        == expected
    )
    for causal in (False, True):
        for epoch in range(8):
            dense = views(data, causal=causal, epoch=epoch)
            variants = (
                views(data, causal=causal, reuse_features=True, epoch=epoch),
                views(data, causal=causal, prepared_prefix=cached, epoch=epoch),
            )
            for variant in variants:
                assert dense.queries == variant.queries
                for left, right in zip(dense.views, variant.views, strict=True):
                    assert left.key == right.key and left.token_ids == right.token_ids
                    assert left.visibility == right.visibility
                    for field in ("slots", "geometry", "channel", "modality"):
                        assert torch.equal(
                            getattr(left.payload.encoded, field),
                            getattr(right.payload.encoded, field),
                        ), field
    with pytest.raises(ValueError, match="current batch and schedule cutoff"):
        views(replace(data, value=changed), prepared_prefix=cached)


@pytest.mark.parametrize("mode", ["lejepa_temporal", "levjepa_temporal"])
def test_batched_temporal_isolation(mode):
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        device = torch.device("cuda", torch.cuda.current_device())
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            params_dtype=torch.bfloat16,
            bf16=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=False,
        )
        description = {
            "profile": mode,
            "patch_size": 16,
            "image_size": 64,
            "features": {
                "slots": 4,
                "period_minutes": [1, 4, 16, 64],
                "registry": {"flags": [], "channels": [{"modality_id": 0}]},
                "normalizer": {"0": {"scale": 1}},
            },
        }
        groups = ProcessGroupCollection.use_mpu_process_groups()
        encoder = build_shared_encoder(description, config, groups, shape_batching=True).to(
            device=device, dtype=torch.bfloat16
        )
        sample = SampleKey("synthetic", "1", "train", "src", "record", "window", 0, 40, 40)
        views = []
        for index, ticks in enumerate(((5, 10, 20, 40), (6, 6, 19, 35))):
            payload = EncodedViewInput(
                torch.randn(4, 4, 4, device=device, requires_grad=True),
                torch.randn(4, 12, device=device),
                torch.zeros(4, device=device, dtype=torch.int64),
                torch.zeros(4, device=device, dtype=torch.int64),
            )
            views.append(
                PublicView(
                    ViewKey(sample, index, ViewRole.GLOBAL, mode),
                    tuple((t,) for t in range(4)),
                    PrefixInput(payload, ticks, 40),
                )
            )
        dense = encoder(views[0])
        grouped, _ = encoder.encode_batch(views)
        torch.testing.assert_close(grouped.tokens, dense.tokens, atol=0.02, rtol=0.02)
        torch.testing.assert_close(grouped.readout, dense.readout, atol=0.02, rtol=0.02)
        neighbor = views[1].payload
        perturbed = replace(
            views[1],
            payload=replace(
                neighbor, encoded=replace(neighbor.encoded, slots=neighbor.encoded.slots + 10)
            ),
        )
        first, _ = encoder.encode_batch((views[0], perturbed))
        torch.testing.assert_close(first.tokens, grouped.tokens, atol=0, rtol=0)
        gradient = torch.autograd.grad(
            grouped.readout[:4].float().square().sum(),
            [view.payload.encoded.slots for view in views],
        )
        assert gradient[0].count_nonzero() > 0
        assert gradient[1].count_nonzero() == 0
    finally:
        Utils.destroy_model_parallel()
