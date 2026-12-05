# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X12: independent event access bounds and per-token visibility."""

from dataclasses import replace

import numpy as np
import torch

from examples.jepa.temporal_views import temporal_views
from megatron.core.models.jepa.multiview import SampleKey
from megatron.core.models.timeseries.encoder import prefix_attention_mask
from megatron.temporal_data.patches import PatchPolicy
from megatron.temporal_data.schema import ChannelSpec, EventBatch, TemporalBatch, Window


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

    def views(events):
        return temporal_views(
            TemporalBatch(window, events),
            sample,
            channels,
            {},
            policy,
            [1],
            seed=17,
            epoch=0,
            global_keep=(1,),
            local_keep=(0.5, 0.5),
            causal=True,
            future=((5, 0),),
            schedule_stop=24,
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
