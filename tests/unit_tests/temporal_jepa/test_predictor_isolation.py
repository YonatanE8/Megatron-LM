# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Perturb future evidence through the real reader-side view, JEPA and fused predictor."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.model import JointEmbeddingModel, Predictor
from megatron.core.models.jepa.packing import SegmentedTokens
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.temporal_data.features import coordinates, materialize
from megatron.temporal_data.patches import PatchPolicy
from megatron.temporal_data.views import ViewPolicy, make_views
from tests.unit_tests.temporal_jepa.test_views import timeline
from tests.unit_tests.test_utilities import Utils


def inputs(future, *, hidden=0, visible=0, neighbor=0):
    ticks = [0, 4, 12, 20, 30, 40, *future]
    ids = [1, 3, 1, 1, 3, 2, *([1] * len(future))]
    batch, ch, stats = timeline(ticks, ids)
    ch[2] = replace(ch[2], role="known_future")
    p = ViewPolicy(
        PatchPolicy({i: 10 for i in ch}, 2, 24),
        mode="future",
        future_cells=((0, 1), (10, 1)),
        teacher_subpatch_cap=3,
    )
    e = batch.events
    e.available_time_us[e.event_time_us == 30] = 70
    e.available_time_us[e.channel_id == 2] = 0
    e.value[e.channel_id == 2] += hidden
    e.value[e.event_time_us == 30] += hidden
    e.flag_value[e.event_time_us == 20] = bool(hidden)
    e.value[(e.channel_id == 1) & (e.event_time_us >= 40)] += hidden
    e.value[e.event_time_us == 0] += visible
    e.value[:] += neighbor
    v = make_views(batch, ch, p, seed=37)

    def stream(index):
        return EncodedViewInput.from_numpy(
            materialize(batch, index, ch, stats, p.patches, [5, 20]), "cuda"
        )

    geom, cids, _ = coordinates(v.queries, ch, [5, 20])
    q = torch.tensor(
        np.column_stack((geom, np.log1p(v.queries[:, 2]), np.eye(3)[cids])),
        device="cuda",
        dtype=torch.float32,
    )
    return stream(v.context), q, stream(v.teacher), v


@pytest.mark.parametrize("layout", ["dense", "thd"])
def test_fixed_query_predictions_survive_future_and_neighbor_perturbation(layout):
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        torch.manual_seed(17)
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            hidden_dropout=0,
            attention_dropout=0,
            bf16=True,
            params_dtype=torch.bfloat16,
            attention_backend=AttnBackend.fused,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        spec = get_bert_layer_with_transformer_engine_spec()
        factory = partial(
            TemporalEncoder,
            cfg,
            spec,
            slot_dim=12,
            geometry_dim=8,
            channels=3,
            modalities=2,
            pg_collection=pg,
        )
        model = (
            JointEmbeddingModel(
                cfg,
                factory,
                Predictor(cfg, spec, encoder_width=64, query_width=9, pg_collection=pg),
                pg_collection=pg,
            )
            .cuda()
            .eval()
        )
        model.online.bfloat16()
        model.predictor.bfloat16()
        model.initialize_from_online()

        @torch.no_grad()
        def run(a, b):
            x, q, t, plan = a
            if layout == "thd":
                bx, bq, bt, _ = b
                x = EncodedViewInput.concatenate([x, bx], layout)
                t = EncodedViewInput.concatenate([t, bt], layout)
                q = SegmentedTokens(torch.cat([q, bq]), (len(q), len(bq)), layout)
            pred, target = model(x, q, t)
            return pred[:2], target[: len(plan.teacher.keys)]

        anchor = inputs([40, 41])
        other = inputs([40, 51], neighbor=7)
        y, z = run(anchor, other)
        for future, hidden in [([40, 41], 10), ([40, 41, 51], 10), ([], 20)]:
            perturbed = inputs(future, hidden=hidden)
            np.testing.assert_array_equal(anchor[3].queries, perturbed[3].queries)
            result, target = run(perturbed, inputs([40, 51], neighbor=300))
            torch.testing.assert_close(result, y, rtol=0, atol=0)
            assert len(result) == 2
            if future == [40, 41]:
                assert not torch.equal(z, target)
            if not future:
                assert len(target) == len(perturbed[3].prediction_rows) == 0
        varied, _ = run(inputs([40, 41], visible=10), other)
        assert not torch.equal(y, varied)
        x, q, t, plan = anchor
        changed_q = q.clone()
        changed_q[1, 0] += 20
        altered, _ = run((x, changed_q, t, plan), other)
        assert not torch.equal(y[0], altered[0]), "oracle requires nonzero cross-query attention"
    finally:
        Utils.destroy_model_parallel()
