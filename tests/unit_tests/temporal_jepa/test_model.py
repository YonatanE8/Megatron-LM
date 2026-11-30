# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Latent arithmetic, EMA and real bidirectional encoder tests."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from examples.timeseries.callbacks import MomentumCallback
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.loss import Alignment, latent_loss_sum, representation_metrics
from megatron.core.models.jepa.model import JointEmbeddingModel, Predictor
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_masked_latent_sums_match_independent_reference():
    pred = torch.tensor([[1.0], [3.0], [3.0], [3.0], [float("nan")]], requires_grad=True)
    target = torch.tensor([[0.0], [0.0], [0.0], [0.0], [float("nan")]])
    idx = torch.arange(4)
    total, count, _ = latent_loss_sum(pred, target, (idx, idx, idx))
    assert (total.item(), count.item()) == (10.0, 4)
    total.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[1.0], [1.0], [1.0], [1.0], [0.0]]))
    empty = idx[:0]
    total, count, _ = latent_loss_sum(pred, target, (empty, empty, empty))
    assert total.requires_grad and total.item() == 0 and count.item() == 0
    # Two teacher subpatches, one eligible future cell.
    pooled, count, _ = latent_loss_sum(
        torch.tensor([[5.0]]),
        torch.tensor([[1.0], [7.0]]),
        (idx[:1], idx[:2], torch.zeros(2, dtype=torch.long)),
    )
    assert float(pooled) == 1.0 and int(count) == 1
    r = torch.tensor([[-3.0], [1.0], [2.0]], requires_grad=True)
    groups = torch.tensor([0, 0, 1])
    total, count, _ = latent_loss_sum(
        r, torch.zeros_like(r), (idx[:3], idx[:3], idx[:3]), grouped_terms=[(0.5, groups, 2)]
    )
    assert total.item() == 8 and count.item() == 3
    total.backward()
    torch.testing.assert_close(r.grad, torch.tensor([[-1.5], [0.5], [1.5]]))


def test_alignment_checks_segment_identity():
    q = np.array([[11, 0, 1, 0], [12, 0, 1, 0]])
    teacher = q[::-1]
    a = Alignment.from_keys(q, teacher, [0, 1], [1, 0])
    np.testing.assert_array_equal(a.teachers, [1, 0])
    for indices in ([0, 1], [-1, 0], [0, 2]):
        with pytest.raises(ValueError):
            Alignment.from_keys(q, teacher, [0, 1], indices)
    with pytest.raises(ValueError, match="duplicate"):
        Alignment.from_keys(q, np.vstack((q, q)), [0], [0])


def test_participation_ratio():
    assert representation_metrics(torch.ones(8, 2))[0].item() == 0
    assert representation_metrics(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))[0].item() == 1
    assert (
        representation_metrics(torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]))[
            0
        ].item()
        == 2
    )


def test_latent_alignment_and_teacher_isolation():
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=4,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        spec = get_bert_layer_with_transformer_engine_spec()
        enc = partial(
            TemporalEncoder,
            config,
            spec,
            slot_dim=4,
            geometry_dim=3,
            channels=2,
            modalities=1,
            pg_collection=pg,
        )
        predictor = Predictor(config, spec, encoder_width=16, query_width=3, pg_collection=pg)
        model = JointEmbeddingModel(config, enc, predictor, pg_collection=pg).cuda()
        model.initialize_from_online()
        model.train()
        assert not model.target_ema.training
        x = EncodedViewInput(
            torch.randn(3, 1, 4, device="cuda"),
            torch.randn(3, 3, device="cuda"),
            torch.tensor([0, 1, 0], device="cuda"),
            torch.zeros(3, dtype=torch.long, device="cuda"),
        )
        q = torch.randn(2, 3, device="cuda")
        pred, target = model(x, q, x)
        torch.testing.assert_close(target, model.online(x))
        changed = EncodedViewInput(x.slots + 2, x.geometry, x.channel, x.modality)
        replay, new_target = model(x, q, changed)
        torch.testing.assert_close(pred, replay, rtol=0, atol=0)
        assert not torch.equal(target, new_target)
        assert not target.requires_grad
        pred.sum().backward()
        assert all(p.grad is None for p in model.target_ema.parameters())
        # The generic model also accepts a discrete-vector frontend with no temporal adapter.
        linear = JointEmbeddingModel(
            config, lambda: nn.Linear(5, 16), predictor, pg_collection=pg, momentum=0.75
        ).cuda()
        with torch.no_grad():
            linear.online.weight.fill_(2)
        linear.initialize_from_online()
        with torch.no_grad():
            linear.online.weight.fill_(6)
        features = torch.randn(3, 5, device="cuda")
        linear(features, q, features)
        assert linear.committed_updates.item() == 0
        linear.update_after_success()
        torch.testing.assert_close(
            linear.target_ema.weight, torch.full_like(linear.online.weight, 3)
        )
        assert linear.committed_updates.item() == 1
    finally:
        Utils.destroy_model_parallel()


def test_linear_ema_on_tied_weights_and_persistent_buffers():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([2.0]))
            self.alias = self.weight
            self.register_buffer("generation", torch.tensor(0))
            self.register_buffer("scratch", torch.tensor([0.0]), persistent=False)

    cfg = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
    model = JointEmbeddingModel(
        cfg,
        Tied,
        None,
        pg_collection=object(),
        momentum={"version": 1, "start": 0.5, "end": 0.75, "updates": 1},
    )
    model.initialize_from_online()
    with torch.no_grad():
        model.online.weight.fill_(6.0)
        model.online.generation.fill_(3)
        model.online.scratch.fill_(9.0)
    model.update_after_success()
    assert float(model.target_ema.weight) == 4.0
    assert model.target_ema.alias is model.target_ema.weight
    assert int(model.target_ema.generation) == 3
    assert float(model.target_ema.scratch) == 0
    model.initialize_from_online()
    model.update_after_success()
    assert float(model.target_ema.weight) == 4.5
    assert int(model.committed_updates) == 2
    with pytest.raises(ValueError, match="independent"):
        JointEmbeddingModel(cfg, lambda: model.online, None, pg_collection=object())


def test_teacher_bootstrap_uses_post_sync_online_parameters():
    Utils.initialize_model_parallel(1, 1)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
        torch.manual_seed(43 + pg.dp.rank())
        model = JointEmbeddingModel(cfg, lambda: nn.Linear(4, 4), None, pg_collection=pg).cuda()
        target_before = model.target_ema.weight.clone()
        with torch.no_grad():
            for param in model.online.parameters():
                torch.distributed.broadcast(
                    param, torch.distributed.get_global_rank(pg.dp, 0), group=pg.dp
                )
            model.target_ema.weight.copy_(target_before).add_(7)
        MomentumCallback().on_train_start(SimpleNamespace(model=[model]))
        assert int(model.committed_updates) == 0
        for (_, online), (_, target) in zip(
            model.online.named_parameters(), model.target_ema.named_parameters(), strict=True
        ):
            torch.testing.assert_close(target, online, rtol=0, atol=0)
        assert not model.target_ema.weight.requires_grad
    finally:
        Utils.destroy_model_parallel()


def test_teacher_rejects_equal_local_shapes_at_different_global_offsets():
    from types import SimpleNamespace

    from megatron.core.dist_checkpointing import ShardedTensor

    class Partition(nn.Linear):
        def sharded_state_dict(self, metadata):
            return {
                "weight": ShardedTensor.from_rank_offsets(
                    "weight", self.weight, (0, self.offset, 2)
                )
            }

    config = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
    model = JointEmbeddingModel(
        config, lambda: Partition(4, 4, bias=False), None, pg_collection=SimpleNamespace(dp_cp=None)
    )
    model.online.offset, model.target_ema.offset = 0, 1
    with pytest.raises(ValueError, match="global offsets differ"):
        model.initialize_from_online()


def test_external_model_provider_resolves_predictor_dropout_independently():
    from dataclasses import replace

    from examples.timeseries.benchmark import CapturedWindows
    from examples.timeseries.pretrain_jepa import Pretraining

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        data = CapturedWindows("high", 4, 1, 17)
        data.cfg = replace(
            data.cfg,
            layers=2,
            width=16,
            heads=2,
            predictor_width=8,
            predictor_heads=2,
            predictor_layers=1,
            predictor_attention_dropout=0.25,
            predictor_hidden_dropout=0.35,
        )
        cfg = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=2,
            attention_dropout=0.1,
            hidden_dropout=0.15,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        model = Pretraining(data).model_provider(config=cfg, pg_collection=pg).cuda()
        model.initialize_from_online()
        model.train()
        assert (
            model.online.config.hidden_dropout == 0.15
            and model.online.config.attention_dropout == 0.1
        )
        assert (
            model.predictor.config.hidden_dropout == 0.35
            and model.predictor.config.attention_dropout == 0.25
        )
        assert not any(m.training for m in model.target_ema.modules())
    finally:
        Utils.destroy_model_parallel()
