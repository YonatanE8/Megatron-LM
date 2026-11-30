# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify the actual backwards message for fixed-size frozen/full pipeline receives."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from examples.timeseries.transport import PipelineMetadata
from megatron.core.models.timeseries.encoder import EncodedViewInput
from megatron.core.models.timeseries.heads import PipelineTemporalHead, supervised_loss_sum
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("mode", ["frozen", "full"])
def test_pipeline_returns_gradient_for_every_microbatch(mode):
    Utils.initialize_model_parallel(1, 2)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        set_timeout = getattr(dist, "set_timeout", None)
        if set_timeout is None:
            set_timeout = dist.distributed_c10d._set_pg_timeout
        set_timeout(timedelta(seconds=120), pg.pp)
        stage = pg.pp.rank()
        peer = dist.get_global_rank(pg.pp, 1 - stage)
        device = torch.device("cuda", torch.cuda.current_device())
        w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        ctx = torch.arange(6, device=device, dtype=torch.float32).view(3, 2)
        query = torch.tensor([[3.0, 4.0]], device=device)
        prefix = EncodedViewInput(
            ctx,
            ctx,
            torch.arange(3, device=device),
            torch.zeros(3, dtype=torch.long, device=device),
        )
        config = TransformerConfig(num_layers=2, hidden_size=2, num_attention_heads=1)
        enc = nn.Linear(2, 2, bias=False, device=device)
        with torch.no_grad():
            enc.weight.copy_(w)
        if stage == 0:
            enc.embedding = nn.Module()
            enc.embedding.channel = nn.Embedding(1, 2, device=device)
            with torch.no_grad():
                enc.embedding.channel.weight.copy_(query)
        head = PipelineTemporalHead(
            config,
            enc,
            mode=mode,
            granularity="forecast",
            outputs=1,
            horizon_width=1,
            pg_collection=pg,
            capacity=4,
            num_channels=1,
        ).cuda()
        if stage:
            with torch.no_grad():
                head.head.weight.fill_(1)
                head.head.bias.zero_()
        for valid in (False, True):
            head.zero_grad(set_to_none=True)
            if stage == 0:
                values = torch.cat((ctx, torch.zeros_like(query))).reshape(4, 1, 2).clone()
                assert values._base is None
                dist.send(values, peer, group=pg.pp)
                grad = torch.empty_like(values)
                dist.recv(grad, peer, group=pg.pp)
                expected = torch.zeros_like(values)
                if valid and mode == "full":
                    expected[:3, 0] = w.sum(dim=0) / 3
                torch.testing.assert_close(grad, expected)
            else:
                rx = torch.empty((4, 1, 2), device=device)
                dist.recv(rx, peer, group=pg.pp)
                rx.requires_grad_()
                head.set_input_tensor([rx])
                pred = head(
                    prefix,
                    torch.zeros(1, dtype=torch.long, device=device),
                    torch.ones(1, 1, device=device),
                )
                total, count, _ = supervised_loss_sum(
                    pred,
                    torch.zeros(1, device=device),
                    torch.tensor([valid], device=device),
                    "forecast",
                )
                total.backward()
                assert int(count) == int(valid)
                if mode == "full":
                    torch.testing.assert_close(
                        head.query_channel.weight.grad, torch.full_like(query, int(valid))
                    )
                assert rx.grad is not None
                dist.send(rx.grad.contiguous(), peer, group=pg.pp)
    finally:
        Utils.destroy_model_parallel()


def test_pipeline_metadata_orders_empty_and_replayed_windows():
    Utils.initialize_model_parallel(1, 2)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        pipe = PipelineMetadata(pg.pp, ((torch.int64, 1), (torch.float32, 2)))
        for i in (2**53 + 7, None, 2**53 + 7, 13):
            expected = torch.tensor([0 if i is None else i], dtype=torch.long)
            q = (
                torch.zeros((0, 3))
                if i is None
                else torch.arange(6, dtype=torch.float32).reshape(2, 3)
            )
            if pg.pp.rank() == 0:
                pipe.send(i, (expected, q))
            else:
                identifier, query = pipe.receive(i)
                torch.testing.assert_close(identifier, expected, rtol=0, atol=0)
                torch.testing.assert_close(query, q, rtol=0, atol=0)
        pipe.close()
    finally:
        Utils.destroy_model_parallel()
