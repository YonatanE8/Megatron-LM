# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Real sparse all-to-all and reduce-scatter gradients on fixed context-parallel groups."""

import numpy as np
import torch

from megatron.core.models.jepa.context import (
    ContextLayout,
    align_context_targets,
    pool_context,
    route_rows,
)
from megatron.core.models.timeseries.encoder import EncodedViewInput
from megatron.core.models.timeseries.heads import TemporalHead
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_cp_query_routing_counts_and_pooling():
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        group, dev = pg.cp, torch.device("cuda", torch.cuda.current_device())
        assert group.size() == 2
        src = ContextLayout(7, group, dev)
        dst = ContextLayout(9, group, dev)
        rank = group.rank()
        expected_partition = [0, 1, 6, 7] if rank == 0 else [2, 3, 4, 5]
        np.testing.assert_array_equal(src.indices.cpu(), expected_partition)
        global_rows = torch.arange(7, dtype=torch.float32, device=dev)[:, None]
        local = src.index(global_rows).detach().requires_grad_()
        received = route_rows(local, src, [0, 0, 2, 6], dst, [3, 4, 6, 3])
        expected = [0, 0, 2, 6] if rank == 1 else []
        assert received.flatten().tolist() == expected
        received.sum().backward()
        expected_grad = torch.tensor([2.0, 0, 1, 0, 0, 0, 1], device=dev)[:, None]
        torch.testing.assert_close(local.grad, src.index(expected_grad), rtol=0, atol=0)
        local.grad = None
        pooled = pool_context(local, src)
        torch.testing.assert_close(pooled, torch.tensor([[3.0]], device=dev))
        # The label lives on CP zero. A connected empty loss on the other owner must complete.
        loss = pooled.square().sum() if rank == 0 else pooled[:0].sum()
        loss.backward()
        expected_grad = torch.full_like(global_rows, 6 / 7)
        torch.testing.assert_close(local.grad, src.index(expected_grad))
        # Query 1 lies on rank one in a 2+7 layout; its evidence rows 0/1 both live on rank zero.
        mapping = tuple(torch.tensor(a, device=dev) for a in ([1, 4], [0, 1, 6], [0, 0, 1]))
        target, (pred, rows, owners) = align_context_targets(
            local.detach(), mapping, 2, 7, 7, group
        )
        if rank == 1:
            assert target.flatten().tolist() == [0, 1, 6]
            assert owners.tolist() == [0, 0, 1]
            assert pred.tolist() == [0, 3]
        else:
            assert len(target) == len(pred) == len(owners) == 0
        assert rows.tolist() == list(range(len(target)))
    finally:
        Utils.destroy_model_parallel()


def test_cp_token_head_owns_each_requested_label_once():
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        device = torch.device("cuda", torch.cuda.current_device())
        config = TransformerConfig(num_layers=1, hidden_size=2, num_attention_heads=1)

        class Slots(torch.nn.Module):
            def forward(self, view):
                return view.slots

        head = TemporalHead(
            config,
            Slots(),
            mode="full",
            granularity="token",
            outputs=1,
            horizon_width=0,
            pg_collection=pg,
        ).to(device)
        with torch.no_grad():
            head.head.weight.copy_(torch.tensor([[2.0, -1.0]], device=device))
            head.head.bias.fill_(3.0)
        values = torch.arange(14, dtype=torch.float32, device=device).reshape(7, 2).requires_grad_()
        ids = torch.arange(7, device=device)
        prefix = EncodedViewInput(values, values, ids, ids)
        for queries in ([0, 3, 6, 3], [0, 6]):
            values.grad = None
            rows = torch.tensor(queries, device=device)
            positions, _ = ContextLayout(7, pg.cp, device).owned_token_rows(rows)
            result = head(prefix, token_rows=rows)
            # In a 7-of-8 zigzag partition rank zero owns 0,1,6 and rank one 2..5.
            owned = [i for i, r in enumerate(queries) if (r in (0, 1, 6)) == (pg.cp.rank() == 0)]
            assert positions.tolist() == owned
            expect = [queries[i] for i in owned]
            torch.testing.assert_close(
                result.flatten(), (2 * values[:, 0] - values[:, 1] + 3)[expect]
            )
            result.sum().backward()
            grad = torch.zeros_like(values)
            for r in expect:
                grad[r] += grad.new_tensor([2, -1])
            torch.testing.assert_close(values.grad, grad)
    finally:
        Utils.destroy_model_parallel()
