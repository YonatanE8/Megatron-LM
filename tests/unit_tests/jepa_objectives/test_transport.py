# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X21/X22 preflight transport properties using real two-stage and CP2 groups."""

import pytest
import torch
import torch.distributed as dist

from megatron.core.models.jepa.context import document_causal_edges, owned_document_means
from megatron.core.models.jepa.pipeline import MultiviewEnvelope
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils


def test_pipeline_multiview_transport():
    Utils.initialize_model_parallel(1, 2)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().pp
        device = torch.device("cuda", torch.cuda.current_device())
        peer = dist.get_global_rank(group, 1 - group.rank())
        layout = MultiviewEnvelope((4, 4, 3), 2)
        copies = (torch.ones(2, 2, device=device), 2 * torch.ones(3, 2, device=device))
        for sizes, local_only in (((2, 3, 0), False), ((2, 3, 0), True)):
            if group.rank() == 0:
                streams = [x.clone().requires_grad_() for x in (*copies, copies[0][:0])]
                sent, lengths = layout.pack(streams)
                assert lengths == sizes
                dist.send(sent.detach().contiguous(), peer, group=group)
                gradient = torch.empty_like(sent)
                dist.recv(gradient, peer, group=group)
                sent.backward(gradient)
                expected = torch.zeros_like(streams[0]) if local_only else 2 * streams[0]
                torch.testing.assert_close(streams[0].grad, expected)
                torch.testing.assert_close(streams[1].grad, 6 * streams[1])
                assert streams[2].grad.shape == (0, 2)
            else:
                data = torch.empty(11, 1, 2, device=device)
                dist.recv(data, peer, group=group)
                data.requires_grad_()
                first, second, empty = layout.unpack(data, sizes)
                loss = (
                    (0 if local_only else first.square().sum())
                    + 3 * second.square().sum()
                    + empty.sum()
                )
                loss.backward()
                dist.send(data.grad.contiguous(), peer, group=group)
        with pytest.raises(ValueError, match="preflight"):
            layout.pack((torch.zeros(5, 2), torch.zeros(3, 2), torch.zeros(0, 2)))
    finally:
        Utils.destroy_model_parallel()


def test_context_readout_ownership():
    Utils.initialize_model_parallel(1, 1, context_parallel_size=2)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        device = torch.device("cuda", torch.cuda.current_device())
        # The first readout owner has no evidence for that document.
        local = torch.tensor([[3.0], [5.0]], device=device, requires_grad=True)
        doc = torch.full((2,), 1 - group.rank(), dtype=torch.int64, device=device)
        pooled, support = owned_document_means(local, doc, (0, 1), group)
        assert pooled.item() == 4 and support.item() == 2
        (pooled.sum() * (group.rank() + 1)).backward()
        torch.testing.assert_close(local.grad, torch.full_like(local, (2 - group.rank()) / 2))
        documents = torch.tensor([7, 7, 9, 7, 9], dtype=torch.int64, device=device)
        ticks = torch.tensor([10, 12, 12, 14, 20], dtype=torch.int64, device=device)
        readout = torch.tensor([False, False, False, True, True], device=device)
        mask = document_causal_edges(documents, ticks, readout, window=4, allow_readout_self=True)
        assert mask.tolist() == [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [False, False, True, False, False],
            [False, True, False, True, False],
            [False, False, False, False, True],
        ]
    finally:
        Utils.destroy_model_parallel()
