# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X05: compare live-view agreement and sparse latent counts to independent values."""

import numpy as np
import pytest
import torch

from megatron.core.models.jepa.loss import Alignment
from megatron.core.models.jepa.multiview import GroupedReadouts, ViewRole
from megatron.core.models.jepa.terms import SparseLatentMAE, ViewAgreement


@pytest.mark.parametrize(
    "mode,roles,value,gradient",
    (
        ("global_to_all_mse", "gll", 20 / 3, [-4, 4 / 3, 8 / 3]),
        ("global_to_locals_mse", "gll", 10, [-6, 2, 4]),
        ("global_center_mse", "ggl", 11 / 3, [-5 / 3, -1 / 3, 2]),
    ),
)
def test_invariance_and_alignment(mode, roles, value, gradient):
    projected = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64, requires_grad=True)
    roles = tuple(ViewRole.GLOBAL if role == "g" else ViewRole.LOCAL for role in roles)
    result = ViewAgreement(mode).additive(GroupedReadouts(projected.reshape(1, 3, 1), roles))
    loss = result.total / result.count
    torch.testing.assert_close(loss, loss.new_tensor(value), atol=1e-9, rtol=1e-7)
    loss.backward()
    torch.testing.assert_close(projected.grad, projected.new_tensor(gradient), atol=1e-9, rtol=1e-7)
    exact = ViewAgreement(mode).additive(GroupedReadouts(torch.zeros(2, 3, 1), roles))
    assert exact.total.item() == 0 and exact.count.item() > 0

    query = [(0, 1), (1, 1), (2, 1)]
    evidence = query[::-1]
    alignment = Alignment.from_keys(query, evidence, np.array([0, 1]), np.array([2, 1]))
    pred = torch.tensor([[0.0, 2.0], [4.0, 2.0], [0.0, 0.0]], requires_grad=True)
    target = torch.tensor([[float("nan")] * 2, [2.0, 1.0], [1.0, 4.0]], requires_grad=True)
    result = SparseLatentMAE().additive(pred, target, alignment.to(pred.device))
    assert result.total.item() == 3 and result.count.item() == 2
    result.total.backward()
    assert target.grad is None
    torch.testing.assert_close(pred.grad, torch.tensor([[-0.5, -0.5], [0.5, 0.5], [0, 0]]))
    with pytest.raises(ValueError, match="duplicate query or teacher identity"):
        Alignment.from_keys(query, [query[0], query[0]], np.array([0]), np.array([0]))
