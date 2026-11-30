# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independent supervised loss and frozen/full weight-change checks."""

import torch
from torch import nn

from megatron.core.models.timeseries.heads import TemporalHead, supervised_loss_sum
from megatron.core.transformer.transformer_config import TransformerConfig


def test_supervised_eligibility_and_encoder_transfer():
    pred = torch.tensor([[0.0], [3.0]], requires_grad=True)
    valid = torch.tensor([True, False])
    labels = torch.tensor([0.0, float("nan")])
    loss, count, _ = supervised_loss_sum(pred, labels, valid, "binary")
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[0.5], [0.0]]))
    assert count.item() == 1
    for kind in ("binary", "multiclass", "mae", "mse", "forecast"):
        loss, count, _ = supervised_loss_sum(pred, labels, ~torch.ones_like(valid), kind)
        assert count.item() == 0 and loss.item() == 0 and loss.requires_grad
    loss, count, _ = supervised_loss_sum(
        torch.tensor([[1.0, 3.0]]), torch.tensor([0]), valid[:1], "multiclass"
    )
    torch.testing.assert_close(loss, torch.logsumexp(torch.tensor([1.0, 3.0]), 0) - 1)
    for kind, err in (("mae", 3.0), ("mse", 9.0)):
        loss, count, _ = supervised_loss_sum(torch.tensor([[3.0], [0.0]]), labels, valid, kind)
        assert (float(loss), int(count)) == (err, 1)


def test_freeze_and_full_parameter_updates():
    cfg = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
    for mode in ("frozen", "full"):
        torch.manual_seed(19)
        model = TemporalHead(
            cfg,
            nn.Linear(2, 4),
            mode=mode,
            granularity="sequence",
            outputs=1,
            horizon_width=0,
            pg_collection=None,
        )
        model.train()
        optim = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=0.02, weight_decay=0.1
        )
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        p = model(torch.tensor([[1.0, 2.0], [3.0, 0.0]]))
        p.sum().backward()
        optim.step()
        assert not torch.equal(model.head.weight, before["head.weight"])
        assert (mode == "frozen") == torch.equal(model.encoder.weight, before["encoder.weight"])
        assert (mode == "full") == (model.encoder.weight in optim.state)
        assert model.encoder.training == (mode == "full")


def test_task_heads_evaluate_the_scheduled_rows_before_label_selection():
    class PassThrough(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Module()
            self.embedding.channel = nn.Embedding.from_pretrained(
                torch.tensor([[8.0, 9.0], [4.0, 5.0]])
            )

        def forward(self, x):
            return x

    cfg = TransformerConfig(num_layers=1, hidden_size=2, num_attention_heads=1)
    x = torch.tensor([[1.0, 2.0], [5.0, 8.0]])
    for task in ("sequence", "token", "forecast"):
        head = TemporalHead(
            cfg,
            PassThrough(),
            mode="full",
            granularity=task,
            outputs=1,
            horizon_width=1,
            pg_collection=None,
        )
        with torch.no_grad():
            head.head.weight.fill_(1)
            head.head.bias.fill_(2)
        if task == "sequence":
            assert float(head(x).detach()) == 10.0
            assert float(head(x[:0]).detach()) == 2.0
        elif task == "token":
            torch.testing.assert_close(
                head(x, token_rows=torch.tensor([1, 0]))[:, 0], torch.tensor([15.0, 5.0])
            )
        else:
            result = head(x, torch.tensor([1, 0]), torch.tensor([[1.0], [7.0]]))
            torch.testing.assert_close(result[:, 0], torch.tensor([20.0, 34.0]))
            total, count, _ = supervised_loss_sum(
                result, torch.tensor([0.0, float("nan")]), torch.tensor([True, False]), "forecast"
            )
            assert int(count) == 1 and float(total.detach()) == 20
