# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X08 asymmetric count and empty-support update through ordinary Megatron."""

import argparse
from pathlib import Path

import torch
from torch import nn

from examples.jepa.step import CountedStep
from examples.jepa.trainer import run_dense
from megatron.core.models.jepa.objectives import (
    AdapterCapabilities,
    LocalSumAndCount,
    Reduction,
    TargetSource,
    TargetSpec,
    TensorSpec,
    TermDefinition,
    compile_objectives,
)
from megatron.core.models.jepa.terms import additive_definitions
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


class IndependentHuber(nn.Module):
    """Callable extension with additive, element-counted Huber loss."""

    def additive(self, delivered, target, valid):
        r = (delivered[valid] - target[valid]).abs()
        value = torch.where(r < 1, 0.5 * r.square(), r - 0.5)
        return LocalSumAndCount(value.sum(), valid.sum())


def build_program():
    latent = TensorSpec("latent", (1,), "1")
    raw = TensorSpec("scalar", (1,), "kW")
    rows = [
        ("latent", "latent_mae", "masked_predictions", "latent_target", 1.0),
        ("power", "raw_mse", "raw_predictions", "power_target", 0.5),
        ("extension", "huber", "raw_predictions", "power_target", 0.0),
    ]
    return compile_objectives(
        {
            "version": 2,
            "profile": "contract",
            "terms": [
                dict(
                    name=name,
                    kind=kind,
                    version=1,
                    input=output,
                    target=target,
                    weight=weight,
                    **({"schedule": {"end": 1.0, "updates": 1}} if name == "extension" else {}),
                )
                for name, kind, output, target, weight in rows
            ],
        },
        adapter_capabilities=AdapterCapabilities(
            "contract",
            {"masked_predictions": latent, "raw_predictions": raw},
            {},
            {
                "latent_target": TargetSpec(latent, TargetSource.EMA),
                "power_target": TargetSpec(raw, TargetSource.RAW),
            },
        ),
        factories={
            **additive_definitions(),
            ("huber", 1): TermDefinition(
                lambda _: IndependentHuber(),
                Reduction.ADDITIVE,
                "scalar",
                "elements",
                frozenset({TargetSource.RAW}),
            ),
        },
    )


class ContractModel(MegatronModule):
    """A real trainable scalar encoder with two counted output branches."""

    def __init__(self, config, groups, program):
        super().__init__(config)
        self.pg_collection = groups
        self.encoder = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.encoder.weight.fill_(1)
        self.terms = program.build_terms()
        self.register_buffer("successful", torch.tensor(0, dtype=torch.int64))

    def set_input_tensor(self, input_tensor):
        """The normal single-stage schedule supplies no preceding activation."""

    def forward(self, latent, raw):
        return self.encoder(latent), self.encoder(raw)


class ContractRecipe:
    """Distinct sample and target populations on two data lanes."""

    def __init__(self):
        self.program = build_program()

    def model_provider(self, *, config, pg_collection, **_):
        return ContractModel(config, pg_collection, self.program)

    def datasets(self, _):
        return iter(range(3)), None, None

    def forward_step(self, iterator, model):
        ordinal = next(iterator)
        learner = unwrap_model(model)
        group = learner.pg_collection.dp
        rank = group.rank()
        assert group.size() == 2
        device = learner.encoder.weight.device
        latent_values = ([1, 1, 1] if rank == 0 else [5]) if ordinal < 2 else []
        raw_values = [3, 3] if rank == 0 and ordinal < 2 else []
        latent = torch.tensor(latent_values, device=device, dtype=torch.float32).reshape(-1, 1)
        raw = torch.tensor(raw_values, device=device, dtype=torch.float32).reshape(-1, 1)
        plan = CountedStep.preflight(
            self.program,
            local_counts={"latent": len(latent), "power": len(raw), "extension": len(raw)},
            local_windows=1,
            successful_updates=int(learner.successful),
            group=group,
            device=device,
        )
        outputs = model(latent, raw)

        def loss(predictions):
            pred_latent, pred_raw = predictions
            rows = torch.arange(len(pred_latent), device=device)
            valid = torch.ones_like(pred_raw, dtype=torch.bool)
            terms = learner.terms
            additive = {
                "latent": terms["latent"].additive(
                    pred_latent, torch.zeros_like(pred_latent), (rows, rows, rows)
                ),
                "power": terms["power"].additive(pred_raw, torch.zeros_like(pred_raw), valid),
                "extension": terms["extension"].additive(
                    pred_raw, torch.zeros_like(pred_raw), valid
                ),
            }
            return plan.transport(pred_latent, additive=additive, local_windows=1, report_step=True)

        return outputs, loss


class CompareUpdates(Callback):
    """Compare two Megatron AdamW steps to independent concatenated-batch training."""

    def __init__(self, output):
        self.output = output
        self.reference = nn.Parameter(torch.ones(1, 1))
        self.optimizer = torch.optim.AdamW([self.reference], lr=0.01, weight_decay=0.01)
        self.previous = None

    def on_train_step_end(self, context):
        model = unwrap_model(context.model[0])
        weights = model.encoder.weight
        step = int(model.successful)
        if step == 2:
            assert context.skipped_iter
            assert torch.equal(weights, self.previous)
            assert not context.loss_dict["objective_step_support-has-support"].item()
        else:
            assert not context.skipped_iter
            self.optimizer.zero_grad()
            latent = self.reference.abs() * 2
            raw = (3 * self.reference).square().mean() * 0.5
            huber = (3 * self.reference).abs().mean() - 0.5
            objective = (latent + raw).sum() + (huber if step else 0)
            assert abs(context.loss_dict["objective"].item() - objective.item()) < 1e-5
            if step == 0:
                assert context.loss_dict["objective"].item() == 6.5
            objective.backward()
            torch.testing.assert_close(weights.main_grad.cpu(), self.reference.grad)
            self.optimizer.step()
            torch.testing.assert_close(weights.detach().cpu(), self.reference.detach())
            model.successful.add_(1)
            self.previous = weights.detach().clone()
        rank = torch.distributed.get_rank()
        with (self.output / f"rank-{rank}.log").open("a") as stream:
            stream.write(
                f"cursor={context.train_state.consumed_train_samples} successful={int(model.successful)} skipped={int(context.skipped_iter)}\n"
            )


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--audit-output", type=Path, required=True)
    options, tail = parser.parse_known_args()
    import sys

    sys.argv[1:] = tail
    run_dense(ContractRecipe(), callbacks=[CompareUpdates(options.audit_output)])


if __name__ == "__main__":
    main()
