# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Exercise real global-empty, local-empty and overflow steps through ordinary Megatron training."""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import RecipeData, SmokeConfig
from examples.timeseries.verify_resume import compare
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback
from megatron.training.global_vars import get_train_state


class ControlledSupervision(Pretraining):
    def forward_step(self, iterator, model):
        output, normal_loss = super().forward_step(iterator, model)
        if not model.training:
            return output, normal_loss
        step = get_train_state().consumed_train_samples // self.data.cfg.global_batch_size
        rank = dist.get_rank()
        if step == 3 and self.overflow and rank == 0:
            output.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        if step == 1 or (step == 2 and rank == 0):

            def empty(pred):
                _, _, metrics = normal_loss(pred)
                total = pred.reshape(-1)[:0].float().sum()
                count = torch.zeros((), dtype=torch.int32, device=pred.device)
                return (
                    total,
                    count,
                    {
                        self.metric: (total.detach().double(), count.long()),
                        "_samples_seen": metrics["_samples_seen"],
                    },
                )

            return output, empty
        return output, normal_loss


class CheckTransaction(Callback):
    def __init__(self, directory, overflow):
        self.directory = directory
        self.overflow = overflow
        self.step = 0

    def on_train_step_start(self, context):
        (model,) = unwrap_model(context.model)
        self.before = {
            k: v.detach().clone() for k, v in (*model.named_parameters(), *model.named_buffers())
        }
        self.optim = copy.deepcopy(context.optimizer.state_dict())
        self.schedule = copy.deepcopy(context.scheduler.state_dict())
        self.cursor = context.train_state.consumed_train_samples
        assert self.cursor == 4 * self.step

    def on_train_step_end(self, context):
        (model,) = unwrap_model(context.model)
        empty = self.step == 1
        overflow = self.overflow and self.step == 3
        skipped = empty or overflow
        assert context.skipped_iter == skipped
        after = dict((*model.named_parameters(), *model.named_buffers()))
        if skipped:
            compare(self.before, {k: v.detach() for k, v in after.items()}, "model", {})
            compare(self.schedule, context.scheduler.state_dict(), "scheduler", {})
            opt_after = context.optimizer.state_dict()
            if overflow:
                before = self.optim["grad_scaler"]["scale"].item()
                after_scale = opt_after["grad_scaler"]["scale"].item()
                assert after_scale < before
                opt_after = {k: v for k, v in opt_after.items() if k != "grad_scaler"}
                self.optim.pop("grad_scaler")
            compare(self.optim, opt_after, "optimizer", {})
        else:
            assert int(after["committed_updates"]) == int(self.before["committed_updates"]) + 1
            assert any(
                not torch.equal(self.before[k], v)
                for k, v in after.items()
                if k.startswith("online.") and v.is_floating_point()
            )
            for k, teacher in after.items():
                if k.startswith("target_ema.") and teacher.is_floating_point() and teacher.numel():
                    online = after[k.replace("target_ema.", "online.", 1)]
                    expected = self.before[k].lerp(online.float(), 1 - model.momentum)
                    torch.testing.assert_close(teacher, expected, rtol=0, atol=0)
        count = int(context.loss_dict["latent_mae-count"])
        assert (count == 0) == empty
        row = {
            "iteration": self.step + 1,
            "sample_cursor_before": self.cursor,
            "eligible_queries": count,
            "skipped": skipped,
            "ema_updates": int(model.committed_updates),
        }
        with (self.directory / f"state-rank-{dist.get_rank()}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        self.step += 1

    def on_train_end(self, context):
        assert self.step == 5 and context.train_state.consumed_train_samples == 20


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--overflow", action="store_true")
    opts, rest = parser.parse_known_args()
    opts.evidence_dir.mkdir(parents=True, exist_ok=True)
    data = RecipeData(opts.data_manifest, SmokeConfig.read(opts.run_config))
    if data.cfg.global_batch_size != 4:
        raise ValueError("transaction diagnostic expects global batch four")
    recipe = ControlledSupervision(data)
    recipe.overflow = opts.overflow
    options = [*rest, "--train-iters", "5", "--rerun-mode", "disabled"]
    if opts.overflow:
        options += ["--fp16", "--initial-loss-scale", "32", "--hysteresis", "1"]
    launch(
        recipe,
        data,
        opts,
        options,
        callbacks=[MomentumCallback(), CheckTransaction(opts.evidence_dir, opts.overflow)],
    )


if __name__ == "__main__":
    main()
