# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Request a real nonfatal validation rerun of iteration two through the normal trainer."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import RecipeData, SmokeConfig
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.utils import unwrap_model
from megatron.training.global_vars import get_train_state


class Replay(Pretraining):
    def forward_step(self, iterator, model):
        pred, original = super().forward_step(iterator, model)
        if not model.training:
            return pred, original
        cursor = get_train_state().consumed_train_samples
        state = get_rerun_state_machine()
        counter = int(unwrap_model(model).committed_updates)
        with (self.audit_dir / f"attempt-{dist.get_rank()}.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "cursor": cursor,
                        "phase": state.state.name,
                        "teacher_update": counter,
                        "device_uuid": str(
                            torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
                        ),
                    }
                )
                + "\n"
            )

        def loss(outputs):
            total, count, metrics = original(outputs)
            state.validate_result(
                total.detach(),
                lambda _: cursor == self.data.cfg.global_batch_size and dist.get_rank() == 0,
                "temporal nonfatal replay diagnostic",
                fatal=self.require_checkpoint,
            )
            return total, count, metrics

        return pred, loss


def main():
    p = argparse.ArgumentParser(add_help=False)
    for name in ("run-config", "data-manifest", "audit-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--require-diagnostic-checkpoint", action="store_true")
    options, rest = p.parse_known_args()
    data = RecipeData(options.data_manifest, SmokeConfig.read(options.run_config))
    recipe = Replay(data)
    recipe.require_checkpoint = options.require_diagnostic_checkpoint
    launch(recipe, data, options, rest, callbacks=[MomentumCallback()])


if __name__ == "__main__":
    main()
