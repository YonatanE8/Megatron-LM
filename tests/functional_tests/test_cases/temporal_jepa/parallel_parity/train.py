# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Exercise normal optimizer updates from identical distributed model weights in each layout."""

import argparse
import json
from pathlib import Path

import torch

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.checkpoint import complete_iteration
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import RecipeData, SmokeConfig
from megatron.core import dist_checkpointing
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


class SameWeights(Pretraining):
    """Reshard each actual module from the same source before constructing optimizers."""

    def model_provider(self, *args, **kwargs):
        model = super().model_provider(*args, **kwargs).cuda()
        pg = model.pg_collection
        metadata = {"dp_cp_group": pg.dp_cp, "non_homogeneous_layers": False}
        modules = {
            name: getattr(model, name)
            for name in ("online", "target_ema", "predictor")
            if getattr(model, name) is not None
        }
        templates = {
            name: part.sharded_state_dict(prefix=name + ".", metadata=metadata)
            for name, part in modules.items()
        }
        state = dist_checkpointing.load(templates, str(self.source), strict="raise_unexpected")
        for name, part in modules.items():
            part.load_state_dict(
                {k.removeprefix(name + "."): v for k, v in state[name].items()}, strict=True
            )
        model.committed_updates.zero_()
        return model


class Updates(Callback):
    def __init__(self, directory):
        self.directory = directory

    def on_train_step_end(self, context):
        (model,) = unwrap_model(context.model)
        if context.skipped_iter:
            raise AssertionError("an eligible reference update was skipped")
        metrics = {key: float(v) for key, v in context.loss_dict.items()}
        metrics["updates"] = int(model.committed_updates)
        pg = model.pg_collection
        metrics["groups"] = {
            name: torch.distributed.get_process_group_ranks(getattr(pg, name))
            for name in ("dp", "tp", "pp", "cp")
        }
        out = self.directory / f"metrics-rank-{torch.distributed.get_rank()}.jsonl"
        with out.open("a") as stream:
            stream.write(json.dumps(metrics, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    for name in ("run-config", "data-manifest", "source-weights", "audit-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    options, rest = parser.parse_known_args()
    data = RecipeData(options.data_manifest, SmokeConfig.read(options.run_config))
    root = options.source_weights
    info = json.loads((root / "temporal.json").read_bytes())
    if any(data.contract[key] != value for key, value in info["features"].items()):
        raise ValueError("reference weights and test feature contracts differ")
    recipe = SameWeights(data)
    recipe.source = complete_iteration(root)
    launch(recipe, data, options, rest, callbacks=[MomentumCallback(), Updates(options.audit_dir)])


if __name__ == "__main__":
    main()
