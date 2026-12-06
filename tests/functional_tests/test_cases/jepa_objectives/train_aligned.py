# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Train matched layouts from one serialized initial model."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch.distributed as dist

from examples.jepa.pretrain import main as pretrain
from examples.jepa.shared_training import SharedTraining
from examples.jepa.weather_training import WeatherTraining
from megatron.core import dist_checkpointing
from megatron.core.utils import unwrap_model


def main():
    """Apply the initial weights before the first batch and resync FP32 optimizer copies."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--alignment", choices=("write", "read"), required=True)
    parser.add_argument("--initial-weights", type=Path, required=True)
    args, training_args = parser.parse_known_args()
    sys.argv[1:] = training_args

    def align(context):
        if context.train_state.iteration != 0:
            raise ValueError("initial weight alignment requires a fresh training run")
        model = unwrap_model(context.model[0])
        metadata = {
            "dp_cp_group": model.pg_collection.dp_cp,
            "non_homogeneous_layers": model.config.hetereogenous_dist_checkpoint,
        }
        model_state = model.sharded_state_dict(metadata=metadata)
        path = str(args.initial_weights)
        if args.alignment == "write":
            if dist.get_rank() == 0:
                args.initial_weights.mkdir()
            dist.barrier()
            dist_checkpointing.save(model_state, path)
        else:
            model.load_state_dict(dist_checkpointing.load(model_state, path), strict=True)
            context.optimizer.reload_model_params()

    def wrap(original):
        def start(runner, context):
            align(context)
            original(runner, context)

        return start

    with (
        patch.object(SharedTraining, "on_data_init_start", wrap(SharedTraining.on_data_init_start)),
        patch.object(
            WeatherTraining, "on_data_init_start", wrap(WeatherTraining.on_data_init_start)
        ),
    ):
        pretrain()


if __name__ == "__main__":
    main()
