# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Train a versioned JEPA recipe through ordinary Megatron pretraining."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from examples.jepa.checkpoint import bind_run
from examples.jepa.config import _StrictLoader
from examples.jepa.shared_training import SharedProfile, SharedTraining
from examples.jepa.trainer import run_dense
from examples.jepa.weather_training import WeatherProfile, WeatherTraining
from examples.timeseries.checkpoint import encoder_options
from examples.timeseries.data import digest


def main():
    """Resolve a Weather or shared-view recipe before launching collectives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--exit-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--ckpt-step", type=int)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    with args.run_config.open(encoding="utf-8") as stream:
        raw = yaml.load(stream, Loader=_StrictLoader)
    weather = raw.get("profile") == "ts_jepa_weather"
    profile = WeatherProfile(**raw) if weather else SharedProfile(**raw)
    if weather:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    runner = (
        WeatherTraining(args.data_manifest, profile)
        if weather
        else SharedTraining(args.data_manifest, profile)
    )
    runner.audit_dir = args.audit_dir
    if args.audit_dir is not None:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
    decay = 0.01 if weather else profile.decay
    video = not weather and profile.modality == "video"
    save_interval = args.save_interval or min(500, runner.epoch_attempts)
    if type(save_interval) is not int or save_interval < 1:
        raise ValueError("save interval must be positive")
    flags = [
        "--num-layers",
        str(profile.layers),
        "--hidden-size",
        str(profile.width),
        "--num-attention-heads",
        str(profile.heads),
        "--seq-length",
        "10",
        "--max-position-embeddings",
        "10",
        "--global-batch-size",
        str(profile.global_batch),
        "--micro-batch-size",
        str(profile.micro_batch),
        "--seed",
        str(profile.seed),
        "--train-iters",
        str(runner.attempts),
        "--lr",
        str(profile.lr),
        "--min-lr",
        str(profile.lr / 2),
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        str(decay),
        "--adam-beta2",
        "0.95" if video else "0.999",
        "--clip-grad",
        "1" if video and profile.profile.endswith("v2") else "0",
        "--hidden-dropout",
        "0",
        "--attention-dropout",
        "0",
        "--dataloader-type",
        "external",
        "--save",
        str(args.save),
        "--save-interval",
        str(save_interval),
        "--eval-interval",
        str(runner.epoch_attempts),
        "--eval-iters",
        "1",
        "--ckpt-format",
        "torch_dist",
        "--log-interval",
        str(min(10, runner.epoch_attempts)),
    ]
    if args.load is not None:
        flags.extend(("--load", str(args.load)))
    if args.exit_interval:
        flags.extend(("--exit-interval", str(args.exit_interval)))
    if video and profile.profile.endswith("v1"):
        flags.extend(("--norm-epsilon", "0.000001"))
    if profile.precision == "bf16":
        flags.append("--bf16")
    sys.argv[1:] = flags

    def configure(megatron_args, config):
        lanes = megatron_args.data_parallel_size
        if profile.global_batch % (profile.micro_batch * lanes):
            raise ValueError("global batch must be divisible by local microbatch times DP")
        descriptor = {
            "format": "jepa_training",
            "version": 2,
            "profile": asdict(profile),
            "objective_sha256": runner.program.digest,
            "input_sha256": digest(args.data_manifest),
            "topology": {"dp": lanes, "tp": 1, "cp": 1, "pp": 1},
            "positions": 10,
            "patch_length": 32,
            "train_attempts": runner.attempts,
            "normalizer": runner.source.document["normalizer"] if weather else None,
            "encoder_options": encoder_options(config.model.transformer),
            "non_homogeneous_layers": config.model.transformer.hetereogenous_dist_checkpoint,
            "backbone": None if weather else runner.backbone(),
        }
        if args.ckpt_step is not None and args.load is None:
            raise ValueError("--ckpt-step requires --load")
        chosen = bind_run(
            args.save, descriptor, load=args.load, step=args.ckpt_step, require_teacher=weather
        )
        if not weather and profile.updates is not None:
            config.train.successful_update_limit = profile.updates
        if chosen is not None:
            config.checkpoint.ckpt_step = chosen

    run_dense(
        runner,
        callbacks=(runner,),
        next_train_iterator=runner.next_train_iterator,
        run_eval=runner.run_eval,
        configure=configure,
    )


if __name__ == "__main__":
    main()
