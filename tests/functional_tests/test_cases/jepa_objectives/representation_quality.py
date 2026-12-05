# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Export step-zero features and measure held-out representation spectra."""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from examples.jepa import pretrain
from examples.jepa.checkpoint import _write_artifact, encoder_payload, load_encoder
from examples.jepa.config import read_profile
from examples.jepa.probe import ProbeData
from examples.jepa.regular import RegularGridDataset, forecast_history
from examples.timeseries.data import digest
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


class ExportedInitialization(Exception):
    """Stop the control after the normal trainer synchronizes initial weights."""


def initialize(args):
    """Save the actual randomly initialized online encoder before the first sample."""
    profile = read_profile(args.run_config)
    reference = encoder_payload(args.reference)["descriptor"]
    if reference["profile"] != profile["profile"]:
        raise ValueError("the terminal and initial encoder profiles differ")
    runner = (
        pretrain.WeatherTraining
        if profile["profile"] == "ts_jepa_weather"
        else pretrain.SharedTraining
    )
    data_initialized = runner.on_data_init_start
    init_run = args.output.with_name(args.output.name + "-run")

    def capture(recipe, context):
        data_initialized(recipe, context)
        if dist.get_rank() == 0:
            descriptor = {
                **reference,
                "source": "initialization",
                "generation": "initialization",
                "generation_sha256": None,
                "training_descriptor_sha256": digest(init_run / "jepa.json"),
            }
            weights = {
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in recipe.model.online.state_dict().items()
            }
            _write_artifact(
                args.output, "encoder.pt", {"descriptor": descriptor, "weights": weights}
            )
        dist.barrier()
        raise ExportedInitialization

    cli = [
        "pretrain",
        "--run-config",
        str(args.run_config),
        "--data-manifest",
        str(args.data_manifest),
        "--save",
        str(init_run),
    ]
    with patch.object(runner, "on_data_init_start", capture), patch.object(sys, "argv", cli):
        try:
            pretrain.main()
        except ExportedInitialization:
            return
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    raise AssertionError("the initializer did not intercept the trainer before the first step")


def readouts(encoder, descriptor, manifest, split, group, device):
    profile = descriptor["profile"]
    if profile == "ts_jepa_weather":
        dataset = RegularGridDataset(manifest, split)
        owned = tuple(dataset.forecast_origins())[group.rank() :: group.size()]
        for start in range(0, len(owned), 16):
            history = torch.stack(
                [forecast_history(dataset, i)[0] for i in owned[start : start + 16]]
            )
            yield encoder(history.to(device)).sum(dim=1)
        return

    task, width = "scalar_forecast", descriptor["width"]
    if profile == "lejepa_image":
        task, width = "image_classification", 2 * width
    elif profile.startswith("levjepa_video_"):
        task = "video_classification"
    dataset = ProbeData(manifest, split, descriptor, task=task)
    owned = range(group.rank(), len(dataset), group.size())
    for start in range(0, len(owned), 16):
        views = [dataset.item(i, device)[0] for i in owned[start : start + 16]]
        if task == "image_classification":
            yield encoder.encode_images(torch.stack(views), probe=True)[1]
        else:
            admitted = [view for view in views if view.valid]
            rows = [encoder(view).readout for view in admitted]
            yield torch.stack(rows) if rows else torch.empty((0, width), device=device)


@torch.no_grad()
def analyze(args):
    """Compute covariance entropy rank and per-coordinate variance over held-out inputs."""
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    parallel_state.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(17)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        model, descriptor = load_encoder(args.encoder, groups=groups)
        model.to(device).eval()
        n = torch.zeros((), dtype=torch.int64, device=device)
        width = descriptor["width"] * (2 if descriptor["profile"] == "lejepa_image" else 1)
        first = torch.zeros(width, dtype=torch.float64, device=device)
        second = torch.zeros((width, width), dtype=torch.float64, device=device)
        for block in readouts(model, descriptor, args.data_manifest, args.split, groups.dp, device):
            rows = block.double()
            n += len(rows)
            first += rows.sum(dim=0)
            second.addmm_(rows.T, rows)
        for moment in (n, first, second):
            dist.all_reduce(moment, group=groups.dp)
        if n < 2 or not torch.isfinite(second).all():
            raise ValueError("representation statistics need at least two finite encodings")
        if groups.dp.rank() == 0:
            covariance = ((second - first.outer(first) / n) / (n - 1)).cpu()
            eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
            mass = eigenvalues.sum()
            probabilities = eigenvalues[eigenvalues > 0] / mass
            rank = (-probabilities.xlogy(probabilities).sum()).exp() if mass else mass
            with args.output.open("x") as stream:
                json.dump(
                    {
                        "profile": descriptor["profile"],
                        "source": descriptor["source"],
                        "split": args.split,
                        "sample_count": int(n),
                        "effective_rank": float(rank),
                        "coordinate_variances": covariance.diag().clamp_min(0).tolist(),
                    },
                    stream,
                )
                stream.write("\n")
        dist.barrier()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    command = parser.add_subparsers(dest="command", required=True)
    initial = command.add_parser("initialize")
    initial.add_argument("--reference", required=True, type=Path)
    initial.add_argument("--run-config", required=True, type=Path)
    spectrum = command.add_parser("spectrum")
    spectrum.add_argument("--encoder", required=True, type=Path)
    spectrum.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    if args.command == "initialize":
        initialize(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
