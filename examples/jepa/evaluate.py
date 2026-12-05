# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Evaluate direct and recursive Weather predictions from a verified fit generation."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from examples.jepa.checkpoint import _encoder
from examples.jepa.config import read_profile
from examples.jepa.fit import WeatherForecast
from examples.jepa.probe import ProbeData, SharedProbe, score_probe
from examples.jepa.regular import RegularGridDataset
from examples.timeseries.checkpoint import complete_iteration
from examples.timeseries.data import digest, json_bytes
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def load_forecast(path, *, step=None):
    """Load a complete fitted encoder and decoder from dense Megatron weights."""
    root = Path(path)
    binding = json.loads((root / "jepa.json").read_text())
    if (
        binding.get("format") != "jepa_weather_fit"
        or type(binding.get("version")) is not int
        or binding["version"] != 1
    ):
        raise ValueError("expected a Weather fit descriptor")
    generation = complete_iteration(root, step=step, require_cursor=True)
    model = WeatherForecast(None, _encoder(binding["encoder"]), mode="frozen", groups=None)
    state = model.state_dict()
    metadata = dcp.FileSystemReader(generation).read_metadata().state_dict_metadata
    model_names = {name for name in metadata if name.startswith(("encoder.", "head."))}
    if set(state) != model_names or any(t.shape != metadata[n].size for n, t in state.items()):
        raise ValueError("forecast checkpoint has missing or incompatible backbone/head tensors")
    dcp.load(state, checkpoint_id=generation, no_dist=True)
    model.load_state_dict(state, strict=True)
    return model.eval(), binding


def _accumulate(prediction, truth, valid, baseline, scale):
    active = valid.to(device=prediction.device)
    error = (prediction - truth.to(prediction.device))[active].double() * scale
    baseline_error = (baseline - truth.to(baseline.device))[active].double() * scale
    return torch.stack(
        (
            error.abs().sum(),
            error.square().sum(),
            baseline_error.abs().sum(),
            baseline_error.square().sum(),
            active.sum(),
        )
    )


@torch.no_grad()
def score_weather(model, dataset, *, device, group=None):
    """Count every valid next-patch element once in each forecast protocol."""
    origins = tuple(dataset.forecast_origins())
    if not origins:
        raise ValueError("Weather forecast split is too short for a context and target patch")
    rank, lanes = (
        (dist.get_rank(group), dist.get_world_size(group)) if group is not None else (0, 1)
    )
    scale = dataset.document["normalizer"]["sample_sd"]
    direct = torch.zeros(5, device=device, dtype=torch.float64)
    imputed = torch.zeros(2, device=device, dtype=torch.int64)
    for start in range(rank * 32, len(origins), lanes * 32):
        block = origins[start : start + 32]
        history_rows = [dataset.rows(o - 320, 320) for o in block]
        history = torch.stack([values.reshape(10, 32) for values, _ in history_rows]).to(device)
        imputed[0] += sum(int((~valid).sum()) for _, valid in history_rows)
        rows = [dataset.rows(o, 32) for o in block]
        values, valid = (torch.stack(items) for items in zip(*rows, strict=True))
        baseline = history[:, -1, -1:].expand(-1, 32)
        direct += _accumulate(model(history), values, valid, baseline, scale)
    recursive = torch.zeros((len(origins), len(direct)), device=device, dtype=torch.float64)
    if rank == 0:
        initial, valid_history = dataset.rows(origins[0] - 320, 320)
        history = initial.reshape(1, 10, 32).to(device)
        imputed[1] = (~valid_history).sum()
        persistent = history[:, -1, -1:].expand(-1, 32)
        for index, origin in enumerate(origins):
            prediction = model(history)
            values, valid = dataset.rows(origin, 32)
            recursive[index] = _accumulate(prediction[0], values, valid, persistent[0], scale)
            history = torch.cat((history[:, 1:], prediction.unsqueeze(1)), dim=1)
    if group is not None:
        dist.all_reduce(direct, group=group)
        dist.all_reduce(recursive, group=group)
        dist.all_reduce(imputed, group=group)

    def summarize(metrics):
        absolute, squared, pers_abs, pers_sq, support = metrics.tolist()
        if not support:
            return {"origins": len(origins), "elements": 0, "mae": None, "mse": None}
        return {
            "origins": len(origins),
            "elements": int(support),
            "mae": absolute / support,
            "mse": squared / support,
            "rmse": (squared / support) ** 0.5,
            "persistence_mae": pers_abs / support,
            "persistence_mse": pers_sq / support,
        }

    direct_report = summarize(direct)
    recursive_report = summarize(recursive.sum(dim=0))
    direct_report["imputed_context_elements"] = int(imputed[0])
    recursive_report["imputed_context_elements"] = int(imputed[1])
    recursive_report["per_horizon"] = [
        {
            "patches": horizon,
            "elements": int(support),
            "mae": absolute / support if support else None,
            "rmse": (squared / support) ** 0.5 if support else None,
        }
        for horizon, (absolute, squared, _, _, support) in enumerate(recursive.tolist(), start=1)
    ]
    return {"direct": direct_report, "recursive": recursive_report}


def _load_shared_fit(root, binding, groups, device, *, step):
    path = complete_iteration(root, step=step, require_cursor=True)
    encoder = _encoder(binding["encoder"], groups)
    model = SharedProbe(
        encoder.config,
        encoder,
        binding["encoder"],
        task=binding["task"],
        outputs=binding["outputs"],
        mode="frozen",
        groups=groups,
    ).to(device)
    template = model.sharded_state_dict(metadata={"dp_cp_group": groups.dp_cp})
    restored = dist_checkpointing.load({"probe": template}, str(path), strict="raise_unexpected")
    model.load_state_dict(restored["probe"], strict=True)
    return model.eval()


def _selected_iteration(root, explicit):
    if explicit is not None:
        return explicit
    choice = root / "best_validation.json"
    if choice.is_file():
        value = json.loads(choice.read_text())["iteration"]
        if type(value) is not int or value < 1:
            raise ValueError("invalid validation-selected generation")
        return value
    return None


def main():
    """Run the locked test or validation forecast evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ckpt-step", type=int)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()

    binding = json.loads((args.checkpoint / "jepa.json").read_text())
    profile = read_profile(args.run_config)
    if profile.get("profile") != binding["profile"]["profile"]:
        raise ValueError("fit and evaluator profiles differ")
    if digest(args.data_manifest) != binding["input_sha256"]:
        raise ValueError("evaluation source differs from the fit split manifest")
    labels_digest = digest(args.labels) if args.labels is not None else None
    if labels_digest != binding.get("labels_sha256"):
        raise ValueError("evaluation labels differ from the fit binding")
    step = _selected_iteration(args.checkpoint, args.ckpt_step)
    shared = binding["format"] == "jepa_shared_fit"
    has_cuda = torch.cuda.is_available()
    if shared and not has_cuda:
        raise ValueError("shared Core probe evaluation requires CUDA")
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if has_cuda
        else torch.device("cpu")
    )
    if has_cuda:
        torch.cuda.set_device(device)
    with TemporaryDirectory() as rendezvous:
        group = None
        if "RANK" in os.environ:
            dist.init_process_group("nccl" if has_cuda else "gloo")
            group = dist.group.WORLD
        elif shared:
            dist.init_process_group(
                "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/world"
            )
            group = dist.group.WORLD
        try:
            if shared:
                parallel_state.initialize_model_parallel()
                model_parallel_cuda_manual_seed(binding["profile"]["seed"])
                groups = ProcessGroupCollection.use_mpu_process_groups()
                model = _load_shared_fit(args.checkpoint, binding, groups, device, step=step)
                labels = json.loads(args.labels.read_text()) if args.labels is not None else None
                dataset = ProbeData(
                    args.data_manifest,
                    args.split,
                    binding["encoder"],
                    task=binding["task"],
                    frames=binding["profile"]["frames"],
                    labels=labels,
                )
                report = score_probe(model, dataset, device=device, group=groups.dp)
            else:
                model, _ = load_forecast(args.checkpoint, step=step)
                dataset = RegularGridDataset(args.data_manifest, args.split)
                report = score_weather(model.to(device), dataset, device=device, group=group)
            if group is None or dist.get_rank(group) == 0:
                with args.output.open("xb") as stream:
                    stream.write(
                        json_bytes({"split": args.split, "generation": step, **report}) + b"\n"
                    )
        finally:
            if shared:
                parallel_state.destroy_model_parallel()
            if group is not None:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
