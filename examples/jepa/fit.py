# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fit the Weather next-patch decoder through the ordinary Megatron optimizer."""

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from torch import nn

from examples.jepa.checkpoint import bind_run, load_encoder
from examples.jepa.config import read_profile
from examples.jepa.optimizer import RecipeOptimizerFactory
from examples.jepa.regular import RegularGridDataset, forecast_history
from examples.jepa.trainer import run_dense
from examples.jepa.weather_training import WeatherProfile
from examples.timeseries.data import _fsync_dir, digest, json_bytes
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.models.jepa.terms import MaskedRegression
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


class WeatherForecast(JepaModule):
    """Predict one 32-element patch from the sum of context embeddings."""

    def __init__(self, config, encoder, *, mode, groups):
        super().__init__(config)
        self.encoder = encoder
        self.frozen = mode == "frozen"
        self.pg_collection = groups
        self.head = nn.Linear(encoder.norm.normalized_shape[0], 32)
        if self.frozen:
            self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def set_input_tensor(self, input_tensor):
        """The current dense fit has no preceding pipeline stage."""

    def forward(self, history):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            latent = self.encoder(history).sum(dim=1)
        return self.head(latent)


class WeatherFit(Callback):
    """Read measured histories independently of target support and fit one native head."""

    def __init__(self, manifest, encoder, *, mode, batch, epochs, seed, prefix_limit=None):
        self.source = RegularGridDataset(manifest, "train")
        self.validation = RegularGridDataset(manifest, "validation")
        self.origins = tuple(self.source.forecast_origins())[:prefix_limit]
        self.encoder, self.mode = encoder, mode
        self.batch, self.seed = batch, seed
        self.steps_per_epoch = math.ceil(len(self.origins) / batch)
        if not self.steps_per_epoch:
            raise ValueError("fit profile has no scheduled Weather histories")
        self.attempts = epochs * self.steps_per_epoch
        self.term = MaskedRegression("raw_mse")

    def model_provider(self, *, config, pg_collection, **_):
        return WeatherForecast(config, self.encoder, mode=self.mode, groups=pg_collection)

    def on_data_init_start(self, context):
        self.best = None
        selection = self.save / "best_validation.json"
        if selection.is_file():
            self.best = json.loads(selection.read_text())
        self.pending = None
        self.state = context.train_state
        self.model = unwrap_model(context.model[0])
        self.group = self.model.pg_collection.dp
        self.device = next(self.model.parameters()).device

    def _batch(self, dataset, origins):
        origins = tuple(origins)
        history = [forecast_history(dataset, origin)[0] for origin in origins]
        targets = [dataset.rows(origin, 32) for origin in origins]
        if not origins:
            return (
                torch.zeros(1, 10, 32, device=self.device),
                torch.zeros(1, 32, device=self.device),
                torch.zeros(1, 32, dtype=torch.bool, device=self.device),
            )
        return (
            torch.stack(history).to(self.device),
            torch.stack([record[0] for record in targets]).to(self.device),
            torch.stack([record[1] for record in targets]).to(self.device),
        )

    def next_train_iterator(self, iteration, _):
        epoch, position = divmod(iteration, self.steps_per_epoch)
        permutation = torch.randperm(
            len(self.origins), generator=torch.Generator().manual_seed(self.seed + epoch)
        ).tolist()
        start = position * self.batch
        owned = permutation[start : start + self.batch][self.group.rank() :: self.group.size()]
        arrays = self._batch(self.source, [self.origins[i] for i in owned])
        global_counts = torch.stack((torch.tensor(len(owned), device=self.device), arrays[2].sum()))
        dist.all_reduce(global_counts, group=self.group)
        return RerunDataIterator(iter(((arrays, len(owned), global_counts),)))

    def forward_step(self, iterator, model):
        arrays, n, totals = next(iterator)
        history, target, valid = arrays
        predicted = model(history)

        def loss(output):
            mse = self.term.additive(output, target, valid)
            local = torch.tensor(n, dtype=torch.int64, device=output.device)
            support = (totals[1] > 0).long() * (self.group.rank() == 0)
            scaled = mse.total * totals[0] / totals[1].clamp_min(1)
            return (
                scaled,
                local,
                {
                    "mse_standardized": torch.stack((mse.total.detach().double(), mse.count)),
                    "objective_step_support": (mse.total.detach().double().new_zeros(()), support),
                    "_samples_seen": local,
                },
            )

        return predicted, loss

    @torch.no_grad()
    def run_eval(self, *, prefix, iteration, **_):
        device, rank, group = self.device, self.group.rank(), self.group
        model = self.model
        was_training = model.training
        model.eval()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        try:
            origins = tuple(self.validation.forecast_origins())[rank :: group.size()]
            for start in range(0, len(origins), 32):
                x, y, valid = self._batch(self.validation, origins[start : start + 32])
                result = self.term.additive(model(x), y, valid)
                totals[0] += result.total
                totals[1] += result.count
            dist.all_reduce(totals, group=group)
        finally:
            model.train(was_training)
        self.state.consumed_valid_samples += len(self.validation.forecast_origins())
        if rank == 0:
            squared, support = totals.tolist()
            sd = self.validation.document["normalizer"]["sample_sd"]
            value = squared * sd**2 / support if support else None
            if value is not None:
                self.record_validation(
                    iteration, value, {"native_mse": value, "support": int(support)}
                )
            print(
                json.dumps(
                    {
                        "prefix": prefix,
                        "iteration": iteration,
                        "native_mse": squared * sd**2 / support if support else None,
                        "elements": int(support),
                    }
                ),
                flush=True,
            )

    def record_validation(self, iteration, criterion, metrics):
        """Stage a better validation choice for the matching durable generation."""
        if self.best is None or criterion < self.best["criterion"]:
            self.pending = {"iteration": iteration, "criterion": criterion, "metrics": metrics}

    def on_checkpoint_saved(self, context):
        if (
            self.group.rank() != 0
            or self.pending is None
            or context.durable_iteration != self.pending["iteration"]
        ):
            return
        with NamedTemporaryFile(dir=self.save, delete=False) as stream:
            stream.write(json_bytes(self.pending))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, self.save / "best_validation.json")
        _fsync_dir(self.save)
        self.best, self.pending = self.pending, None


def main():
    """Train a fresh decoder or resume the exact saved fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--encoder-mode", choices=("frozen", "full"), required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--task",
        choices=(
            "image_classification",
            "video_classification",
            "pixel_forecast",
            "scalar_forecast",
        ),
    )
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--reference-decoder", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("fit epochs must be positive")
    from examples.jepa.probe import SharedFit
    from examples.jepa.shared_training import SharedProfile

    options = read_profile(args.run_config)
    weather = options.get("profile") == "ts_jepa_weather"
    profile = WeatherProfile(**options) if weather else SharedProfile(**options)
    encoder_path = args.encoder / "encoder.pt" if args.encoder.is_dir() else args.encoder
    encoded = torch.load(encoder_path, map_location="cpu", weights_only=True)
    exported = encoded["descriptor"]
    if exported["profile"] != profile.profile:
        raise ValueError("fit and exported encoder profiles differ")
    if args.reference_decoder and (not weather or args.encoder_mode != "frozen"):
        raise ValueError("the reference Weather decoder uses a frozen encoder")
    epochs = args.epochs or (
        101 if args.reference_decoder else 30 if args.encoder_mode == "frozen" else 10
    )
    lr = 1e-3 if args.encoder_mode == "frozen" and not args.reference_decoder else 1e-4
    common = {
        "mode": args.encoder_mode,
        "batch": profile.global_batch,
        "epochs": epochs,
        "seed": profile.seed,
        "prefix_limit": profile.prefix_limit,
    }
    if weather:
        if args.task is not None or args.labels is not None:
            raise ValueError("Weather fitting uses the fixed next-patch target")
        encoder, _ = load_encoder(encoder_path)
        recipe = WeatherFit(args.data_manifest, encoder, **common)
        if exported["normalizer"] != recipe.source.document["normalizer"]:
            raise ValueError("fit source has different training normalization from the encoder")
        task = "weather_forecast"
    else:
        allowed = {
            "image": ("image_classification",),
            "video": ("video_classification", "pixel_forecast"),
            "temporal": ("scalar_forecast",),
        }[profile.modality]
        task = args.task or allowed[0]
        if task not in allowed:
            raise ValueError(f"unsupported task {task} for {profile.modality}")
        labels = json.loads(args.labels.read_text()) if args.labels is not None else None
        recipe = SharedFit(
            args.data_manifest,
            encoder_path,
            exported,
            task=task,
            frames=profile.frames,
            labels=labels,
            **common,
        )
    recipe.save = args.save
    lanes = int(os.environ.get("WORLD_SIZE", "1"))
    if profile.global_batch % lanes:
        raise ValueError("Weather fit batch must be divisible by DP width")
    flags = [
        "--num-layers",
        str(exported["layers"]),
        "--hidden-size",
        str(exported["width"]),
        "--num-attention-heads",
        str(exported["heads"]),
        "--seq-length",
        "10",
        "--max-position-embeddings",
        "10",
        "--global-batch-size",
        str(profile.global_batch),
        "--micro-batch-size",
        str(profile.global_batch // lanes),
        "--seed",
        str(profile.seed),
        "--train-iters",
        str(recipe.attempts),
        "--lr",
        str(lr),
        "--min-lr",
        str(lr),
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        "0.000001",
        "--clip-grad",
        "0",
        "--hidden-dropout",
        "0",
        "--attention-dropout",
        "0",
        "--dataloader-type",
        "external",
        "--save",
        str(args.save),
        "--save-interval",
        str(recipe.steps_per_epoch),
        "--eval-interval",
        str(recipe.steps_per_epoch),
        "--eval-iters",
        "1",
        "--ckpt-format",
        "torch_dist",
    ]
    if args.load is not None:
        flags.extend(("--load", str(args.load)))
    sys.argv[1:] = flags

    def configure(runtime, config):
        descriptor = {
            "format": "jepa_weather_fit" if weather else "jepa_shared_fit",
            "version": 1,
            "task": task,
            "outputs": 32 if weather else recipe.outputs,
            "labels_sha256": digest(args.labels) if args.labels else None,
            "profile": {
                k: v
                for k, v in asdict(profile).items()
                if k not in ("compile_sigreg", "sigreg_chunk_size", "batch_image_prepass")
            },
            "encoder": exported,
            "encoder_sha256": digest(encoder_path),
            "mode": args.encoder_mode,
            "input_sha256": digest(args.data_manifest),
            "train_attempts": recipe.attempts,
            "epochs": epochs,
            "lr": lr,
            "data_parallel_size": runtime.data_parallel_size,
        }
        iteration = bind_run(args.save, descriptor, load=args.load, require_teacher=False)
        if iteration is not None:
            config.checkpoint.ckpt_step = iteration

    run_dense(
        recipe,
        callbacks=(recipe,),
        configure=configure,
        optimizer_factory=RecipeOptimizerFactory(exempt_bias_and_norm=False),
        next_train_iterator=recipe.next_train_iterator,
        run_eval=recipe.run_eval,
    )


if __name__ == "__main__":
    main()
