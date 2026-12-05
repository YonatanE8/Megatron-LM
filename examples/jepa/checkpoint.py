# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Strict Weather generations and independently loadable encoder artifacts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
import torch.distributed.checkpoint as dcp

from examples.timeseries.checkpoint import complete_iteration, encoder_config
from examples.timeseries.data import _fsync_dir, _link, digest, json_bytes
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.models.jepa.forecast import FixedQueryForecastHead, OriginForecastHead
from megatron.core.models.timeseries.regular_grid import RegularGridEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def bind_run(save, descriptor, *, load=None, step=None, require_teacher=True):
    """Verify a strict selected generation before publishing its run identity."""
    payload = json_bytes(descriptor)
    iteration = None
    if load is not None:
        root = Path(load)
        if (
            step is not None
            and root.resolve() == Path(save).resolve()
            and (root / "latest_checkpointed_iteration.txt").read_text().strip() != str(step)
        ):
            raise ValueError("resuming an earlier generation requires a separate save directory")
        if (root / "jepa.json").read_bytes() != payload:
            raise ValueError("incompatible objective, source, schedule or parallel resume layout")
        generation = complete_iteration(
            root, step=step, require_teacher=require_teacher, require_cursor=True
        )
        components = descriptor.get("components")
        if components is not None:
            metadata = dcp.FileSystemReader(generation).read_metadata().state_dict_metadata
            keys = set(metadata)
            if (
                components["projector"]
                and not {
                    f"projector.1.{name}"
                    for name in ("running_mean", "running_var", "num_batches_tracked")
                }
                <= keys
            ):
                raise ValueError("checkpoint is missing the required projector BatchNorm state")
            for name in components["heads"]:
                if not any(key.startswith(f"heads.{name}.") for key in keys):
                    raise ValueError(f"checkpoint is missing the required head {name}")
            if components["heads"] and "head_successful_updates" not in keys:
                raise ValueError("checkpoint is missing the private head update clocks")
            if components["forecast_teacher"] and not any(
                key.startswith("forecast_ema.") for key in keys
            ):
                raise ValueError("checkpoint is missing the forecast EMA encoder")
        iteration = int(generation.name.removeprefix("iter_"))
        if not 0 < iteration <= descriptor["train_attempts"]:
            raise ValueError("checkpoint iteration is outside the configured epoch horizon")
    target = Path(save)
    target.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target) as candidate:
        candidate.write(payload)
        candidate.flush()
        os.fsync(candidate.fileno())
        _link(Path(candidate.name), target / "jepa.json", hashlib.sha256(payload).hexdigest())
        _fsync_dir(target)
    return iteration


def _encoder(descriptor, groups=None):
    if descriptor["profile"] == "ts_jepa_weather":
        return RegularGridEncoder(
            descriptor["width"],
            descriptor["heads"],
            descriptor["layers"],
            patches=descriptor["positions"],
        )
    from examples.jepa.shared_training import build_shared_encoder

    if groups is None:
        raise ValueError("shared encoder import requires explicit Megatron process groups")
    config = encoder_config({"geometry": {}}, descriptor)
    return build_shared_encoder(descriptor["backbone"], config, groups)


def _isolated_encoder_weights(path, descriptor, prefix, *, non_homogeneous):
    if torch.distributed.is_initialized():
        raise ValueError("run the shared image, temporal or video export in a fresh process")
    with TemporaryDirectory() as rendezvous:
        torch.distributed.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/world"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(17)
            groups = ProcessGroupCollection.use_mpu_process_groups()
            model = _encoder(descriptor, groups).cuda()
            shards = model.sharded_state_dict(
                prefix=prefix,
                metadata={"dp_cp_group": groups.dp_cp, "non_homogeneous_layers": non_homogeneous},
            )
            imported = dist_checkpointing.load(
                {"encoder": shards}, str(path), strict="raise_unexpected"
            )
            model.load_state_dict(
                {name.removeprefix(prefix): weight for name, weight in imported["encoder"].items()},
                strict=True,
            )
            return {
                name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for name, value in model.state_dict().items()
            }
        finally:
            parallel_state.destroy_model_parallel()
            torch.distributed.destroy_process_group()


def _write_artifact(destination, filename, payload):
    destination.mkdir(parents=True, exist_ok=False)
    artifact = destination / filename
    with NamedTemporaryFile(dir=destination) as temporary:
        torch.save(payload, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        _link(Path(temporary.name), artifact, digest(temporary.name))
        _fsync_dir(destination)
    return artifact


def _generation_digest(path):
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata()
    names = {entry.relative_path for entry in metadata.storage_data.values()}
    names.add(".metadata")
    names.update(
        name
        for name in ("train_state.pt", "common.pt", "metadata.json", "run_config.yaml")
        if (path / name).is_file()
    )
    components = {name: digest(path / name) for name in sorted(names)}
    return hashlib.sha256(json_bytes(components)).hexdigest()


def export_encoder(checkpoint, destination, *, source="online", step=None):
    """Read exactly one dense encoder from a verified Megatron checkpoint."""
    if source not in ("online", "ema"):
        raise ValueError("encoder export source must be online or ema")
    root, destination = Path(checkpoint), Path(destination)
    run = json.loads((root / "jepa.json").read_text())
    if (
        run.get("format") != "jepa_training"
        or type(run.get("version")) is not int
        or run["version"] != 2
    ):
        raise ValueError("expected a JEPA training descriptor v2")
    profile = run["profile"]
    weather = profile["profile"] == "ts_jepa_weather"
    path = complete_iteration(root, require_teacher=weather, require_cursor=True, step=step)
    if source == "online":
        prefix = "online."
    elif weather:
        prefix = "target_ema."
    else:
        prefix = "eval_ema."
    meta = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    if not any(key.startswith(prefix) for key in meta):
        raise ValueError(f"the {source} encoder is absent from {path.name}")
    descriptor = {
        "format": "jepa_encoder",
        "format_version": 1,
        "profile": profile["profile"],
        "width": profile["width"],
        "heads": profile["heads"],
        "layers": profile["layers"],
        "source": source,
        "generation": path.name,
        "generation_sha256": _generation_digest(path),
        "training_descriptor_sha256": digest(root / "jepa.json"),
    }
    if weather:
        descriptor.update(
            positions=run["positions"],
            patch_length=run["patch_length"],
            normalizer=run["normalizer"],
        )
        reference = _encoder(descriptor).state_dict()
        tensors = _read_dense(path, prefix, reference)
        _encoder(descriptor).load_state_dict(tensors, strict=True)
    else:
        descriptor.update(backbone=run["backbone"], encoder_options=run["encoder_options"])
        tensors = _isolated_encoder_weights(
            path, descriptor, prefix, non_homogeneous=run["non_homogeneous_layers"]
        )
    return _write_artifact(
        destination, "encoder.pt", {"descriptor": descriptor, "weights": tensors}
    )


def _read_dense(path, prefix, reference):
    meta = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    names = {prefix + key for key in reference}
    if names != {key for key in meta if key.startswith(prefix)}:
        raise ValueError("checkpoint tensors differ from the strict module descriptor")
    weights = {}
    for name, spec in reference.items():
        info = meta[prefix + name]
        if info.size != spec.shape:
            raise ValueError(f"checkpoint shape mismatch for {name}")
        weights[prefix + name] = torch.empty(info.size, dtype=info.properties.dtype)
    dcp.load(weights, checkpoint_id=path, no_dist=True)
    return {key.removeprefix(prefix): value for key, value in weights.items()}


def encoder_payload(path, *, sha256=None):
    """Read and validate one encoder artifact, optionally binding it to a digest."""
    artifact = Path(path)
    if artifact.is_dir():
        artifact /= "encoder.pt"
    with artifact.open("rb") as stream:
        if sha256 is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("frozen target encoder SHA-256 mismatch")
            stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    descriptor = saved["descriptor"]
    if (
        descriptor.get("format") != "jepa_encoder"
        or type(descriptor.get("format_version")) is not int
        or descriptor["format_version"] != 1
        or (descriptor["profile"] == "ts_jepa_weather" and descriptor.get("patch_length") != 32)
    ):
        raise ValueError("unsupported JEPA encoder schema or patch geometry")
    return saved


def restore_encoder(saved, *, groups=None):
    """Instantiate an encoder with strict key and shape validation."""
    descriptor = saved["descriptor"]
    model = _encoder(descriptor, groups)
    model.load_state_dict(saved["weights"], strict=True)
    return model, descriptor


def load_encoder(path, *, groups=None):
    """Load an exported encoder without opening any training data."""
    return restore_encoder(encoder_payload(path), groups=groups)


def _forecast_head(descriptor):
    if descriptor["name"] in ("rgb_next", "latent_frame"):
        return FixedQueryForecastHead(descriptor["width"], descriptor["output_shape"])
    return OriginForecastHead(
        descriptor["width"],
        channels=(descriptor["channel"],),
        embedding_width=8,
        horizon_unit=60_000_000,
        output_shape=tuple(descriptor["output_shape"]),
    )


def export_forecast_head(checkpoint, destination, *, name, encoder, step=None):
    """Bind one trained forecast head to the exact exported online encoder."""
    if name not in ("power_5m", "state_5m", "switch_5m", "rgb_next", "latent_frame"):
        raise ValueError("unknown forecast head")
    root, destination, encoder = Path(checkpoint), Path(destination), Path(encoder)
    if encoder.is_dir():
        encoder /= "encoder.pt"
    run = json.loads((root / "jepa.json").read_text())
    payload = torch.load(encoder, weights_only=True, map_location="cpu")
    expected = payload["descriptor"]
    path = complete_iteration(root, require_cursor=True, step=step)
    if (
        expected.get("source") != "online"
        or expected.get("generation") != path.name
        or expected.get("generation_sha256") != _generation_digest(path)
        or expected.get("training_descriptor_sha256") != digest(root / "jepa.json")
    ):
        raise ValueError("forecast head requires the matching online encoder export")
    width = expected["width"]
    video = name in ("rgb_next", "latent_frame")
    descriptor = {
        "format": "jepa_forecast_head",
        "format_version": 1,
        "name": name,
        "width": width,
        "encoder_sha256": digest(encoder),
        "channel": None if video else (7 if name == "switch_5m" else 0),
        "horizon_us": None if video else 300_000_000,
        "horizon_frames": 1 if video else None,
        "prefix_frames": run["profile"]["frames"] if video else None,
        "prefix_stride": run["profile"]["stride"] if video else None,
        "output_shape": (
            [3, 16, 16]
            if name == "rgb_next"
            else [1] if name in ("power_5m", "switch_5m") else [width]
        ),
        "native_units": {"power_5m": "kW", "rgb_next": "RGB/255", "switch_5m": "probability"}.get(
            name, "1"
        ),
        "native_activation": "sigmoid" if name == "switch_5m" else None,
        "target_normalizer": (
            run["backbone"]["features"]["normalizer"]["0"] if name == "power_5m" else None
        ),
    }
    head = _forecast_head(descriptor)
    weights = _read_dense(path, f"heads.{name}.", head.state_dict())
    head.load_state_dict(weights, strict=True)
    return _write_artifact(
        destination, "forecast_head.pt", {"descriptor": descriptor, "weights": weights}
    )


def load_forecast_head(path, encoder):
    """Load an exported head only with its byte-identical encoder artifact."""
    artifact, encoder = Path(path), Path(encoder)
    if artifact.is_dir():
        artifact /= "forecast_head.pt"
    if encoder.is_dir():
        encoder /= "encoder.pt"
    payload = torch.load(artifact, weights_only=True, map_location="cpu")
    descriptor = payload["descriptor"]
    if (
        descriptor.get("format") != "jepa_forecast_head"
        or type(descriptor.get("format_version")) is not int
        or descriptor["format_version"] != 1
        or descriptor["encoder_sha256"] != digest(encoder)
    ):
        raise ValueError("forecast head schema or encoder digest differs")
    head = _forecast_head(descriptor)
    head.load_state_dict(payload["weights"], strict=True)
    return head, descriptor


def main():
    """Run encoder export in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-encoder")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--source", choices=("online", "ema"), default="online")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--step", type=int)
    forecast = commands.add_parser("export-forecast-head")
    forecast.add_argument("--checkpoint", type=Path, required=True)
    forecast.add_argument("--head", required=True)
    forecast.add_argument("--encoder", type=Path, required=True)
    forecast.add_argument("--output", type=Path, required=True)
    forecast.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.command == "export-encoder":
        print(export_encoder(args.checkpoint, args.output, source=args.source, step=args.step))
    else:
        print(
            export_forecast_head(
                args.checkpoint, args.output, name=args.head, encoder=args.encoder, step=args.step
            )
        )


if __name__ == "__main__":
    main()
