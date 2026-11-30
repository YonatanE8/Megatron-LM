# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Strict local checkpoint selection and explicit encoder-only export for dense temporal runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from torch.distributed.checkpoint import FileSystemReader

from examples.timeseries.data import _fsync_dir, _link, digest, json_bytes
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.timeseries.encoder import TemporalEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


def encoder_options(config):
    """Serialize forward semantics that cannot all be inferred from tensor shapes."""
    options = {
        k: getattr(config, k)
        for k in (
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "num_query_groups",
            "kv_channels",
            "ffn_hidden_size",
            "layernorm_epsilon",
            "add_bias_linear",
            "normalization",
            "gated_linear_unit",
            "qk_layernorm",
            "qk_l2_norm",
            "add_qkv_bias",
            "layernorm_zero_centered_gamma",
            "apply_residual_connection_post_layernorm",
            "softmax_type",
        )
    }
    options["activation"] = config.activation_func.__name__
    if options["activation"] not in ("gelu", "silu", "relu"):
        raise ValueError("unsupported activation for portable encoder export")
    return options


def encoder_config(features, descriptor=None):
    """Rebuild canonical dense topology and upgrade the original v1 smoke descriptor."""
    cfg = features["geometry"]
    info = descriptor or {}
    options = dict(info.get("encoder_options", {}))
    if not options:
        options.update(
            num_layers=cfg["layers"], hidden_size=cfg["width"], num_attention_heads=cfg["heads"]
        )
        for key in (
            "ffn_hidden_size",
            "layernorm_epsilon",
            "add_bias_linear",
            "normalization",
            "gated_linear_unit",
        ):
            if key in info:
                options[key] = info[key]
    activation = options.pop("activation", "gelu")
    funcs = {
        "gelu": torch.nn.functional.gelu,
        "silu": torch.nn.functional.silu,
        "relu": torch.nn.functional.relu,
    }
    if activation not in funcs:
        raise ValueError("unsupported encoder activation in checkpoint")
    return TransformerConfig(
        **options, activation_func=funcs[activation], attention_dropout=0.0, hidden_dropout=0.0
    )


def publish_descriptor(root, descriptor):
    """Bind the run directory to its one immutable input and model contract."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(descriptor)
    with NamedTemporaryFile(dir=root) as candidate:
        candidate.write(payload)
        candidate.flush()
        os.fsync(candidate.fileno())
        _link(Path(candidate.name), root / "temporal.json", hashlib.sha256(payload).hexdigest())
        _fsync_dir(root)


def complete_iteration(root, *, require_teacher=False):
    """Reject a torn tracker or truncated DCP file before Megatron attempts a resume."""
    root = Path(root)
    text = (root / "latest_checkpointed_iteration.txt").read_text().strip()
    if not text.isascii() or not text.isdecimal() or int(text) <= 0:
        raise ValueError(f"invalid checkpoint iteration {text!r}")
    path = root / f"iter_{int(text):07d}"
    dist_checkpointing.validation.verify_checkpoint(str(path))
    metadata = FileSystemReader(path).read_metadata()
    if require_teacher:
        entries = metadata.state_dict_metadata
        online = {
            key.removeprefix("online."): getattr(value, "size", None)
            for key, value in entries.items()
            if key.startswith("online.")
        }
        teacher = {
            key.removeprefix("target_ema."): getattr(value, "size", None)
            for key, value in entries.items()
            if key.startswith("target_ema.")
        }
        if not online or online != teacher:
            raise ValueError(f"incomplete online/teacher state at iteration {text}")
    lengths = {}
    for loc in metadata.storage_data.values():
        name = loc.relative_path
        if Path(name).is_absolute() or ".." in Path(name).parts or loc.offset < 0 or loc.length < 0:
            raise ValueError(f"invalid checkpoint region at iteration {text}")
        lengths[name] = max(lengths.get(name, 0), loc.offset + loc.length)
    if not lengths or any((path / name).stat().st_size < end for name, end in lengths.items()):
        raise ValueError(f"truncated checkpoint at iteration {text}")
    common = dist_checkpointing.load_common_state_dict(path)
    if common.get("iteration") != int(text):
        raise ValueError(f"tracker and common checkpoint iteration disagree at {text}")
    return path


def load_encoder(artifact, model, *, feature_contract):
    """Load exactly the exported frontend and backbone into a new model."""
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    version = payload.get("version")
    expected = {"version", "source", "features", "encoder"}
    if version == 2:
        expected.add("encoder_options")
    if version not in (1, 2) or set(payload) != expected:
        raise ValueError("unknown encoder artifact version or keys")
    if payload["features"] != feature_contract or payload["source"] not in ("online", "ema"):
        raise ValueError("incompatible encoder features")
    options = (
        payload.get("encoder_options")
        if version == 2
        else encoder_options(encoder_config(feature_contract))
    )
    if options != encoder_options(model.config):
        raise ValueError("incompatible encoder backbone options")
    weights = payload["encoder"]
    if model.config.pipeline_model_parallel_size > 1:
        local_keys = {}
        for name in model.state_dict():
            parts = name.split(".")
            if parts[:2] == ["block", "layers"]:
                parts[2] = str(model.block.layers[int(parts[2])].layer_number - 1)
            local_keys[name] = ".".join(parts)
        pp = model.pg_collection.pp
        by_stage = [None] * pp.size()
        torch.distributed.all_gather_object(by_stage, tuple(local_keys.values()), group=pp)
        all_keys = [key for keys in by_stage for key in keys]
        if len(all_keys) != len(set(all_keys)) or set(all_keys) != set(weights):
            raise ValueError("pipeline stages do not cover the exported encoder state exactly")
        weights = {local: weights[stored] for local, stored in local_keys.items()}
    model.load_state_dict(weights, strict=True)


def export_encoder(checkpoint, destination, *, source="online"):
    """Rebuild an encoder for strict loading from the selected durable Megatron generation.

    The standalone dense exporter uses one GPU and an isolated one-rank process group.
    """
    root = Path(checkpoint)
    path = complete_iteration(root)
    info = json.loads((root / "temporal.json").read_bytes())
    if info["version"] != 1 or source not in ("online", "ema"):
        raise ValueError("invalid temporal checkpoint version or encoder source")
    if torch.distributed.is_initialized():
        raise RuntimeError("run the standalone encoder exporter in a fresh process")
    feat = info["features"]
    cfg = feat["geometry"]
    prefix = "online." if source == "online" else "target_ema."
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as rendezvous:
        torch.distributed.init_process_group(
            "nccl", init_method=f"file://{rendezvous}/world", rank=0, world_size=1
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(cfg["seed"])
            pg = ProcessGroupCollection.use_mpu_process_groups()
            tc = encoder_config(feat, info)
            registry = feat["registry"]
            model = TemporalEncoder(
                tc,
                get_bert_layer_with_transformer_engine_spec(),
                slot_dim=cfg["slots"] * (4 + 2 * len(registry["flags"])),
                geometry_dim=2 * len(cfg["period_minutes"])
                + 4
                + int(bool(registry.get("unseen_channel_scales"))),
                channels=len(registry["channels"]),
                modalities=len({c["modality_id"] for c in registry["channels"]}),
                pg_collection=pg,
            ).cuda()
            meta = {
                "dp_cp_group": pg.dp_cp,
                "non_homogeneous_layers": info["non_homogeneous_layers"],
            }
            shards = model.sharded_state_dict(prefix=prefix, metadata=meta)
            loaded = dist_checkpointing.load(
                {"encoder": shards}, str(path), strict="raise_unexpected"
            )
            model.load_state_dict(
                {key.removeprefix(prefix): value for key, value in loaded["encoder"].items()},
                strict=True,
            )
            payload = {
                "version": 2,
                "encoder_options": encoder_options(tc),
                "source": source,
                "features": feat,
                "encoder": {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in model.state_dict().items()
                },
            }
            with NamedTemporaryFile(dir=destination) as temp:
                torch.save(payload, temp)
                temp.flush()
                os.fsync(temp.fileno())
                _link(Path(temp.name), destination / "encoder.pt", digest(temp.name))
                _fsync_dir(destination)
        finally:
            parallel_state.destroy_model_parallel()
            torch.distributed.destroy_process_group()
    return destination / "encoder.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["export-encoder"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", choices=["online", "ema"], default="online")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export_encoder(args.checkpoint, args.output, source=args.source))


if __name__ == "__main__":
    main()
