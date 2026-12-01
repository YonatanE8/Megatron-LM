# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Strict local checkpoint selection and explicit encoder-only export for dense temporal runs."""

import argparse
import hashlib
import json
import os
import sys
from math import prod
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
from megatron.temporal_data.schema import int64
from megatron.training.state import TrainState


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


def _generation_state(path, iteration):
    state = TrainState()
    state.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if state.iteration != iteration or state.release:
        raise ValueError(f"training state in {path.name} disagrees with iteration {iteration}")
    return state


def complete_iteration(root, *, require_teacher=False, step=None, require_cursor=False):
    """Check the selected generation and the trackers used by the standard Megatron loader."""
    root = Path(root)
    text = (root / "latest_checkpointed_iteration.txt").read_text().strip()
    if not text.isascii() or not text.isdecimal() or int(text) <= 0:
        raise ValueError(f"invalid checkpoint iteration {text!r}")
    tracked = int(text)
    iteration = tracked if step is None else step
    if type(iteration) is not int or iteration <= 0:
        raise ValueError(f"invalid checkpoint iteration {iteration!r}")
    latest = root / "latest_train_state.pt"
    latest_state = _generation_state(latest, tracked) if latest.exists() else None
    path = root / f"iter_{iteration:07d}"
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
            raise ValueError(f"incomplete online/teacher state at iteration {iteration}")
    lengths = {}
    for loc in metadata.storage_data.values():
        name = loc.relative_path
        if Path(name).is_absolute() or ".." in Path(name).parts or loc.offset < 0 or loc.length < 0:
            raise ValueError(f"invalid checkpoint region at iteration {iteration}")
        lengths[name] = max(lengths.get(name, 0), loc.offset + loc.length)
    if not lengths or any((path / name).stat().st_size < end for name, end in lengths.items()):
        raise ValueError(f"truncated checkpoint at iteration {iteration}")
    common = dist_checkpointing.load_common_state_dict(path)
    if common.get("iteration") != iteration:
        raise ValueError(f"tracker and common checkpoint iteration disagree at {iteration}")
    sidecar = path / "train_state.pt"
    if sidecar.exists():
        state = _generation_state(sidecar, iteration)
        if iteration == tracked and latest_state is not None and state != latest_state:
            raise ValueError("latest and generation training cursors disagree")
    elif latest_state is not None or (
        require_cursor and not hasattr(common.get("args"), "consumed_train_samples")
    ):
        raise ValueError(f"missing training cursor at iteration {iteration}")
    return path


def _source_layout(path, prefix, shards, weights, descriptor):
    metadata = FileSystemReader(path).read_metadata().state_dict_metadata
    inventory = {
        name: {
            "shape": list(entry.size),
            "dtype": str(entry.properties.dtype),
            "chunks": [[list(chunk.offsets), list(chunk.sizes)] for chunk in entry.chunks],
        }
        for name, entry in metadata.items()
        if name.startswith(prefix) and hasattr(entry, "chunks")
    }
    bindings = {}
    for name, value in weights.items():
        if not isinstance(value, torch.Tensor):
            continue
        shard = shards.get(prefix + name)
        if getattr(shard, "key", None) not in inventory:
            # Transformer Engine serializes its non-parameter extra state as an object.
            if name.endswith("_extra_state"):
                continue
            raise ValueError(f"missing DCP tensor metadata for {name}")
        # Gated FC1 uses a factory for its two chunks. Their union is the dense layer.
        offset = getattr(shard, "global_offset", None)
        if offset is None:
            offset = min(part.global_offset for part in shard.build())
        bindings[name] = {
            "key": shard.key,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "offset": list(offset),
        }
    topology = {
        "dp": descriptor["dp"],
        **{
            k: descriptor["input"].get(k, 1)
            for k in ("tensor_parallel", "pipeline_parallel", "context_parallel")
        },
    }
    return {"topology": topology, "tensors": inventory, "bindings": bindings}


def _validate_source_layout(layout, weights, source, *, gated=False):
    if (
        set(layout) != {"topology", "tensors", "bindings"}
        or set(layout["topology"])
        != {"dp", "tensor_parallel", "pipeline_parallel", "context_parallel"}
        or any(type(n) is not int or n < 1 for n in layout["topology"].values())
    ):
        raise ValueError("invalid encoder source topology")
    bindings, tensors = layout["bindings"], layout["tensors"]
    required = {
        k
        for k, v in weights.items()
        if isinstance(v, torch.Tensor) and not k.endswith("_extra_state")
    }
    if not required <= bindings.keys() or set(bindings) - weights.keys() or not tensors:
        raise ValueError("incomplete encoder shard bindings")
    prefix = "online." if source == "online" else "target_ema."
    for name, spec in tensors.items():
        if not name.startswith(prefix):
            raise ValueError("foreign tensor in encoder shard metadata")
        shape, chunks = spec["shape"], spec["chunks"]
        volume = 0
        if any(type(n) is not int or n < 0 for n in shape) or not chunks:
            raise ValueError("invalid encoder global shape")
        for i, (offset, size) in enumerate(chunks):
            if (
                len(offset) != len(shape)
                or len(size) != len(shape)
                or any(
                    type(o) is not int or type(n) is not int or o < 0 or n < 0 or o + n > g
                    for o, n, g in zip(offset, size, shape)
                )
            ):
                raise ValueError("encoder shard lies outside its global tensor")
            if prod(size) and any(
                prod(other_size)
                and all(
                    a < b + m and b < a + n for a, n, b, m in zip(offset, size, other, other_size)
                )
                for other, other_size in chunks[:i]
            ):
                raise ValueError("overlapping encoder shards")
            volume += prod(size)
        if volume != prod(shape):
            raise ValueError("incomplete encoder shard coverage")
    bound_elements = dict.fromkeys(tensors, 0)
    for name, binding in bindings.items():
        value = weights[name]
        key = binding["key"]
        spec = tensors.get(key)
        if (
            spec is None
            or binding["shape"] != list(value.shape)
            or binding["dtype"] != str(value.dtype)
            or not (
                spec["dtype"] == str(value.dtype)
                or value.dtype == torch.float32
                and spec["dtype"] in ("torch.bfloat16", "torch.float16")
            )
        ):
            raise ValueError("incompatible encoder shard binding")

        # Core either stores a layer under its own key or prepends its layer index
        # to a homogeneous global tensor. Export reconstructs full TP dimensions.
        shape = list(value.shape)
        offset = [0] * value.ndim
        if key != prefix + name:
            parts = name.split(".")
            if (
                parts[:2] != ["block", "layers"]
                or len(parts) < 4
                or not parts[2].isdecimal()
                or key != prefix + ".".join(parts[:2] + parts[3:])
                or len(spec["shape"]) != value.ndim + 1
            ):
                raise ValueError("invalid encoder shard binding key")
            layer = int(parts[2])
            if parts[2] != str(layer) or layer >= spec["shape"][0]:
                raise ValueError("invalid encoder shard binding layer")
            shape.insert(0, spec["shape"][0])
            offset.insert(0, layer)
        # Earlier v3 exports omitted the factory offset for gated FC1. Its layer
        # and full dense extent are recoverable from the same canonical key.
        legacy_factory = gated and name.endswith((".mlp.linear_fc1.weight", ".mlp.linear_fc1.bias"))
        actual = binding["offset"]
        if shape != spec["shape"] or not (
            actual == offset
            and all(type(v) is int for v in actual)
            or legacy_factory
            and actual == []
        ):
            raise ValueError("invalid encoder shard binding extent or offset")
        bound_elements[key] += value.numel()
    if {b["key"] for b in bindings.values()} != tensors.keys() or any(
        count != prod(tensors[key]["shape"]) for key, count in bound_elements.items()
    ):
        raise ValueError("incomplete encoder shard binding coverage")


def _transfer_features(features):
    """Select encoder semantics from v1–v3 descriptors that also record training provenance."""
    training_fields = {
        "predictor_width",
        "predictor_heads",
        "predictor_layers",
        "momentum",
        "mask_fraction",
        "seed",
        "global_batch_size",
        "train_iters",
    }
    result = {
        **features,
        "geometry": {k: v for k, v in features["geometry"].items() if k not in training_fields},
    }
    if "registry" in features:
        registry = features["registry"]
        # Feature columns use stable channel and modality IDs. The flag order is positional.
        result["registry"] = {
            **registry,
            "channels": sorted(registry["channels"], key=lambda ch: ch["channel_id"]),
            "canonical_units": sorted(registry["canonical_units"]),
        }
    return result


def load_encoder(artifact, model, *, feature_contract):
    """Load exactly the exported frontend and backbone into a new model."""
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    version = payload.get("version")
    expected = {"version", "source", "features", "encoder"}
    if version in (2, 3):
        expected.add("encoder_options")
    if version == 3:
        expected.add("source_layout")
    if type(version) is not int or version not in (1, 2, 3) or set(payload) != expected:
        raise ValueError("unknown encoder artifact version or keys")
    if payload["source"] not in ("online", "ema") or _transfer_features(
        payload["features"]
    ) != _transfer_features(feature_contract):
        raise ValueError("incompatible encoder features")
    options = (
        payload.get("encoder_options")
        if version in (2, 3)
        else encoder_options(encoder_config(feature_contract))
    )
    if options != encoder_options(model.config):
        raise ValueError("incompatible encoder backbone options")
    weights = payload["encoder"]
    if version == 3:
        _validate_source_layout(
            payload["source_layout"], weights, payload["source"], gated=options["gated_linear_unit"]
        )
    state = model.state_dict()
    local_keys = {name: name for name in state}
    pipeline = model.config.pipeline_model_parallel_size > 1
    if pipeline:
        for name in state:
            parts = name.split(".")
            if parts[:2] == ["block", "layers"]:
                parts[2] = str(model.block.layers[int(parts[2])].layer_number - 1)
            local_keys[name] = ".".join(parts)
    shapes = {
        stored: (
            tuple(state[name].shape)
            if isinstance(state[name], torch.Tensor) and not name.endswith("_extra_state")
            else None
        )
        for name, stored in local_keys.items()
    }
    by_stage = [shapes]
    if pipeline:
        pp = model.pg_collection.pp
        by_stage = [None] * pp.size()
        torch.distributed.all_gather_object(by_stage, shapes, group=pp)
    all_shapes = {name: shape for stage in by_stage for name, shape in stage.items()}
    if len(all_shapes) != sum(map(len, by_stage)) or all_shapes.keys() != weights.keys():
        raise ValueError("encoder keys do not cover the backbone exactly")
    for name, shape in all_shapes.items():
        if shape is not None and (
            not isinstance(weights[name], torch.Tensor) or tuple(weights[name].shape) != shape
        ):
            raise ValueError(f"incompatible encoder parameter shape for {name}")
    weights = {local: weights[stored] for local, stored in local_keys.items()}
    model.load_state_dict(weights, strict=True)


def export_encoder(checkpoint, destination, *, source="online"):
    """Rebuild an encoder for strict loading from the selected durable Megatron generation.

    The standalone dense exporter uses one GPU and an isolated one-rank process group.
    """
    root = Path(checkpoint)
    path = complete_iteration(root)
    info = json.loads((root / "temporal.json").read_bytes())
    if int64(info.get("version"), "checkpoint version") != 1 or source not in ("online", "ema"):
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
            layout = _source_layout(path, prefix, shards, model.state_dict(), info)
            loaded = dist_checkpointing.load(
                {"encoder": shards}, str(path), strict="raise_unexpected"
            )
            model.load_state_dict(
                {key.removeprefix(prefix): value for key, value in loaded["encoder"].items()},
                strict=True,
            )
            payload = {
                "version": 3,
                "source_layout": layout,
                "encoder_options": encoder_options(tc),
                "source": source,
                "features": feat,
                "encoder": {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in model.state_dict().items()
                },
            }
            _validate_source_layout(layout, payload["encoder"], source)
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
    """Export a portable online or EMA encoder from a completed checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["export-encoder"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", choices=["online", "ema"], default="online")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(str(export_encoder(args.checkpoint, args.output, source=args.source)) + "\n")


if __name__ == "__main__":
    main()
