# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify tracker selection against real, immutable-generation DCP contents."""

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import FileSystemReader

from examples.timeseries.checkpoint import (
    _source_layout,
    _validate_source_layout,
    complete_iteration,
    encoder_config,
    encoder_options,
    load_encoder,
)
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing import ShardedTensor
from megatron.training.state import TrainState
from tests.unit_tests.test_utilities import Utils


def test_durable_tracker_rejects_partial_generation(tmp_path_dist_ckpt, run_config):
    Utils.initialize_model_parallel(1, 1)
    try:
        root = tmp_path_dist_ckpt / "temporal"
        generation = root / "iter_0000003"
        tracker = root / "latest_checkpointed_iteration.txt"
        if dist.get_rank() == 0:
            generation.mkdir(parents=True)
            tracker.write_text("3")
        dist.barrier()
        tensor = torch.arange(8, dtype=torch.float32, device="cuda")
        shard = ShardedTensor.from_rank_offsets("online.weight", tensor, replica_id=dist.get_rank())
        dist_checkpointing.save({"online.weight": shard, "iteration": 3}, str(generation))
        layout = _source_layout(
            generation,
            "online.",
            {"online.weight": shard},
            {"weight": tensor},
            {"dp": dist.get_world_size(), "input": {}},
        )
        assert layout["tensors"]["online.weight"] == {
            "shape": [8],
            "dtype": "torch.float32",
            "chunks": [[[0], [8]]],
        }
        _validate_source_layout(layout, {"weight": tensor}, "online")
        assert complete_iteration(root) == generation
        with pytest.raises(ValueError, match="incomplete online/teacher state at iteration 3"):
            complete_iteration(root, require_teacher=True)
        latest = root / "latest_train_state.pt"
        state = TrainState(iteration=3, consumed_train_samples=12)
        # All ranks must finish reading the previous generation before its tracker changes.
        dist.barrier()
        if dist.get_rank() == 0:
            torch.save(state.state_dict(), generation / "train_state.pt")
            torch.save(TrainState(iteration=2).state_dict(), latest)
        dist.barrier()
        with pytest.raises(ValueError, match="latest_train_state.pt disagrees"):
            complete_iteration(root)
        dist.barrier()
        if dist.get_rank() == 0:
            torch.save(TrainState(iteration=3, consumed_train_samples=8).state_dict(), latest)
        dist.barrier()
        with pytest.raises(ValueError, match="cursors disagree"):
            complete_iteration(root)
        dist.barrier()
        if dist.get_rank() == 0:
            torch.save(state.state_dict(), latest)
        dist.barrier()
        assert complete_iteration(root, step=3, require_cursor=True) == generation
        dist.barrier()
        if dist.get_rank() == 0:
            (generation / "train_state.pt").unlink()
        dist.barrier()
        with pytest.raises(ValueError, match="missing training cursor"):
            complete_iteration(root)
        for invalid in ("", "incomplete"):
            dist.barrier()
            if dist.get_rank() == 0:
                tracker.write_text(invalid)
            dist.barrier()
            with pytest.raises(ValueError, match="invalid checkpoint iteration"):
                complete_iteration(root)
        dist.barrier()
        if dist.get_rank() == 0:
            tracker.write_text("3")
            metadata = FileSystemReader(generation).read_metadata()
            loc = next(iter(metadata.storage_data.values()))
            with (generation / loc.relative_path).open("r+b") as stream:
                stream.truncate(0)
        dist.barrier()
        with pytest.raises(ValueError, match="truncated checkpoint at iteration 3"):
            complete_iteration(root)
        dist.barrier()
    finally:
        Utils.destroy_model_parallel()


def test_strict_backbone_options_reject_shape_compatible_mismatch(tmp_path):
    features = {"geometry": {"layers": 1, "width": 4, "heads": 1}}
    model = torch.nn.Linear(4, 4)
    model.config = encoder_config(features)
    artifact = tmp_path / "encoder.pt"
    payload = {"version": 1, "features": features, "encoder": model.state_dict(), "source": "ema"}
    torch.save(payload, artifact)
    load_encoder(artifact, model, feature_contract=features)
    payload.update(version=2, encoder_options=encoder_options(model.config))
    torch.save(payload, artifact)
    load_encoder(artifact, model, feature_contract=features)
    model.config.layernorm_epsilon *= 2
    with pytest.raises(ValueError, match="backbone options"):
        load_encoder(artifact, model, feature_contract=features)
    payload["predictor"] = model.state_dict()
    torch.save(payload, artifact)
    with pytest.raises(ValueError, match="version or keys"):
        load_encoder(artifact, model, feature_contract=features)


def test_transfer_preserves_feature_semantics_across_new_training_schedules(tmp_path):
    channels = [{"channel_id": 7}, {"channel_id": 2}]
    registry = {
        "channels": channels,
        "flags": ["usable", "estimated"],
        "canonical_units": ["V", "A"],
    }
    geometry = {"layers": 1, "heads": 1, "width": 4, "cell_minutes": 4, "slots": 4}
    source = {
        "geometry": {**geometry, "seed": 17, "train_iters": 8, "predictor_width": 32},
        "registry": registry,
    }
    target = {
        "geometry": {**geometry, "seed": 9, "train_iters": 3, "predictor_width": 16},
        "registry": {**registry, "channels": channels[::-1], "canonical_units": ["A", "V"]},
    }
    model = torch.nn.Linear(4, 4)
    model.config = encoder_config(source)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    artifact = tmp_path / "encoder.pt"
    torch.save(
        {"version": 1, "features": source, "source": "online", "encoder": original}, artifact
    )
    with torch.no_grad():
        model.weight.zero_()
    load_encoder(artifact, model, feature_contract=target)
    assert torch.equal(model.weight, original["weight"])
    for incompatible in (
        {**target, "geometry": {**target["geometry"], "cell_minutes": 1}},
        {**target, "registry": {**registry, "flags": registry["flags"][::-1]}},
    ):
        with pytest.raises(ValueError, match="incompatible encoder features"):
            load_encoder(artifact, model, feature_contract=incompatible)


def test_source_shards_must_cover_global_tensor_exactly_once():
    weights = {"weight": torch.zeros(4, 2)}
    spec = {
        "shape": [4, 2],
        "dtype": "torch.float32",
        "chunks": [[[0, 0], [2, 2]], [[2, 0], [2, 2]]],
    }
    layout = {
        "topology": {"dp": 1, "tensor_parallel": 2, "context_parallel": 1, "pipeline_parallel": 1},
        "bindings": {
            "weight": {
                "key": "online.weight",
                "offset": [0, 0],
                "shape": [4, 2],
                "dtype": "torch.float32",
            }
        },
        "tensors": {"online.weight": spec},
    }
    _validate_source_layout(layout, weights, "online")
    spec["chunks"][1][0][0] = 1
    with pytest.raises(ValueError, match="overlapping"):
        _validate_source_layout(layout, weights, "online")
    spec["chunks"].pop()
    with pytest.raises(ValueError, match="coverage"):
        _validate_source_layout(layout, weights, "online")


@pytest.mark.parametrize("damage", ["empty_offset", "outside", "alias", "swap", "orphan", "dtype"])
def test_export_binds_each_dense_layer_to_its_checkpoint_slice(damage):
    names = [f"block.layers.{i}.weight" for i in range(2)]
    key = "online.block.layers.weight"
    weights = {name: torch.zeros(4) for name in names}
    spec = {"shape": [2, 4], "dtype": "torch.bfloat16", "chunks": [[[0, 0], [2, 4]]]}
    bindings = {
        name: {"key": key, "offset": [i, 0], "shape": [4], "dtype": "torch.float32"}
        for i, name in enumerate(names)
    }
    layout = {
        "topology": {"dp": 1, "tensor_parallel": 1, "context_parallel": 1, "pipeline_parallel": 2},
        "tensors": {key: spec},
        "bindings": bindings,
    }
    _validate_source_layout(layout, weights, "online")
    if damage == "orphan":
        layout["tensors"]["online.unused"] = spec.copy()
    elif damage == "dtype":
        spec["dtype"] = "torch.int64"
    else:
        bindings[names[1]]["offset"] = {
            "empty_offset": [],
            "outside": [1, 3],
            "alias": [0, 0],
            "swap": [0, 0],
        }[damage]
        if damage == "swap":
            bindings[names[0]]["offset"] = [1, 0]
    with pytest.raises(ValueError, match="binding"):
        _validate_source_layout(layout, weights, "online")


def test_invalid_transfer_preserves_initialized_backbone(tmp_path):
    features = {"geometry": {"layers": 1, "width": 4, "heads": 1}}
    model = torch.nn.Linear(4, 4)
    model.config = encoder_config(features)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    bad = {"weight": torch.full_like(model.weight, 17), "bias": torch.ones(3)}
    artifact = tmp_path / "encoder.pt"
    torch.save({"version": 1, "features": features, "encoder": bad, "source": "online"}, artifact)
    with pytest.raises(ValueError, match="shape for bias"):
        load_encoder(artifact, model, feature_contract=features)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name])
