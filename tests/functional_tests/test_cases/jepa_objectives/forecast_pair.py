# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Build a public-prefix and direct training-checkpoint oracle for deployment replay."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.nn.functional as F

from examples.jepa.checkpoint import _encoder, _forecast_head, _read_dense, encoder_payload
from examples.jepa.shared_training import SharedProfile, SharedTraining
from examples.timeseries.checkpoint import complete_iteration
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


@torch.no_grad()
def record(options):
    run = json.loads((options.checkpoint / "jepa.json").read_text())
    generation = complete_iteration(options.checkpoint, require_cursor=True)
    artifact = encoder_payload(options.encoder)["descriptor"]
    head = torch.load(options.head / "forecast_head.pt", map_location="cpu", weights_only=True)[
        "descriptor"
    ]
    groups = ProcessGroupCollection.use_mpu_process_groups()
    device = torch.device("cuda")
    model = _encoder(artifact, groups).to(device).eval()
    shards = model.sharded_state_dict(
        prefix="online.",
        metadata={
            "dp_cp_group": groups.dp_cp,
            "non_homogeneous_layers": run["non_homogeneous_layers"],
        },
    )
    training = dist_checkpointing.load({"encoder": shards}, str(generation))["encoder"]
    model.load_state_dict(
        {key.removeprefix("online."): value for key, value in training.items()}, strict=True
    )
    profile = SharedProfile(**run["profile"])
    reader = SharedTraining(options.manifest, profile)
    reader.device = device
    for index in range(reader.size):
        sample, views, queries = reader._sample("train", index, 0, index)
        view = next((v for v in views if v.valid and v.key.ordinal == 0), None)
        if head["channel"] is not None:
            queries = tuple(q for q in queries if q.coordinate == (head["channel"],))
        if view is not None and queries:
            break
    else:
        raise ValueError("no public forecast prefix in the realized training inventory")
    (query,) = queries
    activation = model(view).readout
    weights = _read_dense(generation, f"heads.{head['name']}.", _forecast_head(head).state_dict())
    weights = {key: value.to(device) for key, value in weights.items()}
    public = {
        "format": "jepa_public_prefix",
        "version": 1,
        "start": sample.start,
        "stop": sample.stop,
        "origin": sample.origin,
        "token_ids": view.token_ids,
    }
    if profile.modality == "video":
        public["pixels"] = view.payload.cpu()
        standard = F.linear(activation, weights["weight"], weights["bias"])
    else:
        payload = view.payload.encoded
        for field in ("slots", "geometry", "channel", "modality"):
            public[field] = getattr(payload, field).cpu()
        public["ticks"] = view.payload.ticks
        channel = weights["channel.weight"][0]
        horizon = activation.new_tensor([query.horizon / 60_000_000])
        standard = F.linear(
            torch.cat((activation, channel, horizon)),
            weights["projection.weight"],
            weights["projection.bias"],
        )
    standard = standard.float().reshape(head["output_shape"])
    normalizer = head["target_normalizer"]
    native = standard if normalizer is None else standard * normalizer["scale"] + normalizer["mean"]
    if head.get("native_activation") == "sigmoid":
        native = standard.sigmoid()
    options.output.mkdir(exist_ok=False)
    torch.save(public, options.output / "prefix.pt")
    (options.output / "expected.json").write_text(
        json.dumps(
            {
                "head": head["name"],
                "origin": sample.origin,
                "coordinate": list(query.coordinate),
                "horizon": query.horizon,
                "native_units": head["native_units"],
                "standardized": standard.tolist(),
                "native": native.tolist(),
            },
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/init"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(17)
            record(options)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
