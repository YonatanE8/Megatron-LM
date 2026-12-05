# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apply an exported forecast pair to one already prepared public prefix."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from examples.jepa.checkpoint import load_encoder, load_forecast_head
from examples.jepa.targets import next_video_query
from megatron.core import parallel_state
from megatron.core.models.jepa.multiview import PublicView, QueryKey, SampleKey, ViewKey, ViewRole
from megatron.core.models.timeseries.encoder import EncodedViewInput, PrefixInput
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def _public_inputs(prefix, head, *, device):
    if (
        prefix["format"] != "jepa_public_prefix"
        or type(prefix["version"]) is not int
        or prefix["version"] != 1
    ):
        raise ValueError("unsupported public prefix schema")
    start, stop, origin = (prefix[key] for key in ("start", "stop", "origin"))
    sample = SampleKey("public", "1", "inference", "input", "prefix", "prefix", start, stop, origin)
    key = ViewKey(sample, 0, ViewRole.GLOBAL, "forecast_public_prefix")
    tokens = tuple(tuple(coords) for coords in prefix["token_ids"])
    if not tokens:
        raise ValueError("forecast prefix requires at least one public token")
    if head["horizon_frames"] is not None:
        frames = head["prefix_frames"]
        pixels = prefix["pixels"]
        if pixels.ndim != 4 or pixels.shape[:2] != (frames, 3):
            raise ValueError("public video prefix differs from the trained frame geometry")
        query = next_video_query(sample, start=start, frames=frames, stride=head["prefix_stride"])
        return PublicView(key, tokens, pixels.to(device)), query
    encoded = EncodedViewInput(
        *(prefix[field].to(device) for field in ("slots", "geometry", "channel", "modality"))
    )
    ticks = tuple(prefix["ticks"])
    if (
        len(ticks) != len(tokens)
        or len(encoded.channel) != len(tokens)
        or any(type(tick) is not int or tick > origin for tick in ticks)
    ):
        raise ValueError("public series prefix has inconsistent coordinates or visibility")
    query = QueryKey(sample, head["horizon_us"], (head["channel"],))
    return PublicView(key, tokens, PrefixInput(encoded, ticks, origin)), query


@torch.inference_mode()
def predict(encoder, head, prefix, *, groups, device):
    """Read only a deployment pair and public evidence, then report calibrated output."""
    regressor, contract = load_forecast_head(head, encoder)
    backbone, _ = load_encoder(encoder, groups=groups)
    view, query = _public_inputs(prefix, contract, device=device)
    readout = backbone.to(device).eval()(view).readout
    output = regressor.to(device).eval()({view.key.sample: readout}, (query,)).values.float()[0]
    normalizer = contract["target_normalizer"]
    native = output if normalizer is None else output * normalizer["scale"] + normalizer["mean"]
    if contract.get("native_activation") == "sigmoid":
        native = output.sigmoid()
    return {
        "head": contract["name"],
        "origin": view.key.sample.origin,
        "horizon": query.horizon,
        "coordinate": list(query.coordinate),
        "standardized": output.tolist(),
        "native": native.tolist(),
        "native_units": contract["native_units"],
    }


def main():
    """Restore the paired artifacts in a standalone inference process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--prefix", required=True, type=Path)
    args = parser.parse_args()
    prefix = torch.load(args.prefix, map_location="cpu", weights_only=True)
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/init"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(17)
            groups = ProcessGroupCollection.use_mpu_process_groups()
            report = predict(
                args.encoder, args.head, prefix, groups=groups, device=torch.device("cuda")
            )
            print(json.dumps(report, allow_nan=False))
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
