# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check encoder mutation, optimizer membership and head updates in durable fits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from examples.jepa.checkpoint import encoder_payload, restore_encoder
from examples.jepa.evaluate import _load_shared_fit, load_forecast
from examples.timeseries.verify_resume import load_generation
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def verify(root, original, mode):
    """Use model weights and the saved optimizer to verify the selected fit policy."""
    binding = json.loads((root / "jepa.json").read_text())
    groups = ProcessGroupCollection.use_mpu_process_groups()
    source, _ = restore_encoder(encoder_payload(original), groups=groups)
    if binding["format"] == "jepa_weather_fit":
        fitted, _ = load_forecast(root)
    else:
        fitted = _load_shared_fit(root, binding, groups, torch.device("cuda"), step=None)
    before = source.state_dict()
    after = fitted.encoder.state_dict()
    if set(before) != set(after):
        raise ValueError("encoder coverage differs after fitting")
    tensors = {
        key: (x.detach().cpu(), after[key].detach().cpu())
        for key, x in before.items()
        if isinstance(x, torch.Tensor) and x.is_floating_point()
    }
    maximum = max(
        float((left.float() - right.float()).abs().max())
        for left, right in tensors.values()
        if left.numel()
    )
    changed = sum(not torch.equal(left, right) for left, right in tensors.values())
    state = load_generation(root)
    head_moments = [x for key, x in state.items() if "exp_avg.head." in key]
    encoder_moments = [x for key, x in state.items() if "exp_avg.encoder." in key]
    if not any(bool(tensor.count_nonzero()) for tensor in head_moments):
        raise ValueError("fit checkpoint has no observed head update")
    if binding.get("task") == "video_classification":
        for parameter in ("query", "attentive.in_proj_weight"):
            moments = [
                value for key, value in state.items() if key.endswith(f"exp_avg.{parameter}")
            ]
            if len(moments) != 1 or not bool(moments[0].count_nonzero()):
                raise ValueError(f"video classification fit did not update {parameter}")
    if mode == "frozen":
        if encoder_moments or changed:
            raise ValueError("frozen fit changed encoder weights or optimizer membership")
    elif not changed or not any(bool(tensor.count_nonzero()) for tensor in encoder_moments):
        raise ValueError("full fit did not update encoder weights and moments")
    return {
        "mode": mode,
        "encoder_tensors": len(tensors),
        "changed_encoder_tensors": changed,
        "max_encoder_change": maximum,
        "head_moments": len(head_moments),
        "encoder_moments": len(encoder_moments),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("frozen", "full"))
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/init"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(17)
            report = verify(options.fit, options.encoder, options.mode)
            with options.output.open("x") as stream:
                stream.write(json.dumps(report, sort_keys=True) + "\n")
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
