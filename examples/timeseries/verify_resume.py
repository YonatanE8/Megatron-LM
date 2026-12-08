# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare final, independently restored temporal JEPA checkpoints and their actual view traces."""

import argparse
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist


def load_generation(root):
    """Restore the selected generation to CPU tensors for independent comparison."""
    from examples.timeseries.checkpoint import complete_iteration
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.serialization import load_sharded_metadata

    path = complete_iteration(root)
    templates = {
        k: v for k, v in load_sharded_metadata(str(path)).items() if v.key != "common_state"
    }
    loaded = dist_checkpointing.load(templates, str(path))
    keys = set(templates) | {"iteration", "opt_param_scheduler"}
    if "optimizer" in loaded:
        keys.add("optimizer")
    state = {k: loaded[k] for k in keys}
    if "train_state_metadata" in loaded:
        state["train_state_metadata"] = loaded["train_state_metadata"]
    state["train_state"] = torch.load(
        path / "train_state.pt", map_location="cpu", weights_only=True
    )
    return state


def compare(left, right, path, errors):
    """Compare nested state recursively and record errors for floating-point tensors."""
    if type(left) is not type(right):
        raise AssertionError(f"{path}: types differ")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"{path}: keys differ by {left.keys() ^ right.keys()}")
        for k, v in left.items():
            compare(v, right[k], f"{path}/{k}", errors)
    elif isinstance(left, (list, tuple)):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            compare(a, b, f"{path}/{i}", errors)
    elif isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape:
            raise AssertionError(f"{path}: tensor metadata differs")
        if left.is_floating_point() and left.numel():
            errors[path] = float((left.double() - right.double()).abs().max())
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=lambda why: f"{path}: {why}")
        if left.layout == torch.strided and (left.is_floating_point() or left.is_complex()):
            # Numeric equality accepts opposite signs of zero. Compare logical elements
            # in the same order even when the two loaded tensors have different strides.
            bits = [
                value.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
                for value in (left, right)
            ]
            if not torch.equal(*bits):
                raise AssertionError(f"{path}: floating-point bit patterns differ")
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, strict=True, err_msg=path)
        if left.dtype.kind in "fc" and left.tobytes() != right.tobytes():
            raise AssertionError(f"{path}: floating-point bit patterns differ")
    elif isinstance(left, io.BytesIO):
        if left.getvalue() != right.getvalue():
            raise AssertionError(f"{path}: serialized bytes differ")
    elif left != right:
        raise AssertionError(f"{path}: values differ")
    elif isinstance(left, (float, complex, np.floating, np.complexfloating)):
        if np.asarray(left).tobytes() != np.asarray(right).tobytes():
            raise AssertionError(f"{path}: floating-point bit patterns differ")


def verify(control, resumed, control_trace, resumed_trace, updates):
    """Check committed windows, view traces and restored training state."""
    if (control / "temporal.json").read_bytes() != (resumed / "temporal.json").read_bytes():
        raise AssertionError("feature descriptors differ")
    descriptor = json.loads((control / "temporal.json").read_bytes())
    batch = descriptor["input"]["geometry"]["global_batch_size"]
    windows = []
    for rank in range(descriptor["dp"]):
        name = f"train-rank-{rank}.jsonl"
        left, right = (
            [json.loads(line) for line in (p / name).read_text().splitlines()]
            for p in (control_trace, resumed_trace)
        )
        if left != right:
            raise AssertionError(f"rank {rank} sample/view traces differ")
        windows.extend(left)
    if len(windows) != updates * batch:
        raise AssertionError("unexpected scheduled slot count")
    real = [w for w in windows if w["window"] is not None]
    if len({(w.get("epoch", 0), w["window"]) for w in real}) != len(real):
        raise AssertionError("duplicate real window in a training epoch")
    epoch_windows = descriptor["input"].get("epoch_schedule", {}).get("windows")
    cursor = 0
    for start in sorted({w["cursor"] for w in windows}):
        slots = [w for w in windows if w["cursor"] == start]
        if start != cursor or len(slots) != batch:
            raise AssertionError("invalid global batch or committed cursor")
        actual = [w for w in slots if w["window"] is not None]
        expected = (
            batch if epoch_windows is None else min(batch, epoch_windows - cursor % epoch_windows)
        )
        epoch = 0 if epoch_windows is None else cursor // epoch_windows
        if len(actual) != expected or any(w.get("epoch", 0) != epoch for w in actual):
            raise AssertionError("incorrect epoch, real-window count or tail padding")
        cursor += len(actual)
    state, replay = load_generation(control), load_generation(resumed)
    for required in ("online.", "predictor.", "target_ema.", "optimizer.", "rng_state"):
        if not any(k.startswith(required) for k in state):
            raise AssertionError(f"missing checkpoint family {required}")
    if int(state["committed_updates"]) != updates or state["iteration"] != updates:
        raise AssertionError("incorrect committed update count")
    if int(state["train_state"]["consumed_train_samples"]) != len(real):
        raise AssertionError("checkpoint sample counter differs from the actual window trace")
    errors = {}
    compare(state, replay, "checkpoint", errors)
    return {
        "updates": updates,
        "windows": len(real),
        "dummy_slots": len(windows) - len(real),
        "epochs": sorted({w.get("epoch", 0) for w in real}),
        "float_tensors_compared": len(errors),
        "max_absolute_error": max(errors.values()),
        "views_identical": True,
    }


def main():
    """Compare the control and resumed runs and report the result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("control", "resumed", "control-trace", "resumed-trace"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8)
    args = parser.parse_args()
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/verification"
        )
        try:
            sys.stdout.write(json.dumps(verify(**vars(args)), sort_keys=True) + "\n")
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
