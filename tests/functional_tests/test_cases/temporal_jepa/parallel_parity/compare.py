# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare resharded weights, EMA, Adam moments, first gradients and exact sample identities."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from examples.timeseries.checkpoint import complete_iteration
from megatron.core.dist_checkpointing.serialization import load_plain_tensors


def trace(root):
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    views = sorted(
        (entry["cursor"], entry["window"], entry["view"], entry["support"])
        for path in root.glob("train-rank-*.jsonl")
        for entry in read(path)
    )
    owners = [read(path) for path in sorted(root.glob("metrics-rank-*.jsonl"))]
    metrics = [m for m in owners if "latent_mae" in m[0]]
    if not metrics or not views:
        raise AssertionError("missing view or metric evidence")
    for replica in metrics[1:]:
        for a, b in zip(metrics[0], replica, strict=True):
            assert (a["latent_mae-count"], a["latent_mae"], a["updates"]) == (
                b["latent_mae-count"],
                b["latent_mae"],
                b["updates"],
            )
    return views, metrics[0], [m[0]["groups"] for m in owners]


def tensors(path):
    state = load_plain_tensors(str(path))
    selected = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        if (
            name.startswith(
                (
                    "online.",
                    "target_ema.",
                    "predictor.",
                    "optimizer.state.exp_avg.",
                    "optimizer.state.exp_avg_sq.",
                )
            )
            and value.is_floating_point()
        ):
            selected[name] = value.detach().cpu().double()
    for prefix in (
        "online.",
        "target_ema.",
        "predictor.",
        "optimizer.state.exp_avg.",
        "optimizer.state.exp_avg_sq.",
    ):
        if not any(k.startswith(prefix) for k in selected):
            raise AssertionError("missing checkpoint tensor family " + prefix)
    return selected


def verify(reference, candidate, precision):
    atol, rtol = (1e-5, 1e-4) if precision == "fp32" else (2e-2, 2e-2)
    a, ma, _ = trace(reference / "trace")
    b, mb, groups = trace(candidate / "trace")
    if a != b or len(ma) != 2:
        raise AssertionError("window IDs or views differ across training geometries")
    failures = []
    for left, right in zip(ma, mb, strict=True):
        assert (
            left["latent_mae-count"] == right["latent_mae-count"]
            and left["updates"] == right["updates"]
        )
        if abs(left["latent_mae"] - right["latent_mae"]) > atol + rtol * abs(left["latent_mae"]):
            failures.append(f"step {left['updates']} loss")
    if any(complete_iteration(p / "save").name != "iter_0000002" for p in (reference, candidate)):
        raise AssertionError("expected two durable updates")
    errors = []
    for step in (1, 2):
        left, right = (tensors(p / "save" / f"iter_{step:07d}") for p in (reference, candidate))
        if left.keys() != right.keys():
            raise AssertionError(f"unmatched tensor keys {left.keys()^right.keys()}")
        for name, x in left.items():
            y = right[name]
            assert x.shape == y.shape
            gradient = step == 1 and name.startswith("optimizer.state.exp_avg.")
            if gradient:
                # The recipe uses fresh Adam with beta1=0.9. Its first moment is 0.1*g.
                x, y = x / 0.1, y / 0.1
            delta = y - x
            max_abs = float(delta.abs().max())
            denom = float(x.norm())
            rel_l2 = float(delta.norm()) / max(denom, 1e-30)
            significant = denom > 1e-5 * max(1, x.numel() ** 0.5)
            if not torch.allclose(x, y, atol=atol, rtol=rtol) or (
                precision == "bf16" and gradient and significant and rel_l2 > 0.03
            ):
                failures.append(f"{step}/{name}")
            errors.append(
                {
                    "step": step,
                    "name": name,
                    "gradient": gradient,
                    "absolute": max_abs,
                    "relative_l2": rel_l2,
                }
            )
    return {
        "groups": groups,
        "views": len(a),
        "updates": len(ma),
        "errors": errors,
        "failures": failures,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    opts = p.parse_args()
    with TemporaryDirectory() as tmp:
        dist.init_process_group("nccl", rank=0, world_size=1, init_method=f"file://{tmp}/verify")
        try:
            report = verify(opts.reference, opts.candidate, opts.precision)
            with opts.output.open("x") as f:
                json.dump(report, f, allow_nan=False)
            if report["failures"]:
                raise AssertionError(report["failures"][:8])
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
