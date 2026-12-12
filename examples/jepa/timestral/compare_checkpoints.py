# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare matched training checkpoints on CPU, including optimizer state for exact restart."""

import argparse
import json
import math
from pathlib import Path

import torch


def _check_exact(reference, candidate, name):
    if isinstance(reference, torch.Tensor):
        if (
            reference.shape != candidate.shape
            or reference.dtype != candidate.dtype
            or not torch.equal(
                reference.contiguous().reshape(-1).view(torch.uint8),
                candidate.contiguous().reshape(-1).view(torch.uint8),
            )
        ):
            raise ValueError(f"{name} differs")
    elif isinstance(reference, dict):
        if reference.keys() != candidate.keys():
            raise ValueError(f"{name} keys differ")
        for key in reference:
            _check_exact(reference[key], candidate[key], f"{name}.{key}")
    elif isinstance(reference, (list, tuple)):
        if len(reference) != len(candidate):
            raise ValueError(f"{name} lengths differ")
        for index, (left, right) in enumerate(zip(reference, candidate)):
            _check_exact(left, right, f"{name}[{index}]")
    elif reference != candidate:
        raise ValueError(f"{name} differs")


def compare(reference, candidate, exact=False):
    left, right = [
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        for path in (reference, candidate)
    ]
    if left["recipe"] != right["recipe"] or left["step"] != right["step"]:
        raise ValueError("the recipe, data, seed, batch and update count must match")
    if exact:
        _check_exact(left, right, "checkpoint")
        return dict(step=left["step"], exact=True, scopes=sorted(left), passed=True)
    report = {"step": left["step"], "threshold": 0.01, "passed": True}
    for scope in ("model", "ema"):
        ref, test = left[scope], right[scope]
        if ref.keys() != test.keys():
            raise ValueError(f"{scope} keys differ")
        errors = []
        for name, x in ref.items():
            y = test[name]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{scope}.{name} shape or dtype differs")
            if not x.is_floating_point():
                _check_exact(x, y, f"{scope}.{name}")
                continue
            delta = (x.double() - y.double()).norm().item()
            norm = x.double().norm().item()
            error = delta / norm if norm else (math.inf if delta else 0.0)
            errors.append((error, name))
        failures = sum(not math.isfinite(error) or error >= 0.01 for error, _ in errors)
        worst, tensor = max(errors, key=lambda e: e[0] if math.isfinite(e[0]) else math.inf)
        report[scope] = dict(
            count=len(errors),
            failed=failures,
            worst_relative_l2=worst if math.isfinite(worst) else None,
            tensor=tensor,
        )
        report["passed"] &= failures == 0
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    result = compare(args.reference, args.candidate, args.exact)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
