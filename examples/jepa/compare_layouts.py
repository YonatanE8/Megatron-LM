# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare trained JEPA tensors from two verified Megatron layouts."""

import argparse
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

MAX_RELATIVE_L2 = 0.01
_MASTER = "optimizer.state.fp32_param."
_RESHARDED_MASTER = "optimizer.state.param."
_STACKED_LAYERS = re.compile(r"\bblock\.layers\.(?=[a-zA-Z_])")


def _logical_tensors(name, tensor):
    # A homogeneous Core TransformerBlock stores layers on an extra leading
    # axis. Heterogeneous checkpoints already include the layer index in the key.
    match = _STACKED_LAYERS.search(name)
    # Transformer Engine also stores opaque, per-shard auxiliary state below
    # the layer prefix. Its serialized bytes have no leading model-layer axis.
    field = name.rsplit(".", 1)[-1].partition("/")[0]
    if match is None or field == "_extra_state":
        yield name, tensor
        return
    if tensor.ndim == 0 or tensor.size(0) == 0:
        raise ValueError(f"{name}: missing TransformerBlock layer axis")
    split = match.end()
    for layer, value in enumerate(tensor.unbind(0)):
        yield f"{name[:split]}{layer}.{name[split:]}", value


def _logical_state(state):
    result = {}
    for key, value in state.items():
        members = (
            _logical_tensors(key, value) if isinstance(value, torch.Tensor) else [(key, value)]
        )
        for name, member in members:
            if name in result:
                raise ValueError(f"duplicate logical checkpoint key: {name}")
            result[name] = member
    return result


def relative_l2(actual, expected):
    """Return the whole-tensor relative error, with exact equality for zero references."""
    actual, expected = actual.double(), expected.double()
    norm = expected.norm().item()
    delta = (actual - expected).norm().item()
    if not math.isfinite(delta) or not math.isfinite(norm):
        return math.inf
    if norm == 0:
        return math.inf if delta else 0.0
    return delta / norm


def require_layout_tensor(actual, expected, name):
    """Enforce the same strict ceiling for a layout's activation or gradient."""
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: tensor shapes differ")
    members = zip(_logical_tensors(name, actual), _logical_tensors(name, expected), strict=True)
    error, key = max((relative_l2(observed, ref), key) for (key, observed), (_, ref) in members)
    if error >= MAX_RELATIVE_L2:
        raise AssertionError(f"{key}: relative L2 error {error:.8g} must be < {MAX_RELATIVE_L2}")
    torch.testing.assert_close(
        actual, expected, atol=0.02, rtol=0.02, msg=lambda why: f"{name}: {why}"
    )


def compare_layouts(control, candidate, *, precision, report_rejection=False):
    """Audit every model and optimizer tensor against the agreed precision limits."""
    from examples.timeseries.verify_resume import load_generation

    return _compare_generations(
        load_generation(control),
        load_generation(candidate),
        precision,
        report_rejection=report_rejection,
    )


def _optimizer_masters(state, other):
    # Fully reshardable AdamW stores the model-space master for every parameter.
    # Regular AdamW stores only distinct master copies for reduced-precision parameters.
    mapped = dict(state)
    for key, value in state.items():
        if key.startswith(_RESHARDED_MASTER):
            name = _MASTER + key.removeprefix(_RESHARDED_MASTER)
            if name in mapped:
                torch.testing.assert_close(value, mapped[name], atol=0, rtol=0)
            mapped[name] = mapped.pop(key)
    for key in other:
        if not key.startswith((_MASTER, _RESHARDED_MASTER)):
            continue
        name = key.split(".", 3)[3]
        parameter = state.get(name)
        master = _MASTER + name
        if (
            master not in mapped
            and isinstance(parameter, torch.Tensor)
            and parameter.dtype == torch.float32
            and f"optimizer.state.exp_avg.{name}" in state
            and f"optimizer.state.exp_avg_sq.{name}" in state
        ):
            mapped[master] = parameter
    return mapped


def _compare_generations(lhs, rhs, precision, *, report_rejection=False):
    # RNG and metadata are bound to the selected execution layout. Same-layout
    # strict comparison remains the responsibility of verify_resume.
    lhs, rhs = _logical_state(lhs), _logical_state(rhs)
    lhs, rhs = _optimizer_masters(lhs, rhs), _optimizer_masters(rhs, lhs)
    keys = {
        key
        for key, tensor in lhs.items()
        if isinstance(tensor, torch.Tensor) and not key.startswith("rng_state")
    }
    candidate_keys = {
        key
        for key, tensor in rhs.items()
        if isinstance(tensor, torch.Tensor) and not key.startswith("rng_state")
    }
    if keys != candidate_keys:
        raise ValueError(
            "checkpoint tensor key coverage differs between layouts. "
            f"Only in control: {sorted(keys - candidate_keys)[:5]}. "
            f"Only in candidate: {sorted(candidate_keys - keys)[:5]}."
        )
    atol, rtol = (0.02, 0.02) if precision == "bf16" else (1e-5, 1e-4)
    if (
        lhs["iteration"] != rhs["iteration"]
        or lhs["train_state"]["consumed_train_samples"].item()
        != rhs["train_state"]["consumed_train_samples"].item()
    ):
        raise ValueError("layout comparison requires the same attempt and real sample counts")
    result = {}
    elementwise_failures = []
    for key in sorted(keys):
        a, b = lhs[key], rhs[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{key}: tensor shapes or dtypes differ between layouts")
        if not a.is_floating_point():
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            continue
        a, b = a.double(), b.double()
        try:
            torch.testing.assert_close(b, a, atol=atol, rtol=rtol, msg=lambda why: f"{key}: {why}")
        except AssertionError as exc:
            elementwise_failures.append(str(exc))
        result[key] = {
            "max_absolute_error": (a - b).abs().max().item() if a.numel() else 0,
            "relative_l2": relative_l2(b, a),
        }
    if not result:
        raise ValueError("layout comparison found no floating-point checkpoint tensors")
    worst = max(result, key=lambda key: result[key]["relative_l2"])
    error = result[worst]["relative_l2"]
    if not report_rejection and error >= MAX_RELATIVE_L2:
        failures = sum(row["relative_l2"] >= MAX_RELATIVE_L2 for row in result.values())
        raise ValueError(
            f"{failures}/{len(result)} {precision} tensors outside the relative L2 limit "
            f"< {MAX_RELATIVE_L2}. Largest deviation: {worst}: {error:.8g}"
        )
    if not report_rejection and elementwise_failures:
        raise AssertionError("\n".join(elementwise_failures))
    report = {
        "precision": precision,
        "attempt": lhs["iteration"],
        "max_relative_l2": error,
        "worst_tensor": worst,
        "tensors": result,
    }
    if report_rejection:
        report["passed"] = error < MAX_RELATIVE_L2 and not elementwise_failures
        report["elementwise_failures"] = elementwise_failures
        for row in result.values():
            for field, value in row.items():
                if not math.isfinite(value):
                    row[field] = str(value)
        report["max_relative_l2"] = result[worst]["relative_l2"]
    return report


def main():
    """Read comparable dense and candidate generations in an independent process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--precision", required=True, choices=("fp32", "bf16"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--report-rejection",
        action="store_true",
        help="write failed numerical comparisons and exit with status 3",
    )
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{scratch}/compare"
        )
        try:
            outcome = compare_layouts(
                args.control,
                args.candidate,
                precision=args.precision,
                report_rejection=args.report_rejection,
            )
        finally:
            dist.destroy_process_group()
    report = json.dumps(outcome, sort_keys=True, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    if not outcome.get("passed", True):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
