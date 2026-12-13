"""Compare complete H100 updates with scoped, independent reference and restart processes."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from examples.jepa.timestral.benchmark_h100 import confirmation_result, measurement
from examples.jepa.timestral.compare_checkpoints import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--component", type=Path)
    parser.add_argument(
        "--restart-152-only",
        action="store_true",
        help="reproduce or clear the regular trainer's 152-window restart failure",
    )
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError("expose a single H100 SXM")
    props = torch.cuda.get_device_properties(0)
    if "H100" not in props.name or "HBM3" not in props.name or not 75e9 < props.total_memory < 90e9:
        raise ValueError("qualification requires the H100 SXM 80 GB")
    args.results.mkdir(parents=True, exist_ok=False)

    def write(name, obj):
        (args.results / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

    def run(label, b, g, overlap, steps, warmup, *, reference=False, save=None, restore=None):
        env = dict(os.environ, TIMESTRAL_HEAD_GROUPS=str(g), TIMESTRAL_WEIGHT_OVERLAP=str(overlap))
        command = [
            sys.executable,
            "-m",
            "examples.jepa.timestral.train",
            "--precision",
            "bf16",
            "--packed",
            "--channels",
            "4",
            "--batch",
            str(b),
            "--steps",
            str(steps),
            "--warmup",
            str(warmup),
            "--peak-tflops",
            "989.5",
            "--data",
            str(args.data),
        ]
        if reference:
            command += ["--reference-recompute"]
        else:
            command += ["--compile", "--short-views", "--fused-bf16", "--bf16-patch-residual"]
        if save is not None:
            command += ["--save", str(save)]
        if restore is not None:
            command += ["--resume", str(restore)]
        path = args.results / (label + ".log")
        with path.open("x") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if status.returncode:
            if "out of memory" in path.read_text().lower():
                return None
            raise RuntimeError(f"{label} failed with exit {status.returncode}; see {path}")
        result = measurement(path)
        assert (result["time_projection_head_groups"], result["mlp_weight_overlap"]) == (g, overlap)
        assert result["batch"] == b and result["timed_updates"] == steps - warmup
        assert result["precision"] == "bf16" and not result["bf16_fp16_residual"]
        assert all(math.isfinite(result[k]) for k in ("loss", "grad_norm", "sigreg", "msr"))
        return result

    if args.restart_152_only:
        with tempfile.TemporaryDirectory(dir=args.results) as tmp:
            direct, first, resumed = [Path(tmp) / n for n in ("eight.pt", "three.pt", "resumed.pt")]
            for label, steps, source, dest in (
                ("direct", 8, None, direct),
                ("first", 3, None, first),
                ("resumed", 5, first, resumed),
            ):
                if run(label, 152, 1, 0, steps, 0, save=dest, restore=source) is None:
                    write("restart-152.json", {"passed": False, "batch": 152, "oom_phase": label})
                    raise SystemExit(f"152-window memory failure during {label}")
            try:
                receipt = compare(direct, resumed, exact=True)
            except ValueError as exc:
                write("restart-152.json", {"passed": False, "batch": 152, "error": str(exc)})
                raise
            write("restart-152.json", dict(batch=152, **receipt))
        return

    if args.component is None:
        parser.error("supply the H100 component measurement with --component")
    component = json.loads(args.component.read_text())
    groups = min(
        (g for g, errors in component["relative_l2"].items() if max(errors) < 0.01),
        key=lambda g: component["median_ms"][g],
    )
    groups = int(groups)

    surveys = []
    for b in (128, 144, 152):
        for g, overlap in sorted({(1, 0), (groups, 0), (1, 1), (1, 2), (groups, 2)}):
            tag = f"b{b}-g{g}-q{overlap}"
            r = run("survey-" + tag, b, g, overlap, 12, 5)
            surveys.append(dict(tag=tag, batch=b, groups=g, overlap=overlap, measurement=r))
            write("survey.json", surveys)
    ordered = sorted(
        (s for s in surveys if s["measurement"]), key=lambda s: -s["measurement"]["mfu_pct"]
    )
    decisions = []
    with tempfile.TemporaryDirectory(dir=args.results) as tmp:
        work = Path(tmp)
        for trial in ordered:
            b, g, q = trial["batch"], trial["groups"], trial["overlap"]
            tag = trial["tag"]
            ref, direct, initial, resumed = [
                work / n for n in (f"ref-{b}.pt", "direct.pt", "initial.pt", "resumed.pt")
            ]
            # Use a new candidate checkpoint path on each attempt. A failed child
            # can leave an old completed generation or an incomplete .partial.
            for p in (direct, initial, resumed):
                p.unlink(missing_ok=True)
            if (
                not ref.exists()
                and run(f"reference-{tag}", b, 1, 0, 8, 4, reference=True, save=ref) is None
            ):
                decisions.append(dict(tag=tag, reason="reference OOM"))
                write("decisions.json", decisions)
                continue
            if run("accuracy-" + tag, b, g, q, 8, 4, save=direct) is None:
                decisions.append(dict(tag=tag, reason="candidate OOM"))
                write("decisions.json", decisions)
                continue
            accuracy = compare(ref, direct)
            write("accuracy-" + tag + ".json", accuracy)
            if not accuracy["passed"]:
                decisions.append(dict(tag=tag, reason="accuracy"))
                write("decisions.json", decisions)
                continue
            if (
                run("first-three-" + tag, b, g, q, 3, 0, save=initial) is None
                or run("next-five-" + tag, b, g, q, 5, 0, restore=initial, save=resumed) is None
            ):
                decisions.append(dict(tag=tag, reason="restart OOM"))
                write("decisions.json", decisions)
                continue
            try:
                restart = compare(direct, resumed, exact=True)
            except ValueError as error:
                decisions.append(dict(tag=tag, reason="restart mismatch", detail=str(error)))
                write("decisions.json", decisions)
                continue
            runs = []
            for i in range(3):
                repeat = run(f"time-{tag}-{i}", b, g, q, 35, 5)
                if repeat is None:
                    break
                runs.append(repeat)
            if len(runs) != 3:
                decisions.append(dict(tag=tag, reason="timing OOM", completed_repeats=len(runs)))
                write("decisions.json", decisions)
                continue
            total = confirmation_result(runs, 989.5, "bf16")
            total.update(
                accuracy=accuracy, restart=restart, batch=b, groups=g, overlap=q, runs=runs
            )
            write("confirmed-" + tag + ".json", total)
            decisions.append(dict(tag=tag, reason="timed", mfu_pct=total["mfu_pct"]))
            write("decisions.json", decisions)
            if total["passed"]:
                resumed.replace(args.results / "qualified-resumed.pt")
                return
    raise SystemExit("No measured configuration qualified at 50% dense BF16 MFU")


if __name__ == "__main__":
    main()
