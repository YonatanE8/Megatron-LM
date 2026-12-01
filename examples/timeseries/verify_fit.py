# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify supervised restart state and byte-level frozen/full parameter changes."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch.distributed as dist

from examples.timeseries.verify_resume import compare, load_generation


def main():
    """Verify changed parameters and exact fitting-state recovery after restart."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "resumed", "audit"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--control-audit", type=Path)
    parser.add_argument("--mode", choices=("frozen", "full"), required=True)
    opts = parser.parse_args()
    final_changed = None
    evaluations = {}
    ranks = json.loads((opts.control / "temporal.json").read_bytes())["dp"]
    for rank in range(ranks):
        if opts.control_audit is not None:
            filename = f"fit-eval-rank-{rank}.jsonl"

            def final_predictions(directory):
                records = map(json.loads, (directory / filename).read_text().splitlines())
                return [row for row in records if row["iteration"] == 8]

            control_rows = final_predictions(opts.control_audit)
            resumed_rows = final_predictions(opts.audit)
            assert control_rows and control_rows == resumed_rows, f"rank {rank} predictions differ"
            for row in control_rows:
                if row["window"] is None:
                    assert row["eligible"] == 0
                    continue
                totals = evaluations.setdefault(row["split"], {"windows": 0, "eligible": 0})
                totals["windows"] += 1
                totals["eligible"] += row["eligible"]
        rows = [
            json.loads(line)
            for line in (opts.audit / f"fit-rank-{rank}.jsonl").read_text().splitlines()
        ]
        assert [row["phase"] for row in rows] == ["start", "end", "start", "end"]
        assert rows[1]["digests"] == rows[2]["digests"], "fit state changed on restoration"
        first, last = rows[0], rows[-1]
        assert first["digests"].keys() == last["digests"].keys()
        changed = sorted(k for k, v in first["digests"].items() if last["digests"][k] != v)
        assert "head.weight" in changed
        assert any(k.startswith("encoder.") for k in changed) == (opts.mode == "full")
        if opts.mode == "frozen":
            assert all(not row["encoder_training"] for row in rows)
            assert all(
                all(k.startswith("head.") for k in row["direct_optimizer_members"]) for row in rows
            )
            assert set(changed) <= {"head.weight", "head.bias"}
        assert final_changed is None or changed == final_changed
        final_changed = changed
    if opts.control_audit is not None:
        assert set(evaluations) == {"validation", "test"}
        assert all(split["eligible"] > 0 for split in evaluations.values())
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/fit"
        )
        try:
            left, right = load_generation(opts.control), load_generation(opts.resumed)
            assert left["iteration"] == right["iteration"] == 8
            assert int(left["train_state"]["consumed_train_samples"]) == 32
            for prefix in ("encoder.", "head.", "optimizer.", "rng_state"):
                assert any(k.startswith(prefix) for k in left), prefix
            errors = {}
            compare(left, right, "fit", errors)
            sys.stdout.write(
                json.dumps(
                    {
                        "mode": opts.mode,
                        "changed": final_changed,
                        "updates": 8,
                        "matched_evaluations": evaluations,
                        "max_absolute_error": max(errors.values()),
                        "compared_float_tensors": len(errors),
                    }
                )
                + "\n"
            )
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
