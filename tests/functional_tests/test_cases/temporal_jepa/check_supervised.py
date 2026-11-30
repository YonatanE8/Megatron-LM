# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare dense, pipeline and context supervised counts, losses and parameter ownership."""

import json
import math
import re
import sys
from pathlib import Path


def metrics(path):
    text = path.read_text()
    return [
        (float(loss), int(float(count)))
        for loss, count in re.findall(
            r"\| supervised: ([\d.E+-]+) \| supervised-sum: [\d.E+-]+ \| supervised-count: ([\d.E+-]+)",
            text,
        )
    ]


def check(out):
    report = {}
    for kind in ("sequence", "token", "forecast"):
        for mode in ("frozen", "full"):
            control = metrics(out / f"{kind}-dense-{mode}.log")
            assert len(control) == 2 and all(count > 0 for _, count in control), control
            for topology in ("dense", "pp", "cp"):
                name = f"{kind}-{topology}-{mode}"
                actual = metrics(out / (name + ".log"))
                tolerance = 0.02 if topology == "cp" else 1e-4
                for (a, n), (b, m) in zip(control, actual, strict=True):
                    assert n == m and math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (
                        name,
                        control,
                        actual,
                    )
                changes = set()
                tables = {}
                for path in (out / name).glob("fit-rank-*.jsonl"):
                    first, last = map(json.loads, path.read_text().splitlines())
                    assert (
                        not first["encoder_training"]
                        if mode == "frozen"
                        else first["encoder_training"]
                    )
                    for key in ("encoder.embedding.channel.weight", "query_channel.weight"):
                        if key in last["digests"]:
                            tables[key] = (first["digests"][key], last["digests"][key])
                    changes.update(
                        k for k, v in first["digests"].items() if last["digests"][k] != v
                    )
                assert "head.weight" in changes and any(
                    k.startswith("encoder.") for k in changes
                ) == (mode == "full")
                if topology == "pp" and kind == "forecast":
                    assert len(tables) == 2 and len(set(tables.values())) == 1, (name, tables)
                report[name] = {"metrics": actual, "changed": sorted(changes)}
    (out / "supervised-comparisons.json").write_text(json.dumps(report))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
