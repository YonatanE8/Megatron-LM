# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Verify that corrupted copies fail before a new JEPA generation is published."""

import argparse
import json
import pickle
import shutil
from copy import deepcopy
from pathlib import Path

from examples.jepa.checkpoint import bind_run


def verify(source, output):
    """Modify only fresh test copies from the selected compact checkpoint."""
    original = json.loads((source / "jepa.json").read_text())
    tracker = "latest_checkpointed_iteration.txt"
    final_step = int((source / tracker).read_text().strip())
    terminal_name = f"iter_{final_step:07d}"
    output.mkdir(exist_ok=False)
    assert bind_run(output / "control", original, load=source, require_teacher=False) == final_step
    earlier = sorted(int(p.name.removeprefix("iter_")) for p in source.glob("iter_*"))
    if earlier and earlier[0] < final_step:
        assert (
            bind_run(
                output / "earlier", original, load=source, step=earlier[0], require_teacher=False
            )
            == earlier[0]
        )
    failures = {}
    for kind, reason in (
        ("tracker", "invalid checkpoint iteration"),
        ("cursor", "disagrees with iteration"),
        ("shard", "truncated checkpoint"),
        ("bn", "BatchNorm state"),
        ("recipe", "incompatible objective"),
        ("normalizer", "incompatible objective"),
        ("layout", "incompatible objective"),
    ):
        trial = output / kind
        shutil.copytree(source, trial)
        terminal = trial / terminal_name
        descriptor = deepcopy(original)
        if kind == "tracker":
            (trial / tracker).write_text("torn\n")
        elif kind == "cursor":
            shutil.copy2(terminal / "train_state.pt", trial / "latest_train_state.pt")
            (trial / tracker).write_text(f"{final_step + 1}\n")
        elif kind == "shard":
            next(terminal.glob("*.distcp")).write_bytes(b"")
        elif kind == "bn":
            path = terminal / ".metadata"
            with path.open("rb") as stream:
                metadata = pickle.load(stream)
            del metadata.state_dict_metadata["projector.1.running_mean"]
            with path.open("wb") as stream:
                pickle.dump(metadata, stream)
        elif kind == "recipe":
            descriptor["objective_sha256"] = "0" * 64
        elif kind == "normalizer":
            descriptor["backbone"]["features"]["normalizer"]["0"]["mean"] += 1
        else:
            descriptor["topology"]["tp"] *= 2
        destination = output / f"rejected-{kind}"
        try:
            bind_run(destination, descriptor, load=trial, require_teacher=False)
        except ValueError as error:
            if reason not in str(error):
                raise
            failures[kind] = str(error)
        else:
            raise AssertionError(f"accepted invalid checkpoint copy {kind}")
        assert not (destination / "jepa.json").exists()
    return {"step": final_step, "earlier_steps": earlier[:-1], "rejected": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(verify(options.checkpoint, options.output), sort_keys=True))


if __name__ == "__main__":
    main()
