import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.jepa.timestral.experiments import qualify as module


@pytest.mark.parametrize("case", ["restart-pass", "restart-oom", "restart-mismatch", "timing-oom"])
def test_control_flow(case, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(name="H100 HBM3", total_memory=80e9),
    )
    results = tmp_path / "results"
    component = tmp_path / "component.json"
    component.write_text(json.dumps(dict(relative_l2={"1": [0] * 3}, median_ms={"1": 1})))
    args = ["qualify", "--data", "input.npy", "--results", str(results)]
    args += ["--component", str(component)] if case == "timing-oom" else ["--restart-152-only"]
    monkeypatch.setattr(sys, "argv", args)
    injected = False

    def simulate(command, *, stdout, stderr, env):
        nonlocal injected

        def arg(key):
            return command[command.index(key) + 1]

        label = Path(stdout.name).stem
        if (case == "restart-oom" and label == "resumed") or (
            case == "timing-oom" and label.startswith("time-") and not injected
        ):
            injected = True
            stdout.write("CUDA out of memory")
            return SimpleNamespace(returncode=1)
        steps = int(arg("--steps"))
        batch = int(arg("--batch"))
        if "--save" in command:
            weight = torch.zeros(1)
            if case == "restart-mismatch" and "--resume" in command:
                weight += 1
            step = steps + (3 if "--resume" in command else 0)
            torch.save(
                dict(step=step, recipe={"batch": batch}, model={"w": weight}, ema={"w": weight}),
                arg("--save"),
            )
        stdout.write(
            json.dumps(
                dict(
                    batch=batch,
                    precision="bf16",
                    bf16_fp16_residual=False,
                    time_projection_head_groups=int(env["TIMESTRAL_HEAD_GROUPS"]),
                    mlp_weight_overlap=int(env["TIMESTRAL_WEIGHT_OVERLAP"]),
                    mfu_pct=60,
                    timed_updates=steps - int(arg("--warmup")),
                    seconds=steps - int(arg("--warmup")),
                    useful_flops_per_update=600e12,
                    loss=1,
                    grad_norm=1,
                    sigreg=1,
                    msr=1,
                )
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", simulate)
    if case == "restart-oom":
        with pytest.raises(SystemExit):
            module.main()
        assert json.loads((results / "restart-152.json").read_text())["oom_phase"] == "resumed"
    elif case == "restart-mismatch":
        with pytest.raises(ValueError):
            module.main()
        assert not json.loads((results / "restart-152.json").read_text())["passed"]
    elif case == "restart-pass":
        module.main()
        assert json.loads((results / "restart-152.json").read_text())["exact"]
    else:
        module.main()
        outcomes = json.loads((results / "decisions.json").read_text())
        assert [o["reason"] for o in outcomes] == ["timing OOM", "timed"]
        assert (results / "qualified-resumed.pt").exists()
