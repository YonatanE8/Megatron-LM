"""Measure the projection plus causal attention plus its full backward on one H100."""

import argparse
import json
import math
import random
import statistics
from pathlib import Path

import torch

from examples.jepa.timestral.head_groups import GroupedTimeProjection
from examples.jepa.timestral.hopper import _Projection
from examples.jepa.timestral.temporal_attention import TemporalAttention

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, required=True)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
assert not args.output.exists()
assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
torch.manual_seed(17)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
b, channels, heads, g, l = args.batch, 4, 12, 52, 27
n = b * channels * (g + 6 * l)
width = heads * 64
x = torch.randn(n, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
weight = (torch.randn(4 * width, width, device="cuda") / math.sqrt(width)).requires_grad_()
angles = torch.randn(n, 32, device="cuda").repeat(1, 2)
cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
upstream = torch.randn_like(x)


def run(groups):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if groups == 1:
            packed = _Projection.apply(x, weight)
            y = TemporalAttention.apply(packed, cos, sin, b, channels, g, l, heads, True)
        else:
            y = GroupedTimeProjection.apply(x, weight, cos, sin, b, channels, g, l, heads, groups)
    return (y.detach(), *torch.autograd.grad(y, (x, weight), upstream))


groups = [1, 2, 3, 4, 6, 12]
reference = run(1)
errors, timings = {}, {k: [] for k in groups}
for k in groups:
    values = run(k)
    errors[k] = [
        float((v.float() - ref.float()).norm() / ref.float().norm())
        for v, ref in zip(values, reference)
    ]
    del values
del reference
torch.cuda.synchronize()
rng = random.Random(144)
for rep in range(5):
    order = groups.copy()
    rng.shuffle(order)
    for k in order:
        run(k)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(6):
            run(k)
        end.record()
        end.synchronize()
        timings[k].append(start.elapsed_time(end) / 6)
report = dict(
    scope="one temporal projection, attention, input and weight gradients",
    batch=b,
    device=torch.cuda.get_device_name(),
    torch=str(torch.__version__),
    seed=17,
    accuracy_metric="relative L2 by output, input gradient, weight gradient",
    relative_l2=errors,
    milliseconds=timings,
    median_ms={k: statistics.median(times) for k, times in timings.items()},
)
args.output.write_text(json.dumps(report, indent=2) + "\n")
