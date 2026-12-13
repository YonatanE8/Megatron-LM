"""Validate head-group addressing in full-width time attention against the recipe's eager block."""

import json

import torch

from examples.jepa.timestral.head_groups import project_groups
from examples.jepa.timestral.model import Architecture, Attention


def check():
    torch.manual_seed(17)
    torch.set_num_threads(4)
    c = Architecture()
    h, d, width = c.heads, c.width // c.heads, c.width
    shapes = [(4, 52), (24, 27)]
    n = sum(s * length for s, length in shapes)
    x = torch.randn(n, width, dtype=torch.float64, requires_grad=True)
    a = Attention(c).double()
    phases = torch.randn(n, d // 2, dtype=x.dtype).repeat(1, 2)
    co, si = phases.cos(), phases.sin()
    upstream = torch.randn_like(x)
    inputs = (x, a.qkv.weight, a.gate.weight, a.out.weight)

    outputs = []
    start = 0
    for count, length in shapes:
        sl = slice(start, start + count * length)
        rope = tuple(v[sl].reshape(count, 1, length, d) for v in (co, si))
        outputs.append(a(x[sl].reshape(count, length, width), rotary=rope).reshape(-1, width))
        start = sl.stop
    base = torch.cat(outputs)
    expected = (base.detach(), *torch.autograd.grad(base, inputs, upstream))
    del outputs, base

    out = []
    hs = torch.arange(h)[None, :, None]
    cols = torch.arange(4 * d)[None, None, :]
    for groups in (1, 2, 3, 4, 6, 12):
        weights = torch.cat((a.qkv.weight, a.gate.weight)).reshape(4, width, width)
        weights = weights.transpose(0, 1).reshape(-1, width)
        chunk = h // groups
        packed = project_groups(x, weights, groups)
        outputs = []
        start = 0
        for count, length in shapes:
            sl = slice(start, start + count * length)
            tokens = torch.arange(sl.start, sl.stop)[:, None, None]
            address = (hs // chunk * n + tokens) * (4 * chunk * d) + (hs % chunk) * 4 * d + cols
            vectors = packed.flatten()[address].reshape(count, length, h, d, 4)
            q, k, v, gate = vectors.permute(0, 2, 1, 3, 4).unbind(-1)

            def rotate(z):
                first, second = z.chunk(2, -1)
                return z * co[sl].reshape(count, 1, length, d) + torch.cat(
                    (-second, first), -1
                ) * si[sl].reshape(count, 1, length, d)

            q, k = rotate(q), rotate(k)
            scores = (q @ k.transpose(-1, -2)) * d**-0.5
            causal = torch.ones(length, length, dtype=torch.bool).tril()
            probs = scores.masked_fill(~causal, -float("inf")).softmax(-1)
            y = (probs @ v) * gate.sigmoid()
            outputs.append(a.out(y.transpose(1, 2).reshape(-1, width)))
            start = sl.stop
        actual = torch.cat(outputs)
        observed = (actual.detach(), *torch.autograd.grad(actual, inputs, upstream))
        errors = []
        for lhs, rhs in zip(expected, observed):
            torch.testing.assert_close(lhs, rhs, rtol=3e-11, atol=3e-11)
            errors.append(float((lhs - rhs).norm() / lhs.norm()))
        out.append({"head_groups": groups, "relative_l2": errors})
    return dict(
        device="cpu",
        dtype="float64",
        width=width,
        heads=h,
        rows=n,
        sequences=shapes,
        oracle="eager Timestral Attention using PyTorch SDPA",
        tensors=["forward", "input_gradient", "QKV_gradient", "gate_gradient", "out_gradient"],
        results=out,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
