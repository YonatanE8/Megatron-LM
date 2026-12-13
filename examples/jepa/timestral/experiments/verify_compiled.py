"""Check AOTAutograd's delivery of the deferred MLP gradients on CPU using reference operators."""

import json
import sys
import types

import torch
from torch.nn import functional as F

from examples.jepa.timestral import weight_overlap as overlap


def gated(x, wt, *, activation, store_preact, tuned):
    assert activation == "swiglu" and store_preact and not tuned
    pre = x @ wt
    silu, linear = pre.reshape(len(x), -1, 2).unbind(-1)
    return pre, F.silu(silu) * linear


def dgated(grad, down, pre, *, activation, tuned):
    assert activation == "swiglu" and not tuned
    dh = grad @ down
    a, b = pre.reshape(len(grad), -1, 2).unbind(-1)
    # Match PyTorch SiLU's reference backward, including BF16 rounding.
    da = torch.ops.aten.silu_backward((dh * b), a)
    db = dh * F.silu(a)
    return torch.stack((da, db), dim=-1).flatten(1), F.silu(a) * b


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    torch.set_autocast_dtype("cuda", torch.bfloat16)
    quack = types.ModuleType("quack")
    mock = types.ModuleType("quack.gemm_interface")
    mock.gemm_gated, mock.gemm_dgated = gated, dgated
    sys.modules["quack"], sys.modules["quack.gemm_interface"] = quack, mock
    scheduled = {}

    @overlap.backward_with_weights.register_kernel("cpu")
    def capture(x, grad, pre, d, w, slot):
        dpre, hidden = dgated(grad, d, pre, activation="swiglu", tuned=False)
        assert slot not in scheduled
        scheduled[slot] = overlap.weight_gradients(x, grad, dpre, hidden)
        return dpre @ w

    layers = 3
    width, hidden = 64, 128
    native = [
        (torch.randn(2 * hidden, width) / 8, torch.randn(width, hidden) / 8) for _ in range(layers)
    ]

    def run(queued):
        params = [(u.clone().requires_grad_(), d.clone().requires_grad_()) for u, d in native]

        def f(x):
            for i, (u, d) in enumerate(params):
                if queued:
                    y = overlap.OverlappedMLP.apply(x, u, d, i)
                else:
                    linear, silu = u.chunk(2)
                    inter = torch.stack((silu, linear), dim=1).flatten(0, 1).bfloat16()
                    _, h = gated(
                        x.bfloat16(), inter.T, activation="swiglu", store_preact=True, tuned=False
                    )
                    y = h @ d.bfloat16().T
                x = x + y.float()
            return x

        x = features.clone().requires_grad_()
        y = torch.compile(f, backend="aot_eager", fullgraph=True)(x) if queued else f(x)
        y.backward(direction)
        if queued:
            assert set(scheduled) == set(range(layers))
            for slot, pair in enumerate(params):
                for p, grad in zip(pair, scheduled[slot]):
                    if p.grad is None:
                        p.grad = grad
                    else:
                        p.grad.add_(grad)
        return [y.detach(), x.grad, *[v.grad for pair in params for v in pair]]

    features = torch.randn(73, width)
    direction = torch.randn_like(features)
    expected = run(False)
    actual = run(True)
    for ref, out in zip(expected, actual):
        torch.testing.assert_close(ref, out, atol=0, rtol=0)
    print(
        json.dumps(
            dict(
                backend="aot_eager",
                device="cpu",
                matrix_dtype="bf16",
                scheduled_layers=len(scheduled),
                exact_tensors=len(expected),
                scopes=["network output", "input gradient", "all six native matrix gradients"],
                execution="synchronous CPU reference for QuACK and CUDA scheduling",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify()
