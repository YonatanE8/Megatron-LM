"""Check the original parameter order and complete MLP VJP without CUDA scheduling."""

import json

import torch

from examples.jepa.timestral.weight_overlap import weight_gradients


def compare(dtype):
    torch.manual_seed(87)
    width, intermediate = 48, 96
    x = torch.randn(211, width, dtype=dtype, requires_grad=True)
    gate = (torch.randn(2 * intermediate, width, dtype=dtype) / 8).requires_grad_()
    down = (torch.randn(width, intermediate, dtype=dtype) / 8).requires_grad_()
    grad = torch.randn_like(x)
    linear, silu = gate.chunk(2)
    packed = torch.stack((silu, linear), dim=1).flatten(0, 1)
    preactivation = x @ packed.T
    silu_input, linear_input = preactivation.reshape(len(x), intermediate, 2).unbind(-1)
    activations = torch.nn.functional.silu(silu_input) * linear_input
    result = activations @ down.T
    ref_dx, ref_gate, ref_down, dpre = torch.autograd.grad(
        result, (x, gate, down, preactivation), grad
    )
    gate_grad, down_grad = weight_gradients(x.detach(), grad, dpre, activations.detach())
    dx = dpre @ packed.detach()
    observed = [dx, gate_grad, down_grad]
    reference = [ref_dx, ref_gate.float(), ref_down.float()]
    for a, b in zip(observed, reference):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    return dict(
        dtype=str(dtype),
        input_gradient_exact=True,
        gate_up_gradient_exact=True,
        down_gradient_exact=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps([compare(t) for t in (torch.float32, torch.bfloat16)], indent=2))
