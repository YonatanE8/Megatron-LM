"""Check the projection, backward and index mapping independently of Triton or CUDA."""

import json
from pathlib import Path

import torch

from examples.jepa.timestral.head_groups import project_groups


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(20261213)
    heads, dim, rows = 12, 8, 856
    width = heads * dim
    x = torch.randn(rows, width, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4 * width, width, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn(rows, 4 * width, dtype=x.dtype)
    reference = x @ w.T
    dx, dw = torch.autograd.grad(reference, (x, w), upstream)
    token = torch.arange(rows)[:, None, None]
    head = torch.arange(heads)[None, :, None]
    col = torch.arange(4 * dim)[None, None, :]
    results = []
    for groups in (1, 2, 3, 4, 6, 12):
        chunk = heads // groups
        packed = project_groups(x, w, groups)
        physical = (head // chunk * rows + token) * (chunk * 4 * dim) + head % chunk * 4 * dim + col
        # Use the element addresses the GPU kernel will read, independent of
        # permutations in the batched matmul implementation.
        logical = packed.flatten()[physical].reshape_as(reference)
        actual_dx, actual_dw = torch.autograd.grad(logical, (x, w), upstream)
        outputs = ((reference, logical), (dx, actual_dx), (dw, actual_dw))
        for expected, observed in outputs:
            torch.testing.assert_close(expected, observed, rtol=2e-12, atol=2e-12)
        results.append(
            dict(
                groups=groups,
                largest_absolute_difference=[
                    float((left - right).detach().abs().max()) for left, right in outputs
                ],
            )
        )
    return dict(
        device="cpu",
        dtype="float64",
        rows=rows,
        heads=heads,
        head_width=dim,
        tests=["forward", "input_gradient", "weight_gradient"],
        configurations=results,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
