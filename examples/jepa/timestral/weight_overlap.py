"""Schedule MLP weight gradients independently of input gradients for one encoder update."""

from collections import deque

import torch

_stream = None
_depth = 0
_slots = []
_pending = {}
_events = deque()


def native_order(gradient):
    """Undo the QuACK [SiLU row, linear row] interleave in the original FP32 parameters."""
    pairs = gradient.reshape(-1, 2, gradient.size(1))
    return torch.cat((pairs[:, 1], pairs[:, 0])).float()


def weight_gradients(rows, grad, dpre, hidden):
    return native_order(torch.mm(dpre.T, rows)), torch.mm(grad.T, hidden).float()


def configure(model, depth):
    global _stream, _depth
    if _stream is not None or _slots or depth not in (1, 2, 4):
        raise ValueError("use a fresh process and one, two, or four active weight-gradient jobs")
    if not all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError("overlap expects CUDA training with FP32 master parameters")
    for i, layer in enumerate(model.encoder.blocks[:-1]):
        layer.overlap_weight_slot = i
        _slots.append((layer.gate_up.weight, layer.down.weight))
    _stream = torch.cuda.Stream(device=next(model.parameters()).device)
    _depth = depth


@torch.library.custom_op("timestral_trial::mlp_backward", mutates_args=())
def backward_with_weights(
    rows: torch.Tensor,
    grad: torch.Tensor,
    preactivation: torch.Tensor,
    down: torch.Tensor,
    gate_up: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    if _stream is None or slot in _pending:
        raise RuntimeError("a weight-gradient job was repeated or not initialized")
    current = torch.cuda.current_stream(rows.device)
    if len(_events) == _depth:
        current.wait_event(_events.popleft())
    from quack.gemm_interface import gemm_dgated

    # Inductor may reuse a compiled graph's input storage before this stream
    # finishes. Give the worker its own rows and upstream gradient. Keep the
    # larger SwiGLU intermediates entirely inside this opaque operator.
    owned_rows = rows.clone(memory_format=torch.contiguous_format)
    owned_grad = grad.clone(memory_format=torch.contiguous_format)
    dpre, hidden = gemm_dgated(owned_grad, down, preactivation, activation="swiglu", tuned=False)
    _stream.wait_stream(current)
    with torch.cuda.stream(_stream):
        for tensor in (owned_rows, owned_grad, dpre, hidden):
            tensor.record_stream(_stream)
        _pending[slot] = weight_gradients(owned_rows, owned_grad, dpre, hidden)
        _events.append(_stream.record_event())
    return torch.mm(dpre, gate_up)


@backward_with_weights.register_fake
def _backward_fake(rows, grad, preactivation, down, gate_up, slot):
    return torch.empty_like(rows)


def finish():
    if _pending.keys() != set(range(len(_slots))):
        raise RuntimeError("backward did not schedule one weight-gradient job for each MLP")
    current = torch.cuda.current_stream()
    current.wait_stream(_stream)
    for slot, gradients in _pending.items():
        for parameter, gradient in zip(_slots[slot], gradients):
            gradient.record_stream(current)
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)
    _pending.clear()
    _events.clear()


class OverlappedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, native_gate_up, down, slot):
        from quack.gemm_interface import gemm_gated

        dtype = torch.get_autocast_dtype("cuda")
        linear, silu = native_gate_up.chunk(2)
        interleaved = torch.stack((silu, linear), dim=1).flatten(0, 1).to(dtype)
        x, down = x.to(dtype), down.to(dtype)
        pre, hidden = gemm_gated(
            x, interleaved.T, activation="swiglu", store_preact=True, tuned=False
        )
        ctx.save_for_backward(x, interleaved, down, pre)
        ctx.slot = slot
        return torch.mm(hidden, down.T)

    @staticmethod
    def backward(ctx, grad):
        x, gate_up, down, preactivation = ctx.saved_tensors
        dx = backward_with_weights(x, grad, preactivation, down, gate_up, ctx.slot)
        return dx, None, None, None
