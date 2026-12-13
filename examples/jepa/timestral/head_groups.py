"""Produce grouped-head attention inputs directly and emit dense gradients for both GEMMs."""

import os

import torch

GROUPS = int(os.environ.get("TIMESTRAL_HEAD_GROUPS", "1"))


def project_groups(rows, weight, groups):
    # A zero batch stride broadcasts the same rows to every group. Each output
    # contains a contiguous range of whole heads with contiguous sequence rows.
    if weight.shape[0] % groups:
        raise ValueError("projection width must divide into whole groups")
    columns = weight.reshape(groups, -1, weight.shape[1]).transpose(1, 2)
    return torch.bmm(rows.unsqueeze(0).expand(groups, -1, -1), columns)


class GroupedTimeProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight, cos, sin, batch, channels, g, l, heads, groups):
        from .temporal_attention import _time_attention

        if heads % groups or weight.shape[0] != 4 * rows.shape[1]:
            raise ValueError("each group must contain whole gated QKV heads")
        dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else rows.dtype
        )
        rows, weight = rows.to(dtype), weight.to(dtype)
        packed = project_groups(rows, weight, groups)
        out = torch.empty_like(rows)
        dim = rows.size(1) // heads
        grids = ((0, batch * channels, g), (batch * channels * g, batch * 6 * channels, l))
        for start, count, length in grids:
            _time_attention[(count, heads)](
                packed,
                cos,
                sin,
                out,
                out,
                packed,
                start,
                length,
                heads,
                True,
                dim,
                weight.shape[0],
                max(16, 1 << (length - 1).bit_length()),
                False,
                groups,
                rows.size(0),
                num_warps=4,
                maxnreg=128 if length == 52 else None,
            )
        ctx.save_for_backward(rows, weight, packed, cos, sin)
        ctx.layout = grids, heads, dim, groups
        return out

    @staticmethod
    def backward(ctx, upstream):
        from .temporal_attention import _time_attention

        rows, weight, packed, cos, sin = ctx.saved_tensors
        grids, heads, dim, groups = ctx.layout
        upstream = upstream.contiguous()
        dense = rows.new_empty((rows.size(0), weight.size(0)))
        for start, count, length in grids:
            _time_attention[(count, heads)](
                packed,
                cos,
                sin,
                upstream,
                upstream,
                dense,
                start,
                length,
                heads,
                True,
                dim,
                weight.shape[0],
                max(16, 1 << (length - 1).bit_length()),
                True,
                groups,
                rows.size(0),
                num_warps=2 if length == 27 else 4,
            )
        return (torch.mm(dense, weight), torch.mm(dense.T, rows)) + (None,) * 8
