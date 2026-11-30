# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Transport one typed window from its data-lane reader to its tensor-parallel peers."""

from math import prod

import torch
import torch.distributed as dist


def share_fields(fields, schema, group, device):
    """Broadcast shape metadata once and one flat payload per dtype, preserving empty shapes.

    The schema is a fixed tuple of (dtype, ndim) pairs known to every rank. Only group
    rank zero supplies fields. Shape metadata has fixed length even for a dummy window.
    """
    source = group.rank() == 0
    if source:
        if len(fields) != len(schema):
            raise ValueError("incorrect number of temporal fields")
        values = [torch.as_tensor(x, device=device) for x in fields]
        for t, (dtype, ndim) in zip(values, schema):
            if t.dtype != dtype or t.ndim != ndim:
                raise ValueError("temporal field differs from its declared wire schema")
    if group.size() == 1:
        return values
    src = dist.get_global_rank(group, 0)
    header = (
        torch.tensor([size for t in values for size in t.shape], dtype=torch.int64, device=device)
        if source
        else torch.empty(sum(n for _, n in schema), dtype=torch.int64, device=device)
    )
    dist.broadcast(header, src, group=group)
    dims = iter(header.tolist())
    shapes = [tuple(next(dims) for _ in range(n)) for _, n in schema]
    result = [None] * len(schema)
    for dtype in dict.fromkeys(dtype for dtype, _ in schema):
        indices = [i for i, (dt, _) in enumerate(schema) if dt == dtype]
        sizes = [prod(shapes[i]) for i in indices]
        total = sum(sizes)
        if source:
            packed = torch.cat([values[i].reshape(-1) for i in indices])
        else:
            packed = torch.empty(total, dtype=dtype, device=device)
        if total:
            dist.broadcast(packed, src, group=group)
        for i, field in zip(indices, packed.split(sizes)):
            result[i] = field.view(shapes[i])
    return result
