# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Transport one typed window from its data-lane reader to its tensor-parallel peers."""

from collections import deque
from datetime import timedelta
from math import prod

import torch
import torch.distributed as dist


def next_windows(iterator, micro_batch, group, device):
    """Advance the lane cursor and announce EOF before transferring data."""
    source = group.rank() == 0
    error = None
    if source:
        try:
            result = next(iterator)
            windows = result if isinstance(result, tuple) else (result,)
            if len(windows) != micro_batch or any(i is not None and i < 0 for i in windows):
                raise ValueError("invalid temporal microbatch identifiers")
        except StopIteration:
            error = RuntimeError("unexpected end of temporal window schedule")
        except Exception as exc:
            error = exc
    if group.size() == 1:
        if error is not None:
            raise error
        return windows
    sender = dist.get_global_rank(group, 0)
    if source and error is None:
        header = torch.tensor(
            [-1 if i is None else i for i in windows], device=device, dtype=torch.int64
        )
    else:
        header = torch.full((micro_batch,), -2, device=device, dtype=torch.int64)
    dist.broadcast(header, sender, group=group)
    values = header.tolist()
    if values[0] == -2:
        msg = [str(error) if source else None]
        dist.broadcast_object_list(msg, src=sender, group=group, device=device)
        raise RuntimeError(f"temporal schedule failed: {msg[0]}") from error
    return tuple(None if i == -1 else i for i in values)


def share_fields(fields, schema, group, device):
    """Broadcast shape metadata once and one flat payload per dtype, preserving empty shapes.

    The schema is a fixed tuple of (dtype, ndim) pairs known to every rank. Only group
    rank zero supplies fields. Shape metadata has fixed length even for a dummy window.
    """
    source = group.rank() == 0
    error = None
    values = []
    if source:
        try:
            if isinstance(fields, Exception):
                raise fields
            if len(fields) != len(schema):
                raise ValueError("incorrect number of temporal fields")
            values = [torch.as_tensor(x) for x in fields]
            for t, (dtype, ndim) in zip(values, schema):
                if t.dtype != dtype or t.ndim != ndim:
                    raise ValueError("temporal field differs from its declared wire schema")
        except Exception as exc:
            error = exc
    if group.size() > 1:
        src = dist.get_global_rank(group, 0)
        if source and error is None:
            header = torch.tensor(
                [size for t in values for size in t.shape], dtype=torch.int64, device=device
            )
        else:
            header = torch.full((sum(n for _, n in schema),), -1, dtype=torch.int64, device=device)
        dist.broadcast(header, src, group=group)
        sizes = header.tolist()
        if sizes[0] < 0:
            msg = [f"{type(error).__name__}: {error}" if source else None]
            dist.broadcast_object_list(msg, src=src, group=group, device=device)
            raise RuntimeError(f"temporal reader failed: {msg[0]}") from error
        dims = iter(sizes)
        shapes = [tuple(next(dims) for _ in range(n)) for _, n in schema]
    else:
        if error is not None:
            raise error
        shapes = [t.shape for t in values]
    result = [None] * len(schema)
    for dtype in dict.fromkeys(dtype for dtype, _ in schema):
        indices = [i for i, (dt, _) in enumerate(schema) if dt == dtype]
        sizes = [prod(shapes[i]) for i in indices]
        total = sum(sizes)
        if not total:
            packed = torch.empty(1, dtype=dtype, device=device)
        elif source:
            parts = [values[i].reshape(-1) for i in indices]
            if all(t.device.type == "cpu" for t in parts) and device.type == "cuda":
                host = torch.empty(total, dtype=dtype, pin_memory=True)
                torch.cat(parts, out=host)
                packed = host.to(device, non_blocking=True)
            else:
                packed = torch.cat(parts).to(device)
        else:
            packed = torch.empty(total, dtype=dtype, device=device)
        if group.size() > 1:
            dist.broadcast(packed, src, group=group)
        for i, field in zip(indices, packed[:total].split(sizes)):
            result[i] = field.view(shapes[i])
    return result


class PipelineMetadata:
    """Carry CPU query and alignment metadata alongside the two-stage activation exchange.

    Stage zero can have two forwards outstanding. A separate Gloo group lets its sends
    complete when the last stage enters the corresponding forward, including 1F1B.
    The Core scheduler retains ownership of activation and gradient communication.
    """

    def __init__(self, pipeline_group, schema):
        ranks = dist.get_process_group_ranks(pipeline_group)
        if len(ranks) != 2:
            raise ValueError("temporal pipeline metadata requires two stages")
        self.group = dist.new_group(
            ranks, backend="gloo", use_local_synchronization=True, timeout=timedelta(minutes=2)
        )
        self.schema = schema
        self.first, self.last = ranks
        self.pending = deque()

    def send(self, index, fields):
        """Send the window identity and typed metadata to the next pipeline stage."""
        if len(self.pending) == 2:
            self._finish_one()
        values = [torch.as_tensor(v, device="cpu").contiguous() for v in fields]
        header = [-1 if index is None else index]
        for v, (dtype, ndim) in zip(values, self.schema, strict=True):
            if v.dtype != dtype or v.ndim != ndim:
                raise ValueError("unexpected pipeline metadata type or shape")
            header.extend(v.shape)
        buffers = [torch.tensor(header, dtype=torch.int64), *values]
        self.pending.append(
            [
                (v, dist.isend(v, self.last, self.group, tag=k))
                for k, v in enumerate(buffers)
                if v.numel()
            ]
        )

    def receive(self, index):
        """Receive the metadata and check that it belongs to the expected window."""
        header = torch.empty(1 + sum(n for _, n in self.schema), dtype=torch.int64)
        dist.recv(header, self.first, self.group, tag=0)
        sample, *sizes = header.tolist()
        if sample != (-1 if index is None else index):
            raise ValueError("temporal pipeline stages selected different windows")
        dims = iter(sizes)
        values = []
        for k, (dtype, ndim) in enumerate(self.schema, 1):
            v = torch.empty(tuple(next(dims) for _ in range(ndim)), dtype=dtype)
            if v.numel():
                dist.recv(v, self.first, self.group, tag=k)
            values.append(v)
        return values

    def _finish_one(self):
        for _, work in self.pending.popleft():
            work.wait()

    def close(self):
        """Wait for outstanding metadata sends."""
        while self.pending:
            self._finish_one()
        dist.destroy_process_group(self.group)
