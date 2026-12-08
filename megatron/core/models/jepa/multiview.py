# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Stable identities and public inputs for graphs with several online views."""

import hashlib
import json
from dataclasses import astuple, dataclass
from enum import StrEnum

import torch


class ViewRole(StrEnum):
    """A view's relationship to the other views of the same sample."""

    GLOBAL = "global"
    LOCAL = "local"


@dataclass(frozen=True, order=True)
class SampleKey:
    """Identity of one real training draw, independent of placement and views."""

    dataset: str
    version: str
    split: str
    entity: str
    recording: str
    window: str
    start: int
    stop: int
    origin: int
    draw: int = 0

    def __post_init__(self):
        if not all(type(x) is int for x in (self.start, self.stop, self.origin, self.draw)):
            raise ValueError("sample times and draw must be integers")
        if self.start >= self.stop or not self.start <= self.origin <= self.stop or self.draw < 0:
            raise ValueError("sample has invalid interval, origin or draw")

    @classmethod
    def from_temporal_window(cls, window, dataset_version, *, draw=0):
        """Preserve the legacy history identifier and half-open time interval."""
        return cls(
            window.dataset_id,
            dataset_version,
            window.split,
            window.entity_id,
            window.record_id,
            window.window_id,
            window.a_us,
            window.b_us,
            window.origin_us,
            draw,
        )


@dataclass(frozen=True, order=True)
class ViewKey:
    """Identity of one student's view within a sample."""

    sample: SampleKey
    ordinal: int
    role: ViewRole
    policy: str
    version: int = 1

    def __post_init__(self):
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("view ordinal must be a nonnegative integer")
        if type(self.version) is not int or self.version < 1 or not self.policy:
            raise ValueError("view policy must be named and versioned")
        if not isinstance(self.role, ViewRole):
            raise ValueError("unknown view role")

    def seed(self, run_seed, epoch, transform, *, admission_attempt=0):
        """Hash a stable, operation-specific key without consuming any global RNG."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if type(admission_attempt) is not int or admission_attempt < 0:
            raise ValueError("admission attempt must be a nonnegative integer")
        key = json.dumps(
            ("jepa_view", run_seed, epoch, astuple(self), transform, admission_attempt),
            separators=(",", ":"),
        ).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (1 << 63)

    def retain(self, token_ids, count, *, run_seed, epoch, transform="retain", admission_attempt=0):
        """Draw without replacement from original token IDs in canonical order."""
        if isinstance(token_ids, range):
            ids = token_ids if token_ids.step > 0 else token_ids[::-1]
        else:
            ids = tuple(sorted(token_ids))
            if len(set(ids)) != len(ids):
                raise ValueError("view drop requires distinct IDs")
        if type(count) is not int or not 0 <= count <= len(ids):
            raise ValueError("view drop requires a feasible retained count")
        if count == len(ids):
            return tuple(ids)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            self.seed(run_seed, epoch, transform, admission_attempt=admission_attempt)
        )
        selected = torch.randperm(len(ids), generator=generator)[:count].tolist()
        return tuple(ids[index] for index in sorted(selected))


@dataclass(frozen=True, order=True)
class QueryKey:
    """A future public coordinate whose existence does not depend on target support."""

    sample: SampleKey
    horizon: int
    coordinate: tuple[int, ...]
    subindex: int = 0

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("future query horizon must be a positive integer")
        if not self.coordinate or any(type(x) is not int for x in self.coordinate):
            raise ValueError("future query coordinate must contain integers")
        if type(self.subindex) is not int or self.subindex < 0:
            raise ValueError("future query subindex must be a nonnegative integer")


@dataclass(frozen=True)
class PublicView:
    """An encoder input and its admitted original coordinates.

    Each token ID is local to the view. Its identity among packed tokens is
    (key, token_id). Visibility and coordinates, when provided, follow token order.
    """

    key: ViewKey
    token_ids: tuple[tuple[int, ...], ...]
    payload: object
    visibility: tuple[int, ...] = ()
    coordinates: tuple[tuple[int, ...], ...] = ()
    readout_position: int | None = None

    def __post_init__(self):
        size = len(self.token_ids)
        if len(set(self.token_ids)) != size:
            raise ValueError("repeated token identity within a view")
        if self.visibility and len(self.visibility) != size:
            raise ValueError("visibility must match the original token IDs")
        if self.coordinates and len(self.coordinates) != size:
            raise ValueError("coordinates must match the original token IDs")
        if self.readout_position is not None and not 0 <= self.readout_position <= size:
            raise ValueError("readout position is outside the view including its summary")

    @property
    def valid(self):
        """Empty views cannot contribute to grouped agreement or statistics."""
        return bool(self.token_ids)


@dataclass(frozen=True)
class PublicViews:
    """Canonical sample/view order and future queries, independent of supervision."""

    samples: tuple[SampleKey | None, ...]
    views: tuple[PublicView, ...]
    queries: tuple[QueryKey, ...] = ()

    def __post_init__(self):
        samples = tuple(s for s in self.samples if s is not None)
        owners = set(samples)
        if len(owners) != len(samples):
            raise ValueError("duplicate real sample")
        keys = [(v.key.sample, v.key.ordinal) for v in self.views]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate view ordinal within a sample")
        if any(sample not in owners for sample, _ in keys):
            raise ValueError("view belongs to an unowned sample")
        if len(set(self.queries)) != len(self.queries):
            raise ValueError("duplicate public query identity")
        if any(query.sample not in owners for query in self.queries):
            raise ValueError("query belongs to an unowned sample")
        object.__setattr__(self, "views", tuple(sorted(self.views, key=lambda view: view.key)))
        object.__setattr__(self, "queries", tuple(sorted(self.queries)))

    @property
    def real_count(self):
        """Unique sample count used for trainer transport and cursor accounting."""
        return sum(sample is not None for sample in self.samples)


@dataclass(frozen=True)
class Supervision:
    """Loss-only rows keyed independently from model inputs."""

    keys: tuple[QueryKey, ...]
    values: torch.Tensor
    valid: torch.Tensor
    unit: str
    transform_version: int

    def __post_init__(self):
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("duplicate target identity")
        if self.values.ndim < 1 or self.values.shape[0] != len(self.keys):
            raise ValueError("target values must have one row per query identity")
        if self.valid.dtype != torch.bool or self.valid.shape not in (
            (len(self.keys),),
            self.values.shape,
        ):
            raise ValueError("target validity requires a Boolean row or element mask")
        if not self.unit or type(self.transform_version) is not int or self.transform_version < 1:
            raise ValueError("target unit and positive integer transform version are required")

    def element_validity(self):
        """Expand row admission to the exact scalar elements supervised by this target."""
        shape = self.values.shape
        if self.valid.shape == shape:
            return self.valid
        return self.valid.reshape((len(self.keys),) + (1,) * (len(shape) - 1)).expand(shape)


@dataclass(frozen=True)
class Encoding:
    """Token activations and one differentiable readout for an admitted view."""

    tokens: torch.Tensor
    readout: torch.Tensor


@dataclass(frozen=True)
class GroupedReadouts:
    """Activations of complete sample groups in explicit view order."""

    values: torch.Tensor
    roles: tuple[ViewRole, ...]

    def __post_init__(self):
        if self.values.ndim != 3 or self.values.size(1) != len(self.roles):
            raise ValueError("readouts require [sample, view, feature] and matching roles")


@dataclass(frozen=True)
class EncodedViews:
    """All per-view outputs, including valid views from incomplete groups."""

    keys: tuple[ViewKey, ...]
    outputs: tuple[Encoding, ...]

    def group(self, roles, *, anchor, width):
        """Gather complete groups in canonical order, preserving every gradient."""
        by_sample = {}
        for key, encoding in zip(self.keys, self.outputs, strict=True):
            if key.ordinal >= len(roles) or key.role != roles[key.ordinal]:
                raise ValueError("view role or ordinal differs from the configured group")
            by_sample.setdefault(key.sample, []).append(encoding.readout)
        complete = [rows for rows in by_sample.values() if len(rows) == len(roles)]
        if complete:
            values = torch.stack([torch.stack(rows) for rows in complete])
        else:
            values = anchor.reshape(-1)[:0].reshape(0, len(roles), width)
        return GroupedReadouts(values, roles)
