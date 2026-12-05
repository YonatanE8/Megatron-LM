# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Versioned JEPA loss declarations and explicit provider registration."""

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum

import torch
from torch import nn


class Reduction(StrEnum):
    """The information a term sends to its step coordinator."""

    ADDITIVE = "additive"
    STATISTICS = "statistics"


class StatisticsDomain(StrEnum):
    """Population over which coupled statistics are computed."""

    EFFECTIVE = "effective_batch"
    REFERENCE = "reference_minibatch"


class ProjectorNormalization(StrEnum):
    """Population over which projector BatchNorm is computed."""

    LOGICAL = "logical_batch"
    LOCAL = "reference_local"


class TargetSource(StrEnum):
    """Evidence origin and gradient policy for a supervised term."""

    RAW = "raw"
    ONLINE_DETACHED = "online_detached"
    EMA = "ema_target"
    FROZEN = "frozen_encoder"


@dataclass(frozen=True)
class TensorSpec:
    """Semantic and trailing coordinate layout of a graph tensor."""

    space: str
    shape: tuple[int, ...]
    unit: str


@dataclass(frozen=True)
class TargetSpec:
    """The separately resolved source of a loss-only tensor."""

    tensor: TensorSpec
    source: TargetSource
    encoder_digest: str | None = None

    def __post_init__(self):
        if self.source == TargetSource.FROZEN:
            digest = self.encoder_digest
            if not digest or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("frozen target requires a SHA-256 encoder digest")
        elif self.encoder_digest is not None:
            raise ValueError("encoder digest is only valid for a frozen target")


@dataclass(frozen=True)
class HeadSpec:
    """A head maps a named public input to one prediction space."""

    input: str
    output: TensorSpec


@dataclass(frozen=True)
class AdapterCapabilities:
    """The producers and execution layouts an adapter exposes."""

    name: str
    outputs: Mapping[str, TensorSpec]
    heads: Mapping[str, HeadSpec]
    targets: Mapping[str, TargetSpec]
    layouts: frozenset[str] = frozenset({"dense"})


@dataclass(frozen=True)
class LinearWeight:
    """Linear interpolation toward an endpoint, indexed by successful updates."""

    end: float
    updates: int

    def __post_init__(self):
        if type(self.updates) is not int or self.updates < 1:
            raise ValueError("weight schedule updates must be a positive integer")
        _check_weight(self.end)


@dataclass(frozen=True)
class TermSpec:
    """Resolved immutable term identity, dependencies, coefficient and support rule."""

    name: str
    kind: str
    version: int
    input: str
    weight: float
    min_support: int
    head: str | None = None
    target: str | None = None
    schedule: LinearWeight | None = None

    def coefficient(self, successful_updates):
        """Return the coefficient for the next optimizer attempt."""
        if self.schedule is None:
            return self.weight
        fraction = min(successful_updates / self.schedule.updates, 1.0)
        return self.weight + fraction * (self.schedule.end - self.weight)

    @property
    def enabled(self):
        """Whether the term can contribute at any time in this run."""
        return self.weight > 0 or (self.schedule is not None and self.schedule.end > 0)


@dataclass(frozen=True)
class LocalSumAndCount:
    """Connected scalar numerator and integer count of locally owned valid items."""

    total: torch.Tensor
    count: torch.Tensor


@dataclass(frozen=True)
class TermDefinition:
    """Provider factory plus the semantic and reduction requirements it declares."""

    factory: Callable[[TermSpec], nn.Module]
    reduction: Reduction
    space: str
    support_unit: str
    target_sources: frozenset[TargetSource] = frozenset()
    min_support: int = 1

    def __post_init__(self):
        if not callable(self.factory):
            raise ValueError("term definition requires an explicit module factory")
        if not isinstance(self.reduction, Reduction):
            raise ValueError("term definition requires an explicit reduction")
        if not self.space or not self.support_unit:
            raise ValueError("term definition requires an input space and support unit")
        if type(self.min_support) is not int or self.min_support < 1:
            raise ValueError("term definition requires positive integer minimum support")


@dataclass(frozen=True)
class ResolvedTerm:
    """Ordered term specification bound to a concrete registered definition."""

    spec: TermSpec
    definition: TermDefinition
    target: TargetSpec | None


@dataclass(frozen=True)
class ObjectiveProgram:
    """Compiled dependencies and canonical identity for a recipe's objective."""

    terms: tuple[ResolvedTerm, ...]
    domain: StatisticsDomain
    projector_normalization: ProjectorNormalization
    serialized: str

    @property
    def digest(self):
        """Hash the canonical resolved specification."""
        return hashlib.sha256(self.serialized.encode("utf-8")).hexdigest()

    @property
    def heads(self):
        """Heads required by enabled terms, in dependency order."""
        return tuple(dict.fromkeys(term.spec.head for term in self.terms if term.spec.head))

    @property
    def inputs(self):
        """Public encoder outputs required by enabled terms."""
        return tuple(dict.fromkeys(term.spec.input for term in self.terms))

    def build_terms(self):
        """Construct enabled providers without evaluating imports from configuration."""
        modules = nn.ModuleDict()
        for term in self.terms:
            module = term.definition.factory(term.spec)
            method = term.definition.reduction.value
            if not isinstance(module, nn.Module) or not callable(getattr(module, method, None)):
                raise TypeError(f"{term.spec.name}: provider must implement {method} as a module")
            if term.definition.reduction == Reduction.STATISTICS and not callable(
                getattr(module, "finalize", None)
            ):
                raise TypeError(f"{term.spec.name}: statistics provider must implement finalize")
            modules[term.spec.name] = module
        return modules


def _check_weight(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("loss weight must be finite and nonnegative")


def _check_fields(mapping, *, required, optional, where):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{where} must be a mapping")
    unknown = mapping.keys() - required - optional
    missing = required - mapping.keys()
    if unknown or missing:
        raise ValueError(
            f"{where}: unknown fields {sorted(map(str, unknown))}, missing {sorted(missing)}"
        )


def _name(value):
    if not isinstance(value, str) or not value or not value.isascii() or not value.isidentifier():
        raise ValueError("objective names must be nonempty ASCII identifiers")
    return value


def _resolve_term(raw, adapter, factories):
    _check_fields(
        raw,
        required={"name", "kind", "version", "input", "weight"},
        optional={"head", "target", "min_support", "schedule"},
        where="term",
    )
    name, kind, input_name = (_name(raw[key]) for key in ("name", "kind", "input"))
    if hasattr(nn.ModuleDict(), name):
        raise ValueError(f"{name}: term name is reserved by PyTorch")
    version = raw["version"]
    if type(version) is not int or version < 1 or (kind, version) not in factories:
        raise ValueError(f"{name}: unknown loss kind or version")
    definition = factories[kind, version]
    _check_weight(raw["weight"])
    schedule = None
    if "schedule" in raw:
        _check_fields(
            raw["schedule"], required={"end", "updates"}, optional=set(), where="schedule"
        )
        schedule = LinearWeight(**raw["schedule"])
    support = raw.get("min_support", definition.min_support)
    if type(support) is not int or support < definition.min_support:
        raise ValueError(f"{name}: invalid minimum support")
    public = adapter.outputs.get(input_name)
    if public is None:
        raise ValueError(f"{name}: unavailable public input {input_name}")
    target, head = None, None
    input_space = public.space
    if definition.target_sources:
        target = adapter.targets.get(_name(raw.get("target")))
        prediction = public
        if "head" in raw:
            head = adapter.heads.get(_name(raw["head"]))
            if head is None or head.input != input_name:
                raise ValueError(f"{name}: unresolved head or public input")
            prediction = head.output
        if (
            target is None
            or target.source not in definition.target_sources
            or prediction != target.tensor
        ):
            raise ValueError(f"{name}: incompatible target source, space, shape or unit")
        input_space = prediction.space
    elif "target" in raw or "head" in raw:
        raise ValueError(f"{name}: term requires public activations without target or head")
    if definition.space != input_space:
        raise ValueError(f"{name}: incompatible input space {input_space}")
    spec = TermSpec(
        name,
        kind,
        version,
        input_name,
        float(raw["weight"]),
        support,
        raw.get("head"),
        raw.get("target"),
        schedule,
    )
    return ResolvedTerm(spec, definition, target)


def compile_objectives(spec, *, adapter_capabilities, factories):
    """Validate and bind an ordered program before creating process groups."""
    _check_fields(
        spec,
        required={"version", "profile", "terms"},
        optional={
            "profile_version",
            "statistics_domain",
            "projector_normalization",
            "layout",
            "model",
        },
        where="objective program",
    )
    if type(spec["version"]) is not int or spec["version"] != 2:
        raise ValueError("objective program version must be integer 2")
    profile_version = spec.get("profile_version", 1)
    if type(profile_version) is not int or profile_version != 1:
        raise ValueError("unsupported profile version")
    profile = _name(spec["profile"])
    adapter = adapter_capabilities
    layout = spec.get("layout", "dense")
    if not isinstance(layout, str) or layout not in adapter.layouts:
        raise ValueError(f"unsupported layout {layout!r} for {adapter.name}")
    if not isinstance(spec["terms"], (list, tuple)):
        raise ValueError("terms must be an ordered list")
    domain = StatisticsDomain(spec.get("statistics_domain", StatisticsDomain.EFFECTIVE))
    normalization = ProjectorNormalization(
        spec.get("projector_normalization", ProjectorNormalization.LOGICAL)
    )
    terms = tuple(_resolve_term(item, adapter, factories) for item in spec["terms"])
    if len({term.spec.name for term in terms}) != len(terms):
        raise ValueError("duplicate term names")
    enabled = tuple(term for term in terms if term.spec.enabled)
    if not enabled:
        raise ValueError("all objective coefficients are zero")
    model = spec.get("model", {})
    if not isinstance(model, Mapping):
        raise ValueError("model options must be a mapping")
    document = {
        "version": 2,
        "profile": profile,
        "profile_version": profile_version,
        "adapter": adapter.name,
        "layout": layout,
        "model": dict(model),
        "statistics_domain": domain,
        "projector_normalization": normalization,
        "terms": [
            {
                **asdict(term.spec),
                "reduction": term.definition.reduction,
                "support_unit": term.definition.support_unit,
                "input_contract": asdict(adapter.outputs[term.spec.input]),
                "head_contract": asdict(adapter.heads[term.spec.head]) if term.spec.head else None,
                "target_contract": asdict(term.target) if term.target else None,
            }
            for term in terms
        ],
    }
    serialized = json.dumps(
        document, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return ObjectiveProgram(enabled, domain, normalization, serialized)
