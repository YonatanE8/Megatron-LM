# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Resolve JEPA objective profiles before entering Megatron initialization."""

from collections.abc import Mapping

import yaml

from megatron.core.models.jepa.objectives import compile_objectives


class _StrictLoader(yaml.SafeLoader):
    """YAML loader which rejects duplicate declarations and merge aliases."""


def _unique_mapping(loader, node):
    pairs = loader.construct_pairs(node, deep=True)
    result = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("objective mapping keys must be strings")
        if key in result:
            raise ValueError(f"duplicate objective mapping key: {key}")
        result[key] = value
    return result


_StrictLoader.add_constructor("tag:yaml.org,2002:map", _unique_mapping)


def load_objectives(path, *, profiles, factories):
    """Resolve an application-supplied preset and compile explicit term overrides.

    Profiles map names to (objective defaults, adapter capabilities). The explicit
    terms list replaces the preset's entire list.
    """
    with path.open(encoding="utf-8") as stream:
        spec = yaml.load(stream, Loader=_StrictLoader)
    if not isinstance(spec, Mapping):
        raise ValueError("objective file must be a mapping")
    parent = spec.get("extends", spec.get("profile"))
    if not isinstance(parent, str) or parent not in profiles:
        raise ValueError("unknown JEPA objective profile")
    defaults, adapter = profiles[parent]
    overrides = {key: value for key, value in spec.items() if key != "extends"}
    return compile_objectives(
        {"profile": parent, **defaults, **overrides},
        adapter_capabilities=adapter,
        factories=factories,
    )


def read_profile(path):
    """Read a strict recipe with optional inheritance from an installed preset."""
    from pathlib import Path

    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        document = yaml.load(stream, Loader=_StrictLoader)
    if not isinstance(document, Mapping):
        raise ValueError("JEPA recipe must be a mapping")
    if "extends" not in document:
        return document
    name = document["extends"]
    if not isinstance(name, str) or not name.isascii() or not name.isidentifier():
        raise ValueError("extends must name an installed JEPA preset")
    preset = Path(__file__).with_name("configs") / f"{name}.yaml"
    if not preset.is_file() or preset.resolve() == path.resolve():
        raise ValueError("unknown or recursively inherited JEPA preset")
    with preset.open(encoding="utf-8") as stream:
        base = yaml.load(stream, Loader=_StrictLoader)
    if not isinstance(base, Mapping) or "extends" in base:
        raise ValueError("installed presets must be complete recipes")
    return {**base, **{key: value for key, value in document.items() if key != "extends"}}
