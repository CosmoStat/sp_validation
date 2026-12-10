"""Resolve ASTRA universe decisions through a section's ``options.yaml``.

Stdlib + PyYAML only so both the host Snakemake driver (loaded by path in
``workflow/common.py``) and containerized scripts share one source of truth.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASTRA = REPO_ROOT / "astra.yaml"


def deep_merge(base, override):
    """Return a shallow-copied recursive merge of mapping ``override`` onto ``base``."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_section(
    section_prefix,
    options_path,
    universe="v2_0_0",
    overrides=None,
    astra_path=DEFAULT_ASTRA,
):
    """Return ``(resolved_settings, selected_options)`` for an ASTRA section.

    Reads ``universes[universe]["decisions"]`` from ``astra_path``, takes every
    decision starting with ``f"{section_prefix}."``, applies ``overrides``
    (``{decision: option}``), validates every selected decision/option against
    ``options_path``, and deep-merges the option blocks in ``options.yaml``
    order.
    """
    with open(astra_path) as fh:
        astra = yaml.safe_load(fh)
    universes = astra.get("universes", {})
    if universe not in universes:
        raise ValueError(
            f"unknown ASTRA universe {universe!r} in {astra_path} "
            f"(available: {sorted(universes)})"
        )
    prefix = f"{section_prefix}."
    selected = {
        key[len(prefix) :]: choice
        for key, choice in universes[universe].get("decisions", {}).items()
        if key.startswith(prefix)
    }

    with open(options_path) as fh:
        options = yaml.safe_load(fh) or {}

    if overrides:
        for decision, choice in overrides.items():
            if decision not in options:
                raise ValueError(
                    f"unknown decision {decision!r} in {options_path} "
                    f"(available: {sorted(options)})"
                )
            selected[decision] = choice

    resolved = {}
    for decision, choices in options.items():
        if decision not in selected:
            continue
        choice = selected[decision]
        if not isinstance(choices, dict) or choice not in choices:
            avail = sorted(choices) if isinstance(choices, dict) else []
            raise ValueError(
                f"unknown option {choice!r} for decision {decision!r} in "
                f"{options_path} (available: {avail})"
            )
        entry = choices[choice]
        if isinstance(entry, dict):
            resolved = deep_merge(resolved, entry)
    return resolved, selected
