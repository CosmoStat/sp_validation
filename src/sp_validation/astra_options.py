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


def decisions(universes, name):
    """The decisions of universe ``name``: its own over those of the universe
    its ``derived_from`` names."""
    universe = universes[name]
    parent = universe.get("derived_from")
    inherited = decisions(universes, parent) if parent else {}
    return {**inherited, **universe.get("decisions", {})}


def resolve_section(
    section_prefix,
    options_path,
    universe="v2_0_0",
    overrides=None,
    astra_path=DEFAULT_ASTRA,
):
    """Return ``(resolved_settings, selected_options)`` for an ASTRA section.

    Reads the ``decisions`` of ``universe`` from ``astra_path``, takes every
    decision starting with ``f"{section_prefix}."``, applies ``overrides``
    (``{decision: option}``), validates every override decision and selected
    option against ``options_path``, and deep-merges the option blocks in
    ``options.yaml`` order.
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
        for key, choice in decisions(universes, universe).items()
        if key.startswith(prefix)
    }
    if overrides:
        with open(options_path) as fh:
            options = yaml.safe_load(fh) or {}
        for decision, choice in overrides.items():
            if decision not in options:
                raise ValueError(
                    f"unknown decision {decision!r} in {options_path} "
                    f"(available: {sorted(options)})"
                )
            selected[decision] = choice
    return settings(options_path, selected), selected


def settings(options_path, selected):
    """The settings ``options_path`` gives the options ``selected``
    (``{decision: option}``), deep-merged in ``options.yaml`` order.

    ``options_path`` is one file or a list of them, merged in order. Decisions
    a file does not list are ignored; a selected option the file does not list
    for its decision is an error.
    """
    if isinstance(options_path, (list, tuple)):
        merged = {}
        for path in options_path:
            merged = deep_merge(merged, settings(path, selected))
        return merged
    with open(options_path) as fh:
        options = yaml.safe_load(fh) or {}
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
    return resolved


def main(argv=None):
    """Print the settings of the selected options as YAML:
    ``python -m sp_validation.astra_options options.yaml decision=option ...``."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("options")
    parser.add_argument("selected", nargs="*", metavar="decision=option")
    args = parser.parse_args(argv)
    chosen = dict(item.split("=", 1) for item in args.selected)
    print(yaml.safe_dump(settings(args.options, chosen), sort_keys=False), end="")


if __name__ == "__main__":
    main()
