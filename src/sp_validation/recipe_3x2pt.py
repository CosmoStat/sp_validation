"""Shared 3x2pt recipe loading and table-dependency resolution.

Stdlib-only so host Snakemake (``workflow/common.py``) and container
:class:`sp_validation.cloe.survey.Survey` execute the exact same ``base``,
``models``/``extends``, ``releases``, and relative-path resolution logic and
cannot drift.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

#: Top-level keys a ``models.<name>`` variation may introduce even when absent
#: from the base recipe.
EXTRA_MODEL_KEYS = frozenset({"fixed", "input", "covariance", "measurement"})


def merge_recipe(base: dict, extra: dict) -> dict:
    """``base`` with ``extra`` merged into it key by key, except that a prior
    (a mapping with ``dist``) replaces the one it overrides whole, and an empty
    value (``None``) removes the key."""
    for k, v in extra.items():
        if v is None:
            base.pop(k, None)
        elif isinstance(v, dict) and isinstance(base.get(k), dict) and "dist" not in v:
            merge_recipe(base[k], v)
        else:
            base[k] = v
    return base


def variation(models: dict, name: str) -> dict:
    """The block ``name`` of a recipe's ``models``, over the one it ``extends``
    if any."""
    block = copy.deepcopy(models[name])
    parent = block.pop("extends", None)
    return merge_recipe(variation(models, parent), block) if parent else block


def apply_model(recipe: dict, name: str) -> dict:
    """Return a copy of ``recipe`` with ``models.<name>`` merged over it."""
    out = copy.deepcopy(recipe)
    block = variation(out.pop("models"), name)
    unknown = sorted(set(block) - set(out) - EXTRA_MODEL_KEYS)
    if unknown:
        raise ValueError(f"models.{name} overrides nothing the recipe has: {unknown}")
    return merge_recipe(out, block)


def _resolve_relative_path(folder: Path, value):
    if not isinstance(value, str) or not value:
        return value
    if value.startswith(("vos:", "${")):
        return value
    return str((folder / value).resolve())


def _resolve_recipe_paths(recipe: dict, folder: Path) -> None:
    """Resolve relative table paths declared in ``recipe`` against ``folder``."""
    models = recipe.get("models") or {}
    releases = recipe.get("releases") or {}
    variations = (
        recipe,
        *(v for v in models.values() if isinstance(v, dict)),
    )
    blocks_and_keys = [
        *(
            (v.get("lenses"), k)
            for v in variations
            for k in ("nz", "w_correction", "cl_correction")
        ),
        *((v.get("sources"), "nz") for v in variations),
        *((r, "nz") for r in releases.values() if isinstance(r, dict)),
        *((v.get("probe"), "nz_modes") for v in variations),
        *((v.get("covariance"), "weights") for v in variations),
    ]
    for block, key in blocks_and_keys:
        if isinstance(block, dict) and key in block and block[key] is not None:
            block[key] = _resolve_relative_path(folder, block[key])


def load_recipe(
    path: str | Path,
    model: str | None = None,
    *,
    sources: dict | None = None,
    load_yaml: Callable[[Path], dict],
    localise: Callable[[dict], dict] | None = None,
    strict_model: bool = True,
) -> dict:
    """Load and merge a 3x2pt recipe YAML, its ``base`` chain, and optional
    ``model`` variation.

    Relative paths to ``lenses.{nz,w_correction,cl_correction}``,
    ``sources.nz``, ``releases.*.nz``, ``probe.nz_modes``, and
    ``covariance.weights`` are resolved against the directory of the YAML file
    that declared them. Explicit ``sources`` overrides (CLI flags) are applied
    after resolving YAML-relative paths.
    """
    recipe_path = Path(path)
    recipe = load_yaml(recipe_path)
    _resolve_recipe_paths(recipe, recipe_path.parent)
    if "base" in recipe:
        base_rel = recipe.pop("base")
        base = load_recipe(
            recipe_path.parent / base_rel,
            load_yaml=load_yaml,
        )
        recipe = merge_recipe(base, recipe)
    if sources:
        overrides = {k: v for k, v in sources.items() if v}
        if overrides:
            recipe.setdefault("sources", {}).update(overrides)
    if localise is not None:
        recipe = localise(recipe)
    models = recipe.get("models") or {}
    if model and (strict_model or models):
        return apply_model(recipe, model)
    return recipe


def resolve_sources(recipe: dict) -> dict:
    """The ``sources`` block with its ``releases[release]`` entry underneath."""
    value = recipe.get("sources") or {}
    if "release" in value:
        return {**(recipe.get("releases") or {})[value["release"]], **value}
    return value


def nz_tables(recipe: dict) -> list[str]:
    """Resolved n(z) table paths referenced by ``recipe`` (lenses and sources)."""
    lenses_nz = (recipe.get("lenses") or {}).get("nz")
    sources_nz = resolve_sources(recipe).get("nz")
    return [p for p in (lenses_nz, sources_nz) if p]


def nz_mode_tables(recipe: dict) -> list[str]:
    """Resolved ``probe.nz_modes`` path if declared."""
    path = (recipe.get("probe") or {}).get("nz_modes")
    return [path] if path else []


def correction_tables(recipe: dict, space: str) -> list[str]:
    """Resolved clustering correction table for ``space`` (``real`` or ``harmonic``)."""
    key = {"real": "w_correction", "harmonic": "cl_correction"}[space]
    path = (recipe.get("lenses") or {}).get(key)
    return [path] if path else []


def clustering_weight_tables(recipe: dict) -> list[str]:
    """Resolved ``covariance.weights`` table if declared."""
    path = (recipe.get("covariance") or {}).get("weights")
    return [path] if path else []
