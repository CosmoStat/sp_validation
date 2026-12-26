"""Image-simulation helpers: Narcissus five-band bridge, scoring, truth matching, and star masking."""

from __future__ import annotations

import importlib

_EXPORTS = {
    "BINS": ".score",
    "CELLS": ".score",
    "SHEARS": ".score",
    "discover_tasks": ".score",
    "finished_tiles": ".score",
    "group_by_pair": ".score",
    "in_tile": ".score",
    "jackknife_error": ".score",
    "score_numbers": ".score",
    "score_runs": ".score",
    "score_sums": ".score",
    "score_with_pairs": ".score",
    "snr_r": ".score",
    "tile_depth": ".score",
    "STAR_MASK_PRESETS": ".truth",
    "accumulate_simulation": ".truth",
    "apply_star_mask": ".truth",
    "assign_bins_true_z": ".truth",
    "load_stars": ".truth",
    "load_truth": ".truth",
    "match_truth": ".truth",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    if name in ("generate", "score", "truth"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
