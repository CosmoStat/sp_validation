"""Image-simulation helpers: campaign staging, star masking, and true-z binning."""

from .truth import (
    STAR_MASK_PRESETS,
    accumulate_simulation,
    apply_star_mask,
    assign_bins_true_z,
    load_stars,
    load_truth,
    match_truth,
)

__all__ = [
    "STAR_MASK_PRESETS",
    "accumulate_simulation",
    "apply_star_mask",
    "assign_bins_true_z",
    "load_stars",
    "load_truth",
    "match_truth",
]
