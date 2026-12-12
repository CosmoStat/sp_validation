"""UNIONS 4-rung synthetic-data toolbox.

All four rungs share the single-source-of-truth cosmology in
:mod:`sp_validation.theory` (``config/analysis_cosmology.json``):

- ``noiseless``: Rung 1 noiseless theory vectors in UNIONS tomographic SACC.
- ``glass``: shared GLASS core (``GlassMockConfig.from_cosmology``) and
  sampled-mock utilities.
- ``painted``: tomographic GLASS sky generation and Rung-3 catalogue painting
  with declared ``shape_noise`` (``rotated | drawn | none``) and optional
  per-bin ``(alpha, beta)`` PSF-leakage injection.
- ``constrained``: Rung 4 Hoffman-Ribak constrained realizations (external-field
  and real-sky Wiener posterior modes).
- ``toolbox``: unified entry point composing Rungs 1-4 and SACC measurement.
"""

from .noiseless import build_noiseless_sacc, chi2_against_theory, predict_sacc_theory
from .painted import psf_residual_map_from_stars
from .toolbox import (
    RUNG_DESCRIPTIONS,
    dropped_effects,
    generate_catalogue,
    generate_sampled_catalogue,
    measure_catalogue_to_sacc,
)

__all__ = [
    "RUNG_DESCRIPTIONS",
    "build_noiseless_sacc",
    "chi2_against_theory",
    "dropped_effects",
    "generate_catalogue",
    "generate_sampled_catalogue",
    "measure_catalogue_to_sacc",
    "predict_sacc_theory",
    "psf_residual_map_from_stars",
]
