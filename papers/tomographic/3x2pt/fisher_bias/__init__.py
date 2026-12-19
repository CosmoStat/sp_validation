"""Linear-response systematic-to-cosmology desk calculator on CLOE-JAX.

Maps any 3x2pt data-vector perturbation ``Delta d`` or nuisance shift
(multiplicative shear bias, redshift shift/shape, IA/TATT, 1-loop nonlinear
bias, lens/source magnification, PSF leakage) into ``(Delta S8, Delta Omega_m,
Delta sigma8)`` in both harmonic (``C_ell``) and real (``xi_pm, gamma_t, w``)
space, with automatic validity diagnostics for prior-volume, wall, and
nonlinear-misfit regimes.
"""

from .calculator import (
    DERIVED,
    FAMILIES,
    FisherBiasCalculator,
    FisherBiasResult,
    PriorCovarianceImpact,
    RegimeAssessment,
    build_real_space_sacc,
    load_survey,
)
from .perturbations import (
    LSX_MAG_ERRORS,
    LSX_MAG_SLOPES,
    UNIONS_SRC_C_W,
    lazeyras_b2,
    psf_leakage_delta_d,
    source_mag_bispectrum_delta_cl,
)

__all__ = [
    "DERIVED",
    "FAMILIES",
    "FisherBiasCalculator",
    "FisherBiasResult",
    "LSX_MAG_ERRORS",
    "LSX_MAG_SLOPES",
    "PriorCovarianceImpact",
    "RegimeAssessment",
    "UNIONS_SRC_C_W",
    "build_real_space_sacc",
    "lazeyras_b2",
    "load_survey",
    "psf_leakage_delta_d",
    "source_mag_bispectrum_delta_cl",
]
