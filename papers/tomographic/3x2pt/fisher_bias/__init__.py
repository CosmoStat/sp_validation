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
    SOURCE_C_S_MDET,
    SOURCE_C_S_SP_STD,
    SOURCE_C_S_UNBLENDED,
    UNIONS_SRC_C_W,
    cgm_dust_delta_cl,
    lazeyras_b2,
    pei92_smc,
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
    "SOURCE_C_S_MDET",
    "SOURCE_C_S_SP_STD",
    "SOURCE_C_S_UNBLENDED",
    "UNIONS_SRC_C_W",
    "build_real_space_sacc",
    "cgm_dust_delta_cl",
    "lazeyras_b2",
    "load_survey",
    "pei92_smc",
    "psf_leakage_delta_d",
    "source_mag_bispectrum_delta_cl",
]
