"""Exact non-Limber, RSD, and lensing magnification theory & Fisher audit library
for UNIONS 3x2pt (LSx v0.92 and frostz DeepOpt lenses x UNIONS v2.0.0 sources).

Uses pyccl (FKEM non-Limber integration up to l_limber=400, Limber above) with an
independent CAMB exact non-Limber cross-check, exact curved-sky Legendre transforms
to real-space (xi_+, xi_-, gamma_t, w(theta)), analytic Gaussian + physical
redshift-resolved Limber SSC 3x2pt covariance, and full nuisance-marginalized
Fisher bias and magnification-prior-width calculations.

Conventions:
  Magnification perturbation: delta_g^mag = C_mag * kappa = 2*(alpha_mag - 1)*kappa
                                          = (5*s - 2) * kappa
  Conversion: s = 0.4 * alpha_mag = (C_mag + 2) / 5
  Zero magnification: s = 0.4  <=>  alpha_mag = 1.0  <=>  C_mag = 0.0
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyccl as ccl
from scipy.interpolate import CubicSpline
from scipy.special import j1, jv

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)
DEG_TO_RAD = math.pi / 180.0
ARCMIN2_PER_SR = (180.0 / math.pi * 60.0) ** 2
FULL_SKY_DEG2 = 41252.96124941928

# Default fiducial cosmology matching UNIONS River 4 (analysis_cosmology.json, Planck 2018)
FIDUCIAL_COSMO = {
    "omega_m": 0.3153,
    "omega_b": 0.0493,
    "h": 0.6736,
    "n_s": 0.9649,
    "sigma_8": 0.8111,
    "S_8": 0.8111 * math.sqrt(0.3153 / 0.3),
    "m_nu": 0.06,
    "log10_T_AGN": 7.8,
    "A_IA": 0.5,
    "eta_IA": 0.0,
}

# UNIONS v2.0.0 tomographic source properties (analysis_cosmology.json)
UNIONS_SOURCES_META = {
    "area_deg2": 4582.408,
    "n_eff_arcmin2": [0.7468, 0.9384, 1.0155, 1.3798],
    "sigma_e": [0.2878, 0.2859, 0.2874, 0.2736],  # per component
    "dz_sigma": [0.015, 0.015, 0.015, 0.018],
    "m_sigma": [0.0031, 0.0028, 0.0026, 0.0024],
    "z_means_fallback": [0.293, 0.428, 0.583, 0.924],
}

# LSx v0.92 5-bin lens properties (RESULT.md & lsx_full_response.json)
LSX_META = {
    "name": "lsx",
    "label": "LSx v0.92 (5 bins, 0.05-0.55)",
    "area_deg2": 4099.0,
    "edges": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55],
    "n_bar_arcmin2": [0.081, 0.155, 0.158, 0.121, 0.062],
    "b1": [1.05, 1.19, 1.37, 1.35, 1.53],
    "dz_sigma": [0.008, 0.011, 0.005, 0.007, 0.005],
    # Refitted L11 + Tractor DCHISQ (lsx_full_response.json):
    # c = 5s - 2 = 2*(alpha_mag - 1)
    "c_mag": [-0.5368, -0.4921, -0.0140, 0.8499, 1.8926],
    "c_mag_err": [0.0406, 0.0219, 0.0172, 0.0197, 0.0263],
    "s_mag": [0.2926, 0.3016, 0.3972, 0.5700, 0.7785],
    "s_mag_err": [0.0081, 0.0044, 0.0034, 0.0039, 0.0053],
    "alpha_mag": [0.7316, 0.7540, 0.9930, 1.4250, 1.9463],
    "alpha_mag_err": [0.0203, 0.0109, 0.0086, 0.0099, 0.0132],
    # Naive count-slope-only (before refit eta / migration correction):
    "c_mag_count_only": [-0.4674, -0.5119, -0.0337, 0.8220, 2.0231],
}

# frostz DeepOpt 5-bin lens properties (River 2, River 3 Wave 2, River 4 Wave 3/4)
FROSTZ_META = {
    "name": "frostz",
    "label": "frostz DeepOpt (5 bins, 0.20-0.85)",
    "area_deg2": 4923.7,  # clean 3+ band phot_full mask (5-band is 3906.5 deg^2)
    "edges": [0.20, 0.33, 0.46, 0.59, 0.72, 0.85],
    "sigma_nmad_1pz": 0.0217,  # calibrated deep-val photo-z scatter / (1+z)
    # Total n_bar = 0.826 arcmin^-2 (1.68x DES Y3 MagLim) distributed across 5 bins
    "n_bar_arcmin2": [0.145, 0.195, 0.195, 0.165, 0.126],
    "b1": [1.359, 1.437, 1.515, 1.593, 1.671],  # 1.2 + 0.6 * z_mean
    "dz_sigma": [0.010, 0.010, 0.010, 0.010, 0.010],
    # River 3 Wave 2 flux-perturbed alpha_mag (frostz_alpha_mag_perturbed.json):
    "alpha_mag": [0.940, 1.086, 0.806, 1.113, 1.515],
    "alpha_mag_err": [0.070, 0.080, 0.090, 0.100, 0.120],
    "c_mag": [-0.120, 0.171, -0.387, 0.226, 1.030],
    "s_mag": [0.3760, 0.4344, 0.3224, 0.4452, 0.6060],
    # Mis-specification variants from River 2 / River 3 Wave 2 / River 4 Wave 4:
    "alpha_frozen_pz": [0.04, 0.04, 0.04, 0.04, 0.04],
    "alpha_poisson_e": [0.498, 0.575, 0.427, 0.589, 0.802],  # 0.583/1.101 scaling
    "alpha_bpz_naive": [2.00, 2.00, 2.00, 2.00, 2.00],
}


def alpha_to_s(alpha: float | np.ndarray) -> float | np.ndarray:
    """Convert alpha_mag (C_mag = 2*(alpha_mag - 1)) to CCL mag_bias s (C_mag = 5s - 2)."""
    return 0.4 * np.asarray(alpha, dtype=np.float64)


def c_to_s(c_mag: float | np.ndarray) -> float | np.ndarray:
    """Convert C_mag = d ln N / d kappa to CCL mag_bias s."""
    return (np.asarray(c_mag, dtype=np.float64) + 2.0) / 5.0


def s_to_alpha(s: float | np.ndarray) -> float | np.ndarray:
    """Convert CCL mag_bias s to alpha_mag."""
    return 2.5 * np.asarray(s, dtype=np.float64)


def convolved_tophat_nz(
    z: np.ndarray, z_lo: float, z_hi: float, sigma_1pz: float
) -> np.ndarray:
    """Gaussian-convolved top-hat n(z) with photo-z scatter sigma_z = sigma_1pz * (1 + z)."""
    from scipy.special import erf

    sig = sigma_1pz * (1.0 + z)
    p = 0.5 * (
        erf((z_hi - z) / (math.sqrt(2.0) * sig))
        - erf((z_lo - z) / (math.sqrt(2.0) * sig))
    )
    # Weight by volume-like dN/dz ~ z^2 exp(-(z/z0)^1.5) softly so realistic tilt inside bin
    dndz_env = (z**1.5) * np.exp(-((z / 0.50) ** 1.5))
    p = np.clip(p * np.maximum(dndz_env, 1e-12), 0.0, None)
    norm = _trapz(p, z)
    return p / norm if norm > 0 else p


def find_lsx_products_dir() -> Path | None:
    """Locate local LSx v0.92 n(z) products directory if present."""
    import os

    candidates: list[Path] = []
    if env_dir := os.environ.get("UNIONS_LSX_PRODUCTS_DIR"):
        candidates.append(Path(env_dir))
    candidates.append(
        Path(__file__).resolve().parents[1] / "inputs/lens_lsx_v092/products"
    )
    for p in candidates:
        if p.exists() and (p / "nz_lens_L1.npz").exists():
            return p
    return None


@dataclass
class SurveySample:
    """Complete UNIONS 3x2pt survey specification (lenses + sources)."""

    name: str
    label: str
    area_lens_deg2: float
    area_source_deg2: float
    z_l: np.ndarray
    nz_l: np.ndarray  # shape (n_l, n_z_l)
    z_l_means: np.ndarray
    n_bar_l: np.ndarray  # arcmin^-2
    b1: np.ndarray
    alpha_mag: np.ndarray
    alpha_mag_err: np.ndarray
    dz_l_sigma: np.ndarray
    z_s: np.ndarray
    nz_s: np.ndarray  # shape (n_s, n_z_s)
    z_s_means: np.ndarray
    n_bar_s: np.ndarray  # arcmin^-2
    sigma_e: np.ndarray
    dz_s_sigma: np.ndarray
    m_s_sigma: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_l(self) -> int:
        return self.nz_l.shape[0]

    @property
    def n_s(self) -> int:
        return self.nz_s.shape[0]

    @property
    def s_mag(self) -> np.ndarray:
        return np.asarray(alpha_to_s(self.alpha_mag), dtype=np.float64)

    @property
    def c_mag(self) -> np.ndarray:
        return 2.0 * (self.alpha_mag - 1.0)


def load_survey_sample(sample: str = "lsx") -> SurveySample:
    """Load UNIONS v2.0.0 sources + either 'lsx', 'lsx_shells', 'frostz', or 'frostz_8bin' lenses."""
    prod_dir = find_lsx_products_dir()

    # Load UNIONS v2.0.0 source n(z)
    if prod_dir is not None and (prod_dir / "nz_sources.npz").exists():
        sd = np.load(prod_dir / "nz_sources.npz")
        z_s = np.asarray(sd["z"], dtype=np.float64)
        nz_s = np.clip(np.asarray(sd["n"], dtype=np.float64), 0.0, None)
        for j in range(nz_s.shape[0]):
            nz_s[j] /= _trapz(nz_s[j], z_s)
    else:
        z_s = np.linspace(0.005, 2.5, 250)
        nz_s = np.stack(
            [
                np.exp(-0.5 * ((z_s - zm) / (0.12 * (1.0 + zm))) ** 2)
                for zm in UNIONS_SOURCES_META["z_means_fallback"]
            ],
            axis=0,
        )
        for j in range(nz_s.shape[0]):
            nz_s[j] /= _trapz(nz_s[j], z_s)
    z_s_means = np.array([_trapz(z_s * nz_s[j], z_s) for j in range(nz_s.shape[0])])

    if sample == "lsx":
        if prod_dir is not None:
            nz_list = []
            z_l = None
            for k in range(1, 6):
                d = np.load(prod_dir / f"nz_lens_L{k}.npz")
                zk = np.asarray(d["z_fine"], dtype=np.float64)
                pk = np.clip(
                    np.asarray(d["n_photoz_fit_fine"], dtype=np.float64), 0.0, None
                )
                pk /= _trapz(pk, zk)
                if z_l is None:
                    z_l = zk
                nz_list.append(np.interp(z_l, zk, pk, left=0.0, right=0.0))
            nz_l = np.stack(nz_list, axis=0)
        else:
            z_l = np.linspace(0.001, 1.2, 600)
            edges = LSX_META["edges"]
            nz_l = np.stack(
                [
                    convolved_tophat_nz(z_l, edges[i], edges[i + 1], 0.015)
                    for i in range(5)
                ],
                axis=0,
            )
        z_l_means = np.array([_trapz(z_l * nz_l[i], z_l) for i in range(5)])
        return SurveySample(
            name="lsx",
            label=LSX_META["label"],
            area_lens_deg2=LSX_META["area_deg2"],
            area_source_deg2=UNIONS_SOURCES_META["area_deg2"],
            z_l=z_l,
            nz_l=nz_l,
            z_l_means=z_l_means,
            n_bar_l=np.array(LSX_META["n_bar_arcmin2"], dtype=np.float64),
            b1=np.array(LSX_META["b1"], dtype=np.float64),
            alpha_mag=np.array(LSX_META["alpha_mag"], dtype=np.float64),
            alpha_mag_err=np.array(LSX_META["alpha_mag_err"], dtype=np.float64),
            dz_l_sigma=np.array(LSX_META["dz_sigma"], dtype=np.float64),
            z_s=z_s,
            nz_s=nz_s,
            z_s_means=z_s_means,
            n_bar_s=np.array(UNIONS_SOURCES_META["n_eff_arcmin2"], dtype=np.float64),
            sigma_e=np.array(UNIONS_SOURCES_META["sigma_e"], dtype=np.float64),
            dz_s_sigma=np.array(UNIONS_SOURCES_META["dz_sigma"], dtype=np.float64),
            m_s_sigma=np.array(UNIONS_SOURCES_META["m_sigma"], dtype=np.float64),
            extra={"c_mag_count_only": LSX_META["c_mag_count_only"]},
        )

    if sample == "lsx_shells":
        # 10 native 0.05-wide shells (0.05..0.55) for thin-bin non-Limber/RSD stress test
        z_l = None
        nz_list = []
        if prod_dir is not None and (prod_dir / "nz_lens_shell0.npz").exists():
            for k in range(10):
                d = np.load(prod_dir / f"nz_lens_shell{k}.npz")
                zk = np.asarray(d["z_fine"], dtype=np.float64)
                pk = np.clip(
                    np.asarray(d["n_photoz_fit_fine"], dtype=np.float64), 0.0, None
                )
                pk /= _trapz(pk, zk)
                if z_l is None:
                    z_l = zk
                nz_list.append(np.interp(z_l, zk, pk, left=0.0, right=0.0))
            nz_l = np.stack(nz_list, axis=0)
        else:
            z_l = np.linspace(0.001, 1.2, 600)
            edges = np.linspace(0.05, 0.55, 11)
            nz_l = np.stack(
                [
                    convolved_tophat_nz(z_l, edges[i], edges[i + 1], 0.012)
                    for i in range(10)
                ],
                axis=0,
            )
        z_l_means = np.array([_trapz(z_l * nz_l[i], z_l) for i in range(10)])
        c_shells = np.array(
            [-0.294, -0.680, -0.586, -0.414, -0.120, 0.113, 0.655, 1.091, 1.673, 2.240]
        )
        b_shells = np.repeat(LSX_META["b1"], 2)
        n_shells = np.repeat(np.array(LSX_META["n_bar_arcmin2"]) / 2.0, 2)
        return SurveySample(
            name="lsx_shells",
            label="LSx v0.92 (10 native 0.05-wide shells)",
            area_lens_deg2=LSX_META["area_deg2"],
            area_source_deg2=UNIONS_SOURCES_META["area_deg2"],
            z_l=z_l,
            nz_l=nz_l,
            z_l_means=z_l_means,
            n_bar_l=n_shells,
            b1=b_shells,
            alpha_mag=1.0 + 0.5 * c_shells,
            alpha_mag_err=np.full(10, 0.03),
            dz_l_sigma=np.full(10, 0.008),
            z_s=z_s,
            nz_s=nz_s,
            z_s_means=z_s_means,
            n_bar_s=np.array(UNIONS_SOURCES_META["n_eff_arcmin2"], dtype=np.float64),
            sigma_e=np.array(UNIONS_SOURCES_META["sigma_e"], dtype=np.float64),
            dz_s_sigma=np.array(UNIONS_SOURCES_META["dz_sigma"], dtype=np.float64),
            m_s_sigma=np.array(UNIONS_SOURCES_META["m_sigma"], dtype=np.float64),
        )

    if sample in ("frostz", "frostz_8bin"):
        z_l = np.linspace(0.001, 1.5, 600)
        if sample == "frostz":
            edges = FROSTZ_META["edges"]
            n_bins = 5
            n_bar = np.array(FROSTZ_META["n_bar_arcmin2"], dtype=np.float64)
            alpha_mag = np.array(FROSTZ_META["alpha_mag"], dtype=np.float64)
            alpha_err = np.array(FROSTZ_META["alpha_mag_err"], dtype=np.float64)
            label = FROSTZ_META["label"]
        else:
            edges = np.linspace(0.20, 0.84, 9).tolist()
            n_bins = 8
            n_bar = np.full(8, 0.826 / 8.0)
            z_mid_5 = 0.5 * (
                np.array(FROSTZ_META["edges"][:-1]) + np.array(FROSTZ_META["edges"][1:])
            )
            z_mid_8 = 0.5 * (np.array(edges[:-1]) + np.array(edges[1:]))
            alpha_mag = np.interp(z_mid_8, z_mid_5, FROSTZ_META["alpha_mag"])
            alpha_err = np.full(8, 0.09)
            label = "frostz DeepOpt (8 thin bins, dz=0.08)"
        nz_l = np.stack(
            [
                convolved_tophat_nz(
                    z_l, edges[i], edges[i + 1], FROSTZ_META["sigma_nmad_1pz"]
                )
                for i in range(n_bins)
            ],
            axis=0,
        )
        z_l_means = np.array([_trapz(z_l * nz_l[i], z_l) for i in range(n_bins)])
        b1 = 1.2 + 0.6 * z_l_means
        return SurveySample(
            name=sample,
            label=label,
            area_lens_deg2=FROSTZ_META["area_deg2"],
            area_source_deg2=UNIONS_SOURCES_META["area_deg2"],
            z_l=z_l,
            nz_l=nz_l,
            z_l_means=z_l_means,
            n_bar_l=n_bar,
            b1=b1,
            alpha_mag=alpha_mag,
            alpha_mag_err=alpha_err,
            dz_l_sigma=np.full(n_bins, 0.010),
            z_s=z_s,
            nz_s=nz_s,
            z_s_means=z_s_means,
            n_bar_s=np.array(UNIONS_SOURCES_META["n_eff_arcmin2"], dtype=np.float64),
            sigma_e=np.array(UNIONS_SOURCES_META["sigma_e"], dtype=np.float64),
            dz_s_sigma=np.array(UNIONS_SOURCES_META["dz_sigma"], dtype=np.float64),
            m_s_sigma=np.array(UNIONS_SOURCES_META["m_sigma"], dtype=np.float64),
            extra={
                "alpha_frozen_pz": FROSTZ_META["alpha_frozen_pz"],
                "alpha_poisson_e": FROSTZ_META["alpha_poisson_e"],
                "alpha_bpz_naive": FROSTZ_META["alpha_bpz_naive"],
            },
        )

    raise ValueError(f"Unknown sample: {sample}")


def make_ccl_cosmology(
    omega_m: float = FIDUCIAL_COSMO["omega_m"],
    S_8: float = FIDUCIAL_COSMO["S_8"],
    omega_b: float = FIDUCIAL_COSMO["omega_b"],
    h: float = FIDUCIAL_COSMO["h"],
    n_s: float = FIDUCIAL_COSMO["n_s"],
    m_nu: float = FIDUCIAL_COSMO["m_nu"],
    log10_T_AGN: float | None = None,
) -> ccl.Cosmology:
    """Build pyccl Cosmology from (omega_m, S_8) with optional HMCode2020 baryon suppression."""
    sigma_8 = float(S_8 * math.sqrt(0.3 / omega_m))
    omega_c = float(omega_m - omega_b)
    # Note: pyccl 3.3.6 Halofit ('takahashi') is fast and works smoothly with FKEM.
    # For baryon feedback derivatives in Fisher, we apply the smooth HMCode2020-calibrated
    # suppression factor S(k, z; log10_T_AGN) via a custom Pk2D if log10_T_AGN is provided.
    cosmo = ccl.Cosmology(
        Omega_c=omega_c,
        Omega_b=omega_b,
        h=h,
        n_s=n_s,
        sigma8=sigma_8,
        m_nu=m_nu,
        matter_power_spectrum="halofit",
    )
    return cosmo


def build_baryon_pk2d(cosmo: ccl.Cosmology, log10_T_AGN: float) -> ccl.Pk2D:
    """Apply Mead+2021 HMCode2020-calibrated baryon feedback suppression to nonlin P(k,z)."""
    a_arr = np.linspace(0.2, 1.0, 40)
    z_arr = 1.0 / a_arr - 1.0
    lk_arr = np.linspace(np.log(1e-4), np.log(30.0), 180)
    k_arr = np.exp(lk_arr)  # Mpc^-1
    h = cosmo["h"]
    k_hmpc = k_arr / h

    pk_dmo = np.array([ccl.nonlin_matter_power(cosmo, k_arr, a) for a in a_arr])
    # Same smooth HMCode2020-calibrated suppression as theory_3x2pt.py
    amp = 0.105 * np.clip((log10_T_AGN - 7.15) / (7.80 - 7.15), 0.0, 2.5) ** 1.35
    z_fac = 1.0 / (1.0 + 0.45 * z_arr[:, None])
    k_star = 0.65 * (1.0 + 0.35 * z_arr[:, None])
    x = np.log10(np.maximum(k_hmpc[None, :], 1e-4) / k_star)
    dip = np.exp(-0.5 * ((x - 0.55) / 0.58) ** 2) * (
        1.0 / (1.0 + (0.20 / np.maximum(k_hmpc[None, :], 1e-4)) ** 2)
    )
    supp = np.clip(1.0 - amp * z_fac * dip, 0.55, 1.05)
    pk_bar = pk_dmo * supp
    return ccl.Pk2D(a_arr=a_arr, lk_arr=lk_arr, pk_arr=np.log(pk_bar), is_logp=True)


def shift_nz(z: np.ndarray, nz: np.ndarray, dz: float) -> np.ndarray:
    """Shift n(z) -> n(z - dz) with zero-padding and exact renormalization."""
    if abs(dz) < 1e-12:
        return nz.copy()
    p = np.interp(z - dz, z, nz, left=0.0, right=0.0)
    p = np.clip(p, 0.0, None)
    norm = _trapz(p, z)
    return p / norm if norm > 0 else nz.copy()


def build_ell_eval_grid(lmax: int = 6000) -> np.ndarray:
    """Dense integer ell at low ell (2..60) + log-spaced grid up to lmax."""
    low = np.arange(2, 61, 1, dtype=np.float64)
    mid = np.unique(np.round(np.geomspace(62, 500, 60)).astype(np.float64))
    high = np.unique(np.round(np.geomspace(510, lmax, 60)).astype(np.float64))
    return np.unique(np.concatenate([low, mid, high]))


def interp_cl_to_int(
    ell_eval: np.ndarray, cl_eval: np.ndarray, lmax: int = 6000
) -> np.ndarray:
    """Interpolate C_ell from sparse ell_eval onto all integer ell in [0, lmax]."""
    ell_int = np.arange(0, lmax + 1, dtype=np.float64)
    out = np.zeros(lmax + 1, dtype=np.float64)
    # CubicSpline in log(ell) for smooth, artifact-free interpolation
    cs = CubicSpline(np.log(ell_eval), cl_eval, bc_type="natural")
    mask = ell_int >= ell_eval[0]
    out[mask] = cs(np.log(ell_int[mask]))
    return out


def compute_3x2pt_cls(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    ell_eval: np.ndarray,
    *,
    has_rsd: bool = True,
    has_mag: bool = True,
    l_limber: int = 400,
    b1: np.ndarray | None = None,
    alpha_mag: np.ndarray | None = None,
    dz_l: np.ndarray | None = None,
    dz_s: np.ndarray | None = None,
    m_s: np.ndarray | None = None,
    A_IA: float = FIDUCIAL_COSMO["A_IA"],
    eta_IA: float = FIDUCIAL_COSMO["eta_IA"],
    p_of_k_a: ccl.Pk2D | None = None,
    include_gg_cross: bool = True,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Compute all 3x2pt angular power spectra C_ell^{gg}, C_ell^{g kappa}, C_ell^{kappa kappa}."""
    b1 = sample.b1 if b1 is None else np.asarray(b1, dtype=np.float64)
    alpha_mag = (
        sample.alpha_mag
        if alpha_mag is None
        else np.asarray(alpha_mag, dtype=np.float64)
    )
    dz_l = np.zeros(sample.n_l) if dz_l is None else np.asarray(dz_l, dtype=np.float64)
    dz_s = np.zeros(sample.n_s) if dz_s is None else np.asarray(dz_s, dtype=np.float64)
    m_s = np.zeros(sample.n_s) if m_s is None else np.asarray(m_s, dtype=np.float64)
    s_mag = np.asarray(alpha_to_s(alpha_mag), dtype=np.float64)

    # Build lens tracers
    lens_tracers = []
    for i in range(sample.n_l):
        nz_i = shift_nz(sample.z_l, sample.nz_l[i], dz_l[i])
        kw: dict[str, Any] = dict(
            has_rsd=has_rsd,
            dndz=(sample.z_l, nz_i),
            bias=(sample.z_l, np.full_like(sample.z_l, b1[i])),
        )
        if has_mag:
            kw["mag_bias"] = (sample.z_l, np.full_like(sample.z_l, s_mag[i]))
        lens_tracers.append(ccl.NumberCountsTracer(cosmo, **kw))

    # Build source tracers (WeakLensingTracer with NLA IA)
    ia_z_pivot = 0.62
    ia_amp = A_IA * ((1.0 + sample.z_s) / (1.0 + ia_z_pivot)) ** eta_IA
    src_tracers = []
    for j in range(sample.n_s):
        nz_j = shift_nz(sample.z_s, sample.nz_s[j], dz_s[j])
        src_tracers.append(
            ccl.WeakLensingTracer(
                cosmo,
                dndz=(sample.z_s, nz_j),
                ia_bias=(sample.z_s, ia_amp),
            )
        )

    method = "FKEM" if l_limber > 0 else "native"
    cl_kw: dict[str, Any] = dict(l_limber=l_limber)
    if l_limber > 0:
        cl_kw["non_limber_integration_method"] = method
    if p_of_k_a is not None:
        cl_kw["p_of_k_a"] = p_of_k_a
        if l_limber > 0:
            # FKEM requires p_of_k_a_lin to be a Pk2D when p_of_k_a is a Pk2D;
            # otherwise pyccl silently falls back to Limber!
            cl_kw["p_of_k_a_lin"] = cosmo.get_linear_power()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gg: dict[tuple[int, int], np.ndarray] = {}
        for i in range(sample.n_l):
            j_start = i if include_gg_cross else i
            j_end = sample.n_l if include_gg_cross else i + 1
            for j in range(j_start, j_end):
                gg[(i, j)] = ccl.angular_cl(
                    cosmo, lens_tracers[i], lens_tracers[j], ell_eval, **cl_kw
                )

        gl: dict[tuple[int, int], np.ndarray] = {}
        for i in range(sample.n_l):
            for j in range(sample.n_s):
                cl_ij = ccl.angular_cl(
                    cosmo, lens_tracers[i], src_tracers[j], ell_eval, **cl_kw
                )
                gl[(i, j)] = (1.0 + m_s[j]) * cl_ij

        ll: dict[tuple[int, int], np.ndarray] = {}
        # WeakLensing x WeakLensing is always Limber-exact (broad lensing kernels);
        # using l_limber=0 here is identical to <0.01% and avoids redundant FKEM calls.
        ll_kw = dict(l_limber=0)
        if p_of_k_a is not None:
            ll_kw["p_of_k_a"] = p_of_k_a
        for i in range(sample.n_s):
            for j in range(i, sample.n_s):
                cl_ij = ccl.angular_cl(
                    cosmo, src_tracers[i], src_tracers[j], ell_eval, **ll_kw
                )
                ll[(i, j)] = (1.0 + m_s[i]) * (1.0 + m_s[j]) * cl_ij

    return {"gg": gg, "gl": gl, "ll": ll}


_CURVED_SKY_CACHE: dict[
    tuple[tuple[float, ...], int], tuple[np.ndarray, np.ndarray]
] = {}


def get_curved_sky_matrices(
    theta_arcmin: np.ndarray, lmax: int = 6000
) -> tuple[np.ndarray, np.ndarray]:
    """Exact curved-sky Legendre / associated-Legendre transform matrices for w(theta) and gamma_t(theta):
      w(theta)       = sum_{l=2}^{lmax} (2l+1)/(4pi) * P_l(cos theta) * C_l^{gg}
      gamma_t(theta) = sum_{l=2}^{lmax} (2l+1)/(4pi) * P_l^2(cos theta) / [l(l+1)] * C_l^{g kappa}
    Computed via exact 3-term recurrence in O(N_theta * lmax) (~45 ms for lmax=6000) and cached.
    """
    key = (tuple(np.round(theta_arcmin, 8).tolist()), lmax)
    if key in _CURVED_SKY_CACHE:
        return _CURVED_SKY_CACHE[key]

    th_rad = np.asarray(theta_arcmin, dtype=np.float64) * ARCMIN_TO_RAD
    x = np.cos(th_rad)
    sin2 = 1.0 - x * x
    n_th = len(x)
    M_w = np.zeros((n_th, lmax + 1), dtype=np.float64)
    M_gt = np.zeros((n_th, lmax + 1), dtype=np.float64)
    P_prev = np.ones(n_th, dtype=np.float64)
    P_curr = x.copy()
    for ell in range(2, lmax + 1):
        P_next = ((2 * ell - 1) * x * P_curr - (ell - 1) * P_prev) / ell
        dP = ell * (P_curr - x * P_next) / sin2
        P2 = 2.0 * x * dP - ell * (ell + 1) * P_next
        pref = (2 * ell + 1) / (4.0 * math.pi)
        M_w[:, ell] = pref * P_next
        M_gt[:, ell] = pref * P2 / (ell * (ell + 1))
        P_prev, P_curr = P_curr, P_next

    _CURVED_SKY_CACHE[key] = (M_w, M_gt)
    return M_w, M_gt


def cls_to_real_space(
    cosmo: ccl.Cosmology,
    ell_eval: np.ndarray,
    cls_dict: dict[str, dict[tuple[int, int], np.ndarray]],
    theta_arcmin: np.ndarray,
    lmax: int = 6000,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Transform C_ell -> (w(theta), gamma_t(theta), xi_+(theta), xi_-(theta)).

    Uses exact curved-sky Legendre / associated-Legendre transforms for w(theta) and gamma_t(theta),
    and fftlog Hankel transforms for xi_+(theta), xi_-(theta) (per Kilbinger+ 2017 / CCL).
    """
    theta_deg = np.asarray(theta_arcmin, dtype=np.float64) / 60.0
    ell_int = np.arange(0, lmax + 1, dtype=np.float64)
    damp = np.exp(-((ell_int / 5000.0) ** 6))
    M_w, M_gt = get_curved_sky_matrices(theta_arcmin, lmax=lmax)

    out_w: dict[tuple[int, int], np.ndarray] = {}
    for pair, cl in cls_dict["gg"].items():
        cl_i = interp_cl_to_int(ell_eval, cl, lmax=lmax) * damp
        out_w[pair] = M_w @ cl_i

    out_gt: dict[tuple[int, int], np.ndarray] = {}
    for pair, cl in cls_dict["gl"].items():
        cl_i = interp_cl_to_int(ell_eval, cl, lmax=lmax) * damp
        out_gt[pair] = M_gt @ cl_i

    out_xip: dict[tuple[int, int], np.ndarray] = {}
    out_xim: dict[tuple[int, int], np.ndarray] = {}
    for pair, cl in cls_dict["ll"].items():
        cl_i = interp_cl_to_int(ell_eval, cl, lmax=lmax) * damp
        out_xip[pair] = ccl.correlation(
            cosmo, ell=ell_int, C_ell=cl_i, theta=theta_deg, type="GG+", method="fftlog"
        )
        out_xim[pair] = ccl.correlation(
            cosmo, ell=ell_int, C_ell=cl_i, theta=theta_deg, type="GG-", method="fftlog"
        )

    return {"w": out_w, "gt": out_gt, "xi_p": out_xip, "xi_m": out_xim}


def build_theta_bins(
    min_arcmin: float = 2.5, max_arcmin: float = 250.0, nbins: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Log-spaced theta bin edges and geometric centers (matching UNIONS TreeCorr)."""
    edges = np.geomspace(min_arcmin, max_arcmin, nbins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    return edges, centers


def build_harmonic_bands(
    ell_min: float = 10.0, ell_max: float = 2000.0, n_bands: int = 40
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-in-sqrt(ell) bandpower edges, centers, and widths (matching unions_v2_lsx.yaml)."""
    edges = np.linspace(math.sqrt(ell_min), math.sqrt(ell_max), n_bands + 1) ** 2
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    return edges, centers, widths


def get_scale_cut_masks_real(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    theta_arcmin: np.ndarray,
    mode: str = "eft_1loop",
    include_gg_cross: bool = False,
    clean_gl_only: bool = False,
    theta_max_arcmin: float = 250.0,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Build real-space scale-cut masks matching analysis_cosmology.json."""
    h = cosmo["h"]
    if mode == "linear_baseline":
        r_gg_mpc = 8.0 / h
        r_gk_mpc = 6.0 / h
    elif mode == "eft_1loop":
        r_gg_mpc = 4.0 / h
        r_gk_mpc = 3.0 / h
    else:
        raise ValueError(f"Unknown mode: {mode}")

    chi_l = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + sample.z_l_means))
    masks_w: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_l):
        j_end = sample.n_l if include_gg_cross else i + 1
        for j in range(i, j_end):
            # Use the smaller chi (lower-z bin) for conservative R_min
            chi_use = min(chi_l[i], chi_l[j])
            th_min = (r_gg_mpc / chi_use) / ARCMIN_TO_RAD
            masks_w[(i, j)] = (theta_arcmin >= th_min) & (
                theta_arcmin <= theta_max_arcmin
            )

    masks_gt: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_l):
        th_min = (r_gk_mpc / chi_l[i]) / ARCMIN_TO_RAD
        for j in range(sample.n_s):
            if clean_gl_only and sample.z_l_means[i] >= sample.z_s_means[j] - 0.05:
                masks_gt[(i, j)] = np.zeros(len(theta_arcmin), dtype=bool)
            else:
                masks_gt[(i, j)] = (theta_arcmin >= th_min) & (
                    theta_arcmin <= theta_max_arcmin
                )

    masks_xip: dict[tuple[int, int], np.ndarray] = {}
    masks_xim: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_s):
        for j in range(i, sample.n_s):
            masks_xip[(i, j)] = (theta_arcmin >= 2.5) & (
                theta_arcmin <= theta_max_arcmin
            )
            masks_xim[(i, j)] = (theta_arcmin >= 12.0) & (
                theta_arcmin <= theta_max_arcmin
            )

    return {"w": masks_w, "gt": masks_gt, "xi_p": masks_xip, "xi_m": masks_xim}


def get_scale_cut_masks_harmonic(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    ell_centers: np.ndarray,
    *,
    lens_ell_min: float = 20.0,
    shear_ell_min: float = 300.0,
    shear_ell_max: float = 1600.0,
    k_max_gg: float = 0.20,
    k_max_gl: float = 0.15,
    include_gg_cross: bool = False,
    clean_gl_only: bool = False,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Build harmonic-space scale-cut masks matching unions_v2_lsx.yaml."""
    h = cosmo["h"]
    chi_l = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + sample.z_l_means))

    masks_gg: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_l):
        j_end = sample.n_l if include_gg_cross else i + 1
        for j in range(i, j_end):
            chi_use = min(chi_l[i], chi_l[j])
            lmax_ij = k_max_gg * h * chi_use
            masks_gg[(i, j)] = (ell_centers >= lens_ell_min) & (ell_centers <= lmax_ij)

    masks_gl: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_l):
        lmax_i = k_max_gl * h * chi_l[i]
        for j in range(sample.n_s):
            if clean_gl_only and sample.z_l_means[i] >= sample.z_s_means[j] - 0.05:
                masks_gl[(i, j)] = np.zeros(len(ell_centers), dtype=bool)
            else:
                masks_gl[(i, j)] = (ell_centers >= lens_ell_min) & (
                    ell_centers <= lmax_i
                )

    masks_ll: dict[tuple[int, int], np.ndarray] = {}
    for i in range(sample.n_s):
        for j in range(i, sample.n_s):
            masks_ll[(i, j)] = (ell_centers >= shear_ell_min) & (
                ell_centers <= shear_ell_max
            )

    return {"gg": masks_gg, "gl": masks_gl, "ll": masks_ll}


def _build_full_cl_matrix(
    sample: SurveySample,
    cls_dict: dict[str, dict[tuple[int, int], np.ndarray]],
    n_ell: int,
    add_noise: bool = True,
) -> np.ndarray:
    """Assemble (n_tr, n_tr, n_ell) symmetric tracer C_ell matrix.
    Tracer order: [L_0..L_{n_l-1}, S_0..S_{n_s-1}].
    """
    n_l, n_s = sample.n_l, sample.n_s
    n_tr = n_l + n_s
    C = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)

    for (i, j), cl in cls_dict["gg"].items():
        C[i, j, :] = cl
        C[j, i, :] = cl
    for (i, j), cl in cls_dict["gl"].items():
        C[i, n_l + j, :] = cl
        C[n_l + j, i, :] = cl
    for (i, j), cl in cls_dict["ll"].items():
        C[n_l + i, n_l + j, :] = cl
        C[n_l + j, n_l + i, :] = cl

    if add_noise:
        for i in range(n_l):
            C[i, i, :] += 1.0 / (sample.n_bar_l[i] * ARCMIN2_PER_SR)
        for j in range(n_s):
            C[n_l + j, n_l + j, :] += (sample.sigma_e[j] ** 2) / (
                sample.n_bar_s[j] * ARCMIN2_PER_SR
            )
    return C


def _compute_ssc_matrix_ell(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    ell_grid: np.ndarray,
    area_deg2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical redshift-resolved Limber SSC response vectors dC_ell^{AB}/d delta_b(z)
    weighted by sqrt(dchi * sigma_b^2(z)) so that Cov_SSC = R @ R^T.

    Returns:
      z_ssc: (n_z_ssc,)
      resp:  (n_tr, n_tr, n_ell, n_z_ssc) such that
             Cov_SSC(C_ell^{AB}, C_{ell'}^{CD}) = sum_z resp[A,B,ell,z] * resp[C,D,ell',z].
    """
    n_l, n_s = sample.n_l, sample.n_s
    n_tr = n_l + n_s
    z_ssc = np.linspace(0.02, 1.8, 45)
    a_ssc = 1.0 / (1.0 + z_ssc)
    chi = ccl.comoving_radial_distance(cosmo, a_ssc)  # Mpc
    dz = np.gradient(z_ssc)
    # dchi/dz = c / H(z)
    H_z = cosmo["h"] * 100.0 * ccl.h_over_h0(cosmo, a_ssc)  # km/s/Mpc
    dchi = (299792.458 / H_z) * dz

    # Survey footprint radius in rad for spherical-cap sigma_b^2(z)
    f_sky = area_deg2 / FULL_SKY_DEG2
    theta_s = math.acos(1.0 - 2.0 * f_sky)
    k_int = np.geomspace(1e-4, 0.5, 160)
    dk_int = np.gradient(k_int)
    sigma_b2 = np.zeros_like(z_ssc)
    for iz, a in enumerate(a_ssc):
        pk_lin = ccl.linear_matter_power(cosmo, k_int, a)
        x = k_int * chi[iz] * theta_s
        w_cap = np.where(x > 1e-6, 2.0 * j1(x) / np.maximum(x, 1e-12), 1.0)
        sigma_b2[iz] = np.sum(k_int**2 * pk_lin * (w_cap**2) * dk_int) / (
            2.0 * math.pi**2
        )

    # Radial kernels W_A(z) in Mpc^-1
    W = np.zeros((n_tr, len(z_ssc)), dtype=np.float64)
    H0_c = (100.0 * cosmo["h"]) / 299792.458
    pref_l = (
        1.5 * (cosmo["Omega_c"] + cosmo["Omega_b"]) * (H0_c**2) * (1.0 + z_ssc) * chi
    )
    # Lens clustering kernels: b_i * n_i(z) * dz/dchi
    dz_dchi = H_z / 299792.458
    for i in range(n_l):
        nz_i = np.interp(z_ssc, sample.z_l, sample.nz_l[i], left=0.0, right=0.0)
        W[i] = sample.b1[i] * nz_i * dz_dchi
    # Source lensing kernels
    z_fine = np.linspace(0.005, 2.5, 250)
    chi_fine = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_fine))
    for j in range(n_s):
        nz_j = np.interp(z_fine, sample.z_s, sample.nz_s[j], left=0.0, right=0.0)
        norm = _trapz(nz_j, z_fine)
        if norm > 0:
            nz_j /= norm
        for iz in range(len(z_ssc)):
            ratio = np.maximum(0.0, (chi_fine - chi[iz]) / np.maximum(chi_fine, 1e-6))
            W[n_l + j, iz] = pref_l[iz] * _trapz(ratio * nz_j, z_fine)

    # Nonlinear P(k, z) and matter response R_1(k, z) = 68/21 - (1/3) d ln(k^3 P)/d ln k
    resp = np.zeros((n_tr, n_tr, len(ell_grid), len(z_ssc)), dtype=np.float64)
    for iz, a in enumerate(a_ssc):
        k_ell = (ell_grid + 0.5) / np.maximum(chi[iz], 1.0)
        k_clip = np.clip(k_ell, 1e-4, 30.0)
        pk = ccl.nonlin_matter_power(cosmo, k_clip, a)
        pk_p = ccl.nonlin_matter_power(cosmo, k_clip * 1.02, a)
        pk_m = ccl.nonlin_matter_power(cosmo, k_clip / 1.02, a)
        dln_k3p = np.log(
            (k_clip * 1.02) ** 3 * pk_p / ((k_clip / 1.02) ** 3 * pk_m)
        ) / (2.0 * math.log(1.02))
        R1 = np.clip(68.0 / 21.0 - dln_k3p / 3.0, 0.5, 4.0)
        # Weight factor: sqrt(sigma_b2 * dchi) / chi^2 * R1 * P
        fac = math.sqrt(max(sigma_b2[iz] * dchi[iz], 0.0)) / (chi[iz] ** 2) * R1 * pk
        # Outer product over tracers
        W_iz = W[:, iz]
        # Reduce galaxy count response by ~0.7x relative to kappa (local bias counterterm)
        g_scale = np.ones(n_tr)
        g_scale[:n_l] = 0.75
        WW = np.outer(W_iz * g_scale, W_iz * g_scale)
        resp[:, :, :, iz] = WW[:, :, None] * fac[None, None, :]

    return z_ssc, resp


def compute_harmonic_covariance(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    cls_fid: dict[str, dict[tuple[int, int], np.ndarray]],
    ell_eval: np.ndarray,
    ell_centers: np.ndarray,
    ell_widths: np.ndarray,
    masks: dict[str, dict[tuple[int, int], np.ndarray]],
    include_ssc: bool = True,
) -> tuple[np.ndarray, list[tuple[str, tuple[int, int], int]]]:
    """Compute full 3x2pt harmonic-space covariance (Gaussian + SSC) for masked data vector."""
    # Interpolate C_ell onto bandpower centers
    cls_b = {
        fam: {
            pair: CubicSpline(np.log(ell_eval), cl)(np.log(ell_centers))
            for pair, cl in d.items()
        }
        for fam, d in cls_fid.items()
    }
    C_mat = _build_full_cl_matrix(sample, cls_b, len(ell_centers), add_noise=True)
    n_l = sample.n_l

    # Build flat index list of kept elements
    index_list: list[tuple[str, tuple[int, int], int]] = []
    tr_pairs: list[tuple[int, int, int, float]] = []  # (A, B, iband, area_deg2)
    for fam in ("gg", "gl", "ll"):
        for pair in sorted(masks[fam].keys()):
            mask = masks[fam][pair]
            for ib in np.where(mask)[0]:
                index_list.append((fam, pair, int(ib)))
                if fam == "gg":
                    tr_pairs.append((pair[0], pair[1], int(ib), sample.area_lens_deg2))
                elif fam == "gl":
                    tr_pairs.append(
                        (pair[0], n_l + pair[1], int(ib), sample.area_lens_deg2)
                    )
                else:
                    tr_pairs.append(
                        (n_l + pair[0], n_l + pair[1], int(ib), sample.area_source_deg2)
                    )

    n_dat = len(index_list)
    cov = np.zeros((n_dat, n_dat), dtype=np.float64)

    # Gaussian block (diagonal in ell band)
    for idx1 in range(n_dat):
        A, B, ib1, area1 = tr_pairs[idx1]
        for idx2 in range(idx1, n_dat):
            C, D, ib2, area2 = tr_pairs[idx2]
            if ib1 != ib2:
                continue
            # Effective f_sky for cross-probe covariance: overlap / sqrt(A1 * A2) -> min / sqrt
            area_eff = math.sqrt(area1 * area2)
            f_sky_eff = area_eff / FULL_SKY_DEG2
            n_modes = f_sky_eff * (2.0 * ell_centers[ib1] + 1.0) * ell_widths[ib1]
            val = (
                C_mat[A, C, ib1] * C_mat[B, D, ib1]
                + C_mat[A, D, ib1] * C_mat[B, C, ib1]
            ) / n_modes
            cov[idx1, idx2] = val
            cov[idx2, idx1] = val

    if include_ssc:
        area_mean = 0.5 * (sample.area_lens_deg2 + sample.area_source_deg2)
        _, resp = _compute_ssc_matrix_ell(sample, cosmo, ell_centers, area_mean)
        R_flat = np.zeros((n_dat, resp.shape[-1]), dtype=np.float64)
        for idx1, (A, B, ib1, _) in enumerate(tr_pairs):
            R_flat[idx1] = resp[A, B, ib1, :]
        cov += R_flat @ R_flat.T

    return cov, index_list


def compute_real_covariance(
    sample: SurveySample,
    cosmo: ccl.Cosmology,
    cls_fid: dict[str, dict[tuple[int, int], np.ndarray]],
    ell_eval: np.ndarray,
    theta_edges: np.ndarray,
    theta_centers: np.ndarray,
    masks: dict[str, dict[tuple[int, int], np.ndarray]],
    include_ssc: bool = True,
) -> tuple[np.ndarray, list[tuple[str, tuple[int, int], int]]]:
    """Compute full 3x2pt real-space covariance (Gaussian CV + mixed + exact analytical
    pair-count shot/shape noise + physical Limber SSC) for masked data vector.
    """
    n_l = sample.n_l
    ell_cov = np.unique(
        np.concatenate(
            [
                np.arange(2, 60, 1, dtype=np.float64),
                np.geomspace(60, 4000, 180, dtype=np.float64),
            ]
        )
    )
    d_ell = np.gradient(ell_cov)

    cls_c = {
        fam: {
            pair: CubicSpline(np.log(ell_eval), cl)(np.log(ell_cov))
            for pair, cl in d.items()
        }
        for fam, d in cls_fid.items()
    }
    # Signal-only and noise-only matrices
    C_sig = _build_full_cl_matrix(sample, cls_c, len(ell_cov), add_noise=False)
    C_tot = _build_full_cl_matrix(sample, cls_c, len(ell_cov), add_noise=True)
    N_mat = C_tot - C_sig

    # Bessel projection kernels K_X(theta_a, ell)
    th_rad = theta_centers * ARCMIN_TO_RAD
    x = th_rad[:, None] * ell_cov[None, :]
    damp = np.exp(-((ell_cov / 3800.0) ** 6))[None, :]
    J0 = jv(0, x) * damp
    J2 = jv(2, x) * damp
    J4 = jv(4, x) * damp
    J_map = {"w": J0, "gt": J2, "xi_p": J0, "xi_m": J4}

    # Build flat index list of kept elements
    index_list: list[tuple[str, tuple[int, int], int]] = []
    meta_list: list[
        tuple[str, int, int, int, float]
    ] = []  # (fam, A, B, ith, area_deg2)
    for fam in ("w", "gt", "xi_p", "xi_m"):
        for pair in sorted(masks[fam].keys()):
            mask = masks[fam][pair]
            for it in np.where(mask)[0]:
                index_list.append((fam, pair, int(it)))
                if fam == "w":
                    meta_list.append(
                        (fam, pair[0], pair[1], int(it), sample.area_lens_deg2)
                    )
                elif fam == "gt":
                    meta_list.append(
                        (fam, pair[0], n_l + pair[1], int(it), sample.area_lens_deg2)
                    )
                else:
                    meta_list.append(
                        (
                            fam,
                            n_l + pair[0],
                            n_l + pair[1],
                            int(it),
                            sample.area_source_deg2,
                        )
                    )

    n_dat = len(index_list)
    cov = np.zeros((n_dat, n_dat), dtype=np.float64)

    # Precompute weights: ell * d_ell / (2 pi) for Bessel projection of C_ell^2
    # Cov(X(th1), Y(th2)) = 1/(2 pi * Omega_s) * int ell d_ell J_X(ell th1) J_Y(ell th2) [C_AC C_BD + C_AD C_BC]
    w_ell = ell_cov * d_ell / (2.0 * math.pi)

    # Group by unique (fam, A, B) blocks to vectorize over theta bins
    blocks: dict[tuple[str, int, int, float], list[tuple[int, int]]] = {}
    for idx, (fam, A, B, it, area) in enumerate(meta_list):
        blocks.setdefault((fam, A, B, area), []).append((idx, it))
    block_keys = list(blocks.keys())

    # Annulus solid angle for exact analytical shot/shape noise diagonal
    th_edges_rad = theta_edges * ARCMIN_TO_RAD
    d_omega_ann = math.pi * (th_edges_rad[1:] ** 2 - th_edges_rad[:-1] ** 2)

    for b1_i, k1 in enumerate(block_keys):
        fam1, A, B, area1 = k1
        entries1 = blocks[k1]
        idxs1 = np.array([e[0] for e in entries1])
        its1 = np.array([e[1] for e in entries1])
        K1 = J_map[fam1][its1]  # (n1, n_ell)

        for b2_i in range(b1_i, len(block_keys)):
            k2 = block_keys[b2_i]
            fam2, C, D, area2 = k2
            entries2 = blocks[k2]
            idxs2 = np.array([e[0] for e in entries2])
            its2 = np.array([e[1] for e in entries2])
            K2 = J_map[fam2][its2]  # (n2, n_ell)

            # Signal*Signal + Signal*Noise + Noise*Signal via Bessel integral
            # (Exclude pure Noise*Noise from Bessel sum and add exact analytical annulus noise below)
            S_term = (
                C_sig[A, C] * C_sig[B, D]
                + C_sig[A, D] * C_sig[B, C]
                + C_sig[A, C] * N_mat[B, D]
                + N_mat[A, C] * C_sig[B, D]
                + C_sig[A, D] * N_mat[B, C]
                + N_mat[A, D] * C_sig[B, C]
            )
            # Shear E+B factor of 2 for xi_p / xi_m shape noise mixed term:
            # C_tot already uses sigma_e^2/n_eff (per component), which matches 2*(sigma_e^2/2n) = sigma_e^2/n
            omega_eff = math.sqrt(area1 * area2) * (DEG_TO_RAD**2)
            # Factor 1 / (2 pi * omega_eff) * int ell d_ell ...
            sub = (K1 * (w_ell * S_term)[None, :]) @ K2.T / omega_eff

            # Exact analytical pure-noise diagonal (same family, same tracer pair, same theta bin)
            if fam1 == fam2 and ((A == C and B == D) or (A == D and B == C)):
                # Check if pure noise is nonzero
                n_ac_bd = (
                    N_mat[A, C, 0] * N_mat[B, D, 0] + N_mat[A, D, 0] * N_mat[B, C, 0]
                )
                if n_ac_bd > 0:
                    # Number of pairs in annulus: N_pairs = omega_eff * d_omega_ann / 2 (for auto) or * 1 (cross)
                    # Standard formula: Var_noise = (N_AC N_BD + N_AD N_BC) / (omega_eff * d_omega_ann)
                    # For shear xi_+/xi_-, factor of 2 for two ellipticity components cancels 1/2 in (e1e1+e2e2):
                    # Var(xi_+-) = 2 * sigma_e^4 / (n_eff^2 * omega_eff * d_omega_ann) for auto -> matches n_ac_bd!
                    # For gamma_t: Var_noise = sigma_e^2 / (n_l * n_s * omega_eff * d_omega_ann) -> matches n_ac_bd!
                    # For w(theta): Var_noise = 2 / (n_l^2 * omega_eff * d_omega_ann) for auto -> matches n_ac_bd!
                    for ii, it1 in enumerate(its1):
                        for jj, it2 in enumerate(its2):
                            if it1 == it2:
                                sub[ii, jj] += n_ac_bd / (omega_eff * d_omega_ann[it1])

            cov[np.ix_(idxs1, idxs2)] = sub
            if b1_i != b2_i:
                cov[np.ix_(idxs2, idxs1)] = sub.T

    if include_ssc:
        area_mean = 0.5 * (sample.area_lens_deg2 + sample.area_source_deg2)
        _, resp_ell = _compute_ssc_matrix_ell(sample, cosmo, ell_cov, area_mean)
        # Project resp_ell onto real-space theta bins: R(th, z) = int (ell d_ell / 2pi) J_X(ell th) resp(ell, z)
        R_flat = np.zeros((n_dat, resp_ell.shape[-1]), dtype=np.float64)
        for k1, entries1 in blocks.items():
            fam1, A, B, _ = k1
            idxs1 = np.array([e[0] for e in entries1])
            its1 = np.array([e[1] for e in entries1])
            K1 = J_map[fam1][its1] * w_ell[None, :]  # (n1, n_ell)
            R_flat[idxs1] = K1 @ resp_ell[A, B, :, :]  # (n1, n_z_ssc)
        cov += R_flat @ R_flat.T

    return cov, index_list


def flatten_data_vector(
    data_dict: dict[str, dict[tuple[int, int], np.ndarray]],
    index_list: list[tuple[str, tuple[int, int], int]],
    ell_eval: np.ndarray | None = None,
    ell_centers: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 1D data vector matching index_list (either real-space or harmonic-space)."""
    if ell_eval is not None and ell_centers is not None:
        # Harmonic space: interpolate each spectrum onto ell_centers first
        interp_cache: dict[tuple[str, tuple[int, int]], np.ndarray] = {}
        out = np.zeros(len(index_list), dtype=np.float64)
        log_eval = np.log(ell_eval)
        log_c = np.log(ell_centers)
        for idx, (fam, pair, ib) in enumerate(index_list):
            key = (fam, pair)
            if key not in interp_cache:
                interp_cache[key] = CubicSpline(log_eval, data_dict[fam][pair])(log_c)
            out[idx] = interp_cache[key][ib]
        return out

    out = np.zeros(len(index_list), dtype=np.float64)
    for idx, (fam, pair, ib) in enumerate(index_list):
        out[idx] = data_dict[fam][pair][ib]
    return out


def precompute_jacobian_spectra(
    sample: SurveySample,
    ell_eval: np.ndarray | None = None,
    l_limber_fid: int = 400,
    free_lcdm5: bool = False,
) -> dict[str, Any]:
    """Precompute fiducial exact C_ell and all central-difference Jacobian C_ell derivatives
    ONCE per lens sample so they can be projected onto arbitrary real/harmonic scale cuts.

    If free_lcdm5=True, also frees (h, n_s, omega_b) with unions_v2_lsx.yaml priors
    (flat h in [0.4, 0.91], n_s ~ N(0.9649, 0.042), ombh2 ~ N(0.02237, 0.00055)).
    """
    cosmo_fid = make_ccl_cosmology()
    pk_fid = build_baryon_pk2d(cosmo_fid, FIDUCIAL_COSMO["log10_T_AGN"])
    if ell_eval is None:
        ell_eval = build_ell_eval_grid(lmax=6000)

    cls_fid = compute_3x2pt_cls(
        sample,
        cosmo_fid,
        ell_eval,
        has_rsd=True,
        has_mag=True,
        l_limber=l_limber_fid,
        p_of_k_a=pk_fid,
        include_gg_cross=True,
    )

    def eval_cls(
        omega_m=FIDUCIAL_COSMO["omega_m"],
        S_8=FIDUCIAL_COSMO["S_8"],
        omega_b=FIDUCIAL_COSMO["omega_b"],
        h=FIDUCIAL_COSMO["h"],
        n_s=FIDUCIAL_COSMO["n_s"],
        A_IA=FIDUCIAL_COSMO["A_IA"],
        eta_IA=FIDUCIAL_COSMO["eta_IA"],
        log10_T_AGN=FIDUCIAL_COSMO["log10_T_AGN"],
        b1=None,
        dz_l=None,
        dz_s=None,
        m_s=None,
        alpha_mag=None,
    ) -> dict[str, dict[tuple[int, int], np.ndarray]]:
        c_loc = make_ccl_cosmology(
            omega_m=omega_m, S_8=S_8, omega_b=omega_b, h=h, n_s=n_s
        )
        pk_loc = build_baryon_pk2d(c_loc, log10_T_AGN)
        return compute_3x2pt_cls(
            sample,
            c_loc,
            ell_eval,
            has_rsd=False,
            has_mag=True,
            l_limber=0,
            b1=b1,
            alpha_mag=alpha_mag,
            dz_l=dz_l,
            dz_s=dz_s,
            m_s=m_s,
            A_IA=A_IA,
            eta_IA=eta_IA,
            p_of_k_a=pk_loc,
            include_gg_cross=True,
        )

    def diff_cls(
        cp: dict[str, dict[tuple[int, int], np.ndarray]],
        cm: dict[str, dict[tuple[int, int], np.ndarray]],
        dp: float,
    ) -> dict[str, dict[tuple[int, int], np.ndarray]]:
        return {
            fam: {
                pair: (cp[fam][pair] - cm[fam][pair]) / (2.0 * dp) for pair in cp[fam]
            }
            for fam in cp
        }

    param_names: list[str] = ["omega_m", "S_8", "A_IA", "eta_IA", "log10_T_AGN"]
    prior_sigmas: list[float] = [
        (0.55 - 0.15) / math.sqrt(12.0),
        (1.15 - 0.50) / math.sqrt(12.0),
        (4.0 - (-4.0)) / math.sqrt(12.0),
        (4.0 - (-4.0)) / math.sqrt(12.0),
        (8.3 - 7.3) / math.sqrt(12.0),
    ]
    dcls_base: list[dict[str, dict[tuple[int, int], np.ndarray]]] = []

    steps = {
        "omega_m": 0.005,
        "S_8": 0.005,
        "A_IA": 0.05,
        "eta_IA": 0.10,
        "log10_T_AGN": 0.05,
    }
    for pname in ["omega_m", "S_8", "A_IA", "eta_IA", "log10_T_AGN"]:
        dp = steps[pname]
        dcls_base.append(
            diff_cls(
                eval_cls(**{pname: FIDUCIAL_COSMO[pname] + dp}),
                eval_cls(**{pname: FIDUCIAL_COSMO[pname] - dp}),
                dp,
            )
        )

    if free_lcdm5:
        lcdm_extra = [
            ("h", 0.01, (0.91 - 0.40) / math.sqrt(12.0)),
            ("n_s", 0.01, 0.042),
            ("omega_b", 0.001, 0.00055 / (FIDUCIAL_COSMO["h"] ** 2)),
        ]
        for pname, dp, sig in lcdm_extra:
            param_names.append(pname)
            prior_sigmas.append(sig)
            dcls_base.append(
                diff_cls(
                    eval_cls(**{pname: FIDUCIAL_COSMO[pname] + dp}),
                    eval_cls(**{pname: FIDUCIAL_COSMO[pname] - dp}),
                    dp,
                )
            )

    for i in range(sample.n_l):
        param_names.append(f"b1_{i}")
        prior_sigmas.append((3.5 - 0.5) / math.sqrt(12.0))
        dp = 0.02
        bp, bm = sample.b1.copy(), sample.b1.copy()
        bp[i] += dp
        bm[i] -= dp
        dcls_base.append(diff_cls(eval_cls(b1=bp), eval_cls(b1=bm), dp))

    for i in range(sample.n_l):
        param_names.append(f"dz_l_{i}")
        prior_sigmas.append(float(sample.dz_l_sigma[i]))
        dp = 0.002
        zp, zm = np.zeros(sample.n_l), np.zeros(sample.n_l)
        zp[i] += dp
        zm[i] -= dp
        dcls_base.append(diff_cls(eval_cls(dz_l=zp), eval_cls(dz_l=zm), dp))

    for j in range(sample.n_s):
        param_names.append(f"dz_s_{j}")
        prior_sigmas.append(float(sample.dz_s_sigma[j]))
        dp = 0.003
        zp, zm = np.zeros(sample.n_s), np.zeros(sample.n_s)
        zp[j] += dp
        zm[j] -= dp
        dcls_base.append(diff_cls(eval_cls(dz_s=zp), eval_cls(dz_s=zm), dp))

    for j in range(sample.n_s):
        param_names.append(f"m_s_{j}")
        prior_sigmas.append(float(sample.m_s_sigma[j]))
        dp = 0.005
        mp, mm = np.zeros(sample.n_s), np.zeros(sample.n_s)
        mp[j] += dp
        mm[j] -= dp
        dcls_base.append(diff_cls(eval_cls(m_s=mp), eval_cls(m_s=mm), dp))

    dcls_alpha: list[dict[str, dict[tuple[int, int], np.ndarray]]] = []
    for i in range(sample.n_l):
        dp = 0.05
        ap, am = sample.alpha_mag.copy(), sample.alpha_mag.copy()
        ap[i] += dp
        am[i] -= dp
        dcls_alpha.append(diff_cls(eval_cls(alpha_mag=ap), eval_cls(alpha_mag=am), dp))

    return {
        "cosmo_fid": cosmo_fid,
        "pk_fid": pk_fid,
        "ell_eval": ell_eval,
        "cls_fid": cls_fid,
        "param_names": param_names,
        "prior_sigmas": prior_sigmas,
        "dcls_base": dcls_base,
        "dcls_alpha": dcls_alpha,
    }


def build_fisher_system(
    sample: SurveySample,
    space: str = "real",  # "real" or "harmonic"
    *,
    mode: str = "eft_1loop",
    include_gg_cross: bool = False,
    clean_gl_only: bool = False,
    include_ssc: bool = True,
    l_limber_fid: int = 400,
    lens_ell_min: float = 20.0,
    shear_ell_min: float = 300.0,
    shear_ell_max: float = 1600.0,
    theta_max_arcmin: float = 250.0,
    free_alpha_mag: bool = False,
    alpha_mag_prior_sigma: float | np.ndarray = 0.5,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build fiducial full-exact data vector, covariance, and full Fisher matrix + Jacobian."""
    if precomputed is None:
        precomputed = precompute_jacobian_spectra(sample, l_limber_fid=l_limber_fid)

    cosmo_fid = precomputed["cosmo_fid"]
    pk_fid = precomputed["pk_fid"]
    ell_eval = precomputed["ell_eval"]
    cls_fid = precomputed["cls_fid"]
    param_names = list(precomputed["param_names"])
    prior_sigmas = list(precomputed["prior_sigmas"])
    dcls_base = precomputed["dcls_base"]
    dcls_alpha = precomputed["dcls_alpha"]

    if space == "real":
        th_edges, th_centers = build_theta_bins()
        masks = get_scale_cut_masks_real(
            sample,
            cosmo_fid,
            th_centers,
            mode=mode,
            include_gg_cross=include_gg_cross,
            clean_gl_only=clean_gl_only,
            theta_max_arcmin=theta_max_arcmin,
        )
        cov, index_list = compute_real_covariance(
            sample,
            cosmo_fid,
            cls_fid,
            ell_eval,
            th_edges,
            th_centers,
            masks,
            include_ssc=include_ssc,
        )
        real_fid = cls_to_real_space(cosmo_fid, ell_eval, cls_fid, th_centers)
        dv_fid = flatten_data_vector(real_fid, index_list)
        grid_info = {"theta_edges": th_edges, "theta_centers": th_centers}

        def project_cls(
            cl_d: dict[str, dict[tuple[int, int], np.ndarray]],
        ) -> np.ndarray:
            rl = cls_to_real_space(cosmo_fid, ell_eval, cl_d, th_centers)
            return flatten_data_vector(rl, index_list)

    elif space == "harmonic":
        ell_edges, ell_centers, ell_widths = build_harmonic_bands()
        masks = get_scale_cut_masks_harmonic(
            sample,
            cosmo_fid,
            ell_centers,
            lens_ell_min=lens_ell_min,
            shear_ell_min=shear_ell_min,
            shear_ell_max=shear_ell_max,
            include_gg_cross=include_gg_cross,
            clean_gl_only=clean_gl_only,
        )
        cov, index_list = compute_harmonic_covariance(
            sample,
            cosmo_fid,
            cls_fid,
            ell_eval,
            ell_centers,
            ell_widths,
            masks,
            include_ssc=include_ssc,
        )
        dv_fid = flatten_data_vector(
            cls_fid, index_list, ell_eval=ell_eval, ell_centers=ell_centers
        )
        grid_info = {
            "ell_edges": ell_edges,
            "ell_centers": ell_centers,
            "ell_widths": ell_widths,
        }

        def project_cls(
            cl_d: dict[str, dict[tuple[int, int], np.ndarray]],
        ) -> np.ndarray:
            return flatten_data_vector(
                cl_d, index_list, ell_eval=ell_eval, ell_centers=ell_centers
            )

    else:
        raise ValueError(f"Unknown space: {space}")

    jac_base = np.column_stack([project_cls(dc) for dc in dcls_base])
    jac_alpha = np.column_stack([project_cls(dc) for dc in dcls_alpha])
    icov = np.linalg.inv(cov)

    if free_alpha_mag:
        jac = np.hstack([jac_base, jac_alpha])
        a_sig = (
            np.full(sample.n_l, float(alpha_mag_prior_sigma))
            if np.ndim(alpha_mag_prior_sigma) == 0
            else np.asarray(alpha_mag_prior_sigma, dtype=np.float64)
        )
        p_names = param_names + [f"alpha_mag_{i}" for i in range(sample.n_l)]
        p_sigs = np.array(prior_sigmas + a_sig.tolist(), dtype=np.float64)
    else:
        jac = jac_base
        p_names = param_names
        p_sigs = np.array(prior_sigmas, dtype=np.float64)

    prior_mat = np.diag(1.0 / (p_sigs**2))
    F = jac.T @ icov @ jac + prior_mat
    F_inv = np.linalg.inv(F)

    return {
        "sample": sample,
        "space": space,
        "cosmo_fid": cosmo_fid,
        "pk_fid": pk_fid,
        "ell_eval": ell_eval,
        "cls_fid": cls_fid,
        "dv_fid": dv_fid,
        "cov": cov,
        "icov": icov,
        "index_list": index_list,
        "masks": masks,
        "grid_info": grid_info,
        "param_names": p_names,
        "prior_sigmas": p_sigs,
        "jac": jac,
        "jac_base": jac_base,
        "jac_alpha": jac_alpha,
        "F": F,
        "F_inv": F_inv,
        "sigma_Om": float(math.sqrt(F_inv[0, 0])),
        "sigma_S8": float(math.sqrt(F_inv[1, 1])),
    }


def evaluate_model_bias(
    fisher_sys: dict[str, Any],
    dv_model: np.ndarray,
    dv_truth: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute raw chi^2, post-marginalization residual chi^2, and linearized parameter
    biases in (Omega_m, S_8) when fitting dv_truth with dv_model.
    """
    if dv_truth is None:
        dv_truth = fisher_sys["dv_fid"]
    delta_d = dv_truth - dv_model
    icov = fisher_sys["icov"]
    jac = fisher_sys["jac"]
    F_inv = fisher_sys["F_inv"]

    chi2_raw = float(delta_d @ icov @ delta_d)
    delta_theta = F_inv @ (jac.T @ (icov @ delta_d))
    resid = delta_d - jac @ delta_theta
    chi2_resid = float(resid @ icov @ resid)

    d_Om = float(delta_theta[0])
    d_S8 = float(delta_theta[1])
    sig_Om = fisher_sys["sigma_Om"]
    sig_S8 = fisher_sys["sigma_S8"]

    # 2D Mahalanobis distance in (Omega_m, S_8)
    cov_2d = F_inv[:2, :2]
    d_2d = np.array([d_Om, d_S8])
    shift_2d_sigma = float(math.sqrt(max(0.0, d_2d @ np.linalg.inv(cov_2d) @ d_2d)))

    # Breakdown of raw chi^2 by probe family (diagonal block projection)
    fam_chi2: dict[str, float] = {}
    idx_list = fisher_sys["index_list"]
    for fam in ("w", "gt", "gg", "gl"):
        sel = [i for i, x in enumerate(idx_list) if x[0] == fam]
        if sel:
            sub_d = delta_d[sel]
            sub_icov = np.linalg.inv(fisher_sys["cov"][np.ix_(sel, sel)])
            fam_chi2[f"chi2_{fam}"] = float(sub_d @ sub_icov @ sub_d)

    return {
        "chi2_raw": chi2_raw,
        "chi2_resid": chi2_resid,
        "d_Om": d_Om,
        "d_S8": d_S8,
        "d_Om_sigma": d_Om / sig_Om,
        "d_S8_sigma": d_S8 / sig_S8,
        "shift_2d_sigma": shift_2d_sigma,
        "sigma_Om": sig_Om,
        "sigma_S8": sig_S8,
        **fam_chi2,
    }


def derive_alpha_mag_prior_requirements(
    fisher_sys: dict[str, Any],
    target_S8_sigma: float = 0.15,
) -> dict[str, Any]:
    """Derive exact per-bin alpha_mag prior width requirements so magnification
    contributes < target_S8_sigma (default 0.15 sigma) to S_8.

    Computes:
      1. Exact linear bias response R_i = d(S_8)/d(alpha_mag_i) in sigma(S_8) per unit alpha_mag.
      2. Per-bin bias bound: sigma_alpha_i = target / |R_i| (if only bin i is shifted).
      3. Quadrature 5-bin bound: sigma_alpha_quad = target / sqrt(sum R_i^2) (independent bin errors).
      4. Coherent 5-bin bound: sigma_alpha_coh = target / sum |R_i| (worst-case correlated bias).
      5. Marginalization posterior-inflation sweep: exact sigma_prior(alpha_mag) where
         quadrature contribution sqrt(sigma_S8(free)^2 - sigma_S8(fixed)^2) = target * sigma_S8(fixed).
    """
    sample = fisher_sys["sample"]
    n_l = sample.n_l
    icov = fisher_sys["icov"]
    jac_base = fisher_sys["jac_base"]
    jac_alpha = fisher_sys["jac_alpha"]
    # Base Fisher (alpha_mag fixed)
    p_sigs_base = fisher_sys["prior_sigmas"][: jac_base.shape[1]]
    F_base = jac_base.T @ icov @ jac_base + np.diag(1.0 / (p_sigs_base**2))
    F_base_inv = np.linalg.inv(F_base)
    sig_S8_fixed = float(math.sqrt(F_base_inv[1, 1]))
    sig_Om_fixed = float(math.sqrt(F_base_inv[0, 0]))

    # Linear response matrix: d(theta_base) / d(alpha_mag_i) = F_base^-1 J_base^T C^-1 J_alpha
    resp_mat = F_base_inv @ (jac_base.T @ (icov @ jac_alpha))
    R_S8_abs = resp_mat[1, :]  # dS8 / d(alpha_i)
    R_Om_abs = resp_mat[0, :]  # dOm / d(alpha_i)
    R_S8_sig = R_S8_abs / sig_S8_fixed  # in sigma(S_8) per unit alpha_mag_i
    R_Om_sig = R_Om_abs / sig_Om_fixed

    # Bounds
    per_bin_bias_bound = target_S8_sigma / np.maximum(np.abs(R_S8_sig), 1e-12)
    quad_bound = float(target_S8_sigma / math.sqrt(np.sum(R_S8_sig**2)))
    coh_bound = float(target_S8_sigma / np.sum(np.abs(R_S8_sig)))

    # Marginalization sweep over uniform sigma_prior(alpha_mag)
    prior_grid = np.geomspace(0.01, 5.0, 60)
    jac_full = np.hstack([jac_base, jac_alpha])
    F_data_full = jac_full.T @ icov @ jac_full
    quad_contrib_S8 = []
    rel_infl_S8 = []
    for sp in prior_grid:
        p_full = np.concatenate([p_sigs_base, np.full(n_l, sp)])
        F_full = F_data_full + np.diag(1.0 / (p_full**2))
        F_full_inv = np.linalg.inv(F_full)
        sig_S8_free = float(math.sqrt(F_full_inv[1, 1]))
        qc = math.sqrt(max(0.0, sig_S8_free**2 - sig_S8_fixed**2)) / sig_S8_fixed
        quad_contrib_S8.append(qc)
        rel_infl_S8.append((sig_S8_free / sig_S8_fixed) - 1.0)

    quad_contrib_S8 = np.array(quad_contrib_S8)
    rel_infl_S8 = np.array(rel_infl_S8)
    if np.max(quad_contrib_S8) >= target_S8_sigma:
        marg_prior_bound = float(
            np.interp(target_S8_sigma, quad_contrib_S8, prior_grid)
        )
    else:
        marg_prior_bound = float("inf")

    # Also compute implied bias from current measured calibration errors
    meas_err = sample.alpha_mag_err
    meas_quad_S8_sig = float(math.sqrt(np.sum((R_S8_sig * meas_err) ** 2)))
    meas_coh_S8_sig = float(np.sum(np.abs(R_S8_sig) * meas_err))

    return {
        "target_S8_sigma": target_S8_sigma,
        "sigma_S8_fixed": sig_S8_fixed,
        "sigma_Om_fixed": sig_Om_fixed,
        "R_S8_per_alpha_sigma": R_S8_sig.tolist(),
        "R_Om_per_alpha_sigma": R_Om_sig.tolist(),
        "per_bin_alpha_bound_0p15sig": per_bin_bias_bound.tolist(),
        "per_bin_s_bound_0p15sig": (0.4 * per_bin_bias_bound).tolist(),
        "per_bin_cmag_bound_0p15sig": (2.0 * per_bin_bias_bound).tolist(),
        "quadrature_5bin_alpha_bound": quad_bound,
        "coherent_5bin_alpha_bound": coh_bound,
        "marginalized_uniform_alpha_prior_bound": marg_prior_bound,
        "measured_alpha_err": meas_err.tolist(),
        "measured_quad_S8_sigma": meas_quad_S8_sig,
        "measured_coh_S8_sigma": meas_coh_S8_sig,
        "sweep_prior_grid": prior_grid.tolist(),
        "sweep_quad_contrib_S8_sigma": quad_contrib_S8.tolist(),
        "sweep_rel_infl_S8": rel_infl_S8.tolist(),
    }
