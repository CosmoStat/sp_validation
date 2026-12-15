"""Differentiable UNIONS 3x2pt Small-Scale Shear-Ratio (SR) Likelihood Engine.

Implements a JAX-differentiable DES Y3/Y6-style small-scale shear-ratio likelihood
for UNIONS v2.0.0 4-bin (and 8-bin size-split) sources crossed with LSx v0.92 and/or
frostz DeepOpt lenses over physical scales R in [R_min, R_max] (default [2, 6] Mpc/h,
strictly disjoint from the fiducial UNIONS 3x2pt scale cut R >= 6 Mpc/h).

Physics included:
  - Exact Limber angular power spectra C_ell^{gG}, C_ell^{gI}, C_ell^{mG}, C_ell^{mI}
    plus lens-source clustering C_ell^{gs} for exact boost factors B_{ij}(theta) = 1 + w_{gs}(theta).
  - Exact bin-averaged Hankel transform J_2 / J_0 precomputed on a 30,000-point ell grid
    to eliminate high-ell Bessel aliasing while keeping JAX evaluation in microseconds.
  - Flexible IA models: NLA, NLA-z, Chebyshev A_1(z) (sign-crossing), per-bin A_1,
    two-population red/blue, and 1-loop TATT (b_TA, A_2 via FAST-PT templates from pyccl).
  - Measured UNIONS lens magnification alpha_mag (LSx & frostz) with per-bin priors.
  - Exact Gaussian small-scale gamma_t(theta) covariance (shape noise + lens shot noise +
    cosmic variance + cross-bin terms) propagated to shear ratios via exact JAX Jacobian,
    plus optional Monte Carlo ratio-bias verification.

Strictly synthetic / noiseless theory forecasts only (never touches real UNIONS shear).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pyccl as ccl
from scipy.optimize import minimize
from scipy.special import erf, jv

jax.config.update("jax_enable_x64", True)

FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2
C_LIGHT_KM_S = 299792.458
# Exact pyccl C1 * rho_crit constant: 5e-14 * 2.77536627e11 = 0.01387683135
C1_RHOCRIT_CCL = 5.0e-14 * 2.77536627e11
Z0_IA = 0.62
CHEB_Z_RANGE_DEFAULT = (0.10, 1.40)

# Fiducial cosmology matching Wave 1/2 UNIONS 3x2pt theory suite
FIDUCIAL_COSMO = {
    "S8": 0.811,
    "Omega_m": 0.315,
    "h": 0.67,
    "n_s": 0.96,
    "Omega_b": 0.049,
}

# UNIONS v2.0.0 source mean-z errors & correlation matrix (inputs/nz_mean_errors.json)
UNIONS_DZ_S_SIGMA = np.array([0.0100, 0.0061, 0.0106, 0.0118], dtype=np.float64)
UNIONS_DZ_S_CORR = np.array(
    [
        [1.0000, 0.5661, 0.3979, 0.3659],
        [0.5661, 1.0000, 0.4658, 0.2134],
        [0.3979, 0.4658, 1.0000, 0.7007],
        [0.3659, 0.2134, 0.7007, 1.0000],
    ],
    dtype=np.float64,
)
UNIONS_DZ_S_COV = np.outer(UNIONS_DZ_S_SIGMA, UNIONS_DZ_S_SIGMA) * UNIONS_DZ_S_CORR

# Measured UNIONS magnification alpha_mag (C_mag = 2*(alpha_mag - 1), s = 0.4*alpha_mag)
# from nonlimber_rsd_mag_lib.py (River 2 / River 3 Wave 2 calibrations)
LSX_ALPHA_MAG = np.array([0.7316, 0.7540, 0.9930, 1.4250, 1.9463], dtype=np.float64)
LSX_ALPHA_MAG_ERR = np.array([0.0203, 0.0109, 0.0086, 0.0099, 0.0132], dtype=np.float64)

FROSTZ_ALPHA_MAG = np.array([0.940, 1.086, 0.806, 1.113, 1.515], dtype=np.float64)
FROSTZ_ALPHA_MAG_ERR = np.array([0.070, 0.080, 0.090, 0.100, 0.120], dtype=np.float64)

# UNIONS v2.0.0 blue shear-weight fractions & size-split fractions at R_e = 4.6 kpc
UNIONS_F_BLUE = np.array([0.85, 0.79, 0.88, 0.90], dtype=np.float64)
UNIONS_F_RED = 1.0 - UNIONS_F_BLUE
UNIONS_F_SMALL_46 = np.array([0.85, 0.70, 0.53, 0.37], dtype=np.float64)
UNIONS_F_LARGE_46 = 1.0 - UNIONS_F_SMALL_46
A1_BLUE_SMALL_46 = np.array([1.31, 1.04, 0.86, 0.72], dtype=np.float64)
A1_BLUE_LARGE_46 = np.array([-0.31, -0.48, -0.67, -0.85], dtype=np.float64)

THEORY_DIR = Path(__file__).resolve().parent.parent
DATA_NZ_DIR = THEORY_DIR / "data" / "nz"


@dataclass
class BinSpec:
    """Single tomographic lens or source bin."""

    name: str
    z: np.ndarray
    nz: np.ndarray
    n_eff_arcmin2: float
    z_mean: float
    bias: float = 1.0
    alpha_mag: float = 1.0  # C_mag = 2*(alpha_mag - 1); s = 0.4*alpha_mag
    alpha_mag_err: float = 0.05
    sigma_e: float = 0.27
    dz_sigma: float = 0.01
    m_sigma: float = 0.01


@dataclass
class ShearRatioConfig:
    """Configuration for the UNIONS Shear-Ratio likelihood."""

    lens_kind: str = "lsx"  # "lsx" | "frostz" | "lsx+frostz"
    size_split: bool = False  # if True, 8 source bins (small/large at R_e=4.6 kpc)
    area_deg2: float = 4099.0
    r_min_mpch: float = 2.0  # small-scale lower bound [Mpc/h]
    r_max_mpch: float = 6.0  # strictly below 3x2pt R_min = 6 Mpc/h
    n_theta_bins: int = 8  # log-spaced angular bins per lens bin across [r_min, r_max]
    ref_source_idx: int = 3  # reference source bin S4 (highest SNR, minimal overlap)
    ratio_mode: str = "scale_avg_ratio"  # "scale_avg_ratio" | "per_theta_avg"
    apply_boost_to_theory: bool = False  # True -> predict raw gamma_t/B; False -> boost-corrected gamma_t
    include_boost_uncertainty: bool = True
    boost_rel_err: float = 0.15  # fractional uncertainty on (B - 1) if boost-corrected
    include_magnification: bool = True
    include_ia: bool = True
    source_bias_for_boost: float = 1.0
    n_ell_nodes: int = 160
    ell_min: float = 2.0
    ell_max: float = 30000.0
    ng_cov_inflation: float = 0.0  # optional small-scale 1-halo variance inflation factor
    min_ref_snr: float = 5.0  # drop lens bins where reference gamma_t SNR < threshold


def _normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.clip(np.asarray(nz, dtype=np.float64), 0.0, None)
    norm = np.trapezoid(nz, z)
    if norm <= 0.0:
        raise ValueError("n(z) has zero integral")
    return nz / norm


def _gaussian_bin_nz(
    z: np.ndarray, z_lo: float, z_hi: float, sigma_z0: float
) -> np.ndarray:
    sig = sigma_z0 * (1.0 + z)
    dndz = (z**2) * np.exp(-((z / 0.35) ** 1.5))
    window = 0.5 * (
        erf((z_hi - z) / (math.sqrt(2.0) * sig))
        - erf((z_lo - z) / (math.sqrt(2.0) * sig))
    )
    return _normalize_nz(z, dndz * np.clip(window, 0.0, None))


def load_unions_sources(size_split: bool = False) -> list[BinSpec]:
    """Load UNIONS v2.0.0 4-bin (or 8-bin size-split at R_e = 4.6 kpc) sources."""
    nz_path = DATA_NZ_DIR / "source_unions_v2_4bin.json"
    d = json.loads(nz_path.read_text())
    z = np.asarray(d["z"], dtype=np.float64)
    n_tot = float(d["n_eff_total_arcmin2"])
    base_bins: list[BinSpec] = []
    for i, b in enumerate(d["bins"]):
        nz = _normalize_nz(z, np.asarray(b["nz"], dtype=np.float64))
        zm = float(np.trapezoid(z * nz, z))
        base_bins.append(
            BinSpec(
                name=b["name"],
                z=z,
                nz=nz,
                n_eff_arcmin2=n_tot * float(b["frac"]),
                z_mean=zm,
                sigma_e=float(b["sigma_e"]),
                dz_sigma=float(UNIONS_DZ_S_SIGMA[i]),
                m_sigma=0.01,
            )
        )
    if not size_split:
        return base_bins

    # 8-bin size split at R_e = 4.6 kpc: [S1_small, S2_small, S3_small, S4_small, S1_large, ...]
    out: list[BinSpec] = []
    for tag, fracs in [("small", UNIONS_F_SMALL_46), ("large", UNIONS_F_LARGE_46)]:
        for i, b in enumerate(base_bins):
            out.append(
                BinSpec(
                    name=f"{b.name}_{tag}",
                    z=b.z.copy(),
                    nz=b.nz.copy(),
                    n_eff_arcmin2=b.n_eff_arcmin2 * float(fracs[i]),
                    z_mean=b.z_mean,
                    sigma_e=b.sigma_e,
                    dz_sigma=b.dz_sigma,
                    m_sigma=b.m_sigma,
                )
            )
    return out


def load_lenses(lens_kind: str = "lsx") -> list[BinSpec]:
    """Load LSx v0.92 5-bin, frostz DeepOpt 5-bin, or combined 7-bin lenses."""
    lsx_path = DATA_NZ_DIR / "lens_lsx_v092_5bin.json"
    d = json.loads(lsx_path.read_text())
    z = np.asarray(d["z"], dtype=np.float64)
    n_tot = float(d["n_eff_total_arcmin2"])
    lsx_bins: list[BinSpec] = []
    for i, b in enumerate(d["bins"]):
        nz = _normalize_nz(z, np.asarray(b["nz"], dtype=np.float64))
        zm = float(np.trapezoid(z * nz, z))
        lsx_bins.append(
            BinSpec(
                name=b["name"],
                z=z,
                nz=nz,
                n_eff_arcmin2=n_tot * float(b["frac"]),
                z_mean=zm,
                bias=float(b["bias"]),
                alpha_mag=float(LSX_ALPHA_MAG[i]),
                alpha_mag_err=float(LSX_ALPHA_MAG_ERR[i]),
                dz_sigma=float(b.get("dz_prior_sigma", 0.008)),
            )
        )

    if lens_kind == "lsx":
        return lsx_bins

    frostz_edges = [(0.15, 0.30), (0.30, 0.45), (0.45, 0.60), (0.60, 0.75), (0.75, 0.95)]
    frostz_neffs = [0.14, 0.20, 0.21, 0.16, 0.12]
    frostz_bins: list[BinSpec] = []
    for i, ((zlo, zhi), neff) in enumerate(zip(frostz_edges, frostz_neffs)):
        nz = _gaussian_bin_nz(z, zlo, zhi, sigma_z0=0.018)
        zm = float(np.trapezoid(z * nz, z))
        frostz_bins.append(
            BinSpec(
                name=f"frostz_{i + 1}",
                z=z,
                nz=nz,
                n_eff_arcmin2=neff,
                z_mean=zm,
                bias=1.2 + 0.6 * zm,
                alpha_mag=float(FROSTZ_ALPHA_MAG[i]),
                alpha_mag_err=float(FROSTZ_ALPHA_MAG_ERR[i]),
                dz_sigma=0.010,
            )
        )

    if lens_kind == "frostz":
        return frostz_bins

    if lens_kind == "lsx+frostz":
        # 5 LSx bins (z < 0.55) + 2 high-z frostz bins (0.55-0.75, 0.75-0.95)
        hi_specs = [
            ("frostz_hi1", 0.55, 0.75, 0.17, 1.65, float(FROSTZ_ALPHA_MAG[3]), float(FROSTZ_ALPHA_MAG_ERR[3])),
            ("frostz_hi2", 0.75, 0.95, 0.12, 1.80, float(FROSTZ_ALPHA_MAG[4]), float(FROSTZ_ALPHA_MAG_ERR[4])),
        ]
        combined = list(lsx_bins)
        for name, zlo, zhi, neff, b1, amag, amag_err in hi_specs:
            nz = _gaussian_bin_nz(z, zlo, zhi, sigma_z0=0.018)
            zm = float(np.trapezoid(z * nz, z))
            combined.append(
                BinSpec(
                    name=name,
                    z=z,
                    nz=nz,
                    n_eff_arcmin2=neff,
                    z_mean=zm,
                    bias=b1,
                    alpha_mag=amag,
                    alpha_mag_err=amag_err,
                    dz_sigma=0.010,
                )
            )
        return combined

    raise ValueError(f"Unknown lens_kind={lens_kind!r}")


def build_ccl_cosmo(
    S8: float = FIDUCIAL_COSMO["S8"],
    Omega_m: float = FIDUCIAL_COSMO["Omega_m"],
    h: float = FIDUCIAL_COSMO["h"],
    n_s: float = FIDUCIAL_COSMO["n_s"],
    Omega_b: float = FIDUCIAL_COSMO["Omega_b"],
    w0: float = -1.0,
    wa: float = 0.0,
) -> ccl.Cosmology:
    """Build pyccl Cosmology with exact sigma8 matching S8 = sigma8 * sqrt(Omega_m / 0.3)."""
    sigma8 = S8 / math.sqrt(Omega_m / 0.3)
    Omega_c = Omega_m - Omega_b
    return ccl.Cosmology(
        Omega_c=Omega_c,
        Omega_b=Omega_b,
        h=h,
        sigma8=sigma8,
        n_s=n_s,
        w0=w0,
        wa=wa,
        matter_power_spectrum="halofit",
        transfer_function="eisenstein_hu",
    )


def _bin_averaged_j0(ell: np.ndarray, th_lo: float, th_hi: float) -> np.ndarray:
    """Exact area-averaged J_0(ell * theta) over [th_lo, th_hi]."""
    area_fac = 2.0 / (th_hi**2 - th_lo**2)
    return area_fac * (th_hi * jv(1, ell * th_hi) - th_lo * jv(1, ell * th_lo)) / ell


def _bin_averaged_j2(ell: np.ndarray, th_lo: float, th_hi: float) -> np.ndarray:
    """Exact area-averaged J_2(ell * theta) over [th_lo, th_hi]."""
    area_fac = 2.0 / (th_hi**2 - th_lo**2)
    num = (
        (-2.0 * jv(0, ell * th_hi) - ell * th_hi * jv(1, ell * th_hi))
        - (-2.0 * jv(0, ell * th_lo) - ell * th_lo * jv(1, ell * th_lo))
    )
    return area_fac * num / (ell**2)


def precompute_hankel_quadrature_matrix(
    ell_nodes: np.ndarray,
    theta_edges_rad: np.ndarray,
    order: int = 2,
    n_fine: int = 25000,
) -> np.ndarray:
    """Precompute exact quadrature matrix M[a, n] such that xi(theta_a) = sum_n M[a, n] * C(ell_n).

    Uses piecewise-linear interpolation of C_ell in log(ell) integrated on a dense
    n_fine log-spaced ell grid against exact bin-averaged J_0 or J_2, eliminating
    high-ell Bessel aliasing while keeping JAX evaluation to a single matmul.
    """
    log_nodes = np.log(ell_nodes)
    log_fine = np.linspace(log_nodes[0], log_nodes[-1], n_fine)
    ell_fine = np.exp(log_fine)
    dlog_ell = log_fine[1] - log_fine[0]

    # Piecewise-linear hat basis weights on log_fine -> log_nodes
    idx_hi = np.clip(np.searchsorted(log_nodes, log_fine), 1, len(log_nodes) - 1)
    idx_lo = idx_hi - 1
    t = (log_fine - log_nodes[idx_lo]) / (log_nodes[idx_hi] - log_nodes[idx_lo])
    w_hi = t
    w_lo = 1.0 - t

    # Trapezoidal weights in log(ell)
    trap = np.full(n_fine, dlog_ell, dtype=np.float64)
    trap[0] *= 0.5
    trap[-1] *= 0.5
    measure = (ell_fine**2 / (2.0 * math.pi)) * trap

    n_th = len(theta_edges_rad) - 1
    n_nodes = len(ell_nodes)
    mat = np.zeros((n_th, n_nodes), dtype=np.float64)
    j_fn = _bin_averaged_j2 if order == 2 else _bin_averaged_j0
    for a in range(n_th):
        j_bar = j_fn(ell_fine, float(theta_edges_rad[a]), float(theta_edges_rad[a + 1]))
        integrand = measure * j_bar
        np.add.at(mat[a], idx_lo, integrand * w_lo)
        np.add.at(mat[a], idx_hi, integrand * w_hi)
    return mat


def precompute_cov_quadrature_tensor(
    ell_nodes: np.ndarray,
    theta_edges_a: np.ndarray,
    theta_edges_b: np.ndarray,
    n_fine: int = 12000,
) -> np.ndarray:
    """Precompute exact matrix K[a, b, n] for Gaussian gamma_t covariance:
    Cov(gamma_t(th_a), gamma_t(th_b)) = (1 / (4 pi f_sky)) * sum_n K[a, b, n] * S(ell_n)
    where S(ell) = C^{gg} C^{gamma gamma} + (C^{g gamma})^2.
    """
    log_nodes = np.log(ell_nodes)
    log_fine = np.linspace(log_nodes[0], log_nodes[-1], n_fine)
    ell_fine = np.exp(log_fine)
    dlog_ell = log_fine[1] - log_fine[0]

    idx_hi = np.clip(np.searchsorted(log_nodes, log_fine), 1, len(log_nodes) - 1)
    idx_lo = idx_hi - 1
    t = (log_fine - log_nodes[idx_lo]) / (log_nodes[idx_hi] - log_nodes[idx_lo])
    w_hi = t
    w_lo = 1.0 - t

    trap = np.full(n_fine, dlog_ell, dtype=np.float64)
    trap[0] *= 0.5
    trap[-1] *= 0.5
    measure = (ell_fine**2 / (2.0 * math.pi)) * trap

    n_a = len(theta_edges_a) - 1
    n_b = len(theta_edges_b) - 1
    n_nodes = len(ell_nodes)
    j_a = np.array(
        [_bin_averaged_j2(ell_fine, float(theta_edges_a[i]), float(theta_edges_a[i + 1])) for i in range(n_a)]
    )
    j_b = np.array(
        [_bin_averaged_j2(ell_fine, float(theta_edges_b[j]), float(theta_edges_b[j + 1])) for j in range(n_b)]
    )
    # Vectorized scatter via dense interpolation matrix B[n_fine, n_nodes] -> single BLAS matmul!
    # Since n_nodes ~ 160 and n_fine ~ 12000, (n_a*n_b, n_fine) @ (n_fine, n_nodes) is ~100x faster.
    basis = np.zeros((n_fine, n_nodes), dtype=np.float64)
    rows = np.arange(n_fine)
    basis[rows, idx_lo] += measure * w_lo
    basis[rows, idx_hi] += measure * w_hi
    prod = (j_a[:, None, :] * j_b[None, :, :]).reshape(n_a * n_b, n_fine)
    out = (prod @ basis).reshape(n_a, n_b, n_nodes)
    return out


def _cubic_interp_uniform_jax(
    x_eval: jnp.ndarray, x_grid: jnp.ndarray, y_grid: jnp.ndarray
) -> jnp.ndarray:
    """C^1-smooth Catmull-Rom cubic interpolation on a uniform grid x_grid.

    Smoothly decays to zero for x_eval < x_grid[0] or x_eval > x_grid[-1] so
    nonzero n(z) endpoints (e.g. UNIONS source bins at z=0) never jump under shifts.
    """
    dx = x_grid[1] - x_grid[0]
    u = (x_eval - x_grid[0]) / dx
    n = x_grid.shape[0]
    u_clamped = jnp.clip(u, 0.0, n - 1.0 - 1e-12)
    i = jnp.floor(u_clamped).astype(jnp.int32)
    t = u_clamped - i

    y_pad = jnp.pad(y_grid, (1, 1), mode="edge")
    y_m1 = y_pad[i]
    y_0 = y_pad[i + 1]
    y_1 = y_pad[i + 2]
    y_2 = y_pad[i + 3]

    m0 = 0.5 * (y_1 - y_m1)
    m1 = 0.5 * (y_2 - y_0)

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    val_in = h00 * y_0 + h10 * m0 + h01 * y_1 + h11 * m1

    # Smooth C^1 exponential tail outside [x_grid[0], x_grid[-1]] (no step discontinuity at u=0)
    slope_lo = 0.5 * (y_grid[1] - y_grid[0])
    scale_lo = jnp.maximum(y_grid[0], 1e-12)
    # Match value y_grid[0] and derivative slope_lo at u=0 for u < 0
    k_lo = jnp.maximum(slope_lo / scale_lo, 0.5)
    val_lo = y_grid[0] * jnp.exp(k_lo * jnp.minimum(u, 0.0))

    val_hi = y_grid[-1] * jnp.exp(-2.0 * jnp.maximum(u - (n - 1.0), 0.0))
    val = jnp.where(u < 0.0, val_lo, jnp.where(u > (n - 1.0), val_hi, val_in))
    return jnp.maximum(val, 0.0)


def _shift_and_stretch_nz_jax(
    z: jnp.ndarray, nz: jnp.ndarray, dz: jnp.ndarray, stretch: jnp.ndarray
) -> jnp.ndarray:
    """C^1-smooth differentiable shift+stretch of n(z): n'(z) = n((z - z_mean - dz)/s + z_mean)."""
    z_mean = jnp.trapezoid(z * nz, z) / jnp.maximum(jnp.trapezoid(nz, z), 1e-30)
    z_eval = (z - z_mean - dz) / stretch + z_mean
    nz_shifted = _cubic_interp_uniform_jax(z_eval, z, nz)
    norm = jnp.maximum(jnp.trapezoid(nz_shifted, z), 1e-30)
    return nz_shifted / norm


def _lensing_kernel_jax(
    z: jnp.ndarray,
    chi: jnp.ndarray,
    nz: jnp.ndarray,
    omega_m: float,
    h: float,
) -> jnp.ndarray:
    """Compute weak-lensing efficiency q_G(z) [Mpc^-1] via exact trapezoidal integral."""
    # q_G(z) = (3/2) Omega_m (H0/c)^2 (1+z) chi(z) int_z^zmax dz' n(z') (chi(z') - chi(z)) / chi(z')
    h0_over_c = (100.0 * h) / C_LIGHT_KM_S  # Mpc^-1
    pref = 1.5 * omega_m * (h0_over_c**2) * (1.0 + z) * chi
    # Exact upper-triangular cumulative integral using z-grid weights
    dz_grid = jnp.diff(z)
    # Use vectorized pairwise kernel M_lens[i, j] = max(0, (chi_j - chi_i)/chi_j) * trap_weight_j
    chi_safe = jnp.maximum(chi, 1e-6)
    ratio = jnp.clip(1.0 - chi[:, None] / chi_safe[None, :], 0.0, 1.0)
    # Trapezoidal weights along j
    w_trap = jnp.zeros_like(z)
    w_trap = w_trap.at[0].set(0.5 * dz_grid[0])
    w_trap = w_trap.at[-1].set(0.5 * dz_grid[-1])
    w_trap = w_trap.at[1:-1].set(0.5 * (dz_grid[:-1] + dz_grid[1:]))
    integral = jnp.einsum("ij,j->i", ratio, nz * w_trap)
    return pref * integral


def _eval_cheb_jax(
    z: jnp.ndarray, coeffs: jnp.ndarray, z_range: tuple[float, float] = CHEB_Z_RANGE_DEFAULT
) -> jnp.ndarray:
    """Differentiable Chebyshev polynomial sum_n c_n T_n(u(z))."""
    z_lo, z_hi = z_range
    u = jnp.clip(2.0 * (z - z_lo) / (z_hi - z_lo) - 1.0, -1.0, 1.0)
    n_c = coeffs.shape[0]
    out = coeffs[0] * jnp.ones_like(u)
    if n_c == 1:
        return out
    t_prev = jnp.ones_like(u)
    t_curr = u
    out = out + coeffs[1] * t_curr
    for k in range(2, n_c):
        t_next = 2.0 * u * t_curr - t_prev
        out = out + coeffs[k] * t_next
        t_prev, t_curr = t_curr, t_next
    return out


class ShearRatioLikelihood:
    """JAX-differentiable UNIONS Shear-Ratio likelihood with exact boost & magnification."""

    def __init__(
        self,
        config: ShearRatioConfig,
        lenses: list[BinSpec],
        sources: list[BinSpec],
        cosmo: ccl.Cosmology | None = None,
        fiducial_ia: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.lenses = lenses
        self.sources = sources
        self.n_lens = len(lenses)
        self.n_src = len(sources)
        self.cosmo = build_ccl_cosmo() if cosmo is None else cosmo
        self.f_sky = config.area_deg2 / FULL_SKY_DEG2

        # Common z grid from lenses/sources (skip z=0 singular chi=0 point by starting at z>=1e-4)
        z_raw = lenses[0].z
        self.z_grid = np.asarray(z_raw, dtype=np.float64)
        self.z_safe = np.maximum(self.z_grid, 1e-4)
        a_grid = 1.0 / (1.0 + self.z_safe)
        self.chi_grid = ccl.comoving_radial_distance(self.cosmo, a_grid)  # Mpc
        # dchi/dz = c / H(z) = (c/H0) / E(z) [Mpc]
        h0_over_c = (100.0 * self.cosmo["h"]) / C_LIGHT_KM_S
        ez = ccl.h_over_h0(self.cosmo, a_grid)
        self.dchi_dz = 1.0 / (h0_over_c * ez)
        self.dz_dchi = h0_over_c * ez
        self.growth_grid = ccl.growth_factor(self.cosmo, a_grid)

        # ell grid for Limber spectra
        self.ell_nodes = np.geomspace(config.ell_min, config.ell_max, config.n_ell_nodes)
        ell_p = self.ell_nodes + 0.5
        self.shear_pref = np.sqrt(
            (self.ell_nodes + 2.0)
            * (self.ell_nodes + 1.0)
            * self.ell_nodes
            * np.maximum(self.ell_nodes - 1.0, 0.0)
        ) / (ell_p**2)
        self.mag_pref = (self.ell_nodes * (self.ell_nodes + 1.0)) / (ell_p**2)

        # Precompute P_mm(k = (ell+0.5)/chi(z), z) on (n_ell, n_z) grid from pyccl
        self.pk_mm_grid = self._eval_pk_grid(self.cosmo, pk_obj=None)
        # Precompute 1-loop FAST-PT TATT templates P_{0|0E} and P_{0|E2} for exact TATT
        self.pk_tatt_00e, self.pk_tatt_0e2 = self._eval_tatt_templates(self.cosmo)

        # Precompute per-lens angular bins corresponding to R in [r_min_mpch, r_max_mpch]
        h = float(self.cosmo["h"])
        self.theta_edges_rad: list[np.ndarray] = []
        self.theta_centers_arcmin: list[np.ndarray] = []
        self.hankel_j2: list[np.ndarray] = []
        self.hankel_j0: list[np.ndarray] = []
        for lb in self.lenses:
            chi_l = float(ccl.comoving_radial_distance(self.cosmo, 1.0 / (1.0 + lb.z_mean)))
            th_min = (config.r_min_mpch / h) / chi_l
            th_max = (config.r_max_mpch / h) / chi_l
            edges = np.geomspace(th_min, th_max, config.n_theta_bins + 1)
            centers = np.sqrt(edges[:-1] * edges[1:]) * (180.0 * 60.0 / math.pi)
            self.theta_edges_rad.append(edges)
            self.theta_centers_arcmin.append(centers)
            self.hankel_j2.append(precompute_hankel_quadrature_matrix(self.ell_nodes, edges, order=2))
            self.hankel_j0.append(precompute_hankel_quadrature_matrix(self.ell_nodes, edges, order=0))

        # JAX static arrays
        self._z_j = jnp.asarray(self.z_grid)
        self._chi_j = jnp.asarray(self.chi_grid)
        self._dchi_dz_j = jnp.asarray(self.dchi_dz)
        self._dz_dchi_j = jnp.asarray(self.dz_dchi)
        self._growth_j = jnp.asarray(self.growth_grid)
        self._pk_mm_j = jnp.asarray(self.pk_mm_grid)
        self._pk_00e_j = jnp.asarray(self.pk_tatt_00e)
        self._pk_0e2_j = jnp.asarray(self.pk_tatt_0e2)
        self._shear_pref_j = jnp.asarray(self.shear_pref)
        self._mag_pref_j = jnp.asarray(self.mag_pref)
        self._nz_l_j = jnp.asarray([b.nz for b in self.lenses])
        self._nz_s_j = jnp.asarray([b.nz for b in self.sources])
        self._b_l_fid = jnp.asarray([b.bias for b in self.lenses])
        self._alpha_mag_fid = jnp.asarray([b.alpha_mag for b in self.lenses])
        self._hankel_j2_j = jnp.asarray(self.hankel_j2)  # (n_lens, n_theta, n_ell)
        self._hankel_j0_j = jnp.asarray(self.hankel_j0)  # (n_lens, n_theta, n_ell)

        # Trapezoidal integration weights on z_grid (exclude singular z=0 / chi=0 point from Limber)
        dz = np.diff(self.z_grid)
        w_z = np.zeros_like(self.z_grid)
        w_z[0] = 0.0 if self.z_grid[0] <= 0.0 else 0.5 * dz[0]
        w_z[-1] = 0.5 * dz[-1]
        w_z[1:-1] = 0.5 * (dz[:-1] + dz[1:])
        self._w_z_j = jnp.asarray(w_z)

        # Precompute fiducial gamma_t, boost, covariance, active pairs, and BLUE weights
        self.fiducial_ia = {"mode": "nla", "A1": 0.83, "eta1": 0.0} if fiducial_ia is None else fiducial_ia
        self.fid_params = self.default_params(ia_overrides=self.fiducial_ia)
        self._setup_pairs_and_covariance()

    def _eval_pk_grid(
        self, cosmo: ccl.Cosmology, pk_obj: ccl.Pk2D | None = None
    ) -> np.ndarray:
        """Evaluate P(k=(ell+0.5)/chi(z), z) on shape (n_ell, n_z)."""
        a_grid = 1.0 / (1.0 + self.z_safe)
        chi = ccl.comoving_radial_distance(cosmo, a_grid)
        ell_p = self.ell_nodes + 0.5
        pk = np.zeros((len(self.ell_nodes), len(self.z_grid)), dtype=np.float64)
        for iz, (a, ch) in enumerate(zip(a_grid, chi)):
            k = np.clip(ell_p / max(ch, 1e-3), 1e-4, 500.0)
            if pk_obj is None:
                pk[:, iz] = ccl.nonlin_matter_power(cosmo, k, a)
            else:
                pk[:, iz] = pk_obj(k, a, cosmo)
        return pk

    def _eval_tatt_templates(self, cosmo: ccl.Cosmology) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1-loop FAST-PT TATT templates P_{0|0E} and P_{0|E2} on (n_ell, n_z)."""
        ptc = ccl.nl_pt.EulerianPTCalculator(
            with_NC=False,
            with_IA=True,
            log10k_min=-4.0,
            log10k_max=2.5,
            nk_per_decade=20,
        )
        ptc.update_ingredients(cosmo)
        tr_m = ccl.nl_pt.PTMatterTracer()
        # Unit c_1delta (b_TA * A1) and unit c_2 (A2)
        tr_ia_d = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(self.z_grid, np.zeros_like(self.z_grid)), c2=(self.z_grid, np.zeros_like(self.z_grid)), cdelta=(self.z_grid, np.ones_like(self.z_grid)))
        tr_ia_2 = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(self.z_grid, np.zeros_like(self.z_grid)), c2=(self.z_grid, np.ones_like(self.z_grid)), cdelta=(self.z_grid, np.zeros_like(self.z_grid)))
        pk_00e = ptc.get_biased_pk2d(tr_m, tracer2=tr_ia_d)
        pk_0e2 = ptc.get_biased_pk2d(tr_m, tracer2=tr_ia_2)
        # Note: in CCL PTIntrinsicAlignmentTracer, cdelta multiplies -C1*rho_crit*Om/D(z) when converted via c1->c_1;
        # here we passed unit cdelta=1 and c2=1 directly, so we evaluate raw PT templates without extra sign.
        return self._eval_pk_grid(cosmo, pk_00e), self._eval_pk_grid(cosmo, pk_0e2)

    def default_params(self, ia_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return default fiducial parameter dictionary for JAX forward model."""
        p: dict[str, Any] = {
            "dz_s": jnp.zeros(self.n_src),
            "s_s": jnp.ones(self.n_src),
            "dz_l": jnp.zeros(self.n_lens),
            "s_l": jnp.ones(self.n_lens),
            "m_s": jnp.zeros(self.n_src),
            "b_l": self._b_l_fid,
            "alpha_mag": self._alpha_mag_fid,
            "b_s_boost": jnp.asarray(self.config.source_bias_for_boost),
            # IA parameters
            "ia_mode": "nla",  # "nla" | "cheb" | "perbin"
            "A1": jnp.asarray(0.83),
            "eta1": jnp.asarray(0.0),
            "A2": jnp.asarray(0.0),
            "eta2": jnp.asarray(0.0),
            "b_TA": jnp.asarray(0.0),
            "cheb_coeffs": jnp.asarray([0.83, 0.0, 0.0]),
            "A1_bins": jnp.full(self.n_src, 0.83),
            "A2_bins": jnp.zeros(self.n_src),
            "A1delta_bins": jnp.zeros(self.n_src),
        }
        if ia_overrides:
            for k, v in ia_overrides.items():
                if k == "mode":
                    p["ia_mode"] = v
                elif isinstance(v, str):
                    p[k] = v
                else:
                    p[k] = jnp.asarray(v, dtype=jnp.float64)
        return p

    def _compute_ia_profiles_jax(
        self, params: dict[str, Any]
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Return (c1(s, z), c1delta(s, z), c2(s, z)) in CCL units for each source bin."""
        omega_m = float(self.cosmo["Omega_m"])
        z = self._z_j
        # Standard NLA prefactor: -C1 * rho_crit * Omega_m / D(z)
        nla_fac = -C1_RHOCRIT_CCL * omega_m / self._growth_j  # (n_z,)
        z_ev1 = ((1.0 + z) / (1.0 + Z0_IA)) ** params["eta1"]
        z_ev2 = ((1.0 + z) / (1.0 + Z0_IA)) ** params["eta2"]

        mode = params.get("ia_mode", "nla")
        if mode == "nla":
            a1_z = params["A1"] * z_ev1  # (n_z,)
            c1 = jnp.broadcast_to(a1_z * nla_fac, (self.n_src, z.shape[0]))
            c1d = jnp.broadcast_to(params["b_TA"] * a1_z * nla_fac, (self.n_src, z.shape[0]))
            # CCL translate_IA_norm: c2 = +5 * A2 * C1 * rho_crit * Om / D^2 = -5 * A2 * nla_fac / D
            c2 = jnp.broadcast_to(-5.0 * params["A2"] * z_ev2 * nla_fac / self._growth_j, (self.n_src, z.shape[0]))
        elif mode == "cheb":
            a1_z = _eval_cheb_jax(z, params["cheb_coeffs"])
            c1 = jnp.broadcast_to(a1_z * nla_fac, (self.n_src, z.shape[0]))
            c1d = jnp.broadcast_to(params["b_TA"] * a1_z * nla_fac, (self.n_src, z.shape[0]))
            c2 = jnp.broadcast_to(-5.0 * params["A2"] * z_ev2 * nla_fac / self._growth_j, (self.n_src, z.shape[0]))
        elif mode == "perbin":
            c1 = params["A1_bins"][:, None] * nla_fac[None, :]
            c1d = params["A1delta_bins"][:, None] * nla_fac[None, :]
            c2 = -5.0 * params["A2_bins"][:, None] * (nla_fac / self._growth_j)[None, :]
        else:
            raise ValueError(f"Unknown ia_mode={mode!r}")
        return c1, c1d, c2

    def predict_cls_and_gammat_jax(
        self,
        params: dict[str, Any],
        pk_mm_override: jnp.ndarray | None = None,
    ) -> dict[str, jnp.ndarray]:
        """Differentiable forward model for C_ell^{g gamma}, gamma_t(theta), and boost B_{ij}(theta)."""
        omega_m = float(self.cosmo["Omega_m"])
        h = float(self.cosmo["h"])
        pk_mm = self._pk_mm_j if pk_mm_override is None else pk_mm_override

        # Shifted/stretched lens & source n(z)
        nz_l = jax.vmap(_shift_and_stretch_nz_jax, in_axes=(None, 0, 0, 0))(
            self._z_j, self._nz_l_j, params["dz_l"], params["s_l"]
        )  # (n_lens, n_z)
        nz_s = jax.vmap(_shift_and_stretch_nz_jax, in_axes=(None, 0, 0, 0))(
            self._z_j, self._nz_s_j, params["dz_s"], params["s_s"]
        )  # (n_src, n_z)

        # Kernels [Mpc^-1]
        w_g = params["b_l"][:, None] * nz_l * self._dz_dchi_j[None, :]  # (n_lens, n_z)
        q_s = jax.vmap(_lensing_kernel_jax, in_axes=(None, None, 0, None, None))(
            self._z_j, self._chi_j, nz_s, omega_m, h
        )  # (n_src, n_z)

        if self.config.include_magnification:
            q_l = jax.vmap(_lensing_kernel_jax, in_axes=(None, None, 0, None, None))(
                self._z_j, self._chi_j, nz_l, omega_m, h
            )
            c_mag = 2.0 * (params["alpha_mag"] - 1.0)
            w_m = c_mag[:, None] * q_l  # (n_lens, n_z)
        else:
            w_m = jnp.zeros_like(w_g)

        # Limber integration measure: int dz (dchi/dz) / chi^2
        limber_w = self._w_z_j * self._dchi_dz_j / (self._chi_j**2)  # (n_z,)

        # Total lensing tracer on source side: G (with shear_pref) + I (with shear_pref)
        # C_ell^{gG}(i, j, l) = shear_pref(l) * sum_z limber_w(z) * w_g(i, z) * q_s(j, z) * pk_mm(l, z)
        # C_ell^{mG}(i, j, l) = mag_pref(l) * shear_pref(l) * sum_z limber_w(z) * w_m(i, z) * q_s(j, z) * pk_mm(l, z)
        pk_weighted = pk_mm * limber_w[None, :]  # (n_ell, n_z)

        # Galaxy-lensing + Magnification-lensing
        cl_gG = jnp.einsum("iz,jz,lz->ijl", w_g, q_s, pk_weighted) * self._shear_pref_j[None, None, :]
        cl_mG = (
            jnp.einsum("iz,jz,lz->ijl", w_m, q_s, pk_weighted)
            * (self._mag_pref_j * self._shear_pref_j)[None, None, :]
        )

        if self.config.include_ia:
            c1, c1d, c2 = self._compute_ia_profiles_jax(params)
            w_i1 = c1 * nz_s * self._dz_dchi_j[None, :]
            cl_gI = jnp.einsum("iz,jz,lz->ijl", w_g, w_i1, pk_weighted) * self._shear_pref_j[None, None, :]
            cl_mI = (
                jnp.einsum("iz,jz,lz->ijl", w_m, w_i1, pk_weighted)
                * (self._mag_pref_j * self._shear_pref_j)[None, None, :]
            )
            # 1-loop TATT terms (density weighting b_TA and tidal torquing A_2)
            w_id = c1d * nz_s * self._dz_dchi_j[None, :]
            w_i2 = c2 * nz_s * self._dz_dchi_j[None, :]
            pk_00e_w = self._pk_00e_j * limber_w[None, :]
            pk_0e2_w = self._pk_0e2_j * limber_w[None, :]
            # In pyccl EulerianPTCalculator, P_{m, I_delta} and P_{m, I_2} carry the sign of c_delta, c_2
            cl_gI = cl_gI + (
                jnp.einsum("iz,jz,lz->ijl", w_g, w_id, pk_00e_w)
                + jnp.einsum("iz,jz,lz->ijl", w_g, w_i2, pk_0e2_w)
            ) * self._shear_pref_j[None, None, :]
            cl_mI = cl_mI + (
                jnp.einsum("iz,jz,lz->ijl", w_m, w_id, pk_00e_w)
                + jnp.einsum("iz,jz,lz->ijl", w_m, w_i2, pk_0e2_w)
            ) * (self._mag_pref_j * self._shear_pref_j)[None, None, :]
        else:
            cl_gI = jnp.zeros_like(cl_gG)
            cl_mI = jnp.zeros_like(cl_mG)

        cl_tot = cl_gG + cl_mG + cl_gI + cl_mI  # (n_lens, n_src, n_ell)
        # Multiplicative shear bias (1 + m_j)
        cl_tot = cl_tot * (1.0 + params["m_s"])[None, :, None]

        # Exact boost factor B_{ij}(theta) = 1 + w_{g_i s_j}(theta)
        w_s_clust = params["b_s_boost"] * nz_s * self._dz_dchi_j[None, :]
        cl_gs = jnp.einsum("iz,jz,lz->ijl", w_g, w_s_clust, pk_weighted)
        w_gs = jnp.einsum("ial,ijl->ija", self._hankel_j0_j, cl_gs)  # (n_lens, n_src, n_theta)
        boost = 1.0 + jnp.maximum(w_gs, 0.0)

        # Tangential shear gamma_t(i, j, theta)
        gamma_t_corr = jnp.einsum("ial,ijl->ija", self._hankel_j2_j, cl_tot)
        gamma_t_raw = gamma_t_corr / boost
        gamma_t = gamma_t_raw if self.config.apply_boost_to_theory else gamma_t_corr

        return {
            "cl_tot": cl_tot,
            "cl_gG": cl_gG,
            "cl_gI": cl_gI,
            "cl_mG": cl_mG,
            "cl_mI": cl_mI,
            "cl_gs": cl_gs,
            "boost": boost,
            "gamma_t": gamma_t,
            "gamma_t_corr": gamma_t_corr,
            "gamma_t_raw": gamma_t_raw,
        }

    def _compute_full_gammat_covariance(self) -> np.ndarray:
        """Compute full Gaussian (+ optional 1-halo floor) covariance for gamma_t(i, j, theta)."""
        omega_m = float(self.cosmo["Omega_m"])
        h = float(self.cosmo["h"])
        p = self.fid_params
        res = self.predict_cls_and_gammat_jax(p)
        cl_ggam = np.asarray(res["cl_tot"])  # (n_lens, n_src, n_ell)

        # Also need C_ell^{g_i g_{i'}} and C_ell^{gamma_j gamma_{j'}}
        nz_l = np.asarray(self._nz_l_j)
        nz_s = np.asarray(self._nz_s_j)
        w_g = np.asarray(p["b_l"])[:, None] * nz_l * self.dz_dchi[None, :]
        if self.config.include_magnification:
            q_l = np.array(
                [np.asarray(_lensing_kernel_jax(self._z_j, self._chi_j, self._nz_l_j[i], omega_m, h)) for i in range(self.n_lens)]
            )
            w_m = (2.0 * (np.asarray(p["alpha_mag"]) - 1.0))[:, None] * q_l
        else:
            w_m = np.zeros_like(w_g)

        q_s = np.array(
            [np.asarray(_lensing_kernel_jax(self._z_j, self._chi_j, self._nz_s_j[j], omega_m, h)) for j in range(self.n_src)]
        )
        c1, _, _ = self._compute_ia_profiles_jax(p)
        w_i = np.asarray(c1) * nz_s * self.dz_dchi[None, :] if self.config.include_ia else np.zeros_like(q_s)

        limber_w = np.asarray(self._w_z_j) * self.dchi_dz / (self.chi_grid**2)
        pk_w = self.pk_mm_grid * limber_w[None, :]

        # C_ell^{g_i g_{i'}} + shot noise
        cl_gg = np.einsum("iz,jz,lz->ijl", w_g, w_g, pk_w)
        if self.config.include_magnification:
            cl_gg += (
                np.einsum("iz,jz,lz->ijl", w_g, w_m, pk_w) * self.mag_pref[None, None, :]
                + np.einsum("iz,jz,lz->ijl", w_m, w_g, pk_w) * self.mag_pref[None, None, :]
                + np.einsum("iz,jz,lz->ijl", w_m, w_m, pk_w) * (self.mag_pref**2)[None, None, :]
            )
        for i, lb in enumerate(self.lenses):
            cl_gg[i, i, :] += 1.0 / (lb.n_eff_arcmin2 * ARCMIN2_PER_SR)

        # C_ell^{gamma_j gamma_{j'}} + shape noise
        w_gam = q_s + w_i
        cl_ss = np.einsum("iz,jz,lz->ijl", w_gam, w_gam, pk_w) * (self.shear_pref**2)[None, None, :]
        for j, sb in enumerate(self.sources):
            cl_ss[j, j, :] += (sb.sigma_e**2) / (sb.n_eff_arcmin2 * ARCMIN2_PER_SR)

        # Separate exact pure-noise diagonal N_g * N_gamma from ell-integrated terms
        # (integrating constant N_g*N_gamma up to ell_max=30000 truncates 5-15% of innermost-bin variance)
        nl_g = np.array([1.0 / (lb.n_eff_arcmin2 * ARCMIN2_PER_SR) for lb in self.lenses], dtype=np.float64)
        nl_s = np.array([(sb.sigma_e**2) / (sb.n_eff_arcmin2 * ARCMIN2_PER_SR) for sb in self.sources], dtype=np.float64)

        # Build full covariance over flattened index (i, j, theta_a)
        n_th = self.config.n_theta_bins
        n_tot = self.n_lens * self.n_src * n_th
        cov = np.zeros((n_tot, n_tot), dtype=np.float64)
        inv_omega = 1.0 / (4.0 * math.pi * self.f_sky)

        # Precompute K[a, b, n] for each lens pair (i, i')
        k_cache: dict[tuple[int, int], np.ndarray] = {}
        for i1 in range(self.n_lens):
            for i2 in range(i1, self.n_lens):
                k_mat = precompute_cov_quadrature_tensor(
                    self.ell_nodes, self.theta_edges_rad[i1], self.theta_edges_rad[i2]
                )
                k_cache[(i1, i2)] = k_mat
                if i1 != i2:
                    k_cache[(i2, i1)] = np.transpose(k_mat, (1, 0, 2))

        for i1 in range(self.n_lens):
            th_edges = self.theta_edges_rad[i1]
            annulus_area = math.pi * (th_edges[1:] ** 2 - th_edges[:-1] ** 2)
            for i2 in range(i1, self.n_lens):
                k_mat = k_cache[(i1, i2)]
                for j1 in range(self.n_src):
                    for j2 in range(self.n_src):
                        s_ell = cl_gg[i1, i2, :] * cl_ss[j1, j2, :] + cl_ggam[i1, j2, :] * cl_ggam[i2, j1, :]
                        if i1 == i2 and j1 == j2:
                            # Subtract constant N_g * N_gamma from numerical integral and add exact analytic diagonal
                            s_ell = s_ell - nl_g[i1] * nl_s[j1]
                        block = inv_omega * np.einsum("abn,n->ab", k_mat, s_ell)
                        if i1 == i2 and j1 == j2:
                            block = block + np.diag(inv_omega * nl_g[i1] * nl_s[j1] / annulus_area)
                        r0 = (i1 * self.n_src + j1) * n_th
                        c0 = (i2 * self.n_src + j2) * n_th
                        cov[r0 : r0 + n_th, c0 : c0 + n_th] = block
                        if i1 != i2:
                            cov[c0 : c0 + n_th, r0 : r0 + n_th] = block.T

        # Optional small-scale non-Gaussian / 1-halo variance inflation
        if self.config.ng_cov_inflation > 0.0:
            cov = cov * (1.0 + self.config.ng_cov_inflation)

        # Symmetrize numerically
        cov = 0.5 * (cov + cov.T)
        return cov

    def _setup_pairs_and_covariance(self) -> None:
        """Compute fiducial gamma_t covariance, active ratio pairs, BLUE weights, and ratio cov."""
        self.cov_gammat = self._compute_full_gammat_covariance()
        fid_res = self.predict_cls_and_gammat_jax(self.fid_params)
        self.fid_gammat = np.asarray(fid_res["gamma_t"])  # (n_lens, n_src, n_theta)
        self.fid_boost = np.asarray(fid_res["boost"])
        n_th = self.config.n_theta_bins

        # Determine active lens bins and ratio pairs (i, j, k_ref)
        # In standard 4-bin mode: k_ref = config.ref_source_idx (S4 = 3), j in {0, 1, 2}.
        # In 8-bin size-split mode (strictly non-redundant, at most 7 ratios per lens bin from 8 gamma_t):
        #   - 4 same-z size-split ratios (S_j_small / S_j_large, j = 0..3) where lensing geometry
        #     & common dz_j cancel to leading order, PLUS
        #   - 3 cross-z ratios on the large subsample (S_j_large / S4_large, j = 0..2).
        #   (Omit S_j_small / S4_small, which are algebraically redundant via
        #    r_{j,sm/lg} * r_{j,lg/4} = r_{j,sm/4} * r_{4,sm/lg} and would make cov_ratios ill-conditioned.)
        self.ratio_pairs: list[tuple[int, int, int, str]] = []
        self.ref_snr_per_lens: dict[str, float] = {}

        for i, lb in enumerate(self.lenses):
            k_ref = self.config.ref_source_idx
            r0 = (i * self.n_src + k_ref) * n_th
            gt_ref = self.fid_gammat[i, k_ref, :]
            cov_ref = self.cov_gammat[r0 : r0 + n_th, r0 : r0 + n_th]
            snr_ref = float(np.sqrt(gt_ref @ np.linalg.solve(cov_ref, gt_ref)))
            self.ref_snr_per_lens[lb.name] = snr_ref
            if snr_ref < self.config.min_ref_snr:
                continue

            if not self.config.size_split:
                for j in range(self.n_src):
                    if j == k_ref:
                        continue
                    self.ratio_pairs.append((i, j, k_ref, f"{lb.name}:{self.sources[j].name}/{self.sources[k_ref].name}"))
            else:
                # 8-bin size-split: indices 0..3 = small, 4..7 = large
                # 1) Same-z size-split ratios: small_j / large_j (j = 0..3) where gamma_t(large_j) has SNR > 3
                for j in range(4):
                    j_sm, j_lg = j, j + 4
                    r_lg = (i * self.n_src + j_lg) * n_th
                    gt_lg = self.fid_gammat[i, j_lg, :]
                    cov_lg = self.cov_gammat[r_lg : r_lg + n_th, r_lg : r_lg + n_th]
                    snr_lg = float(np.sqrt(gt_lg @ np.linalg.solve(cov_lg, gt_lg)))
                    if snr_lg >= self.config.min_ref_snr:
                        self.ratio_pairs.append(
                            (i, j_sm, j_lg, f"{lb.name}:{self.sources[j_sm].name}/{self.sources[j_lg].name}")
                        )
                # 2) Cross-z ratios on the large subsample against S4_large (3 independent ratios;
                #    small_j / S4_small are omitted because they are algebraically redundant with
                #    small_j / large_j and large_j / S4_large)
                for j in range(3):
                    self.ratio_pairs.append(
                        (i, j + 4, 7, f"{lb.name}:{self.sources[j + 4].name}/{self.sources[7].name}")
                    )

        self.n_ratios = len(self.ratio_pairs)
        self._pair_i = jnp.asarray([p[0] for p in self.ratio_pairs], dtype=jnp.int32)
        self._pair_j = jnp.asarray([p[1] for p in self.ratio_pairs], dtype=jnp.int32)
        self._pair_k = jnp.asarray([p[2] for p in self.ratio_pairs], dtype=jnp.int32)

        # Compute optimal per-pair angular weights w_theta[p, a] (shape: n_ratios, n_theta)
        weights = np.zeros((self.n_ratios, n_th), dtype=np.float64)
        for idx, (i, j, k, _) in enumerate(self.ratio_pairs):
            gt_j = self.fid_gammat[i, j, :]
            gt_k = self.fid_gammat[i, k, :]
            if self.config.ratio_mode == "scale_avg_ratio":
                # Optimal signal-to-noise weights for scale-averaged gamma_t (using ref bin inv-cov)
                rk = (i * self.n_src + k) * n_th
                cov_k = self.cov_gammat[rk : rk + n_th, rk : rk + n_th]
                w = np.linalg.solve(cov_k, gt_k)
                w = w / np.sum(w)
            else:
                # DES Y3 per-theta ratio BLUE weights
                rj = (i * self.n_src + j) * n_th
                rk = (i * self.n_src + k) * n_th
                c_jj = self.cov_gammat[rj : rj + n_th, rj : rj + n_th]
                c_kk = self.cov_gammat[rk : rk + n_th, rk : rk + n_th]
                c_jk = self.cov_gammat[rj : rj + n_th, rk : rk + n_th]
                # Cov(r_a, r_b) = (1/(gt_k_a gt_k_b)) [c_jj - r_a c_kj - r_b c_jk + r_a r_b c_kk]
                r_th = gt_j / gt_k
                inv_k = 1.0 / gt_k
                cov_r_th = (
                    c_jj
                    - r_th[:, None] * c_jk.T
                    - r_th[None, :] * c_jk
                    + np.outer(r_th, r_th) * c_kk
                ) * np.outer(inv_k, inv_k)
                w = np.linalg.solve(cov_r_th, np.ones(n_th))
                w = w / np.sum(w)
            weights[idx] = w
        self.theta_weights = weights
        self._theta_weights_j = jnp.asarray(weights)

        # Propagate full gamma_t covariance to ratio vector via exact JAX Jacobian!
        def _ratios_from_gammat_flat(gt_flat: jnp.ndarray) -> jnp.ndarray:
            gt = gt_flat.reshape((self.n_lens, self.n_src, n_th))
            return self._gammat_to_ratios_jax(gt)

        jac_r_gt = np.asarray(jax.jacfwd(_ratios_from_gammat_flat)(jnp.asarray(self.fid_gammat.ravel())))
        cov_r = jac_r_gt @ self.cov_gammat @ jac_r_gt.T

        # Optional boost-factor calibration systematic covariance:
        # If boost-corrected gamma_t = B_ij * gamma_t_raw, an error delta B_ij = boost_rel_err * (B_ij - 1)
        # induces delta r / r ~ delta B_ij / B_ij - delta B_ik / B_ik.
        if self.config.include_boost_uncertainty and (not self.config.apply_boost_to_theory):
            fid_r = np.asarray(self._gammat_to_ratios_jax(jnp.asarray(self.fid_gammat)))
            # Build systematic Jacobian wrt independent (i, j) boost excess (B_ij - 1)
            n_ij = self.n_lens * self.n_src
            j_boost = np.zeros((self.n_ratios, n_ij), dtype=np.float64)
            for idx, (i, j, k, _) in enumerate(self.ratio_pairs):
                w = self.theta_weights[idx]
                # Weighted average fractional boost excess (B - 1)/B
                fb_j = float(np.sum(w * (self.fid_boost[i, j, :] - 1.0) / self.fid_boost[i, j, :]))
                fb_k = float(np.sum(w * (self.fid_boost[i, k, :] - 1.0) / self.fid_boost[i, k, :]))
                j_boost[idx, i * self.n_src + j] += fid_r[idx] * fb_j * self.config.boost_rel_err
                j_boost[idx, i * self.n_src + k] -= fid_r[idx] * fb_k * self.config.boost_rel_err
            cov_r = cov_r + j_boost @ j_boost.T

        self.cov_ratios = 0.5 * (cov_r + cov_r.T)
        self.icov_ratios = np.linalg.inv(self.cov_ratios)
        self._icov_ratios_j = jnp.asarray(self.icov_ratios)
        self.fid_ratios = np.asarray(self._gammat_to_ratios_jax(jnp.asarray(self.fid_gammat)))

    def _gammat_to_ratios_jax(self, gamma_t: jnp.ndarray) -> jnp.ndarray:
        """Convert gamma_t(n_lens, n_src, n_theta) to ratio vector (n_ratios,)."""
        gt_j = gamma_t[self._pair_i, self._pair_j, :]  # (n_ratios, n_theta)
        gt_k = gamma_t[self._pair_i, self._pair_k, :]  # (n_ratios, n_theta)
        if self.config.ratio_mode == "scale_avg_ratio":
            num = jnp.sum(self._theta_weights_j * gt_j, axis=1)
            den = jnp.sum(self._theta_weights_j * gt_k, axis=1)
            return num / den
        return jnp.sum(self._theta_weights_j * (gt_j / gt_k), axis=1)

    def predict_ratios_jax(
        self,
        params: dict[str, Any],
        pk_mm_override: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Differentiable forward model from parameter dict to shear-ratio vector."""
        res = self.predict_cls_and_gammat_jax(params, pk_mm_override=pk_mm_override)
        return self._gammat_to_ratios_jax(res["gamma_t"])

    def chi2_jax(
        self,
        params: dict[str, Any],
        data_ratios: jnp.ndarray,
    ) -> jnp.ndarray:
        """Exact Gaussian chi^2 = (d - m)^T C^{-1} (d - m), fully JAX-differentiable."""
        pred = self.predict_ratios_jax(params)
        diff = data_ratios - pred
        return diff @ (self._icov_ratios_j @ diff)

    def log_likelihood_jax(
        self,
        params: dict[str, Any],
        data_ratios: jnp.ndarray,
    ) -> jnp.ndarray:
        """Differentiable Gaussian log-likelihood -0.5 * chi^2."""
        return -0.5 * self.chi2_jax(params, data_ratios)

    def build_parameterized_model(
        self,
        ia_model: str = "nla",
        free_dz_s: bool = True,
        free_dz_l: bool = True,
        free_m_s: bool = True,
        free_alpha_mag: bool = False,
        free_b_s_boost: bool = False,
        use_unions_dz_prior: bool = True,
        ia_prior_sigma: float = 5.0,
        diff_dz_size_sigma: float = 0.0,
    ) -> dict[str, Any]:
        """Build a flat-vector differentiable wrapper (param_names, fiducial, prior_prec, unpack_fn).

        Returns a dict with:
          - param_names: list[str]
          - fiducial: np.ndarray
          - prior_prec: np.ndarray
          - predict_fn: JIT-compiled callable theta -> ratios
          - jac_fn: JIT-compiled exact JAX Jacobian callable theta -> dr/dtheta
        """
        names: list[str] = []
        fid_vals: list[float] = []
        # Track slices for unpacking
        slices: dict[str, slice] = {}
        idx = 0

        def _add_block(key: str, block_names: list[str], vals: list[float]) -> None:
            nonlocal idx
            slices[key] = slice(idx, idx + len(block_names))
            names.extend(block_names)
            fid_vals.extend(vals)
            idx += len(block_names)

        # In size-split mode, small & large subsamples of bin j share dz_s[j], plus optional diff_dz_size
        n_dz_s = 4 if self.config.size_split else self.n_src
        if free_dz_s:
            _add_block("dz_s", [f"dz_s{j + 1}" for j in range(n_dz_s)], [0.0] * n_dz_s)
        if self.config.size_split and diff_dz_size_sigma > 0.0:
            _add_block("dz_diff_size", [f"dz_diff_b{j + 1}" for j in range(4)], [0.0] * 4)
        if free_dz_l:
            _add_block("dz_l", [f"dz_l{i + 1}" for i in range(self.n_lens)], [0.0] * self.n_lens)
        if free_m_s:
            _add_block("m_s", [f"m_s{j + 1}" for j in range(self.n_src)], [0.0] * self.n_src)
        if free_alpha_mag:
            _add_block(
                "alpha_mag",
                [f"alpha_mag_l{i + 1}" for i in range(self.n_lens)],
                [float(b.alpha_mag) for b in self.lenses],
            )
        if free_b_s_boost:
            _add_block("b_s_boost", ["b_s_boost"], [float(self.config.source_bias_for_boost)])

        # IA blocks
        if ia_model == "fixed":
            pass
        elif ia_model == "nla":
            _add_block("A1", ["A1"], [float(self.fid_params["A1"])])
        elif ia_model == "nla_z":
            _add_block("A1_eta1", ["A1", "eta1"], [float(self.fid_params["A1"]), 0.0])
        elif ia_model == "cheb_1":
            _add_block("cheb_1", ["c0", "c1"], [float(self.fid_params["A1"]), 0.0])
        elif ia_model == "cheb_2":
            _add_block("cheb_2", ["c0", "c1", "c2"], [float(self.fid_params["A1"]), 0.0, 0.0])
        elif ia_model == "perbin":
            _add_block("A1_bins", [f"A1_b{j + 1}" for j in range(self.n_src)], [float(self.fid_params["A1"])] * self.n_src)
        elif ia_model == "tatt":
            _add_block(
                "tatt",
                ["A1", "eta1", "A2", "eta2", "b_TA"],
                [float(self.fid_params["A1"]), 0.0, 0.0, 0.0, 0.0],
            )
        elif ia_model == "size_split_delta":
            # 4 base A1_large + 4 Delta_A1 = A1_small - A1_large
            if not self.config.size_split:
                raise ValueError("size_split_delta requires config.size_split=True")
            _add_block("A1_large", [f"A1_large_b{j + 1}" for j in range(4)], [0.5] * 4)
            _add_block("dA1_size", [f"dA1_size_b{j + 1}" for j in range(4)], [0.0] * 4)
        else:
            raise ValueError(f"Unknown ia_model={ia_model!r}")

        n_p = len(names)
        fid = np.asarray(fid_vals, dtype=np.float64)
        prior_prec = np.zeros((n_p, n_p), dtype=np.float64)

        if free_dz_s:
            sl = slices["dz_s"]
            if use_unions_dz_prior and n_dz_s == 4:
                prior_prec[sl, sl] = np.linalg.inv(UNIONS_DZ_S_COV)
            else:
                # Weak uninformative prior (sigma = 0.20) for SR-alone tests
                prior_prec[sl, sl] = np.eye(n_dz_s) / (0.20**2)
        if "dz_diff_size" in slices:
            sl = slices["dz_diff_size"]
            prior_prec[sl, sl] = np.eye(4) / (diff_dz_size_sigma**2)
        if free_dz_l:
            sl = slices["dz_l"]
            sig_l = np.array([b.dz_sigma for b in self.lenses], dtype=np.float64)
            prior_prec[sl, sl] = np.diag(1.0 / (sig_l**2))
        if free_m_s:
            sl = slices["m_s"]
            sig_m = np.array([b.m_sigma for b in self.sources], dtype=np.float64)
            prior_prec[sl, sl] = np.diag(1.0 / (sig_m**2))
        if free_alpha_mag:
            sl = slices["alpha_mag"]
            sig_a = np.array([b.alpha_mag_err for b in self.lenses], dtype=np.float64)
            prior_prec[sl, sl] = np.diag(1.0 / (sig_a**2))
        if free_b_s_boost:
            sl = slices["b_s_boost"]
            prior_prec[sl, sl] = 1.0 / (0.5**2)

        for ia_key in ("A1", "A1_eta1", "cheb_1", "cheb_2", "A1_bins", "tatt", "A1_large", "dA1_size"):
            if ia_key in slices:
                sl = slices[ia_key]
                dim = sl.stop - sl.start
                prior_prec[sl, sl] = np.eye(dim) / (ia_prior_sigma**2)

        base_p = dict(self.fid_params)

        def _unpack(theta: jnp.ndarray) -> dict[str, Any]:
            p = dict(base_p)
            if free_dz_s:
                dz_val = theta[slices["dz_s"]]
                if self.config.size_split:
                    if "dz_diff_size" in slices:
                        dd = theta[slices["dz_diff_size"]]
                        p["dz_s"] = jnp.concatenate([dz_val + 0.5 * dd, dz_val - 0.5 * dd])
                    else:
                        p["dz_s"] = jnp.concatenate([dz_val, dz_val])
                else:
                    p["dz_s"] = dz_val
            if free_dz_l:
                p["dz_l"] = theta[slices["dz_l"]]
            if free_m_s:
                p["m_s"] = theta[slices["m_s"]]
            if free_alpha_mag:
                p["alpha_mag"] = theta[slices["alpha_mag"]]
            if free_b_s_boost:
                p["b_s_boost"] = theta[slices["b_s_boost"]][0]

            if ia_model == "nla":
                p["ia_mode"] = "nla"
                p["A1"] = theta[slices["A1"]][0]
            elif ia_model == "nla_z":
                p["ia_mode"] = "nla"
                p["A1"] = theta[slices["A1_eta1"]][0]
                p["eta1"] = theta[slices["A1_eta1"]][1]
            elif ia_model == "cheb_1":
                p["ia_mode"] = "cheb"
                p["cheb_coeffs"] = theta[slices["cheb_1"]]
            elif ia_model == "cheb_2":
                p["ia_mode"] = "cheb"
                p["cheb_coeffs"] = theta[slices["cheb_2"]]
            elif ia_model == "perbin":
                p["ia_mode"] = "perbin"
                p["A1_bins"] = theta[slices["A1_bins"]]
            elif ia_model == "tatt":
                p["ia_mode"] = "nla"
                v = theta[slices["tatt"]]
                p["A1"], p["eta1"], p["A2"], p["eta2"], p["b_TA"] = v[0], v[1], v[2], v[3], v[4]
            elif ia_model == "size_split_delta":
                p["ia_mode"] = "perbin"
                a_lg = theta[slices["A1_large"]]
                da = theta[slices["dA1_size"]]
                p["A1_bins"] = jnp.concatenate([a_lg + da, a_lg])
            return p

        predict_fn = jax.jit(lambda th: self.predict_ratios_jax(_unpack(th)))
        jac_fn = jax.jit(jax.jacfwd(lambda th: self.predict_ratios_jax(_unpack(th))))

        return {
            "param_names": names,
            "fiducial": fid,
            "prior_prec": prior_prec,
            "slices": slices,
            "unpack": _unpack,
            "predict_fn": predict_fn,
            "jac_fn": jac_fn,
        }

    def compute_fisher(self, model: dict[str, Any]) -> dict[str, Any]:
        """Exact JAX-autodiff Fisher matrix and marginalized parameter uncertainties."""
        fid_j = jnp.asarray(model["fiducial"])
        r0 = np.asarray(model["predict_fn"](fid_j))
        jac = np.asarray(model["jac_fn"](fid_j))
        fisher_data = jac.T @ self.icov_ratios @ jac
        fisher_tot = fisher_data + model["prior_prec"]
        # Stable scaled inversion
        diag_s = np.sqrt(np.maximum(np.diag(fisher_tot), 1e-30))
        f_scaled = fisher_tot / np.outer(diag_s, diag_s)
        param_cov = np.linalg.inv(f_scaled) / np.outer(diag_s, diag_s)
        sigmas = np.sqrt(np.maximum(np.diag(param_cov), 0.0))
        return {
            "r0": r0,
            "jac": jac,
            "fisher_data": fisher_data,
            "fisher_tot": fisher_tot,
            "param_cov": param_cov,
            "sigmas": dict(zip(model["param_names"], sigmas.tolist())),
        }

    def fit_map(
        self,
        model: dict[str, Any],
        data_ratios: np.ndarray,
        theta_init: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Exact nonlinear MAP fit using JAX value_and_grad with L-BFGS-B."""
        d_j = jnp.asarray(data_ratios)
        fid_j = jnp.asarray(model["fiducial"])
        p_prec_j = jnp.asarray(model["prior_prec"])
        predict_fn = model["predict_fn"]

        @jax.jit
        def _neg2logpost(th: jnp.ndarray) -> jnp.ndarray:
            diff = d_j - predict_fn(th)
            chi2_data = diff @ (self._icov_ratios_j @ diff)
            dth = th - fid_j
            chi2_prior = dth @ (p_prec_j @ dth)
            return chi2_data + chi2_prior

        val_and_grad = jax.jit(jax.value_and_grad(_neg2logpost))

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = val_and_grad(jnp.asarray(x))
            return float(val), np.asarray(grad, dtype=np.float64)

        # Physical bounds to prevent unconstrained line searches from jumping across ratio poles
        bounds = []
        for nm in model["param_names"]:
            if nm.startswith("dz_"):
                bounds.append((-0.20, 0.20))
            elif nm.startswith("m_s"):
                bounds.append((-0.15, 0.15))
            elif nm.startswith("alpha_mag"):
                bounds.append((-2.0, 5.0))
            elif nm == "b_s_boost":
                bounds.append((0.1, 4.0))
            else:
                bounds.append((-10.0, 10.0))

        x0 = model["fiducial"].copy() if theta_init is None else np.asarray(theta_init, dtype=np.float64)
        res = minimize(_obj, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 400})
        theta_map = res.x
        pred_map = np.asarray(predict_fn(jnp.asarray(theta_map)))
        diff_map = data_ratios - pred_map
        chi2_data = float(diff_map @ (self.icov_ratios @ diff_map))
        dth = theta_map - model["fiducial"]
        chi2_prior = float(dth @ (model["prior_prec"] @ dth))
        return {
            "success": bool(res.success or np.linalg.norm(res.jac) < 1e-4),
            "theta_map": theta_map,
            "delta_theta": dth,
            "params_map": dict(zip(model["param_names"], theta_map.tolist())),
            "delta_params": dict(zip(model["param_names"], dth.tolist())),
            "chi2_data": chi2_data,
            "chi2_prior": chi2_prior,
            "chi2_tot": chi2_data + chi2_prior,
            "grad_norm": float(np.linalg.norm(res.jac)),
        }

    def mc_ratio_bias_check(
        self, n_mc: int = 20000, seed: int = 42
    ) -> dict[str, Any]:
        """Monte Carlo check of ratio bias (<X/Y> - <X>/<Y>) / sigma_r on noisy gamma_t draws."""
        rng = np.random.default_rng(seed)
        chol = np.linalg.cholesky(self.cov_gammat + 1e-30 * np.eye(self.cov_gammat.shape[0]))
        draws = self.fid_gammat.ravel()[None, :] + rng.standard_normal((n_mc, chol.shape[0])) @ chol.T
        n_th = self.config.n_theta_bins
        draws_3d = draws.reshape((n_mc, self.n_lens, self.n_src, n_th))

        pi = np.asarray(self._pair_i)
        pj = np.asarray(self._pair_j)
        pk = np.asarray(self._pair_k)
        gt_j = draws_3d[:, pi, pj, :]  # (n_mc, n_ratios, n_theta)
        gt_k = draws_3d[:, pi, pk, :]
        w = self.theta_weights[None, :, :]

        if self.config.ratio_mode == "scale_avg_ratio":
            r_mc = np.sum(w * gt_j, axis=2) / np.sum(w * gt_k, axis=2)
        else:
            r_mc = np.sum(w * (gt_j / gt_k), axis=2)

        r_mean = np.mean(r_mc, axis=0)
        r_std = np.std(r_mc, axis=0)
        sig_analytic = np.sqrt(np.diag(self.cov_ratios))
        bias_sigma = (r_mean - self.fid_ratios) / sig_analytic
        return {
            "max_abs_bias_sigma": float(np.max(np.abs(bias_sigma))),
            "rms_bias_sigma": float(np.sqrt(np.mean(bias_sigma**2))),
            "max_std_ratio_mc_over_analytic": float(np.max(r_std / sig_analytic)),
            "min_std_ratio_mc_over_analytic": float(np.min(r_std / sig_analytic)),
            "per_pair_bias_sigma": {
                self.ratio_pairs[m][3]: float(bias_sigma[m]) for m in range(self.n_ratios)
            },
        }


def build_sr_likelihood(
    lens_kind: str = "lsx",
    size_split: bool = False,
    r_min_mpch: float = 2.0,
    r_max_mpch: float = 6.0,
    **kwargs: Any,
) -> ShearRatioLikelihood:
    """Convenience constructor for a standard UNIONS Shear-Ratio likelihood."""
    cfg = ShearRatioConfig(
        lens_kind=lens_kind,
        size_split=size_split,
        r_min_mpch=r_min_mpch,
        r_max_mpch=r_max_mpch,
        **kwargs,
    )
    lenses = load_lenses(lens_kind)
    sources = load_unions_sources(size_split=size_split)
    return ShearRatioLikelihood(cfg, lenses=lenses, sources=sources)
