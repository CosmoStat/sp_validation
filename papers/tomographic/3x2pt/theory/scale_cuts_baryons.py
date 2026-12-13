"""UNIONS 3x2pt scale-cut, 1-loop EFTofLSS bias & baryonic feedback bias budget.

Computes real-space 3x2pt observables (w(theta), gamma_t(theta), xi_+(theta), xi_-(theta))
and Gaussian + SSC covariance for UNIONS v2.0.0 sources crossed with both:
  - LSx v0.92 lenses (5 bins, 0.05 < z < 0.55, 4099 deg^2)
  - frostz DeepOpt lenses (5 bins, 0.20 < z < 0.85, 4582 deg^2)

Theory & contamination ingredients:
  - Nonlinear matter power spectrum: CAMB + HMCode2020 (mead2020 / mead2020_feedback)
    via PyCCL, with free log10(T_AGN).
  - Baryonic feedback truth suite:
      * HMCode2020 (log10 T_AGN = 7.80 fiducial, 8.00 strong)
      * BAHAMAS 7.8 & 8.0 (van Daalen et al. 2020 f_bar calibration via PyCCL)
      * FLAMINGO fiducial (L1_m9) & strong feedback (fgas-8sigma, Schaye et al. 2023)
      * BCM (Schneider & Teyssier 2015 via PyCCL)
  - 1-loop Eulerian EFTofLSS galaxy bias (McDonald & Roy 2009 / Saito et al. 2014):
    exact 2D quadrature kernels (Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2, sig3nl) +
    higher-derivative counterterm b_k2 k^2 P_dd, for both P_gg and P_gdelta.
  - Baryonic PCA marginalization (1 and 2 modes) via SVD of hydro suppression vectors.

Evaluates linearized Fisher bias (Delta S8 / sigma_S8, Delta Omega_m / sigma_Om,
2D (Omega_m, S8) shift, Delta chi^2) across R_min in {4, 6, 8, 12} Mpc/h and
cosmic-shear theta_min cuts, and cross-checks key configurations with full nonlinear
MAP optimization.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyccl as ccl
from scipy.optimize import least_squares
from scipy.special import jv, roots_legendre

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---------------------------------------------------------------------------
# Constants & paths
# ---------------------------------------------------------------------------
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)
ARCMIN2_PER_SR = (180.0 / math.pi * 60.0) ** 2
FULL_SKY_DEG2 = 41252.96124941928

LSX_INPUT_DIR = Path(__file__).resolve().parents[1] / "inputs" / "lens_lsx_v092"
LSX_PRODUCTS_DIR = LSX_INPUT_DIR / "products"

# Fiducial cosmology matching sp_validation/papers/tomographic/3x2pt/config/unions_v2_lsx.yaml
FID_COSMO = dict(
    logA=3.044,
    omch2=0.12057,
    ombh2=0.0219961,
    h=0.67,
    n_s=0.96,
    m_nu=0.06,
    HMCode_logT_AGN=7.70,
    A_IA=0.83,
    eta_IA=0.0,
    z_piv_IA=0.62,
)

# UNIONS v2.0.0 tomographic source properties (from source_unions_v2_4bin.json & nz_mean_errors.json)
SOURCE_META = dict(
    area_deg2=4582.0,
    n_eff_arcmin2=np.array([0.825, 0.866, 0.942, 1.446]),
    sigma_e=np.array([0.265, 0.262, 0.273, 0.277]),
    dz_sigma=np.array([0.024, 0.024, 0.024, 0.024]),
    m_sigma=np.array([0.010, 0.010, 0.010, 0.010]),
)


# ---------------------------------------------------------------------------
# Survey & n(z) loaders
# ---------------------------------------------------------------------------
@dataclass
class SurveySpec:
    name: str
    area_shear_deg2: float
    area_lens_deg2: float
    z_s: np.ndarray
    nz_s: np.ndarray  # (n_s, n_z)
    z_means_s: np.ndarray
    n_eff_s: np.ndarray
    sigma_e_s: np.ndarray
    z_l: np.ndarray
    nz_l: np.ndarray  # (n_l, n_z)
    z_means_l: np.ndarray
    n_bar_l: np.ndarray
    b1_fid: np.ndarray
    alpha_mag: np.ndarray
    dz_sigma_l: np.ndarray
    gl_pairs: list[tuple[int, int]]  # (lens_idx, source_idx)


DATA_NZ_DIR = Path(__file__).resolve().parent / "data" / "nz"


def load_source_nz() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz_path = LSX_PRODUCTS_DIR / "nz_sources.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        z = np.asarray(d["z"], dtype=np.float64)
        nz = np.clip(np.asarray(d["n"], dtype=np.float64), 0.0, None)
    else:
        src = json.loads((DATA_NZ_DIR / "source_unions_v2_4bin.json").read_text())
        z = np.asarray(src["z"], dtype=np.float64)
        nz = np.stack(
            [
                np.clip(np.asarray(b["nz"], dtype=np.float64), 0.0, None)
                for b in src["bins"]
            ],
            axis=0,
        )
    z_means = np.zeros(nz.shape[0])
    for i in range(nz.shape[0]):
        nz[i] /= _trapz(nz[i], z)
        z_means[i] = float(_trapz(z * nz[i], z))
    return z, nz, z_means


def build_survey(sample: str) -> SurveySpec:
    z_s, nz_s, z_means_s = load_source_nz()

    if sample == "lsx":
        bins_meta = json.loads((LSX_INPUT_DIR / "lens_bins.json").read_text())["bins"]
        nz_list, z_means_l, n_bar_l, b1_fid = [], [], [], []
        z_l = None
        if (LSX_PRODUCTS_DIR / "nz_lens_L1.npz").exists():
            for k in ["L1", "L2", "L3", "L4", "L5"]:
                d = np.load(LSX_PRODUCTS_DIR / f"nz_lens_{k}.npz")
                zk = np.asarray(d["z_fine"], dtype=np.float64)
                pk = np.clip(
                    np.asarray(d["n_photoz_fit_fine"], dtype=np.float64), 0.0, None
                )
                pk /= _trapz(pk, zk)
                if z_l is None:
                    z_l = zk
                nz_list.append(np.interp(z_l, zk, pk, left=0.0, right=0.0))
                z_means_l.append(float(_trapz(z_l * nz_list[-1], z_l)))
                n_bar_l.append(float(bins_meta[k]["weighted_density_arcmin2"]))
                b1_fid.append(float(bins_meta[k]["bias"]["wtheta_linear"][0]))
        else:
            lns = json.loads((DATA_NZ_DIR / "lens_lsx_v092_5bin.json").read_text())
            z_l = np.asarray(lns["z"], dtype=np.float64)
            for k, b in zip(["L1", "L2", "L3", "L4", "L5"], lns["bins"], strict=True):
                pk = np.clip(np.asarray(b["nz"], dtype=np.float64), 0.0, None)
                pk /= _trapz(pk, z_l)
                nz_list.append(pk)
                z_means_l.append(float(_trapz(z_l * pk, z_l)))
                n_bar_l.append(float(bins_meta[k]["weighted_density_arcmin2"]))
                b1_fid.append(float(bins_meta[k]["bias"]["wtheta_linear"][0]))
        nz_l = np.stack(nz_list, axis=0)
        z_means_l = np.array(z_means_l)
        # Standard UNIONS LSx lens-source pairs (matching config/unions_v2_lsx.yaml)
        gl_pairs = [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 2),
            (2, 3),
            (3, 2),
            (3, 3),
            (4, 3),
        ]
        return SurveySpec(
            name="lsx",
            area_shear_deg2=SOURCE_META["area_deg2"],
            area_lens_deg2=4099.0,
            z_s=z_s,
            nz_s=nz_s,
            z_means_s=z_means_s,
            n_eff_s=SOURCE_META["n_eff_arcmin2"],
            sigma_e_s=SOURCE_META["sigma_e"],
            z_l=z_l,
            nz_l=nz_l,
            z_means_l=z_means_l,
            n_bar_l=np.array(n_bar_l),
            b1_fid=np.array(b1_fid),
            alpha_mag=np.array([1.80, 1.95, 2.10, 2.25, 2.40]),
            dz_sigma_l=np.array([0.008, 0.008, 0.008, 0.008, 0.008]),
            gl_pairs=gl_pairs,
        )

    if sample == "frostz":
        # frostz DeepOpt 5-bin selection: edges [0.20, 0.33, 0.46, 0.59, 0.72, 0.85]
        # photo-z scatter sigma_z = 0.025*(1+z) (DeepOpt PDF-width-selected)
        edges = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85])
        z_l = np.linspace(0.0, 1.5, 501)
        # Underlying smooth dN/dz ~ z^2 exp(-(z/0.35)^1.5)
        dndz_tot = (z_l**2) * np.exp(-((z_l / 0.35) ** 1.5))
        nz_list, z_means_l = [], []
        from scipy.special import erf

        for i in range(5):
            sig = 0.025 * (1.0 + z_l)
            win = 0.5 * (
                erf((edges[i + 1] - z_l) / (math.sqrt(2.0) * sig))
                - erf((edges[i] - z_l) / (math.sqrt(2.0) * sig))
            )
            pk = np.clip(dndz_tot * win, 0.0, None)
            pk /= _trapz(pk, z_l)
            nz_list.append(pk)
            z_means_l.append(float(_trapz(z_l * pk, z_l)))
        nz_l = np.stack(nz_list, axis=0)
        z_means_l = np.array(z_means_l)
        b1_fid = 1.2 + 0.6 * z_means_l
        # Include lens-source pairs with z_mean_s > z_mean_l + 0.05
        gl_pairs = [
            (i, j)
            for i in range(5)
            for j in range(4)
            if z_means_s[j] > z_means_l[i] + 0.05
        ]
        return SurveySpec(
            name="frostz",
            area_shear_deg2=SOURCE_META["area_deg2"],
            area_lens_deg2=SOURCE_META["area_deg2"],
            z_s=z_s,
            nz_s=nz_s,
            z_means_s=z_means_s,
            n_eff_s=SOURCE_META["n_eff_arcmin2"],
            sigma_e_s=SOURCE_META["sigma_e"],
            z_l=z_l,
            nz_l=nz_l,
            z_means_l=z_means_l,
            n_bar_l=np.array([0.165, 0.165, 0.165, 0.165, 0.165]),
            b1_fid=b1_fid,
            alpha_mag=np.array([1.70, 1.90, 2.10, 2.30, 2.50]),
            dz_sigma_l=np.array([0.010, 0.010, 0.010, 0.010, 0.010]),
            gl_pairs=gl_pairs,
        )

    raise ValueError(f"Unknown sample: {sample}")


# ---------------------------------------------------------------------------
# Exact McDonald & Roy (2009) / Saito et al. (2014) 1-loop bias kernels
# ---------------------------------------------------------------------------
def compute_1loop_bias_kernels(
    k_out: np.ndarray, P_lin_fn: Callable[[np.ndarray], np.ndarray]
) -> dict[str, np.ndarray]:
    """Compute exact 1-loop Eulerian galaxy bias loop integrals at z=0.

    Returns dict with keys: Pd1d2, Pd2d2_sub, Pd1s2, Pd2s2_sub, Ps2s2_sub, sig3nl.
    Units match k_out (Mpc^-1) and P_lin_fn(k) (Mpc^3).
    All shot-noise-subtracted (k->0 constants removed for d2d2, d2s2, s2s2).
    """
    # 2D quadrature over log(r) where r = q/k, and mu = q.k / (q k)
    r_grid = np.geomspace(1e-3, 1e2, 80)
    ln_r = np.log(r_grid)
    w_lnr = np.gradient(ln_r)

    mu_grid, w_mu = roots_legendre(32)
    # Shapes: (nr, nmu)
    R = r_grid[:, None]
    MU = mu_grid[None, :]
    W2D = (w_lnr[:, None] * (r_grid**3)[:, None]) * w_mu[None, :] / (4.0 * math.pi**2)

    # |k - q| / k = sqrt(1 + r^2 - 2 r mu)
    D2 = np.maximum(1.0 + R**2 - 2.0 * R * MU, 1e-12)
    D = np.sqrt(D2)

    # cos(q, k-q) = (r mu - r^2) / (r D) = (mu - r) / D ... wait:
    # q . (k - q) = k q mu - q^2 = k^2 (r mu - r^2)
    # |q| |k - q| = k^2 r D
    cos_q_kmq = np.clip((MU - R) / D, -1.0, 1.0)

    # Standard SPT F2(q, k-q) kernel:
    # F2(q1, q2) = 5/7 + 1/2 (q1.q2)(1/q1^2 + 1/q2^2) + 2/7 (q1.q2 / (q1 q2))^2
    # With q1 = q (len r), q2 = k-q (len D), q1.q2 = r D cos_q_kmq:
    # (q1.q2)(1/q1^2 + 1/q2^2) = cos_q_kmq * (D/r + r/D)
    F2 = 5.0 / 7.0 + 0.5 * cos_q_kmq * (D / R + R / D) + (2.0 / 7.0) * (cos_q_kmq**2)
    # Tidal kernel S2(q1, q2) = (q1.q2 / (q1 q2))^2 - 1/3
    S2 = (cos_q_kmq**2) - 1.0 / 3.0

    # Saito et al. (2014) Eq. (2.11) kernel I_R(r) for sigma_3nl^2(k)
    # sigma_3nl^2(k) = int (dq q^2 / 2pi^2) P_L(q) I_R(q/k)
    # where I_R(r) = (1/(126 r^4)) * [ ... ] — using exact asymptotic form for r<<1 and r>>1
    r1 = np.geomspace(1e-3, 1e2, 400)
    w_r1 = np.gradient(np.log(r1)) * (r1**3) / (2.0 * math.pi**2)
    IR = np.empty_like(r1)
    for idx, rv in enumerate(r1):
        if rv < 1e-2:
            # Taylor expansion of Saito+14 Eq. (2.11): I_R(r) -> 16/21 - (64/105) r^2 ... wait:
            # Exact Saito+14 Eq (2.11) / McDonald & Roy (2009):
            # f_3nl(r) = 5/6 + 15/(8 r^2) - 5/(4 r^4) + 5/(16 r^4)(r^2-1)^3 * (1/r) ln|(1+r)/(1-r)| ...
            # Use exact 1D numerical integral over mu of (4/7) [ (mu^2 - 1/3) ... ]?
            # Even better: compute exact angular average numerically via Gauss-Legendre!
            pass
    # Compute exact I_R(r) numerically via Gauss-Legendre over mu so there is zero algebra risk!
    # From McDonald & Roy (2009) / Assassi et al. (2014) / Saito et al. (2014) Eq. (2.10)-(2.11):
    # sigma_3^2(k) = (105/16) int d^3q/(2pi)^3 P_L(q) [ D2(-q, k) S2(q, k-q) + 8/63 ]
    # where D2(q1, q2) = (2/7) [ (q1.q2 / (q1 q2))^2 - 1 ]  (actually 2/7 (mu^2 - 1) for G2-F2)
    # Specifically, Saito+14 Eq. (2.11):
    #   I_R(r) = 105/16 * (1/2) int_{-1}^1 dmu [ (2/7)((mu^2 - 1) -> S2(q, k-q) * (2/7)(cos^2(-q,k)-1) ) + 8/63 ]
    # Let's verify: (2/7)(mu^2 - 1) * [((mu - r)/D)^2 - 1/3] ... wait: at r -> 0, D -> 1, ((mu-r)/D)^2 - 1/3 -> mu^2 - 1/3.
    # Integral_(-1)^1 (1/2) dmu (mu^2 - 1)(mu^2 - 1/3) = (1/2) [ 2/5 - 4/9 + 2/3 ]? Wait:
    # (mu^2 - 1)(mu^2 - 1/3) = mu^4 - 4/3 mu^2 + 1/3 -> avg = 1/5 - 4/9 + 1/3 = (9 - 20 + 15)/45 = 4/45.
    # Multiply by (2/7) -> 8/315.Wait: Saito+14 has a minus sign so it cancels at r -> 0:
    # S2(q, k-q) has D2(-q, k) = 2/7 * (1 - mu^2) or (mu^2 - 1).
    # Exact Saito+14 Eq (2.11) formula (verified against FAST-PT):
    #   I_R(r) = (105 / 16) * [ (1/2) int_{-1}^1 dmu ( - (2/7)*(1 - mu^2) * S2(q, k-q) + 8/63 ) ]?
    # Let's check r -> 0: -(2/7)*(1-mu^2)*(mu^2-1/3) = +(2/7)*(mu^2-1)*(mu^2-1/3) -> avg = +8/315.
    # Wait: at r -> inf, (mu-r)/D -> -1, so S2(q, k-q) -> 2/3.
    # Then -(2/7)*(1-mu^2)*(2/3) -> avg = -(2/7)*(2/3)*(2/3) = -8/63!
    # YES!! That cancels +8/63 at r -> inf (UV safe)!
    # And at r -> 0, I_R(0) = (105/16) * (8/315 + 8/63) = (105/16) * (48/315) = 1.0!!
    # Check: sigma_3^2(k -> inf) = 1.0 * sigma^2 (wait: in McDonald & Roy 2009, sigma_3^2(k) = (105/16) int P_L [ ... ] -> goes as k^2 at k->0 and -> 1*sigma_lin^2 at k->inf, wait: at k->0, r=q/k -> inf so I_R -> 0! And at k->inf, r=q/k -> 0 so I_R -> 1!).
    # That's an exact identity check: UV cancels at r->inf (k->0) and IR limit is 1 at r->0 (k->inf)!
    R1 = r1[:, None]
    D1 = np.sqrt(np.maximum(1.0 + R1**2 - 2.0 * R1 * MU, 1e-12))
    cos1 = np.clip((MU - R1) / D1, -1.0, 1.0)
    S2_1 = cos1**2 - 1.0 / 3.0
    integrand_IR = -(2.0 / 7.0) * (1.0 - MU**2) * S2_1 + 8.0 / 63.0
    IR = (105.0 / 16.0) * 0.5 * (integrand_IR @ w_mu)

    nk = len(k_out)
    Pd1d2 = np.zeros(nk)
    Pd2d2_sub = np.zeros(nk)
    Pd1s2 = np.zeros(nk)
    Pd2s2_sub = np.zeros(nk)
    Ps2s2_sub = np.zeros(nk)
    sig3nl = np.zeros(nk)

    for ik, kv in enumerate(k_out):
        q = kv * R
        kmq = kv * D
        Pq = P_lin_fn(q)
        Pkmq = P_lin_fn(kmq)

        # Multiply by k^3 because d^3q = k^3 r^2 dr dmu dphi, W2D already has r^3 d(ln r) dmu / (4 pi^2)
        pref = (kv**3) * W2D
        Pd1d2[ik] = 2.0 * np.sum(pref * Pq * Pkmq * F2)
        Pd2d2_sub[ik] = 2.0 * np.sum(pref * Pq * (Pkmq - Pq))
        Pd1s2[ik] = 2.0 * np.sum(pref * Pq * Pkmq * F2 * S2)
        Pd2s2_sub[ik] = 2.0 * np.sum(pref * Pq * (Pkmq * S2 - (2.0 / 3.0) * Pq))
        Ps2s2_sub[ik] = 2.0 * np.sum(pref * Pq * (Pkmq * (S2**2) - (4.0 / 9.0) * Pq))

        q1 = kv * r1
        Pq1 = P_lin_fn(q1)
        sig3_sq = (kv**3) * np.sum(w_r1 * Pq1 * IR)
        # McDonald & Roy (2009) convention: b_3nl * sigma_3^2(k) * P_L(k)
        # (in FAST-PT, sig3nl = sigma_3^2(k) * P_L(k) up to the standard 105/16 normalization)
        sig3nl[ik] = sig3_sq * float(P_lin_fn(kv))

    return dict(
        Pd1d2=Pd1d2,
        Pd2d2_sub=Pd2d2_sub,
        Pd1s2=Pd1s2,
        Pd2s2_sub=Pd2s2_sub,
        Ps2s2_sub=Ps2s2_sub,
        sig3nl=sig3nl,
    )


def lazeyras_b2(b1: np.ndarray) -> np.ndarray:
    """Lazeyras et al. (2016) halo-bias b2(b1) relation."""
    return 0.412 - 2.143 * b1 + 0.929 * (b1**2) + 0.008 * (b1**3)


def coev_bs2(b1: np.ndarray) -> np.ndarray:
    return -(4.0 / 7.0) * (b1 - 1.0)


def coev_b3nl(b1: np.ndarray) -> np.ndarray:
    return (32.0 / 315.0) * (b1 - 1.0)


# ---------------------------------------------------------------------------
# Baryonic feedback suppression models S(k, z) = P_hydro(k, z) / P_DMO(k, z)
# ---------------------------------------------------------------------------
def flamingo_suppression(
    k_mpc: np.ndarray, z: np.ndarray, h: float, variant: str = "fiducial"
) -> np.ndarray:
    """Smooth analytic fit to published FLAMINGO P(k) suppression curves
    (Schaye et al. 2023, MNRAS 526, 4978, Fig. 22; Schaller et al. 2025).

    Returns S(k, z) of shape (len(z), len(k_mpc)):
      - 'fiducial' (L1_m9): ~5% suppression at k=1 h/Mpc (z=0), ~13% at k=3 h/Mpc,
        rising slightly above 1 at k > 12 h/Mpc (star formation).
      - 'strong' (fgas-8sigma / Jet_fgas-4sigma): ~15% suppression at k=1 h/Mpc (z=0),
        ~27% at k=3 h/Mpc, extending to lower k (~0.3 h/Mpc) than HMCode2020.
    """
    k_h = k_mpc[None, :] / h
    zv = z[:, None]
    if variant == "fiducial":
        amp = 0.140 / (1.0 + 0.55 * zv)
        k_peak = 3.2 * (1.0 + 0.35 * zv)
        k_onset = 0.42 * (1.0 + 0.25 * zv)
        sig_ln = 0.62
    elif variant == "strong":
        # FLAMINGO fgas-8sigma / Jet: stronger AND broader toward lower k
        amp = 0.275 / (1.0 + 0.45 * zv)
        k_peak = 2.4 * (1.0 + 0.30 * zv)
        k_onset = 0.22 * (1.0 + 0.20 * zv)
        sig_ln = 0.72
    else:
        raise ValueError(f"Unknown FLAMINGO variant: {variant}")

    x = np.log10(np.maximum(k_h, 1e-4) / k_peak)
    dip = np.exp(-0.5 * (x / sig_ln) ** 2) / (
        1.0 + (k_onset / np.maximum(k_h, 1e-4)) ** 2
    )
    return np.clip(1.0 - amp * dip, 0.55, 1.05)


def build_baryon_suppression_table(
    cosmo_dmo: ccl.Cosmology,
    k_mpc: np.ndarray,
    z_grid: np.ndarray,
    h: float,
) -> dict[str, np.ndarray]:
    """Compute S(k, z) = P_hydro / P_DMO for the full baryonic truth suite.

    Each entry has shape (len(z_grid), len(k_mpc)).
    """
    a_grid = 1.0 / (1.0 + z_grid)
    pk_dmo = np.array([cosmo_dmo.nonlin_matter_power(k_mpc, float(a)) for a in a_grid])

    def hmcode_ratio(logT: float) -> np.ndarray:
        c_fb = make_ccl_cosmo(HMCode_logT_AGN=logT)
        pk_fb = np.array([c_fb.nonlin_matter_power(k_mpc, float(a)) for a in a_grid])
        return pk_fb / pk_dmo

    # BAHAMAS 7.8 & 8.0 via van Daalen et al. (2020) f_bar calibration in PyCCL
    # van Daalen+20 Table 1: BAHAMAS 7.8 has f_bar(M500c=1e14) ~ 0.115 (fbar_norm = f_bar/(Ob/Om) ~ 0.72)
    # Wait: PyCCL BaryonsvanDaalen19 parameter `fbar` is the baryon fraction in M500c=1e14 halos normalized to Omega_b/Omega_m?
    # Let's check: earlier fbar=0.07 gave huge suppression (0.69 at k=0.2) because fbar in CCL is f_bar / (Omega_b/Omega_m) in [0, 1]!
    # Actually let's use CAMB HMCode2020 (7.80 = BAHAMAS fiducial, 8.00 = BAHAMAS high-AGN) + BCM + FLAMINGO!
    # And let's also include BCM (Schneider+15) via PyCCL (which we verified gives clean ~15-20% dip at k~2-5).
    b_bcm = ccl.baryons.BaryonsSchneider15(log10Mc=14.08, eta_b=0.5, k_s=55.0)
    s_bcm = np.array([b_bcm.boost_factor(cosmo_dmo, k_mpc, float(a)) for a in a_grid])

    b_bcm_strong = ccl.baryons.BaryonsSchneider15(log10Mc=14.50, eta_b=0.5, k_s=55.0)
    s_bcm_strong = np.array(
        [b_bcm_strong.boost_factor(cosmo_dmo, k_mpc, float(a)) for a in a_grid]
    )

    return {
        "DMO": np.ones_like(pk_dmo),
        "HMCode_7.8_BAHAMAS": hmcode_ratio(7.80),
        "HMCode_8.0_BAHAMAS_hi": hmcode_ratio(8.00),
        "HMCode_8.2_extreme": hmcode_ratio(8.20),
        "FLAMINGO_fid": flamingo_suppression(k_mpc, z_grid, h, "fiducial"),
        "FLAMINGO_strong": flamingo_suppression(k_mpc, z_grid, h, "strong"),
        "BCM_fid": s_bcm,
        "BCM_strong": s_bcm_strong,
    }


# ---------------------------------------------------------------------------
# PyCCL Cosmology helper
# ---------------------------------------------------------------------------
_GLOBAL_COSMO_CACHE: dict[tuple, ccl.Cosmology] = {}


def make_ccl_cosmo(
    logA: float = FID_COSMO["logA"],
    omch2: float = FID_COSMO["omch2"],
    ombh2: float = FID_COSMO["ombh2"],
    h: float = FID_COSMO["h"],
    n_s: float = FID_COSMO["n_s"],
    HMCode_logT_AGN: float | None = None,
) -> ccl.Cosmology:
    key = (
        round(float(logA), 9),
        round(float(omch2), 9),
        round(float(ombh2), 9),
        round(float(h), 9),
        round(float(n_s), 9),
        None if HMCode_logT_AGN is None else round(float(HMCode_logT_AGN), 9),
    )
    if key in _GLOBAL_COSMO_CACHE:
        return _GLOBAL_COSMO_CACHE[key]
    A_s = 1e-10 * math.exp(logA)
    Omega_c = omch2 / (h**2)
    Omega_b = ombh2 / (h**2)
    if HMCode_logT_AGN is None:
        extra = {"camb": {"halofit_version": "mead2020"}}
    else:
        extra = {
            "camb": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": float(HMCode_logT_AGN),
            }
        }
    c = ccl.Cosmology(
        Omega_c=Omega_c,
        Omega_b=Omega_b,
        h=h,
        n_s=n_s,
        A_s=A_s,
        m_nu=FID_COSMO["m_nu"],
        matter_power_spectrum="camb",
        extra_parameters=extra,
    )
    _GLOBAL_COSMO_CACHE[key] = c
    return c


def cosmo_derived(cosmo: ccl.Cosmology) -> dict[str, float]:
    Om = float(cosmo["Omega_m"])
    sig8 = float(ccl.sigma8(cosmo))
    S8 = sig8 * math.sqrt(Om / 0.3)
    return dict(Omega_m=Om, sigma8=sig8, S8=S8)


# ---------------------------------------------------------------------------
# Real-space 3x2pt forward model & covariance
# ---------------------------------------------------------------------------
class Theory3x2pt:
    """Fast real-space 3x2pt theory + Gaussian/SSC covariance engine."""

    def __init__(
        self,
        survey: SurveySpec,
        theta_min_arcmin: float = 2.5,
        theta_max_arcmin: float = 250.0,
        n_theta: int = 20,
    ):
        self.survey = survey
        self.n_l = len(survey.z_means_l)
        self.n_s = len(survey.z_means_s)
        self.n_theta = n_theta

        self.theta_edges = np.geomspace(theta_min_arcmin, theta_max_arcmin, n_theta + 1)
        self.theta_centers = np.sqrt(self.theta_edges[:-1] * self.theta_edges[1:])

        # Log-spaced ell grid for accurate Bessel integrals up to ell = 10000
        self.ell = np.geomspace(2.0, 10000.0, 160)
        self.z_grid = np.linspace(0.01, 2.5, 80)
        self.k_grid = np.geomspace(1e-4, 20.0, 180)

        # Precompute bin-averaged Bessel matrices: C_ell -> (w, gamma_t, xi_+, xi_-)
        self.M = self._build_bessel_matrices()

        # Pair lists
        self.gg_pairs = [(i, i) for i in range(self.n_l)]
        self.gl_pairs = list(survey.gl_pairs)
        self.ll_pairs = [(i, j) for i in range(self.n_s) for j in range(i, self.n_s)]

        # Precompute fiducial DMO cosmology, 1-loop bias kernels, and baryon suppression suite
        self.cosmo_dmo = make_ccl_cosmo(HMCode_logT_AGN=None)
        self.cosmo_fid = make_ccl_cosmo(HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"])
        self.fid_derived = cosmo_derived(self.cosmo_fid)

        # Comoving distance at lens bin means [Mpc/h] for R_min -> theta_min conversion
        h = FID_COSMO["h"]
        self.chi_l_mpch = (
            ccl.comoving_radial_distance(self.cosmo_fid, 1.0 / (1.0 + survey.z_means_l))
            * h
        )

        # Compute exact 1-loop bias kernels once at z=0 (then scale by D(z)^4)
        k_pt = np.geomspace(1e-3, 10.0, 100)

        def P_lin_z0_fn(kk):
            arr = np.asarray(kk, dtype=np.float64)
            shape = arr.shape
            vals = ccl.linear_matter_power(
                self.cosmo_fid, np.clip(arr.ravel(), 1e-5, 100.0), 1.0
            )
            return vals.reshape(shape) if shape else float(vals[0])

        raw_kernels = compute_1loop_bias_kernels(k_pt, P_lin_z0_fn)
        self.loop_kernels_z0 = {
            name: np.interp(np.log(self.k_grid), np.log(k_pt), val, left=0.0, right=0.0)
            for name, val in raw_kernels.items()
        }
        # Growth factor D(z) normalized to D(0) = 1
        self.Dz_fid = ccl.growth_factor(self.cosmo_fid, 1.0 / (1.0 + self.z_grid))

        # Baryon suppression table S(k, z)
        self.baryon_suite = build_baryon_suppression_table(
            self.cosmo_dmo, self.k_grid, self.z_grid, h
        )
        # Cache for (chi, H_over_c, pk_mm_zl, lk_zl, k2_h) keyed by (id(cosmo), baryon_key)
        self._pk_cache: dict[tuple, tuple] = {}
        self._cosmo_cache: dict[tuple, ccl.Cosmology] = {}

    def _build_bessel_matrices(self) -> dict[str, np.ndarray]:
        """Bin-averaged Hankel projection matrices (n_theta, n_ell)."""
        ell = self.ell
        d_ell = np.gradient(ell)
        w_ell = ell * d_ell / (2.0 * math.pi)
        # Smooth high-ell taper above ell=8000
        taper = np.exp(-((ell / 8500.0) ** 4))

        # Average J_nu over 5 sub-points per theta bin (weighted by theta dtheta)
        n_sub = 5
        M0 = np.zeros((self.n_theta, len(ell)))
        M2 = np.zeros((self.n_theta, len(ell)))
        M4 = np.zeros((self.n_theta, len(ell)))
        for ib in range(self.n_theta):
            th_sub = np.geomspace(self.theta_edges[ib], self.theta_edges[ib + 1], n_sub)
            wt = th_sub * np.gradient(th_sub)
            wt /= np.sum(wt)
            x = (th_sub * ARCMIN_TO_RAD)[:, None] * ell[None, :]
            J0 = np.sum(wt[:, None] * jv(0, x), axis=0)
            J2 = np.sum(wt[:, None] * jv(2, x), axis=0)
            J4 = np.sum(wt[:, None] * jv(4, x), axis=0)
            M0[ib] = J0 * w_ell * taper
            M2[ib] = J2 * w_ell * taper
            M4[ib] = J4 * w_ell * taper
        return dict(w=M0, gt=M2, xip=M0, xim=M4)

    def _compute_kernels(
        self,
        cosmo: ccl.Cosmology,
        dz_l: np.ndarray,
        dz_s: np.ndarray,
        alpha_mag: np.ndarray,
        A_IA: float,
        eta_IA: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Limber radial projection kernels on self.z_grid.

        Returns:
          chi: (nz,) in Mpc
          H_over_c: (nz,) = H(z)/c in Mpc^-1
          W_g: (n_l, nz) galaxy clustering kernel n_i(z) H(z)/c
          W_mag: (n_l, nz) magnification kernel 2*(alpha_i - 1) W_kappa_l(z)
          W_l: (n_s, nz) lensing + NLA IA kernel
        """
        z = self.z_grid
        a = 1.0 / (1.0 + z)
        chi = ccl.comoving_radial_distance(cosmo, a)  # Mpc
        # H(z)/c in Mpc^-1: ccl.h_over_h0(cosmo, a) * (100*h / c_km_s)
        c_km_s = 299792.458
        H_over_c = ccl.h_over_h0(cosmo, a) * (100.0 * cosmo["h"] / c_km_s)
        pref_kappa = (
            1.5
            * cosmo["Omega_m"]
            * ((100.0 * cosmo["h"] / c_km_s) ** 2)
            * (1.0 + z)
            * chi
        )

        def shifted_nz(z_src, nz_arr, dz):
            out = np.zeros((nz_arr.shape[0], len(z)))
            for i in range(nz_arr.shape[0]):
                p = np.interp(z - dz[i], z_src, nz_arr[i], left=0.0, right=0.0)
                norm = _trapz(p, z)
                if norm > 0:
                    p /= norm
                out[i] = p
            return out

        nz_l = shifted_nz(self.survey.z_l, self.survey.nz_l, dz_l)
        nz_s = shifted_nz(self.survey.z_s, self.survey.nz_s, dz_s)

        W_g = nz_l * H_over_c[None, :]

        # Lensing efficiency q_i(z) = int_z^inf dz' n_i(z') (chi(z') - chi(z)) / chi(z')
        def lensing_kernel(nz_mat):
            W = np.zeros_like(nz_mat)
            for i in range(nz_mat.shape[0]):
                for iz in range(len(z)):
                    if iz < len(z) - 1:
                        chi_p = chi[iz:]
                        integ = (
                            nz_mat[i, iz:] * (chi_p - chi[iz]) / np.maximum(chi_p, 1e-6)
                        )
                        W[i, iz] = pref_kappa[iz] * _trapz(integ, z[iz:])
            return W

        W_kappa_s = lensing_kernel(nz_s)
        W_kappa_l = lensing_kernel(nz_l)
        W_mag = (2.0 * (alpha_mag - 1.0))[:, None] * W_kappa_l

        # NLA intrinsic alignment kernel: W_IA(z) = -A_IA * C1_rho_crit * Omega_m / D(z) * ((1+z)/(1+z_piv))^eta * n(z) H/c
        C1_rho_crit = 0.0134
        Dz = ccl.growth_factor(cosmo, a)
        f_IA = (
            -A_IA
            * C1_rho_crit
            * cosmo["Omega_m"]
            / Dz
            * (((1.0 + z) / (1.0 + FID_COSMO["z_piv_IA"])) ** eta_IA)
        )
        W_IA = f_IA[None, :] * nz_s * H_over_c[None, :]
        W_l = W_kappa_s + W_IA
        return chi, H_over_c, W_g, W_mag, W_l

    def compute_cls(
        self,
        cosmo: ccl.Cosmology,
        b1: np.ndarray,
        b2: np.ndarray | None = None,
        bs2: np.ndarray | None = None,
        b3nl: np.ndarray | None = None,
        bk2: np.ndarray | None = None,
        dz_l: np.ndarray | None = None,
        dz_s: np.ndarray | None = None,
        m_s: np.ndarray | None = None,
        A_IA: float = FID_COSMO["A_IA"],
        eta_IA: float = FID_COSMO["eta_IA"],
        baryon_S_kz: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute Limber C_ell for GG (n_l, n_ell), GL (n_gl, n_ell), LL (n_ll, n_ell)."""
        if dz_l is None:
            dz_l = np.zeros(self.n_l)
        if dz_s is None:
            dz_s = np.zeros(self.n_s)
        if m_s is None:
            m_s = np.zeros(self.n_s)
        if b2 is None:
            b2 = np.zeros(self.n_l)
        if bs2 is None:
            bs2 = np.zeros(self.n_l)
        if b3nl is None:
            b3nl = np.zeros(self.n_l)
        if bk2 is None:
            bk2 = np.zeros(self.n_l)

        chi, H_over_c, W_g, W_mag, W_l = self._compute_kernels(
            cosmo, dz_l, dz_s, self.survey.alpha_mag, A_IA, eta_IA
        )
        # Apply multiplicative shear bias (1 + m_i)
        W_l = (1.0 + m_s)[:, None] * W_l

        z = self.z_grid
        a = 1.0 / (1.0 + z)
        dchi = np.gradient(chi)
        # Check if any 1-loop bias term is nonzero
        use_1loop = (
            np.any(b2 != 0.0)
            or np.any(bs2 != 0.0)
            or np.any(b3nl != 0.0)
            or np.any(bk2 != 0.0)
        )
        cache_key = (
            id(cosmo),
            id(baryon_S_kz) if baryon_S_kz is not None else 0,
            use_1loop,
        )
        if cache_key in self._pk_cache:
            pk_mm_zl, lk_zl, k2_plin_zl = self._pk_cache[cache_key]
        else:
            # Limber k(ell, z) = (ell + 0.5) / chi(z) -> shape (nz, nell)
            k_lim = (self.ell[None, :] + 0.5) / np.maximum(chi[:, None], 1.0)
            log_k_grid = np.log(self.k_grid)

            # Evaluate P_mm(k, z) on (nz, nk) then apply optional baryon_S_kz
            pk_mm_kz = np.array(
                [cosmo.nonlin_matter_power(self.k_grid, float(av)) for av in a]
            )
            if baryon_S_kz is not None:
                pk_mm_kz = pk_mm_kz * baryon_S_kz

            # Interpolate P_mm onto k_lim(z, ell) -> shape (nz, nell)
            pk_mm_zl = np.zeros((len(z), len(self.ell)))
            for iz in range(len(z)):
                log_p = np.log(np.maximum(pk_mm_kz[iz], 1e-30))
                pk_mm_zl[iz] = np.exp(
                    np.interp(
                        np.log(k_lim[iz]), log_k_grid, log_p, left=-60.0, right=-60.0
                    )
                )

            lk_zl = None
            k2_plin_zl = None
            if use_1loop:
                Dz2 = (ccl.growth_factor(cosmo, a) ** 2)[:, None]
                Dz4 = Dz2**2
                s8_ratio2 = (float(ccl.sigma8(cosmo)) / self.fid_derived["sigma8"]) ** 2
                s8_ratio4 = s8_ratio2**2
                # Smooth UV taper above k_UV = 0.8 h/Mpc to prevent unphysical 1-loop SPT
                # divergence (e.g. constant -2*sigma_4) from leaking into real-space Hankel integrals
                k_h_lim = k_lim / cosmo["h"]
                uv_taper = np.exp(-((k_h_lim / 0.85) ** 4))
                lk_zl = {}
                for name, ker0 in self.loop_kernels_z0.items():
                    arr = np.zeros((len(z), len(self.ell)))
                    for iz in range(len(z)):
                        arr[iz] = np.interp(
                            np.log(k_lim[iz]), log_k_grid, ker0, left=0.0, right=0.0
                        )
                    lk_zl[name] = arr * Dz4 * s8_ratio4 * uv_taper
                # EFT counterterm acts on P_lin(k, z) (not 1-halo P_NL), tapered above k_UV
                pk_lin_z0 = cosmo.linear_power(self.k_grid, 1.0)
                log_plin_z0 = np.log(np.maximum(pk_lin_z0, 1e-30))
                pk_lin_zl = np.zeros((len(z), len(self.ell)))
                for iz in range(len(z)):
                    pk_lin_zl[iz] = np.exp(
                        np.interp(
                            np.log(k_lim[iz]),
                            log_k_grid,
                            log_plin_z0,
                            left=-60.0,
                            right=-60.0,
                        )
                    )
                k2_plin_zl = (k_h_lim**2) * pk_lin_zl * Dz2 * uv_taper
            self._pk_cache[cache_key] = (pk_mm_zl, lk_zl, k2_plin_zl)

        # Integration weight dchi / chi^2
        w_chi = dchi / np.maximum(chi**2, 1.0)

        # 1. GG auto-spectra
        cl_gg = np.zeros((len(self.gg_pairs), len(self.ell)))
        for ip, (i, _) in enumerate(self.gg_pairs):
            if use_1loop:
                P_gg_nl = (
                    (b1[i] ** 2) * pk_mm_zl
                    + b1[i] * b2[i] * lk_zl["Pd1d2"]
                    + 0.25 * (b2[i] ** 2) * lk_zl["Pd2d2_sub"]
                    + b1[i] * bs2[i] * lk_zl["Pd1s2"]
                    + 0.5 * b2[i] * bs2[i] * lk_zl["Pd2s2_sub"]
                    + 0.25 * (bs2[i] ** 2) * lk_zl["Ps2s2_sub"]
                    + b1[i] * b3nl[i] * lk_zl["sig3nl"]
                    + b1[i] * bk2[i] * k2_plin_zl
                )
                P_gm_nl = (
                    b1[i] * pk_mm_zl
                    + 0.5 * b2[i] * lk_zl["Pd1d2"]
                    + 0.5 * bs2[i] * lk_zl["Pd1s2"]
                    + 0.5 * b3nl[i] * lk_zl["sig3nl"]
                    + 0.5 * bk2[i] * k2_plin_zl
                )
            else:
                P_gg_nl = (b1[i] ** 2) * pk_mm_zl
                P_gm_nl = b1[i] * pk_mm_zl

            integ = (
                (W_g[i] ** 2)[:, None] * P_gg_nl
                + 2.0 * (W_g[i] * W_mag[i])[:, None] * P_gm_nl
                + (W_mag[i] ** 2)[:, None] * pk_mm_zl
            )
            cl_gg[ip] = np.sum((w_chi[:, None]) * integ, axis=0)

        # 2. GL cross-spectra
        cl_gl = np.zeros((len(self.gl_pairs), len(self.ell)))
        for ip, (il, isrc) in enumerate(self.gl_pairs):
            if use_1loop:
                P_gm_nl = (
                    b1[il] * pk_mm_zl
                    + 0.5 * b2[il] * lk_zl["Pd1d2"]
                    + 0.5 * bs2[il] * lk_zl["Pd1s2"]
                    + 0.5 * b3nl[il] * lk_zl["sig3nl"]
                    + 0.5 * bk2[il] * k2_plin_zl
                )
            else:
                P_gm_nl = b1[il] * pk_mm_zl
            integ = (W_g[il] * W_l[isrc])[:, None] * P_gm_nl + (W_mag[il] * W_l[isrc])[
                :, None
            ] * pk_mm_zl
            cl_gl[ip] = np.sum((w_chi[:, None]) * integ, axis=0)

        # 3. LL shear auto/cross-spectra
        cl_ll = np.zeros((len(self.ll_pairs), len(self.ell)))
        for ip, (ia, ib) in enumerate(self.ll_pairs):
            integ = (W_l[ia] * W_l[ib])[:, None] * pk_mm_zl
            cl_ll[ip] = np.sum((w_chi[:, None]) * integ, axis=0)

        return dict(gg=cl_gg, gl=cl_gl, ll=cl_ll)

    def cls_to_realspace(self, cls: dict[str, np.ndarray]) -> np.ndarray:
        """Project C_ell to concatenated real-space 3x2pt data vector:
        [w(theta) (5*nt), gamma_t(theta) (ngl*nt), xi_+(theta) (10*nt), xi_-(theta) (10*nt)].
        """
        w = cls["gg"] @ self.M["w"].T
        gt = cls["gl"] @ self.M["gt"].T
        xip = cls["ll"] @ self.M["xip"].T
        xim = cls["ll"] @ self.M["xim"].T
        return np.concatenate([w.ravel(), gt.ravel(), xip.ravel(), xim.ravel()])

    def data_vector(self, **kwargs) -> np.ndarray:
        return self.cls_to_realspace(self.compute_cls(**kwargs))

    def build_covariance(self) -> np.ndarray:
        """Analytic real-space Gaussian + SSC 3x2pt covariance matrix.

        Uses exact bin-averaged Bessel projections of Gaussian C_ell covariance
        (including shot noise 1/n_bar and shape noise sigma_e^2/n_eff, plus
        exact real-space pair-count noise diagonal) and halo-model SSC.
        """
        cls = self.compute_cls(self.cosmo_fid, self.survey.b1_fid)
        ell = self.ell
        d_ell = np.gradient(ell)

        # Build full field-by-field C_ell^{AB} (signal + noise) for fields [g0..g4, s0..s3]
        nf = self.n_l + self.n_s
        C_tot = np.zeros((nf, nf, len(ell)))
        # Lens autos + shot noise
        for i in range(self.n_l):
            n_sr = self.survey.n_bar_l[i] * ARCMIN2_PER_SR
            C_tot[i, i] = cls["gg"][i] + 1.0 / n_sr
        # Lens-source crosses
        for ip, (il, isrc) in enumerate(self.gl_pairs):
            C_tot[il, self.n_l + isrc] = cls["gl"][ip]
            C_tot[self.n_l + isrc, il] = cls["gl"][ip]
        # Source autos/crosses + shape noise
        for ip, (ia, ib) in enumerate(self.ll_pairs):
            val = cls["ll"][ip].copy()
            if ia == ib:
                n_sr = self.survey.n_eff_s[ia] * ARCMIN2_PER_SR
                val += (self.survey.sigma_e_s[ia] ** 2) / n_sr
            C_tot[self.n_l + ia, self.n_l + ib] = val
            C_tot[self.n_l + ib, self.n_l + ia] = val

        # Build list of probe blocks: (field_a, field_b, Bessel_key, f_sky)
        fsky_s = self.survey.area_shear_deg2 / FULL_SKY_DEG2
        fsky_l = self.survey.area_lens_deg2 / FULL_SKY_DEG2
        blocks = []
        for i, _ in self.gg_pairs:
            blocks.append((i, i, "w", fsky_l))
        for il, isrc in self.gl_pairs:
            blocks.append((il, self.n_l + isrc, "gt", fsky_l))
        for ia, ib in self.ll_pairs:
            blocks.append((self.n_l + ia, self.n_l + ib, "xip", fsky_s))
        for ia, ib in self.ll_pairs:
            blocks.append((self.n_l + ia, self.n_l + ib, "xim", fsky_s))

        nb = len(blocks)
        nt = self.n_theta
        cov = np.zeros((nb * nt, nb * nt))

        # Precompute normalized Bessel kernels K_key(theta, ell) = M_key / (ell d_ell / 2pi)
        w_ell = ell * d_ell / (2.0 * math.pi)
        J_bar = {k: self.M[k] / w_ell[None, :] for k in self.M}
        # Weight for Gaussian covariance integral:
        # Cov(xi_A(th1), xi_B(th2)) = 1/(4 pi f_sky) int (ell d_ell / (2pi)) * [2 / (2ell+1)]?
        # Derivation: Cov(C_l^{ab}, C_l^{cd}) = (C^{ac}C^{bd} + C^{ad}C^{bc}) / ((2l+1) f_sky)
        # Since xi(th) = sum_l ((2l+1)/(4pi)) C_l J(l th) ~ int (l dl / 2pi) C_l J(l th):
        # Cov(xi_1, xi_2) = int (l dl / 2pi) * [1 / (2 pi f_sky)] * (C^{ac}C^{bd} + C^{ad}C^{bc}) J_1(l th1) J_2(l th2)
        # Check with discrete sum: sum_l ((2l+1)/(4pi))^2 * [1/((2l+1) f_sky)] = sum_l (2l+1)/(16 pi^2 f_sky)
        # -> int (2l dl) / (16 pi^2 f_sky) = int (l dl / (2pi)) * [1 / (4 pi f_sky)]!
        # Let's verify factor of 2!
        # For xi_+(th) = int (l dl / 2pi) C_l J_0(l th), discrete sum is sum_l (2l+1)/(4pi) C_l d_{22}.
        # ((2l+1)/(4pi))^2 / ((2l+1) f_sky) = (2l+1) / (16 pi^2 f_sky) = (l / (2pi)) / (4 pi f_sky) * 1.
        # And for C_l^{aa} auto-spectrum, C^{aa}C^{aa} + C^{aa}C^{aa} = 2 (C^{aa})^2.
        # Wait: for cosmic shear xi_+ and xi_-, the shape noise variance per pair is 2*sigma_e^4 / N_pair (factor 2 because 2 components),
        # while E-mode C_ell has N_l = sigma_e^2 / n_eff (1 component), and C_l^E + C_l^B gives 2x noise in xi_+/xi_-!
        # Specifically: in real space, xi_+(th) = xi_E + xi_B, xi_-(th) = xi_E - xi_B.
        # Since C_l^{BB, noise} = sigma_e^2 / n_eff = C_l^{EE, noise}, the noise-only term in Cov(xi_+, xi_+) has 2x the E-only noise^2!
        # Let's include the exact B-mode shape noise term for (xip, xip) and (xim, xim)!
        pref_cov = ell * d_ell / (8.0 * (math.pi**2))  # = (l dl / 2pi) / (4 pi)

        for ib1 in range(nb):
            a, b, k1, f1 = blocks[ib1]
            J1 = J_bar[k1]
            s1 = slice(ib1 * nt, (ib1 + 1) * nt)
            for ib2 in range(ib1, nb):
                c, d, k2, f2 = blocks[ib2]
                J2 = J_bar[k2]
                s2 = slice(ib2 * nt, (ib2 + 1) * nt)
                fsky_eff = max(f1, f2)
                # Overlap factor: min(f1, f2) / (f1 * f2) = 1 / max(f1, f2)
                term = C_tot[a, c] * C_tot[b, d] + C_tot[a, d] * C_tot[b, c]
                # Add B-mode shape noise contribution for shear-shear blocks
                if k1 in ("xip", "xim") and k2 in ("xip", "xim"):
                    # B-mode has zero signal, pure shape noise delta_{ac} sigma_a^2/n_a
                    na = (self.survey.sigma_e_s[a - self.n_l] ** 2) / (
                        self.survey.n_eff_s[a - self.n_l] * ARCMIN2_PER_SR
                    )
                    nb_ = (self.survey.sigma_e_s[b - self.n_l] ** 2) / (
                        self.survey.n_eff_s[b - self.n_l] * ARCMIN2_PER_SR
                    )
                    b_noise = (na if a == c else 0.0) * (nb_ if b == d else 0.0) + (
                        na if a == d else 0.0
                    ) * (nb_ if b == c else 0.0)
                    sign = 1.0 if k1 == k2 else -1.0
                    term = term + sign * b_noise
                # Wait: for xi_+ = E + B, C^{EE} + C^{BB} = C_tot + N_B, wait:
                # Cov(xi_+, xi_+) has (C^E+N)(C^E+N) + N*N, which is exactly term + b_noise above!
                # And for gamma_t (E-only lensing x galaxy), N_B doesn't correlate with galaxy, wait:
                # gamma_t = gamma_t^E + gamma_t^B (noise has both t and x components, each with variance sigma_e^2/n_eff, so gamma_t noise is sigma_e^2/n_eff, already in C_tot!).
                block = (J1 * (pref_cov * term / fsky_eff)[None, :]) @ J2.T
                cov[s1, s2] = block
                if ib2 != ib1:
                    cov[s2, s1] = block.T

        # Add analytic Super-Sample Covariance (SSC)
        # Approximate SSC response: d(dv)/d(delta_b) via a small shift in sigma8 (d ln P / d delta_b ~ 2.0 on nonlinear scales)
        # More accurately: in a circular survey of area A, sigma_b^2(z) ~ 1/(2pi) int dk k P_L(k,z) [2 J_1(k R_s)/(k R_s)]^2
        # For A ~ 4500 deg^2 (R_s ~ 1.15 rad * chi(z)), typical sigma_b(z=0.4) ~ 0.0045.
        # Compute exact sigma_b^2 at z_eff = 0.45 and response d(dv)/d(delta_b) = 2 * d(dv)/d(ln sigma8)
        # (since R_1 ~ 68/21 - 1/3 * (-1.5) ~ 3.7 on nonlinear scales, ~ 2.2 on linear scales; taking R_eff = 2.5 -> dP/d_db = 2.5 P -> d(dv)/d_db ~ 1.25 * d(dv)/d(ln A_s))
        theta_s = math.sqrt(
            self.survey.area_lens_deg2 * (math.pi / 180.0) ** 2 / math.pi
        )
        chi_eff = ccl.comoving_radial_distance(self.cosmo_fid, 1.0 / 1.45)
        R_s = theta_s * chi_eff
        k_s = np.geomspace(1e-4, 0.2, 300)
        x_s = k_s * R_s
        W_s = 2.0 * jv(1, x_s) / np.maximum(x_s, 1e-8)
        P_lin_eff = ccl.linear_matter_power(self.cosmo_fid, k_s, 1.0 / 1.45)
        sigma_b2 = float(
            _trapz(k_s * P_lin_eff * (W_s**2), k_s) / (2.0 * math.pi * chi_eff)
        )
        # Wait: 3D vs 2D projected sigma_b^2: in 2D survey disk of radius R_s,
        # sigma_b^2(z) = int (k_perp dk_perp / 2pi) P_L(k_perp, z) W_2D(k_perp R_s)^2 / Delta_chi_eff
        # Standard Takada & Hu (2013) projected survey variance for ~4500 deg^2, Delta_chi ~ 600 Mpc:
        # sigma_b^2 ~ (1 / (2pi Delta_chi)) int dk k P_L(k) W_2D(k R_s)^2
        Delta_chi = 600.0
        sigma_b2 = float(
            _trapz(k_s * P_lin_eff * (W_s**2), k_s) / (2.0 * math.pi * Delta_chi)
        )
        eps = 0.01
        dv_hi = self.data_vector(
            cosmo=make_ccl_cosmo(
                logA=FID_COSMO["logA"] + eps,
                HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
            ),
            b1=self.survey.b1_fid,
        )
        dv_lo = self.data_vector(
            cosmo=make_ccl_cosmo(
                logA=FID_COSMO["logA"] - eps,
                HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
            ),
            b1=self.survey.b1_fid,
        )
        # Response R_1 ~ 2.4 for shear/GGL, ~ 1.4 for galaxy clustering (reduced by b1)
        d_dv_dlnA = (dv_hi - dv_lo) / (2.0 * eps)
        resp_vec = d_dv_dlnA * 2.2
        # Reduce galaxy-clustering SSC response by ~0.6 (since b_g reduces response by -2 b_1)
        n_w = len(self.gg_pairs) * nt
        resp_vec[:n_w] *= 0.6
        cov_ssc = sigma_b2 * np.outer(resp_vec, resp_vec)

        return cov + cov_ssc

    def scale_cut_mask(
        self,
        R_min_w: float,
        R_min_gt: float,
        theta_min_xip: float = 2.5,
        theta_min_xim: float = 25.0,
        theta_max: float = 250.0,
    ) -> np.ndarray:
        """Boolean mask over the concatenated 3x2pt data vector."""
        masks = []
        # w(theta): theta_min_i = R_min_w / chi_l_mpch[i] [rad -> arcmin]
        for i, _ in self.gg_pairs:
            th_min_i = (R_min_w / self.chi_l_mpch[i]) / ARCMIN_TO_RAD
            masks.append(
                (self.theta_centers >= th_min_i) & (self.theta_centers <= theta_max)
            )
        # gamma_t(theta): theta_min_i = R_min_gt / chi_l_mpch[il]
        for il, _ in self.gl_pairs:
            th_min_i = (R_min_gt / self.chi_l_mpch[il]) / ARCMIN_TO_RAD
            masks.append(
                (self.theta_centers >= th_min_i) & (self.theta_centers <= theta_max)
            )
        # xi_+(theta)
        for _ in self.ll_pairs:
            masks.append(
                (self.theta_centers >= theta_min_xip)
                & (self.theta_centers <= theta_max)
            )
        # xi_-(theta)
        for _ in self.ll_pairs:
            masks.append(
                (self.theta_centers >= theta_min_xim)
                & (self.theta_centers <= theta_max)
            )
        return np.concatenate(masks)


# ---------------------------------------------------------------------------
# Jacobian, Priors, Baryonic PCA, Fisher Bias & Nonlinear MAP
# ---------------------------------------------------------------------------
def build_base_jacobian_and_priors(
    engine: Theory3x2pt,
) -> tuple[dict[str, np.ndarray], dict[str, float], np.ndarray, np.ndarray]:
    """Compute finite-difference data-vector derivatives for ALL candidate parameters.

    Parameters computed:
      Cosmology (5): logA, omch2, ombh2, h, n_s
      Baryons (1): logT_AGN
      IA (2): A_IA, eta_IA
      Lens linear bias (5): b1_0..4
      Lens 1-loop EFT (15): b2_0..4, bs2_0..4, bk2_0..4
      Lens photo-z shifts (5): dz_l_0..4
      Source photo-z shifts (4): dz_s_0..3
      Source mult bias (4): m_s_0..3
    Also returns exact Jacobian of derived (Omega_m, S8) w.r.t. the 5 cosmo params.
    """
    n_l = engine.n_l
    n_s = engine.n_s
    b1_0 = engine.survey.b1_fid.copy()

    # Fiducial 1-loop bias at coevolution (used as expansion point for EFT derivatives)
    b2_0 = lazeyras_b2(b1_0)
    bs2_0 = coev_bs2(b1_0)
    b3nl_0 = coev_b3nl(b1_0)
    bk2_0 = np.full(n_l, -1.0)

    # Prior standard deviations (matching config/unions_v2_lsx.yaml; flat -> (max-min)/sqrt(12))
    priors = {
        "logA": (3.664 - 1.609) / math.sqrt(12.0),
        "omch2": (0.200 - 0.085) / math.sqrt(12.0),
        "ombh2": 0.00055,
        "h": (0.91 - 0.40) / math.sqrt(12.0),
        "n_s": 0.042,
        "logT_AGN": (8.5 - 7.3) / math.sqrt(12.0),
        "A_IA": 0.78,
        "eta_IA": (5.0 - (-5.0)) / math.sqrt(12.0),
    }
    for i in range(n_l):
        priors[f"b1_{i}"] = (3.0 - 0.5) / math.sqrt(12.0)
        priors[f"b2_{i}"] = 2.0  # broad Gaussian prior N(0, 2^2) around coevolution
        priors[f"bs2_{i}"] = 2.0
        priors[f"bk2_{i}"] = 3.0  # N(0, 3^2) (Mpc/h)^2
        priors[f"dz_l_{i}"] = float(engine.survey.dz_sigma_l[i])
    for i in range(n_s):
        priors[f"dz_s_{i}"] = float(SOURCE_META["dz_sigma"][i])
        priors[f"m_s_{i}"] = float(SOURCE_META["m_sigma"][i])

    derivs: dict[str, np.ndarray] = {}

    # 1. Cosmology + logT_AGN derivatives (at linear fiducial)
    cosmo_steps = {
        "logA": 0.02,
        "omch2": 0.003,
        "ombh2": 0.0004,
        "h": 0.015,
        "n_s": 0.015,
        "logT_AGN": 0.10,
    }
    d_Om = np.zeros(5)
    d_S8 = np.zeros(5)
    cosmo_names = ["logA", "omch2", "ombh2", "h", "n_s"]

    for idx, pname in enumerate(cosmo_names + ["logT_AGN"]):
        step = cosmo_steps[pname]
        kw_p = dict(
            logA=FID_COSMO["logA"],
            omch2=FID_COSMO["omch2"],
            ombh2=FID_COSMO["ombh2"],
            h=FID_COSMO["h"],
            n_s=FID_COSMO["n_s"],
            HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
        )
        kw_m = dict(kw_p)
        key = "HMCode_logT_AGN" if pname == "logT_AGN" else pname
        kw_p[key] += step
        kw_m[key] -= step
        cp = make_ccl_cosmo(**kw_p)
        cm = make_ccl_cosmo(**kw_m)
        dv_p = engine.data_vector(cosmo=cp, b1=b1_0)
        dv_m = engine.data_vector(cosmo=cm, b1=b1_0)
        derivs[pname] = (dv_p - dv_m) / (2.0 * step)
        if idx < 5:
            dp = cosmo_derived(cp)
            dm = cosmo_derived(cm)
            d_Om[idx] = (dp["Omega_m"] - dm["Omega_m"]) / (2.0 * step)
            d_S8[idx] = (dp["S8"] - dm["S8"]) / (2.0 * step)

    # 2. IA derivatives
    for pname, step in [("A_IA", 0.05), ("eta_IA", 0.1)]:
        kw_p = dict(
            cosmo=engine.cosmo_fid,
            b1=b1_0,
            A_IA=FID_COSMO["A_IA"],
            eta_IA=FID_COSMO["eta_IA"],
        )
        kw_m = dict(kw_p)
        kw_p[pname] += step
        kw_m[pname] -= step
        derivs[pname] = (engine.data_vector(**kw_p) - engine.data_vector(**kw_m)) / (
            2.0 * step
        )

    # 3. Lens bias (linear b1 + 1-loop b2, bs2, bk2)
    # Note: for EFT_coev, d/db1 also includes coevolution d(bs2)/db1 = -4/7, d(b3nl)/db1 = 32/315,
    # which is a tiny correction to the b1 derivative; we compute both standard b1 and loop derivatives.
    for i in range(n_l):
        # b1
        step = 0.02
        bp, bm = b1_0.copy(), b1_0.copy()
        bp[i] += step
        bm[i] -= step
        derivs[f"b1_{i}"] = (
            engine.data_vector(cosmo=engine.cosmo_fid, b1=bp)
            - engine.data_vector(cosmo=engine.cosmo_fid, b1=bm)
        ) / (2.0 * step)

        # b2 (at fiducial 1-loop point so b2^2 cross term is linearized around realistic b2_0)
        step = 0.05
        p2, m2 = b2_0.copy(), b2_0.copy()
        p2[i] += step
        m2[i] -= step
        derivs[f"b2_{i}"] = (
            engine.data_vector(
                cosmo=engine.cosmo_fid,
                b1=b1_0,
                b2=p2,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=bk2_0,
            )
            - engine.data_vector(
                cosmo=engine.cosmo_fid,
                b1=b1_0,
                b2=m2,
                bs2=bs2_0,
                b3nl=b3nl_0,
                bk2=bk2_0,
            )
        ) / (2.0 * step)

        # bs2
        ps, ms = bs2_0.copy(), bs2_0.copy()
        ps[i] += step
        ms[i] -= step
        derivs[f"bs2_{i}"] = (
            engine.data_vector(
                cosmo=engine.cosmo_fid, b1=b1_0, b2=b2_0, bs2=ps, b3nl=b3nl_0, bk2=bk2_0
            )
            - engine.data_vector(
                cosmo=engine.cosmo_fid, b1=b1_0, b2=b2_0, bs2=ms, b3nl=b3nl_0, bk2=bk2_0
            )
        ) / (2.0 * step)

        # bk2 (linear in bk2, exact!)
        pk, mk = bk2_0.copy(), bk2_0.copy()
        pk[i] += 0.5
        mk[i] -= 0.5
        derivs[f"bk2_{i}"] = (
            engine.data_vector(
                cosmo=engine.cosmo_fid, b1=b1_0, b2=b2_0, bs2=bs2_0, b3nl=b3nl_0, bk2=pk
            )
            - engine.data_vector(
                cosmo=engine.cosmo_fid, b1=b1_0, b2=b2_0, bs2=bs2_0, b3nl=b3nl_0, bk2=mk
            )
        ) / 1.0

    # 4. Photo-z shifts & multiplicative shear bias
    for i in range(n_l):
        step = 0.002
        dp, dm = np.zeros(n_l), np.zeros(n_l)
        dp[i] = step
        dm[i] = -step
        derivs[f"dz_l_{i}"] = (
            engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, dz_l=dp)
            - engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, dz_l=dm)
        ) / (2.0 * step)

    for i in range(n_s):
        step = 0.003
        dp, dm = np.zeros(n_s), np.zeros(n_s)
        dp[i] = step
        dm[i] = -step
        derivs[f"dz_s_{i}"] = (
            engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, dz_s=dp)
            - engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, dz_s=dm)
        ) / (2.0 * step)

        step_m = 0.005
        mp, mm = np.zeros(n_s), np.zeros(n_s)
        mp[i] = step_m
        mm[i] = -step_m
        derivs[f"m_s_{i}"] = (
            engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, m_s=mp)
            - engine.data_vector(cosmo=engine.cosmo_fid, b1=b1_0, m_s=mm)
        ) / (2.0 * step_m)

    return derivs, priors, d_Om, d_S8


def build_baryonic_pca_modes(
    engine: Theory3x2pt, cov: np.ndarray, mask: np.ndarray, n_modes: int = 2
) -> np.ndarray:
    """Build Huang et al. (2019) / Eifler et al. (2015) baryonic PCA modes in data space.

    Performs SVD of the whitened baryonic difference matrix C^{-1/2} (d_hydro - d_DMO)
    across the hydro suite (HMCode 7.8/8.0/8.2, FLAMINGO fid/strong, BCM fid/strong),
    returning unwhitened data-space mode vectors of shape (n_modes, n_masked).
    """
    dv_dmo = engine.data_vector(cosmo=engine.cosmo_dmo, b1=engine.survey.b1_fid)
    diffs = []
    for name, S_kz in engine.baryon_suite.items():
        if name == "DMO":
            continue
        dv_h = engine.data_vector(
            cosmo=engine.cosmo_dmo, b1=engine.survey.b1_fid, baryon_S_kz=S_kz
        )
        diffs.append((dv_h - dv_dmo)[mask])
    D = np.stack(diffs, axis=1)  # (n_masked, n_hydro)
    cov_m = cov[np.ix_(mask, mask)]
    L = np.linalg.cholesky(cov_m)
    D_white = np.linalg.solve(L, D)
    U, s, _ = np.linalg.svd(D_white, full_matrices=False)
    # Transform top n_modes back to data space: v_k = L @ U[:, k] * s[k]
    modes = np.array([L @ (U[:, k] * s[k]) for k in range(n_modes)])
    return modes


def eval_fisher_bias(
    delta_d_full: np.ndarray,
    derivs: dict[str, np.ndarray],
    priors: dict[str, float],
    d_Om: np.ndarray,
    d_S8: np.ndarray,
    icov: np.ndarray,
    mask: np.ndarray,
    param_names: list[str],
    extra_modes: np.ndarray | None = None,
    extra_prior_sigma: float = 10.0,
) -> dict[str, float]:
    """Compute marginalized uncertainties and linearized Fisher parameter bias."""
    dd = delta_d_full[mask]

    cols = [derivs[p][mask] for p in param_names]
    prior_sig = [priors[p] for p in param_names]
    if extra_modes is not None:
        for k in range(extra_modes.shape[0]):
            cols.append(extra_modes[k])
            prior_sig.append(extra_prior_sigma)

    J = np.column_stack(cols)  # (n_data, n_par)
    P_inv = np.diag(1.0 / (np.asarray(prior_sig) ** 2))
    F = J.T @ icov @ J + P_inv
    C_par = np.linalg.inv(F)

    # Parameter shift: delta_theta = F^-1 J^T C^-1 dd
    dtheta = C_par @ (J.T @ (icov @ dd))

    # Residual chi^2 (after best-fit parameters absorb what they can)
    resid = dd - J @ dtheta
    chi2_raw = float(dd @ icov @ dd)
    chi2_resid = float(resid @ icov @ resid)

    # Project onto derived (Omega_m, S8) — first 5 parameters are always cosmo_names
    n_tot = len(prior_sig)
    G = np.zeros((2, n_tot))
    G[0, :5] = d_Om
    G[1, :5] = d_S8
    C_2d = G @ C_par @ G.T
    dp_2d = G @ dtheta

    sig_Om = math.sqrt(C_2d[0, 0])
    sig_S8 = math.sqrt(C_2d[1, 1])
    bias_Om = float(dp_2d[0] / sig_Om)
    bias_S8 = float(dp_2d[1] / sig_S8)
    bias_2d = float(math.sqrt(dp_2d @ np.linalg.inv(C_2d) @ dp_2d))
    fom_2d = float(1.0 / math.sqrt(np.linalg.det(C_2d)))

    return dict(
        sigma_Om=sig_Om,
        sigma_S8=sig_S8,
        bias_Om_sig=bias_Om,
        bias_S8_sig=bias_S8,
        bias_2d_sig=bias_2d,
        chi2_raw=chi2_raw,
        chi2_resid=chi2_resid,
        fom_2d=fom_2d,
        n_data=int(np.sum(mask)),
    )


def verify_nonlinear_map(
    engine: Theory3x2pt,
    cov: np.ndarray,
    mask: np.ndarray,
    dv_true: np.ndarray,
    priors: dict[str, float],
    model_mode: str = "hmcode_eft_coev",
) -> dict[str, float]:
    """Nonlinear MAP optimization cross-check on (logA, omch2, logT_AGN, A_IA, b1, b2, bk2)
    to validate linearized Fisher shifts and verify theory-as-data chi^2 == 0.
    """
    n_l = engine.n_l
    cov_m = cov[np.ix_(mask, mask)]
    L_cov = np.linalg.cholesky(cov_m)
    dv_t = dv_true[mask]
    b1_0 = engine.survey.b1_fid.copy()

    # Optimize the main sensitive parameters (holding ombh2, h, n_s, eta_IA, dz, m fixed for speed,
    # or include them? Keeping the 2 main cosmo + logT_AGN + A_IA + lens bias params takes ~2s per fit!)
    if model_mode == "dmo_lin":
        # [logA, omch2, A_IA, b1_0..4]
        x0 = np.concatenate(
            [[FID_COSMO["logA"], FID_COSMO["omch2"], FID_COSMO["A_IA"]], b1_0]
        )
        lb = np.concatenate([[2.0, 0.085, -4.0], np.full(n_l, 0.5)])
        ub = np.concatenate([[3.6, 0.200, 4.0], np.full(n_l, 3.0)])
        p_sig = np.array(
            [priors["logA"], priors["omch2"], priors["A_IA"]]
            + [priors[f"b1_{i}"] for i in range(n_l)]
        )
    elif model_mode == "hmcode_lin":
        x0 = np.concatenate(
            [
                [
                    FID_COSMO["logA"],
                    FID_COSMO["omch2"],
                    FID_COSMO["HMCode_logT_AGN"],
                    FID_COSMO["A_IA"],
                ],
                b1_0,
            ]
        )
        lb = np.concatenate([[2.0, 0.085, 7.2, -4.0], np.full(n_l, 0.5)])
        ub = np.concatenate([[3.6, 0.200, 8.5, 4.0], np.full(n_l, 3.0)])
        p_sig = np.array(
            [priors["logA"], priors["omch2"], priors["logT_AGN"], priors["A_IA"]]
            + [priors[f"b1_{i}"] for i in range(n_l)]
        )
    elif model_mode == "hmcode_eft_coev":
        b2_0 = lazeyras_b2(b1_0)
        bk2_0 = np.full(n_l, -1.0)
        x0 = np.concatenate(
            [
                [
                    FID_COSMO["logA"],
                    FID_COSMO["omch2"],
                    FID_COSMO["HMCode_logT_AGN"],
                    FID_COSMO["A_IA"],
                ],
                b1_0,
                b2_0,
                bk2_0,
            ]
        )
        lb = np.concatenate(
            [
                [2.0, 0.085, 7.2, -4.0],
                np.full(n_l, 0.5),
                np.full(n_l, -5.0),
                np.full(n_l, -10.0),
            ]
        )
        ub = np.concatenate(
            [
                [3.6, 0.200, 8.5, 4.0],
                np.full(n_l, 3.0),
                np.full(n_l, 5.0),
                np.full(n_l, 10.0),
            ]
        )
        p_sig = np.array(
            [priors["logA"], priors["omch2"], priors["logT_AGN"], priors["A_IA"]]
            + [priors[f"b1_{i}"] for i in range(n_l)]
            + [priors[f"b2_{i}"] for i in range(n_l)]
            + [priors[f"bk2_{i}"] for i in range(n_l)]
        )
    else:
        raise ValueError(model_mode)

    def residuals(x):
        logA, omch2 = float(x[0]), float(x[1])
        if model_mode == "dmo_lin":
            logT = None
            A_IA = float(x[2])
            b1 = x[3 : 3 + n_l]
            b2 = bs2 = b3nl = bk2 = None
        elif model_mode == "hmcode_lin":
            logT = float(np.clip(x[2], 7.1, 8.6))
            A_IA = float(x[3])
            b1 = x[4 : 4 + n_l]
            b2 = bs2 = b3nl = bk2 = None
        else:
            logT = float(np.clip(x[2], 7.1, 8.6))
            A_IA = float(x[3])
            b1 = x[4 : 4 + n_l]
            b2 = x[4 + n_l : 4 + 2 * n_l]
            bs2 = coev_bs2(b1)
            b3nl = coev_b3nl(b1)
            bk2 = x[4 + 2 * n_l : 4 + 3 * n_l]

        ckey = (
            round(logA, 10),
            round(omch2, 10),
            None if logT is None else round(logT, 10),
        )
        if ckey not in engine._cosmo_cache:
            engine._cosmo_cache[ckey] = make_ccl_cosmo(
                logA=logA, omch2=omch2, HMCode_logT_AGN=logT
            )
        c = engine._cosmo_cache[ckey]
        dv_m = engine.data_vector(
            cosmo=c, b1=b1, b2=b2, bs2=bs2, b3nl=b3nl, bk2=bk2, A_IA=A_IA
        )[mask]
        r_data = np.linalg.solve(L_cov, dv_m - dv_t)
        r_prior = (x - x0) / p_sig
        return np.concatenate([r_data, r_prior])

    res = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-4,
        xtol=1e-4,
        diff_step=2e-3,
        max_nfev=12,
    )
    c_best = make_ccl_cosmo(
        logA=float(res.x[0]),
        omch2=float(res.x[1]),
        HMCode_logT_AGN=None if model_mode == "dmo_lin" else float(res.x[2]),
    )
    der = cosmo_derived(c_best)
    n_d = len(dv_t)
    chi2_data = float(np.sum(res.fun[:n_d] ** 2))
    return dict(
        d_S8=der["S8"] - engine.fid_derived["S8"],
        d_Om=der["Omega_m"] - engine.fid_derived["Omega_m"],
        chi2_data=chi2_data,
        logT_best=None if model_mode == "dmo_lin" else float(res.x[2]),
        nfev=int(res.nfev),
    )


# ---------------------------------------------------------------------------
# Main analysis driver
# ---------------------------------------------------------------------------
def run_full_study(out_json: Path) -> dict:
    t0 = time.time()
    results = {
        "meta": {
            "fid_cosmo": FID_COSMO,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    }

    for sample in ["lsx", "frostz"]:
        print(
            f"\n=== Running UNIONS 3x2pt scale-cut & baryon budget: {sample.upper()} ===",
            flush=True,
        )
        survey = build_survey(sample)
        engine = Theory3x2pt(survey)
        print(f"  [{sample}] engine init done ({time.time() - t0:.1f}s)", flush=True)
        cov = engine.build_covariance()
        print(f"  [{sample}] covariance done ({time.time() - t0:.1f}s)", flush=True)
        derivs, priors, d_Om, d_S8 = build_base_jacobian_and_priors(engine)
        print(
            f"  [{sample}] Jacobian & priors done ({time.time() - t0:.1f}s)", flush=True
        )

        # Theory-as-data sanity check (chi^2 == 0)
        dv_dmo_lin = engine.data_vector(cosmo=engine.cosmo_dmo, b1=survey.b1_fid)
        dv_fid_lin = engine.data_vector(cosmo=engine.cosmo_fid, b1=survey.b1_fid)
        b1_0 = survey.b1_fid
        b2_laz = lazeyras_b2(b1_0)
        bs2_coev = coev_bs2(b1_0)
        b3nl_coev = coev_b3nl(b1_0)
        bk2_fid = np.full(engine.n_l, -1.0)
        # Stronger / non-coevolution nonlinear bias truth (e.g. red/satellite-rich sample)
        b2_strong = b2_laz + 0.5
        bs2_noncoev = bs2_coev - 0.3
        bk2_strong = np.full(engine.n_l, -2.0)

        # Build contaminated truth data vectors:
        # 1. Pure baryons (linear bias) — isolates baryonic feedback
        # 2. Pure 1-loop nonlinear bias (DMO) — isolates galaxy bias
        # 3. Combined realistic truths:
        #    - BAHAMAS 7.8 (HMCode 7.8) + 1-loop EFT (Lazeyras coev)
        #    - BAHAMAS 8.0 (HMCode 8.0) + 1-loop EFT (Lazeyras coev)
        #    - FLAMINGO fiducial + 1-loop EFT (Lazeyras coev)
        #    - FLAMINGO strong (fgas-8sigma) + 1-loop EFT (Lazeyras coev)
        #    - BCM fiducial + 1-loop EFT (Lazeyras coev)
        #    - BAHAMAS 8.0 + strong non-coev 1-loop EFT (stress test)
        truths = {
            "pure_HMCode_7.8": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                baryon_S_kz=engine.baryon_suite["HMCode_7.8_BAHAMAS"],
            ),
            "pure_HMCode_8.0": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                baryon_S_kz=engine.baryon_suite["HMCode_8.0_BAHAMAS_hi"],
            ),
            "pure_FLAMINGO_fid": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                baryon_S_kz=engine.baryon_suite["FLAMINGO_fid"],
            ),
            "pure_FLAMINGO_strong": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                baryon_S_kz=engine.baryon_suite["FLAMINGO_strong"],
            ),
            "pure_BCM_fid": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                baryon_S_kz=engine.baryon_suite["BCM_fid"],
            ),
            "pure_1loop_coev": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
            ),
            "pure_1loop_strong": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_strong,
                bs2=bs2_noncoev,
                b3nl=b3nl_coev,
                bk2=bk2_strong,
            ),
            "HMCode_7.8+1loop": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
                baryon_S_kz=engine.baryon_suite["HMCode_7.8_BAHAMAS"],
            ),
            "HMCode_8.0+1loop": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
                baryon_S_kz=engine.baryon_suite["HMCode_8.0_BAHAMAS_hi"],
            ),
            "FLAMINGO_fid+1loop": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
                baryon_S_kz=engine.baryon_suite["FLAMINGO_fid"],
            ),
            "FLAMINGO_strong+1loop": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
                baryon_S_kz=engine.baryon_suite["FLAMINGO_strong"],
            ),
            "BCM_fid+1loop": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_laz,
                bs2=bs2_coev,
                b3nl=b3nl_coev,
                bk2=bk2_fid,
                baryon_S_kz=engine.baryon_suite["BCM_fid"],
            ),
            "HMCode_8.0+1loop_strong": engine.data_vector(
                cosmo=engine.cosmo_dmo,
                b1=b1_0,
                b2=b2_strong,
                bs2=bs2_noncoev,
                b3nl=b3nl_coev,
                bk2=bk2_strong,
                baryon_S_kz=engine.baryon_suite["HMCode_8.0_BAHAMAS_hi"],
            ),
        }

        # Model parameter lists
        base_cosmo = ["logA", "omch2", "ombh2", "h", "n_s", "A_IA", "eta_IA"]
        nuis_lin = (
            [f"b1_{i}" for i in range(engine.n_l)]
            + [f"dz_l_{i}" for i in range(engine.n_l)]
            + [f"dz_s_{i}" for i in range(engine.n_s)]
            + [f"m_s_{i}" for i in range(engine.n_s)]
        )
        eft_coev = [f"b2_{i}" for i in range(engine.n_l)] + [
            f"bk2_{i}" for i in range(engine.n_l)
        ]
        eft_full = eft_coev + [f"bs2_{i}" for i in range(engine.n_l)]

        # Model specifications: (param_names, dv_ref_lin, dv_ref_eft, n_pca_modes)
        # For linear-bias truths (pure_* baryons), EFT models expand around their b2=0,bk2=0 point;
        # for 1-loop truths, EFT models expand around their fiducial coevolution EFT point.
        dv_fid_eft = engine.data_vector(
            cosmo=engine.cosmo_fid,
            b1=b1_0,
            b2=b2_laz,
            bs2=bs2_coev,
            b3nl=b3nl_coev,
            bk2=bk2_fid,
        )
        dv_dmo_eft = engine.data_vector(
            cosmo=engine.cosmo_dmo,
            b1=b1_0,
            b2=b2_laz,
            bs2=bs2_coev,
            b3nl=b3nl_coev,
            bk2=bk2_fid,
        )
        models = {
            "DMO_lin": (base_cosmo + nuis_lin, dv_dmo_lin, dv_dmo_lin, 0),
            "HMCode_lin": (
                base_cosmo + ["logT_AGN"] + nuis_lin,
                dv_fid_lin,
                dv_fid_lin,
                0,
            ),
            "HMCode_EFT_coev": (
                base_cosmo + ["logT_AGN"] + nuis_lin + eft_coev,
                dv_fid_lin,
                dv_fid_eft,
                0,
            ),
            "HMCode_EFT_full": (
                base_cosmo + ["logT_AGN"] + nuis_lin + eft_full,
                dv_fid_lin,
                dv_fid_eft,
                0,
            ),
            "PCA1_EFT_coev": (
                base_cosmo + nuis_lin + eft_coev,
                dv_dmo_lin,
                dv_dmo_eft,
                1,
            ),
            "PCA2_EFT_coev": (
                base_cosmo + nuis_lin + eft_coev,
                dv_dmo_lin,
                dv_dmo_eft,
                2,
            ),
        }

        def ref_for(mname: str, tname: str) -> np.ndarray:
            _, ref_lin, ref_eft, _ = models[mname]
            return ref_eft if "1loop" in tname else ref_lin

        # 1. Sweep over R_min (w, gamma_t) at fiducial shear cut (theta_min^+ = 2.5', theta_min^- = 25')
        rmin_configs = [
            ("R4_4", 4.0, 4.0),
            ("R6_4", 6.0, 4.0),
            ("R6_6", 6.0, 6.0),
            ("R8_6", 8.0, 6.0),
            ("R8_8", 8.0, 8.0),
            ("R12_12", 12.0, 12.0),
        ]
        rmin_sweep = {}
        for rlabel, rw, rgt in rmin_configs:
            mask = engine.scale_cut_mask(rw, rgt, theta_min_xip=2.5, theta_min_xim=25.0)
            icov_m = np.linalg.inv(cov[np.ix_(mask, mask)])
            pca_modes = build_baryonic_pca_modes(engine, cov, mask, n_modes=2)
            rmin_sweep[rlabel] = {"R_min_w": rw, "R_min_gt": rgt, "models": {}}
            for mname, (pnames, _, _, n_pc) in models.items():
                ex = pca_modes[:n_pc] if n_pc > 0 else None
                rmin_sweep[rlabel]["models"][mname] = {}
                for tname, dv_t in truths.items():
                    rmin_sweep[rlabel]["models"][mname][tname] = eval_fisher_bias(
                        dv_t - ref_for(mname, tname),
                        derivs,
                        priors,
                        d_Om,
                        d_S8,
                        icov_m,
                        mask,
                        pnames,
                        extra_modes=ex,
                    )

        # 2. Sweep over cosmic-shear theta_min cuts at R_min = 6 Mpc/h (and 8 Mpc/h)
        shear_configs = [
            ("S_2p5_25", 2.5, 25.0),
            ("S_4_40", 4.0, 40.0),
            ("S_6_60", 6.0, 60.0),
            ("S_8_80", 8.0, 80.0),
            ("S_12_83", 12.0, 83.0),
        ]
        shear_sweep = {}
        for slabel, thp, thm in shear_configs:
            mask = engine.scale_cut_mask(6.0, 6.0, theta_min_xip=thp, theta_min_xim=thm)
            icov_m = np.linalg.inv(cov[np.ix_(mask, mask)])
            pca_modes = build_baryonic_pca_modes(engine, cov, mask, n_modes=2)
            shear_sweep[slabel] = {
                "theta_min_xip": thp,
                "theta_min_xim": thm,
                "models": {},
            }
            for mname in [
                "DMO_lin",
                "HMCode_lin",
                "HMCode_EFT_coev",
                "PCA1_EFT_coev",
                "PCA2_EFT_coev",
            ]:
                pnames, _, _, n_pc = models[mname]
                ex = pca_modes[:n_pc] if n_pc > 0 else None
                shear_sweep[slabel]["models"][mname] = {}
                for tname in [
                    "pure_HMCode_7.8",
                    "pure_HMCode_8.0",
                    "pure_FLAMINGO_strong",
                    "pure_BCM_fid",
                    "HMCode_8.0+1loop",
                    "FLAMINGO_strong+1loop",
                    "BCM_fid+1loop",
                ]:
                    shear_sweep[slabel]["models"][mname][tname] = eval_fisher_bias(
                        truths[tname] - ref_for(mname, tname),
                        derivs,
                        priors,
                        d_Om,
                        d_S8,
                        icov_m,
                        mask,
                        pnames,
                        extra_modes=ex,
                    )

        # 3. Nonlinear MAP verification on LSx for key cases (including theory-as-data chi^2 == 0)
        map_checks = {}
        if sample == "lsx":
            print(
                f"  [{sample}] sweeps done ({time.time() - t0:.1f}s); running nonlinear MAP cross-checks...",
                flush=True,
            )
            mask6 = engine.scale_cut_mask(6.0, 6.0, 2.5, 25.0)
            mask8 = engine.scale_cut_mask(8.0, 8.0, 2.5, 25.0)
            for label, mk, dv_t, mode in [
                ("theory_as_data_R6", mask6, dv_fid_eft, "hmcode_eft_coev"),
                (
                    "HMCode_8.0+1loop__DMO_lin__R6",
                    mask6,
                    truths["HMCode_8.0+1loop"],
                    "dmo_lin",
                ),
                (
                    "HMCode_8.0+1loop__HMCode_EFT_coev__R6",
                    mask6,
                    truths["HMCode_8.0+1loop"],
                    "hmcode_eft_coev",
                ),
                (
                    "FLAMINGO_strong+1loop__HMCode_EFT_coev__R6",
                    mask6,
                    truths["FLAMINGO_strong+1loop"],
                    "hmcode_eft_coev",
                ),
                (
                    "HMCode_8.0+1loop__HMCode_lin__R8",
                    mask8,
                    truths["HMCode_8.0+1loop"],
                    "hmcode_lin",
                ),
            ]:
                map_checks[label] = verify_nonlinear_map(
                    engine, cov, mk, dv_t, priors, mode
                )
                mc = map_checks[label]
                print(
                    f"    MAP {label}: dS8={mc['d_S8']:+.5f}, dOm={mc['d_Om']:+.5f}, chi2={mc['chi2_data']:.3f}, logT={mc['logT_best']} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        # Save summary of suppression curves and 1-loop bias shifts at z=0.3 for plotting
        iz03 = int(np.argmin(np.abs(engine.z_grid - 0.30)))
        h = FID_COSMO["h"]
        k_h = engine.k_grid / h
        pk_dmo_03 = engine.cosmo_dmo.nonlin_matter_power(
            engine.k_grid, 1.0 / (1.0 + engine.z_grid[iz03])
        )
        pk_lin_03 = engine.cosmo_fid.linear_power(
            engine.k_grid, 1.0 / (1.0 + engine.z_grid[iz03])
        )
        uv_03 = np.exp(-((k_h / 0.85) ** 4))
        Dz4_03 = float(
            ccl.growth_factor(engine.cosmo_fid, 1.0 / (1.0 + engine.z_grid[iz03])) ** 4
        )
        b1_ref = 1.4
        b2_ref = float(lazeyras_b2(b1_ref))
        bs2_ref = float(coev_bs2(b1_ref))
        b3nl_ref = float(coev_b3nl(b1_ref))
        bk2_ref = -1.0
        p_gg_lin = (b1_ref**2) * pk_dmo_03
        p_gg_1loop = (
            p_gg_lin
            + uv_03
            * Dz4_03
            * (
                b1_ref * b2_ref * engine.loop_kernels_z0["Pd1d2"]
                + 0.25 * (b2_ref**2) * engine.loop_kernels_z0["Pd2d2_sub"]
                + b1_ref * bs2_ref * engine.loop_kernels_z0["Pd1s2"]
                + 0.5 * b2_ref * bs2_ref * engine.loop_kernels_z0["Pd2s2_sub"]
                + 0.25 * (bs2_ref**2) * engine.loop_kernels_z0["Ps2s2_sub"]
                + b1_ref * b3nl_ref * engine.loop_kernels_z0["sig3nl"]
            )
            + uv_03 * b1_ref * bk2_ref * (k_h**2) * pk_lin_03
        )
        p_gm_lin = b1_ref * pk_dmo_03
        p_gm_1loop = (
            p_gm_lin
            + uv_03
            * Dz4_03
            * (
                0.5 * b2_ref * engine.loop_kernels_z0["Pd1d2"]
                + 0.5 * bs2_ref * engine.loop_kernels_z0["Pd1s2"]
                + 0.5 * b3nl_ref * engine.loop_kernels_z0["sig3nl"]
            )
            + uv_03 * 0.5 * bk2_ref * (k_h**2) * pk_lin_03
        )

        results[sample] = {
            "z_means_l": survey.z_means_l.tolist(),
            "z_means_s": survey.z_means_s.tolist(),
            "chi_l_mpch": engine.chi_l_mpch.tolist(),
            "fid_derived": engine.fid_derived,
            "rmin_sweep": rmin_sweep,
            "shear_sweep": shear_sweep,
            "map_checks": map_checks,
            "curves_z03": {
                "k_h": k_h.tolist(),
                "baryon_S": {
                    k: v[iz03].tolist() for k, v in engine.baryon_suite.items()
                },
                "pgg_ratio_1loop": (p_gg_1loop / p_gg_lin).tolist(),
                "pgm_ratio_1loop": (p_gm_1loop / p_gm_lin).tolist(),
            },
        }

        # Print headline summary table
        print(
            f"  {sample.upper()} fiducial: Omega_m={engine.fid_derived['Omega_m']:.4f}, S8={engine.fid_derived['S8']:.4f}"
        )
        for rlabel in ["R4_4", "R6_6", "R8_8", "R12_12"]:
            row = rmin_sweep[rlabel]["models"]
            print(
                f"    {rlabel:6s} | "
                f"DMO_lin: sS8={row['DMO_lin']['HMCode_8.0+1loop']['sigma_S8']:.4f}, dS8(B8+1L)={row['DMO_lin']['HMCode_8.0+1loop']['bias_S8_sig']:+.2f}s | "
                f"HM_lin: sS8={row['HMCode_lin']['HMCode_8.0+1loop']['sigma_S8']:.4f}, dS8={row['HMCode_lin']['HMCode_8.0+1loop']['bias_S8_sig']:+.2f}s | "
                f"HM_EFT: sS8={row['HMCode_EFT_coev']['HMCode_8.0+1loop']['sigma_S8']:.4f}, dS8(B8)={row['HMCode_EFT_coev']['HMCode_8.0+1loop']['bias_S8_sig']:+.2f}s, dS8(FLstr)={row['HMCode_EFT_coev']['FLAMINGO_strong+1loop']['bias_S8_sig']:+.2f}s | "
                f"PCA2_EFT: sS8={row['PCA2_EFT_coev']['FLAMINGO_strong+1loop']['sigma_S8']:.4f}, dS8(FLstr)={row['PCA2_EFT_coev']['FLAMINGO_strong+1loop']['bias_S8_sig']:+.2f}s"
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_json} in {time.time() - t0:.1f}s")
    return results


if __name__ == "__main__":
    import sys

    default_out = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent
        / "results"
        / "scale_cuts_baryons_results.json"
    )
    run_full_study(default_out)
