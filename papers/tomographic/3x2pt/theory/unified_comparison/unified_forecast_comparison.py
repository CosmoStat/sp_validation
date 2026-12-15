#!/usr/bin/env python3
"""Unified UNIONS 3x2pt Forecast Comparison Suite vs Planck CMB and DES Y6-like Benchmarks.

Assembles all audited UNIONS 3x2pt theory forecasts (Waves 1-3 on Midna) directly alongside
Planck (2018 PR3 & PR4 NPIPE) CMB and DES Y6 (published arXiv:2601.14559 & matched-methodology
Fisher) + KiDS-Legacy-like 3x2pt benchmarks on the exact same fiducial cosmology
(Omega_m = 0.3153, S_8 = 0.8317, w_0 = -1.0, w_a = 0.0, mu_0 = 0.0, Sigma_0 = 0.0).

Produces:
  - Machine-readable JSON summary (`unified_forecast_comparison.json`)
  - Markdown summary table (`unified_forecast_comparison.md`)
  - Three publication-grade figures (300 dpi):
      1. `fig1_lcdm_precision_ladder.png`: 3-panel horizontal whisker & FoM comparison
         of sigma(S_8), sigma(Omega_m), and FoM(Omega_m, S_8) vs Planck & DES Y6.
      2. `fig2_lcdm_om_s8_contours.png`: 2D 68%/95% (Omega_m, S_8) contour overlays
         centered on the same fiducial cosmology (Left: HMCode2020+EFT extensions;
         Right: baryon-safe PCA2 recovery via peaks/wavelets and 6x2pt CMB lensing).
      3. `fig3_beyond_lcdm_vs_planck_desy6.png`: 3-panel Beyond-LCDM comparison
         for (w_0, w_a), sum(m_nu), and modified gravity (mu_0, Sigma_0).

Usage:
    python unified_forecast_comparison.py --out ./results
    python unified_forecast_comparison.py --out ./results --verify-sources
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# ---------------------------------------------------------------------------
# Shared Planck 2018 fiducial cosmology (blinded common center for all plots)
# ---------------------------------------------------------------------------
FIDUCIAL_COSMO = {
    "omega_m": 0.3153,
    "S_8": 0.8317,
    "w0": -1.0,
    "wa": 0.0,
    "sum_mnu_eV": 0.06,
    "mu0": 0.0,
    "Sigma0": 0.0,
}

# 68.27% and 95.45% 2D Gaussian delta-chi2 scaling radii
CHI2_68_2D = math.sqrt(2.295748928898636)
CHI2_95_2D = math.sqrt(6.180074306244173)


@dataclass(frozen=True)
class LCDMForecast:
    """Single flat-LCDM (Omega_m, S_8) forecast entry with full provenance."""

    key: str
    label: str
    short_label: str
    group: str  # "benchmark" | "unions_hmcode" | "unions_pca2"
    sigma_s8: float
    sigma_om: float
    fom_om_s8: float
    corr_om_s8: float
    model_spec: str
    provenance: str


@dataclass(frozen=True)
class W0WaForecast:
    """Flat w0-waCDM (w_0, w_a) forecast entry."""

    key: str
    label: str
    group: str  # "standalone" | "plus_planck_desi"
    sigma_w0: float
    sigma_wa: float
    fom_w0wa: float
    corr_w0_wa: float
    provenance: str


@dataclass(frozen=True)
class MnuForecast:
    """Flat LCDM + sum(m_nu) forecast entry."""

    key: str
    label: str
    group: str  # "primary_cmb" | "with_cmb_lensing"
    sigma_mnu_mev: float
    sigma_s8: float
    provenance: str


@dataclass(frozen=True)
class MGForecast:
    """Scale-independent modified gravity (mu_0, Sigma_0) forecast entry."""

    key: str
    label: str
    group: str  # "self_contained" | "desi_rsd_parity"
    sigma_mu0: float
    sigma_sigma0: float
    fom_mu0_sigma0: float
    corr_mu0_sigma0: float
    provenance: str


def build_lcdm_catalog() -> list[LCDMForecast]:
    """Audited flat-LCDM (Omega_m, S_8) benchmarks and UNIONS 3x2pt forecasts."""
    return [
        # --- External Benchmarks ---
        LCDMForecast(
            key="planck_pr4_lens",
            label="Planck PR4 CMB (HiLLiPoP + lensing)",
            short_label="Planck PR4 + lens",
            group="benchmark",
            sigma_s8=0.0100,
            sigma_om=0.0061,
            fom_om_s8=32578.0,
            corr_om_s8=0.864,
            model_spec="Published PR4 TT+TE+EE+lowE+PR4 lensing (Tristram+24, A&A 682, A37)",
            provenance="Tristram et al. (2024) Table 3; r=+0.864 from CAMB CMB+lensing Fisher",
        ),
        LCDMForecast(
            key="planck_2018_pr4_fisher",
            label="Planck 2018/PR4 CMB (+lensing, Fisher)",
            short_label="Planck 18/PR4 (+lens)",
            group="benchmark",
            sigma_s8=0.01125,
            sigma_om=0.00670,
            fom_om_s8=26362.5,
            corr_om_s8=0.864,
            model_spec="Matched CAMB Fisher: Chen+19 TTTEEE+lowE + 2.5% PR4 lensing",
            provenance="beyond_lcdm_extensions/external_priors.py (flat LCDM projection)",
        ),
        LCDMForecast(
            key="planck_2018_pub",
            label="Planck 2018 CMB (TT+TE+EE+lensing)",
            short_label="Planck 2018 + lens",
            group="benchmark",
            sigma_s8=0.0130,
            sigma_om=0.0073,
            fom_om_s8=20942.0,
            corr_om_s8=0.864,
            model_spec="Published Planck 2018 VI Table 2 (Plik TT,TE,EE+lowE+lensing)",
            provenance="Planck 2018 VI (arXiv:1807.06209) Table 2",
        ),
        LCDMForecast(
            key="planck_2018_prim",
            label="Planck 2018 primary (TT+TE+EE, no lens)",
            short_label="Planck 2018 primary",
            group="benchmark",
            sigma_s8=0.01652,
            sigma_om=0.00844,
            fom_om_s8=17539.0,
            corr_om_s8=0.912,
            model_spec="Matched CAMB Fisher: Chen+19 TTTEEE+lowE (matches Planck18 VI 0.016/0.0084)",
            provenance="beyond_lcdm_extensions/external_priors.py (flat LCDM projection)",
        ),
        LCDMForecast(
            key="des_y6_matched",
            label="DES Y6-like 3x2pt (matched Fisher)",
            short_label="DES Y6-like (Fisher)",
            group="benchmark",
            sigma_s8=0.01167,
            sigma_om=0.01918,
            fom_om_s8=5210.5,
            corr_om_s8=-0.515,
            model_spec="4500 deg^2, n_eff=8.0, 6 MagLim-like lenses, HMCode2020 + NLA",
            provenance="beyond_lcdm_extensions/external_priors.py (matched CAMB engine)",
        ),
        LCDMForecast(
            key="des_y6_pub",
            label="DES Y6 3x2pt (published, lin. bias + TATT)",
            short_label="DES Y6 3x2pt (pub.)",
            group="benchmark",
            sigma_s8=0.0120,
            sigma_om=0.0255,
            fom_om_s8=3708.0,
            corr_om_s8=-0.471,
            model_spec="Published DES Y6 3x2pt (arXiv:2601.14559 Tab. IV; FoM_sig8_Om=3907)",
            provenance="arXiv:2601.14559 Table IV (sigma_Om=(0.023+0.028)/2; NL bias: 0.011/0.023)",
        ),
        LCDMForecast(
            key="kids_legacy_matched",
            label="KiDS-Legacy-like 3x2pt (matched Fisher)",
            short_label="KiDS-Legacy-like",
            group="benchmark",
            sigma_s8=0.01354,
            sigma_om=0.03614,
            fom_om_s8=2246.2,
            corr_om_s8=-0.414,
            model_spec="1347 deg^2 shear (n_eff=8.8), 750 deg^2 BOSS/2dFLenS lenses, HMCode2020",
            provenance="beyond_lcdm_extensions/external_priors.py (matched CAMB engine)",
        ),
        # --- UNIONS 3x2pt Suite (HMCode2020 + 1-loop EFT / Extensions) ---
        LCDMForecast(
            key="unions_3x2pt_lsx",
            label="UNIONS 3x2pt (LSx, R_min=6 EFT+HMCode)",
            short_label="UNIONS 3x2pt (LSx)",
            group="unions_hmcode",
            sigma_s8=0.01526,
            sigma_om=0.02198,
            fom_om_s8=3086.7,
            corr_om_s8=-0.260,
            model_spec="4099 deg^2 LSx 5-bin, R_min=6 Mpc/h 1-loop coev EFT, HMCode2020, NLA",
            provenance="scale-cuts-and-baryonic-bias-budget (scale_cuts_baryons_results.json)",
        ),
        LCDMForecast(
            key="unions_3x2pt_frostz",
            label="UNIONS 3x2pt (frostz DeepOpt, R_min=6 EFT)",
            short_label="UNIONS 3x2pt (frostz)",
            group="unions_hmcode",
            sigma_s8=0.01168,
            sigma_om=0.01672,
            fom_om_s8=5171.5,
            corr_om_s8=-0.141,
            model_spec="4582 deg^2 frostz 5-bin (0.2<z<0.85), R_min=6 Mpc/h EFT, HMCode2020",
            provenance="scale-cuts-and-baryonic-bias-budget (scale_cuts_baryons_results.json)",
        ),
        LCDMForecast(
            key="unions_3x2pt_clusters",
            label="UNIONS 3x2pt + AMICO Clusters (N+WL+w_cg)",
            short_label="UNIONS + AMICO (w_cg)",
            group="unions_hmcode",
            sigma_s8=0.01492,
            sigma_om=0.01498,
            fom_om_s8=4994.7,
            corr_om_s8=-0.443,
            model_spec="LSx+frostz 6-bin (k_max=0.10) + AMICO lambda>=20, free 3-param b_sel",
            provenance="cluster-3x2pt-and-cross-clustering-forecast (post-audit JSON)",
        ),
        LCDMForecast(
            key="unions_3x2pt_3dfs",
            label="UNIONS 3x2pt + 3D Full-Shape (LSx + high-z)",
            short_label="UNIONS + 3D Full-Shape",
            group="unions_hmcode",
            sigma_s8=0.01322,
            sigma_om=0.01080,
            fom_om_s8=7060.4,
            corr_om_s8=-0.123,
            model_spec="2D shear+GGL + 3D P_0,2,4 (LSx + high-z sigma_NMAD=0.01), zero double-count",
            provenance="joint-3d-fullshape-plus-unions-3x2pt-forecast (results_joint_3d_fullshape.json)",
        ),
        LCDMForecast(
            key="unions_3x2pt_ho_hmcode",
            label="UNIONS 3x2pt + Peaks & Wavelets (frostz, Balrog18)",
            short_label="UNIONS + Peaks/Wav.",
            group="unions_hmcode",
            sigma_s8=0.01004,
            sigma_om=0.01540,
            fom_om_s8=6515.3,
            corr_om_s8=-0.118,
            model_spec="frostz R_min=6 EFT + HMCode + Cheb-1 IA + peaks+wavelets (Balrog18, audited)",
            provenance="higher-order-3x2pt-peaks-wavelets-plus-2pt-theory (post-audit JSON)",
        ),
        LCDMForecast(
            key="unions_6x2pt_frostz",
            label="UNIONS 6x2pt (frostz + PR4/ACT/SPT CMB lens)",
            short_label="UNIONS 6x2pt (frostz)",
            group="unions_hmcode",
            sigma_s8=0.00961,
            sigma_om=0.01078,
            fom_om_s8=10648.0,
            corr_om_s8=0.422,
            model_spec="frostz R_min=6 EFT + PR4 kappa-g/gamma + 3-patch PR4+ACT+SPT kappa-kappa",
            provenance="cmb-lensing-and-6x2pt-unions-forecast (cmb_6x2pt_forecast_results.json)",
        ),
        LCDMForecast(
            key="unions_6x2pt_full_lsx",
            label="UNIONS 6x2pt (full-footprint LSx + PR4/ACT/SPT)",
            short_label="UNIONS 6x2pt (full LSx)",
            group="unions_hmcode",
            sigma_s8=0.00956,
            sigma_om=0.00918,
            fom_om_s8=12134.8,
            corr_om_s8=0.346,
            model_spec="LSx R_min=6 EFT + PR4 in-footprint + out-of-UNIONS LSx x PR4/ACT/SPT",
            provenance="cmb-lensing-and-6x2pt-unions-forecast (cmb_6x2pt_forecast_results.json)",
        ),
        # --- UNIONS Baryon-Safe 2-Mode PCA Ladder ---
        LCDMForecast(
            key="unions_pca2_lsx",
            label="UNIONS 3x2pt + 2-mode Baryonic PCA (LSx)",
            short_label="UNIONS 3x2pt PCA2 (LSx)",
            group="unions_pca2",
            sigma_s8=0.02579,
            sigma_om=0.02875,
            fom_om_s8=1735.8,
            corr_om_s8=-0.630,
            model_spec="LSx R_min=6 EFT + 2-mode baryonic PCA (<0.23 sigma bias on FLAMINGO-strong)",
            provenance="scale-cuts-and-baryonic-bias-budget (scale_cuts_baryons_results.json)",
        ),
        LCDMForecast(
            key="unions_pca2_frostz",
            label="UNIONS 3x2pt + 2-mode Baryonic PCA (frostz)",
            short_label="UNIONS 3x2pt PCA2 (frz)",
            group="unions_pca2",
            sigma_s8=0.02157,
            sigma_om=0.02296,
            fom_om_s8=2587.0,
            corr_om_s8=-0.625,
            model_spec="frostz R_min=6 EFT + 2-mode baryonic PCA (<0.31 sigma bias on FLAMINGO-strong)",
            provenance="scale-cuts-and-baryonic-bias-budget (scale_cuts_baryons_results.json)",
        ),
        LCDMForecast(
            key="unions_pca2_ho_lsx",
            label="UNIONS PCA2 + Peaks & Wavelets (LSx, Balrog18)",
            short_label="UNIONS PCA2 + Peaks/Wav (LSx)",
            group="unions_pca2",
            sigma_s8=0.01872,
            sigma_om=0.02224,
            fom_om_s8=2649.3,
            corr_om_s8=-0.422,
            model_spec="LSx PCA2+Cheb-1 + peaks+wavelets (Balrog18, post-Wave-3-audit shape noise)",
            provenance="higher-order-3x2pt-peaks-wavelets-plus-2pt-theory (post-audit JSON)",
        ),
        LCDMForecast(
            key="unions_pca2_ho_frostz",
            label="UNIONS PCA2 + Peaks & Wavelets (frostz, Balrog18)",
            short_label="UNIONS PCA2 + Peaks/Wav (frz)",
            group="unions_pca2",
            sigma_s8=0.01662,
            sigma_om=0.01815,
            fom_om_s8=3768.3,
            corr_om_s8=-0.475,
            model_spec="frostz PCA2+Cheb-1 + peaks+wavelets (Balrog18, post-Wave-3-audit)",
            provenance="higher-order-3x2pt-peaks-wavelets-plus-2pt-theory (post-audit JSON)",
        ),
        LCDMForecast(
            key="unions_pca2_6x2pt_frostz",
            label="UNIONS 6x2pt + PCA2 (frostz + PR4/ACT/SPT)",
            short_label="UNIONS 6x2pt PCA2 (frz)",
            group="unions_pca2",
            sigma_s8=0.01764,
            sigma_om=0.01188,
            fom_om_s8=5725.3,
            corr_om_s8=0.553,
            model_spec="frostz PCA2_EFT_R6 + 6x2pt CMB lensing (-50% PCA2 S_8 penalty; -0.01 sigma bias)",
            provenance="cmb-lensing-and-6x2pt-unions-forecast (cmb_6x2pt_forecast_results.json)",
        ),
        LCDMForecast(
            key="unions_pca2_6x2pt_full_lsx",
            label="UNIONS 6x2pt + PCA2 (full LSx + PR4/ACT/SPT)",
            short_label="UNIONS 6x2pt PCA2 (LSx)",
            group="unions_pca2",
            sigma_s8=0.01734,
            sigma_om=0.01017,
            fom_om_s8=6622.9,
            corr_om_s8=0.517,
            model_spec="full-LSx PCA2_EFT_R6 + 6x2pt CMB lensing (matches 3x2pt HMCode precision!)",
            provenance="cmb-lensing-and-6x2pt-unions-forecast (cmb_6x2pt_forecast_results.json)",
        ),
    ]


def build_w0wa_catalog() -> list[W0WaForecast]:
    """Audited w0-waCDM forecasts from beyond-LCDM Wave 2 (post-audit v2 JSON)."""
    prov = "dark-energy-neutrinos-modified-gravity-extensions (results_beyond_lcdm.json v2)"
    return [
        # Standalone (zero external priors)
        W0WaForecast("unions_2d_alone", "UNIONS 2D 3x2pt alone", "standalone", 0.4054, 1.6225, 2.99, -0.861, prov),
        W0WaForecast("kids_2d_alone", "KiDS-Legacy-like 2D alone", "standalone", 0.4867, 1.5624, 2.21, -0.803, prov),
        W0WaForecast("des_y6_2d_alone", "DES Y6-like 2D 3x2pt alone", "standalone", 0.3904, 1.5402, 3.77, -0.898, prov),
        W0WaForecast("unions_joint_alone", "UNIONS Joint 2D+3D alone", "standalone", 0.2607, 1.1537, 8.35, -0.917, prov),
        # + Planck 2018 primary + DESI DR2 BAO
        W0WaForecast("planck_desi_dr2", "Planck 2018 + DESI DR2 BAO", "plus_planck_desi", 0.0909, 0.3037, 121.41, -0.954, prov),
        W0WaForecast("kids_plus_pd", "KiDS-Legacy-like + Planck + DESI DR2", "plus_planck_desi", 0.0853, 0.2680, 150.98, -0.957, prov),
        W0WaForecast("des_y6_plus_pd", "DES Y6-like + Planck + DESI DR2", "plus_planck_desi", 0.0844, 0.2639, 155.11, -0.957, prov),
        W0WaForecast("unions_joint_plus_pd_ov", "UNIONS Joint + Planck + DESI DR2 (29% ov.)", "plus_planck_desi", 0.0863, 0.2747, 147.45, -0.958, prov),
        W0WaForecast("unions_joint_plus_pd", "UNIONS Joint + Planck + DESI DR2 (indep.)", "plus_planck_desi", 0.0824, 0.2606, 159.66, -0.957, prov),
    ]


def build_mnu_catalog() -> list[MnuForecast]:
    """Audited sum(m_nu) forecasts from beyond-LCDM Wave 2 (post-audit v2 JSON)."""
    prov = "dark-energy-neutrinos-modified-gravity-extensions (results_beyond_lcdm.json v2)"
    return [
        MnuForecast("planck_desi_dr2", "Planck (prim.) + DESI DR2", "primary_cmb", 268.3, 0.0785, prov),
        MnuForecast("unions_2d_pd", "UNIONS 2D + Planck + DESI DR2", "primary_cmb", 61.6, 0.0145, prov),
        MnuForecast("unions_joint_pd_ov", "UNIONS 2D+3D + Pl + DESI (ov.)", "primary_cmb", 59.1, 0.0136, prov),
        MnuForecast("unions_joint_pd", "UNIONS 2D+3D + Pl + DESI DR2", "primary_cmb", 58.3, 0.0136, prov),
        MnuForecast("kids_pd", "KiDS-Legacy-like + Pl + DESI", "primary_cmb", 57.1, 0.0129, prov),
        MnuForecast("des_y6_pd", "DES Y6-like + Pl + DESI DR2", "primary_cmb", 51.3, 0.0104, prov),
        MnuForecast("planck_lens_desi", "Planck (+lens) + DESI DR2", "with_cmb_lensing", 44.8, 0.0106, prov),
        MnuForecast("unions_joint_plens_desi", "UNIONS 2D+3D + Pl(+lens) + DESI", "with_cmb_lensing", 41.0, 0.0083, prov),
    ]


def build_mg_catalog() -> list[MGForecast]:
    """Audited (mu_0, Sigma_0) modified-gravity forecasts from beyond-LCDM Wave 2."""
    prov = "dark-energy-neutrinos-modified-gravity-extensions (results_beyond_lcdm.json v2)"
    return [
        # Self-contained (no external spectroscopic RSD)
        MGForecast("des_y6_alone", "DES Y6-like 2D alone", "self_contained", 1.4725, 0.2029, 5.66, -0.807, prov),
        MGForecast("unions_joint_alone", "UNIONS Joint 2D+3D alone", "self_contained", 0.2768, 0.0797, 56.2, +0.590, prov),
        MGForecast("des_y6_planck", "DES Y6-like 2D + Planck", "self_contained", 1.4702, 0.1702, 19.0, -0.978, prov),
        MGForecast("unions_joint_planck", "UNIONS Joint + Planck", "self_contained", 0.1426, 0.0402, 182.9, -0.299, prov),
        # Fair DESI DR2 (BAO+RSD) parity (+ Planck primary)
        MGForecast("kids_pd_rsd", "KiDS-Legacy-like + Pl + DESI BAO+RSD", "desi_rsd_parity", 0.0960, 0.0329, 317.3, -0.033, prov),
        MGForecast("unions_pd_rsd_ov", "UNIONS Joint + Pl + DESI BAO+RSD (29% ov.)", "desi_rsd_parity", 0.0907, 0.0333, 331.9, -0.060, prov),
        MGForecast("unions_pd_rsd", "UNIONS Joint + Pl + DESI BAO+RSD", "desi_rsd_parity", 0.0833, 0.0325, 369.6, -0.022, prov),
        MGForecast("des_y6_pd_rsd", "DES Y6-like + Pl + DESI BAO+RSD", "desi_rsd_parity", 0.0958, 0.0261, 400.6, -0.080, prov),
    ]


def cov2x2_from_sigmas_corr(sx: float, sy: float, r: float) -> np.ndarray:
    """Construct a 2x2 symmetric positive-definite covariance matrix."""
    if not (-1.0 < r < 1.0):
        raise ValueError(f"Correlation r={r} must satisfy |r| < 1")
    cov = np.array([[sx * sx, r * sx * sy], [r * sx * sy, sy * sy]], dtype=float)
    eigvals = np.linalg.eigvalsh(cov)
    if np.any(eigvals <= 0.0):
        raise ValueError(f"Non-positive-definite covariance: eigvals={eigvals}")
    return cov


def fom_from_cov2x2(cov: np.ndarray) -> float:
    """Return 2D Gaussian Figure of Merit 1 / sqrt(det(Cov))."""
    det = float(np.linalg.det(cov))
    if det <= 0.0:
        raise ValueError(f"Non-positive determinant: {det}")
    return 1.0 / math.sqrt(det)


def draw_contour_ellipse(
    ax: plt.Axes,
    center: tuple[float, float],
    sx: float,
    sy: float,
    r: float,
    color: str,
    label: str | None = None,
    linestyle: str = "-",
    linewidth: float = 1.9,
    fill_alpha_68: float = 0.22,
    fill_alpha_95: float = 0.08,
    zorder: int = 3,
    show_95: bool = True,
) -> None:
    """Draw exact 68% and 95% 2D Gaussian confidence ellipses centered at `center`."""
    cov = cov2x2_from_sigmas_corr(sx, sy, r)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))

    if show_95:
        w95 = 2.0 * CHI2_95_2D * math.sqrt(vals[0])
        h95 = 2.0 * CHI2_95_2D * math.sqrt(vals[1])
        e95_fill = Ellipse(
            xy=center,
            width=w95,
            height=h95,
            angle=angle_deg,
            facecolor=color,
            edgecolor="none",
            alpha=fill_alpha_95,
            zorder=zorder - 0.2,
        )
        e95_edge = Ellipse(
            xy=center,
            width=w95,
            height=h95,
            angle=angle_deg,
            facecolor="none",
            edgecolor=color,
            linestyle=linestyle,
            linewidth=max(0.9, linewidth * 0.65),
            alpha=0.55,
            zorder=zorder,
        )
        ax.add_patch(e95_fill)
        ax.add_patch(e95_edge)

    w68 = 2.0 * CHI2_68_2D * math.sqrt(vals[0])
    h68 = 2.0 * CHI2_68_2D * math.sqrt(vals[1])
    e68_fill = Ellipse(
        xy=center,
        width=w68,
        height=h68,
        angle=angle_deg,
        facecolor=color,
        edgecolor="none",
        alpha=fill_alpha_68,
        zorder=zorder - 0.1,
    )
    e68_edge = Ellipse(
        xy=center,
        width=w68,
        height=h68,
        angle=angle_deg,
        facecolor="none",
        edgecolor=color,
        linestyle=linestyle,
        linewidth=linewidth,
        label=label,
        zorder=zorder + 0.1,
    )
    ax.add_patch(e68_fill)
    ax.add_patch(e68_edge)


def _apply_paper_style() -> None:
    """Apply clean publication-grade matplotlib defaults (minimal chartjunk)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


# Colorblind-safe publication palette (seaborn deep / Okabe-Ito inspired)
PALETTE = {
    "planck": "#2B5B84",      # deep steel blue (CMB)
    "planck_pr4": "#1B3B5A",  # dark navy
    "des_y6": "#3D405B",      # charcoal slate (DES Y6)
    "kids": "#7A7A7A",        # neutral grey (KiDS)
    "lsx": "#C44E52",         # brick red (UNIONS LSx baseline)
    "frostz": "#DD8452",      # warm amber (UNIONS frostz)
    "clusters": "#937860",    # warm umber (AMICO clusters)
    "fs3d": "#55A868",        # forest green (3D Full-Shape)
    "ho": "#8172B3",          # muted violet (Peaks & Wavelets)
    "cmb6x2": "#008B8B",      # deep teal (6x2pt CMB lensing)
    "pca2": "#B55D60",        # rose-crimson (PCA2 baryon-safe)
}


def plot_fig1_lcdm_precision_ladder(lcdm: list[LCDMForecast], out_path: Path) -> None:
    """Figure 1: 3-panel horizontal whisker & FoM comparison in flat LCDM."""
    _apply_paper_style()

    # Curated order from top to bottom (Benchmarks -> UNIONS HMCode+EFT -> UNIONS Baryon-Safe PCA2)
    ordered_keys = [
        # Benchmarks
        "planck_pr4_lens",
        "planck_2018_pub",
        "planck_2018_prim",
        "des_y6_pub",
        "des_y6_matched",
        "kids_legacy_matched",
        # UNIONS HMCode2020 + 1-loop EFT + extensions
        "unions_3x2pt_lsx",
        "unions_3x2pt_frostz",
        "unions_3x2pt_clusters",
        "unions_3x2pt_3dfs",
        "unions_3x2pt_ho_hmcode",
        "unions_6x2pt_frostz",
        "unions_6x2pt_full_lsx",
        # UNIONS Baryon-safe PCA2 ladder
        "unions_pca2_lsx",
        "unions_pca2_frostz",
        "unions_pca2_ho_lsx",
        "unions_pca2_ho_frostz",
        "unions_pca2_6x2pt_frostz",
        "unions_pca2_6x2pt_full_lsx",
    ]
    by_key = {x.key: x for x in lcdm}
    items = [by_key[k] for k in ordered_keys]

    # Build y positions with clean section gaps
    y_pos: list[float] = []
    y = 0.0
    prev_group = None
    group_spans: dict[str, list[float]] = {}
    for item in items:
        if prev_group is not None and item.group != prev_group:
            y += 0.85
        y_pos.append(y)
        group_spans.setdefault(item.group, []).append(y)
        y += 1.0
        prev_group = item.group

    fig, axes = plt.subplots(
        1, 3, figsize=(14.2, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.05, 1.05, 1.15], "wspace": 0.10}
    )

    color_map = {
        "planck_pr4_lens": PALETTE["planck_pr4"],
        "planck_2018_pub": PALETTE["planck"],
        "planck_2018_prim": "#5B8DB8",
        "des_y6_pub": PALETTE["des_y6"],
        "des_y6_matched": "#5C6082",
        "kids_legacy_matched": PALETTE["kids"],
        "unions_3x2pt_lsx": PALETTE["lsx"],
        "unions_3x2pt_frostz": PALETTE["frostz"],
        "unions_3x2pt_clusters": PALETTE["clusters"],
        "unions_3x2pt_3dfs": PALETTE["fs3d"],
        "unions_3x2pt_ho_hmcode": PALETTE["ho"],
        "unions_6x2pt_frostz": PALETTE["cmb6x2"],
        "unions_6x2pt_full_lsx": "#006666",
        "unions_pca2_lsx": PALETTE["pca2"],
        "unions_pca2_frostz": "#CC7744",
        "unions_pca2_ho_lsx": PALETTE["ho"],
        "unions_pca2_ho_frostz": "#665599",
        "unions_pca2_6x2pt_frostz": PALETTE["cmb6x2"],
        "unions_pca2_6x2pt_full_lsx": "#006666",
    }
    marker_map = {"benchmark": "s", "unions_hmcode": "o", "unions_pca2": "D"}

    # Subtle alternating section shading
    for ax in axes:
        for grp, shade in [("benchmark", "#F2F5F9"), ("unions_pca2", "#FAF5F2")]:
            ys = group_spans[grp]
            ax.axhspan(min(ys) - 0.45, max(ys) + 0.45, color=shade, zorder=0)
        ax.grid(axis="x", linestyle=":", alpha=0.65, zorder=1)

    # Reference vertical lines (Planck 2018+lens, Planck PR4, DES Y6 published)
    # Panel 0: sigma(S_8)
    axes[0].axvline(0.0130, color=PALETTE["planck"], ls="--", lw=1.15, alpha=0.85, zorder=2)
    axes[0].axvline(0.0100, color=PALETTE["planck_pr4"], ls=":", lw=1.15, alpha=0.85, zorder=2)
    axes[0].axvline(0.0120, color=PALETTE["des_y6"], ls="-.", lw=1.15, alpha=0.85, zorder=2)

    # Panel 1: sigma(Omega_m)
    axes[1].axvline(0.0073, color=PALETTE["planck"], ls="--", lw=1.15, alpha=0.85, zorder=2)
    axes[1].axvline(0.0255, color=PALETTE["des_y6"], ls="-.", lw=1.15, alpha=0.85, zorder=2)
    axes[1].axvline(0.0192, color="#5C6082", ls=":", lw=1.0, alpha=0.75, zorder=2)

    # Panel 2: FoM(Omega_m, S_8) (log scale so both 1,700 and 32,000 read cleanly!)
    axes[2].axvline(3708.0, color=PALETTE["des_y6"], ls="-.", lw=1.15, alpha=0.85, zorder=2)
    axes[2].axvline(20942.0, color=PALETTE["planck"], ls="--", lw=1.15, alpha=0.85, zorder=2)

    for yi, item in zip(y_pos, items):
        col = color_map[item.key]
        mk = marker_map[item.group]
        ms = 6.2 if item.group != "benchmark" else 5.8

        # Panel 0: sigma(S_8) lollipop
        axes[0].hlines(yi, 0.0, item.sigma_s8, color=col, lw=2.0, alpha=0.65, zorder=3)
        axes[0].plot(item.sigma_s8, yi, marker=mk, color=col, markersize=ms, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        axes[0].text(item.sigma_s8 + 0.0005, yi, f"{item.sigma_s8:.4f}", va="center", ha="left", fontsize=8.0, color="#222222")

        # Panel 1: sigma(Omega_m) lollipop
        axes[1].hlines(yi, 0.0, item.sigma_om, color=col, lw=2.0, alpha=0.65, zorder=3)
        axes[1].plot(item.sigma_om, yi, marker=mk, color=col, markersize=ms, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        axes[1].text(item.sigma_om + 0.0007, yi, f"{item.sigma_om:.4f}", va="center", ha="left", fontsize=8.0, color="#222222")

        # Panel 2: FoM(Omega_m, S_8)
        axes[2].hlines(yi, 1000.0, item.fom_om_s8, color=col, lw=2.0, alpha=0.65, zorder=3)
        axes[2].plot(item.fom_om_s8, yi, marker=mk, color=col, markersize=ms, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        axes[2].text(item.fom_om_s8 * 1.08, yi, f"{item.fom_om_s8:,.0f}", va="center", ha="left", fontsize=8.0, color="#222222")

    # Section labels on left margin
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([item.label for item in items])
    axes[0].invert_yaxis()

    # Axis limits & labels
    axes[0].set_xlim(0.0, 0.0320)
    axes[0].set_xlabel(r"$\sigma(S_8)$  [68% marginalized]")
    axes[0].set_title(r"$S_8$ Precision  (smaller is tighter)")

    axes[1].set_xlim(0.0, 0.0445)
    axes[1].set_xlabel(r"$\sigma(\Omega_{\rm m})$  [68% marginalized]")
    axes[1].set_title(r"$\Omega_{\rm m}$ Precision  (smaller is tighter)")

    axes[2].set_xscale("log")
    axes[2].set_xlim(1000.0, 95000.0)
    axes[2].set_xticks([2000, 5000, 10000, 20000, 50000])
    axes[2].set_xticklabels(["2k", "5k", "10k", "20k", "50k"])
    axes[2].set_xlabel(r"$\mathrm{FoM}(\Omega_{\rm m}, S_8) = (\det\,\mathrm{Cov})^{-1/2}$")
    axes[2].set_title(r"2D Figure of Merit  (larger is tighter)")

    # Direct top annotations for reference lines
    top_y = min(y_pos) - 0.65
    axes[0].text(0.0096, top_y, "PR4", color=PALETTE["planck_pr4"], fontsize=7.8, ha="right", va="bottom", fontweight="bold")
    axes[0].text(0.0119, top_y, "Y6", color=PALETTE["des_y6"], fontsize=7.8, ha="center", va="bottom", fontweight="bold")
    axes[0].text(0.0136, top_y, "Pl18", color=PALETTE["planck"], fontsize=7.8, ha="left", va="bottom", fontweight="bold")

    axes[1].text(0.0073, top_y, "Pl18", color=PALETTE["planck"], fontsize=7.8, ha="center", va="bottom", fontweight="bold")
    axes[1].text(0.0192, top_y, "Y6-F", color="#5C6082", fontsize=7.6, ha="center", va="bottom")
    axes[1].text(0.0255, top_y, "Y6", color=PALETTE["des_y6"], fontsize=7.8, ha="center", va="bottom", fontweight="bold")

    axes[2].text(3708.0, top_y, "DES Y6", color=PALETTE["des_y6"], fontsize=7.8, ha="center", va="bottom", fontweight="bold")
    axes[2].text(20942.0, top_y, "Pl18", color=PALETTE["planck"], fontsize=7.8, ha="center", va="bottom", fontweight="bold")

    # Section divider tags placed in open right-margin whitespace of each band
    for grp, title, use_bottom in [
        ("benchmark", "BENCHMARKS", True),
        ("unions_hmcode", "UNIONS (HMCode+EFT)", False),
        ("unions_pca2", "UNIONS (Baryon-Safe PCA2)", False),
    ]:
        ys = group_spans[grp]
        y_tag = (max(ys) + 0.15) if use_bottom else (min(ys) - 0.15)
        va_tag = "bottom" if use_bottom else "top"
        axes[2].text(
            88000.0,
            y_tag,
            title,
            ha="right",
            va=va_tag,
            fontsize=7.6,
            fontweight="bold",
            color="#555555",
            alpha=0.85,
        )

    fig.suptitle(
        r"Flat $\Lambda$CDM Precision Ladder: UNIONS 3$\times$2pt Theory Suite vs Planck CMB & DES Y6",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.31, right=0.985, top=0.895, bottom=0.08)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_lcdm_om_s8_contours(lcdm: list[LCDMForecast], out_path: Path) -> None:
    """Figure 2: Side-by-side 2D (Omega_m, S_8) 68%/95% contours on shared fiducial cosmology."""
    _apply_paper_style()
    by_key = {x.key: x for x in lcdm}
    center = (FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"])

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.9), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})

    # --- Left Panel: Fiducial HMCode2020 + 1-loop EFT & Major UNIONS Extensions ---
    left_specs = [
        ("unions_3x2pt_lsx", PALETTE["lsx"], "-", 1.8, 0.12, 0.04, 2),
        ("des_y6_matched", PALETTE["des_y6"], "--", 2.1, 0.00, 0.00, 5),
        ("unions_3x2pt_frostz", PALETTE["frostz"], "-", 1.9, 0.14, 0.05, 3),
        ("unions_3x2pt_clusters", PALETTE["clusters"], "-.", 1.9, 0.12, 0.04, 4),
        ("unions_3x2pt_3dfs", PALETTE["fs3d"], "-", 2.1, 0.18, 0.06, 6),
        ("unions_6x2pt_full_lsx", PALETTE["cmb6x2"], "-", 2.2, 0.24, 0.08, 7),
        ("planck_2018_pr4_fisher", PALETTE["planck"], "-", 2.2, 0.28, 0.10, 8),
    ]
    for key, col, ls, lw, a68, a95, zord in left_specs:
        it = by_key[key]
        lbl = f"{it.short_label}  (FoM {it.fom_om_s8:,.0f})"
        draw_contour_ellipse(
            ax_l,
            center,
            it.sigma_om,
            it.sigma_s8,
            it.corr_om_s8,
            color=col,
            label=lbl,
            linestyle=ls,
            linewidth=lw,
            fill_alpha_68=a68,
            fill_alpha_95=a95,
            zorder=zord,
        )

    # --- Right Panel: Baryon-Safe PCA2 Recovery (Peaks/Wavelets & 6x2pt CMB Lensing) ---
    right_specs = [
        ("unions_pca2_lsx", PALETTE["pca2"], ":", 1.8, 0.10, 0.03, 2),
        ("unions_pca2_frostz", PALETTE["frostz"], "--", 1.8, 0.12, 0.04, 3),
        ("unions_pca2_ho_frostz", PALETTE["ho"], "-", 2.0, 0.18, 0.06, 4),
        ("unions_pca2_6x2pt_full_lsx", PALETTE["cmb6x2"], "-", 2.2, 0.22, 0.08, 6),
        ("des_y6_matched", PALETTE["des_y6"], "--", 2.1, 0.00, 0.00, 7),
        ("planck_2018_pr4_fisher", PALETTE["planck"], "-", 2.2, 0.28, 0.10, 8),
    ]
    for key, col, ls, lw, a68, a95, zord in right_specs:
        it = by_key[key]
        lbl = f"{it.short_label}  (FoM {it.fom_om_s8:,.0f})"
        draw_contour_ellipse(
            ax_r,
            center,
            it.sigma_om,
            it.sigma_s8,
            it.corr_om_s8,
            color=col,
            label=lbl,
            linestyle=ls,
            linewidth=lw,
            fill_alpha_68=a68,
            fill_alpha_95=a95,
            zorder=zord,
        )

    for ax, title in [
        (ax_l, r"Fiducial HMCode2020 + 1-loop EFT & Probe Extensions"),
        (ax_r, r"Baryon-Safe 2-Mode PCA Recovery (Peaks/Wavelets & 6$\times$2pt)"),
    ]:
        ax.plot(center[0], center[1], "+", color="#111111", markersize=8.5, markeredgewidth=1.6, zorder=10)
        ax.grid(True, linestyle=":", alpha=0.65)
        ax.set_xlabel(r"$\Omega_{\rm m}$")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.3)

    ax_l.set_ylabel(r"$S_8 \equiv \sigma_8 (\Omega_{\rm m} / 0.3)^{0.5}$")
    ax_l.set_xlim(0.235, 0.395)
    ax_l.set_ylim(0.755, 0.915)

    # Helpful physical callouts
    ax_l.annotate(
        "Planck CMB + lensing\n(positive r = +0.86,\northogonal to lensing)",
        xy=(0.324, 0.848),
        xytext=(0.340, 0.772),
        fontsize=8.2,
        color=PALETTE["planck"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["planck"], "lw": 1.1},
    )
    ax_r.annotate(
        "6x2pt & Peaks/Wavelets\nrescue 50–80% of the\nPCA2 precision wall",
        xy=(0.302, 0.810),
        xytext=(0.242, 0.766),
        fontsize=8.2,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FAF5F2", "edgecolor": "#CCCCCC"},
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.1},
    )

    fig.suptitle(
        r"Flat $\Lambda$CDM 68% & 95% Contours Centered on Shared Fiducial Cosmology ($\Omega_{\rm m}=0.3153, S_8=0.8317$)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.115)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_beyond_lcdm(
    w0wa: list[W0WaForecast],
    mnu: list[MnuForecast],
    mg: list[MGForecast],
    out_path: Path,
) -> None:
    """Figure 3: 3-panel Beyond-LCDM comparison vs Planck + DESI DR2 and DES Y6-like."""
    _apply_paper_style()
    w_by = {x.key: x for x in w0wa}
    mg_by = {x.key: x for x in mg}

    fig = plt.figure(figsize=(16.0, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.90, 1.05], left=0.05, right=0.985, top=0.855, bottom=0.125, wspace=0.52)
    ax_de = fig.add_subplot(gs[0, 0])
    ax_nu = fig.add_subplot(gs[0, 1])
    ax_mg = fig.add_subplot(gs[0, 2])
    # Nudge middle panel slightly right so its y-labels have generous room from Panel A
    pos_nu = ax_nu.get_position()
    ax_nu.set_position([pos_nu.x0 + 0.035, pos_nu.y0, pos_nu.width - 0.02, pos_nu.height])
    pos_mg = ax_mg.get_position()
    ax_mg.set_position([pos_mg.x0 + 0.015, pos_mg.y0, pos_mg.width - 0.01, pos_mg.height])

    # --- Panel A: Dynamic Dark Energy (w_0, w_a) + Planck + DESI DR2 ---
    de_center = (-1.0, 0.0)
    de_specs = [
        ("planck_desi_dr2", PALETTE["planck"], "-", 2.0, 0.18, 0.06, 2, "Planck + DESI DR2"),
        ("kids_plus_pd", PALETTE["kids"], ":", 1.8, 0.00, 0.00, 3, "+ KiDS-Legacy-like"),
        ("des_y6_plus_pd", PALETTE["des_y6"], "--", 2.0, 0.00, 0.00, 4, "+ DES Y6-like"),
        ("unions_joint_plus_pd_ov", PALETTE["frostz"], "-.", 1.9, 0.14, 0.04, 5, "+ UNIONS 2D+3D (29% ov.)"),
        ("unions_joint_plus_pd", PALETTE["fs3d"], "-", 2.2, 0.22, 0.07, 6, "+ UNIONS 2D+3D (indep.)"),
    ]
    for key, col, ls, lw, a68, a95, zord, lbl in de_specs:
        it = w_by[key]
        draw_contour_ellipse(
            ax_de,
            de_center,
            it.sigma_w0,
            it.sigma_wa,
            it.corr_w0_wa,
            color=col,
            label=f"{lbl} (FoM {it.fom_w0wa:.0f})",
            linestyle=ls,
            linewidth=lw,
            fill_alpha_68=a68,
            fill_alpha_95=a95,
            zorder=zord,
        )
    ax_de.plot(-1.0, 0.0, "+", color="#111111", markersize=8.0, markeredgewidth=1.5, zorder=10)
    ax_de.set_xlim(-1.26, -0.74)
    ax_de.set_ylim(-0.85, 0.85)
    ax_de.set_xlabel(r"$w_0$")
    ax_de.set_ylabel(r"$w_a$")
    ax_de.set_title(r"Dynamic Dark Energy $(w_0, w_a)$")
    ax_de.grid(True, linestyle=":", alpha=0.65)
    ax_de.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    # Standalone DETF FoM callout box
    ax_de.text(
        0.03,
        0.04,
        "Standalone DETF FoM (no CMB/BAO):\n"
        "  UNIONS Joint 2D+3D: 8.35  (2.2x DES Y6)\n"
        "  DES Y6-like 2D:     3.77\n"
        "  KiDS-Legacy-like:   2.21",
        transform=ax_de.transAxes,
        fontsize=7.6,
        family="monospace",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9F7", "edgecolor": "#C0D0C0"},
    )

    # --- Panel B: Neutrino Mass sigma(sum m_nu) [meV] ---
    y_nu = np.arange(len(mnu))
    nu_colors = [
        PALETTE["planck"],
        PALETTE["lsx"],
        PALETTE["frostz"],
        PALETTE["fs3d"],
        PALETTE["kids"],
        PALETTE["des_y6"],
        PALETTE["planck_pr4"],
        PALETTE["cmb6x2"],
    ]
    ax_nu.axvline(60.0, color="#666666", ls="--", lw=1.1, alpha=0.85, zorder=1)
    ax_nu.axvline(100.0, color="#999999", ls=":", lw=1.1, alpha=0.85, zorder=1)
    ax_nu.text(62.5, 6.85, "NH\n60 meV", fontsize=7.6, ha="left", va="center", color="#555555", fontweight="bold")
    ax_nu.text(102.5, 6.85, "IH\n100 meV", fontsize=7.6, ha="left", va="center", color="#777777", fontweight="bold")

    for yi, item, col in zip(y_nu, mnu, nu_colors):
        val = item.sigma_mnu_mev
        # Plot horizontal bar/lollipop (cap visual bar at 140 meV for Planck+DESI primary with broken-axis note)
        draw_val = min(val, 132.0)
        ax_nu.barh(yi, draw_val, height=0.58, color=col, alpha=0.82, edgecolor="white", linewidth=0.6, zorder=3)
        if val > 132.0:
            ax_nu.text(draw_val - 3.0, yi, f"{val:.1f} meV ->", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold", zorder=4)
        else:
            ax_nu.text(draw_val + 2.5, yi, f"{val:.1f}", va="center", ha="left", fontsize=8.2, color="#222222", fontweight="bold", zorder=4)

    ax_nu.set_yticks(y_nu)
    ax_nu.set_yticklabels([x.label for x in mnu], fontsize=8.2)
    ax_nu.invert_yaxis()
    ax_nu.set_xlim(0.0, 145.0)
    ax_nu.set_xlabel(r"$\sigma(\sum m_\nu)$  [meV]")
    ax_nu.set_title(r"Neutrino Mass $\sum m_\nu$ (1$\sigma$)")
    ax_nu.grid(axis="x", linestyle=":", alpha=0.65, zorder=0)

    # --- Panel C: Modified Gravity (mu_0, Sigma_0) ---
    mg_center = (0.0, 0.0)
    mg_specs = [
        ("unions_joint_alone", PALETTE["fs3d"], ":", 1.8, 0.08, 0.02, 2, "UNIONS 2D+3D alone (FoM 56)"),
        ("unions_joint_planck", PALETTE["frostz"], "-.", 1.9, 0.14, 0.04, 3, "UNIONS 2D+3D + Pl (FoM 183)"),
        ("unions_pd_rsd_ov", PALETTE["cmb6x2"], "-", 2.0, 0.18, 0.06, 4, "UNIONS + Pl + DESI ov. (332)"),
        ("unions_pd_rsd", "#006666", "-", 2.1, 0.22, 0.07, 5, "UNIONS + Pl + DESI (370)"),
        ("des_y6_pd_rsd", PALETTE["des_y6"], "--", 2.1, 0.00, 0.00, 6, "DES Y6 + Pl + DESI RSD (401)"),
    ]
    for key, col, ls, lw, a68, a95, zord, lbl in mg_specs:
        it = mg_by[key]
        draw_contour_ellipse(
            ax_mg,
            mg_center,
            it.sigma_mu0,
            it.sigma_sigma0,
            it.corr_mu0_sigma0,
            color=col,
            label=lbl,
            linestyle=ls,
            linewidth=lw,
            fill_alpha_68=a68,
            fill_alpha_95=a95,
            zorder=zord,
        )
    ax_mg.plot(0.0, 0.0, "+", color="#111111", markersize=8.0, markeredgewidth=1.5, zorder=10)
    ax_mg.set_xlim(-0.55, 0.55)
    ax_mg.set_ylim(-0.18, 0.18)
    ax_mg.set_xlabel(r"$\mu_0$  (matter growth)")
    ax_mg.set_ylabel(r"$\Sigma_0$  (light deflection)")
    ax_mg.set_title(r"Modified Gravity $(\mu_0, \Sigma_0)$")
    ax_mg.grid(True, linestyle=":", alpha=0.65)
    ax_mg.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax_mg.text(
        0.03,
        0.04,
        "Self-contained (no DESI RSD):\n"
        "  UNIONS 2D+3D: FoM = 56.2  (9.9x Y6)\n"
        "  DES Y6 2D:    FoM =  5.7  (off-scale)\n"
        "  Same-galaxy E_G(z): 4.5% (+Pl+BAO)",
        transform=ax_mg.transAxes,
        fontsize=7.5,
        family="monospace",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F9F7", "edgecolor": "#C0D0C0"},
    )

    fig.suptitle(
        r"Beyond-$\Lambda$CDM Forecasts: UNIONS Joint 2D+3D vs Planck CMB + DESI DR2 & DES Y6-like",
        fontsize=12.8,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def verify_against_midna_sources(lcdm: list[LCDMForecast], w0wa: list[W0WaForecast], mg: list[MGForecast]) -> dict[str, Any]:
    """Cross-check tabulated values against source JSONs on Midna when present."""
    checks: dict[str, Any] = {}
    by_lcdm = {x.key: x for x in lcdm}
    by_w0wa = {x.key: x for x in w0wa}
    by_mg = {x.key: x for x in mg}

    def _assert_close(name: str, got: float, ref: float, rtol: float = 2e-3) -> None:
        rel = abs(got - ref) / max(abs(ref), 1e-12)
        if rel > rtol:
            raise AssertionError(f"Mismatch on {name}: tabulated={got} vs source={ref} (rel={rel:.4g})")
        checks[name] = {"tabulated": got, "source": ref, "rel_diff": rel}

    p_sc = Path("/Users/midna/.gemini/antigravity-cli/brain/6017b8ed-590f-4dd9-96d6-94b12d65f86a/scratch/scale_cuts_baryons_results.json")
    if p_sc.exists():
        d = json.loads(p_sc.read_text())
        for sample, model, key in [
            ("lsx", "HMCode_EFT_coev", "unions_3x2pt_lsx"),
            ("frostz", "HMCode_EFT_coev", "unions_3x2pt_frostz"),
            ("lsx", "PCA2_EFT_coev", "unions_pca2_lsx"),
            ("frostz", "PCA2_EFT_coev", "unions_pca2_frostz"),
        ]:
            e = d[sample]["rmin_sweep"]["R6_6"]["models"][model]["pure_HMCode_7.8"]
            _assert_close(f"{key}.sigma_s8", by_lcdm[key].sigma_s8, e["sigma_S8"])
            _assert_close(f"{key}.sigma_om", by_lcdm[key].sigma_om, e["sigma_Om"])
            _assert_close(f"{key}.fom", by_lcdm[key].fom_om_s8, e["fom_2d"])

    p_6x2 = Path("/Users/midna/Documents/work/sp_validation_theory_wave2/papers/tomographic/3x2pt/theory/results/cmb_6x2pt_forecast_results.json")
    if p_6x2.exists():
        d = json.loads(p_6x2.read_text())
        for sample, model, probe, key in [
            ("frostz", "HMCode_EFT_R6", "6x2pt", "unions_6x2pt_frostz"),
            ("lsx", "HMCode_EFT_R6", "6x2pt_full_lsx_shared_b", "unions_6x2pt_full_lsx"),
            ("frostz", "PCA2_EFT_R6", "6x2pt", "unions_pca2_6x2pt_frostz"),
            ("lsx", "PCA2_EFT_R6", "6x2pt_full_lsx_shared_b", "unions_pca2_6x2pt_full_lsx"),
        ]:
            e = d[sample]["ladder"][model][probe]
            _assert_close(f"{key}.sigma_s8", by_lcdm[key].sigma_s8, e["sig_S8"])
            _assert_close(f"{key}.sigma_om", by_lcdm[key].sigma_om, e["sig_Om"])
            _assert_close(f"{key}.fom", by_lcdm[key].fom_om_s8, e["fom_Om_S8"])

    p_cl = Path("/Users/midna/Documents/work/sp_validation_cluster_3x2pt/papers/tomographic/3x2pt/theory/cluster_wcg_forecast/results/cluster_3x2pt_forecast_results.json")
    if p_cl.exists():
        d = json.loads(p_cl.read_text())
        e = d["ladder_results"]["free_bsel0_alpha_beta_sel"]["3x2pt+N+WL+wcg"]
        _assert_close("clusters.sigma_s8", by_lcdm["unions_3x2pt_clusters"].sigma_s8, e["sigmas"]["S_8"])
        _assert_close("clusters.sigma_om", by_lcdm["unions_3x2pt_clusters"].sigma_om, e["sigmas"]["omega_m"])
        _assert_close("clusters.fom", by_lcdm["unions_3x2pt_clusters"].fom_om_s8, e["fom_om_s8"])

    p_3d = Path("/Users/midna/.gemini/antigravity-cli/brain/704c2577-b61e-47f6-9e45-2b712e6ff917/scratch/joint_3d_out/results_joint_3d_fullshape.json")
    if p_3d.exists():
        d = json.loads(p_3d.read_text())
        e = d["probe_comparisons"]["LCDM"]["joint_exact"]
        _assert_close("3dfs.sigma_s8", by_lcdm["unions_3x2pt_3dfs"].sigma_s8, e["sigmas"]["S_8"])
        _assert_close("3dfs.sigma_om", by_lcdm["unions_3x2pt_3dfs"].sigma_om, e["sigmas"]["omega_m"])
        _assert_close("3dfs.fom", by_lcdm["unions_3x2pt_3dfs"].fom_om_s8, e["fom_om_s8"])

    p_ho = Path("/Users/midna/Documents/work/sp_validation_wt_higher_order_3x2pt/papers/tomographic/3x2pt/theory/results/higher_order_3x2pt_summary.json")
    if p_ho.exists():
        d = json.loads(p_ho.read_text())
        for sample, model, key in [
            ("frostz", "HMCode_Cheb1", "unions_3x2pt_ho_hmcode"),
            ("lsx", "PCA2_Cheb1", "unions_pca2_ho_lsx"),
            ("frostz", "PCA2_Cheb1", "unions_pca2_ho_frostz"),
        ]:
            e = d["samples"][sample]["probes"]["2pt_peaks_wavelets_balrog18"]["models"][model]
            _assert_close(f"{key}.sigma_s8", by_lcdm[key].sigma_s8, e["sigma_S8"])
            _assert_close(f"{key}.sigma_om", by_lcdm[key].sigma_om, e["sigma_Om"])
            _assert_close(f"{key}.fom", by_lcdm[key].fom_om_s8, e["fom_2d"])

    p_bl = Path("/Users/midna/.gemini/antigravity-cli/brain/8f6877fa-63e6-49ae-ac7d-366ba06875dd/scratch/out_beyond_lcdm_v2/results_beyond_lcdm.json")
    if p_bl.exists():
        d = json.loads(p_bl.read_text())
        for src_k, key in [
            ("UNIONS_Joint_2D_3D", "unions_joint_alone"),
            ("DES_Y6_like_2D", "des_y6_2d_alone"),
            ("UNIONS_Joint_plus_Planck_DESI_DR2", "unions_joint_plus_pd"),
            ("DES_Y6_like_plus_Planck_DESI_DR2", "des_y6_plus_pd"),
        ]:
            _assert_close(f"w0wa.{key}.fom", by_w0wa[key].fom_w0wa, d["w0wa"][src_k]["fom_w0wa"], rtol=3e-3)
        for src_k, key in [
            ("UNIONS_Joint_2D_3D", "unions_joint_alone"),
            ("DES_Y6_like_2D", "des_y6_alone"),
            ("UNIONS_Joint_plus_Planck_DESI_DR2_BAO_RSD", "unions_pd_rsd"),
            ("DES_Y6_like_plus_Planck_DESI_DR2_BAO_RSD", "des_y6_pd_rsd"),
        ]:
            _assert_close(f"mg.{key}.fom", by_mg[key].fom_mu0_sigma0, d["modified_gravity"][src_k]["fom_mu0_Sigma0"], rtol=5e-3)

    return checks


def render_markdown_tables(
    lcdm: list[LCDMForecast],
    w0wa: list[W0WaForecast],
    mnu: list[MnuForecast],
    mg: list[MGForecast],
) -> str:
    """Render clean Markdown summary tables for reports and Pando fibers."""
    lines = [
        "# Unified UNIONS 3x2pt Forecast Comparison vs Planck CMB & DES Y6",
        "",
        "All 2D contours are centered on the shared Planck 2018 fiducial cosmology "
        f"($\\Omega_m = {FIDUCIAL_COSMO['omega_m']}$, $S_8 = {FIDUCIAL_COSMO['S_8']}$).",
        "",
        "## 1. Flat $\\Lambda$CDM Precision Ladder",
        "",
        "| Configuration | Group | $\\sigma(S_8)$ | $\\sigma(\\Omega_m)$ | $\\mathrm{FoM}(\\Omega_m, S_8)$ | $r(\\Omega_m, S_8)$ | Spec / Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for x in lcdm:
        lines.append(
            f"| {x.label} | `{x.group}` | {x.sigma_s8:.4f} | {x.sigma_om:.4f} | {x.fom_om_s8:,.0f} | {x.corr_om_s8:+.2f} | {x.model_spec} |"
        )
    lines.extend(
        [
            "",
            "## 2. Dynamic Dark Energy $(w_0, w_a)$",
            "",
            "| Configuration | Regime | $\\sigma(w_0)$ | $\\sigma(w_a)$ | DETF $\\mathrm{FoM}(w_0, w_a)$ | $r(w_0, w_a)$ |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for x in w0wa:
        lines.append(
            f"| {x.label} | `{x.group}` | {x.sigma_w0:.3f} | {x.sigma_wa:.3f} | {x.fom_w0wa:.2f} | {x.corr_w0_wa:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## 3. Neutrino Mass $\\sum m_\\nu$ ($\\Lambda$CDM + $\\sum m_\\nu$)",
            "",
            "| Configuration | Regime | $\\sigma(\\sum m_\\nu)$ [meV] | $\\sigma(S_8)$ |",
            "|---|---|---:|---:|",
        ]
    )
    for x in mnu:
        lines.append(f"| {x.label} | `{x.group}` | {x.sigma_mnu_mev:.1f} | {x.sigma_s8:.4f} |")
    lines.extend(
        [
            "",
            "## 4. Modified Gravity $(\\mu_0, \\Sigma_0)$",
            "",
            "| Configuration | Regime | $\\sigma(\\mu_0)$ | $\\sigma(\\Sigma_0)$ | $\\mathrm{FoM}(\\mu_0, \\Sigma_0)$ | $r(\\mu_0, \\Sigma_0)$ |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for x in mg:
        lines.append(
            f"| {x.label} | `{x.group}` | {x.sigma_mu0:.4f} | {x.sigma_sigma0:.4f} | {x.fom_mu0_sigma0:.1f} | {x.corr_mu0_sigma0:+.3f} |"
        )
    return "\n".join(lines) + "\n"


def run_all(out_dir: Path, verify_sources: bool = False) -> dict[str, Any]:
    """Generate JSON, Markdown tables, and all 3 publication-grade figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lcdm = build_lcdm_catalog()
    w0wa = build_w0wa_catalog()
    mnu = build_mnu_catalog()
    mg = build_mg_catalog()

    checks = verify_against_midna_sources(lcdm, w0wa, mg) if verify_sources else {}

    fig1 = out_dir / "fig1_lcdm_precision_ladder.png"
    fig2 = out_dir / "fig2_lcdm_om_s8_contours.png"
    fig3 = out_dir / "fig3_beyond_lcdm_vs_planck_desy6.png"

    plot_fig1_lcdm_precision_ladder(lcdm, fig1)
    plot_fig2_lcdm_om_s8_contours(lcdm, fig2)
    plot_fig3_beyond_lcdm(w0wa, mnu, mg, fig3)

    summary = {
        "fiducial_cosmology": FIDUCIAL_COSMO,
        "lcdm": [asdict(x) for x in lcdm],
        "w0wa": [asdict(x) for x in w0wa],
        "sum_mnu": [asdict(x) for x in mnu],
        "modified_gravity": [asdict(x) for x in mg],
        "source_verification": checks,
        "figures": [str(fig1), str(fig2), str(fig3)],
    }
    (out_dir / "unified_forecast_comparison.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "unified_forecast_comparison.md").write_text(render_markdown_tables(lcdm, w0wa, mnu, mg))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate unified UNIONS 3x2pt vs Planck & DES Y6 comparison suite.")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results", help="Output directory")
    parser.add_argument("--verify-sources", action="store_true", help="Cross-check against source JSONs on Midna")
    args = parser.parse_args()
    summary = run_all(args.out, verify_sources=args.verify_sources)
    print(f"Wrote unified comparison suite to {args.out}")
    print(f"  LCDM entries: {len(summary['lcdm'])}, w0wa: {len(summary['w0wa'])}, mnu: {len(summary['sum_mnu'])}, MG: {len(summary['modified_gravity'])}")
    if args.verify_sources:
        print(f"  Verified {len(summary['source_verification'])} source JSON assertions (all PASSED).")
    for f in summary["figures"]:
        print(f"  Figure: {f}")


if __name__ == "__main__":
    main()
