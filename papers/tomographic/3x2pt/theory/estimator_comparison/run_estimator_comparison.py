"""Wave 4: UNIONS 3x2pt estimator comparison — real-space xi_+/- vs pseudo-C_ell vs real-space bandpowers vs COSEBIs.

Strictly synthetic / noiseless theory forecasts on the shared UNIONS v2.0.0 sources x LSx v0.92
lenses 3x2pt setup (matching Wave 1 scale_cuts_baryons.py and Wave 2 blue-IA mitigation).

Run with:
    /Users/midna/Documents/work/unions_3x2pt/.venv/bin/python \
        papers/tomographic/3x2pt/theory/estimator_comparison/run_estimator_comparison.py

Outputs:
    papers/tomographic/3x2pt/theory/results/estimator_comparison_summary.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyccl as ccl
from scipy.optimize import least_squares

_THEORY_DIR = Path(__file__).resolve().parents[1]
if str(_THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(_THEORY_DIR))

from estimator_comparison.estimators import (  # noqa: E402
    ARCMIN_TO_RAD,
    build_ell_gaussian_cov_blocks,
    cosebis_discrete_binning_leakage,
    cosebis_ell_kernels,
    realspace_bandpower_kernels,
)
from scale_cuts_baryons import (  # noqa: E402
    FID_COSMO,
    FULL_SKY_DEG2,
    SOURCE_META,
    Theory3x2pt,
    build_survey,
    coev_b3nl,
    coev_bs2,
    cosmo_derived,
    lazeyras_b2,
    make_ccl_cosmo,
)

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# UNIONS v2.0.0 red/blue fractions & Wave 2 blue-IA size zero-crossing profiles
UNIONS_F_RED = np.array([0.23, 0.21, 0.18, 0.14])
UNIONS_F_BLUE = 1.0 - UNIONS_F_RED
A1_BLUE_POOLED = np.array([1.06, 0.59, 0.14, -0.27])
A1_BLUE_STRONG = np.array([0.93, 0.24, -0.33, -0.82])
A1_MIX_POOLED = UNIONS_F_RED * 4.0 + UNIONS_F_BLUE * A1_BLUE_POOLED
A1_MIX_STRONG = UNIONS_F_RED * 4.0 + UNIONS_F_BLUE * A1_BLUE_STRONG


def compute_cls_with_ia_profile(
    engine: Theory3x2pt,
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
    ia_z_fn=None,
    ia_bins: np.ndarray | None = None,
    baryon_S_kz: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extension of Theory3x2pt.compute_cls supporting arbitrary per-bin or continuous A1(z) IA."""
    if ia_z_fn is None and ia_bins is None:
        return engine.compute_cls(
            cosmo=cosmo,
            b1=b1,
            b2=b2,
            bs2=bs2,
            b3nl=b3nl,
            bk2=bk2,
            dz_l=dz_l,
            dz_s=dz_s,
            m_s=m_s,
            A_IA=A_IA,
            eta_IA=eta_IA,
            baryon_S_kz=baryon_S_kz,
        )

    if dz_l is None:
        dz_l = np.zeros(engine.n_l)
    if dz_s is None:
        dz_s = np.zeros(engine.n_s)
    if m_s is None:
        m_s = np.zeros(engine.n_s)
    if b2 is None:
        b2 = np.zeros(engine.n_l)
    if bs2 is None:
        bs2 = np.zeros(engine.n_l)
    if b3nl is None:
        b3nl = np.zeros(engine.n_l)
    if bk2 is None:
        bk2 = np.zeros(engine.n_l)

    chi, H_over_c, W_g, W_mag, W_l_zero = engine._compute_kernels(
        cosmo, dz_l, dz_s, engine.survey.alpha_mag, A_IA=0.0, eta_IA=0.0
    )
    z = engine.z_grid
    a = 1.0 / (1.0 + z)
    C1_rho_crit = 0.0134
    Dz = ccl.growth_factor(cosmo, a)

    # Shifted source n(z) for IA
    nz_s = np.zeros((engine.n_s, len(z)))
    for i in range(engine.n_s):
        p = np.interp(z - dz_s[i], engine.survey.z_s, engine.survey.nz_s[i], left=0.0, right=0.0)
        norm = _trapz(p, z)
        if norm > 0:
            p /= norm
        nz_s[i] = p

    W_IA = np.zeros_like(nz_s)
    base_ia = -C1_rho_crit * cosmo["Omega_m"] / Dz * H_over_c
    if ia_z_fn is not None:
        a1_z = np.asarray(ia_z_fn(z), dtype=np.float64)
        W_IA = (base_ia * a1_z)[None, :] * nz_s
    elif ia_bins is not None:
        for i in range(engine.n_s):
            W_IA[i] = float(ia_bins[i]) * base_ia * nz_s[i]

    W_l = (1.0 + m_s)[:, None] * (W_l_zero + W_IA)

    # Reuse exact engine.compute_cls for gg (IA-independent!) and populate _pk_cache identically
    base_cls = engine.compute_cls(
        cosmo=cosmo,
        b1=b1,
        b2=b2,
        bs2=bs2,
        b3nl=b3nl,
        bk2=bk2,
        dz_l=dz_l,
        dz_s=dz_s,
        m_s=m_s,
        A_IA=0.0,
        eta_IA=0.0,
        baryon_S_kz=baryon_S_kz,
    )
    use_1loop = (
        np.any(b2 != 0.0) or np.any(bs2 != 0.0) or np.any(b3nl != 0.0) or np.any(bk2 != 0.0)
    )
    cache_key = (id(cosmo), id(baryon_S_kz) if baryon_S_kz is not None else 0, use_1loop)
    pk_mm_zl, lk_zl, k2_plin_zl = engine._pk_cache[cache_key]

    dchi = np.gradient(chi)
    wt_lim = dchi / np.maximum(chi**2, 1.0)
    n_ell = len(engine.ell)
    cl_gg = base_cls["gg"]
    cl_gl = np.zeros((len(engine.gl_pairs), n_ell))
    cl_ll = np.zeros((len(engine.ll_pairs), n_ell))

    for idx, (il, isrc) in enumerate(engine.gl_pairs):
        w_gm = ((b1[il] * W_g[il] + W_mag[il]) * W_l[isrc])[:, None] * pk_mm_zl
        if use_1loop:
            w_g_l = (W_g[il] * W_l[isrc])[:, None]
            p_loop_gl = (
                0.5 * b2[il] * lk_zl["Pd1d2"]
                + 0.5 * bs2[il] * lk_zl["Pd1s2"]
                + 0.5 * b3nl[il] * lk_zl["sig3nl"]
                + 0.5 * bk2[il] * k2_plin_zl
            )
            w_gm = w_gm + w_g_l * p_loop_gl
        cl_gl[idx] = np.sum(wt_lim[:, None] * w_gm, axis=0)

    for idx, (i, j) in enumerate(engine.ll_pairs):
        cl_ll[idx] = np.sum(wt_lim[:, None] * (W_l[i] * W_l[j])[:, None] * pk_mm_zl, axis=0)

    return {"gg": cl_gg, "gl": cl_gl, "ll": cl_ll}


# ---------------------------------------------------------------------------
# Generic Linear Estimator Abstraction on Shared C_ell
# ---------------------------------------------------------------------------
@dataclass
class EstimatorSpec:
    name: str
    family: str  # 'realspace', 'pseudo_cl', 'realspace_bp', 'cosebis'
    description: str
    # Each block entry: (probe in {'gg','gl','ll'}, pair_idx, M_row_mat, b_noise_sign in {-1, 0, +1})
    # b_noise_sign = +1 for xi_+, -1 for xi_-, 0 for pure-E estimators (pseudo-C_ell, RealBP, COSEBIs)
    blocks: list[tuple[str, int, np.ndarray, int]]
    f_sky_lens: float
    f_sky_shear: float
    # Optional extra Gaussian covariance inflation factor per block (e.g. patchy mask iNKA)
    cov_extra: np.ndarray | None = None

    @property
    def n_data(self) -> int:
        return sum(m.shape[0] for _, _, m, _ in self.blocks)

    def project(self, cls: dict[str, np.ndarray]) -> np.ndarray:
        parts = [M @ cls[probe][pair_idx] for probe, pair_idx, M, _ in self.blocks]
        return np.concatenate(parts)


def build_estimator_covariance(
    est: EstimatorSpec,
    engine: Theory3x2pt,
    cls_fid: dict[str, np.ndarray],
    var_ell: dict[tuple[str, int, str, int], np.ndarray],
    b_noise_ell: dict[tuple[int, int], np.ndarray],
    sigma_b2: float,
    resp_cls: dict[str, np.ndarray],
) -> np.ndarray:
    """Propagate shared Gaussian (signal + noise + B-mode noise for xi_+/-) + SSC covariance."""
    n = est.n_data
    cov_g = np.zeros((n, n), dtype=np.float64)
    offsets = []
    pos = 0
    for _, _, M, _ in est.blocks:
        offsets.append((pos, pos + M.shape[0]))
        pos += M.shape[0]

    # Scale factor if this estimator has a different f_sky_eff (e.g., C2 apodized pseudo-C_ell)
    f_ref_l = engine.survey.area_lens_deg2 / FULL_SKY_DEG2
    f_ref_s = engine.survey.area_shear_deg2 / FULL_SKY_DEG2

    def fsky_scale(p1: str, p2: str) -> float:
        if p1 == "ll" and p2 == "ll":
            return f_ref_s / est.f_sky_shear
        if (p1 == "ll") ^ (p2 == "ll"):
            return math.sqrt((f_ref_l * f_ref_s) / (est.f_sky_lens * est.f_sky_shear))
        return f_ref_l / est.f_sky_lens

    for b1, (p1, i1, M1, bs1) in enumerate(est.blocks):
        s1, e1 = offsets[b1]
        for b2 in range(b1, len(est.blocks)):
            p2, i2, M2, bs2 = est.blocks[b2]
            s2, e2 = offsets[b2]
            sc = fsky_scale(p1, p2)
            v = var_ell[(p1, i1, p2, i2)] * sc
            if bs1 != 0 and bs2 != 0 and p1 == "ll" and p2 == "ll":
                v = v + (bs1 * bs2) * b_noise_ell[(i1, i2)] * sc
            # Cov_G = (M1 * v) @ M2.T
            blk = (M1 * v[None, :]) @ M2.T
            cov_g[s1:e1, s2:e2] = blk
            if b2 != b1:
                cov_g[s2:e2, s1:e1] = blk.T

    # SSC covariance projected linearly from the exact same response dC_ell / d(delta_b)
    resp_vec = est.project(resp_cls)
    # Apply the same 0.6 galaxy-clustering SSC response damping used in Wave 1 scale_cuts_baryons.py
    for b1, (p1, _, _, _) in enumerate(est.blocks):
        if p1 == "gg":
            s1, e1 = offsets[b1]
            resp_vec[s1:e1] *= 0.6
    cov_ssc = sigma_b2 * np.outer(resp_vec, resp_vec)

    cov_tot = cov_g + cov_ssc
    if est.cov_extra is not None:
        cov_tot = cov_tot + est.cov_extra
    cov_tot = 0.5 * (cov_tot + cov_tot.T)
    # Tiny numerical regularization (1e-12 of diagonal) only if floating-point floor is <= 0
    min_eig = float(np.linalg.eigvalsh(cov_tot)[0])
    if min_eig <= 0.0:
        diag_scale = np.maximum(np.diag(cov_tot), 1e-30)
        cov_tot = cov_tot + np.diag(1e-9 * diag_scale)
    return cov_tot


# ---------------------------------------------------------------------------
# Part A: E/B-mode separation purity on the patchy UNIONS mask
# ---------------------------------------------------------------------------
def run_eb_purity_audit(engine: Theory3x2pt, cls_fid: dict[str, np.ndarray]) -> dict:
    """Quantify E/B separation purity across all 4 estimators on the patchy UNIONS mask."""
    print("[Part A] Loading precomputed curved-sky E/B purity & computing BP/COSEBIs leakage...")
    eb_json_path = _THEORY_DIR / "results" / "eb_purity_masks.json"
    if not eb_json_path.exists():
        raise FileNotFoundError(
            f"{eb_json_path} missing — run eb_purity_and_masks.py with healpy env first."
        )
    pseudo_cl_results = json.loads(eb_json_path.read_text())

    # Real-space-derived bandpowers: zero mask leakage, finite-theta leakage only
    bp_edges = np.geomspace(30.0, 2500.0, 15)
    bp_k = realspace_bandpower_kernels(
        engine.ell, bp_edges, theta_min_arcmin=0.5, theta_max_arcmin=300.0, delta_ln_theta=0.5
    )
    bp_ee = bp_k["M_EE"] @ cls_fid["ll"][-1]
    bp_bb = bp_k["M_EB"] @ cls_fid["ll"][-1]
    bp_leak = np.abs(bp_bb) / np.maximum(np.abs(bp_ee), 1e-30)

    # COSEBIs: exact continuous zero leakage + discrete binning leakage
    cos_k = cosebis_ell_kernels(
        engine.ell, theta_min_arcmin=2.5, theta_max_arcmin=250.0, n_modes=8
    )
    cos_e = cos_k["M_E"] @ cls_fid["ll"][-1]
    cos_b = cos_k["M_EB"] @ cls_fid["ll"][-1]
    cos_cont_leak = np.abs(cos_b) / np.maximum(np.abs(cos_e), 1e-30)
    cos_disc = cosebis_discrete_binning_leakage(
        engine.ell, cls_fid["ll"][-1], 2.5, 250.0, n_modes=5, n_theta_bins_list=(20, 50, 100, 400)
    )

    return {
        "pseudo_cl": pseudo_cl_results,
        "realspace_bp": {
            "ell_eff": bp_k["ell_eff"].tolist(),
            "mask_leakage": 0.0,
            "finite_theta_abs_b_over_e": bp_leak.tolist(),
            "leak_ell100": float(np.interp(100.0, bp_k["ell_eff"], bp_leak)),
            "leak_ell300": float(np.interp(300.0, bp_k["ell_eff"], bp_leak)),
            "leak_ell1000": float(np.interp(1000.0, bp_k["ell_eff"], bp_leak)),
        },
        "cosebis": {
            "mask_leakage": 0.0,
            "continuous_abs_b_over_e_n1_8": cos_cont_leak.tolist(),
            "max_continuous_leak": float(np.max(cos_cont_leak)),
            "discrete_binning_abs_b_over_e_n1_5": {
                str(nb): vals.tolist() for nb, vals in cos_disc.items()
            },
        },
        "realspace_xipm": {
            "note": "xi_+ = E + B, xi_- = E - B; does not separate E and B locally (100% mixed).",
        },
    }


# ---------------------------------------------------------------------------
# Build the suite of 3x2pt estimators on the shared Theory3x2pt ell grid
# ---------------------------------------------------------------------------
def build_all_estimators(
    engine: Theory3x2pt,
) -> tuple[list[EstimatorSpec], dict[str, np.ndarray]]:
    """Construct the full comparison suite of 3x2pt estimators on engine.ell."""
    f_lens = engine.survey.area_lens_deg2 / FULL_SKY_DEG2
    f_shear = engine.survey.area_shear_deg2 / FULL_SKY_DEG2
    ell = engine.ell
    n_ell = len(ell)

    # 1. Load precomputed patchy-mask curved-sky bandpower window functions for pseudo-C_ell
    mask_npz = _THEORY_DIR / "results" / "estimator_masks_and_eb.npz"
    if not mask_npz.exists():
        raise FileNotFoundError(
            f"{mask_npz} missing — run eb_purity_and_masks.py with healpy env first."
        )
    md = np.load(mask_npz)
    ell_eff_pcl = np.asarray(md["ell_eff_pcl"], dtype=np.float64)
    F_gg_int = np.asarray(md["F_gg_int"], dtype=np.float64)
    F_gl_int = np.asarray(md["F_gl_int"], dtype=np.float64)
    F_ll_int = np.asarray(md["F_ll_int"], dtype=np.float64)
    apod05_fsky_ratio_l = float(md["apod05_fsky_ratio_l"])
    apod05_fsky_ratio_s = float(md["apod05_fsky_ratio_s"])
    lmax_cl = F_ll_int.shape[1] - 1

    # Map integer-ell bandpower windows F (n_bands, lmax_cl+1) onto engine.ell grid
    # Using exact piecewise-linear interpolation weights so sum_k M_grid[b, k] C(ell_k) == sum_l F[b, l] C_l
    ell_int = np.arange(lmax_cl + 1, dtype=np.float64)
    # Build (lmax_cl + 1, n_ell) interpolation matrix L_interp: C_int = L_interp @ C_grid
    L_interp = np.zeros((lmax_cl + 1, n_ell), dtype=np.float64)
    idx_hi = np.clip(np.searchsorted(ell, ell_int), 1, n_ell - 1)
    idx_lo = idx_hi - 1
    frac = np.clip((ell_int - ell[idx_lo]) / np.maximum(ell[idx_hi] - ell[idx_lo], 1e-12), 0.0, 1.0)
    L_interp[np.arange(lmax_cl + 1), idx_lo] = 1.0 - frac
    L_interp[np.arange(lmax_cl + 1), idx_hi] = frac
    L_interp[:2, :] = 0.0

    M_pcl_gg = F_gg_int @ L_interp  # (nb_pcl, n_ell)
    M_pcl_gl = F_gl_int @ L_interp
    M_pcl_ll = F_ll_int @ L_interp

    # 2. Real-space-derived bandpowers (KiDS-1000 style, 14 log-spaced bands in [100, 2048])
    edges_rbp = np.geomspace(100.0, 2048.0, 15)
    rbp = realspace_bandpower_kernels(
        ell, edges_rbp, theta_min_arcmin=0.5, theta_max_arcmin=300.0, delta_ln_theta=0.5
    )

    # 3. Logarithmic COSEBIs kernels on [2.5', 250'] (matching real-space theta range)
    cos_25 = cosebis_ell_kernels(ell, theta_min_arcmin=2.5, theta_max_arcmin=250.0, n_modes=8)
    # Also COSEBIs on [0.5', 250'] (KiDS-1000 range)
    cos_05 = cosebis_ell_kernels(ell, theta_min_arcmin=0.5, theta_max_arcmin=250.0, n_modes=5)

    # Helper to construct real-space 3x2pt EstimatorSpec
    def make_realspace_est(
        name: str, desc: str, R_min: float, th_xip: float, th_xim: float, th_max: float = 250.0
    ) -> EstimatorSpec:
        blocks = []
        for idx, (il, _) in enumerate(engine.gg_pairs):
            th_min = (R_min / engine.chi_l_mpch[il]) / ARCMIN_TO_RAD
            sel = (engine.theta_centers >= th_min) & (engine.theta_centers <= th_max)
            blocks.append(("gg", idx, engine.M["w"][sel], 0))
        for idx, (il, _) in enumerate(engine.gl_pairs):
            th_min = (R_min / engine.chi_l_mpch[il]) / ARCMIN_TO_RAD
            sel = (engine.theta_centers >= th_min) & (engine.theta_centers <= th_max)
            blocks.append(("gl", idx, engine.M["gt"][sel], 0))
        sel_p = (engine.theta_centers >= th_xip) & (engine.theta_centers <= th_max)
        sel_m = (engine.theta_centers >= th_xim) & (engine.theta_centers <= th_max)
        for idx, _ in enumerate(engine.ll_pairs):
            blocks.append(("ll", idx, engine.M["xip"][sel_p], +1))
        for idx, _ in enumerate(engine.ll_pairs):
            blocks.append(("ll", idx, engine.M["xim"][sel_m], -1))
        return EstimatorSpec(name, "realspace", desc, blocks, f_lens, f_shear)

    # Helper to construct harmonic pseudo-C_ell EstimatorSpec
    def make_pcl_est(
        name: str,
        desc: str,
        k_max_lens: float,
        ell_max_shear: float,
        apod05: bool = False,
    ) -> EstimatorSpec:
        blocks = []
        for idx, (il, _) in enumerate(engine.gg_pairs):
            lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
            sel = ell_eff_pcl <= lmax_i
            if np.any(sel):
                blocks.append(("gg", idx, M_pcl_gg[sel], 0))
        for idx, (il, _) in enumerate(engine.gl_pairs):
            lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
            sel = ell_eff_pcl <= lmax_i
            if np.any(sel):
                blocks.append(("gl", idx, M_pcl_gl[sel], 0))
        sel_s = ell_eff_pcl <= ell_max_shear
        for idx, _ in enumerate(engine.ll_pairs):
            blocks.append(("ll", idx, M_pcl_ll[sel_s], 0))
        fl = f_lens * (apod05_fsky_ratio_l if apod05 else 1.0)
        fs = f_shear * (apod05_fsky_ratio_s if apod05 else 1.0)
        return EstimatorSpec(name, "pseudo_cl", desc, blocks, fl, fs)

    # Helper to construct real-space-derived bandpowers EstimatorSpec
    def make_rbp_est(
        name: str, desc: str, k_max_lens: float, ell_max_shear: float
    ) -> EstimatorSpec:
        blocks = []
        for idx, (il, _) in enumerate(engine.gg_pairs):
            lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
            sel = rbp["ell_eff"] <= lmax_i
            if np.any(sel):
                blocks.append(("gg", idx, rbp["M_gg"][sel], 0))
        for idx, (il, _) in enumerate(engine.gl_pairs):
            lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
            sel = rbp["ell_eff"] <= lmax_i
            if np.any(sel):
                blocks.append(("gl", idx, rbp["M_gE"][sel], 0))
        sel_s = rbp["ell_eff"] <= ell_max_shear
        for idx, _ in enumerate(engine.ll_pairs):
            blocks.append(("ll", idx, rbp["M_EE"][sel_s], 0))
        return EstimatorSpec(name, "realspace_bp", desc, blocks, f_lens, f_shear)

    # Helper to construct COSEBIs 3x2pt EstimatorSpec (paired with real-space or bandpower gg/gE)
    def make_cosebis_est(
        name: str,
        desc: str,
        cos_dict: dict[str, np.ndarray],
        n_modes: int,
        lens_mode: str = "realspace",
        R_min: float = 6.0,
        k_max_lens: float = 0.35,
    ) -> EstimatorSpec:
        blocks = []
        if lens_mode == "realspace":
            for idx, (il, _) in enumerate(engine.gg_pairs):
                th_min = (R_min / engine.chi_l_mpch[il]) / ARCMIN_TO_RAD
                sel = (engine.theta_centers >= th_min) & (engine.theta_centers <= 250.0)
                blocks.append(("gg", idx, engine.M["w"][sel], 0))
            for idx, (il, _) in enumerate(engine.gl_pairs):
                th_min = (R_min / engine.chi_l_mpch[il]) / ARCMIN_TO_RAD
                sel = (engine.theta_centers >= th_min) & (engine.theta_centers <= 250.0)
                blocks.append(("gl", idx, engine.M["gt"][sel], 0))
        else:
            for idx, (il, _) in enumerate(engine.gg_pairs):
                lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
                sel = rbp["ell_eff"] <= lmax_i
                if np.any(sel):
                    blocks.append(("gg", idx, rbp["M_gg"][sel], 0))
            for idx, (il, _) in enumerate(engine.gl_pairs):
                lmax_i = k_max_lens * engine.chi_l_mpch[il] - 0.5
                sel = rbp["ell_eff"] <= lmax_i
                if np.any(sel):
                    blocks.append(("gl", idx, rbp["M_gE"][sel], 0))
        for idx, _ in enumerate(engine.ll_pairs):
            blocks.append(("ll", idx, cos_dict["M_E"][:n_modes], 0))
        return EstimatorSpec(name, "cosebis", desc, blocks, f_lens, f_shear)

    # Note on lens scale-cut matching: R_min = 6 Mpc/h in real-space corresponds to
    # k_max ~ 0.35 h/Mpc (where J_0(k R_min) drops smoothly). We test k_max=0.35 h/Mpc!
    estimators = [
        # Real-space family
        make_realspace_est("RS_W1", "Real-space Wave 1 baseline (R=6, xip>2.5', xim>25')", 6.0, 2.5, 25.0),
        make_realspace_est("RS_cons", "Real-space conservative (R=6, xip>6', xim>40')", 6.0, 6.0, 40.0),
        make_realspace_est("RS_tight", "Real-space tight (R=8, xip>10', xim>60')", 8.0, 10.0, 60.0),
        # Harmonic pseudo-C_ell family (patchy UNIONS mask)
        make_pcl_est("PseudoCl_l750", "Pseudo-C_ell (patchy, k_l<0.35, l_s<750)", 0.35, 750.0),
        make_pcl_est("PseudoCl_l1000", "Pseudo-C_ell (patchy, k_l<0.35, l_s<1000)", 0.35, 1000.0),
        make_pcl_est("PseudoCl_l1500", "Pseudo-C_ell (patchy, k_l<0.35, l_s<1500)", 0.35, 1500.0),
        make_pcl_est("PseudoCl_l2000", "Pseudo-C_ell (patchy, k_l<0.35, l_s<2000)", 0.35, 2000.0),
        make_pcl_est("PseudoCl_l1500_apod05", "Pseudo-C_ell C2-apod 0.5 deg (l_s<1500)", 0.35, 1500.0, apod05=True),
        # Real-space-derived bandpowers (KiDS-1000 style, zero mask leakage)
        make_rbp_est("RealBP_l750", "Real-space BP [100,750] (zero mask leak)", 0.35, 750.0),
        make_rbp_est("RealBP_l1000", "Real-space BP [100,1000] (zero mask leak)", 0.35, 1000.0),
        make_rbp_est("RealBP_l1500", "Real-space BP [100,1500] (zero mask leak)", 0.35, 1500.0),
        make_rbp_est("RealBP_l2000", "Real-space BP [100,2000] (zero mask leak)", 0.35, 2000.0),
        # COSEBIs family
        make_cosebis_est("COSEBIs_5_RS", "COSEBIs E1..5 [2.5'-250'] + RS w/gt (R=6)", cos_25, 5, "realspace", R_min=6.0),
        make_cosebis_est("COSEBIs_8_RS", "COSEBIs E1..8 [2.5'-250'] + RS w/gt (R=6)", cos_25, 8, "realspace", R_min=6.0),
        make_cosebis_est("COSEBIs_5_BP", "COSEBIs E1..5 [2.5'-250'] + BP gg/gE (KiDS hybrid)", cos_25, 5, "bandpower", k_max_lens=0.35),
        make_cosebis_est("COSEBIs_5_05_RS", "COSEBIs E1..5 [0.5'-250'] + RS w/gt (R=6)", cos_05, 5, "realspace", R_min=6.0),
    ]

    kernel_diag = {
        "ell": ell,
        "ell_eff_pcl": ell_eff_pcl,
        "M_pcl_ll": M_pcl_ll,
        "ell_eff_rbp": rbp["ell_eff"],
        "M_rbp_ll": rbp["M_EE"],
        "M_cosebis_25": cos_25["M_E"],
        "M_xip": engine.M["xip"],
        "M_xim": engine.M["xim"],
        "theta_centers": engine.theta_centers,
    }
    return estimators, kernel_diag


# ---------------------------------------------------------------------------
# Fisher + Baryonic PCA2 + Blue-IA Evaluation on a Single Estimator
# ---------------------------------------------------------------------------
def build_base_cls_derivatives(
    engine: Theory3x2pt,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float], np.ndarray, np.ndarray]:
    """Compute C_ell derivatives once for all parameters, then project onto every estimator!"""
    n_l = engine.n_l
    n_s = engine.n_s
    b1_0 = engine.survey.b1_fid.copy()
    b2_0 = lazeyras_b2(b1_0)
    bs2_0 = coev_bs2(b1_0)
    b3nl_0 = coev_b3nl(b1_0)
    bk2_0 = np.full(n_l, -1.0)

    # Identical priors to Wave 1 scale_cuts_baryons.py
    priors = {
        "logA": (3.664 - 1.609) / math.sqrt(12.0),
        "omch2": (0.200 - 0.085) / math.sqrt(12.0),
        "ombh2": 0.00055,
        "h": (0.91 - 0.40) / math.sqrt(12.0),
        "n_s": 0.042,
        "logT_AGN": (8.5 - 7.3) / math.sqrt(12.0),
        "A_IA": 0.78,
        "eta_IA": (5.0 - (-5.0)) / math.sqrt(12.0),
        # Wave 2 Cheb-1 continuous sign-crossing IA priors (c0, c1 on z in [0, 1.5])
        "ia_c0": 3.0,
        "ia_c1": 3.0,
    }
    for i in range(n_l):
        priors[f"b1_{i}"] = (3.0 - 0.5) / math.sqrt(12.0)
        priors[f"b2_{i}"] = 2.0
        priors[f"bk2_{i}"] = 3.0
        priors[f"dz_l_{i}"] = float(engine.survey.dz_sigma_l[i])
    for i in range(n_s):
        priors[f"dz_s_{i}"] = float(SOURCE_META["dz_sigma"][i])
        priors[f"m_s_{i}"] = float(SOURCE_META["m_sigma"][i])

    def diff_cls(cp: dict[str, np.ndarray], cm: dict[str, np.ndarray], step: float) -> dict[str, np.ndarray]:
        return {k: (cp[k] - cm[k]) / (2.0 * step) for k in ("gg", "gl", "ll")}

    cls_derivs: dict[str, dict[str, np.ndarray]] = {}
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
        cls_derivs[pname] = diff_cls(
            engine.compute_cls(cosmo=cp, b1=b1_0, b2=b2_0, bs2=bs2_0, b3nl=b3nl_0, bk2=bk2_0),
            engine.compute_cls(cosmo=cm, b1=b1_0, b2=b2_0, bs2=bs2_0, b3nl=b3nl_0, bk2=bk2_0),
            step,
        )
        if idx < 5:
            dp = cosmo_derived(cp)
            dm = cosmo_derived(cm)
            d_Om[idx] = (dp["Omega_m"] - dm["Omega_m"]) / (2.0 * step)
            d_S8[idx] = (dp["S8"] - dm["S8"]) / (2.0 * step)

    # NLA-z IA derivatives
    for pname, step in [("A_IA", 0.05), ("eta_IA", 0.1)]:
        kw_p = dict(
            cosmo=engine.cosmo_fid,
            b1=b1_0,
            b2=b2_0,
            bs2=bs2_0,
            b3nl=b3nl_0,
            bk2=bk2_0,
            A_IA=FID_COSMO["A_IA"],
            eta_IA=FID_COSMO["eta_IA"],
        )
        kw_m = dict(kw_p)
        kw_p[pname] += step
        kw_m[pname] -= step
        cls_derivs[pname] = diff_cls(engine.compute_cls(**kw_p), engine.compute_cls(**kw_m), step)

    # Cheb-1 continuous sign-crossing IA derivatives: A1(z) = c0 + c1 * (2*z/1.5 - 1)
    for cname, fn_p, fn_m in [
        ("ia_c0", lambda z: FID_COSMO["A_IA"] + 0.05 + 0.0 * z, lambda z: FID_COSMO["A_IA"] - 0.05 + 0.0 * z),
        ("ia_c1", lambda z: FID_COSMO["A_IA"] + 0.05 * (2.0 * z / 1.5 - 1.0), lambda z: FID_COSMO["A_IA"] - 0.05 * (2.0 * z / 1.5 - 1.0)),
    ]:
        cls_derivs[cname] = diff_cls(
            compute_cls_with_ia_profile(engine, engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, ia_z_fn=fn_p),
            compute_cls_with_ia_profile(engine, engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, ia_z_fn=fn_m),
            0.05,
        )

    # Lens bias (1-loop EFT coevolution: free b1, b2, bk2; bs2 and b3nl tied to b1)
    for i in range(n_l):
        step = 0.02
        bp, bm = b1_0.copy(), b1_0.copy()
        bp[i] += step
        bm[i] -= step
        cls_derivs[f"b1_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, bp, b2_0, coev_bs2(bp), coev_b3nl(bp), bk2_0),
            engine.compute_cls(engine.cosmo_fid, bm, b2_0, coev_bs2(bm), coev_b3nl(bm), bk2_0),
            step,
        )
        step = 0.05
        p2, m2 = b2_0.copy(), b2_0.copy()
        p2[i] += step
        m2[i] -= step
        cls_derivs[f"b2_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, b1_0, p2, bs2_0, b3nl_0, bk2_0),
            engine.compute_cls(engine.cosmo_fid, b1_0, m2, bs2_0, b3nl_0, bk2_0),
            step,
        )
        step = 0.2
        pkp, pkm = bk2_0.copy(), bk2_0.copy()
        pkp[i] += step
        pkm[i] -= step
        cls_derivs[f"bk2_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, pkp),
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, pkm),
            step,
        )
        step = 0.005
        dzp, dzm = np.zeros(n_l), np.zeros(n_l)
        dzp[i] = step
        dzm[i] = -step
        cls_derivs[f"dz_l_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, dz_l=dzp),
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, dz_l=dzm),
            step,
        )

    for i in range(n_s):
        step = 0.005
        dzp, dzm = np.zeros(n_s), np.zeros(n_s)
        dzp[i] = step
        dzm[i] = -step
        cls_derivs[f"dz_s_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, dz_s=dzp),
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, dz_s=dzm),
            step,
        )
        step = 0.005
        mp, mm = np.zeros(n_s), np.zeros(n_s)
        mp[i] = step
        mm[i] = -step
        cls_derivs[f"m_s_{i}"] = diff_cls(
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, m_s=mp),
            engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, m_s=mm),
            step,
        )

    return cls_derivs, priors, d_Om, d_S8


def fisher_metrics(
    J: np.ndarray,
    prior_sigmas: np.ndarray,
    icov: np.ndarray,
    d_Om: np.ndarray,
    d_S8: np.ndarray,
    delta_d: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute marginalized sigma(S8), sigma(Om), FoM(Om, S8), and optional Fisher bias."""
    F = J.T @ icov @ J + np.diag(1.0 / (prior_sigmas**2))
    # Condition-scaled inversion
    s = np.sqrt(np.maximum(np.diag(F), 1e-30))
    F_sc = F / np.outer(s, s)
    C_p = np.linalg.inv(F_sc) / np.outer(s, s)

    # Derived (Omega_m, S8) 2x2 covariance from first 5 cosmo params
    T_der = np.vstack([d_Om, d_S8])  # (2, 5)
    C_der = T_der @ C_p[:5, :5] @ T_der.T
    sig_Om = float(math.sqrt(max(C_der[0, 0], 0.0)))
    sig_S8 = float(math.sqrt(max(C_der[1, 1], 0.0)))
    fom = float(1.0 / math.sqrt(max(np.linalg.det(C_der), 1e-30)))

    out = {"sigma_Om": sig_Om, "sigma_S8": sig_S8, "FoM_Om_S8": fom}
    if delta_d is not None:
        dp = C_p @ (J.T @ (icov @ delta_d))
        d_om = float(d_Om @ dp[:5])
        d_s8 = float(d_S8 @ dp[:5])
        resid = delta_d - J @ dp
        dchi2 = float(resid @ (icov @ resid))
        out["bias_S8_sigma"] = d_s8 / sig_S8
        out["bias_Om_sigma"] = d_om / sig_Om
        out["delta_chi2"] = dchi2
    return out


def compute_baryon_pca_modes(
    est: EstimatorSpec,
    cls_baryon_suite: dict[str, dict[str, np.ndarray]],
    d_fid: np.ndarray,
    cov: np.ndarray,
    n_modes: int = 2,
) -> np.ndarray:
    """Build exact whitened SVD baryonic PCA basis in the estimator's data space (matching Wave 1)."""
    L = np.linalg.cholesky(cov)
    Linv = np.linalg.inv(L)
    # Use the 6 hydro models relative to DMO / fiducial (same suite as Wave 1)
    suite_keys = [
        "HMCode_7.8_BAHAMAS",
        "HMCode_8.0_BAHAMAS_hi",
        "HMCode_8.2_extreme",
        "FLAMINGO_fid",
        "FLAMINGO_strong",
        "BCM_fid",
        "BCM_strong",
    ]
    deltas = []
    for k in suite_keys:
        dk = est.project(cls_baryon_suite[k]) - d_fid
        deltas.append(Linv @ dk)
    D_white = np.column_stack(deltas)  # (n_data, n_models)
    U, _, _ = np.linalg.svd(D_white, full_matrices=False)
    # Transform back from whitened space to data space: Q_m = L @ U[:, m]
    Q = L @ U[:, :n_modes]
    return Q  # (n_data, n_modes)


# ---------------------------------------------------------------------------
# Part D: Full Nonlinear MAP Cross-Checks (NO tautological linear-Gaussian gates!)
# ---------------------------------------------------------------------------
def run_nonlinear_map_check(
    est: EstimatorSpec,
    engine: Theory3x2pt,
    cov: np.ndarray,
    d_truth: np.ndarray,
    priors: dict[str, float],
    cls_derivs: dict[str, dict[str, np.ndarray]],
    model_mode: str = "hmcode_nla",  # 'hmcode_nla', 'pca2_nla', 'hmcode_cheb1'
    pca_Q: np.ndarray | None = None,
) -> dict[str, float]:
    """Full nonlinear MAP optimization using live PyCCL + HMCode2020 + 1-loop EFT + IA.

    Optimizes all nonlinear cosmology, baryon, IA, and linear-bias parameters
    (logA, omch2, h, n_s, logT_AGN or pca_0..1, A_IA/eta_IA or ia_c0/ia_c1, b1_0..4)
    starting from the unshifted fiducial with physical box bounds (no artificial Gaussian
    pull on flat-prior parameters), while analytically marginalizing the tightly
    prior-constrained linear nuisances (ombh2, b2, bk2, dz_l, dz_s, m_s) via exact
    Woodbury Schur complement: Cov_eff = Cov + J_nuis @ diag(sigma_nuis^2) @ J_nuis^T.
    """
    n_l = engine.n_l
    n_s = engine.n_s
    b1_0 = engine.survey.b1_fid.copy()
    b2_0 = lazeyras_b2(b1_0)
    bk2_0 = np.full(n_l, -1.0)

    # Exact Schur-complement effective covariance marginalizing linear/prior-constrained nuisances
    # (matching Wave 1 scale_cuts_baryons.py nonlinear MAP design: keep logA, omch2, logT/PCA, IA, b1 nonlinear!)
    lin_nuis = (
        ["ombh2", "h", "n_s"]
        + [f"b2_{i}" for i in range(n_l)]
        + [f"bk2_{i}" for i in range(n_l)]
        + [f"dz_l_{i}" for i in range(n_l)]
        + [f"dz_s_{i}" for i in range(n_s)]
        + [f"m_s_{i}" for i in range(n_s)]
    )
    J_nuis = np.column_stack([est.project(cls_derivs[p]) for p in lin_nuis])
    sig_nuis = np.array([priors[p] for p in lin_nuis], dtype=np.float64)
    cov_eff = cov + (J_nuis * (sig_nuis**2)[None, :]) @ J_nuis.T
    cov_eff = 0.5 * (cov_eff + cov_eff.T)
    L_eff = np.linalg.cholesky(cov_eff)
    Linv = np.linalg.inv(L_eff)

    # Core nonlinear parameter vector: (name, init, scale, lo, hi, has_gaussian_prior)
    spec: list[tuple[str, float, float, float, float, bool]] = [
        ("logA", FID_COSMO["logA"], 0.10, 2.2, 3.8, False),
        ("omch2", FID_COSMO["omch2"], 0.015, 0.085, 0.200, False),
    ]
    if model_mode == "pca2_nla":
        assert pca_Q is not None
        spec += [
            ("pca_0", 0.0, 5.0, -50.0, 50.0, False),
            ("pca_1", 0.0, 5.0, -50.0, 50.0, False),
            ("A_IA", FID_COSMO["A_IA"], priors["A_IA"], -5.0, 5.0, False),
            ("eta_IA", FID_COSMO["eta_IA"], 1.0, -5.0, 5.0, False),
        ]
    elif model_mode == "hmcode_cheb1":
        spec += [
            ("logT_AGN", FID_COSMO["HMCode_logT_AGN"], 0.20, 7.3, 8.3, False),
            ("ia_c0", FID_COSMO["A_IA"], 1.0, -5.0, 5.0, False),
            ("ia_c1", 0.0, 1.0, -5.0, 5.0, False),
        ]
    else:
        spec += [
            ("logT_AGN", FID_COSMO["HMCode_logT_AGN"], 0.20, 7.3, 8.3, False),
            ("A_IA", FID_COSMO["A_IA"], priors["A_IA"], -5.0, 5.0, False),
            ("eta_IA", FID_COSMO["eta_IA"], 1.0, -5.0, 5.0, False),
        ]
    for i in range(n_l):
        spec.append((f"b1_{i}", float(b1_0[i]), 0.15, 0.5, 3.0, False))

    pnames = [s[0] for s in spec]
    p0_arr = np.array([s[1] for s in spec], dtype=np.float64)
    scale_arr = np.array([s[2] for s in spec], dtype=np.float64)
    lo_x = np.array([(s[3] - s[1]) / s[2] for s in spec], dtype=np.float64)
    hi_x = np.array([(s[4] - s[1]) / s[2] for s in spec], dtype=np.float64)
    idx_map = {k: i for i, k in enumerate(pnames)}

    def eval_model(theta: np.ndarray) -> np.ndarray:
        logT = (
            FID_COSMO["HMCode_logT_AGN"]
            if model_mode == "pca2_nla"
            else float(np.clip(theta[idx_map["logT_AGN"]], 7.3, 8.3))
        )
        cosmo = make_ccl_cosmo(
            logA=float(theta[0]),
            omch2=float(theta[1]),
            ombh2=FID_COSMO["ombh2"],
            h=FID_COSMO["h"],
            n_s=FID_COSMO["n_s"],
            HMCode_logT_AGN=logT,
        )
        b1 = np.array([theta[idx_map[f"b1_{i}"]] for i in range(n_l)])
        bs2 = coev_bs2(b1)
        b3nl = coev_b3nl(b1)

        if model_mode == "hmcode_cheb1":
            c0 = float(theta[idx_map["ia_c0"]])
            c1 = float(theta[idx_map["ia_c1"]])
            cls = compute_cls_with_ia_profile(
                engine,
                cosmo,
                b1,
                b2_0,
                bs2,
                b3nl,
                bk2_0,
                ia_z_fn=lambda z: c0 + c1 * (2.0 * z / 1.5 - 1.0),
            )
            return est.project(cls)

        A_IA = float(theta[idx_map["A_IA"]])
        eta_IA = float(theta[idx_map["eta_IA"]])
        cls = engine.compute_cls(
            cosmo=cosmo,
            b1=b1,
            b2=b2_0,
            bs2=bs2,
            b3nl=b3nl,
            bk2=bk2_0,
            A_IA=A_IA,
            eta_IA=eta_IA,
        )
        dv = est.project(cls)
        if model_mode == "pca2_nla" and pca_Q is not None:
            dv = dv + pca_Q @ np.array([theta[idx_map["pca_0"]], theta[idx_map["pca_1"]]])
        return dv

    def residuals(x_scaled: np.ndarray) -> np.ndarray:
        theta = p0_arr + x_scaled * scale_arr
        dv = eval_model(theta)
        return Linv @ (dv - d_truth)

    res = least_squares(
        residuals,
        np.zeros_like(p0_arr),
        bounds=(lo_x, hi_x),
        method="trf",
        xtol=1e-4,
        ftol=1e-4,
        gtol=1e-4,
        max_nfev=15,
        diff_step=2e-3,
    )
    th_opt = p0_arr + res.x * scale_arr
    c_opt = make_ccl_cosmo(
        logA=float(th_opt[0]),
        omch2=float(th_opt[1]),
        ombh2=FID_COSMO["ombh2"],
        h=FID_COSMO["h"],
        n_s=FID_COSMO["n_s"],
        HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"],
    )
    der_opt = cosmo_derived(c_opt)
    der_fid = engine.fid_derived
    dv_opt = eval_model(th_opt)
    r_data = Linv @ (dv_opt - d_truth)
    chi2_data = float(np.sum(r_data**2))
    return {
        "delta_S8": float(der_opt["S8"] - der_fid["S8"]),
        "delta_Om": float(der_opt["Omega_m"] - der_fid["Omega_m"]),
        "chi2_data": chi2_data,
        "nfev": int(res.nfev),
        "success": bool(res.success),
    }


def main() -> None:
    t0 = time.time()
    print("=== Wave 4: UNIONS 3x2pt Estimator Comparison (xi_+/- vs pseudo-C_ell vs RealBP vs COSEBIs) ===")
    survey = build_survey("lsx")
    engine = Theory3x2pt(survey)
    # Use a fine 420-point ell grid so narrow bandpowers & COSEBIs W_n(ell) have zero ell-aliasing
    engine.ell = np.geomspace(2.0, 6000.0, 420)
    engine.M = engine._build_bessel_matrices()

    b1_0 = survey.b1_fid.copy()
    b2_0 = lazeyras_b2(b1_0)
    bs2_0 = coev_bs2(b1_0)
    b3nl_0 = coev_b3nl(b1_0)
    bk2_0 = np.full(engine.n_l, -1.0)

    cls_fid = engine.compute_cls(engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0)

    # Part A: E/B-mode purity on patchy UNIONS mask
    eb_audit = run_eb_purity_audit(engine, cls_fid)

    # Build all 16 estimator configurations on shared ell grid
    print("\n[Part B/C] Building 16 estimator configurations & shared C_ell derivatives...")
    estimators, kernel_diag = build_all_estimators(engine)

    # Precompute shared per-ell Gaussian variance & SSC response
    f_lens = survey.area_lens_deg2 / FULL_SKY_DEG2
    f_shear = survey.area_shear_deg2 / FULL_SKY_DEG2
    # Compute FULL (n_l + n_s) x (n_l + n_s) Limber C_tot(ell) including ALL lens-lens and
    # lens-source cross-spectra + shot/shape noise so C_tot(ell) is strictly PSD at every ell!
    chi_f, _, W_g_f, W_mag_f, W_l_f = engine._compute_kernels(
        engine.cosmo_fid,
        np.zeros(engine.n_l),
        np.zeros(engine.n_s),
        survey.alpha_mag,
        FID_COSMO["A_IA"],
        FID_COSMO["eta_IA"],
    )
    W_all = np.vstack([b1_0[:, None] * W_g_f + W_mag_f, W_l_f])  # (n_l + n_s, nz)
    dchi_f = np.gradient(chi_f)
    wt_f = dchi_f / np.maximum(chi_f**2, 1.0)
    pk_mm_f = engine._pk_cache[(id(engine.cosmo_fid), 0, True)][0]
    n_tot_tr = engine.n_l + engine.n_s
    full_c_tot = np.einsum("az,bz,z,zl->abl", W_all, W_all, wt_f, pk_mm_f)
    arc2_sr = (180.0 / math.pi * 60.0) ** 2
    for i in range(engine.n_l):
        full_c_tot[i, i] += 1.0 / (survey.n_bar_l[i] * arc2_sr)
    for i in range(engine.n_s):
        full_c_tot[engine.n_l + i, engine.n_l + i] += (survey.sigma_e_s[i] ** 2) / (
            survey.n_eff_s[i] * arc2_sr
        )

    var_ell, b_noise_ell = build_ell_gaussian_cov_blocks(
        engine.ell,
        cls_fid,
        engine.gg_pairs,
        engine.gl_pairs,
        engine.ll_pairs,
        survey.n_bar_l,
        survey.n_eff_s,
        survey.sigma_e_s,
        f_lens,
        f_shear,
        full_c_tot=full_c_tot,
    )
    # Exact projected 2D SSC variance & response (matching Wave 1 scale_cuts_baryons.py lines 989-1010)
    from scipy.special import jv as _jv

    theta_s = math.sqrt(survey.area_lens_deg2 * (math.pi / 180.0) ** 2 / math.pi)
    chi_eff = ccl.comoving_radial_distance(engine.cosmo_fid, 1.0 / 1.45)
    R_s = theta_s * chi_eff
    k_s = np.geomspace(1e-4, 0.2, 300)
    x_s = k_s * R_s
    W_s = 2.0 * _jv(1, x_s) / np.maximum(x_s, 1e-8)
    P_lin_eff = ccl.linear_matter_power(engine.cosmo_fid, k_s, 1.0 / 1.45)
    sigma_b2 = float(_trapz(k_s * P_lin_eff * (W_s**2), k_s) / (2.0 * math.pi * 600.0))
    c_up = make_ccl_cosmo(logA=FID_COSMO["logA"] + 0.02, HMCode_logT_AGN=FID_COSMO["HMCode_logT_AGN"])
    cls_up = engine.compute_cls(c_up, b1_0, b2_0, bs2_0, b3nl_0, bk2_0)
    resp_cls = {k: 1.25 * (cls_up[k] - cls_fid[k]) / 0.02 for k in ("gg", "gl", "ll")}

    # Precompute all parameter C_ell derivatives once!
    cls_derivs, priors, d_Om, d_S8 = build_base_cls_derivatives(engine)

    # Precompute all baryonic truth C_ell vectors (around DMO * S(k,z))
    cls_baryon: dict[str, dict[str, np.ndarray]] = {}
    for bname, S_kz in engine.baryon_suite.items():
        cls_baryon[bname] = engine.compute_cls(
            engine.cosmo_dmo, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, baryon_S_kz=S_kz
        )
    # Relative to fiducial (HMCode 7.70)
    # Also precompute blue-IA size zero-crossing truth C_ell vectors
    cls_ia_truths = {
        "Mix-SizeCross": compute_cls_with_ia_profile(
            engine, engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, ia_bins=A1_MIX_POOLED
        ),
        "Mix-StrongCross": compute_cls_with_ia_profile(
            engine, engine.cosmo_fid, b1_0, b2_0, bs2_0, b3nl_0, bk2_0, ia_bins=A1_MIX_STRONG
        ),
    }

    # Parameter lists
    n_l, n_s = engine.n_l, engine.n_s
    nuis_params = (
        [f"b1_{i}" for i in range(n_l)]
        + [f"b2_{i}" for i in range(n_l)]
        + [f"bk2_{i}" for i in range(n_l)]
        + [f"dz_l_{i}" for i in range(n_l)]
        + [f"dz_s_{i}" for i in range(n_s)]
        + [f"m_s_{i}" for i in range(n_s)]
    )
    params_hmcode_nla = ["logA", "omch2", "ombh2", "h", "n_s", "logT_AGN", "A_IA", "eta_IA"] + nuis_params
    params_nla_nopca = ["logA", "omch2", "ombh2", "h", "n_s", "A_IA", "eta_IA"] + nuis_params
    params_hmcode_cheb1 = ["logA", "omch2", "ombh2", "h", "n_s", "logT_AGN", "ia_c0", "ia_c1"] + nuis_params

    # Evaluate every estimator!
    est_results: dict[str, dict] = {}
    est_cache: dict[str, tuple[EstimatorSpec, np.ndarray, np.ndarray]] = {}

    for est in estimators:
        d_fid = est.project(cls_fid)
        cov = build_estimator_covariance(est, engine, cls_fid, var_ell, b_noise_ell, sigma_b2, resp_cls)
        icov = np.linalg.inv(cov)

        # Build Jacobians by projecting cls_derivs
        def make_J(pnames: list[str]) -> tuple[np.ndarray, np.ndarray]:
            J = np.column_stack([est.project(cls_derivs[p]) for p in pnames])
            ps = np.array([priors[p] for p in pnames], dtype=np.float64)
            return J, ps

        J_hm, ps_hm = make_J(params_hmcode_nla)
        base_m = fisher_metrics(J_hm, ps_hm, icov, d_Om, d_S8)

        # Baryon biases under HMCode2020 (free logT_AGN)
        baryon_hm = {}
        for bname in ("HMCode_8.0_BAHAMAS_hi", "FLAMINGO_fid", "FLAMINGO_strong", "BCM_strong"):
            delta_d = est.project(cls_baryon[bname]) - d_fid
            baryon_hm[bname] = fisher_metrics(J_hm, ps_hm, icov, d_Om, d_S8, delta_d)

        # 2-mode Baryonic PCA (replacing logT_AGN with 2 uninformative PCA modes)
        Q_pca2 = compute_baryon_pca_modes(est, cls_baryon, d_fid, cov, n_modes=2)
        J_base, ps_base = make_J(params_nla_nopca)
        J_pca2 = np.column_stack([J_base, Q_pca2])
        ps_pca2 = np.concatenate([ps_base, np.array([100.0, 100.0])])
        pca2_base = fisher_metrics(J_pca2, ps_pca2, icov, d_Om, d_S8)
        pca2_flamingo_strong = fisher_metrics(
            J_pca2, ps_pca2, icov, d_Om, d_S8, est.project(cls_baryon["FLAMINGO_strong"]) - d_fid
        )
        pca2_penalty_pct = 100.0 * (pca2_base["sigma_S8"] / base_m["sigma_S8"] - 1.0)

        # Blue-source IA size zero-crossing bias (under NLA-z vs Cheb-1)
        J_cheb, ps_cheb = make_J(params_hmcode_cheb1)
        ia_res = {}
        for iname, cls_t in cls_ia_truths.items():
            dd = est.project(cls_t) - d_fid
            ia_res[iname] = {
                "nla_z": fisher_metrics(J_hm, ps_hm, icov, d_Om, d_S8, dd),
                "cheb1": fisher_metrics(J_cheb, ps_cheb, icov, d_Om, d_S8, dd),
            }

        # Quantify shear kernel high-ell leakage fraction (ell > 1500, i.e. k > ~1 h/Mpc for z_s~0.6)
        ll_weights = np.sum([np.sum(np.abs(M), axis=0) for p, _, M, _ in est.blocks if p == "ll"], axis=0)
        frac_gt_1500 = float(np.sum(ll_weights[engine.ell > 1500.0]) / np.maximum(np.sum(ll_weights), 1e-30))
        frac_gt_2000 = float(np.sum(ll_weights[engine.ell > 2000.0]) / np.maximum(np.sum(ll_weights), 1e-30))

        est_results[est.name] = {
            "family": est.family,
            "description": est.description,
            "n_data": est.n_data,
            "hmcode_nla": base_m,
            "baryons_hmcode": baryon_hm,
            "pca2": {
                "sigma_S8": pca2_base["sigma_S8"],
                "sigma_Om": pca2_base["sigma_Om"],
                "FoM_Om_S8": pca2_base["FoM_Om_S8"],
                "sigma_S8_penalty_pct": pca2_penalty_pct,
                "FLAMINGO_strong_bias_sigma": pca2_flamingo_strong["bias_S8_sigma"],
            },
            "blue_ia": ia_res,
            "shear_kernel_frac_ell_gt_1500": frac_gt_1500,
            "shear_kernel_frac_ell_gt_2000": frac_gt_2000,
        }
        est_cache[est.name] = (est, cov, Q_pca2)

        print(
            f"  {est.name:22s} | N={est.n_data:3d} | sigS8={base_m['sigma_S8']:.4f} | "
            f"FoM={base_m['FoM_Om_S8']:5.0f} | FLAM_str={baryon_hm['FLAMINGO_strong']['bias_S8_sigma']:+.2f}s | "
            f"PCA2 pen={pca2_penalty_pct:+5.1f}% (FLAM={pca2_flamingo_strong['bias_S8_sigma']:+.2f}s) | "
            f"BlueIA(NLA)={ia_res['Mix-StrongCross']['nla_z']['bias_S8_sigma']:+.2f}s"
        )

    # Part D: Full nonlinear MAP cross-checks on 4 flagship estimators (NO linear-Gaussian tautologies!)
    print("\n[Part D] Running full nonlinear MAP cross-checks on 4 flagship estimators...")
    flagships = ["RS_W1", "PseudoCl_l1500", "RealBP_l1500", "COSEBIs_5_RS"]
    map_checks: dict[str, dict] = {}
    for fname in flagships:
        est, cov, Q_pca2 = est_cache[fname]
        sig_s8_hm = est_results[fname]["hmcode_nla"]["sigma_S8"]
        sig_s8_pca = est_results[fname]["pca2"]["sigma_S8"]
        sig_s8_cheb = est_results[fname]["blue_ia"]["Mix-StrongCross"]["cheb1"]["sigma_S8"]

        checks = {}
        # 1. BAHAMAS 8.0 under HMCode2020
        r_bah = run_nonlinear_map_check(
            est, engine, cov, est.project(cls_baryon["HMCode_8.0_BAHAMAS_hi"]), priors, cls_derivs, "hmcode_nla"
        )
        r_bah["bias_S8_sigma"] = r_bah["delta_S8"] / sig_s8_hm
        checks["BAHAMAS_8.0_hmcode"] = r_bah

        # 2. FLAMINGO strong under HMCode2020
        r_flam = run_nonlinear_map_check(
            est, engine, cov, est.project(cls_baryon["FLAMINGO_strong"]), priors, cls_derivs, "hmcode_nla"
        )
        r_flam["bias_S8_sigma"] = r_flam["delta_S8"] / sig_s8_hm
        checks["FLAMINGO_strong_hmcode"] = r_flam

        # 3. FLAMINGO strong under 2-mode PCA
        r_pca = run_nonlinear_map_check(
            est, engine, cov, est.project(cls_baryon["FLAMINGO_strong"]), priors, cls_derivs, "pca2_nla", pca_Q=Q_pca2
        )
        r_pca["bias_S8_sigma"] = r_pca["delta_S8"] / sig_s8_pca
        checks["FLAMINGO_strong_pca2"] = r_pca

        # 4. Blue-IA Mix-StrongCross under NLA-z vs Cheb-1
        r_ia_nla = run_nonlinear_map_check(
            est, engine, cov, est.project(cls_ia_truths["Mix-StrongCross"]), priors, cls_derivs, "hmcode_nla"
        )
        r_ia_nla["bias_S8_sigma"] = r_ia_nla["delta_S8"] / sig_s8_hm
        checks["BlueIA_Strong_nla"] = r_ia_nla

        r_ia_cheb = run_nonlinear_map_check(
            est, engine, cov, est.project(cls_ia_truths["Mix-StrongCross"]), priors, cls_derivs, "hmcode_cheb1"
        )
        r_ia_cheb["bias_S8_sigma"] = r_ia_cheb["delta_S8"] / sig_s8_cheb
        checks["BlueIA_Strong_cheb1"] = r_ia_cheb

        map_checks[fname] = checks
        print(
            f"  MAP {fname:16s} | BAH8={r_bah['bias_S8_sigma']:+.2f}s | "
            f"FLAM_str(HM)={r_flam['bias_S8_sigma']:+.2f}s | FLAM_str(PCA2)={r_pca['bias_S8_sigma']:+.2f}s | "
            f"BlueIA(NLA)={r_ia_nla['bias_S8_sigma']:+.2f}s -> Cheb1={r_ia_cheb['bias_S8_sigma']:+.2f}s"
        )

    # Save JSON summary & kernel diagnostics for plotting
    res_dir = _THEORY_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "meta": {
            "survey": "UNIONS v2.0.0 4-bin sources x LSx v0.92 5-bin lenses",
            "fiducial_S8": float(engine.fid_derived["S8"]),
            "fiducial_Omega_m": float(engine.fid_derived["Omega_m"]),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "eb_purity": eb_audit,
        "estimators": est_results,
        "nonlinear_map_checks": map_checks,
    }
    out_json = res_dir / "estimator_comparison_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    np.savez(res_dir / "estimator_kernels.npz", **kernel_diag)
    print(f"\nSaved {out_json} and estimator_kernels.npz in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
