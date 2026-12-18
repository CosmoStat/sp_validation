#!/usr/bin/env python3
"""River 4 Wave 8: 3D P_ell(k) Covariance Calibration & Physical 2D x 3D Cross-Covariance.

Provides:
1. `compute_joint_multitracer_covariance`: generalized N-tracer (4 src + 5 LSx + N_fr frostz)
   3x2pt real-space analytic covariance (Gaussian + SSC + cNG), supporting both 5-bin
   (`clean_5b`, `depth_stratified_q70`) and 4-bin (`opt_4bin_strat_q70`) frostz lenses.
2. `build_3d_calibrated_block`: diagnoses Wave 7's low 3D chi2/nu = 0.355 (window-mode
   correlation across dk = 0.005 h/Mpc bins narrower than k_f ~ 2*pi/dchi ~ 0.012 h/Mpc)
   and builds calibrated, strictly PSD 3D covariances:
     - `unwindowed_gauss`    : Wave 7 baseline diagonal-in-k Gaussian (dk = 0.005 h/Mpc)
     - `window_coupled_rebin3`: exact W @ C_in @ W^T + SSC on k^2-weighted dk = 0.015 h/Mpc bins
     - `unwindowed_rebin3`   : unwindowed Gaussian on dk = 0.015 h/Mpc bins (apples-to-apples)
     - `window_coupled_lw`   : exact W @ C_in @ W^T + SSC at dk = 0.005 h/Mpc with minimal LW ridge
3. `build_2d_3d_crosscov_block` and `assemble_joint_2d3d_covariance`:
   Physical transverse (k_par = 0) Wick 2D x 3D cross-covariance projected to real space
   via exact Hankel/Bessel matrices (carrying the L_0(0)=+1, L_2(0)=-1/2 sign flip),
   scaled to the exact UNIONS x LSx overlap fraction, optionally boosted by River 3 Wave 7's
   400-mock N-body nonlinear ratio + overlap Takada & Hu (2013) SSC, with strict PSD &
   Schur-complement conditioning verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j1

from narcissus.cosmology import theory as ntheory
from narcissus.fullshape import covariance as fcov

from theory_3x2pt import (
    ARCMIN2_PER_SR,
    FULL_SKY_DEG2,
    ThreeByTwoEngine,
    build_theta_grid,
    make_cosmology,
)
from wave7_lsx3d_joint_validation import (
    LSX3D_FID_COSMO,
    LSX3D_TOTAL_AREA_DEG2,
    SLICE_Z_BOUNDS,
    LSx3DBlock,
)

# Exact UNIONS x DESI/LSx overlap area from River 3 Wave 7 (narcissus-river3-w7)
UNIONS_LSX_OVERLAP_DEG2 = 3513.4

# River 3 Wave 7 400-mock nonlinear enhancement ratio (emp_gk_rms_r / gauss_rms_r)
# From unions_unified_3d2d_crosscov.json: emp_max_abs_r=0.212 vs gauss_max_abs_r=0.117
R3W7_NBODY_NONLINEAR_BOOST = 1.65


@dataclass
class Calibrated3DBlock:
    """3D P_ell(k) block with calibrated covariance and optional k-rebinning operator."""

    base: LSx3DBlock
    cov_mode: str
    k_eff: np.ndarray
    y_raw: np.ndarray
    cov: np.ndarray
    cov_inv: np.ndarray
    rebin_mat: np.ndarray | None  # shape (n_out, n_base) if rebinned, else None
    diagnostics: dict[str, float]


def compute_joint_multitracer_covariance(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    omega_m: float,
    S_8: float,
    b1_lsx: np.ndarray,
    b1_fr: np.ndarray,
    area_cs: float,
    area_lsx: float,
    area_fr: float,
    n_fr_arcmin2: list[float],
    include_ssc: bool = True,
    include_cng: bool = True,
    area_fr_per_bin: list[float] | np.ndarray | None = None,
    area_fr_gt_per_bin: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Physically-exact (4 + N_lsx + N_fr)-tracer joint 3x2pt analytic covariance.

    Supports arbitrary N_fr (e.g. 5 for clean_5b / depth_stratified_q70 / L5_unwise_bright,
    4 for opt_4bin_strat_q70) and exact multi-footprint hybrid geometry when `area_fr_per_bin`
    is provided (nested-footprint Gram scaling for Gaussian, redshift-resolved SSC, and cNG).
    Returns cov_total, cov_gaussian, and block metadata for exact 2D x 3D cross-covariance.
    """
    n_s = 4
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])
    n_tr = n_s + n_l1 + n_l2
    ell = eng_lsx.ell_grid
    d_ell = np.gradient(ell)
    n_ell = len(ell)
    n_th = len(eng_lsx.theta_arcmin)

    cosmo = make_cosmology(omega_m, S_8, eng_lsx.cfg)
    z = jnp.asarray(eng_lsx.z_grid)
    h = float(eng_lsx.cfg["fiducial_cosmology"]["h"])
    chi = ntheory.comoving_distance(cosmo, z)
    Ez = ntheory.hubble_e(cosmo, z)
    H0_c = (100.0 * h) / 299792.458
    dz_dchi = H0_c * Ez
    dz_w = jnp.gradient(z)
    dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
    limber_w = np.asarray(dchi / jnp.maximum(chi**2, 1.0), dtype=np.float64)
    chi_np = np.asarray(chi, dtype=np.float64)
    z_np = np.asarray(z, dtype=np.float64)
    dchi_np = np.asarray(dchi, dtype=np.float64)

    nz_s_z = eng_lsx._shift_nz(jnp.asarray(eng_lsx.z_s), jnp.asarray(eng_lsx.nz_s), jnp.zeros(n_s), z)
    nz_l1_z = eng_lsx._shift_nz(jnp.asarray(eng_lsx.z_l), jnp.asarray(eng_lsx.nz_l), jnp.zeros(n_l1), z)
    nz_l2_z = eng_fr._shift_nz(jnp.asarray(eng_fr.z_l), jnp.asarray(eng_fr.nz_l), jnp.zeros(n_l2), z)

    pref = 1.5 * omega_m * (H0_c**2) * (1.0 + z) * chi
    chi_ratio = jnp.maximum(0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6))
    W_s = np.asarray(pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_z, dz_w), dtype=np.float64)
    W_l1_lens = np.asarray(pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l1_z, dz_w), dtype=np.float64)
    W_l2_lens = np.asarray(pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l2_z, dz_w), dtype=np.float64)
    W_g1 = np.asarray(nz_l1_z * dz_dchi[:, None], dtype=np.float64)
    W_g2 = np.asarray(nz_l2_z * dz_dchi[:, None], dtype=np.float64)

    a1 = np.asarray(eng_lsx.lens_meta["alpha_mag"], dtype=np.float64)
    a2 = np.asarray(eng_fr.lens_meta["alpha_mag"], dtype=np.float64)
    W_mag1 = (2.0 * (a1[None, :] - 1.0)) * W_l1_lens
    W_mag2 = (2.0 * (a2[None, :] - 1.0)) * W_l2_lens

    k_hmpc = jnp.asarray(eng_lsx.k_grid)
    pk_lin_zk = ntheory.linear_matter_power(cosmo, k_hmpc, z)
    pk_nl_zk = ntheory.nonlinear_matter_power(cosmo, k_hmpc, z)
    k_mpc = k_hmpc * h
    log_k_mpc = jnp.log(k_mpc)
    pk_nl_mpc = pk_nl_zk / (h**3)
    k_eval = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)
    log_k_eval = jnp.log(jnp.clip(k_eval, k_mpc[0], k_mpc[-1]))
    P_nl = np.asarray(
        jnp.exp(
            jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                jnp.log(jnp.maximum(pk_nl_mpc, 1e-30)), log_k_eval
            )
        ),
        dtype=np.float64,
    )
    k_grid = np.asarray(k_eval / h, dtype=np.float64)

    W_eff = np.zeros((len(z_np), n_tr), dtype=np.float64)
    W_eff[:, :n_s] = W_s
    for k in range(n_l1):
        W_eff[:, n_s + k] = b1_lsx[k] * W_g1[:, k] + W_mag1[:, k]
    for k in range(n_l2):
        W_eff[:, n_s + n_l1 + k] = b1_fr[k] * W_g2[:, k] + W_mag2[:, k]

    C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl)

    N_noi = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
    src_bins = eng_lsx.cfg["survey"]["source_bins"]
    n_src = [src_bins[i]["n_eff"] for i in range(n_s)]
    sig_e = [src_bins[i]["sigma_e"] for i in range(n_s)]
    n_l1_bar = list(eng_lsx.lens_meta["n_bar_arcmin2"])
    n_l2_bar = list(n_fr_arcmin2)

    for i in range(n_s):
        N_noi[i, i] = (sig_e[i] ** 2) / (n_src[i] * ARCMIN2_PER_SR)
    for k in range(n_l1):
        N_noi[n_s + k, n_s + k] = 1.0 / (n_l1_bar[k] * ARCMIN2_PER_SR)
    for k in range(n_l2):
        N_noi[n_s + n_l1 + k, n_s + n_l1 + k] = 1.0 / (n_l2_bar[k] * ARCMIN2_PER_SR)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    use_hybrid_fp = area_fr_per_bin is not None
    if use_hybrid_fp:
        a_fr_w = np.asarray(area_fr_per_bin, dtype=np.float64)
        if a_fr_w.shape != (n_l2,):
            raise ValueError(f"area_fr_per_bin length {len(a_fr_w)} != n_l2 ({n_l2})")
        a_fr_gt = (
            np.minimum(float(area_cs), a_fr_w)
            if area_fr_gt_per_bin is None
            else np.asarray(area_fr_gt_per_bin, dtype=np.float64)
        )
        if a_fr_gt.shape != (n_l2,):
            raise ValueError(f"area_fr_gt_per_bin length {len(a_fr_gt)} != n_l2 ({n_l2})")
    else:
        a_fr_w = np.full(n_l2, float(area_fr), dtype=np.float64)
        a_fr_gt = np.full(n_l2, min(float(area_cs), float(area_fr)), dtype=np.float64)

    area_ov_fr = min(area_cs, area_fr)
    blocks = []
    for i, j in pairs_ss:
        blocks.append(("xi_p", i, j, "xi_p", float(area_cs)))
    for i, j in pairs_ss:
        blocks.append(("xi_m", i, j, "xi_m", float(area_cs)))
    for k in range(n_l1):
        for j in range(n_s):
            blocks.append(("gt", n_s + k, j, "gt", float(area_lsx)))
    for k in range(n_l1):
        blocks.append(("w", n_s + k, n_s + k, "w", float(area_lsx)))
    for k in range(n_l2):
        for j in range(n_s):
            blocks.append(("gt", n_s + n_l1 + k, j, "gt", float(a_fr_gt[k])))
    for k in range(n_l2):
        blocks.append(("w", n_s + n_l1 + k, n_s + n_l1 + k, "w", float(a_fr_w[k])))

    n_blk = len(blocks)
    n_dim = n_blk * n_th
    cov_g = np.zeros((n_dim, n_dim), dtype=np.float64)
    M_map = eng_lsx.bessel

    for b1_i, (_, a, b, k1, area1) in enumerate(blocks):
        M1 = M_map[k1]
        s1 = slice(b1_i * n_th, (b1_i + 1) * n_th)
        f1 = area1 / FULL_SKY_DEG2
        for b2_i in range(b1_i, n_blk):
            _, c, d, k2, area2 = blocks[b2_i]
            M2 = M_map[k2]
            s2 = slice(b2_i * n_th, (b2_i + 1) * n_th)
            f2 = area2 / FULL_SKY_DEG2
            f_ov = min(area1, area2) / FULL_SKY_DEG2
            inv_f_eff = f_ov / max(f1 * f2, 1e-12)
            inv_modes = inv_f_eff / np.maximum((2.0 * ell + 1.0) * d_ell, 1.0)
            t1 = C_sig[a, c] * C_sig[b, d] + C_sig[a, d] * C_sig[b, c]
            t2 = (
                C_sig[a, c] * N_noi[b, d]
                + N_noi[a, c] * C_sig[b, d]
                + C_sig[a, d] * N_noi[b, c]
                + N_noi[a, d] * C_sig[b, c]
            )
            var_l = (t1 + t2) * inv_modes
            blk_cov = (M1 * var_l[None, :]) @ M2.T
            cov_g[s1, s2] = blk_cov
            if b2_i != b1_i:
                cov_g[s2, s1] = blk_cov.T

    edges_arcmin, _ = build_theta_grid(eng_lsx.cfg)
    annulus_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
    n_lens_all = n_l1_bar + n_l2_bar
    for b_i, (btype, a, b, _, area_b) in enumerate(blocks):
        s = slice(b_i * n_th, (b_i + 1) * n_th)
        area_arcmin2 = area_b * 3600.0
        if btype in ("xi_p", "xi_m"):
            fac = 2.0 if a == b else 1.0
            var_noise = (2.0 * fac * (sig_e[a] ** 2) * (sig_e[b] ** 2)) / (
                area_arcmin2 * annulus_arcmin2 * n_src[a] * n_src[b]
            )
        elif btype == "gt":
            k_l = a - n_s
            var_noise = (sig_e[b] ** 2) / (area_arcmin2 * annulus_arcmin2 * n_lens_all[k_l] * n_src[b])
        else:
            k_l = a - n_s
            var_noise = 2.0 / (area_arcmin2 * annulus_arcmin2 * (n_lens_all[k_l] ** 2))
        cov_g[s, s] += np.diag(var_noise)

    cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
    cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
    if (include_ssc or include_cng) and use_hybrid_fp:
        # Exact nested-footprint Gram SSC + cNG (matches River 2 Wave 6 hybrid_footprint_cov.py)
        uniq_areas = sorted(set(round(float(b[4]), 6) for b in blocks))
        area_to_fp = {a: idx for idx, a in enumerate(uniq_areas)}
        n_fp = len(uniq_areas)
        areas_fp = np.asarray(uniq_areas, dtype=np.float64)
        ov_fp = np.minimum(areas_fp[:, None], areas_fp[None, :])
        f_fp = areas_fp / FULL_SKY_DEG2
        f_ov_fp = ov_fp / FULL_SKY_DEG2
        G_mode = 0.5 * (
            f_ov_fp / np.maximum(np.outer(f_fp, f_fp), 1e-18)
            + (f_ov_fp / np.maximum(np.outer(f_fp, f_fp), 1e-18)).T
        )
        C_ov = 0.5 * (
            f_ov_fp / np.maximum(np.sqrt(np.outer(f_fp, f_fp)), 1e-18)
            + (f_ov_fp / np.maximum(np.sqrt(np.outer(f_fp, f_fp)), 1e-18)).T
        )
        blk_fp = np.array([area_to_fp[round(float(b[4]), 6)] for b in blocks], dtype=np.int32)
        dim_fp = np.repeat(blk_fp, n_th)

        if include_ssc:
            theta_s_fp = np.sqrt(4.0 * f_fp)
            k_perp_hmpc = np.geomspace(1e-4, 0.5, 120)
            k_perp = k_perp_hmpc * h
            dk_perp = np.gradient(k_perp)
            pk_lin_np = np.asarray(pk_lin_zk, dtype=np.float64) / (h**3)
            k_hmpc_np = np.asarray(k_hmpc, dtype=np.float64)
            sigma_b2_z_fp = np.zeros((len(z_np), n_fp, n_fp), dtype=np.float64)
            for zi in range(len(z_np)):
                if chi_np[zi] < 10.0:
                    continue
                pk_lin_z = np.interp(k_perp_hmpc, k_hmpc_np, pk_lin_np[zi])
                w_disk = np.empty((n_fp, len(k_perp)), dtype=np.float64)
                for p in range(n_fp):
                    x_w = k_perp * chi_np[zi] * theta_s_fp[p]
                    w_disk[p] = np.where(x_w > 1e-6, 2.0 * j1(x_w) / np.maximum(x_w, 1e-12), 1.0)
                wt_k = k_perp * dk_perp * pk_lin_z / (2.0 * np.pi)
                S_disk = (w_disk * wt_k[None, :]) @ w_disk.T
                sigma_b2_z_fp[zi] = C_ov * S_disk

            D_ssc = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            R_mm = 2.0 + 0.7 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gm = 1.6 + 0.5 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gg = 1.2 + 0.4 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                R_b = R_mm if btype in ("xi_p", "xi_m") else (R_gm if btype == "gt" else R_gg)
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * R_b * P_nl
                D_ssc[s, :] = M_b @ kern_zl.T

            for zi in range(len(z_np)):
                if dchi_np[zi] <= 0.0:
                    continue
                evals, evecs = np.linalg.eigh(sigma_b2_z_fp[zi])
                evals = np.maximum(evals, 0.0)
                d_z = D_ssc[:, zi]
                for r in range(n_fp):
                    if evals[r] <= 0.0:
                        continue
                    v_r = d_z * evecs[dim_fp, r] * np.sqrt(dchi_np[zi] * evals[r])
                    cov_ssc += np.outer(v_r, v_r)

        if include_cng:
            D_cng = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            f_1h = 0.08 * (k_grid / (k_grid + 0.3)) ** 1.5
            inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * f_1h * P_nl
                D_cng[s, :] = M_b @ kern_zl.T
            w_cng_base_z = dchi_np / np.maximum(4.0 * np.pi * np.maximum(chi_np**2, 1.0), 1.0) * 1.5e4
            evals_g, evecs_g = np.linalg.eigh(G_mode)
            evals_g = np.maximum(evals_g, 0.0)
            for r in range(n_fp):
                if evals_g[r] <= 0.0:
                    continue
                scale_i = evecs_g[dim_fp, r] * np.sqrt(evals_g[r])
                D_r = D_cng * scale_i[:, None]
                cov_cng += (D_r * w_cng_base_z[None, :]) @ D_r.T
    elif include_ssc or include_cng:
        f_sky_ref = area_ov_fr / FULL_SKY_DEG2
        theta_s = np.sqrt(4.0 * f_sky_ref)
        k_perp_hmpc = np.geomspace(1e-4, 0.5, 120)
        k_perp = k_perp_hmpc * h
        dk_perp = np.gradient(k_perp)
        pk_lin_np = np.asarray(pk_lin_zk, dtype=np.float64) / (h**3)
        k_hmpc_np = np.asarray(k_hmpc, dtype=np.float64)
        sigma_b2_z = np.zeros(len(z_np), dtype=np.float64)
        for zi in range(len(z_np)):
            if chi_np[zi] < 10.0:
                continue
            pk_lin_z = np.interp(k_perp_hmpc, k_hmpc_np, pk_lin_np[zi])
            x_w = k_perp * chi_np[zi] * theta_s
            w_disk = np.where(x_w > 1e-6, 2.0 * j1(x_w) / np.maximum(x_w, 1e-12), 1.0)
            sigma_b2_z[zi] = np.sum(k_perp * dk_perp * pk_lin_z * (w_disk**2)) / (2.0 * np.pi)

        if include_ssc:
            D_ssc = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            R_mm = 2.0 + 0.7 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gm = 1.6 + 0.5 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gg = 1.2 + 0.4 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                R_b = R_mm if btype in ("xi_p", "xi_m") else (R_gm if btype == "gt" else R_gg)
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * R_b * P_nl
                D_ssc[s, :] = M_b @ kern_zl.T
            cov_ssc = (D_ssc * (dchi_np * sigma_b2_z)[None, :]) @ D_ssc.T

        if include_cng:
            D_cng = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            f_1h = 0.08 * (k_grid / (k_grid + 0.3)) ** 1.5
            inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                kern_zl = (W_eff[:, a] * W_eff[:, b] * inv_chi2)[:, None] * f_1h * P_nl
                D_cng[s, :] = M_b @ kern_zl.T
            w_cng_z = dchi_np / np.maximum(4.0 * np.pi * f_sky_ref * np.maximum(chi_np**2, 1.0), 1.0) * 1.5e4
            cov_cng = (D_cng * w_cng_z[None, :]) @ D_cng.T

    cov_tot = 0.5 * ((cov_g + cov_ssc + cov_cng) + (cov_g + cov_ssc + cov_cng).T)
    return {
        "cov_total": cov_tot,
        "cov_gaussian": 0.5 * (cov_g + cov_g.T),
        "blocks": blocks,
        "z_np": z_np,
        "chi_np": chi_np,
        "W_s": W_s,
        "W_g1": W_g1,
        "W_g2": W_g2,
        "W_eff": W_eff,
    }


def _rebin_matrix_k2(k_fit: np.ndarray, n_ells: int, group_size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact k^2-weighted rebinning matrix B of shape (n_ells * n_out, n_ells * n_k)."""
    n_k = len(k_fit)
    n_out = n_k // group_size
    B_1 = np.zeros((n_out, n_k), dtype=np.float64)
    k_eff = np.zeros(n_out, dtype=np.float64)
    for g in range(n_out):
        s = slice(g * group_size, (g + 1) * group_size)
        w = k_fit[s] ** 2
        w = w / np.sum(w)
        B_1[g, s] = w
        k_eff[g] = float(np.sum(w * k_fit[s]))
    B = np.zeros((n_ells * n_out, n_ells * n_k), dtype=np.float64)
    for a in range(n_ells):
        B[a * n_out : (a + 1) * n_out, a * n_k : (a + 1) * n_k] = B_1
    return B, k_eff


def _corr_diagnostics(C: np.ndarray) -> dict[str, float]:
    sd = np.sqrt(np.maximum(np.diag(C), 1e-30))
    R = C / np.outer(sd, sd)
    R = 0.5 * (R + R.T)
    eigs = np.linalg.eigvalsh(R)
    n_eff_modes = float((np.trace(R) ** 2) / max(float(np.sum(R**2)), 1e-30))
    return {
        "min_eig_R": float(eigs[0]),
        "max_eig_R": float(eigs[-1]),
        "cond_R": float(eigs[-1] / max(eigs[0], 1e-30)),
        "n_eff_modes": n_eff_modes,
    }


def build_3d_calibrated_block(
    block: LSx3DBlock,
    cov_mode: str = "window_coupled_rebin3",
    include_ssc: bool = True,
    lw_lam: float = 0.05,
    group_size: int = 3,
) -> Calibrated3DBlock:
    """Build calibrated 3D P_ell(k) covariance and optional rebinning operator.

    Modes:
      - `unwindowed_gauss`     : Wave 7 baseline diagonal-in-k Gaussian (dk = 0.005 h/Mpc).
      - `window_coupled_rebin3`: Exact W @ C_in @ W^T (+ SSC) projected onto k^2-weighted
                                 3x coarser bins (dk = 0.015 h/Mpc ~ k_f), naturally well-conditioned.
      - `unwindowed_rebin3`    : Wave 7 unwindowed Gaussian rebinned onto the same dk = 0.015 bins.
      - `window_coupled_lw`    : Exact W @ C_in @ W^T (+ SSC) at full dk = 0.005 with LW ridge `lw_lam`.
    """
    n_ells = len(block.sel_rows)
    n_k = len(block.k_fit)
    C_g = block.cov.copy()

    # Reconstruct full 3-multipole poles on k_out from window matrix & block data
    wmat = block.wmat
    W_arr = np.asarray(wmat.matrix, dtype=np.float64)  # (3, n_k_out, 3, n_k_in)
    k_out = np.asarray(wmat.k_out, dtype=np.float64)
    k_in = np.asarray(wmat.k_in, dtype=np.float64)
    n_k_out = len(k_out)
    n_k_in = len(k_in)

    # Interpolate smooth P_0, P_2 (and P_4=0) onto k_in for fine-grid Gaussian C_in
    p0_fit = block.y_raw[:n_k]
    p2_fit = block.y_raw[n_k : 2 * n_k] if n_ells > 1 else np.zeros_like(p0_fit)
    # 3-point smoothing to prevent noise-in-covariance bias
    p0_sm = np.convolve(np.pad(p0_fit, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    p2_sm = np.convolve(np.pad(p2_fit, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    poles_in = np.zeros((3, n_k_in), dtype=np.float64)
    poles_in[0] = np.interp(k_in, block.k_fit, p0_sm)
    poles_in[1] = np.interp(k_in, block.k_fit, p2_sm)

    k_in_edges = np.concatenate(
        [
            [max(k_in[0] - 0.5 * (k_in[1] - k_in[0]), 1e-5)],
            0.5 * (k_in[:-1] + k_in[1:]),
            [k_in[-1] + 0.5 * (k_in[-1] - k_in[-2])],
        ]
    )
    cov_in_full, _ = fcov.gaussian_pk_covariance(
        jnp.asarray(poles_in, dtype=jnp.float64),
        jnp.asarray(k_in_edges, dtype=jnp.float64),
        ells=(0, 2, 4),
        volume=block.vol_survey,
        shot_noise=block.shotnoise,
    )
    W_flat = W_arr.reshape(3 * n_k_out, 3 * n_k_in)
    cov_win_full = W_flat @ np.asarray(cov_in_full, dtype=np.float64) @ W_flat.T

    sel_idx = []
    for r in block.sel_rows:
        sel_idx.extend((r * n_k_out + block.k_idx).tolist())
    sel_arr = np.array(sel_idx, dtype=np.int64)
    C_win_raw = cov_win_full[np.ix_(sel_arr, sel_arr)]
    C_win_raw = 0.5 * (C_win_raw + C_win_raw.T)

    # Parseval mode-conservation normalization:
    # W @ C_in @ W^T captures the exact off-diagonal window coupling (lag-1 r ~ 0.74),
    # but 1D convolution of fine-grid C_in (already normalized to V_survey) double-counts
    # the radial mode smoothing. Enforcing mode conservation at the coarse dk = 0.015 ~ k_f
    # scale (`diag(B_3 @ C_win @ B_3^T) == diag(B_3 @ C_g @ B_3^T)`) preserves the exact
    # window correlation matrix while preventing artificial shrinkage of 3D uncertainties.
    B_ref, _ = _rebin_matrix_k2(block.k_fit, n_ells, group_size=group_size)
    diag_g_reb = np.diag(B_ref @ C_g @ B_ref.T)
    diag_w_reb = np.diag(B_ref @ C_win_raw @ B_ref.T)
    alpha_parseval = float(np.median(diag_g_reb / np.maximum(diag_w_reb, 1e-30)))
    C_win = alpha_parseval * C_win_raw

    # Optional Takada & Hu (2013) SSC for this 3D block
    C_ssc = np.zeros_like(C_win)
    if include_ssc:
        k_lin = jnp.geomspace(1e-4, 2.0, 256)
        h = float(LSX3D_FID_COSMO.h)
        pk_lin = ntheory.linear_matter_power(LSX3D_FID_COSMO, k_lin * h, jnp.asarray(block.z_eff)) * (h**3)
        sb2 = float(fcov.sigma_b_sq_sphere(k_lin, pk_lin, block.vol_survey))
        poles_fit = np.vstack([p0_sm, p2_sm]) if n_ells == 2 else p0_sm[None, :]
        c_ssc_j, _ = fcov.ssc_pk_covariance(
            jnp.asarray(block.k_fit, dtype=jnp.float64),
            jnp.asarray(poles_fit, dtype=jnp.float64),
            sb2,
        )
        C_ssc = np.asarray(c_ssc_j, dtype=np.float64)
        C_ssc = 0.5 * (C_ssc + C_ssc.T)

    # Window-mode correlation & expected chi2/N under unwindowed C_G
    diag_ratio_p0 = float(np.median(np.diag(C_win)[:n_k] / np.maximum(np.diag(C_g)[:n_k], 1e-30)))
    diag_ratio_p2 = (
        float(np.median(np.diag(C_win)[n_k:] / np.maximum(np.diag(C_g)[n_k:], 1e-30)))
        if n_ells > 1
        else diag_ratio_p0
    )
    c00 = C_win[:n_k, :n_k]
    r00 = c00 / np.sqrt(np.outer(np.diag(c00), np.diag(c00)))
    lag1_r_p0 = float(np.median(np.diag(r00, 1))) if n_k > 1 else 0.0
    lag2_r_p0 = float(np.median(np.diag(r00, 2))) if n_k > 2 else 0.0
    expected_rchi2_under_Cg = float(np.trace(block.cov_inv @ (C_win + C_ssc)) / len(block.y_raw))

    if cov_mode == "unwindowed_gauss":
        C_use = C_g
        B_mat = None
        y_use = block.y_raw.copy()
        k_use = block.k_fit.copy()
    elif cov_mode == "window_coupled_rebin3":
        B_mat, k_use = _rebin_matrix_k2(block.k_fit, n_ells, group_size=group_size)
        y_use = B_mat @ block.y_raw
        C_use = B_mat @ (C_win + C_ssc) @ B_mat.T
        C_use = 0.5 * (C_use + C_use.T)
    elif cov_mode == "unwindowed_rebin3":
        B_mat, k_use = _rebin_matrix_k2(block.k_fit, n_ells, group_size=group_size)
        y_use = B_mat @ block.y_raw
        C_use = B_mat @ (C_g + C_ssc) @ B_mat.T
        C_use = 0.5 * (C_use + C_use.T)
    elif cov_mode == "window_coupled_lw":
        B_mat = None
        y_use = block.y_raw.copy()
        k_use = block.k_fit.copy()
        C_raw = C_win + C_ssc
        sd = np.sqrt(np.maximum(np.diag(C_raw), 1e-30))
        R_raw = C_raw / np.outer(sd, sd)
        R_reg = (1.0 - lw_lam) * R_raw + lw_lam * np.eye(len(sd))
        C_use = R_reg * np.outer(sd, sd)
        C_use = 0.5 * (C_use + C_use.T)
    else:
        raise ValueError(f"Unknown 3D cov_mode: {cov_mode}")

    L = np.linalg.cholesky(C_use)
    C_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(y_use))))
    cdiag = _corr_diagnostics(C_use)
    diagnostics = {
        "alpha_parseval": round(alpha_parseval, 4),
        "diag_ratio_win_over_g_p0": round(diag_ratio_p0, 4),
        "diag_ratio_win_over_g_p2": round(diag_ratio_p2, 4),
        "lag1_corr_win_p0": round(lag1_r_p0, 4),
        "lag2_corr_win_p0": round(lag2_r_p0, 4),
        "expected_rchi2_under_Cg": round(expected_rchi2_under_Cg, 4),
        "n_pts_out": int(len(y_use)),
        **{k: round(v, 5) for k, v in cdiag.items()},
    }
    return Calibrated3DBlock(
        base=block,
        cov_mode=cov_mode,
        k_eff=k_use,
        y_raw=y_use,
        cov=C_use,
        cov_inv=C_inv,
        rebin_mat=B_mat,
        diagnostics=diagnostics,
    )


def build_2d_3d_crosscov_block(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cov2d_info: dict[str, Any],
    keep_2d: np.ndarray,
    cal_blocks_3d: list[Calibrated3DBlock],
    cfg: dict,
    *,
    area_overlap_deg2: float = UNIONS_LSX_OVERLAP_DEG2,
    nbody_nl_boost: float = 1.0,
    include_ssc: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build physical transverse (k_par = 0) 2D (real-space) x 3D (P_ell(k)) cross-covariance.

    Computes exact analytic transverse Wick cross-covariance Cov(C_L^{2D}, P_ell(k)) for
    all overlapping 2D blocks (xi_+, xi_-, gt_lsx, gt_fr, w_fr) and 3D blocks (z1_mid,
    z2_high across tiers), projects C_L -> real space via exact Hankel/Bessel matrices,
    applies any 3D k-rebinning operator B_mat, scales by `nbody_nl_boost` (1.0 = pure Wick;
    1.65 = River 3 Wave 7 400-mock nonlinear enhancement), and adds Takada & Hu (2013)
    overlap SSC.

    Returns `(C_23, diagnostics)` where `C_23` has shape `(n_2d_kept, n_3d_total)`.
    """
    fid = cfg["fiducial_cosmology"]
    omega_m = float(fid["omega_m"])
    S_8 = float(fid["S_8"])
    h = float(fid["h"])
    cosmo = make_cosmology(omega_m, S_8, cfg)

    ell = eng_lsx.ell_grid
    d_ell = np.gradient(ell)
    ell_lo = np.maximum(ell - 0.5 * d_ell, 1.0)
    ell_hi = ell + 0.5 * d_ell
    n_ell = len(ell)
    n_th = len(eng_lsx.theta_arcmin)
    M_map = eng_lsx.bessel

    blocks_2d = cov2d_info["blocks"]
    z_np = cov2d_info["z_np"]
    chi_np = cov2d_info["chi_np"]  # Mpc
    W_eff = cov2d_info["W_eff"]  # Mpc^-1, shape (Nz, n_tr)
    n_s = 4
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])
    n_dim_2d_full = len(blocks_2d) * n_th

    sr_per_deg2 = (math.pi / 180.0) ** 2
    l_zero = {0: 1.0, 2: -0.5, 4: 0.375}

    # Count how many 3D tiers share each redshift slice (3 for stratified spx_t0/1/2, 1 for unstratified)
    tiers_per_slice: dict[str, int] = {}
    for cb in cal_blocks_3d:
        sl = cb.base.slice_name
        tiers_per_slice[sl] = tiers_per_slice.get(sl, 0) + 1

    n_3d_tot = sum(len(cb.y_raw) for cb in cal_blocks_3d)
    C_23_full = np.zeros((n_dim_2d_full, n_3d_tot), dtype=np.float64)

    # Precompute 2D theory vector for overlap SSC response
    if include_ssc:
        n_tr = W_eff.shape[1]
        k_hmpc = jnp.asarray(eng_lsx.k_grid)
        pk_nl_zk = np.asarray(ntheory.nonlinear_matter_power(cosmo, k_hmpc, jnp.asarray(z_np)), dtype=np.float64)
        k_mpc = np.asarray(eng_lsx.k_grid, dtype=np.float64) * h
        log_k_mpc = np.log(k_mpc)
        pk_nl_mpc = pk_nl_zk / (h**3)
        k_eval = (ell[None, :] + 0.5) / np.maximum(chi_np[:, None], 1.0)
        log_k_eval = np.log(np.clip(k_eval, k_mpc[0], k_mpc[-1]))
        P_nl_zl = np.zeros((len(z_np), n_ell), dtype=np.float64)
        for zi in range(len(z_np)):
            P_nl_zl[zi] = np.exp(np.interp(log_k_eval[zi], log_k_mpc, np.log(np.maximum(pk_nl_mpc[zi], 1e-30))))
        dz_w = np.gradient(z_np)
        Ez_np = np.asarray(ntheory.hubble_e(cosmo, jnp.asarray(z_np)), dtype=np.float64)
        dchi_np = dz_w / np.maximum((100.0 * h / 299792.458) * Ez_np, 1e-8)
        limber_w = dchi_np / np.maximum(chi_np**2, 1.0)
        C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl_zl)
        d2d_mean_full = np.zeros(n_dim_2d_full, dtype=np.float64)
        for b_i, (_, a, b, k_bes, _) in enumerate(blocks_2d):
            d2d_mean_full[b_i * n_th : (b_i + 1) * n_th] = M_map[k_bes] @ C_sig[a, b]

    col_off = 0
    for cb in cal_blocks_3d:
        b3 = cb.base
        n_out_b = len(cb.y_raw)
        n_k = len(b3.k_fit)
        n_ells = len(b3.sel_rows)
        z_lo, z_hi = SLICE_Z_BOUNDS[b3.slice_name]
        z_eff = b3.z_eff
        n_tiers = tiers_per_slice[b3.slice_name]

        # Comoving distances in Mpc/h (matching 3D P_ell(k) units)
        chi_lo_h = float(h * ntheory.comoving_distance(cosmo, jnp.asarray(z_lo)))
        chi_hi_h = float(h * ntheory.comoving_distance(cosmo, jnp.asarray(z_hi)))
        chi_eff_h = float(h * ntheory.comoving_distance(cosmo, jnp.asarray(z_eff)))
        dchi_h = max(chi_hi_h - chi_lo_h, 1.0)

        # Tier sky area and overlap area (sr)
        area_tier_deg2 = LSX3D_TOTAL_AREA_DEG2 / n_tiers
        omega_3d_tier = area_tier_deg2 * sr_per_deg2
        omega_ov_tier = (area_overlap_deg2 / n_tiers) * sr_per_deg2
        v_3d = b3.vol_survey

        # 3D k-bin edges in h/Mpc for b3.k_fit
        dk_3d = float(np.median(np.diff(b3.k_fit))) if n_k > 1 else 0.005
        k_lo_3d = np.maximum(b3.k_fit - 0.5 * dk_3d, 1e-5)
        k_hi_3d = b3.k_fit + 0.5 * dk_3d
        n_modes_3d = v_3d * (4.0 * math.pi / 3.0) * (k_hi_3d**3 - k_lo_3d**3) / ((2.0 * math.pi) ** 3)

        # Matter & galaxy power in (Mpc/h)^3 at z_eff
        k_j = jnp.asarray(b3.k_fit, dtype=jnp.float64)
        p_mm_h = np.asarray(ntheory.nonlinear_matter_power(cosmo, k_j, jnp.asarray(z_eff)), dtype=np.float64)
        b1_3d = 1.45 if b3.slice_name == "z1_mid" else 1.75
        p_gg_eff = (b1_3d**2) * p_mm_h + b3.shotnoise
        p_gm_3d = b1_3d * p_mm_h

        # Effective 2D tracer kernels averaged over the 3D shell [z_lo, z_hi] in (Mpc/h)^-1
        m_shell = (z_np >= z_lo) & (z_np <= z_hi)
        if not np.any(m_shell):
            col_off += n_out_b
            continue
        chi_shell_h = chi_np[m_shell] * h
        # W_eff is in Mpc^-1 -> W_eff_h = W_eff / h in (Mpc/h)^-1
        # Average W_eff_h over comoving depth dchi_h in the shell
        W_shell_h = np.zeros(W_eff.shape[1], dtype=np.float64)
        for tr_i in range(W_eff.shape[1]):
            W_shell_h[tr_i] = float(np.trapezoid(W_eff[m_shell, tr_i] / h, chi_shell_h)) / dchi_h

        # Build harmonic cross-cov C_L x P_ell(k) on un-rebinned (n_ells * n_k) grid first
        n_base_3d = n_ells * n_k
        C_23_block_base = np.zeros((n_dim_2d_full, n_base_3d), dtype=np.float64)

        # Precompute mode-overlap geometry matrix G(ell_idx, k_idx) = 2 * N_ov / (N_3d * N_2d_unit)
        # where N_2d = omega_2d * (ell_hi^2 - ell_lo^2) / (4 pi)
        # Note: omega_ov_tier / (omega_2d * sqrt(omega_3d_tier * omega_2d)) handled per 2D block
        k_l0 = ell_lo / chi_eff_h
        k_l1 = ell_hi / chi_eff_h
        ov_lo = np.maximum(k_lo_3d[None, :], k_l0[:, None])  # (n_ell, n_k)
        ov_hi = np.minimum(k_hi_3d[None, :], k_l1[:, None])
        has_ov = ov_hi > ov_lo
        n_2d_ov = np.where(
            has_ov,
            omega_ov_tier * ((ov_hi * chi_eff_h) ** 2 - (ov_lo * chi_eff_h) ** 2) / (4.0 * math.pi),
            0.0,
        )
        n_2d_unit = (ell_hi**2 - ell_lo**2) / (4.0 * math.pi)  # multiply by omega_2d

        # Multipole factors (2 ell + 1) L_ell(0)
        ells_map = [0 if r == 0 else (2 if r == 1 else 4) for r in b3.sel_rows]

        for b_i, (btype, a, b, k_bes, area_2d_deg2) in enumerate(blocks_2d):
            wa = W_shell_h[a]
            wb = W_shell_h[b]
            if abs(wa * wb) < 1e-18:
                continue
            omega_2d = area_2d_deg2 * sr_per_deg2
            # Effective overlap for this 2D block (bounded by min(area_2d, area_overlap))
            omega_ov_b = (min(area_2d_deg2, area_overlap_deg2) / n_tiers) * sr_per_deg2
            scale_ov = omega_ov_b / max(omega_ov_tier, 1e-30)
            f_ov_geom = omega_ov_b / max(math.sqrt(omega_3d_tier * omega_2d), 1e-30)

            # Transverse Wick factor for (a, b) with 3D galaxy field g:
            # If tracer a or b is a galaxy lens in the shell, P_{g,a} uses p_gg_eff (including bias/shot
            # for LSx auto-overlap, or b1_3d * b1_2d * P_mm for frostz cross-overlap).
            # Note: W_eff already includes b1_2d for galaxy tracers! So P_{g,a} / b1_2d = b1_3d * P_mm = p_gm_3d,
            # except when a is LSx galaxy overlapping itself where shot noise also contributes (~1% at k<=0.2).
            pa = p_gm_3d
            pb = p_gm_3d
            # Include radial shell weight: (wa * wb * dchi_h / chi_eff_h^2) * pa * pb
            radial_fac = (wa * wb * dchi_h / (chi_eff_h**2)) * pa * pb  # (n_k,)

            geom_lk = (
                (n_2d_ov * scale_ov)
                / np.maximum(n_modes_3d[None, :] * (omega_2d * n_2d_unit[:, None]), 1e-30)
                * 2.0
                * f_ov_geom
            )  # (n_ell, n_k)
            cov_cl_base = geom_lk * radial_fac[None, :]  # (n_ell, n_k)
            cov_real_base = M_map[k_bes] @ cov_cl_base  # (n_th, n_k)

            s_row = slice(b_i * n_th, (b_i + 1) * n_th)
            for a_idx, ell_3d in enumerate(ells_map):
                fac_ell = (2 * ell_3d + 1) * l_zero[ell_3d] * nbody_nl_boost
                C_23_block_base[s_row, a_idx * n_k : (a_idx + 1) * n_k] = fac_ell * cov_real_base

        # Project 3D columns through rebinning operator if present
        if cb.rebin_mat is not None:
            C_23_block = C_23_block_base @ cb.rebin_mat.T
        else:
            C_23_block = C_23_block_base

        # Add Takada & Hu (2013) overlap SSC coupling between 2D observables and 3D P_ell(k).
        # By Cauchy-Schwarz, Cov(delta_{b,2D}, delta_{b,3D}) = sqrt(f_ov_2d * f_ov_3d) * sigma_b(V_2D) * sigma_b(V_3D),
        # bounded by sigma_b^2(V_3D) (strictly PSD; never evaluate sigma_b^2 on the tiny sub-volume V_ov!).
        if include_ssc:
            k_lin = jnp.geomspace(1e-4, 2.0, 256)
            pk_lin = ntheory.linear_matter_power(cosmo, k_lin * h, jnp.asarray(z_eff)) * (h**3)
            sb2_3d = float(fcov.sigma_b_sq_sphere(k_lin, pk_lin, v_3d))
            f_ov_3d = omega_ov_tier / max(omega_3d_tier, 1e-30)
            # Only 2D blocks with nonzero support in [z_lo, z_hi] couple via this shell's delta_b
            r_2d_shell = np.zeros(n_dim_2d_full, dtype=np.float64)
            for b_i, (btype, a, b, _, area_2d_deg2) in enumerate(blocks_2d):
                if abs(W_shell_h[a] * W_shell_h[b]) < 1e-18:
                    continue
                f_ov_2d = min(area_2d_deg2, area_overlap_deg2) / max(area_2d_deg2, 1e-12) / n_tiers
                resp = 2.0 if btype in ("xi_p", "xi_m", "gt") else 1.5
                s_row = slice(b_i * n_th, (b_i + 1) * n_th)
                r_2d_shell[s_row] = resp * math.sqrt(f_ov_2d * f_ov_3d) * d2d_mean_full[s_row]
            r_3d = 2.2 * cb.y_raw
            C_23_block = C_23_block + sb2_3d * np.outer(r_2d_shell, r_3d)

        C_23_full[:, col_off : col_off + n_out_b] = C_23_block
        col_off += n_out_b

    C_23 = C_23_full[keep_2d, :]
    return C_23, {
        "area_overlap_deg2": float(area_overlap_deg2),
        "overlap_frac_of_lsx3d": round(float(area_overlap_deg2 / LSX3D_TOTAL_AREA_DEG2), 4),
        "nbody_nl_boost": float(nbody_nl_boost),
        "include_ssc": bool(include_ssc),
        "shape": [int(C_23.shape[0]), int(C_23.shape[1])],
    }


def assemble_joint_2d3d_covariance(
    C_2d: np.ndarray,
    C_3d: np.ndarray,
    C_23: np.ndarray | None = None,
    lw_2d_lam: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Assemble full joint (2D + 3D) covariance, verify strict PSD & Schur complement, invert.

    Applies Ledoit-Wolf correlation shrinkage `lw_2d_lam` to the 2D block (matching Wave 6/7)
    before combining with C_3d and C_23 so comparisons between block-diagonal and cross-cov
    are strictly apples-to-apples.
    """
    n2 = C_2d.shape[0]
    n3 = C_3d.shape[0]
    sd2 = np.sqrt(np.maximum(np.diag(C_2d), 1e-30))
    R2 = 0.5 * (C_2d / np.outer(sd2, sd2) + (C_2d / np.outer(sd2, sd2)).T)
    R2_reg = (1.0 - lw_2d_lam) * R2 + lw_2d_lam * np.eye(n2)
    C2_reg = 0.5 * (R2_reg * np.outer(sd2, sd2) + (R2_reg * np.outer(sd2, sd2)).T)

    C3_sym = 0.5 * (C_3d + C_3d.T)
    if C_23 is None:
        C_23_use = np.zeros((n2, n3), dtype=np.float64)
    else:
        C_23_use = np.asarray(C_23, dtype=np.float64)

    C_joint = np.block([[C2_reg, C_23_use], [C_23_use.T, C3_sym]])
    C_joint = 0.5 * (C_joint + C_joint.T)

    sd_j = np.sqrt(np.maximum(np.diag(C_joint), 1e-30))
    R_joint = C_joint / np.outer(sd_j, sd_j)
    R_joint = 0.5 * (R_joint + R_joint.T)
    eigs_R = np.linalg.eigvalsh(R_joint)

    # Cross-correlation block diagnostics
    R_23 = R_joint[:n2, n2:]
    max_abs_r23 = float(np.max(np.abs(R_23))) if R_23.size > 0 else 0.0
    rms_r23 = float(np.sqrt(np.mean(R_23**2))) if R_23.size > 0 else 0.0

    # Verify Schur complement PSD: S = C3 - C23^T C2^-1 C23
    L2 = np.linalg.cholesky(C2_reg)
    X = np.linalg.solve(L2, C_23_use)
    S_schur = C3_sym - X.T @ X
    S_schur = 0.5 * (S_schur + S_schur.T)
    sd3 = np.sqrt(np.maximum(np.diag(C3_sym), 1e-30))
    S_norm = S_schur / np.outer(sd3, sd3)
    min_eig_schur = float(np.linalg.eigvalsh(S_norm)[0])

    if eigs_R[0] <= 0.0 or min_eig_schur <= 0.0:
        raise ValueError(
            f"Joint 2D+3D covariance is NOT strictly PSD! min_eig(R)={eigs_R[0]:.3e}, "
            f"min_eig(Schur)={min_eig_schur:.3e}"
        )

    # Invert via Cholesky of correlation matrix for maximum numerical precision across mixed units
    L_R = np.linalg.cholesky(R_joint)
    R_inv = np.linalg.solve(L_R.T, np.linalg.solve(L_R, np.eye(n2 + n3)))
    inv_sd = 1.0 / sd_j
    C_joint_inv = R_inv * np.outer(inv_sd, inv_sd)
    C_joint_inv = 0.5 * (C_joint_inv + C_joint_inv.T)

    diag = {
        "n_2d": int(n2),
        "n_3d": int(n3),
        "psd_verified": True,
        "min_eig_R_joint": round(float(eigs_R[0]), 6),
        "max_eig_R_joint": round(float(eigs_R[-1]), 3),
        "cond_R_joint": round(float(eigs_R[-1] / eigs_R[0]), 2),
        "min_eig_schur_norm": round(min_eig_schur, 6),
        "max_abs_r23": round(max_abs_r23, 5),
        "rms_r23": round(rms_r23, 5),
    }
    return C_joint, C_joint_inv, diag
