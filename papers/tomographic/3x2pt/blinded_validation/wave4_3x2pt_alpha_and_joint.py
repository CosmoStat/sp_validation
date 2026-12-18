#!/usr/bin/env python3
"""River 4 Wave 4 Step 3:
1) Compare w(theta)-only chi2/dof across all 6 multi-band / nonlinear w_sys & 5-band variants.
2) Run full strictly-blinded 24-gate DES/KiDS/HSC validation for frostz DeepOpt with River 3 Wave 2
   flux-perturbed magnification slopes (alpha_flux) on BOTH clean_3b (4,924 deg^2) and clean_5b (3,907 deg^2),
   including magnification sensitivity (alpha_flux vs frozen-pz vs poisson-e vs BPZ) and EFT vs linear bias.
3) Build physically-exact 14-tracer joint LSx + frostz 3x2pt covariance and run strictly-blinded
   multi-tracer LSx + frostz 3x2pt chain & forecast.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or saves absolute (Omega_m, S_8, sigma_8) values on real data.
- All saved chains and reported shifts are strictly zero-centered relative to blinded fiducial means.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j1
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from narcissus.cosmology import theory  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import (
    build_fast_surrogate_and_fisher,
    make_keep_flat,
    run_whitened_mcmc,
)  # noqa: E402
from theory_3x2pt import (  # noqa: E402
    ARCMIN2_PER_SR,
    FULL_SKY_DEG2,
    ThreeByTwoEngine,
    build_scale_cut_mask,
    build_theta_grid,
    load_analysis_config,
    make_cosmology,
)
from wave3_verify_cov_and_chains import (
    compute_physical_covariance,
    run_converged_blinded_fit,
)  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_joint_14tracer_covariance(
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
) -> dict[str, np.ndarray]:
    """Physically-exact 14-tracer joint (LSx + frostz) 3x2pt analytic covariance.

    Tracers: [S1..S4 (0..3), LSx L1..L5 (4..8), frostz L1..L5 (9..13)].
    Blocks:  [xi_p (10), xi_m (10), gt_lsx (20), w_lsx (5), gt_fr (20), w_fr (5)] = 70 blocks.
    """
    n_s, n_l1, n_l2 = 4, 5, 5
    n_tr = n_s + n_l1 + n_l2
    ell = eng_lsx.ell_grid
    d_ell = np.gradient(ell)
    n_ell = len(ell)
    n_th = len(eng_lsx.theta_arcmin)

    cosmo = make_cosmology(omega_m, S_8, eng_lsx.cfg)
    z = jnp.asarray(eng_lsx.z_grid)
    h = float(eng_lsx.cfg["fiducial_cosmology"]["h"])
    chi = theory.comoving_distance(cosmo, z)
    Ez = theory.hubble_e(cosmo, z)
    H0_c = (100.0 * h) / 299792.458
    dz_dchi = H0_c * Ez
    dz_w = jnp.gradient(z)
    dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
    limber_w = np.asarray(dchi / jnp.maximum(chi**2, 1.0), dtype=np.float64)
    chi_np = np.asarray(chi, dtype=np.float64)
    z_np = np.asarray(z, dtype=np.float64)
    dchi_np = np.asarray(dchi, dtype=np.float64)

    nz_s_z = eng_lsx._shift_nz(
        jnp.asarray(eng_lsx.z_s), jnp.asarray(eng_lsx.nz_s), jnp.zeros(n_s), z
    )
    nz_l1_z = eng_lsx._shift_nz(
        jnp.asarray(eng_lsx.z_l), jnp.asarray(eng_lsx.nz_l), jnp.zeros(n_l1), z
    )
    nz_l2_z = eng_fr._shift_nz(
        jnp.asarray(eng_fr.z_l), jnp.asarray(eng_fr.nz_l), jnp.zeros(n_l2), z
    )

    pref = 1.5 * omega_m * (H0_c**2) * (1.0 + z) * chi
    chi_ratio = jnp.maximum(
        0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
    )
    W_s = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_z, dz_w),
        dtype=np.float64,
    )
    W_l1_lens = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l1_z, dz_w),
        dtype=np.float64,
    )
    W_l2_lens = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l2_z, dz_w),
        dtype=np.float64,
    )
    W_g1 = np.asarray(nz_l1_z * dz_dchi[:, None], dtype=np.float64)
    W_g2 = np.asarray(nz_l2_z * dz_dchi[:, None], dtype=np.float64)

    a1 = np.asarray(eng_lsx.lens_meta["alpha_mag"], dtype=np.float64)
    a2 = np.asarray(eng_fr.lens_meta["alpha_mag"], dtype=np.float64)
    W_mag1 = (2.0 * (a1[None, :] - 1.0)) * W_l1_lens
    W_mag2 = (2.0 * (a2[None, :] - 1.0)) * W_l2_lens

    k_hmpc = jnp.asarray(eng_lsx.k_grid)
    pk_lin_zk = theory.linear_matter_power(cosmo, k_hmpc, z)
    pk_nl_zk = theory.nonlinear_matter_power(cosmo, k_hmpc, z)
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
    area_ov_fr = min(area_cs, area_fr)
    blocks = []
    for i, j in pairs_ss:
        blocks.append(("xi_p", i, j, "xi_p", area_cs))
    for i, j in pairs_ss:
        blocks.append(("xi_m", i, j, "xi_m", area_cs))
    for k in range(n_l1):
        for j in range(n_s):
            blocks.append(("gt", n_s + k, j, "gt", area_lsx))
    for k in range(n_l1):
        blocks.append(("w", n_s + k, n_s + k, "w", area_lsx))
    for k in range(n_l2):
        for j in range(n_s):
            blocks.append(("gt", n_s + n_l1 + k, j, "gt", area_ov_fr))
    for k in range(n_l2):
        blocks.append(("w", n_s + n_l1 + k, n_s + n_l1 + k, "w", area_fr))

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
            var_noise = (sig_e[b] ** 2) / (
                area_arcmin2 * annulus_arcmin2 * n_lens_all[k_l] * n_src[b]
            )
        else:
            k_l = a - n_s
            var_noise = 2.0 / (area_arcmin2 * annulus_arcmin2 * (n_lens_all[k_l] ** 2))
        cov_g[s, s] += np.diag(var_noise)

    cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
    cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
    if include_ssc or include_cng:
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
            sigma_b2_z[zi] = np.sum(k_perp * dk_perp * pk_lin_z * (w_disk**2)) / (
                2.0 * np.pi
            )

        if include_ssc:
            D_ssc = np.zeros((n_dim, len(z_np)), dtype=np.float64)
            R_mm = 2.0 + 0.7 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gm = 1.6 + 0.5 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            R_gg = 1.2 + 0.4 / (1.0 + (0.2 / np.maximum(k_grid, 1e-4)) ** 1.5)
            inv_chi2 = 1.0 / np.maximum(chi_np**2, 1.0)
            for b_i, (btype, a, b, k_bes, _) in enumerate(blocks):
                s = slice(b_i * n_th, (b_i + 1) * n_th)
                M_b = M_map[k_bes]
                R_b = (
                    R_mm
                    if btype in ("xi_p", "xi_m")
                    else (R_gm if btype == "gt" else R_gg)
                )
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
            w_cng_z = (
                dchi_np
                / np.maximum(4.0 * np.pi * f_sky_ref * np.maximum(chi_np**2, 1.0), 1.0)
                * 1.5e4
            )
            cov_cng = (D_cng * w_cng_z[None, :]) @ D_cng.T

    cov_tot = 0.5 * ((cov_g + cov_ssc + cov_cng) + (cov_g + cov_ssc + cov_cng).T)
    return {"cov_total": cov_tot, "cov_gaussian": 0.5 * (cov_g + cov_g.T)}


def run_joint_lsx_frostz_blinded(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    dv_fr: dict[str, np.ndarray],
    masks_lsx: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    C_joint_full: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    ref_s8_lsx: float,
    ref_om_lsx: float,
    sig_s8_lsx: float,
    sig_om_lsx: float,
    blind_id: str,
) -> dict:
    """Strictly blinded joint multi-tracer LSx + frostz 3x2pt fit (42 parameters)."""
    keep_lsx = make_keep_flat(masks_lsx)
    keep_fr_2x2 = np.concatenate([masks_fr["gt"].ravel(), masks_fr["w"].ravel()])
    keep_joint = np.concatenate([keep_lsx, keep_fr_2x2])

    y_obs = np.concatenate(
        [
            dv_lsx["xi_p"][masks_lsx["xi_p"]],
            dv_lsx["xi_m"][masks_lsx["xi_m"]],
            dv_lsx["gt"][masks_lsx["gt"]],
            dv_lsx["w"][masks_lsx["w"]],
            dv_fr["gt"][masks_fr["gt"]],
            dv_fr["w"][masks_fr["w"]],
        ]
    )
    C_k = C_joint_full[np.ix_(keep_joint, keep_joint)]
    C_inv = np.linalg.inv(C_k)

    # Audit covariance conditioning
    eigs = np.linalg.eigvalsh(C_k)
    cond_num = float(eigs[-1] / max(eigs[0], 1e-30))

    fid = cfg["fiducial_cosmology"]
    src_bins = cfg["survey"]["source_bins"]
    b1_lsx = np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64)
    b1_fr = np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64)

    param_names = (
        ["omega_m", "S_8", "A_IA", "log10_T_AGN"]
        + [f"m_{i}" for i in range(4)]
        + [f"dz_s_{i}" for i in range(4)]
        + [f"b1_lsx_{k}" for k in range(5)]
        + [f"b2_lsx_{k}" for k in range(5)]
        + [f"dz_lsx_{k}" for k in range(5)]
        + [f"b1_fr_{k}" for k in range(5)]
        + [f"b2_fr_{k}" for k in range(5)]
        + [f"dz_fr_{k}" for k in range(5)]
    )
    p_mean = {
        "omega_m": fid["omega_m"],
        "S_8": fid["S_8"],
        "A_IA": 0.0,
        "log10_T_AGN": fid["log10_T_AGN"],
    }
    p_sig = {"omega_m": 0.5, "S_8": 0.5, "A_IA": 2.0, "log10_T_AGN": 0.35}
    lo = [0.15, 0.50, -4.0, 7.3]
    hi = [0.55, 1.15, 4.0, 8.3]
    for i in range(4):
        p_mean[f"m_{i}"] = float(src_bins[i]["m_prior_mean"])
        p_sig[f"m_{i}"] = float(src_bins[i]["m_prior_sigma"])
        lo.append(-0.15)
        hi.append(0.15)
    for i in range(4):
        p_mean[f"dz_s_{i}"] = 0.0
        p_sig[f"dz_s_{i}"] = float(src_bins[i]["dz_prior_sigma"])
        lo.append(-0.30)
        hi.append(0.30)
    for pref_n, b1_v, dz_s in [
        ("lsx", b1_lsx, eng_lsx.lens_meta["dz_sigma"]),
        ("fr", b1_fr, eng_fr.lens_meta["dz_sigma"]),
    ]:
        for k in range(5):
            p_mean[f"b1_{pref_n}_{k}"] = float(b1_v[k])
            p_sig[f"b1_{pref_n}_{k}"] = 2.0
            lo.append(0.5)
            hi.append(3.5)
        for k in range(5):
            p_mean[f"b2_{pref_n}_{k}"] = 0.0
            p_sig[f"b2_{pref_n}_{k}"] = 1.5
            lo.append(-3.0)
            hi.append(3.0)
        for k in range(5):
            p_mean[f"dz_{pref_n}_{k}"] = 0.0
            p_sig[f"dz_{pref_n}_{k}"] = float(dz_s[k])
            lo.append(-0.15)
            hi.append(0.15)

    lo = np.array(lo, dtype=np.float64)
    hi = np.array(hi, dtype=np.float64)
    prior_means = np.array([p_mean[p] for p in param_names], dtype=np.float64)
    prior_iv = np.array([1.0 / (p_sig[p] ** 2) for p in param_names], dtype=np.float64)

    def eval_joint_vec(p_dict: dict) -> np.ndarray:
        m_s = jnp.array([p_dict[f"m_{i}"] for i in range(4)])
        dz_s = jnp.array([p_dict[f"dz_s_{i}"] for i in range(4)])
        d1 = eng_lsx.predict_real_space(
            omega_m=p_dict["omega_m"],
            S_8=p_dict["S_8"],
            A_IA=p_dict["A_IA"],
            log10_T_AGN=p_dict["log10_T_AGN"],
            b1=jnp.array([p_dict[f"b1_lsx_{k}"] for k in range(5)]),
            b2=jnp.array([p_dict[f"b2_lsx_{k}"] for k in range(5)]),
            m_s=m_s,
            dz_s=dz_s,
            dz_l=jnp.array([p_dict[f"dz_lsx_{k}"] for k in range(5)]),
        )
        d2 = eng_fr.predict_real_space(
            omega_m=p_dict["omega_m"],
            S_8=p_dict["S_8"],
            A_IA=p_dict["A_IA"],
            log10_T_AGN=p_dict["log10_T_AGN"],
            b1=jnp.array([p_dict[f"b1_fr_{k}"] for k in range(5)]),
            b2=jnp.array([p_dict[f"b2_fr_{k}"] for k in range(5)]),
            m_s=m_s,
            dz_s=dz_s,
            dz_l=jnp.array([p_dict[f"dz_fr_{k}"] for k in range(5)]),
        )
        return np.concatenate(
            [
                np.asarray(d1["xi_p"])[masks_lsx["xi_p"]],
                np.asarray(d1["xi_m"])[masks_lsx["xi_m"]],
                np.asarray(d1["gt"])[masks_lsx["gt"]],
                np.asarray(d1["w"])[masks_lsx["w"]],
                np.asarray(d2["gt"])[masks_fr["gt"]],
                np.asarray(d2["w"])[masks_fr["w"]],
            ]
        )

    def build_jac(center_d: dict):
        t0_v = eval_joint_vec(center_d)
        J = np.zeros((len(t0_v), len(param_names)), dtype=np.float64)
        for j, pname in enumerate(param_names):
            eps = (
                0.004
                if pname in ("omega_m", "S_8")
                else (
                    0.005
                    if pname.startswith("dz_")
                    else (0.002 if pname.startswith("m_") else 0.03)
                )
            )
            p_p = dict(center_d)
            p_p[pname] = min(center_d[pname] + eps, hi[j])
            p_m = dict(center_d)
            p_m[pname] = max(center_d[pname] - eps, lo[j])
            J[:, j] = (eval_joint_vec(p_p) - eval_joint_vec(p_m)) / max(
                p_p[pname] - p_m[pname], 1e-12
            )
        F_data = J.T @ C_inv @ J
        F_tot = F_data + np.diag(prior_iv)
        P_cov = np.linalg.inv(F_tot)
        return t0_v, J, F_data, F_tot, P_cov

    center = dict(p_mean)
    prev_obj = np.inf
    gn_trace = []
    for it in range(5):
        t0_v, J, F_data, F_tot, P_cov = build_jac(center)
        c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
        r0 = y_obs - t0_v
        obj0 = float(r0 @ C_inv @ r0 + np.sum(prior_iv * ((c_vec - prior_means) ** 2)))
        gn_trace.append(round(float(r0 @ C_inv @ r0), 2))
        rhs = J.T @ C_inv @ r0 + prior_iv * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)
        best_vec, best_obj = c_vec, obj0
        for step in (1.0, 0.5, 0.25):
            cand = np.clip(c_vec + step * dth, lo + 1e-5, hi - 1e-5)
            rc = y_obs - eval_joint_vec(dict(zip(param_names, cand)))
            objc = float(
                rc @ C_inv @ rc + np.sum(prior_iv * ((cand - prior_means) ** 2))
            )
            if objc < best_obj:
                best_obj, best_vec = objc, cand
                break
        center = dict(zip(param_names, best_vec))
        if abs(prev_obj - best_obj) < 0.1 and it >= 1:
            break
        prev_obj = best_obj

    t_map, J_map, F_data, F_tot, P_cov = build_jac(center)
    c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
    r_ex = y_obs - t_map
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    gn_trace.append(round(chi2_ex, 2))
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    pte_ex = float(1.0 - chi2_dist.cdf(chi2_ex, dof_eff))

    chain = run_whitened_mcmc(
        y_obs,
        t_map,
        J_map,
        C_inv,
        c_vec,
        prior_means,
        prior_iv,
        lo,
        hi,
        P_cov,
        rng,
        n_steps=10000,
    )
    om_m, s8_m = float(chain["mean"][0]), float(chain["mean"][1])
    om_s, s8_s = float(chain["std"][0]), float(chain["std"][1])

    # Strictly zero-centered chain saved to disk
    np.savez_compressed(
        CHAIN_DIR / "blinded_joint_lsx_frostz_w4_zerocentered.npz",
        dOm=chain["samples"][:, 0] - om_m,
        dS8=chain["samples"][:, 1] - s8_m,
        sigma_Om=om_s,
        sigma_S8=s8_s,
        blind_id=blind_id,
    )

    # Schur complement: frostz 2x2pt conditioned on LSx 3x2pt
    n_lsx = int(keep_lsx.sum())
    sl_1, sl_2 = slice(0, n_lsx), slice(n_lsx, len(y_obs))
    C_cond = C_k[sl_2, sl_2] - C_k[sl_1, sl_2].T @ np.linalg.solve(
        C_k[sl_1, sl_1], C_k[sl_1, sl_2]
    )
    r_cond = r_ex[sl_2] - C_k[sl_1, sl_2].T @ np.linalg.solve(
        C_k[sl_1, sl_1], r_ex[sl_1]
    )
    chi2_fr_given_lsx = float(r_cond @ np.linalg.solve(C_cond, r_cond))

    return {
        "n_data": int(len(y_obs)),
        "n_lsx_3x2": n_lsx,
        "n_frostz_2x2": int(len(y_obs) - n_lsx),
        "n_eff_params": round(n_eff, 2),
        "dof_eff": round(dof_eff, 2),
        "chi2_map": round(chi2_ex, 2),
        "reduced_chi2": round(chi2_ex / dof_eff, 3),
        "pte_analytic": round(pte_ex, 4),
        "gn_trace": gn_trace,
        "rhat_max": round(float(chain["rhat_max"]), 4),
        "cov_min_eig": float(eigs[0]),
        "cov_cond_num": float(cond_num),
        "chi2_frostz_2x2_given_lsx_3x2": round(chi2_fr_given_lsx, 2),
        "sigma_S8_joint": round(s8_s, 4),
        "sigma_Om_joint": round(om_s, 4),
        "sigma_S8_fisher": round(float(np.sqrt(P_cov[1, 1])), 4),
        "sigma_Om_fisher": round(float(np.sqrt(P_cov[0, 0])), 4),
        "gain_S8_vs_lsx_pct": round(100.0 * (1.0 - s8_s / sig_s8_lsx), 2),
        "gain_Om_vs_lsx_pct": round(100.0 * (1.0 - om_s / sig_om_lsx), 2),
        "dS8_joint_minus_lsx": round(s8_m - ref_s8_lsx, 4),
        "dOm_joint_minus_lsx": round(om_m - ref_om_lsx, 4),
    }


def run_full_frostz_suite(
    label: str,
    dv_path: Path,
    stamp_path: Path,
    area_lens: float,
    n_bar_ov: list[float],
    alpha_flux: list[float],
    alpha_variants: dict[str, list[float]],
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[
    dict, ThreeByTwoEngine, dict[str, np.ndarray], dict[str, np.ndarray], float, float
]:
    """Run full strictly-blinded 24-gate validation + magnification/bias robustness for frostz."""
    stamp = json.loads(stamp_path.read_text())
    require_blind_stamp(stamp)
    d3 = np.load(dv_path)
    dv_b = {k: np.asarray(d3[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    eng = ThreeByTwoEngine.create("frostz", cfg)
    eng.lens_meta["alpha_mag"] = list(alpha_flux)
    masks_eft = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "eft_1loop"
    )
    masks_lin = build_scale_cut_mask(
        eng.theta_arcmin, eng.lens_meta["z_means"], cfg, "linear_baseline"
    )
    keep_eft = make_keep_flat(masks_eft)

    fid = cfg["fiducial_cosmology"]
    b1_fid = np.asarray(eng.lens_meta["b1_fid"], dtype=np.float64)
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_ov = min(area_cs, area_lens)

    cov_phys = compute_physical_covariance(
        eng,
        fid["omega_m"],
        fid["S_8"],
        b1_fid,
        area_cs_deg2=area_cs,
        area_lens_deg2=area_lens,
        area_overlap_deg2=area_ov,
        n_lens_arcmin2_override=n_bar_ov,
        include_ssc=True,
        include_cng=True,
    )
    C_tot = cov_phys["cov_total"]
    C_g = cov_phys["cov_gaussian"]

    # Fiducial 3x2pt fit with alpha_flux
    fid_res = run_converged_blinded_fit(
        eng, dv_b, masks_eft, C_tot, cfg, rng, variant="fiducial", n_steps=10000
    )
    ref_om, ref_s8 = float(fid_res["mean"][0]), float(fid_res["mean"][1])
    sig_om, sig_s8 = float(fid_res["std"][0]), float(fid_res["std"][1])

    np.savez_compressed(
        CHAIN_DIR / f"blinded_fiducial_frostz_w4_{label}_zerocentered.npz",
        dOm=fid_res["samples"][:, 0] - ref_om,
        dS8=fid_res["samples"][:, 1] - ref_s8,
        sigma_Om=sig_om,
        sigma_S8=sig_s8,
        blind_id=stamp["BLIND_ID"],
    )

    # Schur decomposition at 3x2 MAP
    n_cs = int(masks_eft["xi_p"].sum() + masks_eft["xi_m"].sum())
    n_gt = int(masks_eft["gt"].sum())
    n_w = int(masks_eft["w"].sum())
    r = fid_res["r_exact"]
    C = fid_res["C_kept"]
    sl_cs, sl_2x2 = slice(0, n_cs), slice(n_cs, n_cs + n_gt + n_w)
    sl_gt, sl_w = slice(n_cs, n_cs + n_gt), slice(n_cs + n_gt, n_cs + n_gt + n_w)
    chi2_cs = float(r[sl_cs] @ np.linalg.solve(C[sl_cs, sl_cs], r[sl_cs]))
    chi2_2x2 = float(r[sl_2x2] @ np.linalg.solve(C[sl_2x2, sl_2x2], r[sl_2x2]))
    chi2_gt = float(r[sl_gt] @ np.linalg.solve(C[sl_gt, sl_gt], r[sl_gt]))
    chi2_w = float(r[sl_w] @ np.linalg.solve(C[sl_w, sl_w], r[sl_w]))
    C_cond = C[sl_2x2, sl_2x2] - C[sl_cs, sl_2x2].T @ np.linalg.solve(
        C[sl_cs, sl_cs], C[sl_cs, sl_2x2]
    )
    r_cond = r[sl_2x2] - C[sl_cs, sl_2x2].T @ np.linalg.solve(C[sl_cs, sl_cs], r[sl_cs])
    chi2_2x2_given_cs = float(r_cond @ np.linalg.solve(C_cond, r_cond))

    # w(theta)-only fit
    m_w_only = {
        k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in masks_eft.items()
    }
    w_res = run_converged_blinded_fit(
        eng,
        dv_b,
        m_w_only,
        C_tot,
        cfg,
        rng,
        variant="fiducial",
        max_gn=3,
        n_steps=4000,
        init_center=fid_res["center"],
    )

    # P2 Internal consistency (CS vs 2x2pt + drop-one-bin)
    all_true = {k: np.ones_like(v, dtype=bool) for k, v in masks_eft.items()}
    pnames_f, _, psig_f, _, _ = build_param_spec(eng, cfg, "fiducial")
    _, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng,
        all_true,
        np.eye(C_tot.shape[0]),
        fid_res["center"],
        pnames_f,
        psig_f,
        use_eft=True,
    )
    prior_iv = np.array(
        [
            0.0 if not np.isfinite(psig_f[p]) else 1.0 / (psig_f[p] ** 2)
            for p in pnames_f
        ]
    )
    P_fid = fid_res["P_cov"]

    p2_tests = {}
    cs_res = t2_res = None
    for sub in [
        "cosmic_shear_only",
        "2x2pt_only",
        "drop_S1",
        "drop_S2",
        "drop_S3",
        "drop_S4",
        "drop_L1",
        "drop_L2",
        "drop_L3",
        "drop_L4",
        "drop_L5",
    ]:
        m_sub = make_subset_mask(masks_eft, sub, eng.theta_arcmin)
        n_gn_sub = 2 if sub in ("cosmic_shear_only", "2x2pt_only") else 1
        r_sub = run_converged_blinded_fit(
            eng,
            dv_b,
            m_sub,
            C_tot,
            cfg,
            rng,
            variant="fiducial",
            max_gn=n_gn_sub,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        if sub == "cosmic_shear_only":
            cs_res = r_sub
        elif sub == "2x2pt_only":
            t2_res = r_sub
        k_sub = make_keep_flat(m_sub)
        J_s = J_all[k_sub, :]
        C_s = C_tot[np.ix_(k_sub, k_sub)]
        P_sub = np.linalg.inv(J_s.T @ np.linalg.solve(C_s, J_s) + np.diag(prior_iv))
        sig_diff = float(np.sqrt(max(float(P_sub[1, 1] - P_fid[1, 1]), 1e-8)))
        dS8 = float(r_sub["mean"][1] - ref_s8)
        z_diff = dS8 / sig_diff
        p2_tests[sub] = {
            "dS8_vs_fid": round(dS8, 4),
            "dS8_in_sigma_diff": round(z_diff, 3),
            "sig_diff": round(sig_diff, 4),
            "sigma_S8": round(float(r_sub["std"][1]), 4),
            "chi2_map": round(r_sub["chi2_map"], 2),
            "dof_eff": round(r_sub["dof_eff"], 1),
            "pte_gof": round(r_sub["pte_analytic"], 4),
            "pass": bool(abs(z_diff) < 3.0),
        }

    dS8_cs_2x2 = float(cs_res["mean"][1] - t2_res["mean"][1])
    cs_2x2_sig = abs(dS8_cs_2x2) / float(np.hypot(cs_res["std"][1], t2_res["std"][1]))
    cs_2x2_pte = float(1.0 - chi2_dist.cdf(cs_2x2_sig**2, 1))
    gain_pct = 100.0 * (1.0 - sig_s8 / float(cs_res["std"][1]))

    # P4 Robustness + Magnification comparison
    p4_results = {}
    for vname, vmask, vcov in [
        ("linear_8_6", masks_lin, C_tot),
        ("gaussian_cov_only", masks_eft, C_g),
        ("baryons_fixed", masks_eft, C_tot),
        ("tatt_ia", masks_eft, C_tot),
        ("h1_add_e_marg", masks_eft, C_tot),
        ("m_prior_3x", masks_eft, C_tot),
        ("dz_prior_3x", masks_eft, C_tot),
        ("P5_dz4_free", masks_eft, C_tot),
    ]:
        v_var = "fiducial" if vname == "gaussian_cov_only" else vname
        n_gn_v = 2 if vname in ("linear_8_6", "baryons_fixed", "P5_dz4_free") else 1
        r_v = run_converged_blinded_fit(
            eng,
            dv_b,
            vmask,
            vcov,
            cfg,
            rng,
            variant=v_var,
            max_gn=n_gn_v,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        dS8_v = float(r_v["mean"][1] - ref_s8)
        dOm_v = float(r_v["mean"][0] - ref_om)
        entry = {
            "dS8_in_sigma_fid": round(dS8_v / sig_s8, 3),
            "dOm_in_sigma_fid": round(dOm_v / sig_om, 3),
            "sigma_S8": round(float(r_v["std"][1]), 4),
            "sigma_Om": round(float(r_v["std"][0]), 4),
            "chi2_map": round(r_v["chi2_map"], 2),
            "dof_eff": round(r_v["dof_eff"], 1),
            "pte": round(r_v["pte_analytic"], 4),
        }
        if vname == "P5_dz4_free":
            idx_dz4 = r_v["param_names"].index("dz_s_3")
            entry["dz4_free_mean"] = round(float(r_v["mean"][idx_dz4]), 4)
            entry["dz4_free_std"] = round(float(r_v["std"][idx_dz4]), 4)
        p4_results[vname] = entry

    # Magnification slope sensitivity (alpha_frozen_pz, alpha_poisson_e, alpha_bpz_wave3)
    mag_sensitivity = {}
    for aname, avals in alpha_variants.items():
        eng_a = ThreeByTwoEngine.create("frostz", cfg)
        eng_a.lens_meta["alpha_mag"] = list(avals)
        r_a = run_converged_blinded_fit(
            eng_a,
            dv_b,
            masks_eft,
            C_tot,
            cfg,
            rng,
            variant="fiducial",
            max_gn=2,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        dS8_a = float(r_a["mean"][1] - ref_s8)
        dOm_a = float(r_a["mean"][0] - ref_om)
        mag_sensitivity[aname] = {
            "alpha_mag": [round(float(x), 4) for x in avals],
            "C_mag": [round(float(2.0 * (x - 1.0)), 4) for x in avals],
            "dS8_vs_alpha_flux": round(dS8_a, 4),
            "dS8_in_sigma_fid": round(dS8_a / sig_s8, 3),
            "dOm_in_sigma_fid": round(dOm_a / sig_om, 3),
            "sigma_S8": round(float(r_a["std"][1]), 4),
            "chi2_map": round(r_a["chi2_map"], 2),
            "dof_eff": round(r_a["dof_eff"], 1),
            "pte": round(r_a["pte_analytic"], 4),
        }

    # D7 small vs large scale split
    m_sm = make_subset_mask(masks_eft, "small_theta_lt25", eng.theta_arcmin)
    m_lg = make_subset_mask(masks_eft, "large_theta_ge25", eng.theta_arcmin)
    r_sm = run_converged_blinded_fit(
        eng,
        dv_b,
        m_sm,
        C_tot,
        cfg,
        rng,
        variant="fiducial",
        max_gn=2,
        n_steps=6000,
        init_center=fid_res["center"],
    )
    r_lg = run_converged_blinded_fit(
        eng,
        dv_b,
        m_lg,
        C_tot,
        cfg,
        rng,
        variant="fiducial",
        max_gn=2,
        n_steps=6000,
        init_center=fid_res["center"],
    )
    d7_dS8 = float(r_sm["mean"][1] - r_lg["mean"][1])
    d7_sig = abs(d7_dS8) / float(np.hypot(r_sm["std"][1], r_lg["std"][1]))
    d7_pte = float(1.0 - chi2_dist.cdf(d7_sig**2, 1))

    # P3 nuisance pulls
    p3_flags = []
    for idx, pname in enumerate(fid_res["param_names"]):
        if idx < 2:
            continue
        ps = float(fid_res["prior_sigmas"][idx])
        if np.isfinite(ps):
            pull = (
                abs(float(fid_res["mean"][idx]) - float(fid_res["prior_means"][idx]))
                / ps
            )
            if pull > 3.0:
                p3_flags.append(pname)

    # 200-mock decider
    n_kept = int(keep_eft.sum())
    Ct_k = C_tot[np.ix_(keep_eft, keep_eft)]
    L_ct = np.linalg.cholesky(Ct_k)
    mock_noise = rng.standard_normal((200, n_kept)) @ L_ct.T
    J_k = J_all[keep_eft, :]
    C_k_inv = np.linalg.inv(Ct_k)
    P_proj = np.eye(n_kept) - J_k @ P_fid @ J_k.T @ C_k_inv
    mock_chi2 = np.array(
        [float((P_proj @ mn) @ C_k_inv @ (P_proj @ mn)) for mn in mock_noise]
    )
    pte_mock = float(np.mean(mock_chi2 >= fid_res["chi2_map"]))

    # Nulls: gamma_x and boost
    gx_kept = np.asarray(d3["gx"])[masks_eft["gt"]]
    C_gt_diag = np.diag(C[sl_gt, sl_gt])
    gx_chi2 = float(np.sum((gx_kept**2) / np.maximum(C_gt_diag, 1e-30)))
    gx_pte = float(1.0 - chi2_dist.cdf(gx_chi2, len(gx_kept)))
    boost_kept = np.asarray(d3["boost"])[masks_eft["gt"]]

    out = {
        "label": label,
        "area_lens_deg2": round(area_lens, 2),
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "alpha_mag_fiducial": [round(float(x), 4) for x in alpha_flux],
        "fiducial_widths_only": {
            "sigma_S8": round(sig_s8, 4),
            "sigma_Om": round(sig_om, 4),
            "sigma_S8_cs_only": round(float(cs_res["std"][1]), 4),
            "sigma_S8_2x2pt_only": round(float(t2_res["std"][1]), 4),
            "gain_3x2pt_vs_cs_pct": round(gain_pct, 1),
        },
        "schur_at_3x2_map": {
            "chi2_cs": round(chi2_cs, 1),
            "n_cs": n_cs,
            "chi2_2x2pt": round(chi2_2x2, 1),
            "n_2x2pt": n_gt + n_w,
            "chi2_gt": round(chi2_gt, 1),
            "n_gt": n_gt,
            "chi2_w": round(chi2_w, 1),
            "n_w": n_w,
            "chi2_2x2pt_given_cs": round(chi2_2x2_given_cs, 1),
        },
        "w_only_fit": {
            "chi2_map": round(w_res["chi2_map"], 2),
            "dof_eff": round(w_res["dof_eff"], 1),
            "reduced_chi2": round(w_res["chi2_map"] / w_res["dof_eff"], 3),
            "pte": round(w_res["pte_analytic"], 4),
        },
        "P1": {
            "chi2_map": round(fid_res["chi2_map"], 2),
            "n_data": int(fid_res["n_data"]),
            "n_eff_params": round(fid_res["n_eff_params"], 2),
            "dof_eff": round(fid_res["dof_eff"], 2),
            "reduced_chi2": round(fid_res["chi2_map"] / fid_res["dof_eff"], 3),
            "pte_analytic": round(fid_res["pte_analytic"], 4),
            "pte_mock_decider": round(pte_mock, 4),
            "rhat_max": round(float(fid_res["rhat_max"]), 4),
            "gn_trace": fid_res["gn_trace"],
            "status": "PASS"
            if (
                fid_res["pte_analytic"] >= 0.01
                and w_res["chi2_map"] / w_res["dof_eff"] < 1.5
            )
            else "FAIL",
        },
        "P2": {
            "cs_vs_2x2pt_sigma": round(cs_2x2_sig, 2),
            "cs_vs_2x2pt_pte": round(cs_2x2_pte, 4),
            "tests": p2_tests,
            "status": "PASS"
            if all(v["pass"] for v in p2_tests.values()) and cs_2x2_sig < 3.0
            else "FAIL",
        },
        "P3": {
            "flagged_gt3sigma": p3_flags,
            "status": "PASS" if len(p3_flags) == 0 else "FAIL",
        },
        "P4": p4_results,
        "magnification_sensitivity": mag_sensitivity,
        "D7": {
            "delta_S8_small_minus_large": round(d7_dS8, 4),
            "tension_sigma": round(d7_sig, 3),
            "pte": round(d7_pte, 4),
            "status": "PASS" if d7_sig < 3.0 else "FAIL",
        },
        "nulls": {
            "gamma_x_chi2": round(gx_chi2, 2),
            "gamma_x_dof": int(len(gx_kept)),
            "gamma_x_pte": round(gx_pte, 4),
            "boost_median_kept": round(float(np.median(boost_kept)), 4),
            "boost_max_abs_minus_1": round(float(np.max(np.abs(boost_kept - 1.0))), 4),
        },
    }
    return out, eng, dv_b, masks_eft, ref_om, ref_s8


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--part", choices=["3b_mlp", "5b_mlp", "joint", "all"], default="all"
    )
    args = ap.parse_args()
    part = args.part

    t0 = time.time()
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261213)

    # Load River 3 Wave 2 flux-perturbed alpha_mag
    alpha_cal = json.loads(
        (HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text()
    )
    alpha_flux = [
        float(b["alpha_mag_flux"])
        for b in alpha_cal["scheme_5bin"]["full_dk0p01"]["bins"]
    ]
    alpha_frozen = [
        float(b["alpha_mag_flux"])
        for b in alpha_cal["scheme_5bin"]["mag_cut_only_frozen_pz"]["bins"]
    ]
    alpha_poisson = [
        float(b["alpha_mag_flux"])
        for b in alpha_cal["scheme_5bin"]["full_dk0p01_poisson_e"]["bins"]
    ]

    eng_fr_default = ThreeByTwoEngine.create("frostz", cfg)
    alpha_bpz_w3 = list(eng_fr_default.lens_meta["alpha_mag"])
    alpha_variants = {
        "alpha_frozen_pz": alpha_frozen,
        "alpha_poisson_e": alpha_poisson,
        "alpha_bpz_wave3": alpha_bpz_w3,
    }
    log(f"Loaded River 3 Wave 2 alpha_flux = {[round(x, 4) for x in alpha_flux]}", t0)

    # Load Wave 4 measurement metadata
    w4_meta = json.loads((DATA_DIR / "wave4_wsys_measurement_meta.json").read_text())
    area_3b = float(w4_meta["area_clean_3b_deg2"])
    area_5b = float(w4_meta["area_clean_5b_deg2"])
    nbar_3b = w4_meta["n_bar_arcmin2_3b"]
    nbar_5b = w4_meta["n_bar_arcmin2_5b"]

    w_comparison = {}
    if part in ("3b_mlp", "all"):
        log(
            "=== Scoring w(theta)-only closure across all 6 w_sys & footprint variants ===",
            t0,
        )
        d3b = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz")
        d5b = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz")

        eng_3b = ThreeByTwoEngine.create("frostz", cfg)
        eng_3b.lens_meta["alpha_mag"] = list(alpha_flux)
        masks_eft = build_scale_cut_mask(
            eng_3b.theta_arcmin, eng_3b.lens_meta["z_means"], cfg, "eft_1loop"
        )
        m_w_only = {
            k: (v.copy() if k == "w" else np.zeros_like(v))
            for k, v in masks_eft.items()
        }
        fid = cfg["fiducial_cosmology"]
        b1_fid = np.asarray(eng_3b.lens_meta["b1_fid"], dtype=np.float64)
        area_cs = float(cfg["survey"]["area_tomo_deg2"])

        C_3b = compute_physical_covariance(
            eng_3b,
            fid["omega_m"],
            fid["S_8"],
            b1_fid,
            area_cs_deg2=area_cs,
            area_lens_deg2=area_3b,
            area_overlap_deg2=min(area_cs, area_3b),
            n_lens_arcmin2_override=nbar_3b,
        )["cov_total"]
        C_5b = compute_physical_covariance(
            eng_3b,
            fid["omega_m"],
            fid["S_8"],
            b1_fid,
            area_cs_deg2=area_cs,
            area_lens_deg2=area_5b,
            area_overlap_deg2=min(area_cs, area_5b),
            n_lens_arcmin2_override=nbar_5b,
        )["cov_total"]

        for vname, d_npz, w_key, C_use, area_use in [
            ("3b_r_ridge_w3", d3b, "w_r_ridge", C_3b, area_3b),
            ("3b_mb_ridge", d3b, "w_mb_ridge", C_3b, area_3b),
            ("3b_mb_poly2_cv", d3b, "w_mb_poly2_cv", C_3b, area_3b),
            ("3b_mb_mlp_cv", d3b, "w_mb_mlp_cv", C_3b, area_3b),
            ("5b_mb_ridge", d5b, "w_mb_ridge", C_5b, area_5b),
            ("5b_mb_mlp_cv", d5b, "w_mb_mlp_cv", C_5b, area_5b),
        ]:
            dv_tmp = {
                "xi_p": np.asarray(d_npz["xi_p"], dtype=np.float64),
                "xi_m": np.asarray(d_npz["xi_m"], dtype=np.float64),
                "gt": np.asarray(d_npz["gt"], dtype=np.float64),
                "w": np.asarray(d_npz[w_key], dtype=np.float64),
            }
            w_fit = run_converged_blinded_fit(
                eng_3b,
                dv_tmp,
                m_w_only,
                C_use,
                cfg,
                rng,
                variant="fiducial",
                max_gn=3,
                n_steps=4000,
            )
            red = float(w_fit["chi2_map"] / w_fit["dof_eff"])
            w_comparison[vname] = {
                "area_deg2": round(area_use, 1),
                "chi2_map": round(float(w_fit["chi2_map"]), 2),
                "dof_eff": round(float(w_fit["dof_eff"]), 1),
                "reduced_chi2": round(red, 3),
                "pte": round(float(w_fit["pte_analytic"]), 4),
                "w_100arcmin": [round(float(dv_tmp["w"][k, -3]), 5) for k in range(5)],
            }
            log(
                f"  [w-only {vname:15s}] chi2={w_fit['chi2_map']:6.2f}/{w_fit['dof_eff']:4.1f} (red={red:.3f}, p={w_fit['pte_analytic']:.4f})",
                t0,
            )

    if part == "3b_mlp":
        log(
            "=== Running full blinded 3x2pt + alpha_flux validation on 3b_mlp_cv ===",
            t0,
        )
        res_3b_mlp, _, _, _, _, _ = run_full_frostz_suite(
            "3b_mlp",
            DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz",
            DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.stamp.json",
            area_3b,
            nbar_3b,
            alpha_flux,
            alpha_variants,
            cfg,
            rng,
        )
        log(
            f"  [3b_mlp] P1={res_3b_mlp['P1']['chi2_map']}/{res_3b_mlp['P1']['dof_eff']} (red={res_3b_mlp['P1']['reduced_chi2']}, p={res_3b_mlp['P1']['pte_analytic']}), "
            f"w-only={res_3b_mlp['w_only_fit']['reduced_chi2']}, sig_S8={res_3b_mlp['fiducial_widths_only']['sigma_S8']}, sig_Om={res_3b_mlp['fiducial_widths_only']['sigma_Om']}",
            t0,
        )
        (DATA_DIR / "wave4_part_3b_mlp.json").write_text(
            json.dumps(
                {
                    "w_theta_closure_comparison": w_comparison,
                    "frostz_3b_mlp": res_3b_mlp,
                },
                indent=2,
            )
        )
        log("Saved wave4_part_3b_mlp.json!", t0)
        return

    if part == "5b_mlp":
        log(
            "=== Running full blinded 3x2pt + alpha_flux validation on 5b_mlp_cv ===",
            t0,
        )
        res_5b_mlp, _, _, _, _, _ = run_full_frostz_suite(
            "5b_mlp",
            DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz",
            DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json",
            area_5b,
            nbar_5b,
            alpha_flux,
            alpha_variants,
            cfg,
            rng,
        )
        log(
            f"  [5b_mlp] P1={res_5b_mlp['P1']['chi2_map']}/{res_5b_mlp['P1']['dof_eff']} (red={res_5b_mlp['P1']['reduced_chi2']}, p={res_5b_mlp['P1']['pte_analytic']}), "
            f"w-only={res_5b_mlp['w_only_fit']['reduced_chi2']}, sig_S8={res_5b_mlp['fiducial_widths_only']['sigma_S8']}, sig_Om={res_5b_mlp['fiducial_widths_only']['sigma_Om']}",
            t0,
        )
        (DATA_DIR / "wave4_part_5b_mlp.json").write_text(
            json.dumps({"frostz_5b_mlp": res_5b_mlp}, indent=2)
        )
        log("Saved wave4_part_5b_mlp.json!", t0)
        return

    if part == "joint":
        log(
            "=== Running joint multi-tracer LSx + frostz (5b_mlp primary) 3x2pt analysis ===",
            t0,
        )
        lsx_stamp = json.loads(
            (DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text()
        )
        require_blind_stamp(lsx_stamp)
        lsx_d = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
        dv_lsx = {
            k: np.asarray(lsx_d[k], dtype=np.float64)
            for k in ("xi_p", "xi_m", "gt", "w")
        }
        eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
        masks_lsx = build_scale_cut_mask(
            eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop"
        )
        C_lsx = np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"]
        lsx_fit = run_converged_blinded_fit(
            eng_lsx,
            dv_lsx,
            masks_lsx,
            C_lsx,
            cfg,
            rng,
            variant="fiducial",
            n_steps=8000,
        )
        om_lsx, s8_lsx = float(lsx_fit["mean"][0]), float(lsx_fit["mean"][1])
        sig_om_lsx, sig_s8_lsx = float(lsx_fit["std"][0]), float(lsx_fit["std"][1])

        # Run joint with 5b_mlp (cleanest w-only 2.093) AND also check 3b_mlp consistency
        fid = cfg["fiducial_cosmology"]
        area_cs = float(cfg["survey"]["area_tomo_deg2"])
        eng_fr_pri = ThreeByTwoEngine.create("frostz", cfg)
        eng_fr_pri.lens_meta["alpha_mag"] = list(alpha_flux)
        masks_fr_pri = build_scale_cut_mask(
            eng_fr_pri.theta_arcmin, eng_fr_pri.lens_meta["z_means"], cfg, "eft_1loop"
        )
        fr_stamp = json.loads(
            (DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json").read_text()
        )
        require_blind_stamp(fr_stamp)
        d_fr = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz")
        dv_fr_pri = {
            k: np.asarray(d_fr[k], dtype=np.float64)
            for k in ("xi_p", "xi_m", "gt", "w")
        }

        # Quick fiducial frostz fit for relative shift comparison
        C_fr5 = compute_physical_covariance(
            eng_fr_pri,
            fid["omega_m"],
            fid["S_8"],
            np.asarray(eng_fr_pri.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs,
            area_lens_deg2=area_5b,
            area_overlap_deg2=min(area_cs, area_5b),
            n_lens_arcmin2_override=nbar_5b,
        )["cov_total"]
        fr_fit = run_converged_blinded_fit(
            eng_fr_pri,
            dv_fr_pri,
            masks_fr_pri,
            C_fr5,
            cfg,
            rng,
            variant="fiducial",
            n_steps=8000,
        )
        om_fr_pri, s8_fr_pri = float(fr_fit["mean"][0]), float(fr_fit["mean"][1])
        sig_om_fr_pri, sig_s8_fr_pri = float(fr_fit["std"][0]), float(fr_fit["std"][1])

        C_joint = compute_joint_14tracer_covariance(
            eng_lsx,
            eng_fr_pri,
            fid["omega_m"],
            fid["S_8"],
            np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
            np.asarray(eng_fr_pri.lens_meta["b1_fid"], dtype=np.float64),
            area_cs=area_cs,
            area_lsx=area_cs,
            area_fr=area_5b,
            n_fr_arcmin2=nbar_5b,
            include_ssc=True,
            include_cng=True,
        )["cov_total"]
        joint_res = run_joint_lsx_frostz_blinded(
            eng_lsx,
            eng_fr_pri,
            dv_lsx,
            dv_fr_pri,
            masks_lsx,
            masks_fr_pri,
            C_joint,
            cfg,
            rng,
            s8_lsx,
            om_lsx,
            sig_s8_lsx,
            sig_om_lsx,
            lsx_stamp["BLIND_ID"],
        )
        joint_res["primary_frostz_variant"] = "5b_mlp"
        joint_res["lsx_vs_frostz_dS8"] = round(s8_fr_pri - s8_lsx, 4)
        joint_res["lsx_vs_frostz_dOm"] = round(om_fr_pri - om_lsx, 4)
        joint_res["lsx_vs_frostz_sigma_S8_ratio"] = round(sig_s8_fr_pri / sig_s8_lsx, 3)
        joint_res["lsx_vs_frostz_sigma_Om_ratio"] = round(sig_om_fr_pri / sig_om_lsx, 3)
        log(
            f"  [Joint LSx+frostz (5b_mlp)] chi2={joint_res['chi2_map']}/{joint_res['dof_eff']} "
            f"(red={joint_res['reduced_chi2']}, p={joint_res['pte_analytic']}) | "
            f"sig_S8={joint_res['sigma_S8_joint']} ({joint_res['gain_S8_vs_lsx_pct']:+.1f}% vs LSx), "
            f"sig_Om={joint_res['sigma_Om_joint']} ({joint_res['gain_Om_vs_lsx_pct']:+.1f}% vs LSx)",
            t0,
        )
        out_j = {
            "blind_id": lsx_stamp["BLIND_ID"],
            "blind_sha256": lsx_stamp["BLIND_SHA256"],
            "primary_frostz_variant": "5b_mlp",
            "lsx_reference_widths": {
                "sigma_S8": round(sig_s8_lsx, 4),
                "sigma_Om": round(sig_om_lsx, 4),
                "chi2_map": round(lsx_fit["chi2_map"], 2),
                "dof_eff": round(lsx_fit["dof_eff"], 1),
                "pte": round(lsx_fit["pte_analytic"], 4),
            },
            "joint_lsx_frostz": joint_res,
        }
        (DATA_DIR / "wave4_part_joint.json").write_text(json.dumps(out_j, indent=2))
        log("Saved wave4_part_joint.json!", t0)
        return

    # 2. Full 24-gate blinded 3x2pt validation with alpha_flux on:
    #    (a) 4,924 deg^2 phot_full with mb_mlp_cv (primary full-area)
    #    (b) 3,907 deg^2 uniform 5-band ugriz with mb_mlp_cv (uniform-footprint comparison)
    log(
        "=== Running full blinded 3x2pt + alpha_flux validation on 3b_mlp_cv and 5b_mlp_cv ===",
        t0,
    )
    res_3b_mlp, eng_fr_3b, dv_fr_3b, masks_fr_3b, om_fr_3b, s8_fr_3b = (
        run_full_frostz_suite(
            "3b_mlp",
            DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.npz",
            DATA_DIR / "unions_3x2pt_frostz_w4_3b_mlp_blinded.stamp.json",
            area_3b,
            nbar_3b,
            alpha_flux,
            alpha_variants,
            cfg,
            rng,
        )
    )
    log(
        f"  [3b_mlp] P1={res_3b_mlp['P1']['chi2_map']}/{res_3b_mlp['P1']['dof_eff']} (red={res_3b_mlp['P1']['reduced_chi2']}, p={res_3b_mlp['P1']['pte_analytic']}), "
        f"w-only={res_3b_mlp['w_only_fit']['reduced_chi2']}, sig_S8={res_3b_mlp['fiducial_widths_only']['sigma_S8']}, sig_Om={res_3b_mlp['fiducial_widths_only']['sigma_Om']}",
        t0,
    )

    res_5b_mlp, eng_fr_5b, dv_fr_5b, masks_fr_5b, om_fr_5b, s8_fr_5b = (
        run_full_frostz_suite(
            "5b_mlp",
            DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz",
            DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json",
            area_5b,
            nbar_5b,
            alpha_flux,
            alpha_variants,
            cfg,
            rng,
        )
    )
    log(
        f"  [5b_mlp] P1={res_5b_mlp['P1']['chi2_map']}/{res_5b_mlp['P1']['dof_eff']} (red={res_5b_mlp['P1']['reduced_chi2']}, p={res_5b_mlp['P1']['pte_analytic']}), "
        f"w-only={res_5b_mlp['w_only_fit']['reduced_chi2']}, sig_S8={res_5b_mlp['fiducial_widths_only']['sigma_S8']}, sig_Om={res_5b_mlp['fiducial_widths_only']['sigma_Om']}",
        t0,
    )

    # 3. Re-run LSx fiducial reference in-memory to get exact blinded consistency & joint multi-tracer LSx + frostz
    log("=== Running joint multi-tracer LSx + frostz 3x2pt analysis ===", t0)
    lsx_stamp = json.loads(
        (DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text()
    )
    require_blind_stamp(lsx_stamp)
    lsx_d = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_lsx = {
        k: np.asarray(lsx_d[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")
    }
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    masks_lsx = build_scale_cut_mask(
        eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop"
    )
    C_lsx = np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"]
    lsx_fit = run_converged_blinded_fit(
        eng_lsx, dv_lsx, masks_lsx, C_lsx, cfg, rng, variant="fiducial", n_steps=8000
    )
    om_lsx, s8_lsx = float(lsx_fit["mean"][0]), float(lsx_fit["mean"][1])
    sig_om_lsx, sig_s8_lsx = float(lsx_fit["std"][0]), float(lsx_fit["std"][1])

    # Choose best closed frostz dataset (prefer 3b_mlp if w-only red < 1.5, else 5b_mlp if cleaner)
    if (
        res_3b_mlp["w_only_fit"]["reduced_chi2"] <= 1.5
        or res_3b_mlp["w_only_fit"]["reduced_chi2"]
        <= res_5b_mlp["w_only_fit"]["reduced_chi2"]
    ):
        primary_label = "3b_mlp"
        eng_fr_pri, dv_fr_pri, masks_fr_pri = eng_fr_3b, dv_fr_3b, masks_fr_3b
        area_fr_pri, nbar_fr_pri = area_3b, nbar_3b
        om_fr_pri, s8_fr_pri = om_fr_3b, s8_fr_3b
        sig_s8_fr_pri = res_3b_mlp["fiducial_widths_only"]["sigma_S8"]
        sig_om_fr_pri = res_3b_mlp["fiducial_widths_only"]["sigma_Om"]
    else:
        primary_label = "5b_mlp"
        eng_fr_pri, dv_fr_pri, masks_fr_pri = eng_fr_5b, dv_fr_5b, masks_fr_5b
        area_fr_pri, nbar_fr_pri = area_5b, nbar_5b
        om_fr_pri, s8_fr_pri = om_fr_5b, s8_fr_5b
        sig_s8_fr_pri = res_5b_mlp["fiducial_widths_only"]["sigma_S8"]
        sig_om_fr_pri = res_5b_mlp["fiducial_widths_only"]["sigma_Om"]

    C_joint = compute_joint_14tracer_covariance(
        eng_lsx,
        eng_fr_pri,
        fid["omega_m"],
        fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr_pri.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs,
        area_lsx=area_cs,
        area_fr=area_fr_pri,
        n_fr_arcmin2=nbar_fr_pri,
        include_ssc=True,
        include_cng=True,
    )["cov_total"]

    joint_res = run_joint_lsx_frostz_blinded(
        eng_lsx,
        eng_fr_pri,
        dv_lsx,
        dv_fr_pri,
        masks_lsx,
        masks_fr_pri,
        C_joint,
        cfg,
        rng,
        s8_lsx,
        om_lsx,
        sig_s8_lsx,
        sig_om_lsx,
        lsx_stamp["BLIND_ID"],
    )
    joint_res["primary_frostz_variant"] = primary_label
    joint_res["lsx_vs_frostz_dS8"] = round(s8_fr_pri - s8_lsx, 4)
    joint_res["lsx_vs_frostz_dOm"] = round(om_fr_pri - om_lsx, 4)
    joint_res["lsx_vs_frostz_sigma_S8_ratio"] = round(sig_s8_fr_pri / sig_s8_lsx, 3)
    joint_res["lsx_vs_frostz_sigma_Om_ratio"] = round(sig_om_fr_pri / sig_om_lsx, 3)
    log(
        f"  [Joint LSx+frostz ({primary_label})] chi2={joint_res['chi2_map']}/{joint_res['dof_eff']} "
        f"(red={joint_res['reduced_chi2']}, p={joint_res['pte_analytic']}) | "
        f"sig_S8={joint_res['sigma_S8_joint']} ({joint_res['gain_S8_vs_lsx_pct']:+.1f}% vs LSx), "
        f"sig_Om={joint_res['sigma_Om_joint']} ({joint_res['gain_Om_vs_lsx_pct']:+.1f}% vs LSx)",
        t0,
    )

    out_all = {
        "blind_id": lsx_stamp["BLIND_ID"],
        "blind_sha256": lsx_stamp["BLIND_SHA256"],
        "primary_frostz_variant": primary_label,
        "w_theta_closure_comparison": w_comparison,
        "frostz_3b_mlp": res_3b_mlp,
        "frostz_5b_mlp": res_5b_mlp,
        "lsx_reference_widths": {
            "sigma_S8": round(sig_s8_lsx, 4),
            "sigma_Om": round(sig_om_lsx, 4),
            "chi2_map": round(lsx_fit["chi2_map"], 2),
            "dof_eff": round(lsx_fit["dof_eff"], 1),
            "pte": round(lsx_fit["pte_analytic"], 4),
        },
        "joint_lsx_frostz": joint_res,
        "wall_time_s": round(time.time() - t0, 2),
    }
    (DATA_DIR / "wave4_stage_p_results.json").write_text(json.dumps(out_all, indent=2))
    log("Saved wave4_stage_p_results.json!", t0)


if __name__ == "__main__":
    main()
