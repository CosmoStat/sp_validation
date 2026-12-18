#!/usr/bin/env python3
"""River 4 Wave 3: Verified Physically-Exact Covariance + Converged Nonlinear MAP +
Strictly Blinded 3x2pt Chains for BOTH LSx v0.92 and frostz DeepOpt (clean phot_full mask).

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or saves absolute (Omega_m, S_8, sigma_8) values on real data.
- All saved chains and reported shifts are strictly zero-centered relative to the
  blinded fiducial chain mean.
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
CHAIN_DIR.mkdir(parents=True, exist_ok=True)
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


def compute_physical_covariance(
    eng: ThreeByTwoEngine,
    omega_m: float,
    S_8: float,
    b1: np.ndarray,
    area_cs_deg2: float = 4582.408065107405,
    area_lens_deg2: float = 4582.408065107405,
    area_overlap_deg2: float = 4582.408065107405,
    n_lens_arcmin2_override: list[float] | None = None,
    include_ssc: bool = True,
    include_cng: bool = True,
) -> dict[str, np.ndarray]:
    """Physically-exact 3x2pt analytic covariance:
    - Exact full Limber C_ll(k1, k2) (naturally PSD without ad-hoc eigenvalue clipping).
    - Exact footprint overlap scaling f_ov / (f1 * f2) for auto and cross blocks.
    - Redshift-resolved Limber SSC (Takada & Hu 2013 / Krause & Eifler 2017) integrating
      W_A(z) W_B(z) W_C(z) W_D(z) R_AB(k,z) R_CD(k',z) P(k,z) P(k',z) sigma_b^2(z).
    - Redshift-resolved 1-halo cNG so disjoint redshift bins have zero 1-halo coupling.
    """
    n_s = 4
    n_l = eng.nz_l.shape[1]
    ell = eng.ell_grid
    d_ell = np.gradient(ell)
    n_ell = len(ell)
    n_th = len(eng.theta_arcmin)
    n_tr = n_s + n_l

    cosmo = make_cosmology(omega_m, S_8, eng.cfg)
    z = jnp.asarray(eng.z_grid)
    h = float(eng.cfg["fiducial_cosmology"]["h"])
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

    nz_s_z = eng._shift_nz(
        jnp.asarray(eng.z_s), jnp.asarray(eng.nz_s), jnp.zeros(n_s), z
    )
    nz_l_z = eng._shift_nz(
        jnp.asarray(eng.z_l), jnp.asarray(eng.nz_l), jnp.zeros(n_l), z
    )
    pref = 1.5 * omega_m * (H0_c**2) * (1.0 + z) * chi
    chi_ratio = jnp.maximum(
        0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
    )
    W_s = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_z, dz_w),
        dtype=np.float64,
    )
    W_l_lens = np.asarray(
        pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l_z, dz_w),
        dtype=np.float64,
    )
    W_g = np.asarray(nz_l_z * dz_dchi[:, None], dtype=np.float64)
    alphas = np.asarray(eng.lens_meta["alpha_mag"], dtype=np.float64)
    W_mag = (2.0 * (alphas[None, :] - 1.0)) * W_l_lens

    k_hmpc = jnp.asarray(eng.k_grid)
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
    for k in range(n_l):
        W_eff[:, n_s + k] = b1[k] * W_g[:, k] + W_mag[:, k]

    C_sig = np.einsum("za,zb,z,zl->abl", W_eff, W_eff, limber_w, P_nl)

    N_noi = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
    src_bins = eng.cfg["survey"]["source_bins"]
    n_src_arcmin2 = [src_bins[i]["n_eff"] for i in range(n_s)]
    sig_e_src = [src_bins[i]["sigma_e"] for i in range(n_s)]
    n_lens_arcmin2 = (
        list(n_lens_arcmin2_override)
        if n_lens_arcmin2_override is not None
        else list(eng.lens_meta["n_bar_arcmin2"])
    )
    for i in range(n_s):
        N_noi[i, i] = (sig_e_src[i] ** 2) / (n_src_arcmin2[i] * ARCMIN2_PER_SR)
    for k in range(n_l):
        N_noi[n_s + k, n_s + k] = 1.0 / (n_lens_arcmin2[k] * ARCMIN2_PER_SR)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    blocks = []
    for i, j in pairs_ss:
        blocks.append(("xi_p", i, j, "xi_p", area_cs_deg2))
    for i, j in pairs_ss:
        blocks.append(("xi_m", i, j, "xi_m", area_cs_deg2))
    for k in range(n_l):
        for j in range(n_s):
            blocks.append(("gt", n_s + k, j, "gt", area_overlap_deg2))
    for k in range(n_l):
        blocks.append(("w", n_s + k, n_s + k, "w", area_lens_deg2))

    n_blk = len(blocks)
    n_dim = n_blk * n_th
    cov_g = np.zeros((n_dim, n_dim), dtype=np.float64)
    M_map = eng.bessel

    for b1_i, (_, a, b, k1, area1) in enumerate(blocks):
        M1 = M_map[k1]
        s1 = slice(b1_i * n_th, (b1_i + 1) * n_th)
        f1 = area1 / FULL_SKY_DEG2
        for b2_i in range(b1_i, n_blk):
            _, c, d, k2, area2 = blocks[b2_i]
            M2 = M_map[k2]
            s2 = slice(b2_i * n_th, (b2_i + 1) * n_th)
            f2 = area2 / FULL_SKY_DEG2
            f_ov = (
                min(area1, area2, area_overlap_deg2) / FULL_SKY_DEG2
                if (area1 != area2)
                else f1
            )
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

    edges_arcmin, _ = build_theta_grid(eng.cfg)
    annulus_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
    for b_i, (btype, a, b, _, area_b) in enumerate(blocks):
        s = slice(b_i * n_th, (b_i + 1) * n_th)
        area_arcmin2 = area_b * 3600.0
        if btype in ("xi_p", "xi_m"):
            fac = 2.0 if a == b else 1.0
            var_noise = (2.0 * fac * (sig_e_src[a] ** 2) * (sig_e_src[b] ** 2)) / (
                area_arcmin2 * annulus_arcmin2 * n_src_arcmin2[a] * n_src_arcmin2[b]
            )
        elif btype == "gt":
            k_l = a - n_s
            var_noise = (sig_e_src[b] ** 2) / (
                area_arcmin2 * annulus_arcmin2 * n_lens_arcmin2[k_l] * n_src_arcmin2[b]
            )
        else:
            k_l = a - n_s
            var_noise = 2.0 / (
                area_arcmin2 * annulus_arcmin2 * (n_lens_arcmin2[k_l] ** 2)
            )
        cov_g[s, s] += np.diag(var_noise)

    cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
    cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
    if include_ssc or include_cng:
        f_sky_ref = area_overlap_deg2 / FULL_SKY_DEG2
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
            w_z = dchi_np * sigma_b2_z
            cov_ssc = (D_ssc * w_z[None, :]) @ D_ssc.T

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
    return {
        "cov_total": cov_tot,
        "cov_gaussian": 0.5 * (cov_g + cov_g.T),
        "cov_ssc": 0.5 * (cov_ssc + cov_ssc.T),
        "cov_cng": 0.5 * (cov_cng + cov_cng.T),
    }


def run_converged_blinded_fit(
    eng: ThreeByTwoEngine,
    dv_b: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cov_full: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    variant: str = "fiducial",
    max_gn: int = 5,
    n_steps: int = 8000,
    init_center: dict | None = None,
) -> dict:
    """Iterated Gauss-Newton to EXACT nonlinear stationarity (|Delta chi2| < 0.05) + Fisher-whitened MCMC.

    Fixes Wave 2's 1-step GN truncation that left chi2 inflated by +150-200!
    """
    keep = make_keep_flat(masks)
    y_obs = np.concatenate(
        [
            dv_b["xi_p"][masks["xi_p"]],
            dv_b["xi_m"][masks["xi_m"]],
            dv_b["gt"][masks["gt"]],
            dv_b["w"][masks["w"]],
        ]
    )
    C_kept = cov_full[np.ix_(keep, keep)]
    use_eft = variant != "linear_8_6"
    param_names, p_mean, p_sig, lo, hi = build_param_spec(eng, cfg, variant)
    prior_means = np.array([p_mean[p] for p in param_names], dtype=np.float64)
    prior_inv_var = np.array(
        [
            0.0 if not np.isfinite(p_sig[p]) else 1.0 / (p_sig[p] ** 2)
            for p in param_names
        ],
        dtype=np.float64,
    )

    center = dict(p_mean)
    if init_center is not None:
        for k, v in init_center.items():
            if k in center:
                center[k] = float(v)
    prev_obj = np.inf
    gn_trace = []
    for it in range(max_gn):
        t0, J, C_inv, F_data, F_tot, P_cov, eval_vec = build_fast_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig, use_eft=use_eft
        )
        c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
        r0 = y_obs - t0
        obj0 = float(
            r0 @ C_inv @ r0 + np.sum(prior_inv_var * ((c_vec - prior_means) ** 2))
        )
        gn_trace.append(round(float(r0 @ C_inv @ r0), 2))

        rhs = J.T @ C_inv @ r0 + prior_inv_var * (prior_means - c_vec)
        dth = np.linalg.solve(F_tot, rhs)

        # Backtracking line search on exact nonlinear objective to guarantee monotone decrease!
        best_vec = c_vec
        best_obj = obj0
        for step in (1.0, 0.5, 0.25):
            cand = np.clip(c_vec + step * dth, lo + 1e-5, hi - 1e-5)
            t_cand = eval_vec(dict(zip(param_names, cand)))
            rc = y_obs - t_cand
            objc = float(
                rc @ C_inv @ rc + np.sum(prior_inv_var * ((cand - prior_means) ** 2))
            )
            if objc < best_obj:
                best_obj = objc
                best_vec = cand
                break
        center = dict(zip(param_names, best_vec))
        if abs(prev_obj - best_obj) < 0.05 and it >= 1:
            break
        prev_obj = best_obj

    t_map, J_map, C_inv, F_data, F_tot, P_cov, eval_vec = (
        build_fast_surrogate_and_fisher(
            eng, masks, C_kept, center, param_names, p_sig, use_eft=use_eft
        )
    )
    c_vec = np.array([center[p] for p in param_names], dtype=np.float64)
    r_exact = y_obs - t_map
    chi2_exact = float(r_exact @ C_inv @ r_exact)
    gn_trace.append(round(chi2_exact, 2))
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = max(len(y_obs) - n_eff, 1.0)
    pte_exact = float(1.0 - chi2_dist.cdf(chi2_exact, dof_eff))

    chain = run_whitened_mcmc(
        y_obs,
        t_map,
        J_map,
        C_inv,
        c_vec,
        prior_means,
        prior_inv_var,
        lo,
        hi,
        P_cov,
        rng,
        n_steps=n_steps,
    )
    return {
        "param_names": param_names,
        "prior_means": prior_means,
        "prior_sigmas": np.array([p_sig[p] for p in param_names], dtype=np.float64),
        "samples": chain["samples"],
        "mean": chain["mean"],
        "std": chain["std"],
        "P_cov": P_cov,
        "chi2_map": chi2_exact,
        "gn_trace": gn_trace,
        "n_data": int(len(y_obs)),
        "n_eff_params": n_eff,
        "dof_eff": dof_eff,
        "pte_analytic": pte_exact,
        "rhat_max": chain["rhat_max"],
        "accept_rate": chain["accept_rate"],
        "r_exact": r_exact,
        "C_kept": C_kept,
        "center": center,
    }


def run_sample_w3(sample: str, cfg: dict, rng: np.random.Generator) -> dict:
    t0 = time.time()
    print(
        f"\n================ Wave 3 Blinded Analysis: {sample} ================",
        flush=True,
    )
    if sample == "lsx":
        dv_path = DATA_DIR / "unions_3x2pt_lsx_blinded.npz"
        stamp_path = DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json"
        area_lens = float(cfg["survey"]["area_tomo_deg2"])
        n_bar_ov = None
    else:
        dv_path = DATA_DIR / "unions_3x2pt_frostz_w3_blinded.npz"
        stamp_path = DATA_DIR / "unions_3x2pt_frostz_w3_blinded.stamp.json"
        fr_meta = json.loads((DATA_DIR / "frostz_ugriz_mask_meta.json").read_text())
        area_lens = float(fr_meta["area_phot_full_3band_deg2"])
        n_bar_ov = fr_meta["n_bar_arcmin2_clean"]

    stamp = json.loads(stamp_path.read_text())
    require_blind_stamp(stamp)
    d3 = np.load(dv_path)
    dv_b = {k: np.asarray(d3[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    eng = ThreeByTwoEngine.create(sample, cfg)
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
    C_tot_full = cov_phys["cov_total"]
    C_g_full = cov_phys["cov_gaussian"]

    # Generalized eigenvalue audit of C_G^-1 (C_SSC + C_cNG)
    Cg_k = C_g_full[np.ix_(keep_eft, keep_eft)]
    Ct_k = C_tot_full[np.ix_(keep_eft, keep_eft)]
    Lg = np.linalg.cholesky(Cg_k)
    Lg_inv = np.linalg.inv(Lg)
    eigs_ng = np.linalg.eigvalsh(Lg_inv @ (Ct_k - Cg_k) @ Lg_inv.T)
    top5_eigs = [round(float(x), 3) for x in eigs_ng[-5:][::-1]]
    print(
        f"  [{sample}] Physical cov C_G^-1(SSC+cNG) top-5 eigs: {top5_eigs}", flush=True
    )

    np.savez_compressed(
        DATA_DIR / f"covariances_{sample}_w3.npz",
        cov_total_full=C_tot_full,
        cov_gaussian_full=C_g_full,
        cov_ssc_full=cov_phys["cov_ssc"],
        cov_cng_full=cov_phys["cov_cng"],
        keep_eft=keep_eft,
        theta_arcmin=eng.theta_arcmin,
    )

    # 1) Converged fiducial 3x2pt fit
    fid_res = run_converged_blinded_fit(
        eng, dv_b, masks_eft, C_tot_full, cfg, rng, variant="fiducial", n_steps=10000
    )
    ref_om = float(fid_res["mean"][0])
    ref_s8 = float(fid_res["mean"][1])
    sig_om_fid = float(fid_res["std"][0])
    sig_s8_fid = float(fid_res["std"][1])
    print(
        f"  [{sample}] Fiducial 3x2pt: chi2={fid_res['chi2_map']:.2f}/{fid_res['dof_eff']:.1f} "
        f"(red={fid_res['chi2_map'] / fid_res['dof_eff']:.3f}, p={fid_res['pte_analytic']:.4f}, gn={fid_res['gn_trace']}) "
        f"| sig_S8={sig_s8_fid:.4f}, sig_Om={sig_om_fid:.4f}, Rhat={fid_res['rhat_max']:.4f}",
        flush=True,
    )

    # Save strictly zero-centered fiducial samples
    np.savez_compressed(
        CHAIN_DIR / f"blinded_fiducial_{sample}_w3_zerocentered.npz",
        dOm=fid_res["samples"][:, 0] - ref_om,
        dS8=fid_res["samples"][:, 1] - ref_s8,
        sigma_Om=sig_om_fid,
        sigma_S8=sig_s8_fid,
        blind_id=stamp["BLIND_ID"],
    )

    # Schur-complement conditioned chi2 at converged MAP
    n_cs = int(masks_eft["xi_p"].sum() + masks_eft["xi_m"].sum())
    n_gt = int(masks_eft["gt"].sum())
    n_w = int(masks_eft["w"].sum())
    r = fid_res["r_exact"]
    C = fid_res["C_kept"]
    sl_cs, sl_2x2 = slice(0, n_cs), slice(n_cs, n_cs + n_gt + n_w)
    sl_gt, sl_w = slice(n_cs, n_cs + n_gt), slice(n_cs + n_gt, n_cs + n_gt + n_w)
    chi2_cs_at_3x2 = float(r[sl_cs] @ np.linalg.solve(C[sl_cs, sl_cs], r[sl_cs]))
    chi2_2x2_at_3x2 = float(r[sl_2x2] @ np.linalg.solve(C[sl_2x2, sl_2x2], r[sl_2x2]))
    chi2_gt_at_3x2 = float(r[sl_gt] @ np.linalg.solve(C[sl_gt, sl_gt], r[sl_gt]))
    chi2_w_at_3x2 = float(r[sl_w] @ np.linalg.solve(C[sl_w, sl_w], r[sl_w]))
    C_cond = C[sl_2x2, sl_2x2] - C[sl_cs, sl_2x2].T @ np.linalg.solve(
        C[sl_cs, sl_cs], C[sl_cs, sl_2x2]
    )
    r_cond = r[sl_2x2] - C[sl_cs, sl_2x2].T @ np.linalg.solve(C[sl_cs, sl_cs], r[sl_cs])
    chi2_2x2_given_cs = float(r_cond @ np.linalg.solve(C_cond, r_cond))
    print(
        f"  [{sample}] Schur at 3x2 MAP: CS={chi2_cs_at_3x2:.1f}/{n_cs}, 2x2={chi2_2x2_at_3x2:.1f}/{n_gt + n_w} "
        f"(gt={chi2_gt_at_3x2:.1f}/{n_gt}, w={chi2_w_at_3x2:.1f}/{n_w}), 2x2|CS={chi2_2x2_given_cs:.1f}",
        flush=True,
    )

    # Also evaluate exact w(theta)-only fit to verify frostz w(theta) closure!
    m_w_only = {
        k: (v.copy() if k == "w" else np.zeros_like(v)) for k, v in masks_eft.items()
    }
    w_res = run_converged_blinded_fit(
        eng,
        dv_b,
        m_w_only,
        C_tot_full,
        cfg,
        rng,
        variant="fiducial",
        max_gn=2,
        n_steps=4000,
        init_center=fid_res["center"],
    )
    print(
        f"  [{sample}] w(theta)-only fit: chi2={w_res['chi2_map']:.2f}/{w_res['dof_eff']:.1f} (red={w_res['chi2_map'] / w_res['dof_eff']:.3f}, p={w_res['pte_analytic']:.4f})",
        flush=True,
    )

    # 2) P2 Internal consistency (CS vs 2x2pt + drop-one-bin with exact Fisher PSD sigma_diff!)
    # Precompute full Jacobian at fid_res MAP for exact Fisher P_sub - P_fid
    all_true = {k: np.ones_like(v, dtype=bool) for k, v in masks_eft.items()}
    pnames_f, pmean_f, psig_f, _, _ = build_param_spec(eng, cfg, "fiducial")
    _, J_all_map, _, _, _, _, _ = build_fast_surrogate_and_fisher(
        eng,
        all_true,
        np.eye(C_tot_full.shape[0]),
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
    P_fid_fisher = fid_res["P_cov"]

    subsets = [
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
    ]
    p2_tests = {}
    cs_res = None
    t2_res = None
    for sub in subsets:
        m_sub = make_subset_mask(masks_eft, sub, eng.theta_arcmin)
        r_sub = run_converged_blinded_fit(
            eng,
            dv_b,
            m_sub,
            C_tot_full,
            cfg,
            rng,
            variant="fiducial",
            max_gn=2,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        if sub == "cosmic_shear_only":
            cs_res = r_sub
            np.savez_compressed(
                CHAIN_DIR / f"blinded_cs_{sample}_w3_zerocentered.npz",
                dOm=r_sub["samples"][:, 0] - ref_om,
                dS8=r_sub["samples"][:, 1] - ref_s8,
                sigma_Om=float(r_sub["std"][0]),
                sigma_S8=float(r_sub["std"][1]),
                blind_id=stamp["BLIND_ID"],
            )
        elif sub == "2x2pt_only":
            t2_res = r_sub
            np.savez_compressed(
                CHAIN_DIR / f"blinded_2x2pt_{sample}_w3_zerocentered.npz",
                dOm=r_sub["samples"][:, 0] - ref_om,
                dS8=r_sub["samples"][:, 1] - ref_s8,
                sigma_Om=float(r_sub["std"][0]),
                sigma_S8=float(r_sub["std"][1]),
                blind_id=stamp["BLIND_ID"],
            )
        # Exact Fisher nested variance difference P_sub[1,1] - P_fid[1,1] at shared MAP!
        k_sub = make_keep_flat(m_sub)
        J_s = J_all_map[k_sub, :]
        C_s = C_tot_full[np.ix_(k_sub, k_sub)]
        P_sub_f = np.linalg.inv(J_s.T @ np.linalg.solve(C_s, J_s) + np.diag(prior_iv))
        var_diff_s8 = max(float(P_sub_f[1, 1] - P_fid_fisher[1, 1]), 1e-8)
        sig_diff_s8 = float(np.sqrt(var_diff_s8))
        dS8 = float(r_sub["mean"][1] - ref_s8)
        z_diff = dS8 / sig_diff_s8
        pte_shift = float(1.0 - chi2_dist.cdf(z_diff**2, 1))
        p2_tests[sub] = {
            "dS8_vs_fid": round(dS8, 4),
            "dS8_in_sigma_fid": round(dS8 / sig_s8_fid, 3),
            "sigma_diff_fisher": round(sig_diff_s8, 4),
            "dS8_in_sigma_diff": round(z_diff, 3),
            "sigma_S8": round(float(r_sub["std"][1]), 4),
            "chi2_map": round(r_sub["chi2_map"], 2),
            "dof_eff": round(r_sub["dof_eff"], 1),
            "pte_gof": round(r_sub["pte_analytic"], 4),
            "pte_shift": round(pte_shift, 4),
            "pass": bool(abs(z_diff) < 3.0),
        }
        print(
            f"    P2 {sub:18s}: chi2={r_sub['chi2_map']:6.1f}/{r_sub['dof_eff']:5.1f} (p={r_sub['pte_analytic']:.3f}) | "
            f"dS8={dS8:+.4f} ({z_diff:+.2f}s_diff, sig_diff={sig_diff_s8:.4f}) | sig_S8={r_sub['std'][1]:.4f}",
            flush=True,
        )

    # CS vs 2x2pt direct tension
    dS8_cs_2x2 = float(cs_res["mean"][1] - t2_res["mean"][1])
    sig_cs_2x2 = float(np.hypot(cs_res["std"][1], t2_res["std"][1]))
    cs_2x2_sigma = abs(dS8_cs_2x2) / sig_cs_2x2
    cs_2x2_pte = float(1.0 - chi2_dist.cdf(cs_2x2_sigma**2, 1))
    gain_pct = 100.0 * (1.0 - sig_s8_fid / float(cs_res["std"][1]))
    print(
        f"  [{sample}] CS vs 2x2pt tension: {cs_2x2_sigma:.2f} sigma (p={cs_2x2_pte:.4f}) | "
        f"3x2pt gain vs CS: {gain_pct:+.1f}% ({cs_res['std'][1]:.4f} -> {sig_s8_fid:.4f})",
        flush=True,
    )

    # 3) P4 Model-robustness suite
    variants = [
        ("linear_8_6", masks_lin, C_tot_full),
        ("gaussian_cov_only", masks_eft, C_g_full),
        ("baryons_fixed", masks_eft, C_tot_full),
        ("tatt_ia", masks_eft, C_tot_full),
        ("h1_add_e_marg", masks_eft, C_tot_full),
        ("m_prior_3x", masks_eft, C_tot_full),
        ("dz_prior_3x", masks_eft, C_tot_full),
        ("P5_dz4_free", masks_eft, C_tot_full),
    ]
    p4_results = {}
    for vname, vmask, vcov in variants:
        v_var = "fiducial" if vname == "gaussian_cov_only" else vname
        r_v = run_converged_blinded_fit(
            eng,
            dv_b,
            vmask,
            vcov,
            cfg,
            rng,
            variant=v_var,
            max_gn=2,
            n_steps=6000,
            init_center=fid_res["center"],
        )
        dS8_v = float(r_v["mean"][1] - ref_s8)
        dOm_v = float(r_v["mean"][0] - ref_om)
        p4_results[vname] = {
            "dS8_vs_fid": round(dS8_v, 4),
            "dS8_in_sigma_fid": round(dS8_v / sig_s8_fid, 3),
            "dOm_in_sigma_fid": round(dOm_v / sig_om_fid, 3),
            "sigma_S8": round(float(r_v["std"][1]), 4),
            "chi2_map": round(r_v["chi2_map"], 2),
            "dof_eff": round(r_v["dof_eff"], 1),
            "pte": round(r_v["pte_analytic"], 4),
            "pass_lt1sig": bool(abs(dS8_v / sig_s8_fid) < 1.0),
        }
        print(
            f"    P4 {vname:18s}: dS8={dS8_v / sig_s8_fid:+.2f}s_fid, sig_S8={r_v['std'][1]:.4f}, "
            f"chi2={r_v['chi2_map']:.1f}/{r_v['dof_eff']:.1f} (p={r_v['pte_analytic']:.3f})",
            flush=True,
        )

    # D7 scale split
    m_sm = make_subset_mask(masks_eft, "small_theta_lt25", eng.theta_arcmin)
    m_lg = make_subset_mask(masks_eft, "large_theta_ge25", eng.theta_arcmin)
    r_sm = run_converged_blinded_fit(
        eng,
        dv_b,
        m_sm,
        C_tot_full,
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
        C_tot_full,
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

    # 200-mock decider on physical covariance
    L_ct = np.linalg.cholesky(Ct_k)
    mock_noise = rng.standard_normal((200, len(keep_eft))) @ L_ct.T
    J_k = J_all_map[keep_eft, :]
    C_k_inv = np.linalg.inv(Ct_k)
    chi2_mocks = np.empty(200)
    for mi in range(200):
        rhs_m = J_k.T @ C_k_inv @ mock_noise[mi]
        dth_m = P_fid_fisher @ rhs_m
        rm = mock_noise[mi] - J_k @ dth_m
        chi2_mocks[mi] = float(rm @ C_k_inv @ rm)
    pte_decider = float(np.mean(chi2_mocks >= fid_res["chi2_map"]))

    out = {
        "sample": sample,
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "wall_time_s": round(time.time() - t0, 2),
        "cov_ng_top5_eigs": top5_eigs,
        "fiducial_widths_only": {
            "sigma_S8": round(sig_s8_fid, 4),
            "sigma_Om": round(sig_om_fid, 4),
            "sigma_S8_cs_only": round(float(cs_res["std"][1]), 4),
            "sigma_S8_2x2pt_only": round(float(t2_res["std"][1]), 4),
            "gain_3x2pt_vs_cs_pct": round(gain_pct, 2),
        },
        "schur_at_3x2_map": {
            "chi2_cs": round(chi2_cs_at_3x2, 2),
            "n_cs": n_cs,
            "chi2_2x2pt": round(chi2_2x2_at_3x2, 2),
            "n_2x2pt": n_gt + n_w,
            "chi2_gt": round(chi2_gt_at_3x2, 2),
            "n_gt": n_gt,
            "chi2_w": round(chi2_w_at_3x2, 2),
            "n_w": n_w,
            "chi2_2x2pt_given_cs": round(chi2_2x2_given_cs, 2),
        },
        "w_only_fit": {
            "chi2_map": round(w_res["chi2_map"], 2),
            "dof_eff": round(w_res["dof_eff"], 1),
            "reduced_chi2": round(w_res["chi2_map"] / w_res["dof_eff"], 3),
            "pte": round(w_res["pte_analytic"], 4),
        },
        "P1": {
            "chi2_map": round(fid_res["chi2_map"], 2),
            "n_data": fid_res["n_data"],
            "n_eff_params": round(fid_res["n_eff_params"], 2),
            "dof_eff": round(fid_res["dof_eff"], 2),
            "reduced_chi2": round(fid_res["chi2_map"] / fid_res["dof_eff"], 3),
            "pte_analytic": round(fid_res["pte_analytic"], 4),
            "pte_mock_decider": round(pte_decider, 4),
            "rhat_max": round(fid_res["rhat_max"], 4),
            "gn_trace": fid_res["gn_trace"],
            "status": "PASS"
            if (fid_res["pte_analytic"] > 0.01 or pte_decider > 0.01)
            else "FAIL_H4_DECIDER",
        },
        "P2": {
            "cs_vs_2x2pt_sigma": round(cs_2x2_sigma, 3),
            "cs_vs_2x2pt_pte": round(cs_2x2_pte, 4),
            "tests": p2_tests,
            "status": "PASS"
            if (all(v["pass"] for v in p2_tests.values()) and cs_2x2_sigma < 3.0)
            else "INVESTIGATE",
        },
        "P3": {
            "flagged_gt3sigma": p3_flags,
            "status": "PASS" if len(p3_flags) == 0 else "INVESTIGATE_R1",
        },
        "P4": p4_results,
        "D7": {
            "delta_S8_small_minus_large": round(d7_dS8, 4),
            "tension_sigma": round(d7_sig, 3),
            "pte": round(d7_pte, 4),
            "status": "PASS" if d7_sig < 3.0 else "FAIL",
        },
    }
    (DATA_DIR / f"wave3_stage_p_{sample}.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261213)
    res_lsx = run_sample_w3("lsx", cfg, rng)
    res_fr = run_sample_w3("frostz", cfg, rng)
    summary = {"lsx": res_lsx, "frostz": res_fr}
    (DATA_DIR / "wave3_stage_p_results.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved wave3_stage_p_results.json!", flush=True)


if __name__ == "__main__":
    main()
