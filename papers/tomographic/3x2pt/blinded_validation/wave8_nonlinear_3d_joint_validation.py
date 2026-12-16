#!/usr/bin/env python3
"""River 4 Wave 8: Exact Nonlinear MCMC, 3D Covariance Calibration, 2D x 3D Cross-Covariance,
and depth_stratified_q70 Benchmark on Blinded LSx 3D P_ell(k) + UNIONS 3x2pt.

Closes all four pre-unblinding caveats from River 4 Wave 7:
  1. Replaces linearized-at-MAP MCMC surrogate with 100% exact nonlinear parallel preconditioned
     MCMC (hybrid RWMH + independent Student-t_6 MH, split-Rhat < 1.01, exact nl_dchi2 == 0).
  2. Diagnoses Wave 7's low 3D chi2/nu = 0.355 (window-mode correlation across dk = 0.005 h/Mpc
     bins narrower than k_f ~ 0.012 h/Mpc) and calibrates window-coupled 3D covariance
     (W @ C_in @ W^T + SSC on k^2-weighted dk = 0.015 h/Mpc bins and LW-regularized dk = 0.005),
     re-evaluating the k_max = 0.15 vs 0.20 h/Mpc shift.
  3. Incorporates the physical transverse (k_par = 0) 2D x 3D overlap cross-covariance block
     (exact Bessel-projected Wick + River 3 Wave 7 400-mock nonlinear scaling + overlap SSC,
     strictly PSD & Schur-complement verified) and quantifies its impact on (dS8, dOm, FoM).
  4. Benchmarks River 2 Wave 2's depth_stratified_q70 (5-bin) and opt_4bin_strat_q70 (4-bin)
     frostz lens selections alongside baseline clean_5b inside the exact-nonlinear joint suite.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` on every real-data 3x2pt file before loading.
  - Applies `apply_blind_3d_consistent` with the IDENTICAL sealed hidden blind point
    (unions-r4-3x2pt-v1) atomically in memory to 3D P_ell(k).
  - NEVER prints, logs, returns, or writes absolute real-data (Omega_m, S_8, sigma_8).
  - Every saved JSON summary and NPZ chain is strictly zero-centered (|mean| < 1e-12).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_3d_consistent, apply_blind_atomic, require_blind_stamp  # noqa: E402
from cov_3d_2d_crosscov import (  # noqa: E402
    R3W7_NBODY_NONLINEAR_BOOST,
    UNIONS_LSX_OVERLAP_DEG2,
    Calibrated3DBlock,
    assemble_joint_2d3d_covariance,
    build_2d_3d_crosscov_block,
    build_3d_calibrated_block,
    compute_joint_multitracer_covariance,
)
from exact_nonlinear_sampler import (  # noqa: E402
    build_jit_2d_exact_and_table_predictors,
    build_jit_3d_exact_and_grad_predictors,
    build_multitracer_param_spec,
    run_exact_nonlinear_mcmc,
)
from stage_v_and_cov import make_keep_flat  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant, log  # noqa: E402
from wave6_internal_consistency_matrix import _eval_engine_full, lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import (  # noqa: E402
    LSx3DForwardModel,
    _fom_s8_om,
    _make_2d_predictor,
    _tension_2d,
    load_lsx3d_blocks,
)


def _build_frostz_engine_variant(
    variant: str,
    cfg: dict,
    n_base: list[float],
    alpha_flux_5bin: list[float],
) -> tuple[ThreeByTwoEngine, dict[str, np.ndarray], dict[str, str], list[float]]:
    """Load strictly blinded frostz engine, data vector, blind stamp, and n_bar for a variant.

    Supports:
      - `clean_5b`: Wave 6 baseline (`unions_3x2pt_frostz_w6_b5b_rec_blinded.npz`, `nz_som_deep`)
      - `depth_stratified_q70`: River 2 Wave 2 5-bin depth-invariant selection
      - `opt_4bin_strat_q70`: River 2 Wave 2 4-bin depth-invariant selection
    """
    if variant == "clean_5b":
        stem = "unions_3x2pt_frostz_w6_b5b_rec_blinded"
        stamp = json.loads((DATA_DIR / f"{stem}.stamp.json").read_text())
        require_blind_stamp(stamp)
        df = np.load(DATA_DIR / f"{stem}.npz")
        dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")
        eng_fr = ThreeByTwoEngine.create("frostz", cfg)
        eng_fr.nz_l = nz_deep
        eng_fr.lens_meta["alpha_mag"] = list(alpha_flux_5bin)
        eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)
        return eng_fr, dv_fr, stamp, list(n_base)

    if variant in ("depth_stratified_q70", "opt_4bin_strat_q70"):
        # Use River 2 Wave 3 frozen re-blinded production-closure bundles
        # (full SOM-reweighted nz_som_deep + exact flux-perturbed alpha_mag_flux + DESI DR1 clustering-z)
        prod_tag = "5bin" if variant == "depth_stratified_q70" else "4bin"
        prod_stem = f"unions_3x2pt_frostz_prod_{prod_tag}_blinded"
        stamp = json.loads((DATA_DIR / f"{prod_stem}.stamp.json").read_text())
        require_blind_stamp(stamp)
        meta = json.loads((DATA_DIR / f"{prod_stem}.json").read_text())
        df = np.load(DATA_DIR / f"{prod_stem}.npz")
        dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        n_bins = int(meta["n_bins"])
        z_grid = np.asarray(df["z_l"], dtype=np.float64)
        nz_l = np.clip(np.asarray(df["nz_l"], dtype=np.float64), 0.0, None)
        for k in range(n_bins):
            nz_l[:, k] /= max(float(np.trapezoid(nz_l[:, k], z_grid)), 1e-12)
        z_means = [float(np.trapezoid(z_grid * nz_l[:, k], z_grid)) for k in range(n_bins)]
        n_bar = [float(x) for x in df["n_bar_arcmin2"]]
        dz_sigs = [float(x) for x in df["dz_sigma"]]
        alpha_mag = [float(x) for x in df["alpha_mag"]]
        b1_fid = [float(x) for x in meta["b1_fid"]]

        eng_fr = ThreeByTwoEngine.create("frostz", cfg)
        eng_fr.z_l = z_grid
        eng_fr.nz_l = nz_l
        eng_fr.lens_meta = dict(eng_fr.lens_meta)
        eng_fr.lens_meta["n_bins"] = n_bins
        eng_fr.lens_meta["z_means"] = z_means
        eng_fr.lens_meta["n_bar_arcmin2"] = n_bar
        eng_fr.lens_meta["dz_sigma"] = dz_sigs
        eng_fr.lens_meta["b1_fid"] = b1_fid
        eng_fr.lens_meta["alpha_mag"] = alpha_mag
        eng_fr.lens_meta["area_eff_deg2"] = float(meta["area_eff_deg2"])
        return eng_fr, dv_fr, stamp, n_bar

    raise ValueError(f"Unknown frostz variant: {variant}")


def _build_2d_bundle(cfg: dict, frostz_variant: str = "clean_5b") -> dict[str, Any]:
    """Load strictly blinded LSx + frostz variant 2D engines, data, masks, and multi-tracer cov."""
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_base = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    fid = cfg["fiducial_cosmology"]

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr, dv_fr, stamp_fr, n_fr = _build_frostz_engine_variant(frostz_variant, cfg, n_base, alpha_flux)
    area_fr = float(eng_fr.lens_meta.get("area_eff_deg2", area_fr))
    if stamp_lsx["BLIND_SHA256"] != stamp_fr["BLIND_SHA256"]:
        raise RuntimeError(f"Blind SHA256 mismatch between LSx and frostz ({frostz_variant})!")

    cov2d_info = compute_joint_multitracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )
    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_lsx_no_w = {**masks_lsx, "w": np.zeros_like(masks_lsx["w"], dtype=bool)}

    keep_2d = np.concatenate([
        make_keep_flat(masks_lsx_no_w),
        masks_fr["gt"].reshape(-1),
        masks_fr["w"].reshape(-1),
    ])
    y_2d_full = np.concatenate([
        dv_lsx["xi_p"].reshape(-1), dv_lsx["xi_m"].reshape(-1),
        dv_lsx["gt"].reshape(-1), dv_lsx["w"].reshape(-1),
        dv_fr["gt"].reshape(-1), dv_fr["w"].reshape(-1),
    ])
    y_2d = y_2d_full[keep_2d]
    C_2d = cov2d_info["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)
    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_multitracer_param_spec(eng_lsx, eng_fr, cfg, use_eft=True)
    pred_2d_jit, make_tab_2d = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames_2d, cfg)

    return {
        "variant": frostz_variant,
        "stamp": stamp_fr,
        "eng_lsx": eng_lsx,
        "eng_fr": eng_fr,
        "cov2d_info": cov2d_info,
        "keep_2d": keep_2d,
        "y_2d": y_2d,
        "C_2d": C_2d,
        "C_inv_2d": C_inv_2d,
        "cond_2d": cond_2d,
        "pnames_2d": pnames_2d,
        "pmean_2d": pmean_2d,
        "psig_2d": psig_2d,
        "lo_2d": lo_2d,
        "hi_2d": hi_2d,
        "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d,
    }


def _build_3d_bundle(
    cfg: dict,
    *,
    cov_mode: str = "window_coupled_rebin3",
    k_max: float = 0.20,
    stratified: bool = True,
    weight_tag: str = "r2",
    photoz_model: str = "lorentzian",
    include_ssc: bool = True,
    throwaway_point: tuple[float, float] | None = None,
    y_3d_override_raw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Load & calibrate LSx 3D blocks, apply atomic w-consistent blinding, and build JIT predictor."""
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])
    base_blocks = load_lsx3d_blocks(stratified=stratified, k_max=k_max, weight_tag=weight_tag)
    mod_3d_ref = LSx3DForwardModel(base_blocks, cfg, photoz_model=photoz_model)

    # Atomic blinding on un-rebinned 3D data vector first, then project through rebinning B_mat!
    y_raw_unrebin = mod_3d_ref.raw_data_vector() if y_3d_override_raw is None else y_3d_override_raw
    y_b_unrebin, stamp_3d = apply_blind_3d_consistent(
        y_raw_unrebin, mod_3d_ref.predict_fiducial_nuis, om_fid, s8_fid,
        throwaway_point=throwaway_point,
    )
    require_blind_stamp(stamp_3d)

    cal_blocks: list[Calibrated3DBlock] = []
    y_3d_parts: list[np.ndarray] = []
    off = 0
    for b in base_blocks:
        m = len(b.y_raw)
        yb_blk = y_b_unrebin[off : off + m]
        off += m
        cb = build_3d_calibrated_block(b, cov_mode=cov_mode, include_ssc=include_ssc)
        cal_blocks.append(cb)
        y_3d_parts.append(cb.rebin_mat @ yb_blk if cb.rebin_mat is not None else yb_blk)

    y_3d = np.concatenate(y_3d_parts)
    n_tot = len(y_3d)
    C_3d = np.zeros((n_tot, n_tot), dtype=np.float64)
    C_inv_3d = np.zeros((n_tot, n_tot), dtype=np.float64)
    off = 0
    for cb in cal_blocks:
        m = len(cb.y_raw)
        C_3d[off : off + m, off : off + m] = cb.cov
        C_inv_3d[off : off + m, off : off + m] = cb.cov_inv
        off += m

    pnames_3d_nuis, pmean_3d_nuis, psig_3d_nuis, lo_3d_nuis, hi_3d_nuis = mod_3d_ref.build_param_spec()
    pnames_3d = ["omega_m", "S_8"] + pnames_3d_nuis
    pmean_3d = {"omega_m": om_fid, "S_8": s8_fid, **pmean_3d_nuis}
    psig_3d = {"omega_m": 0.5, "S_8": 0.5, **psig_3d_nuis}
    lo_3d = np.concatenate([[0.15, 0.50], lo_3d_nuis])
    hi_3d = np.concatenate([[0.55, 1.15], hi_3d_nuis])

    pred_3d_jit, make_grad_3d = build_jit_3d_exact_and_grad_predictors(cal_blocks, pnames_3d, cfg, photoz_model=photoz_model)

    return {
        "cov_mode": cov_mode,
        "k_max": k_max,
        "stamp": stamp_3d,
        "cal_blocks": cal_blocks,
        "mod_3d_ref": mod_3d_ref,
        "y_3d": y_3d,
        "C_3d": C_3d,
        "C_inv_3d": C_inv_3d,
        "pnames_3d": pnames_3d,
        "pmean_3d": pmean_3d,
        "psig_3d": psig_3d,
        "lo_3d": lo_3d,
        "hi_3d": hi_3d,
        "pnames_3d_nuis": pnames_3d_nuis,
        "pmean_3d_nuis": pmean_3d_nuis,
        "psig_3d_nuis": psig_3d_nuis,
        "lo_3d_nuis": lo_3d_nuis,
        "hi_3d_nuis": hi_3d_nuis,
        "pred_3d_jit": pred_3d_jit,
        "make_grad_3d": make_grad_3d,
        "block_diagnostics": {cb.base.block_id: cb.diagnostics for cb in cal_blocks},
    }


def _pack_raw_fit_for_stage(res: dict, extra: dict | None = None) -> dict[str, Any]:
    """Pack fit metrics (keeping blinded mean ONLY in private stage NPZ for final zero-centering!)."""
    out = {
        "sigma_S8": round(float(res["std"][1]), 4),
        "sigma_Om": round(float(res["std"][0]), 4),
        "fom_S8_Om": round(_fom_s8_om(res["samples"]), 1),
        "chi2_map": round(float(res["chi2_map"]), 2),
        "n_pts": int(res["n_pts"]),
        "n_eff": round(float(res["n_eff"]), 1),
        "dof_eff": round(float(res["dof_eff"]), 1),
        "rchi2": round(float(res["rchi2"]), 3),
        "pte": round(float(res["pte"]), 4),
        "rhat_max": round(float(res["rhat_max"]), 4),
        "rhat_cosmo": res["rhat_cosmo"],
        "ess_cosmo": res["ess_cosmo"],
        "ess_min": res["ess_min"],
        "acc_total": res["acc_total"],
        "acc_rw": res["acc_rw"],
        "acc_indep_t": res["acc_indep_t"],
        "n_chains": res["n_chains"],
        "n_steps_per_chain": res["n_steps_per_chain"],
        "nl_check_med_dchi2": float(res["nl_check_med_dchi2"]),
        "nl_check_max_dchi2": float(res["nl_check_max_dchi2"]),
        "linearized_comparison": res["linearized_comparison"],
    }
    if extra:
        out.update(extra)
    return out


def _make_joint_fit(
    b2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    *,
    crosscov_mode: str = "block_diag",
    seed: int = 20261215,
    init_2d: dict[str, float] | None = None,
    init_3d: dict[str, float] | None = None,
    n_chains: int = 8,
    n_burn: int = 80,
    n_steps: int = 240,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble joint 2D + 3D covariance & JIT predictor and run exact nonlinear MCMC."""
    pnames_j = b2d["pnames_2d"] + b3d["pnames_3d_nuis"]
    pmean_j = {**b2d["pmean_2d"], **b3d["pmean_3d_nuis"]}
    psig_j = {**b2d["psig_2d"], **b3d["psig_3d_nuis"]}
    lo_j = np.concatenate([b2d["lo_2d"], b3d["lo_3d_nuis"]])
    hi_j = np.concatenate([b2d["hi_2d"], b3d["hi_3d_nuis"]])

    y_j = np.concatenate([b2d["y_2d"], b3d["y_3d"]])
    C_23 = None
    xcov_meta: dict[str, Any] = {"mode": crosscov_mode}
    if crosscov_mode == "wick_ssc":
        C_23, m_x = build_2d_3d_crosscov_block(
            b2d["eng_lsx"], b2d["eng_fr"], b2d["cov2d_info"], b2d["keep_2d"],
            b3d["cal_blocks"], cfg,
            area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2, nbody_nl_boost=1.0, include_ssc=True,
        )
        xcov_meta.update(m_x)
    elif crosscov_mode == "nbody_ssc":
        C_23, m_x = build_2d_3d_crosscov_block(
            b2d["eng_lsx"], b2d["eng_fr"], b2d["cov2d_info"], b2d["keep_2d"],
            b3d["cal_blocks"], cfg,
            area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
            nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
            include_ssc=True,
        )
        xcov_meta.update(m_x)
    elif crosscov_mode != "block_diag":
        raise ValueError(f"Unknown crosscov_mode: {crosscov_mode}")

    _, C_inv_j, cov_diag = assemble_joint_2d3d_covariance(b2d["C_2d"], b3d["C_3d"], C_23, lw_2d_lam=0.02)
    xcov_meta.update(cov_diag)

    pred_2d_j = b2d["pred_2d_jit"]
    pred_3d_j, make_grad_3d_j = build_jit_3d_exact_and_grad_predictors(b3d["cal_blocks"], pnames_j, cfg, photoz_model="lorentzian")

    @jax.jit
    def pred_j_jit(theta: jax.Array) -> jax.Array:
        return jnp.concatenate([pred_2d_j(theta), pred_3d_j(theta)])

    def make_grad_j(om_g: np.ndarray, s8_g: np.ndarray):
        g2 = b2d["make_tab_2d"](om_g, s8_g)
        g3 = make_grad_3d_j(om_g, s8_g)

        @jax.jit
        def _gp(theta: jax.Array) -> jax.Array:
            return jnp.concatenate([g2(theta), g3(theta)])

        return _gp

    init_j = dict(init_2d) if init_2d is not None else dict(pmean_j)
    if init_3d is not None:
        s8_2d_c = float(init_j["S_8"]) / np.sqrt(float(init_j["omega_m"]) / 0.3)
        s8_3d_c = float(init_3d["S_8"]) / np.sqrt(float(init_3d["omega_m"]) / 0.3)
        b1_ratio = s8_3d_c / max(s8_2d_c, 1e-6)
        for k in b3d["pnames_3d_nuis"]:
            init_j[k] = init_3d[k] * b1_ratio if k.startswith("b1_3d_") else init_3d[k]

    res = run_exact_nonlinear_mcmc(
        y_j, C_inv_j, pred_j_jit, pnames_j, pmean_j, psig_j, lo_j, hi_j,
        seed=seed, n_gn=5, init_center=init_j, n_chains=n_chains, n_burn=n_burn, n_steps=n_steps,
        make_grad_predict_jax=make_grad_j,
    )
    return res, xcov_meta


def run_mock_verify(cfg: dict, t0: float) -> dict[str, Any]:
    """Stage 0 Gate: JIT parity (<1e-12), PSD 2D x 3D cross-cov, and exact nonlinear mock gate."""
    log("=== STAGE 0: JIT Parity & Exact Nonlinear Throwaway-Blind Mock Gate ===", t0)
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])

    # Load 2D engines (NO real data read!)
    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    cov2d_info = compute_joint_multitracer_covariance(
        eng_lsx, eng_fr, om_fid, s8_fid,
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )
    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_lsx_no_w = {**masks_lsx, "w": np.zeros_like(masks_lsx["w"], dtype=bool)}
    keep_2d = np.concatenate([make_keep_flat(masks_lsx_no_w), masks_fr["gt"].reshape(-1), masks_fr["w"].reshape(-1)])

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_multitracer_param_spec(eng_lsx, eng_fr, cfg, use_eft=True)
    pred_2d_ref = _make_2d_predictor(eng_lsx, eng_fr, keep_2d)
    pred_2d_jit, make_tab_2d_m = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames_2d, cfg)

    # 1) Verify JIT 2D parity against Wave 7 reference
    th_test_2d = np.array([pmean_2d[p] for p in pnames_2d], dtype=np.float64)
    th_test_2d[0] += 0.012
    th_test_2d[1] -= 0.015
    y_ref_2d = pred_2d_ref(dict(zip(pnames_2d, th_test_2d)))
    y_jit_2d = np.asarray(pred_2d_jit(jnp.asarray(th_test_2d)), dtype=np.float64)
    parity_2d = float(np.max(np.abs(y_ref_2d - y_jit_2d) / np.maximum(np.abs(y_ref_2d), 1e-12)))
    log(f"  JIT 2D parity max_rel_diff = {parity_2d:.3e}", t0)
    assert parity_2d < 1e-11, f"JIT 2D parity failed: {parity_2d}"

    # 2) Build calibrated 3D bundle on noiseless theory-as-data + throwaway blind
    throwaway = (om_fid + 0.05, s8_fid - 0.04)
    base_blocks = load_lsx3d_blocks(stratified=True, k_max=0.20)
    mod_3d_ref = LSx3DForwardModel(base_blocks, cfg, photoz_model="lorentzian")
    y_3d_true_raw = mod_3d_ref.predict_fiducial_nuis(om_fid, s8_fid)
    b3d = _build_3d_bundle(
        cfg, cov_mode="window_coupled_rebin3", k_max=0.20,
        throwaway_point=throwaway, y_3d_override_raw=y_3d_true_raw,
    )
    # Verify JIT 3D parity (unrebinned)
    b3d_un = _build_3d_bundle(
        cfg, cov_mode="unwindowed_gauss", k_max=0.20,
        throwaway_point=throwaway, y_3d_override_raw=y_3d_true_raw,
    )
    th_test_3d = np.array([b3d_un["pmean_3d"][p] for p in b3d_un["pnames_3d"]], dtype=np.float64)
    th_test_3d[0] += 0.012
    th_test_3d[1] -= 0.015
    y_ref_3d = mod_3d_ref.predict_vector(dict(zip(b3d_un["pnames_3d"], th_test_3d)))
    y_jit_3d = np.asarray(b3d_un["pred_3d_jit"](jnp.asarray(th_test_3d)), dtype=np.float64)
    parity_3d = float(np.max(np.abs(y_ref_3d - y_jit_3d) / np.maximum(np.abs(y_ref_3d), 1e-12)))
    log(f"  JIT 3D parity max_rel_diff = {parity_3d:.3e}", t0)
    assert parity_3d < 1e-11, f"JIT 3D parity failed: {parity_3d}"

    # 3) Throwaway-blinded 2D noiseless theory-as-data
    dv_lsx_raw = _eval_engine_full(
        eng_lsx,
        {**pmean_2d, **{f"b1_{k}": pmean_2d[f"b1_lsx_{k}"] for k in range(5)}, **{f"b2_{k}": 0.0 for k in range(5)}, **{f"dz_l_{k}": 0.0 for k in range(5)}},
    )
    dv_fr_raw = _eval_engine_full(
        eng_fr,
        {**pmean_2d, **{f"b1_{k}": pmean_2d[f"b1_fr_{k}"] for k in range(5)}, **{f"b2_{k}": 0.0 for k in range(5)}, **{f"dz_l_{k}": 0.0 for k in range(5)}},
    )
    dv_lsx_b, st_2d = apply_blind_atomic(dv_lsx_raw, eng_lsx, masks_lsx, throwaway_point=throwaway)
    dv_fr_b, _ = apply_blind_atomic(dv_fr_raw, eng_fr, masks_fr, throwaway_point=throwaway)
    require_blind_stamp(st_2d)
    y_2d_b = np.concatenate([
        dv_lsx_b["xi_p"].reshape(-1), dv_lsx_b["xi_m"].reshape(-1),
        dv_lsx_b["gt"].reshape(-1), dv_lsx_b["w"].reshape(-1),
        dv_fr_b["gt"].reshape(-1), dv_fr_b["w"].reshape(-1),
    ])[keep_2d]
    C_2d = cov2d_info["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, _ = lw_regularize_cov_inv(C_2d, lam=0.02)

    b2d_mock = {
        "eng_lsx": eng_lsx, "eng_fr": eng_fr, "cov2d_info": cov2d_info, "keep_2d": keep_2d,
        "y_2d": y_2d_b, "C_2d": C_2d, "C_inv_2d": C_inv_2d,
        "pnames_2d": pnames_2d, "pmean_2d": pmean_2d, "psig_2d": psig_2d,
        "lo_2d": lo_2d, "hi_2d": hi_2d, "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d_m,
    }

    log("  Running exact nonlinear DE-MC + Exact MH on mock 3D, 2D, Joint (block-diag), and Joint (2D x 3D cross-cov)...", t0)
    r3_m = run_exact_nonlinear_mcmc(
        b3d["y_3d"], b3d["C_inv_3d"], b3d["pred_3d_jit"],
        b3d["pnames_3d"], b3d["pmean_3d"], b3d["psig_3d"], b3d["lo_3d"], b3d["hi_3d"],
        seed=20261215, n_gn=5, n_chains=16, n_burn=300, n_steps=4000,
        make_grad_predict_jax=b3d["make_grad_3d"],
    )
    log(f"  [mock 3D   ] chi2={r3_m['chi2_map']:.4f} sig(S8)={r3_m['std'][1]:.4f} sig(Om)={r3_m['std'][0]:.4f} rhat_c={max(r3_m['rhat_cosmo']):.4f} rhat={r3_m['rhat_max']:.4f} acc={r3_m['acc_total']:.2f}/{r3_m['acc_indep_t']:.2f} nl_max={r3_m['nl_check_max_dchi2']:.2e}", t0)
    r2_m = run_exact_nonlinear_mcmc(
        y_2d_b, C_inv_2d, pred_2d_jit, pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d,
        seed=20261216, n_gn=4, n_chains=16, n_burn=300, n_steps=4000,
        make_grad_predict_jax=make_tab_2d_m,
    )
    log(f"  [mock 2D   ] chi2={r2_m['chi2_map']:.4f} sig(S8)={r2_m['std'][1]:.4f} sig(Om)={r2_m['std'][0]:.4f} rhat_c={max(r2_m['rhat_cosmo']):.4f} rhat={r2_m['rhat_max']:.4f} acc={r2_m['acc_total']:.2f}/{r2_m['acc_indep_t']:.2f} nl_max={r2_m['nl_check_max_dchi2']:.2e}", t0)
    rj_bd, xmeta_bd = _make_joint_fit(b2d_mock, b3d, cfg, crosscov_mode="block_diag", seed=20261217, init_2d=r2_m["center"], init_3d=r3_m["center"], n_chains=16, n_burn=300, n_steps=4000)
    log(f"  [mock JT bd] chi2={rj_bd['chi2_map']:.4f} sig(S8)={rj_bd['std'][1]:.4f} sig(Om)={rj_bd['std'][0]:.4f} rhat_c={max(rj_bd['rhat_cosmo']):.4f} rhat={rj_bd['rhat_max']:.4f} acc={rj_bd['acc_total']:.2f}/{rj_bd['acc_indep_t']:.2f} nl_max={rj_bd['nl_check_max_dchi2']:.2e}", t0)
    rj_xc, xmeta_xc = _make_joint_fit(b2d_mock, b3d, cfg, crosscov_mode="nbody_ssc", seed=20261218, init_2d=r2_m["center"], init_3d=r3_m["center"], n_chains=16, n_burn=300, n_steps=4000)
    log(f"  [mock JT xc] chi2={rj_xc['chi2_map']:.4f} sig(S8)={rj_xc['std'][1]:.4f} sig(Om)={rj_xc['std'][0]:.4f} rhat_c={max(rj_xc['rhat_cosmo']):.4f} rhat={rj_xc['rhat_max']:.4f} max|r23|={xmeta_xc['max_abs_r23']:.4f}", t0)

    tens_m = _tension_2d(r3_m, r2_m)
    dchi2_add = float(rj_bd["chi2_map"] - r2_m["chi2_map"] - r3_m["chi2_map"])
    mock_out = {
        "jit_2d_max_rel_diff": parity_2d,
        "jit_3d_max_rel_diff": parity_3d,
        "throwaway_shift": {"dOm": 0.05, "dS8": -0.04},
        "cov_3d_mode": "window_coupled_rebin3",
        "chi2_3d_mock": round(float(r3_m["chi2_map"]), 4),
        "chi2_2d_mock": round(float(r2_m["chi2_map"]), 4),
        "chi2_joint_bd_mock": round(float(rj_bd["chi2_map"]), 4),
        "chi2_joint_xc_mock": round(float(rj_xc["chi2_map"]), 4),
        "dchi2_joint_minus_sum": round(dchi2_add, 4),
        "tension_3d_vs_2d_mock": tens_m,
        "sigma_S8_2d_mock": round(float(r2_m["std"][1]), 4),
        "sigma_Om_2d_mock": round(float(r2_m["std"][0]), 4),
        "sigma_S8_joint_bd_mock": round(float(rj_bd["std"][1]), 4),
        "sigma_Om_joint_bd_mock": round(float(rj_bd["std"][0]), 4),
        "sigma_S8_joint_xc_mock": round(float(rj_xc["std"][1]), 4),
        "sigma_Om_joint_xc_mock": round(float(rj_xc["std"][0]), 4),
        "fom_gain_bd_mock": round(_fom_s8_om(rj_bd["samples"]) / _fom_s8_om(r2_m["samples"]), 3),
        "fom_gain_xc_mock": round(_fom_s8_om(rj_xc["samples"]) / _fom_s8_om(r2_m["samples"]), 3),
        "fom_xc_over_bd_pct": round(100.0 * (_fom_s8_om(rj_xc["samples"]) / _fom_s8_om(rj_bd["samples"]) - 1.0), 2),
        "map_diff_3d_minus_2d": {
            "dOm_map": round(float(r3_m["center"]["omega_m"] - r2_m["center"]["omega_m"]), 5),
            "dS8_map": round(float(r3_m["center"]["S_8"] - r2_m["center"]["S_8"]), 5),
        },
        "rhat_max_all": round(max(r3_m["rhat_max"], r2_m["rhat_max"], rj_bd["rhat_max"], rj_xc["rhat_max"]), 4),
        "rhat_cosmo_max_all": round(
            max(max(r3_m["rhat_cosmo"]), max(r2_m["rhat_cosmo"]), max(rj_bd["rhat_cosmo"]), max(rj_xc["rhat_cosmo"])),
            4,
        ),
        "nl_check_max_dchi2_all": max(r3_m["nl_check_max_dchi2"], r2_m["nl_check_max_dchi2"], rj_bd["nl_check_max_dchi2"], rj_xc["nl_check_max_dchi2"]),
        "crosscov_psd_diag": xmeta_xc,
        "pass": (
            parity_2d < 1e-11
            and parity_3d < 1e-11
            and r3_m["chi2_map"] < 1.0
            and abs(dchi2_add) < 15.0
            and abs(float(r3_m["center"]["omega_m"] - r2_m["center"]["omega_m"])) < 0.01
            and abs(float(r3_m["center"]["S_8"] - r2_m["center"]["S_8"])) < 0.01
            and tens_m["pte_2d"] > 0.05
            and max(max(r3_m["rhat_cosmo"]), max(r2_m["rhat_cosmo"]), max(rj_bd["rhat_cosmo"]), max(rj_xc["rhat_cosmo"])) < 1.01
            and max(r3_m["rhat_max"], r2_m["rhat_max"], rj_bd["rhat_max"], rj_xc["rhat_max"]) < 1.035
            and max(r3_m["nl_check_max_dchi2"], r2_m["nl_check_max_dchi2"], rj_bd["nl_check_max_dchi2"], rj_xc["nl_check_max_dchi2"]) < 1e-9
            and xmeta_xc["psd_verified"]
        ),
    }
    out_m = DATA_DIR / "wave8_nonlinear_mock_verify.json"
    out_m.write_text(json.dumps(mock_out, indent=2))
    log(f"Saved mock gate (PASS={mock_out['pass']}) -> {out_m}", t0)
    if not mock_out["pass"]:
        sys.exit(2)
    return mock_out


def _save_stage_bundle(
    stage_name: str,
    fits_dict: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    stamp: dict[str, str],
) -> None:
    """Save intermediate stage results strictly WITHOUT printing absolute means.

    Note: Stage NPZ is kept ONLY in `$SLURM_TMPDIR` or `/project/.../river4/data/_tmp_w8_stage_*.npz`
    and immediately deleted after `--mode merge` produces the strictly zero-centered final products!
    """
    summary_part = {
        "stage": stage_name,
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "meta": meta,
        "fits": {k: _pack_raw_fit_for_stage(v["res"], v.get("extra")) for k, v in fits_dict.items()},
    }
    (DATA_DIR / f"_tmp_w8_{stage_name}.json").write_text(json.dumps(summary_part, indent=2))
    npz_data = {
        f"{k}_cosmo_samples": np.asarray(v["res"]["samples"][:, :2], dtype=np.float64)
        for k, v in fits_dict.items()
    }
    np.savez_compressed(DATA_DIR / f"_tmp_w8_{stage_name}_chains.npz", **npz_data)


def run_cov_and_core(cfg: dict, t0: float) -> None:
    """Stage 1: Exact nonlinear MCMC on 3D cov calibration modes + k_max=0.15 vs 0.20."""
    log("=== STAGE 1: Exact Nonlinear 3D Covariance Calibration & k_max Closure ===", t0)
    b2d = _build_2d_bundle(cfg, frostz_variant="clean_5b")
    stamp_2d = b2d["stamp"]

    log("  [1/9] Exact nonlinear UNIONS 3x2pt (clean_5b + LSx gt, no w_lsx)...", t0)
    r2d = run_exact_nonlinear_mcmc(
        b2d["y_2d"], b2d["C_inv_2d"], b2d["pred_2d_jit"],
        b2d["pnames_2d"], b2d["pmean_2d"], b2d["psig_2d"], b2d["lo_2d"], b2d["hi_2d"],
        seed=20261221, n_gn=4, n_chains=16, n_burn=300, n_steps=4000,
        make_grad_predict_jax=b2d["make_tab_2d"],
    )
    log(f"    rchi2={r2d['rchi2']:.3f} sig(S8)={r2d['std'][1]:.4f} sig(Om)={r2d['std'][0]:.4f} rhat={r2d['rhat_max']:.4f} nl_max={r2d['nl_check_max_dchi2']:.1e}", t0)

    fits: dict[str, dict[str, Any]] = {
        "unions_3x2pt_clean5b": {"res": r2d, "extra": {"probe": "UNIONS 3x2pt (clean_5b + LSx gt, exact NL)"}},
    }
    cov3d_diags: dict[str, Any] = {}

    # 3D alone across all 4 covariance calibration modes at k_max=0.20
    modes_3d = [
        ("lsx3d_unwin_k020", "unwindowed_gauss", 0.20, 20261222),
        ("lsx3d_win_rebin3_k020", "window_coupled_rebin3", 0.20, 20261223),
        ("lsx3d_unwin_rebin3_k020", "unwindowed_rebin3", 0.20, 20261224),
        ("lsx3d_win_lw_k020", "window_coupled_lw", 0.20, 20261225),
    ]
    b3d_cache: dict[str, dict[str, Any]] = {}
    r3d_cache: dict[str, dict[str, Any]] = {}
    for idx_m, (name, cmode, kmax, sd) in enumerate(modes_3d, start=2):
        log(f"  [{idx_m}/9] Exact nonlinear 3D-alone ({name}, cov={cmode}, k<={kmax})...", t0)
        b3 = _build_3d_bundle(cfg, cov_mode=cmode, k_max=kmax)
        if b3["stamp"]["BLIND_SHA256"] != stamp_2d["BLIND_SHA256"]:
            raise RuntimeError("Blind SHA256 mismatch!")
        r3 = run_exact_nonlinear_mcmc(
            b3["y_3d"], b3["C_inv_3d"], b3["pred_3d_jit"],
            b3["pnames_3d"], b3["pmean_3d"], b3["psig_3d"], b3["lo_3d"], b3["hi_3d"],
            seed=sd, n_gn=6, n_chains=16, n_burn=300, n_steps=4000,
            make_grad_predict_jax=b3["make_grad_3d"],
        )
        log(f"    rchi2={r3['rchi2']:.3f} (p={r3['pte']:.4f}) sig(S8)={r3['std'][1]:.4f} sig(Om)={r3['std'][0]:.4f} rhat={r3['rhat_max']:.4f}", t0)
        fits[name] = {"res": r3, "extra": {"probe": f"LSx 3D ({cmode}, k<={kmax}, exact NL)", "cov_3d_mode": cmode, "k_max": kmax}}
        cov3d_diags[name] = b3["block_diagnostics"]
        b3d_cache[name] = b3
        r3d_cache[name] = r3

    # Joint 3D + 3x2pt (block-diagonal) for unwin k020, win_rebin3 k020, win_rebin3 k015, unwin k015
    b3_win_k15 = _build_3d_bundle(cfg, cov_mode="window_coupled_rebin3", k_max=0.15)
    b3_unw_k15 = _build_3d_bundle(cfg, cov_mode="unwindowed_gauss", k_max=0.15)
    joint_specs = [
        ("joint_clean5b_unwin_k020", b3d_cache["lsx3d_unwin_k020"], r3d_cache["lsx3d_unwin_k020"]["center"], 20261226),
        ("joint_clean5b_win_rebin3_k020", b3d_cache["lsx3d_win_rebin3_k020"], r3d_cache["lsx3d_win_rebin3_k020"]["center"], 20261227),
        ("joint_clean5b_win_rebin3_k015", b3_win_k15, r3d_cache["lsx3d_win_rebin3_k020"]["center"], 20261228),
        ("joint_clean5b_unwin_k015", b3_unw_k15, r3d_cache["lsx3d_unwin_k020"]["center"], 20261229),
    ]
    for idx_j, (jname, b3_use, init3, sd) in enumerate(joint_specs, start=6):
        log(f"  [{idx_j}/9] Exact nonlinear Joint ({jname})...", t0)
        rj, xmeta = _make_joint_fit(
            b2d, b3_use, cfg, crosscov_mode="block_diag", seed=sd,
            init_2d=r2d["center"], init_3d=init3, n_chains=8, n_burn=80, n_steps=240,
        )
        log(f"    rchi2={rj['rchi2']:.3f} sig(S8)={rj['std'][1]:.4f} sig(Om)={rj['std'][0]:.4f} rhat={rj['rhat_max']:.4f} nl_max={rj['nl_check_max_dchi2']:.1e}", t0)
        fits[jname] = {
            "res": rj,
            "extra": {
                "probe": f"Joint clean_5b + LSx 3D ({b3_use['cov_mode']}, k<={b3_use['k_max']}, block-diag)",
                "cov_3d_mode": b3_use["cov_mode"],
                "k_max": b3_use["k_max"],
                "crosscov_mode": "block_diag",
                "cov_diag": xmeta,
            },
        }

    _save_stage_bundle("cov_and_core", fits, {"cov3d_block_diagnostics": cov3d_diags}, stamp_2d)
    log("Completed Stage 1 (cov_and_core).", t0)


def run_crosscov_and_q70(cfg: dict, t0: float) -> None:
    """Stage 2: Physical 2D x 3D overlap cross-covariance & depth_stratified_q70 / opt_4bin benchmarks."""
    log("=== STAGE 2: Physical 2D x 3D Cross-Covariance & frostz q70 Joint Benchmarks ===", t0)
    b2d_clean = _build_2d_bundle(cfg, frostz_variant="clean_5b")
    stamp_2d = b2d_clean["stamp"]
    b3d_cal = _build_3d_bundle(cfg, cov_mode="window_coupled_rebin3", k_max=0.20)
    if b3d_cal["stamp"]["BLIND_SHA256"] != stamp_2d["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch!")

    fits: dict[str, dict[str, Any]] = {}

    # 1) Joint clean_5b with physical transverse 2D x 3D cross-covariance (Wick+SSC and Nbody-scaled+SSC)
    log("  [1/6] Exact nonlinear Joint clean_5b + 2D x 3D Wick+SSC cross-cov...", t0)
    rj_wick, xm_wick = _make_joint_fit(
        b2d_clean, b3d_cal, cfg, crosscov_mode="wick_ssc", seed=20261231,
        n_chains=8, n_burn=80, n_steps=240,
    )
    log(f"    rchi2={rj_wick['rchi2']:.3f} sig(S8)={rj_wick['std'][1]:.4f} sig(Om)={rj_wick['std'][0]:.4f} rhat={rj_wick['rhat_max']:.4f} max|r23|={xm_wick['max_abs_r23']:.4f}", t0)
    fits["joint_clean5b_crosscov_wick_ssc"] = {
        "res": rj_wick,
        "extra": {"probe": "Joint clean_5b + LSx 3D (win_rebin3, 2D x 3D Wick+SSC)", "crosscov_mode": "wick_ssc", "cov_diag": xm_wick},
    }

    log("  [2/6] Exact nonlinear Joint clean_5b + 2D x 3D N-body-scaled+SSC cross-cov (FIDUCIAL)...", t0)
    rj_nb, xm_nb = _make_joint_fit(
        b2d_clean, b3d_cal, cfg, crosscov_mode="nbody_ssc", seed=20261232,
        init_2d=rj_wick["center"], init_3d=rj_wick["center"], n_chains=8, n_burn=80, n_steps=240,
    )
    log(f"    rchi2={rj_nb['rchi2']:.3f} sig(S8)={rj_nb['std'][1]:.4f} sig(Om)={rj_nb['std'][0]:.4f} rhat={rj_nb['rhat_max']:.4f} max|r23|={xm_nb['max_abs_r23']:.4f}", t0)
    fits["joint_clean5b_crosscov_nbody_ssc"] = {
        "res": rj_nb,
        "extra": {"probe": "Joint clean_5b + LSx 3D (win_rebin3, 2D x 3D N-body+SSC, FIDUCIAL)", "crosscov_mode": "nbody_ssc", "cov_diag": xm_nb},
    }

    # 2) River 2 Wave 2 depth_stratified_q70 (5-bin) & opt_4bin_strat_q70 (4-bin)
    for idx_v, (vname, tag2d, tagj, sd2, sdj) in enumerate([
        ("depth_stratified_q70", "unions_3x2pt_strat_q70_5b", "joint_strat_q70_5b_crosscov", 20261233, 20261234),
        ("opt_4bin_strat_q70", "unions_3x2pt_opt4b_q70", "joint_opt4b_q70_crosscov", 20261235, 20261236),
    ]):
        b2d_v = _build_2d_bundle(cfg, frostz_variant=vname)
        log(f"  [{3 + 2 * idx_v}/6] Exact nonlinear 2D-alone ({vname} + LSx gt, no w_lsx)...", t0)
        r2_v = run_exact_nonlinear_mcmc(
            b2d_v["y_2d"], b2d_v["C_inv_2d"], b2d_v["pred_2d_jit"],
            b2d_v["pnames_2d"], b2d_v["pmean_2d"], b2d_v["psig_2d"], b2d_v["lo_2d"], b2d_v["hi_2d"],
            seed=sd2, n_gn=4, n_chains=16, n_burn=300, n_steps=4000,
            make_grad_predict_jax=b2d_v["make_tab_2d"],
        )
        log(f"    rchi2={r2_v['rchi2']:.3f} sig(S8)={r2_v['std'][1]:.4f} sig(Om)={r2_v['std'][0]:.4f} rhat={r2_v['rhat_max']:.4f}", t0)
        fits[tag2d] = {"res": r2_v, "extra": {"probe": f"UNIONS 3x2pt ({vname} + LSx gt, exact NL)", "frostz_variant": vname}}

        log(f"  [{4 + 2 * idx_v}/6] Exact nonlinear Joint ({vname} + LSx 3D + 2D x 3D N-body+SSC)...", t0)
        rj_v, xm_v = _make_joint_fit(
            b2d_v, b3d_cal, cfg, crosscov_mode="nbody_ssc", seed=sdj,
            init_2d=r2_v["center"], init_3d=rj_nb["center"], n_chains=8, n_burn=80, n_steps=240,
        )
        log(f"    rchi2={rj_v['rchi2']:.3f} sig(S8)={rj_v['std'][1]:.4f} sig(Om)={rj_v['std'][0]:.4f} rhat={rj_v['rhat_max']:.4f} max|r23|={xm_v['max_abs_r23']:.4f}", t0)
        fits[tagj] = {
            "res": rj_v,
            "extra": {
                "probe": f"Joint {vname} + LSx 3D (win_rebin3, 2D x 3D N-body+SSC)",
                "frostz_variant": vname,
                "crosscov_mode": "nbody_ssc",
                "cov_diag": xm_v,
            },
        }

    _save_stage_bundle("crosscov_and_q70", fits, {}, stamp_2d)
    log("Completed Stage 2 (crosscov_and_q70).", t0)


def merge_and_finalize(t0: float) -> dict[str, Any]:
    """Merge stages, strictly zero-center ALL chains & JSON summaries at fiducial, clean temps."""
    log("=== STAGE 3: Strictly Zero-Centering & Merging Final Blinded Wave 8 Products ===", t0)
    s1_path = DATA_DIR / "_tmp_w8_cov_and_core.json"
    s2_path = DATA_DIR / "_tmp_w8_crosscov_and_q70.json"
    c1_path = DATA_DIR / "_tmp_w8_cov_and_core_chains.npz"
    c2_path = DATA_DIR / "_tmp_w8_crosscov_and_q70_chains.npz"
    mock_path = DATA_DIR / "wave8_nonlinear_mock_verify.json"

    s1 = json.loads(s1_path.read_text())
    s2 = json.loads(s2_path.read_text())
    if s1["blind_sha256"] != s2["blind_sha256"]:
        raise RuntimeError("Blind SHA256 mismatch between stage 1 and stage 2!")
    mock_res = json.loads(mock_path.read_text()) if mock_path.exists() else None

    c1 = np.load(c1_path)
    c2 = np.load(c2_path)
    raw_chains: dict[str, np.ndarray] = {}
    for k in c1.files:
        raw_chains[k.replace("_cosmo_samples", "")] = np.asarray(c1[k], dtype=np.float64)
    for k in c2.files:
        raw_chains[k.replace("_cosmo_samples", "")] = np.asarray(c2[k], dtype=np.float64)

    # Reference frame: Fiducial exact-nonlinear Joint clean_5b + calibrated 3D + 2D x 3D N-body+SSC
    ref_key = "joint_clean5b_crosscov_nbody_ssc"
    ref_samples = raw_chains[ref_key]
    ref_om = float(np.mean(ref_samples[:, 0]))
    ref_s8 = float(np.mean(ref_samples[:, 1]))

    all_fits_raw = {**s1["fits"], **s2["fits"]}
    fits_out: dict[str, Any] = {}
    chain_bundle: dict[str, np.ndarray] = {}

    for k, meta in all_fits_raw.items():
        s = raw_chains[k].copy()
        dOm = float(np.mean(s[:, 0]) - ref_om)
        dS8 = float(np.mean(s[:, 1]) - ref_s8)
        s[:, 0] -= ref_om
        s[:, 1] -= ref_s8
        chain_bundle[f"{k}_dOm_dS8"] = s
        fits_out[k] = {
            "dS8": round(dS8, 5),
            "dOm": round(dOm, 5),
            **meta,
        }

    # HARD BLINDING WALL ASSERTION: strict zero-centering on fiducial (< 1e-12)
    assert abs(float(np.mean(chain_bundle[f"{ref_key}_dOm_dS8"][:, 0]))) < 1e-12
    assert abs(float(np.mean(chain_bundle[f"{ref_key}_dOm_dS8"][:, 1]))) < 1e-12

    def _pair_tension(ka: str, kb: str) -> dict[str, float]:
        ra = {"mean": np.mean(raw_chains[ka], axis=0), "samples": raw_chains[ka]}
        rb = {"mean": np.mean(raw_chains[kb], axis=0), "samples": raw_chains[kb]}
        return _tension_2d(ra, rb)

    def _shift_sig(ka: str, kb: str) -> dict[str, float]:
        ma, mb = np.mean(raw_chains[ka], axis=0), np.mean(raw_chains[kb], axis=0)
        sb = np.std(raw_chains[kb], axis=0, ddof=1)
        return {
            "dS8": round(float(ma[1] - mb[1]), 5),
            "dOm": round(float(ma[0] - mb[0]), 5),
            "dS8_sigma_ref": round(float((ma[1] - mb[1]) / max(sb[1], 1e-8)), 3),
            "dOm_sigma_ref": round(float((ma[0] - mb[0]) / max(sb[0], 1e-8)), 3),
            "fom_ratio_a_over_b": round(float(fits_out[ka]["fom_S8_Om"] / max(fits_out[kb]["fom_S8_Om"], 1e-8)), 4),
            "fom_shift_pct": round(100.0 * (fits_out[ka]["fom_S8_Om"] / max(fits_out[kb]["fom_S8_Om"], 1e-8) - 1.0), 2),
        }

    # Key Wave 8 closure comparisons
    comparisons = {
        "compatibility_3d_vs_3x2pt": {
            "clean5b_win_rebin3_k020": _pair_tension("lsx3d_win_rebin3_k020", "unions_3x2pt_clean5b"),
            "clean5b_unwin_k020": _pair_tension("lsx3d_unwin_k020", "unions_3x2pt_clean5b"),
            "strat_q70_5b_vs_3d": _pair_tension("lsx3d_win_rebin3_k020", "unions_3x2pt_strat_q70_5b"),
            "opt4b_q70_vs_3d": _pair_tension("lsx3d_win_rebin3_k020", "unions_3x2pt_opt4b_q70"),
        },
        "kmax_015_vs_020_shift": {
            "calibrated_win_rebin3_exact_nl": _shift_sig("joint_clean5b_win_rebin3_k015", "joint_clean5b_win_rebin3_k020"),
            "unwindowed_Cg_exact_nl": _shift_sig("joint_clean5b_unwin_k015", "joint_clean5b_unwin_k020"),
        },
        "crosscov_2d3d_impact": {
            "wick_ssc_vs_block_diag": _shift_sig("joint_clean5b_crosscov_wick_ssc", "joint_clean5b_win_rebin3_k020"),
            "nbody_ssc_vs_block_diag": _shift_sig("joint_clean5b_crosscov_nbody_ssc", "joint_clean5b_win_rebin3_k020"),
        },
        "cov3d_calibration_impact": {
            "win_rebin3_vs_unwin_joint": _shift_sig("joint_clean5b_win_rebin3_k020", "joint_clean5b_unwin_k020"),
        },
        "frostz_q70_joint_benchmark": {
            "strat_q70_5b_joint_vs_clean5b_joint": _shift_sig("joint_strat_q70_5b_crosscov", "joint_clean5b_crosscov_nbody_ssc"),
            "opt4b_q70_joint_vs_clean5b_joint": _shift_sig("joint_opt4b_q70_crosscov", "joint_clean5b_crosscov_nbody_ssc"),
            "strat_q70_5b_joint_vs_own_2d": _shift_sig("joint_strat_q70_5b_crosscov", "unions_3x2pt_strat_q70_5b"),
            "opt4b_q70_joint_vs_own_2d": _shift_sig("joint_opt4b_q70_crosscov", "unions_3x2pt_opt4b_q70"),
            "clean5b_fid_joint_vs_own_2d": _shift_sig("joint_clean5b_crosscov_nbody_ssc", "unions_3x2pt_clean5b"),
        },
    }

    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    chain_path = CHAIN_DIR / "wave8_nonlinear_3d_joint_chains_zero_centered.npz"
    np.savez_compressed(
        chain_path,
        **chain_bundle,
        BLIND_ID=np.array(s1["blind_id"]),
        BLIND_SHA256=np.array(s1["blind_sha256"]),
        BLIND_MODE=np.array(s1["blind_mode"]),
    )

    summary = {
        "blind_id": s1["blind_id"],
        "blind_sha256": s1["blind_sha256"],
        "blind_mode": s1["blind_mode"],
        "reference_frame": f"zero_centered_at_{ref_key}",
        "exact_nonlinear_verified": all(
            (v["rhat_max"] < 1.01 and v["nl_check_max_dchi2"] < 1e-9) for v in fits_out.values()
        ),
        "mock_verification": mock_res,
        "cov3d_block_diagnostics": s1["meta"]["cov3d_block_diagnostics"],
        "fits": fits_out,
        "comparisons": comparisons,
        "wall_time_merge_s": round(time.time() - t0, 2),
    }

    out_path = DATA_DIR / "wave8_nonlinear_3d_joint_validation.json"
    out_path.write_text(json.dumps(summary, indent=2))

    # Delete temporary un-zero-centered stage files immediately! (HARD BLINDING WALL)
    for p in (s1_path, s2_path, c1_path, c2_path):
        if p.exists():
            p.unlink()

    log(f"Saved strictly zero-centered Wave 8 summary -> {out_path} & chains -> {chain_path} (temps deleted).", t0)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="River 4 Wave 8: Exact nonlinear 3D+3x2pt closure.")
    parser.add_argument(
        "--mode",
        choices=["mock_verify", "cov_and_core", "crosscov_and_q70", "merge", "all"],
        default="all",
    )
    args = parser.parse_args()
    t0 = time.time()
    cfg = load_analysis_config()

    if args.mode == "mock_verify":
        run_mock_verify(cfg, t0)
    elif args.mode == "cov_and_core":
        run_cov_and_core(cfg, t0)
    elif args.mode == "crosscov_and_q70":
        run_crosscov_and_q70(cfg, t0)
    elif args.mode == "merge":
        merge_and_finalize(t0)
    elif args.mode == "all":
        run_mock_verify(cfg, t0)
        run_cov_and_core(cfg, t0)
        run_crosscov_and_q70(cfg, t0)
        merge_and_finalize(t0)


if __name__ == "__main__":
    main()
