#!/usr/bin/env python3
"""River 4 Wave 9 (Part 2): Exact-Nonlinear Joint LSx 3D + 5-Bin L5_unwise_bright Hybrid-Cov
and Converged k_max / Multipole / EFT-Prior Verification.

Ingests River 2 Wave 6's frozen re-blinded 5-bin `L5_unwise_bright` hybrid-covariance bundle
(`/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.{npz,json,stamp.json}`)
into Wave 8's exact-nonlinear Joint LSx 3D + UNIONS 3x2pt pipeline (`window_coupled_rebin3`
3D covariance + physical `nbody_ssc` 2D x 3D overlap cross-covariance) and benchmarks it on
identical blinded footing against Wave 8's settled 4-bin `opt_4bin_strat_q70` baseline,
including exact nonlinear `alpha_mag(L5)` marginalization and converged (`rhat_max < 1.01`)
`k_max = 0.15` vs `0.20` and `P_0`-only vs `P_0 + P_2` verification.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER prints, logs, returns, or writes unshifted real-data (Omega_m, S_8, sigma_8).
  - Final JSON and NPZ are strictly zero-centered relative to `joint_opt4b_q70_k020_w8`
    (|mean| < 1e-12), and temporary stage files are deleted immediately after merge.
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

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from cov_3d_2d_crosscov import (  # noqa: E402
    R3W7_NBODY_NONLINEAR_BOOST,
    UNIONS_LSX_OVERLAP_DEG2,
    assemble_joint_2d3d_covariance,
    build_2d_3d_crosscov_block,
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
from wave5_frostz_closure import build_custom_scale_mask, log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om, _tension_2d  # noqa: E402
from wave8_nonlinear_3d_joint_validation import _pack_raw_fit_for_stage  # noqa: E402
from wave9_kmax_forensics import build_3d_bundle_flex  # noqa: E402


def build_2d_bundle_w9(
    cfg: dict,
    frostz_variant: str = "opt_4bin_strat_q70",
    marg_alpha_fr_bins: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Load strictly blinded 2D multi-tracer bundle supporting 4-bin opt_4bin_strat_q70
    and River 2 Wave 6's frozen 5-bin L5_unwise_bright hybrid-covariance bundle.
    """
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    fid = cfg["fiducial_cosmology"]
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    area_cs = float(cfg["survey"]["area_tomo_deg2"])

    if frostz_variant == "opt_4bin_strat_q70":
        prod_stem = "unions_3x2pt_frostz_prod_4bin_blinded"
        stamp_fr = json.loads((DATA_DIR / f"{prod_stem}.stamp.json").read_text())
        require_blind_stamp(stamp_fr)
        meta = json.loads((DATA_DIR / f"{prod_stem}.json").read_text())
        df = np.load(DATA_DIR / f"{prod_stem}.npz")
        dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        n_bins = int(meta["n_bins"])
        z_grid = np.asarray(df["z_l"], dtype=np.float64)
        nz_l = np.clip(np.asarray(df["nz_l"], dtype=np.float64), 0.0, None)
        for k in range(n_bins):
            nz_l[:, k] /= max(float(np.trapezoid(nz_l[:, k], z_grid)), 1e-12)
        z_means = [float(np.trapezoid(z_grid * nz_l[:, k], z_grid)) for k in range(n_bins)]
        n_fr = [float(x) for x in df["n_bar_arcmin2"]]
        dz_sigs = [float(x) for x in df["dz_sigma"]]
        alpha_mag = [float(x) for x in df["alpha_mag"]]
        alpha_sig = [0.15] * n_bins
        b1_fid = [float(x) for x in meta["b1_fid"]]
        area_fr = float(meta["area_eff_deg2"])
        area_fr_per_bin = None
        area_fr_gt_per_bin = None
        hybrid_cov_audit: dict[str, Any] = {"hybrid_footprint": False, "area_fr_deg2": area_fr}

    elif frostz_variant == "l5_unwise_bright_hybrid":
        prod_stem = "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded"
        stamp_fr = json.loads((DATA_DIR / f"{prod_stem}.stamp.json").read_text())
        require_blind_stamp(stamp_fr)
        meta = json.loads((DATA_DIR / f"{prod_stem}.json").read_text())
        df = np.load(DATA_DIR / f"{prod_stem}.npz")
        dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
        n_bins = int(meta["n_bins"])
        z_grid = np.asarray(df["z_l"], dtype=np.float64)
        nz_l = np.clip(np.asarray(df["nz_l"], dtype=np.float64), 0.0, None)
        for k in range(n_bins):
            nz_l[:, k] /= max(float(np.trapezoid(nz_l[:, k], z_grid)), 1e-12)
        z_means = [float(np.trapezoid(z_grid * nz_l[:, k], z_grid)) for k in range(n_bins)]
        n_fr = [float(x) for x in df["n_bar_arcmin2"]]
        dz_sigs = [float(x) for x in df["dz_sigma"]]
        alpha_mag = [float(x) for x in df["alpha_mag"]]
        alpha_sig = [float(x) for x in df["alpha_mag_sigma"]]
        b1_fid = [float(x) for x in meta["b1_fid"]]
        area_cs = float(meta["area_cs_deg2"])
        area_fr_per_bin = [float(x) for x in meta["area_lens_per_bin_deg2"]]
        area_fr_gt_per_bin = [float(x) for x in meta["area_gt_per_bin_deg2"]]
        area_fr = float(area_fr_per_bin[0])
        hybrid_cov_audit = {
            "hybrid_footprint": True,
            "area_cs_deg2": area_cs,
            "area_lens_per_bin_deg2": area_fr_per_bin,
            "area_gt_per_bin_deg2": area_fr_gt_per_bin,
            "frozen_bundle_cov_shape": list(df["cov_total"].shape),
        }
    else:
        raise ValueError(f"Unknown Wave 9 frostz variant: {frostz_variant}")

    if stamp_lsx["BLIND_SHA256"] != stamp_fr["BLIND_SHA256"]:
        raise RuntimeError(f"Blind SHA256 mismatch between LSx and frostz ({frostz_variant})!")

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.z_l = z_grid
    eng_fr.nz_l = nz_l
    eng_fr.lens_meta = dict(eng_fr.lens_meta)
    eng_fr.lens_meta["n_bins"] = n_bins
    eng_fr.lens_meta["z_means"] = z_means
    eng_fr.lens_meta["n_bar_arcmin2"] = n_fr
    eng_fr.lens_meta["dz_sigma"] = dz_sigs
    eng_fr.lens_meta["b1_fid"] = b1_fid
    eng_fr.lens_meta["alpha_mag"] = alpha_mag
    eng_fr.lens_meta["alpha_mag_sigma"] = alpha_sig
    eng_fr.lens_meta["area_eff_deg2"] = area_fr

    cov2d_info = compute_joint_multitracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
        area_fr_per_bin=area_fr_per_bin,
        area_fr_gt_per_bin=area_fr_gt_per_bin,
    )

    # Verify frostz-only sub-block parity against River 2 Wave 6's frozen hybrid covariance!
    if frostz_variant == "l5_unwise_bright_hybrid":
        df_chk = np.load(DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz")
        cov_frozen = np.asarray(df_chk["cov_total"], dtype=np.float64)
        n_th = len(eng_lsx.theta_arcmin)
        # In multitracer layout: xi_p (10), xi_m (10), gt_lsx (20), w_lsx (5), gt_fr (20), w_fr (5)
        # Frozen 5-bin layout:   xi_p (10), xi_m (10), gt_fr (20), w_fr (5) -> 45 * 20 = 900
        idx_cs = np.arange(0, 20 * n_th)
        idx_fr = np.arange((20 + 25) * n_th, (20 + 25 + 25) * n_th)
        idx_sub = np.concatenate([idx_cs, idx_fr])
        cov_sub = cov2d_info["cov_total"][np.ix_(idx_sub, idx_sub)]
        max_rel_diff = float(
            np.max(np.abs(cov_sub - cov_frozen)) / max(float(np.max(np.abs(cov_frozen))), 1e-30)
        )
        diag_rel_diff = float(
            np.max(np.abs(np.diag(cov_sub) - np.diag(cov_frozen)) / np.maximum(np.abs(np.diag(cov_frozen)), 1e-30))
        )
        hybrid_cov_audit["subblock_parity_max_rel_diff"] = max_rel_diff
        hybrid_cov_audit["subblock_parity_diag_max_rel_diff"] = diag_rel_diff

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
    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_multitracer_param_spec(
        eng_lsx, eng_fr, cfg, use_eft=True, marg_alpha_fr_bins=marg_alpha_fr_bins
    )
    pred_2d_jit, make_tab_2d = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames_2d, cfg)

    return {
        "variant": frostz_variant,
        "stamp": stamp_fr,
        "eng_lsx": eng_lsx,
        "eng_fr": eng_fr,
        "cov2d_info": cov2d_info,
        "hybrid_cov_audit": hybrid_cov_audit,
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


def run_joint_exact_nl_w9(
    b2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    *,
    crosscov_mode: str = "nbody_ssc",
    seed: int = 20261240,
    init_2d: dict[str, float] | None = None,
    init_3d: dict[str, float] | None = None,
    rhat_target_max: float = 1.0085,
    max_extra_rounds: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run converged exact-nonlinear Joint 2D + 3D MCMC (targeting rhat_max < 1.01)."""
    pnames_j = b2d["pnames_2d"] + b3d["pnames_3d_nuis"]
    pmean_j = {**b2d["pmean_2d"], **b3d["pmean_3d_nuis"]}
    psig_j = {**b2d["psig_2d"], **b3d["psig_3d_nuis"]}
    lo_j = np.concatenate([b2d["lo_2d"], b3d["lo_3d_nuis"]])
    hi_j = np.concatenate([b2d["hi_2d"], b3d["hi_3d_nuis"]])
    y_j = np.concatenate([b2d["y_2d"], b3d["y_3d"]])

    C_23 = None
    xcov_meta: dict[str, Any] = {"mode": crosscov_mode}
    if crosscov_mode == "nbody_ssc":
        C_23, m_x = build_2d_3d_crosscov_block(
            b2d["eng_lsx"], b2d["eng_fr"], b2d["cov2d_info"], b2d["keep_2d"],
            b3d["cal_blocks"], cfg,
            area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
            nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
            include_ssc=True,
        )
        xcov_meta.update(m_x)
    _, C_inv_j, cov_diag = assemble_joint_2d3d_covariance(b2d["C_2d"], b3d["C_3d"], C_23, lw_2d_lam=0.02)
    xcov_meta.update(cov_diag)

    pred_2d_j = b2d["pred_2d_jit"]
    pred_3d_j, make_grad_3d_j = build_jit_3d_exact_and_grad_predictors(
        b3d["cal_blocks"], pnames_j, cfg, photoz_model="lorentzian"
    )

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

    init_j = dict(pmean_j)
    if init_2d is not None:
        for k, v in init_2d.items():
            if k in init_j:
                init_j[k] = v
    if init_3d is not None:
        for k in b3d["pnames_3d_nuis"]:
            if k in init_3d:
                init_j[k] = init_3d[k]

    res = run_exact_nonlinear_mcmc(
        y_j, C_inv_j, pred_j_jit, pnames_j, pmean_j, psig_j, lo_j, hi_j,
        seed=seed, n_gn=6, init_center=init_j, n_chains=8, n_burn=80, n_steps=240,
        max_extra_rounds=max_extra_rounds,
        make_grad_predict_jax=make_grad_j,
        rhat_target_max=rhat_target_max,
    )
    return res, xcov_meta


def _save_stage_w9(
    stage_name: str,
    fits_dict: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    stamp: dict[str, str],
) -> None:
    """Save temporary stage outputs (strictly without printing absolute cosmology means)."""
    summary_part = {
        "stage": stage_name,
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "meta": meta,
        "fits": {k: _pack_raw_fit_for_stage(v["res"], v.get("extra")) for k, v in fits_dict.items()},
    }
    (DATA_DIR / f"_tmp_w9_{stage_name}.json").write_text(json.dumps(summary_part, indent=2))
    npz_data = {
        f"{k}_cosmo_samples": np.asarray(v["res"]["samples"][:, :2], dtype=np.float64)
        for k, v in fits_dict.items()
    }
    np.savez_compressed(DATA_DIR / f"_tmp_w9_{stage_name}_chains.npz", **npz_data)


def run_stage_l5_bright(cfg: dict, t0: float) -> None:
    """Stage A: 4-bin opt_4bin_strat_q70 vs 5-bin L5_unwise_bright hybrid-cov (2D + Joint + alpha_mag)."""
    log("=== STAGE A: 5-Bin L5_unwise_bright Hybrid-Cov vs 4-Bin opt_4bin_strat_q70 ===", t0)
    b2d_4b = build_2d_bundle_w9(cfg, frostz_variant="opt_4bin_strat_q70")
    b2d_5b = build_2d_bundle_w9(cfg, frostz_variant="l5_unwise_bright_hybrid")
    b2d_5b_a5 = build_2d_bundle_w9(cfg, frostz_variant="l5_unwise_bright_hybrid", marg_alpha_fr_bins=(4,))
    stamp = b2d_4b["stamp"]
    if b2d_5b["stamp"]["BLIND_SHA256"] != stamp["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch between 4-bin and 5-bin L5_unwise_bright!")

    log(
        f"  Hybrid cov sub-block parity vs frozen NPZ: "
        f"max_rel={b2d_5b['hybrid_cov_audit']['subblock_parity_max_rel_diff']:.2e}, "
        f"diag_rel={b2d_5b['hybrid_cov_audit']['subblock_parity_diag_max_rel_diff']:.2e}",
        t0,
    )

    b3d_k20_w8 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="w8_wide")
    b3d_k20_ph = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")
    b3d_k15_ph = build_3d_bundle_flex(cfg, k_max=0.15, ells_fit=(0, 2), prior_preset="phys_mod")

    fits: dict[str, dict[str, Any]] = {}

    # 1) 4-bin 2D alone
    log("  [1/7] Exact NL 2D-alone: opt_4bin_strat_q70...", t0)
    r2_4b = run_exact_nonlinear_mcmc(
        b2d_4b["y_2d"], b2d_4b["C_inv_2d"], b2d_4b["pred_2d_jit"],
        b2d_4b["pnames_2d"], b2d_4b["pmean_2d"], b2d_4b["psig_2d"], b2d_4b["lo_2d"], b2d_4b["hi_2d"],
        seed=20261241, n_gn=5, make_grad_predict_jax=b2d_4b["make_tab_2d"],
        rhat_target_max=1.0085, max_extra_rounds=6,
    )
    log(f"    rchi2={r2_4b['rchi2']:.3f} sig(S8)={r2_4b['std'][1]:.4f} sig(Om)={r2_4b['std'][0]:.4f} FoM={_fom_s8_om(r2_4b['samples']):.0f} rhat_max={r2_4b['rhat_max']:.4f} nl_max={r2_4b['nl_check_max_dchi2']:.1e}", t0)
    fits["unions_3x2pt_opt4b_q70"] = {"res": r2_4b, "extra": {"probe": "UNIONS 3x2pt (opt_4bin_strat_q70 + LSx gt)"}}

    # 2) 4-bin Joint k020 w8_wide (REFERENCE FRAME)
    log("  [2/7] Exact NL Joint (REF): opt_4bin_strat_q70 + LSx 3D k<=0.20 (w8_wide, nbody_ssc)...", t0)
    rj_4b_w8, xm_4b = run_joint_exact_nl_w9(
        b2d_4b, b3d_k20_w8, cfg, crosscov_mode="nbody_ssc", seed=20261242, init_2d=r2_4b["center"],
    )
    log(f"    rchi2={rj_4b_w8['rchi2']:.3f} sig(S8)={rj_4b_w8['std'][1]:.4f} sig(Om)={rj_4b_w8['std'][0]:.4f} FoM={_fom_s8_om(rj_4b_w8['samples']):.0f} rhat_max={rj_4b_w8['rhat_max']:.4f} nl_max={rj_4b_w8['nl_check_max_dchi2']:.1e}", t0)
    fits["joint_opt4b_q70_k020_w8"] = {
        "res": rj_4b_w8,
        "extra": {"probe": "Joint opt_4bin_strat_q70 + LSx 3D (k<=0.20, w8_wide, nbody_ssc)", "cov_diag": xm_4b},
    }

    # 3) 5-bin L5_unwise_bright hybrid-cov 2D alone
    log("  [3/7] Exact NL 2D-alone: 5-bin L5_unwise_bright hybrid-cov...", t0)
    r2_5b = run_exact_nonlinear_mcmc(
        b2d_5b["y_2d"], b2d_5b["C_inv_2d"], b2d_5b["pred_2d_jit"],
        b2d_5b["pnames_2d"], b2d_5b["pmean_2d"], b2d_5b["psig_2d"], b2d_5b["lo_2d"], b2d_5b["hi_2d"],
        seed=20261243, n_gn=5, make_grad_predict_jax=b2d_5b["make_tab_2d"],
        rhat_target_max=1.0085, max_extra_rounds=6,
    )
    log(f"    rchi2={r2_5b['rchi2']:.3f} sig(S8)={r2_5b['std'][1]:.4f} sig(Om)={r2_5b['std'][0]:.4f} FoM={_fom_s8_om(r2_5b['samples']):.0f} rhat_max={r2_5b['rhat_max']:.4f} nl_max={r2_5b['nl_check_max_dchi2']:.1e}", t0)
    fits["unions_3x2pt_l5_bright_hybrid"] = {
        "res": r2_5b,
        "extra": {"probe": "UNIONS 3x2pt (5-bin L5_unwise_bright hybrid-cov + LSx gt)"},
    }

    # 4) 5-bin L5_unwise_bright hybrid-cov Joint k020 w8_wide
    log("  [4/7] Exact NL Joint: 5-bin L5_unwise_bright hybrid-cov + LSx 3D k<=0.20 (w8_wide, nbody_ssc)...", t0)
    rj_5b_w8, xm_5b = run_joint_exact_nl_w9(
        b2d_5b, b3d_k20_w8, cfg, crosscov_mode="nbody_ssc", seed=20261244,
        init_2d=r2_5b["center"], init_3d=rj_4b_w8["center"],
    )
    log(f"    rchi2={rj_5b_w8['rchi2']:.3f} sig(S8)={rj_5b_w8['std'][1]:.4f} sig(Om)={rj_5b_w8['std'][0]:.4f} FoM={_fom_s8_om(rj_5b_w8['samples']):.0f} rhat_max={rj_5b_w8['rhat_max']:.4f} nl_max={rj_5b_w8['nl_check_max_dchi2']:.1e}", t0)
    fits["joint_l5_bright_hybrid_k020_w8"] = {
        "res": rj_5b_w8,
        "extra": {"probe": "Joint 5-bin L5_unwise_bright hybrid-cov + LSx 3D (k<=0.20, w8_wide, nbody_ssc)", "cov_diag": xm_5b},
    }

    # 5) 5-bin L5_unwise_bright hybrid-cov Joint k020 phys_mod
    log("  [5/7] Exact NL Joint: 5-bin L5_unwise_bright hybrid-cov + LSx 3D k<=0.20 (phys_mod)...", t0)
    rj_5b_ph, xm_5b_ph = run_joint_exact_nl_w9(
        b2d_5b, b3d_k20_ph, cfg, crosscov_mode="nbody_ssc", seed=20261245,
        init_2d=r2_5b["center"], init_3d=rj_5b_w8["center"],
    )
    log(f"    rchi2={rj_5b_ph['rchi2']:.3f} sig(S8)={rj_5b_ph['std'][1]:.4f} sig(Om)={rj_5b_ph['std'][0]:.4f} FoM={_fom_s8_om(rj_5b_ph['samples']):.0f} rhat_max={rj_5b_ph['rhat_max']:.4f}", t0)
    fits["joint_l5_bright_hybrid_k020_phys"] = {
        "res": rj_5b_ph,
        "extra": {"probe": "Joint 5-bin L5_unwise_bright hybrid-cov + LSx 3D (k<=0.20, phys_mod)", "cov_diag": xm_5b_ph},
    }

    # 6) 5-bin L5_unwise_bright hybrid-cov Joint k020 w8_wide + alpha_mag(L5) marginalized
    log("  [6/7] Exact NL Joint: 5-bin L5_unwise_bright + alpha_mag(L5) marginalized (k<=0.20, w8_wide)...", t0)
    rj_5b_a5, xm_5b_a5 = run_joint_exact_nl_w9(
        b2d_5b_a5, b3d_k20_w8, cfg, crosscov_mode="nbody_ssc", seed=20261246,
        init_2d=r2_5b["center"], init_3d=rj_5b_w8["center"],
    )
    i_a5 = rj_5b_a5["pnames"].index("alpha_fr_4")
    a5_mean = float(rj_5b_a5["mean"][i_a5])
    a5_std = float(rj_5b_a5["std"][i_a5])
    log(f"    rchi2={rj_5b_a5['rchi2']:.3f} sig(S8)={rj_5b_a5['std'][1]:.4f} sig(Om)={rj_5b_a5['std'][0]:.4f} FoM={_fom_s8_om(rj_5b_a5['samples']):.0f} alpha_5={a5_mean:.3f}+-{a5_std:.3f} rhat_max={rj_5b_a5['rhat_max']:.4f}", t0)
    fits["joint_l5_bright_hybrid_k020_marg_alpha5"] = {
        "res": rj_5b_a5,
        "extra": {
            "probe": "Joint 5-bin L5_unwise_bright hybrid-cov + LSx 3D (k<=0.20, w8_wide, marg alpha_5)",
            "alpha_5_posterior": {"mean": round(a5_mean, 4), "std": round(a5_std, 4), "prior_mean": 5.4288, "prior_std": 0.5962},
            "cov_diag": xm_5b_a5,
        },
    }

    # 7) 5-bin L5_unwise_bright hybrid-cov Joint k015 phys_mod
    log("  [7/7] Exact NL Joint: 5-bin L5_unwise_bright hybrid-cov + LSx 3D k<=0.15 (phys_mod)...", t0)
    rj_5b_k15, xm_5b_k15 = run_joint_exact_nl_w9(
        b2d_5b, b3d_k15_ph, cfg, crosscov_mode="nbody_ssc", seed=20261247,
        init_2d=r2_5b["center"], init_3d=rj_5b_ph["center"],
    )
    log(f"    rchi2={rj_5b_k15['rchi2']:.3f} sig(S8)={rj_5b_k15['std'][1]:.4f} sig(Om)={rj_5b_k15['std'][0]:.4f} FoM={_fom_s8_om(rj_5b_k15['samples']):.0f} rhat_max={rj_5b_k15['rhat_max']:.4f}", t0)
    fits["joint_l5_bright_hybrid_k015_phys"] = {
        "res": rj_5b_k15,
        "extra": {"probe": "Joint 5-bin L5_unwise_bright hybrid-cov + LSx 3D (k<=0.15, phys_mod)", "cov_diag": xm_5b_k15},
    }

    _save_stage_w9(
        "l5_bright",
        fits,
        {"hybrid_cov_audit": b2d_5b["hybrid_cov_audit"], "wall_time_s": round(time.time() - t0, 2)},
        stamp,
    )
    log("Completed Stage A (l5_bright).", t0)


def run_stage_kmax_decisive(cfg: dict, t0: float) -> None:
    """Stage B: Converged exact-NL verification of k_max=0.15 vs 0.20, EFT priors & P0 vs P0+P2."""
    log("=== STAGE B: Decisive Exact-NL k_max, EFT-Prior & Multipole Verification ===", t0)
    b2d_4b = build_2d_bundle_w9(cfg, frostz_variant="opt_4bin_strat_q70")
    stamp = b2d_4b["stamp"]

    b3d_k20_ph = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")
    b3d_k15_ph = build_3d_bundle_flex(cfg, k_max=0.15, ells_fit=(0, 2), prior_preset="phys_mod")
    b3d_k15_w8 = build_3d_bundle_flex(cfg, k_max=0.15, ells_fit=(0, 2), prior_preset="w8_wide")
    b3d_p0_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0,), prior_preset="phys_mod")
    b3d_p0_k15 = build_3d_bundle_flex(cfg, k_max=0.15, ells_fit=(0,), prior_preset="phys_mod")

    fits: dict[str, dict[str, Any]] = {}

    # 1) LSx 3D alone k<=0.20 phys_mod (for 3D vs 2D tension PTE with converged rhat < 1.01)
    log("  [1/6] Exact NL 3D-alone: LSx 3D k<=0.20 (phys_mod)...", t0)
    r3_k20 = run_exact_nonlinear_mcmc(
        b3d_k20_ph["y_3d"], b3d_k20_ph["C_inv_3d"], b3d_k20_ph["pred_3d_jit"],
        b3d_k20_ph["pnames_3d"], b3d_k20_ph["pmean_3d"], b3d_k20_ph["psig_3d"],
        b3d_k20_ph["lo_3d"], b3d_k20_ph["hi_3d"],
        seed=20261251, n_gn=6, make_grad_predict_jax=b3d_k20_ph["make_grad_3d"],
        rhat_target_max=1.0085, max_extra_rounds=6,
    )
    log(f"    rchi2={r3_k20['rchi2']:.3f} sig(S8)={r3_k20['std'][1]:.4f} sig(Om)={r3_k20['std'][0]:.4f} rhat_max={r3_k20['rhat_max']:.4f}", t0)
    fits["lsx3d_win_rebin3_k020_phys"] = {"res": r3_k20, "extra": {"probe": "LSx 3D alone (k<=0.20, phys_mod)"}}

    # 2) Joint 4-bin k<=0.20 phys_mod
    log("  [2/6] Exact NL Joint: opt_4bin + LSx 3D k<=0.20 (phys_mod)...", t0)
    rj_k20_ph, xm1 = run_joint_exact_nl_w9(
        b2d_4b, b3d_k20_ph, cfg, crosscov_mode="nbody_ssc", seed=20261252, init_3d=r3_k20["center"],
    )
    log(f"    rchi2={rj_k20_ph['rchi2']:.3f} sig(S8)={rj_k20_ph['std'][1]:.4f} sig(Om)={rj_k20_ph['std'][0]:.4f} rhat_max={rj_k20_ph['rhat_max']:.4f}", t0)
    fits["joint_opt4b_q70_k020_phys"] = {"res": rj_k20_ph, "extra": {"probe": "Joint opt_4bin + LSx 3D (k<=0.20, phys_mod)", "cov_diag": xm1}}

    # 3) Joint 4-bin k<=0.15 phys_mod
    log("  [3/6] Exact NL Joint: opt_4bin + LSx 3D k<=0.15 (phys_mod)...", t0)
    rj_k15_ph, xm2 = run_joint_exact_nl_w9(
        b2d_4b, b3d_k15_ph, cfg, crosscov_mode="nbody_ssc", seed=20261253, init_2d=rj_k20_ph["center"], init_3d=rj_k20_ph["center"],
    )
    log(f"    rchi2={rj_k15_ph['rchi2']:.3f} sig(S8)={rj_k15_ph['std'][1]:.4f} sig(Om)={rj_k15_ph['std'][0]:.4f} rhat_max={rj_k15_ph['rhat_max']:.4f}", t0)
    fits["joint_opt4b_q70_k015_phys"] = {"res": rj_k15_ph, "extra": {"probe": "Joint opt_4bin + LSx 3D (k<=0.15, phys_mod)", "cov_diag": xm2}}

    # 4) Joint 4-bin k<=0.15 w8_wide (direct Wave 8 comparison!)
    log("  [4/6] Exact NL Joint: opt_4bin + LSx 3D k<=0.15 (w8_wide)...", t0)
    rj_k15_w8, xm3 = run_joint_exact_nl_w9(
        b2d_4b, b3d_k15_w8, cfg, crosscov_mode="nbody_ssc", seed=20261254, init_2d=rj_k20_ph["center"], init_3d=rj_k20_ph["center"],
    )
    log(f"    rchi2={rj_k15_w8['rchi2']:.3f} sig(S8)={rj_k15_w8['std'][1]:.4f} sig(Om)={rj_k15_w8['std'][0]:.4f} rhat_max={rj_k15_w8['rhat_max']:.4f}", t0)
    fits["joint_opt4b_q70_k015_w8"] = {"res": rj_k15_w8, "extra": {"probe": "Joint opt_4bin + LSx 3D (k<=0.15, w8_wide)", "cov_diag": xm3}}

    # 5) Joint 4-bin P0-only k<=0.20 phys_mod
    log("  [5/6] Exact NL Joint: opt_4bin + LSx 3D P0-only k<=0.20 (phys_mod)...", t0)
    rj_p0_20, xm4 = run_joint_exact_nl_w9(
        b2d_4b, b3d_p0_k20, cfg, crosscov_mode="nbody_ssc", seed=20261255, init_2d=rj_k20_ph["center"],
    )
    log(f"    rchi2={rj_p0_20['rchi2']:.3f} sig(S8)={rj_p0_20['std'][1]:.4f} sig(Om)={rj_p0_20['std'][0]:.4f} rhat_max={rj_p0_20['rhat_max']:.4f}", t0)
    fits["joint_opt4b_q70_p0only_k020_phys"] = {"res": rj_p0_20, "extra": {"probe": "Joint opt_4bin + LSx 3D P0-only (k<=0.20, phys_mod)", "cov_diag": xm4}}

    # 6) Joint 4-bin P0-only k<=0.15 phys_mod
    log("  [6/6] Exact NL Joint: opt_4bin + LSx 3D P0-only k<=0.15 (phys_mod)...", t0)
    rj_p0_15, xm5 = run_joint_exact_nl_w9(
        b2d_4b, b3d_p0_k15, cfg, crosscov_mode="nbody_ssc", seed=20261256, init_2d=rj_p0_20["center"],
    )
    log(f"    rchi2={rj_p0_15['rchi2']:.3f} sig(S8)={rj_p0_15['std'][1]:.4f} sig(Om)={rj_p0_15['std'][0]:.4f} rhat_max={rj_p0_15['rhat_max']:.4f}", t0)
    fits["joint_opt4b_q70_p0only_k015_phys"] = {"res": rj_p0_15, "extra": {"probe": "Joint opt_4bin + LSx 3D P0-only (k<=0.15, phys_mod)", "cov_diag": xm5}}

    _save_stage_w9(
        "kmax_decisive",
        fits,
        {"wall_time_s": round(time.time() - t0, 2)},
        stamp,
    )
    log("Completed Stage B (kmax_decisive).", t0)


def merge_and_finalize_w9(t0: float) -> dict[str, Any]:
    """Merge Stage A + Stage B, strictly zero-center ALL chains/JSONs at fiducial, clean temps."""
    log("=== STAGE C: Strictly Zero-Centering & Merging Wave 9 Blinded Products ===", t0)
    sA_path = DATA_DIR / "_tmp_w9_l5_bright.json"
    sB_path = DATA_DIR / "_tmp_w9_kmax_decisive.json"
    cA_path = DATA_DIR / "_tmp_w9_l5_bright_chains.npz"
    cB_path = DATA_DIR / "_tmp_w9_kmax_decisive_chains.npz"

    sA = json.loads(sA_path.read_text())
    sB = json.loads(sB_path.read_text())
    if sA["blind_sha256"] != sB["blind_sha256"]:
        raise RuntimeError("Blind SHA256 mismatch between Stage A and Stage B!")

    cA = np.load(cA_path)
    cB = np.load(cB_path)
    raw_chains: dict[str, np.ndarray] = {}
    for c in (cA, cB):
        for k in c.files:
            raw_chains[k.replace("_cosmo_samples", "")] = np.asarray(c[k], dtype=np.float64)

    ref_key = "joint_opt4b_q70_k020_w8"
    ref_samples = raw_chains[ref_key]
    ref_om = float(np.mean(ref_samples[:, 0]))
    ref_s8 = float(np.mean(ref_samples[:, 1]))

    all_fits_raw = {**sA["fits"], **sB["fits"]}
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

    # HARD BLINDING WALL ASSERTION
    assert abs(float(np.mean(chain_bundle[f"{ref_key}_dOm_dS8"][:, 0]))) < 1e-12
    assert abs(float(np.mean(chain_bundle[f"{ref_key}_dOm_dS8"][:, 1]))) < 1e-12

    def _pair_tension(ka: str, kb: str) -> dict[str, float]:
        ra = {"mean": np.mean(raw_chains[ka], axis=0), "samples": raw_chains[ka]}
        rb = {"mean": np.mean(raw_chains[kb], axis=0), "samples": raw_chains[kb]}
        return _tension_2d(ra, rb)

    def _shift_sig(ka: str, kb: str) -> dict[str, float]:
        ma, mb = np.mean(raw_chains[ka], axis=0), np.mean(raw_chains[kb], axis=0)
        sb = np.std(raw_chains[kb], axis=0, ddof=1)
        sa = np.std(raw_chains[ka], axis=0, ddof=1)
        return {
            "dS8": round(float(ma[1] - mb[1]), 5),
            "dOm": round(float(ma[0] - mb[0]), 5),
            "dS8_sigma_ref": round(float((ma[1] - mb[1]) / max(sb[1], 1e-8)), 3),
            "dOm_sigma_ref": round(float((ma[0] - mb[0]) / max(sb[0], 1e-8)), 3),
            "sigma_S8_ratio_a_over_b": round(float(sa[1] / max(sb[1], 1e-8)), 4),
            "sigma_Om_ratio_a_over_b": round(float(sa[0] / max(sb[0], 1e-8)), 4),
            "fom_ratio_a_over_b": round(float(fits_out[ka]["fom_S8_Om"] / max(fits_out[kb]["fom_S8_Om"], 1e-8)), 4),
            "fom_shift_pct": round(100.0 * (fits_out[ka]["fom_S8_Om"] / max(fits_out[kb]["fom_S8_Om"], 1e-8) - 1.0), 2),
        }

    comparisons = {
        "l5_bright_vs_opt4b_2d": _shift_sig("unions_3x2pt_l5_bright_hybrid", "unions_3x2pt_opt4b_q70"),
        "l5_bright_vs_opt4b_joint_w8": _shift_sig("joint_l5_bright_hybrid_k020_w8", "joint_opt4b_q70_k020_w8"),
        "l5_bright_vs_opt4b_joint_phys": _shift_sig("joint_l5_bright_hybrid_k020_phys", "joint_opt4b_q70_k020_phys"),
        "l5_bright_joint_vs_own_2d": _shift_sig("joint_l5_bright_hybrid_k020_w8", "unions_3x2pt_l5_bright_hybrid"),
        "opt4b_joint_vs_own_2d": _shift_sig("joint_opt4b_q70_k020_w8", "unions_3x2pt_opt4b_q70"),
        "l5_bright_marg_alpha5_vs_fixed": _shift_sig("joint_l5_bright_hybrid_k020_marg_alpha5", "joint_l5_bright_hybrid_k020_w8"),
        "l5_bright_k015_vs_k020_phys": _shift_sig("joint_l5_bright_hybrid_k015_phys", "joint_l5_bright_hybrid_k020_phys"),
        "opt4b_k015_vs_k020_w8": _shift_sig("joint_opt4b_q70_k015_w8", "joint_opt4b_q70_k020_w8"),
        "opt4b_k015_vs_k020_phys": _shift_sig("joint_opt4b_q70_k015_phys", "joint_opt4b_q70_k020_phys"),
        "opt4b_p0only_k015_vs_k020_phys": _shift_sig("joint_opt4b_q70_p0only_k015_phys", "joint_opt4b_q70_p0only_k020_phys"),
        "opt4b_k020_phys_vs_w8": _shift_sig("joint_opt4b_q70_k020_phys", "joint_opt4b_q70_k020_w8"),
        "tension_3d_vs_2d": {
            "lsx3d_phys_vs_opt4b_2d": _pair_tension("lsx3d_win_rebin3_k020_phys", "unions_3x2pt_opt4b_q70"),
            "lsx3d_phys_vs_l5_bright_2d": _pair_tension("lsx3d_win_rebin3_k020_phys", "unions_3x2pt_l5_bright_hybrid"),
        },
    }

    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    chain_path = CHAIN_DIR / "wave9_l5_bright_joint_chains_zero_centered.npz"
    np.savez_compressed(
        chain_path,
        **chain_bundle,
        BLIND_ID=np.array(sA["blind_id"]),
        BLIND_SHA256=np.array(sA["blind_sha256"]),
        BLIND_MODE=np.array(sA["blind_mode"]),
    )

    summary = {
        "blind_id": sA["blind_id"],
        "blind_sha256": sA["blind_sha256"],
        "blind_mode": sA["blind_mode"],
        "reference_frame": f"zero_centered_at_{ref_key}",
        "hybrid_cov_audit": sA["meta"]["hybrid_cov_audit"],
        "all_rhat_cosmo_lt_1p01": all(max(v["rhat_cosmo"]) < 1.01 for v in fits_out.values()),
        "all_rhat_max_lt_1p01": all(v["rhat_max"] < 1.01 for v in fits_out.values()),
        "all_nl_dchi2_lt_1e11": all(v["nl_check_max_dchi2"] < 1e-11 for v in fits_out.values()),
        "fits": fits_out,
        "comparisons": comparisons,
        "wall_time_stage_a_s": sA["meta"]["wall_time_s"],
        "wall_time_stage_b_s": sB["meta"]["wall_time_s"],
        "wall_time_merge_s": round(time.time() - t0, 2),
    }

    out_path = DATA_DIR / "wave9_l5_bright_joint_and_kmax.json"
    out_path.write_text(json.dumps(summary, indent=2))

    # Delete temporary un-zero-centered stage files immediately! (HARD BLINDING WALL)
    for p in (sA_path, sB_path, cA_path, cB_path):
        if p.exists():
            p.unlink()

    log(f"Saved strictly zero-centered Wave 9 summary -> {out_path} & chains -> {chain_path} (temps deleted).", t0)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="River 4 Wave 9: 5-bin L5_unwise_bright Joint & k_max closure.")
    parser.add_argument("--mode", choices=["l5_bright", "kmax_decisive", "merge", "all"], default="all")
    args = parser.parse_args()
    t0 = time.time()
    cfg = load_analysis_config()

    if args.mode == "l5_bright":
        run_stage_l5_bright(cfg, t0)
    elif args.mode == "kmax_decisive":
        run_stage_kmax_decisive(cfg, t0)
    elif args.mode == "merge":
        merge_and_finalize_w9(t0)
    elif args.mode == "all":
        run_stage_l5_bright(cfg, t0)
        run_stage_kmax_decisive(cfg, t0)
        merge_and_finalize_w9(t0)


if __name__ == "__main__":
    main()
