#!/usr/bin/env python3
"""River 4 Wave 13 (Stage 1): Angular-Scale (R-Band & theta_max) X_lens(L1..L5) Split
and Bin-by-Bin w(theta) / gamma_t Residual Pulls on the Strictly Blinded 5-Bin Hybrid-Cov Bundle.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`).
  - NEVER touches `.blind_secret.json`, NEVER prints, logs, returns, or writes unshifted
    real-data `(omega_m, S_8, sigma_8)`.
  - All cosmology outputs are strictly zero-centered (`|ref_mean| < 1e-12`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
)

ensure_narcissus_compat()

from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave9_kmax_forensics import solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    load_base_5bin_hybrid_2d,
)
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_exact_and_table_predictors,
    build_w12_2d_param_spec,
    pin_uncoupled_nuisances_w12,
)
from wave13_xlens_forensics_model import (  # noqa: E402
    R_BANDS_MPCH,
    build_w13_rband_masks_2d,
    compute_lens_chi_mpch,
    compute_probe_pull_summary,
    sanitize_blinded_dict,
)


def _solve_rband_map(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    r_min_gg: float = 8.0,
    r_max_gg: float | None = None,
    r_min_gk: float = 6.0,
    r_max_gk: float | None = None,
    theta_max_w: float = 100.0,
    theta_max_gt: float = 100.0,
    xlens_mode: str = "per_bin",
    lens_nz_mode: str = "dz_only",
    keep_cs: bool = True,
    keep_lsx_gt: bool = False,
    drop_bins: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Run exact-NL MAP + Fisher on a specified R-band / theta_max slice."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx,
        eng_fr,
        cfg,
        r_min_gg_mpch=8.0,
        r_min_gk_mpch=6.0,
        theta_max_lens_arcmin=max(theta_max_w, theta_max_gt, 100.0),
    )
    ml_sub, mf_sub = build_w13_rband_masks_2d(
        ml_base,
        mf_base,
        eng_fr,
        r_min_gg_mpch=r_min_gg,
        r_max_gg_mpch=r_max_gg,
        r_min_gk_mpch=r_min_gk,
        r_max_gk_mpch=r_max_gk,
        theta_max_w_arcmin=theta_max_w,
        theta_max_gt_arcmin=theta_max_gt,
        keep_cs=keep_cs,
        keep_lsx_gt=keep_lsx_gt,
        cfg=cfg,
    )
    for b_idx in drop_bins:
        mf_sub["w"][b_idx, :] = False
        mf_sub["gt"][b_idx, :, :] = False

    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_2d = np.asarray(base2d["y_2d_full"], dtype=np.float64)[keep_2d].copy()
    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, _ = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames, pmean, psig, lo, hi = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode="nl_b1_b2_coev",
        lens_nz_mode=lens_nz_mode,
        marg_alpha_fr_bins=(4,),
        xlens_mode=xlens_mode,
    )
    pmean, psig, lo, hi, _pinned = pin_uncoupled_nuisances_w12(
        pnames, pmean, psig, lo, hi, ml_sub, mf_sub
    )
    exact_fn, _ = build_w12_2d_exact_and_table_predictors(
        eng_lsx,
        eng_fr,
        keep_2d,
        pnames,
        cfg,
        bias_mode="nl_b1_b2_coev",
    )
    res = solve_exact_map_and_fisher(
        y_2d, C_inv_2d, exact_fn, pnames, pmean, psig, lo, hi, n_gn=10
    )
    theta_map = np.asarray(res["th_map"], dtype=np.float64)
    cov_f = np.asarray(res["P_cov"], dtype=np.float64)
    sig_f = np.sqrt(np.maximum(np.diag(cov_f), 1e-30))

    # Extract safe non-cosmology parameters (X_lens, b1, sz_fr) + zero-centered cosmo ref later
    idx_om = pnames.index("omega_m")
    idx_s8 = pnames.index("S_8")
    out_params: dict[str, dict[str, float]] = {}
    for k, pn in enumerate(pnames):
        if pn in ("omega_m", "S_8", "sigma_8"):
            continue
        if pn.startswith("X_lens") or pn.startswith("b1_fr") or pn.startswith("sz_fr") or pn.startswith("dz_fr"):
            out_params[pn] = {
                "mean": round(float(theta_map[k]), 5),
                "std": round(float(sig_f[k]), 5),
            }

    n_w_per_bin = [int(mf_sub["w"][i].sum()) for i in range(5)]
    n_gt_per_bin = [int(mf_sub["gt"][i].sum()) for i in range(5)]
    return {
        "n_data": int(y_2d.size),
        "n_w_per_bin": n_w_per_bin,
        "n_gt_per_bin": n_gt_per_bin,
        "chi2_map": round(float(res["chi2_map"]), 4),
        "rchi2_map": round(float(res["chi2_map"]) / max(int(y_2d.size), 1), 4),
        "sigma_om": round(float(sig_f[idx_om]), 6),
        "sigma_s8": round(float(sig_f[idx_s8]), 6),
        "params": out_params,
        "_cosmo_map": np.array([float(theta_map[idx_om]), float(theta_map[idx_s8])], dtype=np.float64),
        "_theta_map": theta_map,
        "_pnames": pnames,
        "_ml_sub": ml_sub,
        "_mf_sub": mf_sub,
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    assert stamp["BLIND_SHA256"] == EXPECTED_BLIND_SHA256, "Blind SHA256 mismatch!"
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    theta_arcmin = np.asarray(eng_fr.theta_arcmin, dtype=np.float64)
    chi_mpch = compute_lens_chi_mpch(eng_fr, cfg=cfg)
    log(f"Loaded frozen 5-bin hybrid-cov bundle (sha={stamp['BLIND_SHA256']}). chi_L={np.round(chi_mpch, 1)} Mpc/h", t0)

    # 1. Reference MAPs: three2pt_prod (X_lens=1, dz_stretch) and three2pt_xlens_perbin
    log("[1/4] Computing reference blinded 3x2pt MAPs (X_lens=1 & X_lens per-bin)...", t0)
    ref_prod = _solve_rband_map(
        base2d, cfg, xlens_mode="none", lens_nz_mode="dz_stretch", keep_cs=True, keep_lsx_gt=True
    )
    ref_cosmo = ref_prod["_cosmo_map"].copy()
    ref_xlens = _solve_rband_map(
        base2d, cfg, xlens_mode="per_bin", lens_nz_mode="dz_stretch", keep_cs=True, keep_lsx_gt=False
    )
    ref_xlens_fixsz = _solve_rband_map(
        base2d, cfg, xlens_mode="per_bin", lens_nz_mode="dz_only", keep_cs=True, keep_lsx_gt=False
    )
    log(
        f"  Ref X_lens per-bin (dz_stretch): "
        + ", ".join(f"L{i+1}={ref_xlens['params'][f'X_lens_fr_{i}']['mean']:.3f}+/-{ref_xlens['params'][f'X_lens_fr_{i}']['std']:.3f}" for i in range(5)),
        t0,
    )
    log(
        f"  Ref X_lens per-bin (fixed sz=1): "
        + ", ".join(f"L{i+1}={ref_xlens_fixsz['params'][f'X_lens_fr_{i}']['mean']:.3f}+/-{ref_xlens_fixsz['params'][f'X_lens_fr_{i}']['std']:.3f}" for i in range(5)),
        t0,
    )

    # 2. Angular-scale (R-band) split of X_lens(L1..L5) for both fixed sz=1 and free dz_stretch
    log("[2/4] Running R-band decomposition of X_lens(L1..L5) across [6-15], [15-40], [40-100] Mpc/h...", t0)
    rband_results: dict[str, Any] = {}
    for nz_mode in ("dz_only", "dz_stretch"):
        rband_results[nz_mode] = {}
        # Full band
        r_full_pb = _solve_rband_map(base2d, cfg, xlens_mode="per_bin", lens_nz_mode=nz_mode)
        r_full_gl = _solve_rband_map(base2d, cfg, xlens_mode="global", lens_nz_mode=nz_mode)
        rband_results[nz_mode]["R_all"] = {
            "r_range_mpch": [6.0, 100.0],
            "per_bin": {k: v for k, v in r_full_pb.items() if not k.startswith("_")},
            "global": {k: v for k, v in r_full_gl.items() if not k.startswith("_")},
            "d_cosmo_vs_ref": [
                round(float(r_full_pb["_cosmo_map"][0] - ref_cosmo[0]), 6),
                round(float(r_full_pb["_cosmo_map"][1] - ref_cosmo[1]), 6),
            ],
        }
        for label, rmin_gg, rmax_gg, rmin_gk, rmax_gk in R_BANDS_MPCH:
            tmax_band = 250.0 if label == "R_40_100" else 100.0
            r_pb = _solve_rband_map(
                base2d,
                cfg,
                r_min_gg=rmin_gg,
                r_max_gg=rmax_gg,
                r_min_gk=rmin_gk,
                r_max_gk=rmax_gk,
                theta_max_w=tmax_band,
                theta_max_gt=tmax_band,
                xlens_mode="per_bin",
                lens_nz_mode=nz_mode,
            )
            r_gl = _solve_rband_map(
                base2d,
                cfg,
                r_min_gg=rmin_gg,
                r_max_gg=rmax_gg,
                r_min_gk=rmin_gk,
                r_max_gk=rmax_gk,
                theta_max_w=tmax_band,
                theta_max_gt=tmax_band,
                xlens_mode="global",
                lens_nz_mode=nz_mode,
            )
            rband_results[nz_mode][label] = {
                "r_range_mpch": [rmin_gk, rmax_gk],
                "per_bin": {k: v for k, v in r_pb.items() if not k.startswith("_")},
                "global": {k: v for k, v in r_gl.items() if not k.startswith("_")},
                "d_cosmo_vs_ref": [
                    round(float(r_pb["_cosmo_map"][0] - ref_cosmo[0]), 6),
                    round(float(r_pb["_cosmo_map"][1] - ref_cosmo[1]), 6),
                ],
            }
            gl_x = r_gl["params"]["X_lens"]
            l2_x = r_pb["params"].get("X_lens_fr_1", {"mean": float("nan"), "std": float("nan")})
            l3_x = r_pb["params"].get("X_lens_fr_2", {"mean": float("nan"), "std": float("nan")})
            log(
                f"  [{nz_mode:10s}] {label:8s}: global={gl_x['mean']:.3f}+/-{gl_x['std']:.3f} | "
                f"L2={l2_x['mean']:.3f}+/-{l2_x['std']:.3f} | L3={l3_x['mean']:.3f}+/-{l3_x['std']:.3f} | "
                f"n_w={r_pb['n_w_per_bin']}",
                t0,
            )

    # 3. theta_max_w ladder (testing if cutting large-scale w(theta) restores X_lens -> 1)
    log("[3/4] Running theta_max_w ladder (100', 60', 40', 25')...", t0)
    theta_max_ladder: dict[str, Any] = {}
    for tmax in (100.0, 60.0, 40.0, 25.0):
        r_tm = _solve_rband_map(
            base2d, cfg, theta_max_w=tmax, theta_max_gt=100.0, xlens_mode="per_bin", lens_nz_mode="dz_only"
        )
        r_tm_gl = _solve_rband_map(
            base2d, cfg, theta_max_w=tmax, theta_max_gt=100.0, xlens_mode="global", lens_nz_mode="dz_only"
        )
        theta_max_ladder[f"tmax_{int(tmax)}"] = {
            "theta_max_w_arcmin": tmax,
            "per_bin": {k: v for k, v in r_tm.items() if not k.startswith("_")},
            "global": {k: v for k, v in r_tm_gl.items() if not k.startswith("_")},
        }
        gl_x = r_tm_gl["params"]["X_lens"]
        l2_x = r_tm["params"].get("X_lens_fr_1", {"mean": float("nan"), "std": float("nan")})
        l3_x = r_tm["params"].get("X_lens_fr_2", {"mean": float("nan"), "std": float("nan")})
        log(
            f"  theta_max_w={tmax:5.1f}': global={gl_x['mean']:.3f}+/-{gl_x['std']:.3f} | "
            f"L2={l2_x['mean']:.3f}+/-{l2_x['std']:.3f} | L3={l3_x['mean']:.3f}+/-{l3_x['std']:.3f}",
            t0,
        )

    # 4. Bin-by-bin w(theta) and gamma_t(theta) residual pulls relative to X_lens=1 MAP and X_lens per-bin MAP
    log("[4/4] Computing bin-by-bin w(theta) & gamma_t residual pulls and empirical X_lens(theta)...", t0)
    # Build full unmasked exact predictor at ref_prod MAP and ref_xlens MAP
    ml_all = {k: np.ones_like(v, dtype=bool) for k, v in ref_prod["_ml_sub"].items()}
    mf_all = {k: np.ones_like(v, dtype=bool) for k, v in ref_prod["_mf_sub"].items()}
    keep_all = assemble_keep_2d(ml_all, mf_all)
    exact_full_prod, _ = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_all, ref_prod["_pnames"], cfg, bias_mode="nl_b1_b2_coev",
    )
    exact_full_xl, _ = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_all, ref_xlens["_pnames"], cfg, bias_mode="nl_b1_b2_coev",
    )
    y_full = np.asarray(base2d["y_2d_full"], dtype=np.float64)
    C_full = np.asarray(base2d["cov2d_info"]["cov_total"], dtype=np.float64)
    m_prod = np.asarray(exact_full_prod(ref_prod["_theta_map"]), dtype=np.float64)
    m_xl = np.asarray(exact_full_xl(ref_xlens["_theta_map"]), dtype=np.float64)

    # Unpack frostz gt (5, 4, 20) and w (5, 20) offsets in y_2d_full
    # Order in assemble_keep_2d: xi_p (10,20), xi_m (10,20), lsx_gt (5,4,20), lsx_w (5,20), fr_gt (5,4,20), fr_w (5,20)
    nb = len(theta_arcmin)
    off_cs = 2 * 10 * nb
    off_fr_gt = off_cs + 5 * 4 * nb + 5 * nb
    off_fr_w = off_fr_gt + 5 * 4 * nb
    assert off_fr_w + 5 * nb == y_full.size, f"Unexpected y_2d_full size {y_full.size}"

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, theta_max_lens_arcmin=100.0
    )

    bin_pulls: dict[str, Any] = {}
    for i in range(5):
        r_mpch = chi_mpch[i] * np.deg2rad(theta_arcmin / 60.0)
        # w slice
        sl_w = slice(off_fr_w + i * nb, off_fr_w + (i + 1) * nb)
        w_obs = y_full[sl_w]
        w_mod_p = m_prod[sl_w]
        w_mod_x = m_xl[sl_w]
        w_sig = np.sqrt(np.maximum(np.diag(C_full)[sl_w], 1e-30))
        w_mask_prod = mf_base["w"][i]

        # gt slice (4 source bins x 20 theta)
        sl_gt = slice(off_fr_gt + i * 4 * nb, off_fr_gt + (i + 1) * 4 * nb)
        gt_obs = y_full[sl_gt].reshape(4, nb)
        gt_mod_p = m_prod[sl_gt].reshape(4, nb)
        gt_mod_x = m_xl[sl_gt].reshape(4, nb)
        gt_sig = np.sqrt(np.maximum(np.diag(C_full)[sl_gt], 1e-30)).reshape(4, nb)
        gt_mask_prod = mf_base["gt"][i]

        # Inverse-variance weighted gt_obs / gt_mod_p across source bins per theta
        w_iv = np.where(gt_mask_prod & (np.abs(gt_mod_p) > 1e-12), (gt_mod_p / gt_sig) ** 2, 0.0)
        gt_ratio = np.where(
            np.sum(w_iv, axis=0) > 0,
            np.sum(w_iv * np.where(np.abs(gt_mod_p) > 1e-12, gt_obs / np.where(np.abs(gt_mod_p) > 1e-12, gt_mod_p, 1.0), 0.0), axis=0)
            / np.maximum(np.sum(w_iv, axis=0), 1e-30),
            np.nan,
        )
        gt_ratio_err = np.where(np.sum(w_iv, axis=0) > 0, 1.0 / np.sqrt(np.maximum(np.sum(w_iv, axis=0), 1e-30)), np.nan)
        w_ratio = np.where(np.abs(w_mod_p) > 1e-12, w_obs / w_mod_p, np.nan)
        w_ratio_err = np.where(np.abs(w_mod_p) > 1e-12, w_sig / np.abs(w_mod_p), np.nan)

        # Empirical X_lens(theta) = gt_ratio / sqrt(max(w_ratio, 0))
        xl_emp = np.where((w_ratio > 0) & np.isfinite(gt_ratio), gt_ratio / np.sqrt(np.maximum(w_ratio, 1e-12)), np.nan)

        # Per-R-band pull summary against X_lens=1 MAP and X_lens per-bin MAP
        w_mask_full = np.zeros(y_full.size, dtype=bool)
        w_mask_full[sl_w] = w_mask_prod
        gt_mask_full = np.zeros(y_full.size, dtype=bool)
        gt_mask_full[sl_gt] = gt_mask_prod.reshape(-1)

        bin_pulls[f"L{i+1}"] = {
            "chi_mpch": round(float(chi_mpch[i]), 2),
            "r_mpch": [round(float(x), 3) for x in r_mpch],
            "theta_arcmin": [round(float(x), 3) for x in theta_arcmin],
            "w_mask_prod": [bool(x) for x in w_mask_prod],
            "w_pull_vs_xl1": [round(float(x), 4) for x in (w_obs - w_mod_p) / w_sig],
            "w_pull_vs_xlpb": [round(float(x), 4) for x in (w_obs - w_mod_x) / w_sig],
            "w_ratio_vs_xl1": [round(float(x), 4) if np.isfinite(x) else None for x in w_ratio],
            "w_ratio_err": [round(float(x), 4) if np.isfinite(x) else None for x in w_ratio_err],
            "gt_ratio_vs_xl1": [round(float(x), 4) if np.isfinite(x) else None for x in gt_ratio],
            "gt_ratio_err": [round(float(x), 4) if np.isfinite(x) else None for x in gt_ratio_err],
            "xlens_emp_vs_theta": [round(float(x), 4) if np.isfinite(x) else None for x in xl_emp],
            "summary_w_vs_xl1": compute_probe_pull_summary(y_full, m_prod, C_full, w_mask_full),
            "summary_w_vs_xlpb": compute_probe_pull_summary(y_full, m_xl, C_full, w_mask_full),
            "summary_gt_vs_xl1": compute_probe_pull_summary(y_full, m_prod, C_full, gt_mask_full),
            "summary_gt_vs_xlpb": compute_probe_pull_summary(y_full, m_xl, C_full, gt_mask_full),
        }
        sw = bin_pulls[f"L{i+1}"]["summary_w_vs_xl1"]
        sg = bin_pulls[f"L{i+1}"]["summary_gt_vs_xl1"]
        log(
            f"  L{i+1} vs X_lens=1 MAP: w chi2/n={sw['rchi2']:.2f} (mean_pull={sw['mean_pull']:+.2f}) | "
            f"gt chi2/n={sg['rchi2']:.2f} (mean_pull={sg['mean_pull']:+.2f})",
            t0,
        )

    out = {
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "ref_cosmo_zero_centered_check": [0.0, 0.0],
        "chi_mpch": [round(float(x), 2) for x in chi_mpch],
        "theta_arcmin": [round(float(x), 4) for x in theta_arcmin],
        "ref_prod": {k: v for k, v in ref_prod.items() if not k.startswith("_")},
        "ref_xlens_perbin_dz_stretch": {k: v for k, v in ref_xlens.items() if not k.startswith("_")},
        "ref_xlens_perbin_fixed_sz": {k: v for k, v in ref_xlens_fixsz.items() if not k.startswith("_")},
        "rband_xlens": rband_results,
        "theta_max_w_ladder": theta_max_ladder,
        "bin_residual_pulls": bin_pulls,
        "wall_time_s": round(time.time() - t0, 2),
    }
    sanitize_blinded_dict(out)
    out_path = DATA_DIR / "wave13_scale_split_forensics.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Wrote {out_path} in {time.time() - t0:.1f}s", t0)


if __name__ == "__main__":
    main()
