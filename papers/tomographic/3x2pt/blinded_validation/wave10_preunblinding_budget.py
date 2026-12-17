#!/usr/bin/env python3
"""River 4 Wave 10: Pre-Unblinding Internal-Consistency & Systematics Error Budget
for the Frozen Re-Blinded 5-Bin `L5_unwise_bright` Hybrid-Cov Joint `LSx 3D + UNIONS 3x2pt`.

Implements a cheap-first exact-NL MAP/Fisher diagnostic sweep (`--mode map_scan`) followed by
fast exact-nonlinear JAX HMC + Stage-2 exact MH (`rhat_cosmo < 1.01`, `rhat_max < 1.01`,
`|Delta chi^2| < 1e-11`, `< 50` core-hours total) across:
  1. Complete Probe-Split Matrix: `xi_p`, `xi_m`, `cs`, `2x2pt`, `3x2pt`, `lsx3d` (`phys_mod`),
     and `joint_fiducial` (`LSx 3D phys_mod + 5-bin L5_unwise_bright hybrid-cov`), with pairwise
     tensions (`CS vs 2x2pt`, `xi_p vs xi_m`, `3D vs 3x2pt`).
  2. 9-Bin Leave-One-Bin-Out (LOO) in Joint `3D + 5-bin 3x2pt`: all 9 bins (`L1..L5`, `S1..S4`)
     via exact MAP/Fisher, plus exact-NL MCMC on `drop_L5`, `drop_S4`, and any bin with
     `|Delta S_8|` or `|Delta Omega_m| > 1.0 sigma`.
  3. End-to-End Watershed Systematics Error Budget on 5-bin `L5_unwise_bright` Joint (`phys_mod`):
     - Intrinsic Alignments: `TATT` vs fiducial `NLA`
     - Baryonic feedback & small-scale cuts: `DMO` fixed (`log10 T_AGN = 7.305`), `BAHAMAS` fixed
       (`7.8`), wide baryon prior (`sigma = 1.0`), and `2x` wider `xi_pm` scale cuts (`5'/24'`)
     - MegaCam empirical chromatic PSF (Delta Burst 12/14): `uncorrected` vs `2col_tomo_local_ref`
     - Real-sky PSF ellipticity leakage (River 1 Wave 10): `coupled gs_0.4_smooth` vs
       `decoupled gs_0.4_smooth` vs `decoupled mcal_0.707`
     - Magnification (`alpha_5` marginalized vs fixed) & `LSx 3D` `k_max` (`0.15` vs `0.20` vs `0.22`)

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER prints, logs, returns, or writes unshifted real-data `(Omega_m, S_8, sigma_8)`.
  - Every JSON and NPZ output is strictly zero-centered relative to `joint_fiducial`
    (`|mean(ref)| < 1e-12`), and all `_tmp_w10_*` files are deleted immediately after merge.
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
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om, _tension_2d  # noqa: E402
from wave8_nonlinear_3d_joint_validation import _pack_raw_fit_for_stage  # noqa: E402
from wave9_kmax_forensics import build_3d_bundle_flex, solve_exact_map_and_fisher  # noqa: E402
from wave10_systematics_templates import (  # noqa: E402
    assemble_keep_2d,
    build_base_masks_2d,
    build_chromatic_psf_template_2d,
    build_loo_masks_2d,
    build_probe_split_masks_2d,
    build_psf_leakage_template_2d,
    pin_uncoupled_nuisances_2d,
)

EXPECTED_BLIND_SHA256 = "b82796449dfc760e"
LOO_BINS_ALL = ("L1", "L2", "L3", "L4", "L5", "S1", "S2", "S3", "S4")


def load_base_5bin_hybrid_2d(cfg: dict) -> dict[str, Any]:
    """Load frozen re-blinded 5-bin `L5_unwise_bright` hybrid-cov + LSx 2D base products ONCE."""
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    prod_stem = "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded"
    stamp_fr = json.loads((DATA_DIR / f"{prod_stem}.stamp.json").read_text())
    require_blind_stamp(stamp_fr)
    if stamp_lsx["BLIND_SHA256"] != stamp_fr["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch between LSx and 5-bin L5_unwise_bright!")
    if stamp_fr["BLIND_SHA256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Unexpected blind SHA256: {stamp_fr['BLIND_SHA256']}")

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

    fid = cfg["fiducial_cosmology"]
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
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
    y_2d_full = np.concatenate(
        [
            dv_lsx["xi_p"].reshape(-1),
            dv_lsx["xi_m"].reshape(-1),
            dv_lsx["gt"].reshape(-1),
            dv_lsx["w"].reshape(-1),
            dv_fr["gt"].reshape(-1),
            dv_fr["w"].reshape(-1),
        ]
    )
    masks_lsx_base, masks_fr_base = build_base_masks_2d(eng_lsx, eng_fr, cfg, cs_scale_factor=1.0)
    return {
        "stamp": stamp_fr,
        "eng_lsx": eng_lsx,
        "eng_fr": eng_fr,
        "cov2d_info": cov2d_info,
        "y_2d_full": y_2d_full,
        "masks_lsx_base": masks_lsx_base,
        "masks_fr_base": masks_fr_base,
    }


def slice_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    masks_lsx_sub: dict[str, np.ndarray],
    masks_fr_sub: dict[str, np.ndarray],
    *,
    use_tatt: bool = False,
    marg_alpha_fr_bins: tuple[int, ...] = (),
    log10_T_AGN_prior: tuple[float, float, float, float] | None = None,
    dy_2d_sub: np.ndarray | None = None,
    pin_uncoupled: bool = True,
) -> dict[str, Any]:
    """Slice a 2D sub-problem (mask, covariance, priors, JIT predictors) from `base2d`."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    keep_2d = assemble_keep_2d(masks_lsx_sub, masks_fr_sub)
    y_2d = base2d["y_2d_full"][keep_2d].copy()
    if dy_2d_sub is not None:
        if len(dy_2d_sub) != len(y_2d):
            raise ValueError(f"Template length {len(dy_2d_sub)} != y_2d length {len(y_2d)}")
        y_2d = y_2d + np.asarray(dy_2d_sub, dtype=np.float64)

    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)
    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_multitracer_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        use_eft=True,
        marg_alpha_fr_bins=marg_alpha_fr_bins,
        use_tatt=use_tatt,
        log10_T_AGN_prior=log10_T_AGN_prior,
    )
    pinned: list[str] = []
    if pin_uncoupled:
        pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_2d(
            pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, masks_lsx_sub, masks_fr_sub
        )
    pred_2d_jit, make_tab_2d = build_jit_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_2d, pnames_2d, cfg
    )
    return {
        "eng_lsx": eng_lsx,
        "eng_fr": eng_fr,
        "cov2d_info": base2d["cov2d_info"],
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
        "pinned_nuisances": pinned,
        "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d,
    }


def assemble_joint_problem(
    b2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
) -> dict[str, Any]:
    """Assemble exact-NL Joint 2D + LSx 3D problem with physical `nbody_ssc` 2D x 3D cross-cov."""
    pnames_j = b2d["pnames_2d"] + b3d["pnames_3d_nuis"]
    pmean_j = {**b2d["pmean_2d"], **b3d["pmean_3d_nuis"]}
    psig_j = {**b2d["psig_2d"], **b3d["psig_3d_nuis"]}
    lo_j = np.concatenate([b2d["lo_2d"], b3d["lo_3d_nuis"]])
    hi_j = np.concatenate([b2d["hi_2d"], b3d["hi_3d_nuis"]])
    y_j = np.concatenate([b2d["y_2d"], b3d["y_3d"]])

    C_23, m_x = build_2d_3d_crosscov_block(
        b2d["eng_lsx"], b2d["eng_fr"], b2d["cov2d_info"], b2d["keep_2d"],
        b3d["cal_blocks"], cfg,
        area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
        nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
        include_ssc=True,
    )
    _, C_inv_j, cov_diag = assemble_joint_2d3d_covariance(b2d["C_2d"], b3d["C_3d"], C_23, lw_2d_lam=0.02)
    cov_meta = {"mode": "nbody_ssc", **m_x, **cov_diag}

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

    return {
        "pnames": pnames_j,
        "pmean": pmean_j,
        "psig": psig_j,
        "lo": lo_j,
        "hi": hi_j,
        "y": y_j,
        "C_inv": C_inv_j,
        "cov_meta": cov_meta,
        "pred_jit": pred_j_jit,
        "make_grad": make_grad_j,
    }


def _pack_map_entry(
    m: dict[str, Any],
    om_ref: float,
    s8_ref: float,
    sig_om_ref: float,
    sig_s8_ref: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly zero-center a MAP+Fisher entry relative to `(om_ref, s8_ref)` (ZERO absolute values)."""
    dOm = float(m["th_map"][0] - om_ref)
    dS8 = float(m["th_map"][1] - s8_ref)
    out: dict[str, Any] = {
        "dS8_map": round(dS8, 6),
        "dOm_map": round(dOm, 6),
        "dS8_sigma_ref": round(dS8 / max(sig_s8_ref, 1e-8), 4),
        "dOm_sigma_ref": round(dOm / max(sig_om_ref, 1e-8), 4),
        "sigma_S8_fisher": round(float(m["sigma_S8"]), 5),
        "sigma_Om_fisher": round(float(m["sigma_Om"]), 5),
        "fom_fisher": round(float(m["fom_fisher"]), 1),
        "chi2_map": round(float(m["chi2_map"]), 2),
        "n_pts": int(m["n_pts"]),
        "n_eff": round(float(m["n_eff"]), 2),
        "dof_eff": round(float(m["dof_eff"]), 2),
        "rchi2": round(float(m["rchi2"]), 4),
        "pte": round(float(m["pte"]), 4),
    }
    if extra:
        out.update(extra)
    return out


def _build_all_sys_templates(base2d: dict[str, Any], cfg: dict) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Build all 5 Watershed systematic injection templates on the fiducial 5-bin 2D mask."""
    keep_fid = assemble_keep_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"])
    eng_lsx, eng_fr = base2d["eng_lsx"], base2d["eng_fr"]
    return {
        "chrom_psf_uncorrected": build_chromatic_psf_template_2d(
            eng_lsx, eng_fr, keep_fid, cfg, variant="uncorrected"
        ),
        "chrom_psf_2color": build_chromatic_psf_template_2d(
            eng_lsx, eng_fr, keep_fid, cfg, variant="2col_tomo_local_ref"
        ),
        "psf_leak_coupled_gs": build_psf_leakage_template_2d(
            eng_lsx, eng_fr, keep_fid,
            arm_budget_key="static_res_rbf__coupled_round_det",
            arm_summary_key="real_uberseg__static_res_rbf__coupled_round",
            estimator="gs_0.4_smooth",
        ),
        "psf_leak_decoupled_gs": build_psf_leakage_template_2d(
            eng_lsx, eng_fr, keep_fid,
            arm_budget_key="static_res_rbf__decoupled_indep",
            arm_summary_key="real_uberseg__static_res_rbf__decoupled_indep",
            estimator="gs_0.4_smooth",
        ),
        "psf_leak_mcal_0707": build_psf_leakage_template_2d(
            eng_lsx, eng_fr, keep_fid,
            arm_budget_key="static_res_rbf__decoupled_indep",
            arm_summary_key="real_uberseg__static_res_rbf__decoupled_indep",
            estimator="mcal_0.707",
        ),
    }


def run_map_scan(cfg: dict, t0: float) -> None:
    """Cheap-first exact-NL MAP + Fisher scan across all 7 probe splits, 9 LOO bins, and 13 systematics."""
    log("=== WAVE 10 PART 1: Cheap-First Exact-NL MAP + Fisher Scan ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")
    if b3d_k20["stamp"]["BLIND_SHA256"] != stamp["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch between 2D and LSx 3D!")

    # Reference fiducial: Joint 5-bin L5_unwise_bright + LSx 3D (k<=0.20, phys_mod)
    log("  [REF] Solving exact MAP+Fisher for Joint 5-bin L5_unwise_bright (phys_mod)...", t0)
    b2d_fid = slice_2d_problem(base2d, cfg, base2d["masks_lsx_base"], base2d["masks_fr_base"])
    j_fid = assemble_joint_problem(b2d_fid, b3d_k20, cfg)
    m_fid = solve_exact_map_and_fisher(
        j_fid["y"], j_fid["C_inv"], j_fid["pred_jit"],
        j_fid["pnames"], j_fid["pmean"], j_fid["psig"], j_fid["lo"], j_fid["hi"],
        n_gn=8,
    )
    om_ref = float(m_fid["th_map"][0])
    s8_ref = float(m_fid["th_map"][1])
    sig_om_ref = float(m_fid["sigma_Om"])
    sig_s8_ref = float(m_fid["sigma_S8"])
    init_fid_map = dict(zip(j_fid["pnames"], m_fid["th_map"].tolist()))
    log(
        f"  [REF] chi2/dof={m_fid['rchi2']:.3f} ({m_fid['n_pts']} pts), "
        f"sig(S8)={sig_s8_ref:.5f}, sig(Om)={sig_om_ref:.5f}, FoM={m_fid['fom_fisher']:.1f}",
        t0,
    )

    probe_splits_map: dict[str, Any] = {
        "joint_fiducial": _pack_map_entry(
            m_fid, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
            {"probe": "Joint LSx 3D (phys_mod) + 5-bin L5_unwise_bright 3x2pt"},
        )
    }

    # 1) Probe splits
    for sp_name in ("xi_p", "xi_m", "cs", "2x2pt", "3x2pt"):
        log(f"  [PROBE] MAP+Fisher: {sp_name}...", t0)
        ml_s, mf_s = build_probe_split_masks_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"], sp_name)
        b2d_s = slice_2d_problem(base2d, cfg, ml_s, mf_s)
        init_s = {k: init_fid_map[k] for k in b2d_s["pnames_2d"] if k in init_fid_map}
        m_s = solve_exact_map_and_fisher(
            b2d_s["y_2d"], b2d_s["C_inv_2d"], b2d_s["pred_2d_jit"],
            b2d_s["pnames_2d"], b2d_s["pmean_2d"], b2d_s["psig_2d"], b2d_s["lo_2d"], b2d_s["hi_2d"],
            init_center=init_s, n_gn=8,
        )
        probe_splits_map[sp_name] = _pack_map_entry(
            m_s, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
            {"probe": f"2D split: {sp_name}", "n_pinned": len(b2d_s["pinned_nuisances"])},
        )
        log(
            f"    -> {sp_name}: dS8={probe_splits_map[sp_name]['dS8_sigma_ref']:+.2f}s_ref, "
            f"dOm={probe_splits_map[sp_name]['dOm_sigma_ref']:+.2f}s_ref, "
            f"rchi2={m_s['rchi2']:.3f}, FoM={m_s['fom_fisher']:.1f}",
            t0,
        )

    log("  [PROBE] MAP+Fisher: lsx3d (phys_mod)...", t0)
    init_3d = {k: init_fid_map[k] for k in b3d_k20["pnames_3d"] if k in init_fid_map}
    m_3d = solve_exact_map_and_fisher(
        b3d_k20["y_3d"], b3d_k20["C_inv_3d"], b3d_k20["pred_3d_jit"],
        b3d_k20["pnames_3d"], b3d_k20["pmean_3d"], b3d_k20["psig_3d"], b3d_k20["lo_3d"], b3d_k20["hi_3d"],
        init_center=init_3d, n_gn=8,
    )
    probe_splits_map["lsx3d"] = _pack_map_entry(
        m_3d, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
        {"probe": "LSx 3D-only (k<=0.20, phys_mod)"},
    )
    log(
        f"    -> lsx3d: dS8={probe_splits_map['lsx3d']['dS8_sigma_ref']:+.2f}s_ref, "
        f"dOm={probe_splits_map['lsx3d']['dOm_sigma_ref']:+.2f}s_ref, "
        f"rchi2={m_3d['rchi2']:.3f}, FoM={m_3d['fom_fisher']:.1f}",
        t0,
    )

    # 2) 9-bin LOO in Joint 3D + 5-bin 3x2pt
    loo_map: dict[str, Any] = {}
    loo_triggered_gt_1sigma: list[str] = []
    for b_drop in LOO_BINS_ALL:
        log(f"  [LOO] MAP+Fisher: drop_{b_drop}...", t0)
        ml_l, mf_l = build_loo_masks_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"], b_drop)
        b2d_l = slice_2d_problem(base2d, cfg, ml_l, mf_l)
        j_l = assemble_joint_problem(b2d_l, b3d_k20, cfg)
        m_l = solve_exact_map_and_fisher(
            j_l["y"], j_l["C_inv"], j_l["pred_jit"],
            j_l["pnames"], j_l["pmean"], j_l["psig"], j_l["lo"], j_l["hi"],
            init_center=init_fid_map, n_gn=6,
        )
        entry = _pack_map_entry(
            m_l, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
            {"drop_bin": b_drop, "n_dropped": int(j_fid["y"].size - j_l["y"].size)},
        )
        loo_map[f"drop_{b_drop}"] = entry
        max_pull = max(abs(entry["dS8_sigma_ref"]), abs(entry["dOm_sigma_ref"]))
        if max_pull > 1.0:
            loo_triggered_gt_1sigma.append(b_drop)
        log(
            f"    -> drop_{b_drop} (-{entry['n_dropped']} pts): "
            f"dS8={entry['dS8_sigma_ref']:+.2f}s_ref, dOm={entry['dOm_sigma_ref']:+.2f}s_ref, "
            f"FoM={m_l['fom_fisher']:.1f}",
            t0,
        )

    # 3) Systematics MAP+Fisher sweep (13 variants)
    sys_map: dict[str, Any] = {}
    templates = _build_all_sys_templates(base2d, cfg)

    # 3a) Data-injection templates (reuse compiled j_fid predictor!)
    for t_name, (dy_2d, t_meta) in templates.items():
        log(f"  [SYS] MAP+Fisher injection: {t_name}...", t0)
        y_inj = j_fid["y"].copy()
        y_inj[: len(dy_2d)] = y_inj[: len(dy_2d)] + dy_2d
        m_t = solve_exact_map_and_fisher(
            y_inj, j_fid["C_inv"], j_fid["pred_jit"],
            j_fid["pnames"], j_fid["pmean"], j_fid["psig"], j_fid["lo"], j_fid["hi"],
            init_center=init_fid_map, n_gn=6,
        )
        sys_map[t_name] = _pack_map_entry(
            m_t, om_ref, s8_ref, sig_om_ref, sig_s8_ref, {"template_meta": t_meta}
        )
        log(
            f"    -> {t_name}: dS8={sys_map[t_name]['dS8_sigma_ref']:+.3f}s_ref, "
            f"dOm={sys_map[t_name]['dOm_sigma_ref']:+.3f}s_ref",
            t0,
        )

    # 3b) Model / prior / scale-cut / k_max variants
    model_specs: list[tuple[str, dict[str, Any]]] = [
        ("ia_tatt", {"use_tatt": True}),
        ("baryon_dmo_fixed", {"log10_T_AGN_prior": (7.305, 1e-3, 7.300, 7.310)}),
        ("baryon_fid_fixed", {"log10_T_AGN_prior": (7.800, 1e-3, 7.790, 7.810)}),
        ("baryon_wide_prior", {"log10_T_AGN_prior": (7.800, 1.0, 7.300, 8.300)}),
        ("cs_scale_cut_2x", {"cs_scale_factor": 2.0}),
        ("mag_alpha5_marg", {"marg_alpha_fr_bins": (4,)}),
        ("lsx3d_kmax_015", {"k_max": 0.15}),
        ("lsx3d_kmax_022", {"k_max": 0.22}),
    ]
    b3d_cache: dict[float, dict[str, Any]] = {0.20: b3d_k20}
    for s_name, kw in model_specs:
        log(f"  [SYS] MAP+Fisher model variant: {s_name}...", t0)
        km = float(kw.get("k_max", 0.20))
        if km not in b3d_cache:
            b3d_cache[km] = build_3d_bundle_flex(cfg, k_max=km, ells_fit=(0, 2), prior_preset="phys_mod")
        cs_fac = float(kw.get("cs_scale_factor", 1.0))
        if cs_fac != 1.0:
            ml_v, mf_v = build_base_masks_2d(base2d["eng_lsx"], base2d["eng_fr"], cfg, cs_scale_factor=cs_fac)
        else:
            ml_v, mf_v = base2d["masks_lsx_base"], base2d["masks_fr_base"]
        b2d_v = slice_2d_problem(
            base2d, cfg, ml_v, mf_v,
            use_tatt=bool(kw.get("use_tatt", False)),
            marg_alpha_fr_bins=tuple(kw.get("marg_alpha_fr_bins", ())),
            log10_T_AGN_prior=kw.get("log10_T_AGN_prior", None),
        )
        j_v = assemble_joint_problem(b2d_v, b3d_cache[km], cfg)
        init_v = dict(j_v["pmean"])
        for k, v in init_fid_map.items():
            if k in init_v and k != "log10_T_AGN":
                init_v[k] = v
        m_v = solve_exact_map_and_fisher(
            j_v["y"], j_v["C_inv"], j_v["pred_jit"],
            j_v["pnames"], j_v["pmean"], j_v["psig"], j_v["lo"], j_v["hi"],
            init_center=init_v, n_gn=6,
        )
        sys_map[s_name] = _pack_map_entry(
            m_v, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
            {"spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}},
        )
        log(
            f"    -> {s_name}: dS8={sys_map[s_name]['dS8_sigma_ref']:+.3f}s_ref, "
            f"dOm={sys_map[s_name]['dOm_sigma_ref']:+.3f}s_ref, FoM={m_v['fom_fisher']:.1f}",
            t0,
        )

    assert abs(probe_splits_map["joint_fiducial"]["dS8_map"]) < 1e-12
    assert abs(probe_splits_map["joint_fiducial"]["dOm_map"]) < 1e-12

    out = {
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "reference_frame": "zero_centered_at_joint_5bin_l5_bright_phys_mod_map",
        "elapsed_sec": round(time.time() - t0, 1),
        "loo_triggered_gt_1sigma": loo_triggered_gt_1sigma,
        "loo_exact_nl_targets": sorted(set(["L5", "S4"] + loo_triggered_gt_1sigma)),
        "probe_splits_map": probe_splits_map,
        "loo_9bin_map": loo_map,
        "systematics_map": sys_map,
    }
    out_path = DATA_DIR / "wave10_map_profile_scan.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(
        f"Saved strictly zero-centered MAP scan -> {out_path} "
        f"(LOO >1sigma triggers: {loo_triggered_gt_1sigma}; exact-NL LOO targets: {out['loo_exact_nl_targets']})",
        t0,
    )


def _save_stage_w10(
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
    (DATA_DIR / f"_tmp_w10_{stage_name}.json").write_text(json.dumps(summary_part, indent=2))
    npz_data = {
        f"{k}_cosmo_samples": np.asarray(v["res"]["samples"][:, :2], dtype=np.float64)
        for k, v in fits_dict.items()
    }
    np.savez_compressed(DATA_DIR / f"_tmp_w10_{stage_name}_chains.npz", **npz_data)


def run_stage_probes_loo(cfg: dict, t0: float, extra_loo: list[str] | None = None) -> None:
    """Stage A: Exact-NL JAX HMC/NUTS for all 7 probe splits + anchor/triggered LOO bins."""
    log("=== WAVE 10 STAGE A: Exact-NL Probe Splits & LOO Anchor/Trigger Chains ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")

    loo_targets = ["L5", "S4"]
    scan_path = DATA_DIR / "wave10_map_profile_scan.json"
    if scan_path.exists():
        scan = json.loads(scan_path.read_text())
        for b in scan.get("loo_triggered_gt_1sigma", []):
            if b not in loo_targets:
                loo_targets.append(b)
    if extra_loo:
        for b in extra_loo:
            if b not in loo_targets:
                loo_targets.append(b)
    log(f"  Exact-NL LOO targets: {loo_targets}", t0)

    fits: dict[str, dict[str, Any]] = {}

    # 1) Joint fiducial reference (5-bin L5_unwise_bright hybrid + LSx 3D phys_mod)
    log("  [1] Exact-NL: joint_fiducial...", t0)
    b2d_fid = slice_2d_problem(base2d, cfg, base2d["masks_lsx_base"], base2d["masks_fr_base"])
    j_fid = assemble_joint_problem(b2d_fid, b3d_k20, cfg)
    r_fid = run_exact_nonlinear_mcmc(
        j_fid["y"], j_fid["C_inv"], j_fid["pred_jit"],
        j_fid["pnames"], j_fid["pmean"], j_fid["psig"], j_fid["lo"], j_fid["hi"],
        seed=20261260, n_gn=6, n_chains=8, n_burn=80, n_steps=240, max_extra_rounds=6,
        make_grad_predict_jax=j_fid["make_grad"], rhat_target_max=1.0085,
    )
    fits["joint_fiducial"] = {
        "res": r_fid,
        "extra": {
            "category": "probe_split",
            "probe": "Joint LSx 3D (k<=0.20, phys_mod) + 5-bin L5_unwise_bright 3x2pt",
            "cov_diag": j_fid["cov_meta"],
        },
    }
    log(
        f"    -> joint_fiducial: rhat_max={r_fid['rhat_max']:.4f}, "
        f"nl_dchi2={r_fid['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_fid['samples'][:, :2]):.1f}",
        t0,
    )
    init_fid = r_fid["center"]

    # 2) All 5 2D probe splits: xi_p, xi_m, cs, 2x2pt, 3x2pt
    for idx_s, sp_name in enumerate(("xi_p", "xi_m", "cs", "2x2pt", "3x2pt"), start=2):
        log(f"  [{idx_s}] Exact-NL 2D split: {sp_name}...", t0)
        ml_s, mf_s = build_probe_split_masks_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"], sp_name)
        b2d_s = slice_2d_problem(base2d, cfg, ml_s, mf_s)
        init_s = {k: init_fid[k] for k in b2d_s["pnames_2d"] if k in init_fid}
        r_s = run_exact_nonlinear_mcmc(
            b2d_s["y_2d"], b2d_s["C_inv_2d"], b2d_s["pred_2d_jit"],
            b2d_s["pnames_2d"], b2d_s["pmean_2d"], b2d_s["psig_2d"], b2d_s["lo_2d"], b2d_s["hi_2d"],
            seed=20261260 + idx_s, n_gn=6, init_center=init_s, n_chains=8, n_burn=80, n_steps=240,
            max_extra_rounds=6, make_grad_predict_jax=b2d_s["make_tab_2d"], rhat_target_max=1.0085,
        )
        fits[f"probe_{sp_name}"] = {
            "res": r_s,
            "extra": {"category": "probe_split", "probe": f"2D {sp_name}-only"},
        }
        log(
            f"    -> probe_{sp_name}: rhat_max={r_s['rhat_max']:.4f}, "
            f"nl_dchi2={r_s['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_s['samples'][:, :2]):.1f}",
            t0,
        )

    # 3) LSx 3D-only (phys_mod)
    log("  [7] Exact-NL: lsx3d (phys_mod)...", t0)
    init_3d = {k: init_fid[k] for k in b3d_k20["pnames_3d"] if k in init_fid}
    r_3d = run_exact_nonlinear_mcmc(
        b3d_k20["y_3d"], b3d_k20["C_inv_3d"], b3d_k20["pred_3d_jit"],
        b3d_k20["pnames_3d"], b3d_k20["pmean_3d"], b3d_k20["psig_3d"], b3d_k20["lo_3d"], b3d_k20["hi_3d"],
        seed=20261267, n_gn=6, init_center=init_3d, n_chains=8, n_burn=80, n_steps=240,
        max_extra_rounds=6, make_grad_predict_jax=b3d_k20["make_grad_3d"], rhat_target_max=1.0085,
    )
    fits["probe_lsx3d"] = {
        "res": r_3d,
        "extra": {"category": "probe_split", "probe": "LSx 3D-only (k<=0.20, phys_mod)"},
    }
    log(
        f"    -> probe_lsx3d: rhat_max={r_3d['rhat_max']:.4f}, "
        f"nl_dchi2={r_3d['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_3d['samples'][:, :2]):.1f}",
        t0,
    )

    # 4) Exact-NL LOO anchor + triggered bins
    for idx_l, b_drop in enumerate(loo_targets):
        log(f"  [LOO {idx_l + 1}/{len(loo_targets)}] Exact-NL Joint drop_{b_drop}...", t0)
        ml_l, mf_l = build_loo_masks_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"], b_drop)
        b2d_l = slice_2d_problem(base2d, cfg, ml_l, mf_l)
        j_l = assemble_joint_problem(b2d_l, b3d_k20, cfg)
        r_l = run_exact_nonlinear_mcmc(
            j_l["y"], j_l["C_inv"], j_l["pred_jit"],
            j_l["pnames"], j_l["pmean"], j_l["psig"], j_l["lo"], j_l["hi"],
            seed=20261270 + idx_l, n_gn=6, init_center=init_fid, n_chains=8, n_burn=80, n_steps=240,
            max_extra_rounds=6, make_grad_predict_jax=j_l["make_grad"], rhat_target_max=1.0085,
        )
        fits[f"loo_drop_{b_drop}"] = {
            "res": r_l,
            "extra": {
                "category": "loo",
                "drop_bin": b_drop,
                "probe": f"Joint drop_{b_drop} (5-bin L5_unwise_bright + LSx 3D phys_mod)",
            },
        }
        log(
            f"    -> loo_drop_{b_drop}: rhat_max={r_l['rhat_max']:.4f}, "
            f"nl_dchi2={r_l['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_l['samples'][:, :2]):.1f}",
            t0,
        )

    _save_stage_w10("probes_loo", fits, {"loo_targets": loo_targets}, stamp)
    log("Stage A (probes_loo) complete.", t0)


def run_stage_systematics(cfg: dict, t0: float, subset: str = "all") -> None:
    """Stage B: Exact-NL JAX HMC/NUTS for the full Watershed Systematics Error Budget.

    Supports `subset in ('all', 'injections', 'models')` and saves incremental checkpoints
    after every chain so no work is ever lost.
    """
    log(f"=== WAVE 10 STAGE B ({subset}): Exact-NL Watershed Systematics Error Budget ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")

    # Build base Joint problem ONCE so all 5 template-injection chains reuse the exact same JIT!
    b2d_fid = slice_2d_problem(base2d, cfg, base2d["masks_lsx_base"], base2d["masks_fr_base"])
    j_fid = assemble_joint_problem(b2d_fid, b3d_k20, cfg)
    m_fid = solve_exact_map_and_fisher(
        j_fid["y"], j_fid["C_inv"], j_fid["pred_jit"],
        j_fid["pnames"], j_fid["pmean"], j_fid["psig"], j_fid["lo"], j_fid["hi"],
        n_gn=6,
    )
    init_fid = dict(zip(j_fid["pnames"], m_fid["th_map"].tolist()))

    stage_tag = "systematics" if subset == "all" else f"systematics_{subset}"
    fits: dict[str, dict[str, Any]] = {}
    templates = _build_all_sys_templates(base2d, cfg)

    # 1) Five template-injection chains sharing compiled `j_fid` (super fast!)
    if subset in ("all", "injections"):
        for idx_t, (t_name, (dy_2d, t_meta)) in enumerate(templates.items(), start=1):
            log(f"  [{idx_t}/12] Exact-NL injection: {t_name}...", t0)
            y_inj = j_fid["y"].copy()
            y_inj[: len(dy_2d)] = y_inj[: len(dy_2d)] + dy_2d
            r_t = run_exact_nonlinear_mcmc(
                y_inj, j_fid["C_inv"], j_fid["pred_jit"],
                j_fid["pnames"], j_fid["pmean"], j_fid["psig"], j_fid["lo"], j_fid["hi"],
                seed=20261280 + idx_t, n_gn=5, init_center=init_fid, n_chains=8, n_burn=80, n_steps=240,
                max_extra_rounds=6, make_grad_predict_jax=j_fid["make_grad"], rhat_target_max=1.0085,
            )
            fits[f"sys_{t_name}"] = {
                "res": r_t,
                "extra": {
                    "category": "systematic_injection",
                    "sys_key": t_name,
                    "template_meta": t_meta,
                },
            }
            log(
                f"    -> sys_{t_name}: rhat_max={r_t['rhat_max']:.4f}, "
                f"nl_dchi2={r_t['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_t['samples'][:, :2]):.1f}",
                t0,
            )
            _save_stage_w10(stage_tag, fits, {"n_systematics": len(fits), "subset": subset}, stamp)

    # 2) Seven model / prior / scale-cut / k_max chains
    if subset in ("all", "models"):
        model_specs: list[tuple[str, dict[str, Any]]] = [
            ("ia_tatt", {"use_tatt": True}),
            ("baryon_dmo_fixed", {"log10_T_AGN_prior": (7.305, 1e-3, 7.300, 7.310)}),
            ("baryon_wide_prior", {"log10_T_AGN_prior": (7.800, 1.0, 7.300, 8.300)}),
            ("cs_scale_cut_2x", {"cs_scale_factor": 2.0}),
            ("mag_alpha5_marg", {"marg_alpha_fr_bins": (4,)}),
            ("lsx3d_kmax_015", {"k_max": 0.15}),
            ("lsx3d_kmax_022", {"k_max": 0.22}),
        ]
        b3d_cache: dict[float, dict[str, Any]] = {0.20: b3d_k20}
        for idx_m, (s_name, kw) in enumerate(model_specs, start=6):
            log(f"  [{idx_m}/12] Exact-NL model systematic: {s_name}...", t0)
            km = float(kw.get("k_max", 0.20))
            if km not in b3d_cache:
                b3d_cache[km] = build_3d_bundle_flex(cfg, k_max=km, ells_fit=(0, 2), prior_preset="phys_mod")
            cs_fac = float(kw.get("cs_scale_factor", 1.0))
            if cs_fac != 1.0:
                ml_v, mf_v = build_base_masks_2d(base2d["eng_lsx"], base2d["eng_fr"], cfg, cs_scale_factor=cs_fac)
            else:
                ml_v, mf_v = base2d["masks_lsx_base"], base2d["masks_fr_base"]
            b2d_v = slice_2d_problem(
                base2d, cfg, ml_v, mf_v,
                use_tatt=bool(kw.get("use_tatt", False)),
                marg_alpha_fr_bins=tuple(kw.get("marg_alpha_fr_bins", ())),
                log10_T_AGN_prior=kw.get("log10_T_AGN_prior", None),
            )
            j_v = assemble_joint_problem(b2d_v, b3d_cache[km], cfg)
            init_v = dict(j_v["pmean"])
            for k, v in init_fid.items():
                if k in init_v and k != "log10_T_AGN":
                    init_v[k] = v
            r_v = run_exact_nonlinear_mcmc(
                j_v["y"], j_v["C_inv"], j_v["pred_jit"],
                j_v["pnames"], j_v["pmean"], j_v["psig"], j_v["lo"], j_v["hi"],
                seed=20261280 + idx_m, n_gn=6, init_center=init_v, n_chains=8, n_burn=80, n_steps=240,
                max_extra_rounds=6, make_grad_predict_jax=j_v["make_grad"], rhat_target_max=1.0085,
            )
            extra_v: dict[str, Any] = {
                "category": "systematic_model",
                "sys_key": s_name,
                "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
            }
            if s_name == "mag_alpha5_marg" and "alpha_fr_4" in r_v["pnames"]:
                i_a5 = r_v["pnames"].index("alpha_fr_4")
                extra_v["alpha_5_posterior"] = {
                    "mean": round(float(r_v["mean"][i_a5]), 4),
                    "std": round(float(r_v["std"][i_a5]), 4),
                    "prior_mean": round(float(j_v["pmean"]["alpha_fr_4"]), 4),
                    "prior_std": round(float(j_v["psig"]["alpha_fr_4"]), 4),
                }
            fits[f"sys_{s_name}"] = {"res": r_v, "extra": extra_v}
            log(
                f"    -> sys_{s_name}: rhat_max={r_v['rhat_max']:.4f}, "
                f"nl_dchi2={r_v['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_v['samples'][:, :2]):.1f}",
                t0,
            )
            _save_stage_w10(stage_tag, fits, {"n_systematics": len(fits), "subset": subset}, stamp)

    log(f"Stage B ({subset}) complete.", t0)


def merge_stages_w10(t0: float) -> None:
    """Merge Stages A + B + MAP scan, strictly zero-center at `joint_fiducial`, and clean `_tmp_w10_*`."""
    log("=== WAVE 10 MERGE: Zero-Centering, Pairwise Tensions & Systematics Scorecard ===", t0)
    stage_a = json.loads((DATA_DIR / "_tmp_w10_probes_loo.json").read_text())
    npz_a = np.load(DATA_DIR / "_tmp_w10_probes_loo_chains.npz")

    stage_b_files: list[tuple[Path, Path]] = []
    if (DATA_DIR / "_tmp_w10_systematics.json").exists():
        stage_b_files.append((DATA_DIR / "_tmp_w10_systematics.json", DATA_DIR / "_tmp_w10_systematics_chains.npz"))
    else:
        for sub in ("injections", "models"):
            stage_b_files.append(
                (DATA_DIR / f"_tmp_w10_systematics_{sub}.json", DATA_DIR / f"_tmp_w10_systematics_{sub}_chains.npz")
            )

    raw_fits = dict(stage_a["fits"])
    raw_samples: dict[str, np.ndarray] = {
        k: np.asarray(npz_a[f"{k}_cosmo_samples"], dtype=np.float64) for k in stage_a["fits"]
    }
    for jp, npzp in stage_b_files:
        sb = json.loads(jp.read_text())
        if stage_a["blind_sha256"] != sb["blind_sha256"]:
            raise RuntimeError(f"Blind SHA256 mismatch between Stage A and {jp.name}!")
        nb = np.load(npzp)
        for k, v in sb["fits"].items():
            raw_fits[k] = v
            raw_samples[k] = np.asarray(nb[f"{k}_cosmo_samples"], dtype=np.float64)

    # Zero-center strictly at `joint_fiducial`
    ref_key = "joint_fiducial"
    om_ref = float(np.mean(raw_samples[ref_key][:, 0]))
    s8_ref = float(np.mean(raw_samples[ref_key][:, 1]))
    sig_om_ref = float(raw_fits[ref_key]["sigma_Om"])
    sig_s8_ref = float(raw_fits[ref_key]["sigma_S8"])
    fom_ref = float(raw_fits[ref_key]["fom_S8_Om"])

    zc_fits: dict[str, Any] = {}
    zc_npz: dict[str, np.ndarray] = {}
    for k, f in raw_fits.items():
        s = raw_samples[k]
        d_om = float(np.mean(s[:, 0]) - om_ref)
        d_s8 = float(np.mean(s[:, 1]) - s8_ref)
        entry = {kk: vv for kk, vv in f.items() if kk not in ("mean_Om_raw", "mean_S8_raw")}
        entry["dS8"] = round(d_s8, 5)
        entry["dOm"] = round(d_om, 5)
        entry["dS8_sigma_ref"] = round(d_s8 / max(sig_s8_ref, 1e-8), 4)
        entry["dOm_sigma_ref"] = round(d_om / max(sig_om_ref, 1e-8), 4)
        entry["fom_ratio_vs_fid"] = round(float(f["fom_S8_Om"]) / max(fom_ref, 1e-8), 4)
        zc_fits[k] = entry

        s_zc = np.column_stack([s[:, 0] - om_ref, s[:, 1] - s8_ref])
        zc_npz[f"{k}_dOm_dS8"] = s_zc

    # Hard Blinding Wall self-check
    ref_mean = np.mean(zc_npz[f"{ref_key}_dOm_dS8"], axis=0)
    assert abs(float(ref_mean[0])) < 1e-12, f"Blinding zero-center failure on Om: {ref_mean[0]}"
    assert abs(float(ref_mean[1])) < 1e-12, f"Blinding zero-center failure on S8: {ref_mean[1]}"

    # Pairwise probe tensions (exact 2D Gaussian-approx tension on strictly zero-centered chains)
    def _res_view(arr: np.ndarray) -> dict[str, np.ndarray]:
        return {"mean": np.mean(arr, axis=0), "samples": arr}

    pairwise_tensions = {
        "cs_vs_2x2pt": _tension_2d(
            _res_view(zc_npz["probe_cs_dOm_dS8"]), _res_view(zc_npz["probe_2x2pt_dOm_dS8"])
        ),
        "xip_vs_xim": _tension_2d(
            _res_view(zc_npz["probe_xi_p_dOm_dS8"]), _res_view(zc_npz["probe_xi_m_dOm_dS8"])
        ),
        "lsx3d_vs_3x2pt": _tension_2d(
            _res_view(zc_npz["probe_lsx3d_dOm_dS8"]), _res_view(zc_npz["probe_3x2pt_dOm_dS8"])
        ),
    }

    # Build unified Pre-Unblinding Systematics Scorecard (vs 0.3 sigma budget)
    scorecard_order = [
        ("sys_ia_tatt", "IA: TATT vs NLA", "Astrophysics"),
        ("sys_baryon_dmo_fixed", "Baryons: DMO fixed vs marginalized", "Astrophysics"),
        ("sys_baryon_wide_prior", "Baryons: wide log10 T_AGN prior", "Astrophysics"),
        ("sys_cs_scale_cut_2x", "Shear scale cuts: 2x wider theta_min", "Astrophysics"),
        ("sys_chrom_psf_uncorrected", "Chromatic PSF: uncorrected (Burst 12)", "PSF / Shear"),
        ("sys_chrom_psf_2color", "Chromatic PSF: 2-color corrected (Burst 12/14)", "PSF / Shear"),
        ("sys_psf_leak_coupled_gs", "PSF leakage: coupled gs_0.4_smooth (R1W10)", "PSF / Shear"),
        ("sys_psf_leak_decoupled_gs", "PSF leakage: decoupled gs_0.4_smooth (R1W10)", "PSF / Shear"),
        ("sys_psf_leak_mcal_0707", "PSF leakage: decoupled mcal_0.707 (R1W10)", "PSF / Shear"),
        ("sys_mag_alpha5_marg", "Magnification: alpha_5 marginalized", "Lenses / 3D"),
        ("sys_lsx3d_kmax_015", "LSx 3D scale cut: k_max = 0.15 h/Mpc", "Lenses / 3D"),
        ("sys_lsx3d_kmax_022", "LSx 3D scale cut: k_max = 0.22 h/Mpc", "Lenses / 3D"),
    ]
    scorecard = []
    for key, label, group in scorecard_order:
        if key not in zc_fits:
            continue
        f = zc_fits[key]
        ds8_s = float(f["dS8_sigma_ref"])
        dom_s = float(f["dOm_sigma_ref"])
        max_abs = max(abs(ds8_s), abs(dom_s))
        scorecard.append(
            {
                "key": key,
                "label": label,
                "group": group,
                "dS8": f["dS8"],
                "dOm": f["dOm"],
                "dS8_sigma": round(ds8_s, 3),
                "dOm_sigma": round(dom_s, 3),
                "max_abs_sigma": round(max_abs, 3),
                "within_0p3_sigma": bool(max_abs <= 0.30),
                "fom_S8_Om": f["fom_S8_Om"],
                "fom_pct_change": round(100.0 * (float(f["fom_S8_Om"]) / fom_ref - 1.0), 2),
                "rhat_max": f["rhat_max"],
                "nl_check_max_dchi2": f["nl_check_max_dchi2"],
            }
        )

    # Load MAP scan summary for full 9-bin LOO table
    scan_path = DATA_DIR / "wave10_map_profile_scan.json"
    map_scan_data = json.loads(scan_path.read_text()) if scan_path.exists() else {}

    all_rhat_cosmo_ok = all(max(f["rhat_cosmo"]) < 1.01 for f in zc_fits.values())
    all_rhat_max_ok = all(float(f["rhat_max"]) < 1.01 for f in zc_fits.values())
    all_nl_ok = all(float(f["nl_check_max_dchi2"]) < 1e-11 for f in zc_fits.values())

    final_summary = {
        "blind_id": stage_a["blind_id"],
        "blind_sha256": stage_a["blind_sha256"],
        "blind_mode": stage_a["blind_mode"],
        "reference_frame": "zero_centered_at_joint_5bin_l5_bright_phys_mod",
        "ref_zero_center_abs_mean": [float(abs(ref_mean[0])), float(abs(ref_mean[1]))],
        "fiducial_stats": {
            "sigma_S8": sig_s8_ref,
            "sigma_Om": sig_om_ref,
            "fom_S8_Om": fom_ref,
            "chi2_map": zc_fits[ref_key]["chi2_map"],
            "n_pts": zc_fits[ref_key]["n_pts"],
            "dof_eff": zc_fits[ref_key]["dof_eff"],
            "rchi2": zc_fits[ref_key]["rchi2"],
            "rhat_max": zc_fits[ref_key]["rhat_max"],
        },
        "all_rhat_cosmo_lt_1p01": all_rhat_cosmo_ok,
        "all_rhat_max_lt_1p01": all_rhat_max_ok,
        "all_nl_dchi2_lt_1e11": all_nl_ok,
        "pairwise_probe_tensions": pairwise_tensions,
        "loo_9bin_map_summary": map_scan_data.get("loo_9bin_map", {}),
        "loo_exact_nl_targets": stage_a["meta"].get("loo_targets", []),
        "systematics_scorecard": scorecard,
        "fits": zc_fits,
    }

    out_json = DATA_DIR / "wave10_preunblinding_systematics_budget.json"
    out_npz = CHAIN_DIR / "wave10_preunblinding_chains_zero_centered.npz"
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_summary, indent=2))
    np.savez_compressed(out_npz, **zc_npz)

    # Delete all temporary stage files immediately after merge!
    for tmp in (
        DATA_DIR / "_tmp_w10_probes_loo.json",
        DATA_DIR / "_tmp_w10_probes_loo_chains.npz",
        DATA_DIR / "_tmp_w10_systematics.json",
        DATA_DIR / "_tmp_w10_systematics_chains.npz",
        DATA_DIR / "_tmp_w10_systematics_injections.json",
        DATA_DIR / "_tmp_w10_systematics_injections_chains.npz",
        DATA_DIR / "_tmp_w10_systematics_models.json",
        DATA_DIR / "_tmp_w10_systematics_models_chains.npz",
    ):
        if tmp.exists():
            tmp.unlink()

    log(f"Saved strictly zero-centered final JSON -> {out_json}", t0)
    log(f"Saved strictly zero-centered chains NPZ -> {out_npz}", t0)
    log(
        f"Gates: rhat_cosmo<1.01={all_rhat_cosmo_ok}, rhat_max<1.01={all_rhat_max_ok}, "
        f"nl_dchi2<1e-11={all_nl_ok}, ref_mean={final_summary['ref_zero_center_abs_mean']}",
        t0,
    )


def run_patch_probes(cfg: dict, t0: float, only_xim: bool = False) -> None:
    """Patch `probe_xi_m` (and optionally `probe_lsx3d`) in `_tmp_w10_probes_loo`."""
    log("=== WAVE 10 PATCH: Converge `probe_xi_m` (and `probe_lsx3d`) to rhat_max < 1.01 ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)

    stage_path = DATA_DIR / "_tmp_w10_probes_loo.json"
    npz_path = DATA_DIR / "_tmp_w10_probes_loo_chains.npz"
    stage_a = json.loads(stage_path.read_text())
    npz_old = dict(np.load(npz_path))

    # 1) probe_xi_m: interior-conditioned logit-HMC (fixes boundary-wall mass-matrix blow-up)
    log("  [PATCH 1/2] Exact-NL 2D split: xi_m (interior logit precond, n_burn=120, n_steps=280)...", t0)
    ml_s, mf_s = build_probe_split_masks_2d(base2d["masks_lsx_base"], base2d["masks_fr_base"], "xi_m")
    b2d_s = slice_2d_problem(base2d, cfg, ml_s, mf_s)
    r_xim = run_exact_nonlinear_mcmc(
        b2d_s["y_2d"], b2d_s["C_inv_2d"], b2d_s["pred_2d_jit"],
        b2d_s["pnames_2d"], b2d_s["pmean_2d"], b2d_s["psig_2d"], b2d_s["lo_2d"], b2d_s["hi_2d"],
        seed=20261293, n_gn=8, init_center=None, n_chains=8, n_burn=120, n_steps=280,
        max_extra_rounds=8, n_leapfrog=6, make_grad_predict_jax=b2d_s["make_tab_2d"], rhat_target_max=1.0085,
    )
    log(
        f"    -> probe_xi_m: rhat_max={r_xim['rhat_max']:.4f}, "
        f"nl_dchi2={r_xim['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_xim['samples'][:, :2]):.1f}",
        t0,
    )
    stage_a["fits"]["probe_xi_m"] = _pack_raw_fit_for_stage(
        r_xim, {"category": "probe_split", "probe": "2D xi_m-only"}
    )
    npz_old["probe_xi_m_cosmo_samples"] = np.asarray(r_xim["samples"][:, :2], dtype=np.float64)

    if not only_xim:
        b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")
        log("  [PATCH 2/2] Exact-NL: lsx3d (phys_mod, n_burn=160, n_steps=400)...", t0)
        r_3d = run_exact_nonlinear_mcmc(
            b3d_k20["y_3d"], b3d_k20["C_inv_3d"], b3d_k20["pred_3d_jit"],
            b3d_k20["pnames_3d"], b3d_k20["pmean_3d"], b3d_k20["psig_3d"], b3d_k20["lo_3d"], b3d_k20["hi_3d"],
            seed=20261292, n_gn=6, init_center=None, n_chains=8, n_burn=160, n_steps=400,
            max_extra_rounds=10, make_grad_predict_jax=b3d_k20["make_grad_3d"], rhat_target_max=1.0085,
        )
        log(
            f"    -> probe_lsx3d: rhat_max={r_3d['rhat_max']:.4f}, "
            f"nl_dchi2={r_3d['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_3d['samples'][:, :2]):.1f}",
            t0,
        )
        stage_a["fits"]["probe_lsx3d"] = _pack_raw_fit_for_stage(
            r_3d, {"category": "probe_split", "probe": "LSx 3D-only (k<=0.20, phys_mod)"}
        )
        npz_old["probe_lsx3d_cosmo_samples"] = np.asarray(r_3d["samples"][:, :2], dtype=np.float64)

    stage_path.write_text(json.dumps(stage_a, indent=2))
    np.savez_compressed(npz_path, **npz_old)
    log("Patched `_tmp_w10_probes_loo.{json,_chains.npz}` complete.", t0)


def run_patch_kmax015(cfg: dict, t0: float) -> None:
    """Patch only `sys_lsx3d_kmax_015` in `_tmp_w10_systematics_models` with interior logit precond."""
    log("=== WAVE 10 PATCH: Converge `sys_lsx3d_kmax_015` to rhat_max < 1.01 ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    b3d_k15 = build_3d_bundle_flex(cfg, k_max=0.15, ells_fit=(0, 2), prior_preset="phys_mod")
    b2d_fid = slice_2d_problem(base2d, cfg, base2d["masks_lsx_base"], base2d["masks_fr_base"])
    j_v = assemble_joint_problem(b2d_fid, b3d_k15, cfg)

    r_v = run_exact_nonlinear_mcmc(
        j_v["y"], j_v["C_inv"], j_v["pred_jit"],
        j_v["pnames"], j_v["pmean"], j_v["psig"], j_v["lo"], j_v["hi"],
        seed=20261299, n_gn=6, init_center=None, n_chains=8, n_burn=140, n_steps=320,
        max_extra_rounds=8, make_grad_predict_jax=j_v["make_grad"], rhat_target_max=1.0085,
    )
    log(
        f"    -> sys_lsx3d_kmax_015: rhat_max={r_v['rhat_max']:.4f}, "
        f"nl_dchi2={r_v['nl_check_max_dchi2']:.2e}, FoM={_fom_s8_om(r_v['samples'][:, :2]):.1f}",
        t0,
    )
    stage_path = DATA_DIR / "_tmp_w10_systematics_models.json"
    npz_path = DATA_DIR / "_tmp_w10_systematics_models_chains.npz"
    sb = json.loads(stage_path.read_text())
    nb = dict(np.load(npz_path))
    sb["fits"]["sys_lsx3d_kmax_015"] = _pack_raw_fit_for_stage(
        r_v, {"category": "systematic_model", "sys_key": "lsx3d_kmax_015", "spec": {"k_max": 0.15}}
    )
    nb["sys_lsx3d_kmax_015_cosmo_samples"] = np.asarray(r_v["samples"][:, :2], dtype=np.float64)
    stage_path.write_text(json.dumps(sb, indent=2))
    np.savez_compressed(npz_path, **nb)
    log("Patched `sys_lsx3d_kmax_015` complete.", t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="River 4 Wave 10 Pre-Unblinding Systematics Budget")
    parser.add_argument(
        "--mode",
        choices=["map_scan", "stage_probes_loo", "stage_systematics", "patch_probes", "patch_kmax015", "merge"],
        required=True,
    )
    parser.add_argument("--extra-loo", nargs="*", default=None)
    parser.add_argument("--subset", choices=["all", "injections", "models"], default="all")
    parser.add_argument("--only-xim", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_analysis_config()

    if args.mode == "map_scan":
        run_map_scan(cfg, t0)
    elif args.mode == "stage_probes_loo":
        run_stage_probes_loo(cfg, t0, extra_loo=args.extra_loo)
    elif args.mode == "stage_systematics":
        run_stage_systematics(cfg, t0, subset=args.subset)
    elif args.mode == "patch_probes":
        run_patch_probes(cfg, t0, only_xim=args.only_xim)
    elif args.mode == "patch_kmax015":
        run_patch_kmax015(cfg, t0)
    elif args.mode == "merge":
        merge_stages_w10(t0)


if __name__ == "__main__":
    main()
