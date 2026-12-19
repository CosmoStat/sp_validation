#!/usr/bin/env python3
"""River 4 Wave 14 (Stage 2): Blinded Joint LSx 3D + UNIONS 3x2pt Pre-Unblinding X_lens-Gate Closure.

Propagates River 4 Wave 13's pre-unblinding gate options into the full blinded Joint
`LSx 3D + UNIONS 3x2pt` exact-NL production model (`nl_b1_b2_coev + dz_L + sz_L + alpha_5 +
baryons + phys_mod 3D EFT`, `R_min = (8, 6) Mpc/h`, `k_max = 0.20 h/Mpc`, physical `nbody_ssc`
2D x 3D cross-covariance, frozen re-blinded 5-bin hybrid-cov bundle `b82796449dfc760e`):

  - Opt 0:  Baseline 5-bin (`X_lens = 1`)
  - Opt B1: DES Y3-style global `X_lens` (primary recommendation)
  - Opt B2: Targeted `X_lens(L2, L3)` (`L1, L4, L5, LSx` pinned to 1)
  - Opt C:  `L1 + L4 + L5` clean `X_lens = 1` fallback (drop `L2, L3`)
  - Opt D:  (Optional / MAP+Fisher + HMC if triggered) Phot-ZP `w_sys`-mitigated `X_lens = 1`

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`).
  - NEVER touches `.blind_secret.json`, NEVER prints, logs, returns, or writes unshifted
    real-data `(omega_m, S_8, sigma_8)`. Even intermediate stage checkpoints are pre-centered
    against the deterministic `joint_opt0` MAP anchor computed in-memory!
  - Final exported JSON and NPZ are strictly zero-centered relative to `joint_opt0` mean
    (`|ref_mean| < 1e-12`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
)

ensure_narcissus_compat()

from exact_nonlinear_sampler import (  # noqa: E402
    build_jit_3d_exact_and_grad_predictors,
    run_exact_nonlinear_mcmc,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om  # noqa: E402
from wave9_kmax_forensics import build_3d_bundle_flex, solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    load_base_5bin_hybrid_2d,
)
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave11_nlbias_and_lens_nz_closure import (  # noqa: E402
    assemble_w11_joint_problem,
    extract_nuisance_calibration,
)
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_exact_and_table_predictors,
    build_w12_2d_param_spec,
    build_w12_subset_masks_2d,
    pin_uncoupled_nuisances_w12,
)
from wave13_xlens_forensics_model import sanitize_blinded_dict  # noqa: E402

FORBIDDEN = frozenset({"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"})


def build_w14_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    probe_split: str = "3x2pt",
    xlens_mode: str = "none",
    xlens_l2l3_only: bool = False,
    drop_l2l3: bool = False,
    w_fr_scale: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build Wave 14 2D problem compatible with `assemble_w11_joint_problem`."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, theta_max_lens_arcmin=100.0
    )
    ml_sub, mf_sub = build_w12_subset_masks_2d(ml_base, mf_base, probe_split=probe_split)

    if drop_l2l3:
        mf_sub["w"][1:3, :] = False
        mf_sub["gt"][1:3, :, :] = False

    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_full = np.asarray(base2d["y_2d_full"], dtype=np.float64).copy()
    if w_fr_scale is not None:
        # w_fr sits at the tail of y_2d_full: last 5 * n_th entries (5 lens bins x 20 theta)
        n_th = len(eng_fr.theta_arcmin)
        n_w_fr = 5 * n_th
        w_scale_flat = np.asarray(w_fr_scale, dtype=np.float64).reshape(n_w_fr)
        y_full[-n_w_fr:] = y_full[-n_w_fr:] * w_scale_flat

    y_2d = y_full[keep_2d]
    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode="nl_b1_b2_coev",
        lens_nz_mode="dz_stretch",
        marg_alpha_fr_bins=(4,),
        xlens_mode=xlens_mode,
    )
    pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_w12(
        pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, ml_sub, mf_sub
    )
    pinned_set = set(pinned)

    if xlens_l2l3_only and xlens_mode == "per_bin":
        for kn in ("X_lens_lsx", "X_lens_fr_0", "X_lens_fr_3", "X_lens_fr_4"):
            if kn in pmean_2d:
                idx = pnames_2d.index(kn)
                pmean_2d[kn] = 1.0
                psig_2d[kn] = 1e-4
                lo_2d[idx] = 0.999
                hi_2d[idx] = 1.001
                pinned_set.add(kn)

    pred_2d_jit, make_tab_2d = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_2d, pnames_2d, cfg, bias_mode="nl_b1_b2_coev"
    )
    n_counts = {
        "n_xi_p": int(np.sum(ml_sub["xi_p"])),
        "n_xi_m": int(np.sum(ml_sub["xi_m"])),
        "n_gt_lsx": int(np.sum(ml_sub["gt"])),
        "n_gt_fr": int(np.sum(mf_sub["gt"])),
        "n_w_fr": int(np.sum(mf_sub["w"])),
        "n_2d_total": int(np.sum(keep_2d)),
    }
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
        "pinned": pinned_set,
        "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d,
        "n_counts": n_counts,
    }


def build_w14_3d_only_problem(b3d: dict[str, Any], cfg: dict) -> dict[str, Any]:
    """Build exact-NL LSx 3D-only problem (k_max=0.20, phys_mod)."""
    pnames = ["omega_m", "S_8"] + list(b3d["pnames_3d_nuis"])
    fid = cfg["fiducial_cosmology"]
    pmean = {"omega_m": float(fid["omega_m"]), "S_8": float(fid["S_8"]), **b3d["pmean_3d_nuis"]}
    psig = {"omega_m": 0.15, "S_8": 0.15, **b3d["psig_3d_nuis"]}
    lo = np.concatenate([[0.15, 0.55], b3d["lo_3d_nuis"]])
    hi = np.concatenate([[0.50, 1.05], b3d["hi_3d_nuis"]])
    pred_3d, make_grad_3d = build_jit_3d_exact_and_grad_predictors(
        b3d["cal_blocks"], pnames, cfg, photoz_model="lorentzian"
    )
    return {
        "y": b3d["y_3d"],
        "C_inv": b3d["C_inv_3d"],
        "pred_jit": pred_3d,
        "make_grad": make_grad_3d,
        "pnames": pnames,
        "pmean": pmean,
        "psig": psig,
        "lo": lo,
        "hi": hi,
        "pinned": set(),
        "n_data": int(len(b3d["y_3d"])),
    }


def load_opt_d_w_scale() -> np.ndarray | None:
    """Load photzp_locus_35 w_after/w_before ratio per bin from Stage 1 if available."""
    p = DATA_DIR / "wave14_photzp_wsys_forensics.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    ws = d.get("wsys_retraining", {})
    ratios = np.ones((5, 20), dtype=np.float64)
    for k in range(4):
        bname = f"L{k+1}"
        if bname in ws and "w_ratio_loc35_over_base" in ws[bname]:
            r = np.asarray(ws[bname]["w_ratio_loc35_over_base"], dtype=np.float64)
            if r.size == 20:
                ratios[k] = np.clip(r, 0.4, 2.0)
    return ratios


def compute_probe_tension(samples_a: np.ndarray, samples_b: np.ndarray) -> dict[str, float]:
    """Compute 2D (Om, S8) and 1D S8 tension between two zero-centered posterior chains."""
    mu_a = np.mean(samples_a, axis=0)
    mu_b = np.mean(samples_b, axis=0)
    cov_a = np.cov(samples_a.T)
    cov_b = np.cov(samples_b.T)
    diff = mu_a - mu_b
    c2 = float(diff @ np.linalg.solve(cov_a + cov_b, diff))
    pte = float(chi2_dist.sf(c2, 2))
    sig_2d = float(norm.isf(max(pte, 1e-300) / 2.0))
    diff_s8 = float(diff[1])
    sig_s8 = float(np.sqrt(cov_a[1, 1] + cov_b[1, 1]))
    z_s8 = abs(diff_s8) / max(sig_s8, 1e-12)
    return {
        "chi2_2d": round(c2, 4),
        "pte_2d": round(pte, 6),
        "sigma_2d": round(sig_2d, 3),
        "delta_s8": round(diff_s8, 5),
        "sigma_s8_1d": round(z_s8, 3),
    }


def _pack_prob(p2d_or_j: dict[str, Any], is_joint: bool) -> dict[str, Any]:
    if is_joint:
        return {
            "y": p2d_or_j["y"],
            "C_inv": p2d_or_j["C_inv"],
            "pred_jit": p2d_or_j["pred_jit"],
            "make_grad": p2d_or_j["make_grad"],
            "pnames": p2d_or_j["pnames"],
            "pmean": p2d_or_j["pmean"],
            "psig": p2d_or_j["psig"],
            "lo": p2d_or_j["lo"],
            "hi": p2d_or_j["hi"],
            "pinned": p2d_or_j.get("pinned", set()),
            "n_data": int(len(p2d_or_j["y"])),
        }
    return {
        "y": p2d_or_j["y_2d"],
        "C_inv": p2d_or_j["C_inv_2d"],
        "pred_jit": p2d_or_j["pred_2d_jit"],
        "make_grad": p2d_or_j["make_tab_2d"],
        "pnames": p2d_or_j["pnames_2d"],
        "pmean": p2d_or_j["pmean_2d"],
        "psig": p2d_or_j["psig_2d"],
        "lo": p2d_or_j["lo_2d"],
        "hi": p2d_or_j["hi_2d"],
        "pinned": p2d_or_j.get("pinned", set()),
        "n_data": int(len(p2d_or_j["y_2d"])),
    }


def build_option_problems(
    base2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    opt_key: str,
    w_scale_opt_d: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Build 3x2pt, 2x2pt, and Joint (3D+3x2pt) problems for a given X_lens-gate option."""
    if opt_key == "opt0":
        kw = dict(xlens_mode="none", xlens_l2l3_only=False, drop_l2l3=False, w_fr_scale=None)
    elif opt_key == "optB1":
        kw = dict(xlens_mode="global", xlens_l2l3_only=False, drop_l2l3=False, w_fr_scale=None)
    elif opt_key == "optB2":
        kw = dict(xlens_mode="per_bin", xlens_l2l3_only=True, drop_l2l3=False, w_fr_scale=None)
    elif opt_key == "optC":
        kw = dict(xlens_mode="none", xlens_l2l3_only=False, drop_l2l3=True, w_fr_scale=None)
    elif opt_key == "optD":
        if w_scale_opt_d is None:
            raise RuntimeError("Opt D requested but Stage 1 w_ratio_loc35_over_base is unavailable.")
        kw = dict(xlens_mode="none", xlens_l2l3_only=False, drop_l2l3=False, w_fr_scale=w_scale_opt_d)
    else:
        raise ValueError(f"Unknown option: {opt_key}")

    p_3x2 = build_w14_2d_problem(base2d, cfg, probe_split="3x2pt", **kw)
    p_2x2 = build_w14_2d_problem(base2d, cfg, probe_split="2x2pt", **kw)
    p_jnt = assemble_w11_joint_problem(p_3x2, b3d, cfg)
    p_jnt["pinned"] = p_3x2["pinned"]
    return {
        f"joint_{opt_key}": _pack_prob(p_jnt, is_joint=True),
        f"three2pt_{opt_key}": _pack_prob(p_3x2, is_joint=False),
        f"two2pt_{opt_key}": _pack_prob(p_2x2, is_joint=False),
    }


def get_deterministic_joint_anchor(base2d: dict[str, Any], b3d: dict[str, Any], cfg: dict) -> np.ndarray:
    """Compute deterministic joint_opt0 MAP (Om, S8) strictly in-memory for stage pre-centering."""
    p_3x2 = build_w14_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="none")
    p_jnt = assemble_w11_joint_problem(p_3x2, b3d, cfg)
    res = solve_exact_map_and_fisher(
        p_jnt["y"], p_jnt["C_inv"], p_jnt["pred_jit"],
        p_jnt["pnames"], p_jnt["pmean"], p_jnt["psig"], p_jnt["lo"], p_jnt["hi"], n_gn=8,
    )
    return np.asarray(res["th_map"][:2], dtype=np.float64)


def run_map_fisher_scan(
    base2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    map_anchor: np.ndarray,
    t0: float,
) -> dict[str, Any]:
    """Cheap exact-NL MAP + Fisher scan across Opt 0, Opt B1, Opt B2, Opt C (+ Opt D if available)."""
    log("[MAP/Fisher] Running exact-NL MAP+Fisher scan across all X_lens gate options...", t0)
    w_scale_d = load_opt_d_w_scale()
    opts = ["opt0", "optB1", "optB2", "optC"] + (["optD"] if w_scale_d is not None else [])
    scan: dict[str, Any] = {}
    for ok in opts:
        probs = build_option_problems(base2d, b3d, cfg, ok, w_scale_opt_d=w_scale_d)
        for nm in (f"joint_{ok}", f"three2pt_{ok}"):
            pr = probs[nm]
            res = solve_exact_map_and_fisher(
                pr["y"], pr["C_inv"], pr["pred_jit"],
                pr["pnames"], pr["pmean"], pr["psig"], pr["lo"], pr["hi"], n_gn=8,
            )
            cov2 = np.asarray(res["P_cov"][:2, :2], dtype=np.float64)
            fom = float(1.0 / np.sqrt(max(np.linalg.det(cov2), 1e-30)))
            dth = np.asarray(res["th_map"][:2], dtype=np.float64) - map_anchor
            xl_map = {}
            for j, pn in enumerate(pr["pnames"]):
                if pn.startswith("X_lens") and pn not in pr["pinned"]:
                    xl_map[pn] = {
                        "map": round(float(res["th_map"][j]), 4),
                        "fisher_sig": round(float(np.sqrt(max(res["P_cov"][j, j], 0.0))), 4),
                    }
            scan[nm] = {
                "n_data": pr["n_data"],
                "chi2_map": round(float(res["chi2_map"]), 3),
                "fom_fisher": round(fom, 1),
                "sigma_om_fisher": round(float(np.sqrt(max(cov2[0, 0], 0.0))), 5),
                "sigma_s8_fisher": round(float(np.sqrt(max(cov2[1, 1], 0.0))), 5),
                "delta_om_map": round(float(dth[0]), 5),
                "delta_s8_map": round(float(dth[1]), 5),
                "xlens_map": xl_map,
            }
            log(
                f"  MAP {nm:16s}: chi2={res['chi2_map']:.1f}/{pr['n_data']}, FoM={fom:.0f}, "
                f"sig(S8)={np.sqrt(cov2[1,1]):.4f}, dS8={dth[1]:+.4f}, xlens={xl_map}",
                t0,
            )
    return scan


def run_hmc_chain(
    name: str,
    prob: dict[str, Any],
    map_anchor: np.ndarray,
    *,
    seed: int,
    n_burn: int = 120,
    n_steps: int = 260,
    max_extra_rounds: int = 0,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray]:
    log(f"  Running exact-NL JAX HMC: {name} (n_data={prob['n_data']}, n_par={len(prob['pnames'])})...", t0)
    res = run_exact_nonlinear_mcmc(
        prob["y"],
        prob["C_inv"],
        prob["pred_jit"],
        prob["pnames"],
        prob["pmean"],
        prob["psig"],
        prob["lo"],
        prob["hi"],
        seed=seed,
        n_gn=8,
        init_center=None,
        n_chains=8,
        n_burn=n_burn,
        n_steps=n_steps,
        max_extra_rounds=max_extra_rounds,
        make_grad_predict_jax=prob["make_grad"],
        rhat_target_max=1.0085,
    )
    samples = np.asarray(res["samples"], dtype=np.float64)
    # Immediately subtract deterministic MAP anchor so unshifted cosmology NEVER leaves memory
    dcosmo = samples[:, :2] - map_anchor[None, :]
    fom = float(_fom_s8_om(dcosmo))
    nuis_all = extract_nuisance_calibration(
        samples,
        prob["pnames"],
        prob["pmean"],
        prob["psig"],
        prefixes=("X_lens", "sz_fr", "b1_fr", "dz_fr", "alpha_fr", "A_IA", "log10_T_AGN"),
    )
    nuis = {k: v for k, v in nuis_all.items() if k not in prob["pinned"] and k not in FORBIDDEN}
    rhat_c = [round(float(x), 5) for x in res["rhat_cosmo"]]
    rhat_m = round(float(res["rhat_max"]), 5)
    dchi2 = float(res["nl_check_max_dchi2"])
    log(
        f"    Done {name}: FoM={fom:.1f}, sig_Om={np.std(dcosmo[:,0]):.5f}, sig_S8={np.std(dcosmo[:,1]):.5f}, "
        f"chi2={res['chi2_map']:.2f}/{prob['n_data']}, rhat_cosmo={rhat_c}, rhat_max={rhat_m}, dchi2={dchi2:.2e}",
        t0,
    )
    meta = {
        "name": name,
        "n_data": prob["n_data"],
        "chi2_map": round(float(res["chi2_map"]), 4),
        "rchi2_map": round(float(res["chi2_map"]) / max(prob["n_data"], 1), 4),
        "fom": round(fom, 2),
        "sigma_om": round(float(np.std(dcosmo[:, 0])), 6),
        "sigma_s8": round(float(np.std(dcosmo[:, 1])), 6),
        "rhat_cosmo": rhat_c,
        "rhat_max": rhat_m,
        "nl_check_max_dchi2": dchi2,
        "nuisances": nuis,
    }
    return meta, dcosmo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["a", "b1", "b2", "merge"], required=True)
    args = parser.parse_args()
    t0 = time.time()

    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    if stamp["BLIND_SHA256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Blind SHA256 mismatch: {stamp['BLIND_SHA256']} != {EXPECTED_BLIND_SHA256}")

    b3d = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")

    st_a_json = DATA_DIR / "_tmp_w14_joint_stage_a.json"
    st_a_npz = CHAIN_DIR / "_tmp_w14_joint_stage_a.npz"
    st_b1_json = DATA_DIR / "_tmp_w14_joint_stage_b1.json"
    st_b1_npz = CHAIN_DIR / "_tmp_w14_joint_stage_b1.npz"
    st_b2_json = DATA_DIR / "_tmp_w14_joint_stage_b2.json"
    st_b2_npz = CHAIN_DIR / "_tmp_w14_joint_stage_b2.npz"

    if args.stage in ("a", "b1", "b2"):
        map_anchor = get_deterministic_joint_anchor(base2d, b3d, cfg)

    if args.stage == "a":
        log("=== WAVE 14 STAGE A: MAP/Fisher Scan + Opt 0, Opt B1, CS, LSx 3D HMC ===", t0)
        map_scan = run_map_fisher_scan(base2d, b3d, cfg, map_anchor, t0)
        p_opt0 = build_option_problems(base2d, b3d, cfg, "opt0")
        p_optB1 = build_option_problems(base2d, b3d, cfg, "optB1")
        p_cs = _pack_prob(build_w14_2d_problem(base2d, cfg, probe_split="cs", xlens_mode="none"), is_joint=False)
        p_3d = build_w14_3d_only_problem(b3d, cfg)

        tasks = [
            ("joint_opt0", p_opt0["joint_opt0"], 20261401),
            ("three2pt_opt0", p_opt0["three2pt_opt0"], 20261402),
            ("two2pt_opt0", p_opt0["two2pt_opt0"], 20261403),
            ("cs_prod", p_cs, 20261404),
            ("lsx_3d_only", p_3d, 20261405),
            ("joint_optB1", p_optB1["joint_optB1"], 20261406),
            ("three2pt_optB1", p_optB1["three2pt_optB1"], 20261407),
            ("two2pt_optB1", p_optB1["two2pt_optB1"], 20261408),
        ]
        metas: dict[str, Any] = {}
        chains: dict[str, np.ndarray] = {}
        for nm, pr, sd in tasks:
            m, dc = run_hmc_chain(nm, pr, map_anchor, seed=sd, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_a_json.write_text(json.dumps(sanitize_blinded_dict({"map_fisher_scan": map_scan, "chains": metas}), indent=2))
        np.savez_compressed(st_a_npz, **chains)
        log(f"Stage A complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "b1":
        log("=== WAVE 14 STAGE B1: Opt B2 (Targeted X_lens L2,L3) HMC ===", t0)
        p_optB2 = build_option_problems(base2d, b3d, cfg, "optB2")
        tasks = [
            ("joint_optB2", p_optB2["joint_optB2"], 20261411),
            ("three2pt_optB2", p_optB2["three2pt_optB2"], 20261412),
            ("two2pt_optB2", p_optB2["two2pt_optB2"], 20261413),
        ]
        metas = {}
        chains = {}
        for nm, pr, sd in tasks:
            m, dc = run_hmc_chain(nm, pr, map_anchor, seed=sd, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_b1_json.write_text(json.dumps(sanitize_blinded_dict({"chains": metas}), indent=2))
        np.savez_compressed(st_b1_npz, **chains)
        log(f"Stage B1 complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "b2":
        log("=== WAVE 14 STAGE B2: Opt C (L1+L4+L5) HMC + Opt D MAP/Fisher ===", t0)
        p_optC = build_option_problems(base2d, b3d, cfg, "optC")
        tasks = [
            ("joint_optC", p_optC["joint_optC"], 20261414),
            ("three2pt_optC", p_optC["three2pt_optC"], 20261415),
            ("two2pt_optC", p_optC["two2pt_optC"], 20261416),
        ]
        w_scale_d = load_opt_d_w_scale()
        opt_d_map: dict[str, Any] = {}
        if w_scale_d is not None:
            p_optD = build_option_problems(base2d, b3d, cfg, "optD", w_scale_opt_d=w_scale_d)
            for nm in ("joint_optD", "three2pt_optD"):
                pr = p_optD[nm]
                rm = solve_exact_map_and_fisher(
                    pr["y"], pr["C_inv"], pr["pred_jit"],
                    pr["pnames"], pr["pmean"], pr["psig"], pr["lo"], pr["hi"], n_gn=8,
                )
                cov2 = np.asarray(rm["P_cov"][:2, :2], dtype=np.float64)
                fom_m = float(1.0 / np.sqrt(max(np.linalg.det(cov2), 1e-30)))
                dth = np.asarray(rm["th_map"][:2], dtype=np.float64) - map_anchor
                opt_d_map[nm] = {
                    "n_data": pr["n_data"],
                    "chi2_map": round(float(rm["chi2_map"]), 3),
                    "fom_fisher": round(fom_m, 1),
                    "sigma_om_fisher": round(float(np.sqrt(max(cov2[0, 0], 0.0))), 5),
                    "sigma_s8_fisher": round(float(np.sqrt(max(cov2[1, 1], 0.0))), 5),
                    "delta_om_map": round(float(dth[0]), 5),
                    "delta_s8_map": round(float(dth[1]), 5),
                }
        metas = {}
        chains = {}
        for nm, pr, sd in tasks:
            m, dc = run_hmc_chain(nm, pr, map_anchor, seed=sd, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_b2_json.write_text(json.dumps(sanitize_blinded_dict({"chains": metas, "opt_d_map_fisher": opt_d_map}), indent=2))
        np.savez_compressed(st_b2_npz, **chains)
        log(f"Stage B2 complete in {time.time() - t0:.1f}s", t0)
        return

    # Stage merge: re-center strictly relative to joint_opt0 mean (|ref_mean| < 1e-12)
    log("=== WAVE 14 STAGE MERGE: Strictly Zero-Centering & Building Joint Gate Decision Table ===", t0)
    da = json.loads(st_a_json.read_text())
    db1 = json.loads(st_b1_json.read_text())
    db2 = json.loads(st_b2_json.read_text())
    na = np.load(st_a_npz)
    nb1 = np.load(st_b1_npz)
    nb2 = np.load(st_b2_npz)

    all_meta = {**da["chains"], **db1["chains"], **db2["chains"]}
    all_raw = {k: np.asarray(na[k], dtype=np.float64) for k in na.files}
    all_raw.update({k: np.asarray(nb1[k], dtype=np.float64) for k in nb1.files})
    all_raw.update({k: np.asarray(nb2[k], dtype=np.float64) for k in nb2.files})
    db = db2

    ref_mean = np.mean(all_raw["joint_opt0"], axis=0)
    all_zc = {k: v - ref_mean[None, :] for k, v in all_raw.items()}
    ref_check = float(np.max(np.abs(np.mean(all_zc["joint_opt0"], axis=0))))
    if ref_check >= 1e-12:
        raise RuntimeError(f"Zero-centering check failed: {ref_check}")

    # Annotate delta_om / delta_s8 relative to joint_opt0
    fom_ref = float(all_meta["joint_opt0"]["fom"])
    for k, m in all_meta.items():
        mu = np.mean(all_zc[k], axis=0)
        m["delta_om_vs_joint_opt0"] = round(float(mu[0]), 6)
        m["delta_s8_vs_joint_opt0"] = round(float(mu[1]), 6)

    # Build Joint X_lens-Gate Decision Table
    opts_present = ["opt0", "optB1", "optB2", "optC"] + (["optD"] if "joint_optD" in all_zc else [])
    gate_table: dict[str, Any] = {}
    for ok in opts_present:
        jk = f"joint_{ok}"
        tk = f"three2pt_{ok}"
        wk = f"two2pt_{ok}"
        mj = all_meta[jk]
        mt = all_meta[tk]
        t_3d_3x2 = compute_probe_tension(all_zc["lsx_3d_only"], all_zc[tk])
        t_cs_2x2 = compute_probe_tension(all_zc["cs_prod"], all_zc[wk])

        # X_lens posterior tightening from 3x2pt -> Joint 3D + 3x2pt
        xl_compare = {}
        for xk, xv_j in mj["nuisances"].items():
            if xk.startswith("X_lens"):
                xv_t = mt["nuisances"].get(xk, {})
                sig_t = float(xv_t.get("post_sigma", np.nan))
                sig_j = float(xv_j.get("post_sigma", np.nan))
                tight = (1.0 - sig_j / sig_t) * 100.0 if np.isfinite(sig_t) and sig_t > 0 else 0.0
                xl_compare[xk] = {
                    "three2pt_mean": xv_t.get("post_mean"),
                    "three2pt_std": xv_t.get("post_sigma"),
                    "joint_mean": xv_j.get("post_mean"),
                    "joint_std": xv_j.get("post_sigma"),
                    "sigma_tightening_pct": round(tight, 2),
                }

        gate_table[ok] = {
            "joint_fom": mj["fom"],
            "joint_delta_fom_pct": round((mj["fom"] / fom_ref - 1.0) * 100.0, 2),
            "joint_sigma_s8": mj["sigma_s8"],
            "joint_sigma_om": mj["sigma_om"],
            "joint_delta_s8_vs_opt0": mj["delta_s8_vs_joint_opt0"],
            "joint_delta_om_vs_opt0": mj["delta_om_vs_joint_opt0"],
            "joint_chi2_map": mj["chi2_map"],
            "joint_n_data": mj["n_data"],
            "three2pt_fom": mt["fom"],
            "tension_3d_vs_3x2pt": t_3d_3x2,
            "tension_cs_vs_2x2pt": t_cs_2x2,
            "xlens_3x2pt_vs_joint": xl_compare,
        }
        log(
            f"  {ok:6s}: Joint FoM={mj['fom']:.1f} ({gate_table[ok]['joint_delta_fom_pct']:+.2f}%), "
            f"sig(S8)={mj['sigma_s8']:.5f}, sig(Om)={mj['sigma_om']:.5f}, dS8={mj['delta_s8_vs_joint_opt0']:+.4f} | "
            f"3D vs 3x2={t_3d_3x2['sigma_2d']:.2f}σ (PTE={t_3d_3x2['pte_2d']:.3f}) | "
            f"CS vs 2x2={t_cs_2x2['sigma_2d']:.2f}σ (PTE={t_cs_2x2['pte_2d']:.3f})",
            t0,
        )

    all_rhat_cosmo_ok = all(max(m["rhat_cosmo"]) < 1.01 for m in all_meta.values())
    all_nl_ok = all(m["nl_check_max_dchi2"] < 1e-11 for m in all_meta.values())

    out = sanitize_blinded_dict({
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "reference_frame": "joint_opt0 (strictly zero-centered: |mean| < 1e-12)",
        "ref_zero_center_abs_mean": ref_check,
        "all_rhat_cosmo_lt_1p01": all_rhat_cosmo_ok,
        "all_nl_dchi2_lt_1e11": all_nl_ok,
        "map_fisher_scan": {**da["map_fisher_scan"], **db.get("opt_d_map_fisher", {})},
        "gate_decision_table": gate_table,
        "chains": all_meta,
    })
    out_json = DATA_DIR / "wave14_joint_xlens_gate.json"
    out_npz = CHAIN_DIR / "wave14_joint_xlens_gate_chains_zero_centered.npz"
    out_json.write_text(json.dumps(out, indent=2))
    np.savez_compressed(out_npz, **all_zc)

    # Clean up temporary stage files immediately
    for p in (st_a_json, st_a_npz, st_b1_json, st_b1_npz, st_b2_json, st_b2_npz):
        if p.exists():
            p.unlink()
    log(f"Wrote {out_json} and {out_npz}; removed temp stage files.", t0)


if __name__ == "__main__":
    main()
