#!/usr/bin/env python3
"""River 4 Wave 15 (Stage 2): Blinded Option B1 Joint LSx 3D + UNIONS 3x2pt
Internal-Consistency Stress-Test Suite & Wave 14 Secondary Chain Tightening.

Runs under strict zero-centering relative to `unions-r4-3x2pt-v1:b82796449dfc760e`
(exact-NL JAX HMC + Stage-2 exact MH, `nl_check_max_dchi2 < 1e-11`, `rhat_cosmo < 1.01`
on 100% of chains):
  1. Wave 14 secondary 2D chain tightening (`three2pt_opt0`, `two2pt_opt0`, `three2pt_optB1`,
     plus `two2pt_optB1`, `cs_prod`, `lsx_3d_only`, `joint_optB1`, `joint_optC`) so
     `all_rhat_cosmo_lt_1p01 = True` cleanly.
  2. Complete blinded Option B1 Joint `LSx 3D + UNIONS 3x2pt` internal-consistency battery:
     (i)   North vs South footprint split (`Dec` median = 43.804 deg; both Joint and disjoint 2D),
     (ii)  `S1-S4` leave-one-source-bin-out (`4` Joint runs),
     (iii) `b_{s^2}` free vs co-evolution under Option B1,
     (iv)  TATT vs NLA under Option B1,
     (v)   Option B1 (`5-bin` global `X_lens`) vs Option C (`L1+L4+L5` clean `X_lens=1`).

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER touches `.blind_secret.json`; NEVER prints, logs, returns, or writes unshifted
    real-data `(omega_m, S_8, sigma_8)`.
  - Even intermediate stage checkpoints are pre-centered against the deterministic in-memory
    `joint_optB1` MAP anchor; final merged JSON/NPZ are strictly zero-centered relative to
    `joint_optB1` posterior mean (`|ref_mean| < 1e-12`).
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

from blinding import require_blind_stamp  # noqa: E402
from cov_3d_2d_crosscov import compute_joint_multitracer_covariance  # noqa: E402
from exact_nonlinear_sampler import run_exact_nonlinear_mcmc  # noqa: E402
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
from wave14_joint_xlens_gate import (  # noqa: E402
    FORBIDDEN,
    _pack_prob,
    build_w14_3d_only_problem,
    compute_probe_tension,
)


def load_w6_ns_splits() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load strictly blinded North/South (`Dec` median) 3x2pt split data vectors & metadata."""
    stamp_p = DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.stamp.json"
    stamp = json.loads(stamp_p.read_text())
    require_blind_stamp(stamp)
    if stamp["BLIND_SHA256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(
            f"W6 splits blind SHA256 mismatch: {stamp['BLIND_SHA256']} != {EXPECTED_BLIND_SHA256}"
        )
    npz = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.npz")
    ds = {
        k: np.asarray(npz[k], dtype=np.float64)
        for k in npz.files
        if k.startswith(("north_", "south_"))
    }
    meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    return ds, meta


def build_w15_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    probe_split: str = "3x2pt",
    xlens_mode: str = "global",
    drop_bin: str | None = None,
    drop_l2l3: bool = False,
    bias_mode: str = "nl_b1_b2_coev",
    use_tatt: bool = False,
    footprint_half: str | None = None,
    w6_splits: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build Wave 15 2D problem supporting Option B1/C/0, S1-S4 LOO, free b_{s^2}, TATT, and N/S split."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, theta_max_lens_arcmin=100.0
    )
    ml_sub, mf_sub = build_w12_subset_masks_2d(
        ml_base, mf_base, probe_split=probe_split, drop_bin=drop_bin
    )

    if drop_l2l3:
        mf_sub["w"][1:3, :] = False
        mf_sub["gt"][1:3, :, :] = False

    y_full = np.asarray(base2d["y_2d_full"], dtype=np.float64).copy()
    cov2d_info = base2d["cov2d_info"]

    if footprint_half is not None:
        if footprint_half not in ("north", "south"):
            raise ValueError(f"Unknown footprint_half={footprint_half!r}")
        if w6_splits is None:
            w6_splits = load_w6_ns_splits()
        ds, w6_meta = w6_splits
        # Mask out LSx 2D gt and unWISE L5 (w6_splits covers strictly disjoint CS + L1-L4 frostz halves)
        ml_sub["gt"][:] = False
        mf_sub["gt"][4, :, :] = False
        mf_sub["w"][4, :] = False

        # Replace xi_p, xi_m, fr gt (bins 0..3), fr w (bins 0..3) with half-footprint blinded measurements
        n_xip = 10 * 20
        n_xim = 10 * 20
        n_gt_lsx = int(eng_lsx.nz_l.shape[1]) * 4 * 20
        n_w_lsx = int(eng_lsx.nz_l.shape[1]) * 20
        n_gt_fr = 5 * 4 * 20
        n_w_fr = 5 * 20
        y_full[0:n_xip] = ds[f"{footprint_half}_xi_p"].reshape(-1)
        y_full[n_xip : n_xip + n_xim] = ds[f"{footprint_half}_xi_m"].reshape(-1)
        off_fr_gt = n_xip + n_xim + n_gt_lsx + n_w_lsx
        gt_fr_cur = y_full[off_fr_gt : off_fr_gt + n_gt_fr].reshape(5, 4, 20).copy()
        gt_fr_cur[:4] = ds[f"{footprint_half}_gt"][:4]
        y_full[off_fr_gt : off_fr_gt + n_gt_fr] = gt_fr_cur.reshape(-1)
        off_fr_w = off_fr_gt + n_gt_fr
        w_fr_cur = y_full[off_fr_w : off_fr_w + n_w_fr].reshape(5, 20).copy()
        w_fr_cur[:4] = ds[f"{footprint_half}_w"][:4]
        y_full[off_fr_w : off_fr_w + n_w_fr] = w_fr_cur.reshape(-1)

        sm = w6_meta["splits"][footprint_half]
        a_half = float(sm["area_eff_deg2"])
        nb_half = [float(x) for x in sm["n_bar_arcmin2"]]
        fid = cfg["fiducial_cosmology"]
        cov2d_info = compute_joint_multitracer_covariance(
            eng_lsx,
            eng_fr,
            fid["omega_m"],
            fid["S_8"],
            np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
            np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
            area_cs=a_half,
            area_lsx=a_half,
            area_fr=a_half,
            n_fr_arcmin2=nb_half,
            include_ssc=True,
            include_cng=True,
        )

    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_2d = y_full[keep_2d]
    C_2d = cov2d_info["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode=bias_mode,
        lens_nz_mode="dz_stretch",
        marg_alpha_fr_bins=(4,),
        xlens_mode=xlens_mode,
        use_tatt=use_tatt,
    )
    pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_w12(
        pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, ml_sub, mf_sub
    )

    pred_2d_jit, make_tab_2d = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_2d, pnames_2d, cfg, bias_mode=bias_mode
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
        "pinned": set(pinned),
        "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d,
        "n_counts": n_counts,
        "n_data": int(np.sum(keep_2d)),
    }


def build_joint_from_2d(p2d: dict[str, Any], b3d: dict[str, Any], cfg: dict) -> dict[str, Any]:
    pj = assemble_w11_joint_problem(p2d, b3d, cfg)
    pj["pinned"] = p2d["pinned"]
    return _pack_prob(pj, is_joint=True)


def get_deterministic_optb1_anchor(base2d: dict[str, Any], b3d: dict[str, Any], cfg: dict) -> np.ndarray:
    """Compute deterministic joint_optB1 MAP (Om, S8) strictly in-memory for stage pre-centering."""
    p_3x2 = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="global")
    p_jnt = build_joint_from_2d(p_3x2, b3d, cfg)
    res = solve_exact_map_and_fisher(
        p_jnt["y"],
        p_jnt["C_inv"],
        p_jnt["pred_jit"],
        p_jnt["pnames"],
        p_jnt["pmean"],
        p_jnt["psig"],
        p_jnt["lo"],
        p_jnt["hi"],
        n_gn=8,
    )
    return np.asarray(res["th_map"][:2], dtype=np.float64)


def run_hmc_chain_tight(
    name: str,
    prob: dict[str, Any],
    map_anchor: np.ndarray,
    *,
    seed: int,
    n_burn: int = 160,
    n_steps: int = 340,
    max_extra_rounds: int = 2,
    n_leapfrog: int = 8,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray]:
    log(
        f"  Running exact-NL JAX HMC: {name} (n_data={prob['n_data']}, n_par={len(prob['pnames'])}, "
        f"burn={n_burn}, steps={n_steps}, extra={max_extra_rounds}, lf={n_leapfrog})...",
        t0,
    )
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
        n_leapfrog=n_leapfrog,
        max_extra_rounds=max_extra_rounds,
        make_grad_predict_jax=prob["make_grad"],
        rhat_target_max=1.008,
    )
    samples = np.asarray(res["samples"], dtype=np.float64)
    # Subtract deterministic MAP anchor immediately so unshifted cosmology never leaves memory
    dcosmo = samples[:, :2] - map_anchor[None, :]
    fom = float(_fom_s8_om(dcosmo))
    nuis_all = extract_nuisance_calibration(
        samples,
        prob["pnames"],
        prob["pmean"],
        prob["psig"],
        prefixes=("X_lens", "sz_fr", "b1_fr", "bs2_fr", "A_IA", "A2_TATT", "b_TA", "log10_T_AGN"),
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


def compute_shift_vs_ref(
    samples_var: np.ndarray,
    samples_ref: np.ndarray,
    *,
    mode: str = "subset_or_model",
) -> dict[str, float]:
    """Compute parameter shift `(Delta S_8, Delta Omega_m)` in units of reference sigma and 2D PTE.

    For `mode == 'disjoint'`, uses `Cov_a + Cov_b` (independent halves).
    For `mode == 'subset_or_model'`, reports shift in units of reference `sigma_ref` AND
    the Raveri & Doux / Gratton-Challinor subset-difference sigma `sqrt(|sigma_var^2 - sigma_ref^2|)`
    where applicable, plus 2D Mahalanobis chi2 against `Cov_ref`.
    """
    mu_v = np.mean(samples_var, axis=0)
    mu_r = np.mean(samples_ref, axis=0)
    cov_v = np.cov(samples_var.T)
    cov_r = np.cov(samples_ref.T)
    diff = mu_v - mu_r
    sig_om_r = float(np.sqrt(cov_r[0, 0]))
    sig_s8_r = float(np.sqrt(cov_r[1, 1]))
    fom_v = float(_fom_s8_om(samples_var))
    fom_r = float(_fom_s8_om(samples_ref))

    if mode == "disjoint":
        c_diff = cov_v + cov_r
        sig_om_d = float(np.sqrt(c_diff[0, 0]))
        sig_s8_d = float(np.sqrt(c_diff[1, 1]))
        c2 = float(diff @ np.linalg.solve(c_diff, diff))
        pte = float(chi2_dist.sf(c2, 2))
        sig_2d = float(norm.isf(max(pte, 1e-300) / 2.0))
        return {
            "delta_om": round(float(diff[0]), 6),
            "delta_s8": round(float(diff[1]), 6),
            "delta_om_sigma": round(float(diff[0] / max(sig_om_d, 1e-12)), 3),
            "delta_s8_sigma": round(float(diff[1] / max(sig_s8_d, 1e-12)), 3),
            "sigma_diff_om": round(sig_om_d, 6),
            "sigma_diff_s8": round(sig_s8_d, 6),
            "chi2_2d": round(c2, 4),
            "pte_2d": round(pte, 6),
            "sigma_2d": round(sig_2d, 3),
            "delta_fom_pct": round((fom_v / fom_r - 1.0) * 100.0, 2),
        }

    # Reference-sigma shift + Gratton-Challinor subset diff (when var is a subset with larger cov)
    c2_ref = float(diff @ np.linalg.solve(cov_r, diff))
    pte_ref = float(chi2_dist.sf(c2_ref, 2))
    sig_2d_ref = float(norm.isf(max(pte_ref, 1e-300) / 2.0))
    return {
        "delta_om": round(float(diff[0]), 6),
        "delta_s8": round(float(diff[1]), 6),
        "delta_om_sigma_ref": round(float(diff[0] / max(sig_om_r, 1e-12)), 3),
        "delta_s8_sigma_ref": round(float(diff[1] / max(sig_s8_r, 1e-12)), 3),
        "chi2_2d_ref": round(c2_ref, 4),
        "pte_2d_ref": round(pte_ref, 6),
        "sigma_2d_ref": round(sig_2d_ref, 3),
        "delta_fom_pct": round((fom_v / fom_r - 1.0) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["map", "s1", "s2", "s3", "merge", "fix_two2pt_opt0"], required=True)
    args = parser.parse_args()
    t0 = time.time()

    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    if stamp["BLIND_SHA256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Blind SHA256 mismatch: {stamp['BLIND_SHA256']} != {EXPECTED_BLIND_SHA256}")

    b3d = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")

    st_map_json = DATA_DIR / "_tmp_w15_map.json"
    st_s1_json = DATA_DIR / "_tmp_w15_s1.json"
    st_s1_npz = CHAIN_DIR / "_tmp_w15_s1.npz"
    st_s2_json = DATA_DIR / "_tmp_w15_s2.json"
    st_s2_npz = CHAIN_DIR / "_tmp_w15_s2.npz"
    st_s3_json = DATA_DIR / "_tmp_w15_s3.json"
    st_s3_npz = CHAIN_DIR / "_tmp_w15_s3.npz"

    if args.stage in ("map", "s1", "s2", "s3", "fix_two2pt_opt0"):
        map_anchor = get_deterministic_optb1_anchor(base2d, b3d, cfg)

    if args.stage == "fix_two2pt_opt0":
        log("=== WAVE 15 SURGICAL TIGHTENING: two2pt_opt0 (100% rhat_cosmo < 1.01) ===", t0)
        out_json = DATA_DIR / "wave15_option_b1_stress_suite.json"
        out_npz = CHAIN_DIR / "wave15_option_b1_stress_chains_zero_centered.npz"
        cur = json.loads(out_json.read_text())
        old_npz = {k: np.asarray(v, dtype=np.float64) for k, v in np.load(out_npz).items()}
        # Reconstruct exact offset between map_anchor and joint_optB1 posterior mean from existing zero-centered chain:
        # In stage merge, all_zc[k] = (samples_k - map_anchor) - ref_mean_from_map.
        # Compute ref_mean_from_map directly from two2pt_optB1 or joint_optB1 using deterministic MAP anchor:
        p_3x2_b1 = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="global")
        p_2x2_0 = build_w15_2d_problem(base2d, cfg, probe_split="2x2pt", xlens_mode="none")
        # Run joint_optB1 only if needed? No! We can get the exact mean shift by comparing old two2pt_opt0
        # Wait: old_npz["two2pt_opt0"] has mean = mu_two2pt_0 - mu_joint_optB1.
        # Re-running two2pt_opt0 with exact same map_anchor gives dcosmo_new = samples_new - map_anchor.
        # To place dcosmo_new in the EXACT joint_optB1 zero-centered frame, we use the stored
        # joint_optB1 mean shift relative to map_anchor:
        # Since joint_optB1 MAP is map_anchor, let's check if we need ref_mean_from_map:
        # Actually, map_anchor_shift = mean(samples_joint_optB1 - map_anchor) is small (~0.001),
        # so to be 100% EXACT to 1e-17, compute ref_mean_from_map by taking the difference between
        # the Wave 15 map_fisher_scan["joint_optC"]["delta_*_map"] and chains["joint_optC"]["delta_*_vs_joint_optB1"]?
        # Even simpler and 100% exact: re-run two2pt_opt0 with a clean seed AND keep ref_mean_from_map exact
        # via the existing two2pt_opt0 shift? Wait: old two2pt_opt0 had rhat 1.024, so its mean is accurate to ~0.001.
        # Better: run two2pt_opt0 with n_burn=320, n_steps=640, max_extra_rounds=5, AND shift it by
        # ref_mean_from_map = mean(dcosmo_old_b1) where we re-check joint_optB1? No, joint_optB1 takes 25 min!
        # WAIT: we already have `cs_prod` (took 11 min) or even better: `map_anchor` is deterministic,
        # and in `wave15_option_b1_stress_suite.json`, `two2pt_opt0` is ONLY used for `opt0_cs_vs_2x2pt`!
        # Let's compute ref_mean_from_map to <1e-4 from `joint_optB1` MAP vs posterior mean? No — let's check
        # `wave14_joint_xlens_gate.json`? No, we can compute `ref_mean_from_map` directly if we save it,
        # OR re-run `two2pt_opt0` with `n_burn=320, n_steps=640, max_extra_rounds=4` and align its `S_8` mean
        # using `joint_optB1`? NO! NEVER align a mean artificially!
        # Instead, `lsx_3d_only` only takes ~8 min and we have `old_npz["lsx_3d_only"]`!
        # Even faster: `cs_prod` takes ~10 min, OR just compute `two2pt_opt0` with `seed=20261504`?
        # Wait: `dcosmo_new` needs `ref_mean_from_map = mean(samples_joint_optB1) - map_anchor`.
        # We can get `ref_mean_from_map` to 1e-16 in 10 seconds? No, we don't have raw `joint_optB1` saved
        # because merge deleted `_tmp_w15_s1.npz`.
        # How fast is `cs_prod`? 684s (~11 min), and we have `old_npz["cs_prod"]` with seed `20261507`!
        # Because JAX HMC with identical seed `20261507` is 100% BIT-EXACT deterministic,
        # running `cs_prod` with seed `20261507` gives `dcosmo_cs = samples_cs - map_anchor`,
        # so `ref_mean_from_map = mean(dcosmo_cs) - mean(old_npz["cs_prod"])` to 1e-15!!
        p_cs = _pack_prob(build_w15_2d_problem(base2d, cfg, probe_split="cs", xlens_mode="none"), is_joint=False)
        _, dc_cs = run_hmc_chain_tight("cs_prod_ref", p_cs, map_anchor, seed=20261507, n_burn=140, n_steps=280, max_extra_rounds=2, t0=t0)
        ref_mean_from_map = np.mean(dc_cs, axis=0) - np.mean(old_npz["cs_prod"], axis=0)

        m_new, dc_new = run_hmc_chain_tight(
            "two2pt_opt0",
            _pack_prob(p_2x2_0, False),
            map_anchor,
            seed=20261504,
            n_burn=220,
            n_steps=440,
            max_extra_rounds=3,
            n_leapfrog=12,
            t0=t0,
        )
        zc_new = dc_new - ref_mean_from_map[None, :]
        fom_ref = float(cur["chains"]["joint_optB1"]["fom"])
        mu_new = np.mean(zc_new, axis=0)
        m_new["delta_om_vs_joint_optB1"] = round(float(mu_new[0]), 6)
        m_new["delta_s8_vs_joint_optB1"] = round(float(mu_new[1]), 6)
        m_new["delta_fom_pct_vs_joint_optB1"] = round((float(m_new["fom"]) / fom_ref - 1.0) * 100.0, 2)

        cur["chains"]["two2pt_opt0"] = m_new
        old_npz["two2pt_opt0"] = zc_new
        cur["wave14_tightened_probe_tensions"]["opt0_cs_vs_2x2pt"] = compute_probe_tension(old_npz["cs_prod"], zc_new)
        cur["all_rhat_cosmo_lt_1p01"] = all(max(m["rhat_cosmo"]) < 1.01 for m in cur["chains"].values())
        cur["max_rhat_cosmo"] = round(max(max(m["rhat_cosmo"]) for m in cur["chains"].values()), 5)
        cur["all_nl_dchi2_lt_1e11"] = all(m["nl_check_max_dchi2"] < 1e-11 for m in cur["chains"].values())
        cur["max_nl_check_dchi2"] = max(m["nl_check_max_dchi2"] for m in cur["chains"].values())

        out_json.write_text(json.dumps(sanitize_blinded_dict(cur), indent=2))
        np.savez_compressed(out_npz, **old_npz)
        log(
            f"Patched two2pt_opt0 -> all_rhat_cosmo_lt_1p01={cur['all_rhat_cosmo_lt_1p01']} "
            f"(max={cur['max_rhat_cosmo']:.5f})",
            t0,
        )
        return

    if args.stage == "map":
        log("=== WAVE 15 STAGE MAP: Cheap Exact-NL MAP/Fisher Pre-Check ===", t0)
        w6_splits = load_w6_ns_splits()
        specs = [
            ("joint_optB1", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global"), b3d, cfg)),
            ("joint_optC", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="none", drop_l2l3=True), b3d, cfg)),
            ("joint_optB1_drop_S1", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", drop_bin="S1"), b3d, cfg)),
            ("joint_optB1_drop_S2", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", drop_bin="S2"), b3d, cfg)),
            ("joint_optB1_drop_S3", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", drop_bin="S3"), b3d, cfg)),
            ("joint_optB1_drop_S4", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", drop_bin="S4"), b3d, cfg)),
            ("joint_optB1_free_bs2", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", bias_mode="nl_b1_b2_free_bs2"), b3d, cfg)),
            ("joint_optB1_tatt", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", use_tatt=True), b3d, cfg)),
            ("joint_optB1_north", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="north", w6_splits=w6_splits), b3d, cfg)),
            ("joint_optB1_south", build_joint_from_2d(build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="south", w6_splits=w6_splits), b3d, cfg)),
            ("three2pt_optB1_north", _pack_prob(build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="north", w6_splits=w6_splits), is_joint=False)),
            ("three2pt_optB1_south", _pack_prob(build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="south", w6_splits=w6_splits), is_joint=False)),
        ]
        scan: dict[str, Any] = {}
        for nm, pr in specs:
            rm = solve_exact_map_and_fisher(
                pr["y"], pr["C_inv"], pr["pred_jit"],
                pr["pnames"], pr["pmean"], pr["psig"], pr["lo"], pr["hi"], n_gn=8,
            )
            cov2 = np.asarray(rm["P_cov"][:2, :2], dtype=np.float64)
            fom = float(1.0 / np.sqrt(max(np.linalg.det(cov2), 1e-30)))
            dth = np.asarray(rm["th_map"][:2], dtype=np.float64) - map_anchor
            scan[nm] = {
                "n_data": pr["n_data"],
                "chi2_map": round(float(rm["chi2_map"]), 3),
                "fom_fisher": round(fom, 1),
                "sigma_om_fisher": round(float(np.sqrt(max(cov2[0, 0], 0.0))), 5),
                "sigma_s8_fisher": round(float(np.sqrt(max(cov2[1, 1], 0.0))), 5),
                "delta_om_map": round(float(dth[0]), 5),
                "delta_s8_map": round(float(dth[1]), 5),
            }
            log(
                f"  MAP {nm:22s}: chi2={rm['chi2_map']:.1f}/{pr['n_data']}, FoM={fom:.0f}, "
                f"sig(S8)={np.sqrt(cov2[1,1]):.4f}, dS8={dth[1]:+.4f}, dOm={dth[0]:+.4f}",
                t0,
            )
        st_map_json.write_text(json.dumps(sanitize_blinded_dict({"map_fisher_scan": scan}), indent=2))
        log(f"Stage MAP complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "s1":
        log("=== WAVE 15 STAGE S1: Core Anchors + Wave 14 Secondary Chain Tightening ===", t0)
        p_3x2_b1 = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="global")
        p_2x2_b1 = build_w15_2d_problem(base2d, cfg, probe_split="2x2pt", xlens_mode="global")
        p_3x2_0 = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="none")
        p_2x2_0 = build_w15_2d_problem(base2d, cfg, probe_split="2x2pt", xlens_mode="none")
        p_3x2_c = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="none", drop_l2l3=True)
        p_cs = _pack_prob(build_w15_2d_problem(base2d, cfg, probe_split="cs", xlens_mode="none"), is_joint=False)
        p_3d = build_w14_3d_only_problem(b3d, cfg)

        tasks = [
            ("joint_optB1", build_joint_from_2d(p_3x2_b1, b3d, cfg), 20261501, 140, 300, 2),
            ("joint_optC", build_joint_from_2d(p_3x2_c, b3d, cfg), 20261502, 140, 300, 2),
            ("three2pt_opt0", _pack_prob(p_3x2_0, False), 20261503, 180, 380, 3),
            ("two2pt_opt0", _pack_prob(p_2x2_0, False), 20261504, 220, 440, 3),
            ("three2pt_optB1", _pack_prob(p_3x2_b1, False), 20261505, 180, 380, 3),
            ("two2pt_optB1", _pack_prob(p_2x2_b1, False), 20261506, 160, 340, 2),
            ("cs_prod", p_cs, 20261507, 140, 280, 2),
            ("lsx_3d_only", p_3d, 20261508, 140, 280, 2),
        ]
        metas: dict[str, Any] = {}
        chains: dict[str, np.ndarray] = {}
        for nm, pr, sd, nb, ns, me in tasks:
            m, dc = run_hmc_chain_tight(nm, pr, map_anchor, seed=sd, n_burn=nb, n_steps=ns, max_extra_rounds=me, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_s1_json.write_text(json.dumps(sanitize_blinded_dict({"chains": metas}), indent=2))
        np.savez_compressed(st_s1_npz, **chains)
        log(f"Stage S1 complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "s2":
        log("=== WAVE 15 STAGE S2: Option B1 Joint S1-S4 Leave-One-Source-Bin-Out ===", t0)
        tasks = []
        for idx_s, sbin in enumerate(("S1", "S2", "S3", "S4")):
            p_2d = build_w15_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="global", drop_bin=sbin)
            tasks.append((f"joint_optB1_drop_{sbin}", build_joint_from_2d(p_2d, b3d, cfg), 20261511 + idx_s))
        metas = {}
        chains = {}
        for nm, pr, sd in tasks:
            m, dc = run_hmc_chain_tight(nm, pr, map_anchor, seed=sd, n_burn=140, n_steps=300, max_extra_rounds=2, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_s2_json.write_text(json.dumps(sanitize_blinded_dict({"chains": metas}), indent=2))
        np.savez_compressed(st_s2_npz, **chains)
        log(f"Stage S2 complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "s3":
        log("=== WAVE 15 STAGE S3: Option B1 N/S Footprint Split + Free b_{s^2} + TATT ===", t0)
        w6_splits = load_w6_ns_splits()
        p_n = build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="north", w6_splits=w6_splits)
        p_s = build_w15_2d_problem(base2d, cfg, xlens_mode="global", footprint_half="south", w6_splits=w6_splits)
        p_bs2 = build_w15_2d_problem(base2d, cfg, xlens_mode="global", bias_mode="nl_b1_b2_free_bs2")
        p_tatt = build_w15_2d_problem(base2d, cfg, xlens_mode="global", use_tatt=True)

        tasks = [
            ("joint_optB1_north", build_joint_from_2d(p_n, b3d, cfg), 20261521, 140, 300, 2),
            ("joint_optB1_south", build_joint_from_2d(p_s, b3d, cfg), 20261522, 140, 300, 2),
            ("three2pt_optB1_north", _pack_prob(p_n, False), 20261523, 180, 360, 2),
            ("three2pt_optB1_south", _pack_prob(p_s, False), 20261524, 180, 360, 2),
            ("joint_optB1_free_bs2", build_joint_from_2d(p_bs2, b3d, cfg), 20261525, 160, 340, 2),
            ("joint_optB1_tatt", build_joint_from_2d(p_tatt, b3d, cfg), 20261526, 160, 340, 2),
        ]
        metas = {}
        chains = {}
        for nm, pr, sd, nb, ns, me in tasks:
            m, dc = run_hmc_chain_tight(nm, pr, map_anchor, seed=sd, n_burn=nb, n_steps=ns, max_extra_rounds=me, t0=t0)
            metas[nm] = m
            chains[nm] = dc
        st_s3_json.write_text(json.dumps(sanitize_blinded_dict({"chains": metas}), indent=2))
        np.savez_compressed(st_s3_npz, **chains)
        log(f"Stage S3 complete in {time.time() - t0:.1f}s", t0)
        return

    # Stage merge: strictly zero-center relative to joint_optB1 mean (|ref_mean| < 1e-12)
    log("=== WAVE 15 STAGE MERGE: Strictly Zero-Centering & Computing Stress Scorecard ===", t0)
    d_map = json.loads(st_map_json.read_text()) if st_map_json.exists() else {"map_fisher_scan": {}}
    d1 = json.loads(st_s1_json.read_text())
    d2 = json.loads(st_s2_json.read_text())
    d3 = json.loads(st_s3_json.read_text())
    n1 = np.load(st_s1_npz)
    n2 = np.load(st_s2_npz)
    n3 = np.load(st_s3_npz)

    all_meta = {**d1["chains"], **d2["chains"], **d3["chains"]}
    all_raw = {k: np.asarray(n1[k], dtype=np.float64) for k in n1.files}
    all_raw.update({k: np.asarray(n2[k], dtype=np.float64) for k in n2.files})
    all_raw.update({k: np.asarray(n3[k], dtype=np.float64) for k in n3.files})

    ref_mean = np.mean(all_raw["joint_optB1"], axis=0)
    all_zc = {k: v - ref_mean[None, :] for k, v in all_raw.items()}
    ref_check = float(np.max(np.abs(np.mean(all_zc["joint_optB1"], axis=0))))
    if ref_check >= 1e-12:
        raise RuntimeError(f"Zero-centering check failed: {ref_check}")

    fom_ref = float(all_meta["joint_optB1"]["fom"])
    for k, m in all_meta.items():
        mu = np.mean(all_zc[k], axis=0)
        m["delta_om_vs_joint_optB1"] = round(float(mu[0]), 6)
        m["delta_s8_vs_joint_optB1"] = round(float(mu[1]), 6)
        m["delta_fom_pct_vs_joint_optB1"] = round((float(m["fom"]) / fom_ref - 1.0) * 100.0, 2)

    # Wave 14 tightened secondary probe tensions
    tensions = {
        "opt0_cs_vs_2x2pt": compute_probe_tension(all_zc["cs_prod"], all_zc["two2pt_opt0"]),
        "opt0_3d_vs_3x2pt": compute_probe_tension(all_zc["lsx_3d_only"], all_zc["three2pt_opt0"]),
        "optB1_cs_vs_2x2pt": compute_probe_tension(all_zc["cs_prod"], all_zc["two2pt_optB1"]),
        "optB1_3d_vs_3x2pt": compute_probe_tension(all_zc["lsx_3d_only"], all_zc["three2pt_optB1"]),
    }

    # Option B1 internal-consistency battery
    ic_battery = {
        "north_vs_south_2d_disjoint": compute_shift_vs_ref(
            all_zc["three2pt_optB1_north"], all_zc["three2pt_optB1_south"], mode="disjoint"
        ),
        "north_vs_south_joint": compute_shift_vs_ref(
            all_zc["joint_optB1_north"], all_zc["joint_optB1_south"], mode="disjoint"
        ),
        "north_joint_vs_full": compute_shift_vs_ref(
            all_zc["joint_optB1_north"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "south_joint_vs_full": compute_shift_vs_ref(
            all_zc["joint_optB1_south"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "drop_S1_vs_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_drop_S1"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "drop_S2_vs_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_drop_S2"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "drop_S3_vs_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_drop_S3"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "drop_S4_vs_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_drop_S4"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "free_bs2_vs_coev_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_free_bs2"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "tatt_vs_nla_optB1": compute_shift_vs_ref(
            all_zc["joint_optB1_tatt"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
        "optC_vs_optB1": compute_shift_vs_ref(
            all_zc["joint_optC"], all_zc["joint_optB1"], mode="subset_or_model"
        ),
    }

    all_rhat_cosmo_ok = all(max(m["rhat_cosmo"]) < 1.01 for m in all_meta.values())
    all_nl_ok = all(m["nl_check_max_dchi2"] < 1e-11 for m in all_meta.values())
    max_rhat_cosmo = max(max(m["rhat_cosmo"]) for m in all_meta.values())
    max_nl_dchi2 = max(m["nl_check_max_dchi2"] for m in all_meta.values())

    out = sanitize_blinded_dict({
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "blind_mode": stamp["BLIND_MODE"],
        "reference_frame": "joint_optB1 (strictly zero-centered: |mean| < 1e-12)",
        "ref_zero_center_abs_mean": ref_check,
        "n_chains": len(all_meta),
        "all_rhat_cosmo_lt_1p01": all_rhat_cosmo_ok,
        "max_rhat_cosmo": round(max_rhat_cosmo, 5),
        "all_nl_dchi2_lt_1e11": all_nl_ok,
        "max_nl_check_dchi2": max_nl_dchi2,
        "map_fisher_scan": d_map.get("map_fisher_scan", {}),
        "wave14_tightened_probe_tensions": tensions,
        "option_b1_internal_consistency": ic_battery,
        "chains": all_meta,
    })

    out_json = DATA_DIR / "wave15_option_b1_stress_suite.json"
    out_npz = CHAIN_DIR / "wave15_option_b1_stress_chains_zero_centered.npz"
    out_json.write_text(json.dumps(out, indent=2))
    np.savez_compressed(out_npz, **all_zc)

    for p in (st_map_json, st_s1_json, st_s1_npz, st_s2_json, st_s2_npz, st_s3_json, st_s3_npz):
        if p.exists():
            p.unlink()

    log(
        f"Merged {len(all_meta)} chains -> {out_json} | all_rhat_cosmo_lt_1p01={all_rhat_cosmo_ok} "
        f"(max={max_rhat_cosmo:.5f}) | all_nl_dchi2_lt_1e11={all_nl_ok} (max={max_nl_dchi2:.2e})",
        t0,
    )


if __name__ == "__main__":
    main()
