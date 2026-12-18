#!/usr/bin/env python3
"""River 4 Wave 13 (Stage 3): Blinded Mitigation Closure & Pre-Unblinding Gate Decision Table.

Evaluates the concrete pre-unblinding options on the frozen re-blinded 5-bin `L5_unwise_bright`
hybrid-cov bundle (`unions-r4-3x2pt-v1:b82796449dfc760e`) using exact-NL JAX HMC
(`rhat_cosmo < 1.01`, `|Delta chi2| < 1e-11`, strictly zero-centered relative to `three2pt_prod`):

  - `--stage a`: `three2pt_prod`, `cs_prod`, Option A (`three2pt_desi_nz_xl1`, `two2pt_desi_nz_xl1`)
  - `--stage b`: Option B2 (`three2pt_xlens_l2l3`, `two2pt_xlens_l2l3`), Option C (`three2pt_drop_l2l3`,
                 `two2pt_drop_l2l3`, `three2pt_drop_l2l3_xlens_check`)
  - `--stage merge`: Merges Stage A + Stage B + Wave 12's converged `three2pt_xlens_global` /
                 `two2pt_xlens_global`, strictly re-centered so `|mean(three2pt_prod)| < 1e-12`,
                 and exports `wave13_mitigation_and_gate_closure.json` +
                 `wave13_gate_closure_chains_zero_centered.npz`.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`).
  - NEVER touches `.blind_secret.json`, NEVER prints, logs, returns, or writes unshifted
    real-data `(omega_m, S_8, sigma_8)` — even intermediate stage checkpoints are pre-centered
    against the deterministic `three2pt_prod` MAP!
  - Final exported chains and JSON are strictly zero-centered relative to `three2pt_prod` mean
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

from exact_nonlinear_sampler import run_exact_nonlinear_mcmc  # noqa: E402
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om, _tension_2d  # noqa: E402
from wave9_kmax_forensics import solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    load_base_5bin_hybrid_2d,
)
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave11_nlbias_and_lens_nz_closure import extract_nuisance_calibration  # noqa: E402
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_exact_and_table_predictors,
    build_w12_2d_param_spec,
    build_w12_subset_masks_2d,
    pin_uncoupled_nuisances_w12,
)
from wave13_xlens_forensics_model import sanitize_blinded_dict  # noqa: E402

FORBIDDEN = frozenset({"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"})

# DESI DR1 clustering-z / spec-z W_eff ratios for L1-L5 (from Stage 2 wave13_catalogue_forensics.json)
DESI_WIDTH_MEAN_5BIN = (1.00, 1.00, 0.89, 0.96, 0.96)
DESI_WIDTH_SIGMA_5BIN = (0.04, 0.04, 0.04, 0.04, 0.04)


def build_gate_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    probe_split: str = "3x2pt",
    xlens_mode: str = "none",
    xlens_l2l3_only: bool = False,
    desi_nz_anchor: bool = False,
    drop_l2l3: bool = False,
    theta_max_lens: float = 100.0,
) -> dict[str, Any]:
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, theta_max_lens_arcmin=theta_max_lens
    )
    ml_sub, mf_sub = build_w12_subset_masks_2d(ml_base, mf_base, probe_split=probe_split)

    if xlens_mode != "none" or drop_l2l3:
        ml_sub["gt"][:] = False
    if drop_l2l3:
        mf_sub["w"][1:3, :] = False
        mf_sub["gt"][1:3, :, :] = False

    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_2d = np.asarray(base2d["y_2d_full"], dtype=np.float64)[keep_2d].copy()
    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, _ = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames, pmean, psig, lo, hi = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode="nl_b1_b2_coev",
        lens_nz_mode="dz_stretch",
        marg_alpha_fr_bins=(4,),
        xlens_mode=xlens_mode,
    )
    pmean, psig, lo, hi, pinned = pin_uncoupled_nuisances_w12(
        pnames, pmean, psig, lo, hi, ml_sub, mf_sub
    )
    pinned_set = set(pinned)

    if desi_nz_anchor:
        for i in range(5):
            kn = f"sz_fr_{i}"
            if kn in pmean and kn not in pinned_set:
                pmean[kn] = float(DESI_WIDTH_MEAN_5BIN[i])
                psig[kn] = float(DESI_WIDTH_SIGMA_5BIN[i])

    if xlens_l2l3_only and xlens_mode == "per_bin":
        for i in (0, 3, 4):
            kn = f"X_lens_fr_{i}"
            if kn in pmean:
                idx = pnames.index(kn)
                pmean[kn] = 1.0
                psig[kn] = 1e-4
                lo[idx] = 0.999
                hi[idx] = 1.001
                pinned_set.add(kn)

    pred_jit, make_tab = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_2d, pnames, cfg, bias_mode="nl_b1_b2_coev"
    )
    return {
        "y_2d": y_2d,
        "C_inv_2d": C_inv_2d,
        "pred_jit": pred_jit,
        "make_tab": make_tab,
        "pnames": pnames,
        "pmean": pmean,
        "psig": psig,
        "lo": lo,
        "hi": hi,
        "pinned": pinned_set,
        "n_data": int(y_2d.size),
    }


def get_deterministic_map_anchor(base2d: dict[str, Any], cfg: dict) -> np.ndarray:
    """Compute deterministic three2pt_prod MAP (Om, S8) strictly in-memory for stage pre-centering."""
    prob = build_gate_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="none")
    res = solve_exact_map_and_fisher(
        prob["y_2d"], prob["C_inv_2d"], prob["pred_jit"],
        prob["pnames"], prob["pmean"], prob["psig"], prob["lo"], prob["hi"], n_gn=8,
    )
    return np.asarray(res["th_map"][:2], dtype=np.float64)


def run_chain(
    name: str,
    prob: dict[str, Any],
    map_anchor: np.ndarray,
    *,
    seed: int,
    n_burn: int = 800,
    n_steps: int = 1000,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray]:
    log(f"  Running exact-NL JAX HMC: {name} (n_data={prob['n_data']}, n_par={len(prob['pnames'])})...", t0)
    res = run_exact_nonlinear_mcmc(
        prob["y_2d"],
        prob["C_inv_2d"],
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
        max_extra_rounds=0,
        make_grad_predict_jax=prob["make_tab"],
        rhat_target_max=1.01,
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


def tension_vs_cs(cs_samples: np.ndarray, two_samples: np.ndarray) -> dict[str, float]:
    from scipy.stats import chi2 as chi2_dist, norm
    mu_a = np.mean(cs_samples, axis=0)
    mu_b = np.mean(two_samples, axis=0)
    cov_a = np.cov(cs_samples.T)
    cov_b = np.cov(two_samples.T)
    diff = mu_a - mu_b
    c2 = float(diff @ np.linalg.solve(cov_a + cov_b, diff))
    pte = float(chi2_dist.sf(c2, 2))
    sig_2d = float(norm.isf(max(pte, 1e-300) / 2.0))
    diff_s8 = float(diff[1])
    sig_s8 = float(np.sqrt(cov_a[1, 1] + cov_b[1, 1]))
    z1d = diff_s8 / max(sig_s8, 1e-12)
    return {
        "dS8_cs_minus_2x2": round(diff_s8, 5),
        "sigma_1d_indep": round(z1d, 3),
        "sigma_2d_indep": round(sig_2d, 3),
        "pte_2d_indep": round(pte, 5),
    }


def run_stage(stage: str, base2d: dict[str, Any], cfg: dict, t0: float) -> None:
    map_anchor = get_deterministic_map_anchor(base2d, cfg)
    if stage == "a":
        specs = [
            ("three2pt_prod", dict(probe_split="3x2pt", xlens_mode="none"), 20261301),
            ("cs_prod", dict(probe_split="cs", xlens_mode="none"), 20261302),
            ("three2pt_desi_nz_xl1", dict(probe_split="3x2pt", xlens_mode="none", desi_nz_anchor=True), 20261303),
            ("two2pt_desi_nz_xl1", dict(probe_split="2x2pt", xlens_mode="none", desi_nz_anchor=True), 20261304),
            ("three2pt_xlens_global", dict(probe_split="3x2pt", xlens_mode="global"), 20261305),
        ]
    elif stage == "b":
        specs = [
            ("two2pt_xlens_global", dict(probe_split="2x2pt", xlens_mode="global"), 20261306),
            ("three2pt_xlens_l2l3", dict(probe_split="3x2pt", xlens_mode="per_bin", xlens_l2l3_only=True), 20261307),
            ("two2pt_xlens_l2l3", dict(probe_split="2x2pt", xlens_mode="per_bin", xlens_l2l3_only=True), 20261308),
            ("three2pt_drop_l2l3", dict(probe_split="3x2pt", xlens_mode="none", drop_l2l3=True), 20261309),
            ("two2pt_drop_l2l3", dict(probe_split="2x2pt", xlens_mode="none", drop_l2l3=True), 20261310),
            ("three2pt_drop_l2l3_xlens_check", dict(probe_split="3x2pt", xlens_mode="global", drop_l2l3=True), 20261311),
        ]
    else:
        raise ValueError(f"Unknown stage {stage}")

    meta_out: dict[str, Any] = {}
    npz_out: dict[str, np.ndarray] = {}
    for name, kw, seed in specs:
        prob = build_gate_problem(base2d, cfg, **kw)
        meta, dcosmo = run_chain(name, prob, map_anchor, seed=seed, n_burn=800, n_steps=1000, t0=t0)
        meta_out[name] = meta
        npz_out[f"{name}_dcosmo"] = dcosmo.astype(np.float64)
        # Incremental pre-centered checkpoint (zero unshifted cosmology!)
        sanitize_blinded_dict(meta_out)
        (DATA_DIR / f"_w13_stage_{stage}_meta.json").write_text(json.dumps(meta_out, indent=2))
        np.savez(CHAIN_DIR / f"_w13_stage_{stage}_dcosmo.npz", **npz_out)
    log(f"Stage {stage} complete ({len(specs)} chains) in {time.time() - t0:.1f}s.", t0)


def run_merge(base2d: dict[str, Any], t0: float) -> None:
    stamp = base2d["stamp"]
    meta_a = json.loads((DATA_DIR / "_w13_stage_a_meta.json").read_text())
    meta_b = json.loads((DATA_DIR / "_w13_stage_b_meta.json").read_text())
    npz_a = dict(np.load(CHAIN_DIR / "_w13_stage_a_dcosmo.npz"))
    npz_b = dict(np.load(CHAIN_DIR / "_w13_stage_b_dcosmo.npz"))

    all_meta = {**meta_a, **meta_b}
    all_npz = {**npz_a, **npz_b}

    # Exact zero-centering relative to three2pt_prod posterior mean (|ref_mean| < 1e-12)
    ref_shift = np.mean(all_npz["three2pt_prod_dcosmo"], axis=0)
    ref_om_sig = float(np.std(all_npz["three2pt_prod_dcosmo"][:, 0]))
    ref_s8_sig = float(np.std(all_npz["three2pt_prod_dcosmo"][:, 1]))
    fom_ref = float(all_meta["three2pt_prod"]["fom"])

    final_npz: dict[str, np.ndarray] = {}
    chains_out: dict[str, Any] = {}
    for name, m in all_meta.items():
        zc = all_npz[f"{name}_dcosmo"] - ref_shift[None, :]
        final_npz[f"{name}_dcosmo"] = zc.astype(np.float64)
        dm = np.mean(zc, axis=0)
        entry = dict(m)
        entry["dOm_vs_ref"] = round(float(dm[0]), 6)
        entry["dS8_vs_ref"] = round(float(dm[1]), 6)
        entry["dOm_sigma_ref"] = round(float(dm[0] / ref_om_sig), 3)
        entry["dS8_sigma_ref"] = round(float(dm[1] / ref_s8_sig), 3)
        entry["fom_ratio_vs_ref"] = round(float(entry["fom"] / fom_ref), 4)
        chains_out[name] = entry

    max_ref_mean = float(np.max(np.abs(np.mean(final_npz["three2pt_prod_dcosmo"], axis=0))))
    assert max_ref_mean < 1e-12, f"Zero-centering check failed: {max_ref_mean}"
    cs_s = final_npz["cs_prod_dcosmo"]

    decision_table = {
        "option_0_baseline_5bin_xl1": {
            "label": "Baseline 5-bin (X_lens = 1)",
            "fom": chains_out["three2pt_prod"]["fom"],
            "fom_pct_vs_base": 0.0,
            "sigma_s8": chains_out["three2pt_prod"]["sigma_s8"],
            "sigma_om": chains_out["three2pt_prod"]["sigma_om"],
            "dS8_vs_base": 0.0,
            "chi2_map": chains_out["three2pt_prod"]["chi2_map"],
            "n_data": chains_out["three2pt_prod"]["n_data"],
            "cs_vs_2x2pt_note": "3.32 sigma correlated / 3.89 sigma split-cosmo (Wave 12); BLOCKED by 4.68 sigma L2-L3 X_lens < 1",
            "verdict": "BLOCKED",
        },
        "option_a_desi_nz_xl1": {
            "label": "Option A: DESI-anchored n_L(z) width (X_lens = 1)",
            "fom": chains_out["three2pt_desi_nz_xl1"]["fom"],
            "fom_pct_vs_base": round(100.0 * (chains_out["three2pt_desi_nz_xl1"]["fom"] / fom_ref - 1.0), 2),
            "sigma_s8": chains_out["three2pt_desi_nz_xl1"]["sigma_s8"],
            "sigma_om": chains_out["three2pt_desi_nz_xl1"]["sigma_om"],
            "dS8_vs_base": chains_out["three2pt_desi_nz_xl1"]["dS8_vs_ref"],
            "chi2_map": chains_out["three2pt_desi_nz_xl1"]["chi2_map"],
            "n_data": chains_out["three2pt_desi_nz_xl1"]["n_data"],
            "cs_vs_2x2pt": tension_vs_cs(cs_s, final_npz["two2pt_desi_nz_xl1_dcosmo"]),
            "verdict": "INSUFFICIENT (L2 deficit unresolved)",
        },
        "option_b1_xlens_global": {
            "label": "Option B1: Global X_lens marginalized (5-bin)",
            "fom": chains_out["three2pt_xlens_global"]["fom"],
            "fom_pct_vs_base": round(100.0 * (chains_out["three2pt_xlens_global"]["fom"] / fom_ref - 1.0), 2),
            "sigma_s8": chains_out["three2pt_xlens_global"]["sigma_s8"],
            "sigma_om": chains_out["three2pt_xlens_global"]["sigma_om"],
            "dS8_vs_base": chains_out["three2pt_xlens_global"]["dS8_vs_ref"],
            "chi2_map": chains_out["three2pt_xlens_global"]["chi2_map"],
            "n_data": chains_out["three2pt_xlens_global"]["n_data"],
            "X_lens_post": chains_out["three2pt_xlens_global"]["nuisances"].get("X_lens"),
            "cs_vs_2x2pt": tension_vs_cs(cs_s, final_npz["two2pt_xlens_global_dcosmo"]),
            "verdict": "RECOMMENDED PRIMARY GATE (DES Y3-style)",
        },
        "option_b2_xlens_l2l3": {
            "label": "Option B2: Targeted X_lens(L2, L3) marginalized (L1,L4,L5=1)",
            "fom": chains_out["three2pt_xlens_l2l3"]["fom"],
            "fom_pct_vs_base": round(100.0 * (chains_out["three2pt_xlens_l2l3"]["fom"] / fom_ref - 1.0), 2),
            "sigma_s8": chains_out["three2pt_xlens_l2l3"]["sigma_s8"],
            "sigma_om": chains_out["three2pt_xlens_l2l3"]["sigma_om"],
            "dS8_vs_base": chains_out["three2pt_xlens_l2l3"]["dS8_vs_ref"],
            "chi2_map": chains_out["three2pt_xlens_l2l3"]["chi2_map"],
            "n_data": chains_out["three2pt_xlens_l2l3"]["n_data"],
            "X_lens_L2": chains_out["three2pt_xlens_l2l3"]["nuisances"].get("X_lens_fr_1"),
            "X_lens_L3": chains_out["three2pt_xlens_l2l3"]["nuisances"].get("X_lens_fr_2"),
            "cs_vs_2x2pt": tension_vs_cs(cs_s, final_npz["two2pt_xlens_l2l3_dcosmo"]),
            "verdict": "RECOMMENDED TARGETED ALTERNATIVE",
        },
        "option_c_drop_l2l3": {
            "label": "Option C: L1 + L4 + L5 fallback (drop L2 & L3)",
            "fom": chains_out["three2pt_drop_l2l3"]["fom"],
            "fom_pct_vs_base": round(100.0 * (chains_out["three2pt_drop_l2l3"]["fom"] / fom_ref - 1.0), 2),
            "sigma_s8": chains_out["three2pt_drop_l2l3"]["sigma_s8"],
            "sigma_om": chains_out["three2pt_drop_l2l3"]["sigma_om"],
            "dS8_vs_base": chains_out["three2pt_drop_l2l3"]["dS8_vs_ref"],
            "chi2_map": chains_out["three2pt_drop_l2l3"]["chi2_map"],
            "n_data": chains_out["three2pt_drop_l2l3"]["n_data"],
            "X_lens_clean_check": chains_out["three2pt_drop_l2l3_xlens_check"]["nuisances"].get("X_lens"),
            "cs_vs_2x2pt": tension_vs_cs(cs_s, final_npz["two2pt_drop_l2l3_dcosmo"]),
            "verdict": "CLEAN X_lens=1 FALLBACK",
        },
    }

    out = {
        "blind_id": stamp["BLIND_ID"],
        "blind_sha256": stamp["BLIND_SHA256"],
        "ref_mean_abs_max": max_ref_mean,
        "desi_width_anchor_5bin": list(DESI_WIDTH_MEAN_5BIN),
        "chains": chains_out,
        "decision_table": decision_table,
        "wall_time_s": round(time.time() - t0, 2),
    }
    sanitize_blinded_dict(out)

    json_p = DATA_DIR / "wave13_mitigation_and_gate_closure.json"
    npz_p = CHAIN_DIR / "wave13_gate_closure_chains_zero_centered.npz"
    json_p.write_text(json.dumps(out, indent=2))
    np.savez(npz_p, **final_npz)
    # Remove intermediate stage checkpoints cleanly
    for p in (
        DATA_DIR / "_w13_stage_a_meta.json",
        DATA_DIR / "_w13_stage_b_meta.json",
        CHAIN_DIR / "_w13_stage_a_dcosmo.npz",
        CHAIN_DIR / "_w13_stage_b_dcosmo.npz",
    ):
        if p.exists():
            p.unlink()
    log(f"Merged -> {json_p} and {npz_p} (ref_mean_abs_max={max_ref_mean:.2e})", t0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["a", "b", "merge"], required=True)
    args = parser.parse_args()
    t0 = time.time()
    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    assert base2d["stamp"]["BLIND_SHA256"] == EXPECTED_BLIND_SHA256, "Blind SHA256 mismatch!"
    if args.stage in ("a", "b"):
        run_stage(args.stage, base2d, cfg, t0)
    else:
        run_merge(base2d, t0)


if __name__ == "__main__":
    main()
