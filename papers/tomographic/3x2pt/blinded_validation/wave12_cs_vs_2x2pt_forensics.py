#!/usr/bin/env python3
"""River 4 Wave 12: Blinded 5-Bin `L5_unwise_bright` CS vs 2x2pt ~3 Sigma Tension Forensics.

Diagnoses the persistent `~3.0 sigma` (`PTE = 0.002-0.003`, `dS8_diff = +3.40 to +3.55 sigma`)
`CS vs 2x2pt` split found in River 4 Wave 11 on the frozen re-blinded 5-bin `L5_unwise_bright`
hybrid-cov baseline (`blind_sha256 = b82796449dfc760e`).

Modes:
  - `audit_a1_a2`: Cheap-first (< 2 core-hours):
      * Test A1: Strictly synthetic Muir-blinding artifact check across 8 blinding-envelope points
        and 4 bias/n(z) truth scenarios (ZERO access to `.blind_secret.json` or real data).
      * Test A2: Correlated-probe tension metric audit (`indep` vs exact Fisher/data-cov sandwich,
        correlated `Q_UDM`, correlated split-cosmology `Q_DMAP`, naive `Q_DMAP`) + 250 correlated
        synthetic 3x2pt Monte Carlo realizations drawn from the exact full hybrid covariance `C_3x2pt`.
  - `map_forensics`: Cheap-first (< 1 core-hour) exact-NL MAP + Fisher + nuisance-pull forensics on
      the strictly blinded 5-bin production model (`nl_b1_b2_coev + dz_stretch + alpha_5 + baryons`):
      * DES Y3-style `X_lens` (global & per-lens-bin `X_lens,1..5`) in `2x2pt` and `3x2pt`
      * Tomographic LOO & subset splits directly on `CS vs 2x2pt` (`drop_L1..L5`, `drop_S1..S4`,
        `L1_L3_only`, `L4_L5_only`, `xi_p` vs `xi_m`, `2x2pt_fr_only`, `gt_rmin_12`)
      * Shear-side vs Lens-side nuisance-pull forensics (`TATT`, `2x dz_s`, fixed `T_AGN`, fixed `sz_L`)
      * Exact probe-by-probe and bin-by-bin residual chi2 decomposition.
  - `stage_mcmc_a` / `stage_mcmc_b` / `merge`: Targeted converged exact-NL JAX HMC chains
      (`rhat_cosmo < 1.01`, `rhat_max < 1.01`, `|Delta chi2| < 1e-11`, strictly zero-centered at
      the frozen Wave 11 production reference, `< 35` core-hours total).

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER touches `.blind_secret.json`, NEVER prints, logs, returns, or writes unshifted real-data
    `(Omega_m, S_8, sigma_8)`.
  - Every final JSON and NPZ output is strictly zero-centered (`|mean(ref)| < 1e-12`).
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

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
)

ensure_narcissus_compat()

from blinding import apply_blind_atomic  # noqa: E402
from exact_nonlinear_sampler import run_exact_nonlinear_mcmc  # noqa: E402
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om, _tension_2d  # noqa: E402
from wave8_nonlinear_3d_joint_validation import _pack_raw_fit_for_stage  # noqa: E402
from wave9_kmax_forensics import solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    load_base_5bin_hybrid_2d,
)
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave11_nlbias_and_lens_nz_closure import (  # noqa: E402
    COSMO_FORBIDDEN_NAMES,
    _checkpoint_load,
    _checkpoint_save,
    extract_nuisance_calibration,
)
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_exact_and_table_predictors,
    build_w12_2d_param_spec,
    build_w12_subset_masks_2d,
    compute_correlated_probe_tension,
    compute_exact_jacobian,
    pin_uncoupled_nuisances_w12,
)

FORBIDDEN_EXTENDED = frozenset({"omega_m", "S_8", "sigma_8", "omega_m_2x2", "S_8_2x2"})


def slice_w12_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    probe_split: str = "3x2pt",
    drop_bin: str | None = None,
    r_min_gg_mpch: float = 8.0,
    r_min_gk_mpch: float = 6.0,
    bias_mode: str = "nl_b1_b2_coev",
    lens_nz_mode: str = "dz_stretch",
    marg_alpha_fr_bins: tuple[int, ...] = (4,),
    log10_T_AGN_prior: tuple[float, float, float, float] | None = None,
    xlens_mode: str = "none",
    use_tatt: bool = False,
    dz_s_prior_scale: float = 1.0,
    split_cosmo: bool = False,
    pin_uncoupled: bool = True,
    y_2d_full_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Slice a Wave 12 2D problem with arbitrary probe splits, bin drops, X_lens, TATT, or split_cosmo."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx,
        eng_fr,
        cfg,
        r_min_gg_mpch=r_min_gg_mpch,
        r_min_gk_mpch=r_min_gk_mpch,
        theta_max_lens_arcmin=100.0,
    )
    ml_sub, mf_sub = build_w12_subset_masks_2d(
        ml_base, mf_base, probe_split=probe_split, drop_bin=drop_bin
    )
    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_src = base2d["y_2d_full"] if y_2d_full_override is None else y_2d_full_override
    y_2d = np.asarray(y_src, dtype=np.float64)[keep_2d].copy()

    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode=bias_mode,
        lens_nz_mode=lens_nz_mode,
        marg_alpha_fr_bins=marg_alpha_fr_bins,
        log10_T_AGN_prior=log10_T_AGN_prior,
        xlens_mode=xlens_mode,
        use_tatt=use_tatt,
        dz_s_prior_scale=dz_s_prior_scale,
        split_cosmo=split_cosmo,
    )
    pinned: list[str] = []
    if pin_uncoupled:
        pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_w12(
            pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, ml_sub, mf_sub
        )

    pred_2d_jit, make_tab_2d = build_w12_2d_exact_and_table_predictors(
        eng_lsx,
        eng_fr,
        keep_2d,
        pnames_2d,
        cfg,
        bias_mode=bias_mode,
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
        "ml_sub": ml_sub,
        "mf_sub": mf_sub,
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
        "n_counts": n_counts,
    }


def _extract_map_nuisances(
    m_res: dict[str, Any],
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    pinned: list[str],
) -> dict[str, dict[str, float]]:
    """Extract strictly non-cosmological MAP nuisance values, Fisher sigmas, and pulls."""
    th = np.asarray(m_res["th_map"], dtype=np.float64)
    cov_f = np.asarray(m_res["P_cov"], dtype=np.float64)
    pinned_set = set(pinned)
    out: dict[str, dict[str, float]] = {}
    for i, nm in enumerate(pnames):
        if nm in FORBIDDEN_EXTENDED or nm in pinned_set:
            continue
        mu_pr = float(pmean[nm])
        sd_pr = float(psig[nm])
        val = float(th[i])
        sd_f = float(np.sqrt(max(cov_f[i, i], 1e-16)))
        out[nm] = {
            "map": round(val, 5),
            "fisher_sigma": round(sd_f, 5),
            "prior_mean": round(mu_pr, 5),
            "prior_sigma": round(sd_pr, 5),
            "pull_prior_sigma": round((val - mu_pr) / max(sd_pr, 1e-8), 3),
            "sigma_post_over_prior": round(sd_f / max(sd_pr, 1e-8), 4),
        }
    return out


def _map_pair_tension(
    m_cs: dict[str, Any],
    m_2x2: dict[str, Any],
    b_cs: dict[str, Any],
    b_2x2: dict[str, Any],
    cov_total: np.ndarray,
    *,
    m_3x2: dict[str, Any] | None = None,
    b_3x2: dict[str, Any] | None = None,
    m_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact independent & correlated MAP/Fisher tension between CS and 2x2pt."""
    diff_AB = np.asarray(m_cs["th_map"][:2] - m_2x2["th_map"][:2], dtype=np.float64)
    cov_A = np.asarray(m_cs["P_cov"][:2, :2], dtype=np.float64)
    cov_B = np.asarray(m_2x2["P_cov"][:2, :2], dtype=np.float64)

    J_A = compute_exact_jacobian(
        b_cs["pred_2d_jit"], m_cs["th_map"], b_cs["pnames_2d"], b_cs["psig_2d"], b_cs["lo_2d"], b_cs["hi_2d"]
    )
    J_B = compute_exact_jacobian(
        b_2x2["pred_2d_jit"], m_2x2["th_map"], b_2x2["pnames_2d"], b_2x2["psig_2d"], b_2x2["lo_2d"], b_2x2["hi_2d"]
    )
    piv_A = np.array([1.0 / (b_cs["psig_2d"][p] ** 2) for p in b_cs["pnames_2d"]], dtype=np.float64)
    piv_B = np.array([1.0 / (b_2x2["psig_2d"][p] ** 2) for p in b_2x2["pnames_2d"]], dtype=np.float64)

    C_AB = cov_total[np.ix_(b_cs["keep_2d"], b_2x2["keep_2d"])]

    kwargs: dict[str, Any] = {
        "chi2_A": float(m_cs["chi2_map"]),
        "chi2_B": float(m_2x2["chi2_map"]),
    }
    if m_3x2 is not None and b_3x2 is not None:
        J_3 = compute_exact_jacobian(
            b_3x2["pred_2d_jit"], m_3x2["th_map"], b_3x2["pnames_2d"], b_3x2["psig_2d"], b_3x2["lo_2d"], b_3x2["hi_2d"]
        )
        piv_3 = np.array([1.0 / (b_3x2["psig_2d"][p] ** 2) for p in b_3x2["pnames_2d"]], dtype=np.float64)
        idx_full = np.flatnonzero(b_3x2["keep_2d"])
        idx_B_abs = np.flatnonzero(b_2x2["keep_2d"])
        idx_B_in_full = np.searchsorted(idx_full, idx_B_abs)
        kwargs.update(
            {
                "diff_cosmo_3x2_minus_B": np.asarray(m_3x2["th_map"][:2] - m_2x2["th_map"][:2], dtype=np.float64),
                "J_3x2": J_3,
                "C_inv_3x2": b_3x2["C_inv_2d"],
                "prior_iv_3x2": piv_3,
                "C_full": b_3x2["C_2d"],
                "idx_B_in_full": idx_B_in_full,
                "chi2_3x2_shared": float(m_3x2["chi2_map"]),
            }
        )
    if m_split is not None:
        kwargs["chi2_3x2_split"] = float(m_split["chi2_map"])

    return compute_correlated_probe_tension(
        diff_cosmo_AB=diff_AB,
        cov_post_A=cov_A,
        cov_post_B=cov_B,
        J_A=J_A,
        C_inv_A=b_cs["C_inv_2d"],
        prior_iv_A=piv_A,
        J_B=J_B,
        C_inv_B=b_2x2["C_inv_2d"],
        prior_iv_B=piv_B,
        C_AA=b_cs["C_2d"],
        C_BB=b_2x2["C_2d"],
        C_AB=C_AB,
        **kwargs,
    )


def run_audit_a1_a2(cfg: dict, t0: float, n_mocks: int = 250) -> None:
    """Test A1 (Synthetic Blinding-Artifact Check) + Test A2 (Correlated-Probe Tension & Mock PTE)."""
    log("=== WAVE 12 MODE: audit_a1_a2 (Test A1 synthetic blinding + Test A2 correlated PTE) ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])

    # ------------------------------------------------------------------
    # TEST A1: Strictly Synthetic Muir-Blinding Artifact Check
    # (ZERO access to .blind_secret.json or real data!)
    # ------------------------------------------------------------------
    log("--- Test A1: Synthetic Muir-blinding artifact check (8 envelope points x 4 truth cases) ---", t0)
    # Build full-vector (unmasked) exact FAST-PT 1-loop predictor to generate synthetic 3x2pt truths
    n_xip = eng_lsx.bessel["xi_p"].shape[0] * 10
    n_xim = eng_lsx.bessel["xi_m"].shape[0] * 10
    n_gt1 = eng_lsx.nz_l.shape[1] * 4 * eng_lsx.bessel["gt"].shape[0]
    n_w1 = eng_lsx.nz_l.shape[1] * eng_lsx.bessel["w"].shape[0]
    n_gt2 = eng_fr.nz_l.shape[1] * 4 * eng_fr.bessel["gt"].shape[0]
    n_w2 = eng_fr.nz_l.shape[1] * eng_fr.bessel["w"].shape[0]
    n_full_raw = n_xip + n_xim + n_gt1 + n_w1 + n_gt2 + n_w2
    keep_all = np.ones(n_full_raw, dtype=bool)

    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)
    pnames_full, pmean_full, psig_full, lo_full, hi_full = build_w12_2d_param_spec(
        eng_lsx, eng_fr, cfg, bias_mode="nl_b1_b2_coev", lens_nz_mode="dz_stretch", marg_alpha_fr_bins=(4,)
    )
    pred_full_exact, _ = build_w12_2d_exact_and_table_predictors(
        eng_lsx, eng_fr, keep_all, pnames_full, cfg, bias_mode="nl_b1_b2_coev"
    )
    ml_base, mf_base = build_w11_scale_masks_2d(eng_lsx, eng_fr, cfg, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    masks_lsx_raw = {**ml_base, "w": np.ones_like(ml_base["w"], dtype=bool)}

    # Pre-build CS and 2x2pt problem templates (structure & predictors reused across synthetic vectors)
    b_cs_tmpl = slice_w12_2d_problem(base2d, cfg, probe_split="cs")
    b_2x2_tmpl = slice_w12_2d_problem(base2d, cfg, probe_split="2x2pt")
    b_3x2_tmpl = slice_w12_2d_problem(base2d, cfg, probe_split="3x2pt")
    b_split_tmpl = slice_w12_2d_problem(base2d, cfg, probe_split="3x2pt", split_cosmo=True)

    # Fast table predictors on wide box covering the full blinding envelope for A1 + A2
    om_box = np.array([0.16, 0.52])
    s8_box = np.array([0.55, 1.05])
    tab_cs = b_cs_tmpl["make_tab_2d"](om_box, s8_box)
    tab_2x2 = b_2x2_tmpl["make_tab_2d"](om_box, s8_box)
    tab_3x2 = b_3x2_tmpl["make_tab_2d"](om_box, s8_box)
    tab_split = b_split_tmpl["make_tab_2d"](om_box, s8_box)

    def _unpack_full_to_dvs(vec: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        o = 0
        s_xip = (10, eng_lsx.bessel["xi_p"].shape[0])
        s_xim = (10, eng_lsx.bessel["xi_m"].shape[0])
        s_gt1 = (eng_lsx.nz_l.shape[1], 4, eng_lsx.bessel["gt"].shape[0])
        s_w1 = (eng_lsx.nz_l.shape[1], eng_lsx.bessel["w"].shape[0])
        s_gt2 = (eng_fr.nz_l.shape[1], 4, eng_fr.bessel["gt"].shape[0])
        s_w2 = (eng_fr.nz_l.shape[1], eng_fr.bessel["w"].shape[0])
        xip = vec[o : o + n_xip].reshape(s_xip); o += n_xip
        xim = vec[o : o + n_xim].reshape(s_xim); o += n_xim
        gt1 = vec[o : o + n_gt1].reshape(s_gt1); o += n_gt1
        w1 = vec[o : o + n_w1].reshape(s_w1); o += n_w1
        gt2 = vec[o : o + n_gt2].reshape(s_gt2); o += n_gt2
        w2 = vec[o : o + n_w2].reshape(s_w2); o += n_w2
        return (
            {"xi_p": xip, "xi_m": xim, "gt": gt1, "w": w1},
            {"xi_p": xip, "xi_m": xim, "gt": gt2, "w": w2},
        )

    def _pack_dvs_to_full(dv1: dict[str, np.ndarray], dv2: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [
                dv1["xi_p"].reshape(-1),
                dv1["xi_m"].reshape(-1),
                dv1["gt"].reshape(-1),
                dv1["w"].reshape(-1),
                dv2["gt"].reshape(-1),
                dv2["w"].reshape(-1),
            ]
        )

    truth_scenarios: dict[str, dict[str, float]] = {
        "fid_b1_b2_0": {},
        "high_b1_pos_b2": {
            **{f"b1_fr_{k}": 1.25 * float(eng_fr.lens_meta["b1_fid"][k]) for k in range(5)},
            **{f"b2_fr_{k}": 0.5 for k in range(5)},
        },
        "low_b1_neg_b2": {
            **{f"b1_fr_{k}": 0.80 * float(eng_fr.lens_meta["b1_fid"][k]) for k in range(5)},
            **{f"b2_fr_{k}": -0.3 for k in range(5)},
        },
        "narrow_lens_sz": {
            "sz_fr_0": 0.90,
            "sz_fr_1": 0.75,
            "sz_fr_2": 0.78,
            "sz_fr_3": 0.90,
            "sz_fr_4": 1.00,
        },
    }
    blind_grid: list[tuple[str, float, float]] = [
        ("null_0_0", 0.0, 0.0),
        ("dOm_p0p08", +0.08, 0.0),
        ("dOm_m0p08", -0.08, 0.0),
        ("dS8_p0p06", 0.0, +0.06),
        ("dS8_m0p06", 0.0, -0.06),
        ("diag_pp", +0.055, +0.045),
        ("diag_mp", -0.055, +0.045),
        ("diag_pm", +0.055, -0.045),
        ("diag_mm", -0.055, -0.045),
    ]

    a1_results: dict[str, Any] = {}
    max_abs_dS8_a1 = 0.0
    max_abs_nsig_a1 = 0.0
    for sc_name, overrides in truth_scenarios.items():
        th_true = np.array([pmean_full[p] for p in pnames_full], dtype=np.float64)
        for p_k, val in overrides.items():
            th_true[pnames_full.index(p_k)] = float(val)
        y_true_full = np.asarray(pred_full_exact(jnp.asarray(th_true)), dtype=np.float64)
        dv1_true, dv2_true = _unpack_full_to_dvs(y_true_full)
        sc_rows: list[dict[str, Any]] = []
        for b_lbl, d_om, d_s8 in blind_grid:
            pt = (om_fid + d_om, s8_fid + d_s8)
            dv1_b, _ = apply_blind_atomic(dv1_true, eng_lsx, masks_lsx_raw, throwaway_point=pt)
            dv2_b, _ = apply_blind_atomic(dv2_true, eng_fr, mf_base, throwaway_point=pt)
            y_b_full = _pack_dvs_to_full(dv1_b, dv2_b)

            init_pt = {"omega_m": pt[0], "S_8": pt[1]}
            m_cs_b = solve_exact_map_and_fisher(
                y_b_full[b_cs_tmpl["keep_2d"]],
                b_cs_tmpl["C_inv_2d"],
                tab_cs,
                b_cs_tmpl["pnames_2d"],
                b_cs_tmpl["pmean_2d"],
                b_cs_tmpl["psig_2d"],
                b_cs_tmpl["lo_2d"],
                b_cs_tmpl["hi_2d"],
                init_center=init_pt,
                n_gn=8,
            )
            m_2x2_b = solve_exact_map_and_fisher(
                y_b_full[b_2x2_tmpl["keep_2d"]],
                b_2x2_tmpl["C_inv_2d"],
                tab_2x2,
                b_2x2_tmpl["pnames_2d"],
                b_2x2_tmpl["pmean_2d"],
                b_2x2_tmpl["psig_2d"],
                b_2x2_tmpl["lo_2d"],
                b_2x2_tmpl["hi_2d"],
                init_center=init_pt,
                n_gn=8,
            )
            diff_om = float(m_cs_b["th_map"][0] - m_2x2_b["th_map"][0])
            diff_s8 = float(m_cs_b["th_map"][1] - m_2x2_b["th_map"][1])
            cov_ind = m_cs_b["P_cov"][:2, :2] + m_2x2_b["P_cov"][:2, :2]
            c2_2d = float(np.array([diff_om, diff_s8]) @ np.linalg.solve(cov_ind, np.array([diff_om, diff_s8])))
            pte_2d = float(chi2_dist.sf(c2_2d, 2.0))
            nsig_2d = float(np.sqrt(chi2_dist.isf(max(pte_2d, 1e-15), 1.0))) if pte_2d < 1.0 else 0.0
            ds8_sig = diff_s8 / float(np.sqrt(cov_ind[1, 1]))
            max_abs_dS8_a1 = max(max_abs_dS8_a1, abs(diff_s8))
            max_abs_nsig_a1 = max(max_abs_nsig_a1, nsig_2d)
            sc_rows.append(
                {
                    "blind_label": b_lbl,
                    "dOm_shift": d_om,
                    "dS8_shift": d_s8,
                    "dS8_cs_minus_2x2": round(diff_s8, 5),
                    "dOm_cs_minus_2x2": round(diff_om, 5),
                    "dS8_sigma_indep": round(ds8_sig, 3),
                    "n_sigma_2d_indep": round(nsig_2d, 3),
                    "chi2_cs": round(float(m_cs_b["chi2_map"]), 3),
                    "chi2_2x2": round(float(m_2x2_b["chi2_map"]), 3),
                }
            )
        a1_results[sc_name] = sc_rows
        worst = max(sc_rows, key=lambda r: abs(r["dS8_cs_minus_2x2"]))
        log(
            f"  [A1] {sc_name:18s}: max |dS8(CS-2x2)|={abs(worst['dS8_cs_minus_2x2']):.5f} "
            f"({worst['dS8_sigma_indep']:+.2f}sig, 2D={worst['n_sigma_2d_indep']:.2f}sig) at {worst['blind_label']}",
            t0,
        )

    # ------------------------------------------------------------------
    # TEST A2: Correlated-Probe Tension Metric Audit on Blinded Real Data
    #          + 250-Mock Correlated Synthetic PTE
    # ------------------------------------------------------------------
    log("--- Test A2: Exact correlated-probe tension metrics on blinded 5-bin production model ---", t0)
    m_cs_real = solve_exact_map_and_fisher(
        b_cs_tmpl["y_2d"], b_cs_tmpl["C_inv_2d"], b_cs_tmpl["pred_2d_jit"],
        b_cs_tmpl["pnames_2d"], b_cs_tmpl["pmean_2d"], b_cs_tmpl["psig_2d"], b_cs_tmpl["lo_2d"], b_cs_tmpl["hi_2d"],
        n_gn=10,
    )
    m_2x2_real = solve_exact_map_and_fisher(
        b_2x2_tmpl["y_2d"], b_2x2_tmpl["C_inv_2d"], b_2x2_tmpl["pred_2d_jit"],
        b_2x2_tmpl["pnames_2d"], b_2x2_tmpl["pmean_2d"], b_2x2_tmpl["psig_2d"], b_2x2_tmpl["lo_2d"], b_2x2_tmpl["hi_2d"],
        n_gn=10,
    )
    m_3x2_real = solve_exact_map_and_fisher(
        b_3x2_tmpl["y_2d"], b_3x2_tmpl["C_inv_2d"], b_3x2_tmpl["pred_2d_jit"],
        b_3x2_tmpl["pnames_2d"], b_3x2_tmpl["pmean_2d"], b_3x2_tmpl["psig_2d"], b_3x2_tmpl["lo_2d"], b_3x2_tmpl["hi_2d"],
        n_gn=10,
    )
    init_split = {
        "omega_m": float(m_cs_real["th_map"][0]),
        "S_8": float(m_cs_real["th_map"][1]),
        "omega_m_2x2": float(m_2x2_real["th_map"][0]),
        "S_8_2x2": float(m_2x2_real["th_map"][1]),
    }
    m_split_real = solve_exact_map_and_fisher(
        b_split_tmpl["y_2d"], b_split_tmpl["C_inv_2d"], b_split_tmpl["pred_2d_jit"],
        b_split_tmpl["pnames_2d"], b_split_tmpl["pmean_2d"], b_split_tmpl["psig_2d"],
        b_split_tmpl["lo_2d"], b_split_tmpl["hi_2d"],
        init_center=init_split,
        n_gn=10,
    )

    real_tension_map = _map_pair_tension(
        m_cs_real, m_2x2_real, b_cs_tmpl, b_2x2_tmpl, base2d["cov2d_info"]["cov_total"],
        m_3x2=m_3x2_real, b_3x2=b_3x2_tmpl, m_split=m_split_real,
    )
    # Also compute split-cosmo parameter difference from m_split_real
    i_om2 = b_split_tmpl["pnames_2d"].index("omega_m_2x2")
    i_s82 = b_split_tmpl["pnames_2d"].index("S_8_2x2")
    diff_split_s8 = float(m_split_real["th_map"][1] - m_split_real["th_map"][i_s82])
    diff_split_om = float(m_split_real["th_map"][0] - m_split_real["th_map"][i_om2])
    cov_sp = m_split_real["P_cov"]
    var_diff_s8_sp = float(cov_sp[1, 1] + cov_sp[i_s82, i_s82] - 2.0 * cov_sp[1, i_s82])
    real_tension_map["split_cosmo_joint_fit"] = {
        "dS8_cs_minus_2x2": round(diff_split_s8, 5),
        "dOm_cs_minus_2x2": round(diff_split_om, 5),
        "sigma_diff_S8": round(float(np.sqrt(max(var_diff_s8_sp, 1e-12))), 5),
        "dS8_sigma": round(diff_split_s8 / float(np.sqrt(max(var_diff_s8_sp, 1e-12))), 3),
    }

    log(
        f"  [A2 Real MAP] rho(S8_CS, S8_2x2)={real_tension_map['rho_data_S8_AB']:+.3f}, "
        f"indep={real_tension_map['indep']['n_sigma_2d']:.2f}sig (dS8={real_tension_map['indep']['dS8_sigma']:+.2f}sig), "
        f"corr_post={real_tension_map['corr_post_cov']['n_sigma_2d']:.2f}sig (dS8={real_tension_map['corr_post_cov']['dS8_sigma']:+.2f}sig), "
        f"Q_UDM={real_tension_map['q_udm_corr']['Q_UDM']:.2f} ({real_tension_map['q_udm_corr']['n_sigma']:.2f}sig), "
        f"Q_DMAP_corr={real_tension_map['q_dmap_corr']['Q_DMAP']:.2f} ({real_tension_map['q_dmap_corr']['n_sigma']:.2f}sig, "
        f"PTE={real_tension_map['q_dmap_corr']['pte']:.5f})",
        t0,
    )

    # Also audit Wave 11 MCMC chains with exact correlated sandwich covariance
    w10_npz = np.load(CHAIN_DIR / "wave10_preunblinding_chains_zero_centered.npz")
    w11_npz = np.load(CHAIN_DIR / "wave11_nlbias_lens_nz_chains_zero_centered.npz")
    cs_zc = np.asarray(w10_npz["probe_cs_dOm_dS8"], dtype=np.float64)
    two2_zc = np.asarray(w11_npz["two2pt_prod_candidate_full_dOm_dS8"], dtype=np.float64)
    diff_mcmc = np.mean(cs_zc, axis=0) - np.mean(two2_zc, axis=0)
    cov_cs_mcmc = np.cov(cs_zc.T)
    cov_2x2_mcmc = np.cov(two2_zc.T)

    J_A_r = compute_exact_jacobian(
        b_cs_tmpl["pred_2d_jit"], m_cs_real["th_map"], b_cs_tmpl["pnames_2d"], b_cs_tmpl["psig_2d"], b_cs_tmpl["lo_2d"], b_cs_tmpl["hi_2d"]
    )
    J_B_r = compute_exact_jacobian(
        b_2x2_tmpl["pred_2d_jit"], m_2x2_real["th_map"], b_2x2_tmpl["pnames_2d"], b_2x2_tmpl["psig_2d"], b_2x2_tmpl["lo_2d"], b_2x2_tmpl["hi_2d"]
    )
    piv_A_r = np.array([1.0 / (b_cs_tmpl["psig_2d"][p] ** 2) for p in b_cs_tmpl["pnames_2d"]], dtype=np.float64)
    piv_B_r = np.array([1.0 / (b_2x2_tmpl["psig_2d"][p] ** 2) for p in b_2x2_tmpl["pnames_2d"]], dtype=np.float64)
    C_AB_r = base2d["cov2d_info"]["cov_total"][np.ix_(b_cs_tmpl["keep_2d"], b_2x2_tmpl["keep_2d"])]
    w11_mcmc_corr_audit = compute_correlated_probe_tension(
        diff_cosmo_AB=diff_mcmc,
        cov_post_A=cov_cs_mcmc,
        cov_post_B=cov_2x2_mcmc,
        J_A=J_A_r,
        C_inv_A=b_cs_tmpl["C_inv_2d"],
        prior_iv_A=piv_A_r,
        J_B=J_B_r,
        C_inv_B=b_2x2_tmpl["C_inv_2d"],
        prior_iv_B=piv_B_r,
        C_AA=b_cs_tmpl["C_2d"],
        C_BB=b_2x2_tmpl["C_2d"],
        C_AB=C_AB_r,
    )
    log(
        f"  [A2 W11 MCMC] indep={w11_mcmc_corr_audit['indep']['n_sigma_2d']:.2f}sig "
        f"(PTE={w11_mcmc_corr_audit['indep']['pte_2d']:.4f}) -> "
        f"corr_post={w11_mcmc_corr_audit['corr_post_cov']['n_sigma_2d']:.2f}sig "
        f"(PTE={w11_mcmc_corr_audit['corr_post_cov']['pte_2d']:.5f})",
        t0,
    )

    # 250 correlated synthetic 3x2pt mock realizations drawn from the exact full hybrid covariance C_3x2pt
    log(f"--- Test A2 Mock PTE: Running {n_mocks} correlated synthetic 3x2pt realizations ---", t0)
    th_fid_3x2 = np.array([b_3x2_tmpl["pmean_2d"][p] for p in b_3x2_tmpl["pnames_2d"]], dtype=np.float64)
    y_fid_3x2 = np.asarray(b_3x2_tmpl["pred_2d_jit"](jnp.asarray(th_fid_3x2)), dtype=np.float64)

    # Map indices of CS and 2x2pt inside 3x2pt
    idx_3x2_abs = np.flatnonzero(b_3x2_tmpl["keep_2d"])
    idx_cs_in_3x2 = np.searchsorted(idx_3x2_abs, np.flatnonzero(b_cs_tmpl["keep_2d"]))
    idx_2x2_in_3x2 = np.searchsorted(idx_3x2_abs, np.flatnonzero(b_2x2_tmpl["keep_2d"]))

    # Cholesky of full hybrid C_3x2pt (symmetrized + tiny jitter if needed)
    C_3x2_sym = 0.5 * (b_3x2_tmpl["C_2d"] + b_3x2_tmpl["C_2d"].T)
    L_chol = np.linalg.cholesky(C_3x2_sym)

    # Precompute fiducial sandwich covariance for fast per-mock Q_UDM & corr_2d scoring
    J_cs_fid = compute_exact_jacobian(
        tab_cs, np.array([b_cs_tmpl["pmean_2d"][p] for p in b_cs_tmpl["pnames_2d"]]),
        b_cs_tmpl["pnames_2d"], b_cs_tmpl["psig_2d"], b_cs_tmpl["lo_2d"], b_cs_tmpl["hi_2d"],
    )
    J_2x2_fid = compute_exact_jacobian(
        tab_2x2, np.array([b_2x2_tmpl["pmean_2d"][p] for p in b_2x2_tmpl["pnames_2d"]]),
        b_2x2_tmpl["pnames_2d"], b_2x2_tmpl["psig_2d"], b_2x2_tmpl["lo_2d"], b_2x2_tmpl["hi_2d"],
    )
    J_3x2_fid = compute_exact_jacobian(
        tab_3x2, th_fid_3x2,
        b_3x2_tmpl["pnames_2d"], b_3x2_tmpl["psig_2d"], b_3x2_tmpl["lo_2d"], b_3x2_tmpl["hi_2d"],
    )
    piv_3_fid = np.array([1.0 / (b_3x2_tmpl["psig_2d"][p] ** 2) for p in b_3x2_tmpl["pnames_2d"]], dtype=np.float64)
    F_cs_f = J_cs_fid.T @ b_cs_tmpl["C_inv_2d"] @ J_cs_fid + np.diag(piv_A_r)
    F_2x2_f = J_2x2_fid.T @ b_2x2_tmpl["C_inv_2d"] @ J_2x2_fid + np.diag(piv_B_r)
    F_3x2_f = J_3x2_fid.T @ b_3x2_tmpl["C_inv_2d"] @ J_3x2_fid + np.diag(piv_3_fid)
    K_cs_f = np.linalg.solve(F_cs_f, J_cs_fid.T @ b_cs_tmpl["C_inv_2d"])[:2, :]
    K_2x2_f = np.linalg.solve(F_2x2_f, J_2x2_fid.T @ b_2x2_tmpl["C_inv_2d"])[:2, :]
    K_3x2_f = np.linalg.solve(F_3x2_f, J_3x2_fid.T @ b_3x2_tmpl["C_inv_2d"])[:2, :]
    K_2x2_pad = np.zeros_like(K_3x2_f)
    K_2x2_pad[:, idx_2x2_in_3x2] = K_2x2_f
    cov_udm_fid = (K_3x2_f - K_2x2_pad) @ C_3x2_sym @ (K_3x2_f - K_2x2_pad).T

    rng = np.random.default_rng(20261218)
    mock_dS8 = np.zeros(n_mocks, dtype=np.float64)
    mock_dOm = np.zeros(n_mocks, dtype=np.float64)
    mock_q_udm = np.zeros(n_mocks, dtype=np.float64)
    mock_q_dmap = np.zeros(n_mocks, dtype=np.float64)
    mock_nsig_indep = np.zeros(n_mocks, dtype=np.float64)
    exact_vs_tab_max_ds8 = 0.0

    for i_m in range(n_mocks):
        y_m = y_fid_3x2 + L_chol @ rng.standard_normal(len(y_fid_3x2))
        m_cs_m = solve_exact_map_and_fisher(
            y_m[idx_cs_in_3x2], b_cs_tmpl["C_inv_2d"], tab_cs,
            b_cs_tmpl["pnames_2d"], b_cs_tmpl["pmean_2d"], b_cs_tmpl["psig_2d"],
            b_cs_tmpl["lo_2d"], b_cs_tmpl["hi_2d"], n_gn=6,
        )
        m_2x2_m = solve_exact_map_and_fisher(
            y_m[idx_2x2_in_3x2], b_2x2_tmpl["C_inv_2d"], tab_2x2,
            b_2x2_tmpl["pnames_2d"], b_2x2_tmpl["pmean_2d"], b_2x2_tmpl["psig_2d"],
            b_2x2_tmpl["lo_2d"], b_2x2_tmpl["hi_2d"], n_gn=6,
        )
        m_3x2_m = solve_exact_map_and_fisher(
            y_m, b_3x2_tmpl["C_inv_2d"], tab_3x2,
            b_3x2_tmpl["pnames_2d"], b_3x2_tmpl["pmean_2d"], b_3x2_tmpl["psig_2d"],
            b_3x2_tmpl["lo_2d"], b_3x2_tmpl["hi_2d"], n_gn=6,
        )
        m_sp_m = solve_exact_map_and_fisher(
            y_m, b_split_tmpl["C_inv_2d"], tab_split,
            b_split_tmpl["pnames_2d"], b_split_tmpl["pmean_2d"], b_split_tmpl["psig_2d"],
            b_split_tmpl["lo_2d"], b_split_tmpl["hi_2d"],
            init_center={
                "omega_m": float(m_cs_m["th_map"][0]),
                "S_8": float(m_cs_m["th_map"][1]),
                "omega_m_2x2": float(m_2x2_m["th_map"][0]),
                "S_8_2x2": float(m_2x2_m["th_map"][1]),
            },
            n_gn=6,
        )

        # Spot-check Chebyshev table vs exact-NL predictor on first 3 mocks
        if i_m < 3:
            m_ex = solve_exact_map_and_fisher(
                y_m[idx_2x2_in_3x2], b_2x2_tmpl["C_inv_2d"], b_2x2_tmpl["pred_2d_jit"],
                b_2x2_tmpl["pnames_2d"], b_2x2_tmpl["pmean_2d"], b_2x2_tmpl["psig_2d"],
                b_2x2_tmpl["lo_2d"], b_2x2_tmpl["hi_2d"], n_gn=6,
            )
            exact_vs_tab_max_ds8 = max(exact_vs_tab_max_ds8, abs(float(m_ex["th_map"][1] - m_2x2_m["th_map"][1])))

        diff_m = m_cs_m["th_map"][:2] - m_2x2_m["th_map"][:2]
        mock_dOm[i_m] = float(diff_m[0])
        mock_dS8[i_m] = float(diff_m[1])
        cov_ind_m = m_cs_m["P_cov"][:2, :2] + m_2x2_m["P_cov"][:2, :2]
        c2_ind_m = float(diff_m @ np.linalg.solve(cov_ind_m, diff_m))
        _, nsig_ind_m = (
            float(chi2_dist.sf(c2_ind_m, 2.0)),
            float(np.sqrt(chi2_dist.isf(max(float(chi2_dist.sf(c2_ind_m, 2.0)), 1e-15), 1.0))),
        )
        mock_nsig_indep[i_m] = nsig_ind_m

        d_udm_m = m_3x2_m["th_map"][:2] - m_2x2_m["th_map"][:2]
        mock_q_udm[i_m] = float(d_udm_m @ np.linalg.solve(cov_udm_fid, d_udm_m))
        mock_q_dmap[i_m] = max(float(m_3x2_m["chi2_map"] - m_sp_m["chi2_map"]), 0.0)

        if (i_m + 1) % 50 == 0:
            log(f"    mock {i_m + 1}/{n_mocks}: std(dS8)={np.std(mock_dS8[:i_m+1]):.4f}, med(Q_DMAP)={np.median(mock_q_dmap[:i_m+1]):.2f}", t0)

    obs_abs_dS8 = abs(float(real_tension_map["dS8"]))
    obs_q_udm = float(real_tension_map["q_udm_corr"]["Q_UDM"])
    obs_q_dmap = float(real_tension_map["q_dmap_corr"]["Q_DMAP"])
    obs_nsig_ind = float(real_tension_map["indep"]["n_sigma_2d"])

    pte_mock_dS8 = float(np.mean(np.abs(mock_dS8) >= obs_abs_dS8))
    pte_mock_q_udm = float(np.mean(mock_q_udm >= obs_q_udm))
    pte_mock_q_dmap = float(np.mean(mock_q_dmap >= obs_q_dmap))
    pte_mock_nsig = float(np.mean(mock_nsig_indep >= obs_nsig_ind))
    emp_z_dS8 = obs_abs_dS8 / float(np.std(mock_dS8, ddof=1))

    log(
        f"  [A2 Mock PTE ({n_mocks} mocks)] std_mock(dS8)={np.std(mock_dS8, ddof=1):.5f}, "
        f"obs |dS8|={obs_abs_dS8:.5f} ({emp_z_dS8:.2f}sig, mock_PTE={pte_mock_dS8:.4f}), "
        f"mock_PTE(Q_UDM)={pte_mock_q_udm:.4f}, mock_PTE(Q_DMAP)={pte_mock_q_dmap:.4f}, "
        f"tab_vs_exact_max_dS8={exact_vs_tab_max_ds8:.2e}",
        t0,
    )

    out = {
        "blind_id": base2d["stamp"]["BLIND_ID"],
        "blind_sha256": base2d["stamp"]["BLIND_SHA256"],
        "blind_mode": base2d["stamp"]["BLIND_MODE"],
        "test_a1_synthetic_blinding": {
            "max_abs_dS8_cs_minus_2x2": round(max_abs_dS8_a1, 5),
            "max_abs_n_sigma_2d_indep": round(max_abs_nsig_a1, 3),
            "scenarios": a1_results,
        },
        "test_a2_correlated_tension_real_map": real_tension_map,
        "test_a2_w11_mcmc_corr_audit": w11_mcmc_corr_audit,
        "test_a2_mock_pte": {
            "n_mocks": int(n_mocks),
            "tab_vs_exact_max_dS8": float(exact_vs_tab_max_ds8),
            "mock_mean_dS8": round(float(np.mean(mock_dS8)), 5),
            "mock_std_dS8": round(float(np.std(mock_dS8, ddof=1)), 5),
            "mock_std_dOm": round(float(np.std(mock_dOm, ddof=1)), 5),
            "mock_median_Q_UDM": round(float(np.median(mock_q_udm)), 3),
            "mock_p95_Q_UDM": round(float(np.percentile(mock_q_udm, 95)), 3),
            "mock_median_Q_DMAP": round(float(np.median(mock_q_dmap)), 3),
            "mock_p95_Q_DMAP": round(float(np.percentile(mock_q_dmap, 95)), 3),
            "obs_abs_dS8": round(obs_abs_dS8, 5),
            "obs_emp_z_dS8": round(emp_z_dS8, 3),
            "mock_pte_abs_dS8": round(pte_mock_dS8, 5),
            "mock_pte_Q_UDM": round(pte_mock_q_udm, 5),
            "mock_pte_Q_DMAP": round(pte_mock_q_dmap, 5),
            "mock_pte_nsig_indep": round(pte_mock_nsig, 5),
        },
    }
    out_json = DATA_DIR / "wave12_audit_a1_a2.json"
    out_npz = DATA_DIR / "wave12_mock_pte_distributions.npz"
    out_json.write_text(json.dumps(out, indent=2))
    np.savez_compressed(
        out_npz,
        mock_dS8=mock_dS8,
        mock_dOm=mock_dOm,
        mock_q_udm=mock_q_udm,
        mock_q_dmap=mock_q_dmap,
        mock_nsig_indep=mock_nsig_indep,
    )
    log(f"Saved Test A1 + A2 audit -> {out_json} and {out_npz}", t0)


def _residual_chi2_breakdown(
    b_3x2: dict[str, Any],
    th_map: np.ndarray,
) -> dict[str, Any]:
    """Compute diagonal & block-wise chi2 residual breakdown by probe and lens bin (zero cosmo exposed)."""
    pred = np.asarray(b_3x2["pred_2d_jit"](jnp.asarray(th_map)), dtype=np.float64)
    r = b_3x2["y_2d"] - pred
    C = b_3x2["C_2d"]
    C_inv = b_3x2["C_inv_2d"]
    ml = b_3x2["ml_sub"]
    mf = b_3x2["mf_sub"]

    # Build slice boundaries inside kept vector
    sizes = [
        ("xi_p", int(np.sum(ml["xi_p"]))),
        ("xi_m", int(np.sum(ml["xi_m"]))),
        ("gt_lsx", int(np.sum(ml["gt"]))),
        ("gt_fr", int(np.sum(mf["gt"]))),
        ("w_fr", int(np.sum(mf["w"]))),
    ]
    blocks: dict[str, Any] = {}
    off = 0
    for nm, n_b in sizes:
        sl = slice(off, off + n_b)
        off += n_b
        if n_b == 0:
            continue
        rb = r[sl]
        Cb = C[sl, sl]
        Cb_inv, _, _ = lw_regularize_cov_inv(Cb, lam=0.02)
        c2_b = float(rb @ Cb_inv @ rb)
        # Also pull-signed mean residual in units of diag sigma
        sd_b = np.sqrt(np.maximum(np.diag(Cb), 1e-30))
        z_b = rb / sd_b
        blocks[nm] = {
            "n_pts": n_b,
            "chi2_block": round(c2_b, 3),
            "rchi2_block": round(c2_b / max(n_b, 1), 3),
            "mean_z_resid": round(float(np.mean(z_b)), 3),
            "rms_z_resid": round(float(np.sqrt(np.mean(z_b**2))), 3),
            "max_abs_z_resid": round(float(np.max(np.abs(z_b))), 3),
        }

    # Per-lens-bin breakdown inside gt_fr and w_fr
    per_lens_bin: dict[str, Any] = {}
    off_gt = sizes[0][1] + sizes[1][1] + sizes[2][1]
    off_w = off_gt + sizes[3][1]
    o_g = off_gt
    o_w = off_w
    for k in range(5):
        n_gk = int(np.sum(mf["gt"][k]))
        n_wk = int(np.sum(mf["w"][k]))
        entry_k: dict[str, Any] = {}
        if n_gk > 0:
            sl = slice(o_g, o_g + n_gk)
            o_g += n_gk
            rb = r[sl]
            Cb_inv, _, _ = lw_regularize_cov_inv(C[sl, sl], lam=0.02)
            z_b = rb / np.sqrt(np.maximum(np.diag(C[sl, sl]), 1e-30))
            entry_k["gt"] = {
                "n_pts": n_gk,
                "chi2": round(float(rb @ Cb_inv @ rb), 3),
                "mean_z": round(float(np.mean(z_b)), 3),
            }
        if n_wk > 0:
            sl = slice(o_w, o_w + n_wk)
            o_w += n_wk
            rb = r[sl]
            Cb_inv, _, _ = lw_regularize_cov_inv(C[sl, sl], lam=0.02)
            z_b = rb / np.sqrt(np.maximum(np.diag(C[sl, sl]), 1e-30))
            entry_k["w"] = {
                "n_pts": n_wk,
                "chi2": round(float(rb @ Cb_inv @ rb), 3),
                "mean_z": round(float(np.mean(z_b)), 3),
            }
        per_lens_bin[f"L{k+1}"] = entry_k

    return {
        "total_chi2": round(float(r @ C_inv @ r), 3),
        "blocks": blocks,
        "per_lens_bin": per_lens_bin,
    }


def run_map_forensics(cfg: dict, t0: float) -> None:
    """Cheap-first exact-NL MAP/Fisher forensics: X_lens, Tomographic LOO/subsets, and Nuisance Pulls."""
    log("=== WAVE 12 MODE: map_forensics (X_lens, LOO/subset CS vs 2x2pt, nuisance pulls) ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    cov_tot = base2d["cov2d_info"]["cov_total"]

    # Baseline production candidate: nl_b1_b2_coev + dz_stretch + alpha_5 + baryons at 8/6 Mpc/h
    b_cs = slice_w12_2d_problem(base2d, cfg, probe_split="cs")
    b_2x2 = slice_w12_2d_problem(base2d, cfg, probe_split="2x2pt")
    b_3x2 = slice_w12_2d_problem(base2d, cfg, probe_split="3x2pt")

    m_cs = solve_exact_map_and_fisher(
        b_cs["y_2d"], b_cs["C_inv_2d"], b_cs["pred_2d_jit"],
        b_cs["pnames_2d"], b_cs["pmean_2d"], b_cs["psig_2d"], b_cs["lo_2d"], b_cs["hi_2d"], n_gn=10,
    )
    m_2x2 = solve_exact_map_and_fisher(
        b_2x2["y_2d"], b_2x2["C_inv_2d"], b_2x2["pred_2d_jit"],
        b_2x2["pnames_2d"], b_2x2["pmean_2d"], b_2x2["psig_2d"], b_2x2["lo_2d"], b_2x2["hi_2d"], n_gn=10,
    )
    m_3x2 = solve_exact_map_and_fisher(
        b_3x2["y_2d"], b_3x2["C_inv_2d"], b_3x2["pred_2d_jit"],
        b_3x2["pnames_2d"], b_3x2["pmean_2d"], b_3x2["psig_2d"], b_3x2["lo_2d"], b_3x2["hi_2d"], n_gn=10,
    )
    # Zero-center ALL real-data MAP outputs at m_3x2 (never expose raw om_ref, s8_ref!)
    om_ref, s8_ref = float(m_3x2["th_map"][0]), float(m_3x2["th_map"][1])
    sig_om_ref, sig_s8_ref = float(m_3x2["sigma_Om"]), float(m_3x2["sigma_S8"])

    def _pack_zc(m: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        dOm = float(m["th_map"][0]) - om_ref
        dS8 = float(m["th_map"][1]) - s8_ref
        return {
            "dS8": round(dS8, 5),
            "dOm": round(dOm, 5),
            "dS8_sigma_ref": round(dS8 / sig_s8_ref, 3),
            "dOm_sigma_ref": round(dOm / sig_om_ref, 3),
            "sigma_S8": round(float(m["sigma_S8"]), 5),
            "sigma_Om": round(float(m["sigma_Om"]), 5),
            "fom_fisher": round(float(m["fom_fisher"]), 2),
            "chi2_map": round(float(m["chi2_map"]), 3),
            "dof_eff": round(float(m["dof_eff"]), 2),
            "rchi2": round(float(m["rchi2"]), 4),
            "n_counts": b["n_counts"],
            "nuisances": _extract_map_nuisances(m, b["pnames_2d"], b["pmean_2d"], b["psig_2d"], b["pinned_nuisances"]),
        }

    # 1. X_lens diagnostics (global and per-bin, with dz_stretch and with fixed sz_L = 1)
    log("--- 1. DES Y3-style X_lens MAP/Fisher diagnostics ---", t0)
    xlens_results: dict[str, Any] = {
        "baseline_cs": _pack_zc(m_cs, b_cs),
        "baseline_2x2pt": _pack_zc(m_2x2, b_2x2),
        "baseline_3x2pt": _pack_zc(m_3x2, b_3x2),
    }
    xlens_specs = [
        ("two2pt_xlens_global", dict(probe_split="2x2pt", xlens_mode="global", lens_nz_mode="dz_stretch")),
        ("three2pt_xlens_global", dict(probe_split="3x2pt", xlens_mode="global", lens_nz_mode="dz_stretch")),
        ("two2pt_xlens_perbin", dict(probe_split="2x2pt", xlens_mode="per_bin", lens_nz_mode="dz_stretch")),
        ("three2pt_xlens_perbin", dict(probe_split="3x2pt", xlens_mode="per_bin", lens_nz_mode="dz_stretch")),
        ("two2pt_xlens_global_fixed_sz", dict(probe_split="2x2pt", xlens_mode="global", lens_nz_mode="dz_only")),
        ("three2pt_xlens_global_fixed_sz", dict(probe_split="3x2pt", xlens_mode="global", lens_nz_mode="dz_only")),
        ("three2pt_xlens_perbin_fixed_sz", dict(probe_split="3x2pt", xlens_mode="per_bin", lens_nz_mode="dz_only")),
    ]
    for name, kw in xlens_specs:
        b = slice_w12_2d_problem(base2d, cfg, **kw)
        m = solve_exact_map_and_fisher(
            b["y_2d"], b["C_inv_2d"], b["pred_2d_jit"],
            b["pnames_2d"], b["pmean_2d"], b["psig_2d"], b["lo_2d"], b["hi_2d"], n_gn=10,
        )
        entry = _pack_zc(m, b)
        if kw["probe_split"] == "2x2pt":
            entry["cs_vs_2x2pt_tension"] = _map_pair_tension(m_cs, m, b_cs, b, cov_tot)
        xlens_results[name] = entry
        xl_str = ""
        if "X_lens" in entry["nuisances"]:
            x = entry["nuisances"]["X_lens"]
            xl_str = f"X_lens={x['map']:.4f}+/-{x['fisher_sigma']:.4f}"
        elif "X_lens_fr_0" in entry["nuisances"]:
            vals = [f"{entry['nuisances'][f'X_lens_fr_{k}']['map']:.3f}" for k in range(5)]
            xl_str = f"X_lens_fr={vals}, lsx={entry['nuisances']['X_lens_lsx']['map']:.3f}"
        log(f"  [X_lens] {name:32s}: dS8={entry['dS8']:+.5f}, chi2={entry['chi2_map']:.2f}, {xl_str}", t0)

    # 2. Tomographic LOO & Subset Splits directly on CS vs 2x2pt tension
    log("--- 2. Tomographic LOO & subset splits on CS vs 2x2pt ---", t0)
    loo_results: dict[str, Any] = {}
    # Baseline tension
    loo_results["baseline_full"] = {
        "tension": _map_pair_tension(m_cs, m_2x2, b_cs, b_2x2, cov_tot, m_3x2=m_3x2, b_3x2=b_3x2),
        "cs": _pack_zc(m_cs, b_cs),
        "two2pt": _pack_zc(m_2x2, b_2x2),
    }

    # Lens-bin drops & subsets (CS unchanged, 2x2pt modified)
    for lbl, kw_2x2 in [
        ("drop_L1", dict(probe_split="2x2pt", drop_bin="L1")),
        ("drop_L2", dict(probe_split="2x2pt", drop_bin="L2")),
        ("drop_L3", dict(probe_split="2x2pt", drop_bin="L3")),
        ("drop_L4", dict(probe_split="2x2pt", drop_bin="L4")),
        ("drop_L5", dict(probe_split="2x2pt", drop_bin="L5")),
        ("L1_L3_only", dict(probe_split="2x2pt", drop_bin="L1_L3_only")),
        ("L4_L5_only", dict(probe_split="2x2pt", drop_bin="L4_L5_only")),
        ("2x2pt_fr_only_no_gt_lsx", dict(probe_split="2x2pt_fr_only")),
        ("gt_rmin_12_mpch", dict(probe_split="2x2pt", r_min_gk_mpch=12.0)),
    ]:
        b2 = slice_w12_2d_problem(base2d, cfg, **kw_2x2)
        m2 = solve_exact_map_and_fisher(
            b2["y_2d"], b2["C_inv_2d"], b2["pred_2d_jit"],
            b2["pnames_2d"], b2["pmean_2d"], b2["psig_2d"], b2["lo_2d"], b2["hi_2d"], n_gn=10,
        )
        t = _map_pair_tension(m_cs, m2, b_cs, b2, cov_tot)
        loo_results[lbl] = {"tension": t, "two2pt": _pack_zc(m2, b2)}
        log(
            f"  [LOO-L] {lbl:24s}: dS8={t['dS8']:+.5f}, indep={t['indep']['n_sigma_2d']:.2f}sig "
            f"(dS8={t['indep']['dS8_sigma']:+.2f}sig), corr={t['corr_post_cov']['n_sigma_2d']:.2f}sig",
            t0,
        )

    # Source-bin drops (BOTH CS and 2x2pt drop S_i!)
    for s_bin in ("S1", "S2", "S3", "S4"):
        bc = slice_w12_2d_problem(base2d, cfg, probe_split="cs", drop_bin=s_bin)
        b2 = slice_w12_2d_problem(base2d, cfg, probe_split="2x2pt", drop_bin=s_bin)
        mc = solve_exact_map_and_fisher(
            bc["y_2d"], bc["C_inv_2d"], bc["pred_2d_jit"],
            bc["pnames_2d"], bc["pmean_2d"], bc["psig_2d"], bc["lo_2d"], bc["hi_2d"], n_gn=10,
        )
        m2 = solve_exact_map_and_fisher(
            b2["y_2d"], b2["C_inv_2d"], b2["pred_2d_jit"],
            b2["pnames_2d"], b2["pmean_2d"], b2["psig_2d"], b2["lo_2d"], b2["hi_2d"], n_gn=10,
        )
        t = _map_pair_tension(mc, m2, bc, b2, cov_tot)
        loo_results[f"drop_{s_bin}"] = {"tension": t, "cs": _pack_zc(mc, bc), "two2pt": _pack_zc(m2, b2)}
        log(
            f"  [LOO-S] drop_{s_bin:19s}: dS8={t['dS8']:+.5f}, indep={t['indep']['n_sigma_2d']:.2f}sig "
            f"(dS8={t['indep']['dS8_sigma']:+.2f}sig), corr={t['corr_post_cov']['n_sigma_2d']:.2f}sig",
            t0,
        )

    # CS(xi_+) vs 2x2pt and CS(xi_-) vs 2x2pt
    for cs_sub in ("xi_p", "xi_m"):
        bc = slice_w12_2d_problem(base2d, cfg, probe_split=cs_sub)
        mc = solve_exact_map_and_fisher(
            bc["y_2d"], bc["C_inv_2d"], bc["pred_2d_jit"],
            bc["pnames_2d"], bc["pmean_2d"], bc["psig_2d"], bc["lo_2d"], bc["hi_2d"], n_gn=10,
        )
        t = _map_pair_tension(mc, m_2x2, bc, b_2x2, cov_tot)
        loo_results[f"cs_{cs_sub}_vs_2x2pt"] = {"tension": t, "cs": _pack_zc(mc, bc)}
        log(
            f"  [CS-sub] {cs_sub:23s}: dS8={t['dS8']:+.5f}, indep={t['indep']['n_sigma_2d']:.2f}sig "
            f"(dS8={t['indep']['dS8_sigma']:+.2f}sig), corr={t['corr_post_cov']['n_sigma_2d']:.2f}sig",
            t0,
        )

    # 3. Shear-side vs Lens-side Systematics Stress Tests on CS vs 2x2pt
    log("--- 3. Shear-side vs Lens-side systematics stress tests on CS vs 2x2pt ---", t0)
    sys_results: dict[str, Any] = {}
    for lbl, kw in [
        ("tatt_ia", dict(use_tatt=True)),
        ("dz_s_prior_2x", dict(dz_s_prior_scale=2.0)),
        ("baryon_fixed_7p8", dict(log10_T_AGN_prior=(7.8, 1e-3, 7.79, 7.81))),
        ("baryon_dmo_7p305", dict(log10_T_AGN_prior=(7.305, 1e-3, 7.30, 7.31))),
        ("lens_sz_fixed_1", dict(lens_nz_mode="dz_only")),
    ]:
        bc = slice_w12_2d_problem(base2d, cfg, probe_split="cs", **kw)
        b2 = slice_w12_2d_problem(base2d, cfg, probe_split="2x2pt", **kw)
        mc = solve_exact_map_and_fisher(
            bc["y_2d"], bc["C_inv_2d"], bc["pred_2d_jit"],
            bc["pnames_2d"], bc["pmean_2d"], bc["psig_2d"], bc["lo_2d"], bc["hi_2d"], n_gn=10,
        )
        m2 = solve_exact_map_and_fisher(
            b2["y_2d"], b2["C_inv_2d"], b2["pred_2d_jit"],
            b2["pnames_2d"], b2["pmean_2d"], b2["psig_2d"], b2["lo_2d"], b2["hi_2d"], n_gn=10,
        )
        t = _map_pair_tension(mc, m2, bc, b2, cov_tot)
        sys_results[lbl] = {"tension": t, "cs": _pack_zc(mc, bc), "two2pt": _pack_zc(m2, b2)}
        log(
            f"  [Sys] {lbl:25s}: dS8={t['dS8']:+.5f}, indep={t['indep']['n_sigma_2d']:.2f}sig "
            f"(dS8={t['indep']['dS8_sigma']:+.2f}sig), corr={t['corr_post_cov']['n_sigma_2d']:.2f}sig",
            t0,
        )

    # 4. Residual chi2 breakdown at 3x2pt MAP vs X_lens_global MAP
    b_3x2_xl = slice_w12_2d_problem(base2d, cfg, probe_split="3x2pt", xlens_mode="global")
    m_3x2_xl = solve_exact_map_and_fisher(
        b_3x2_xl["y_2d"], b_3x2_xl["C_inv_2d"], b_3x2_xl["pred_2d_jit"],
        b_3x2_xl["pnames_2d"], b_3x2_xl["pmean_2d"], b_3x2_xl["psig_2d"], b_3x2_xl["lo_2d"], b_3x2_xl["hi_2d"], n_gn=10,
    )
    resid_breakdown = {
        "at_3x2pt_baseline_map": _residual_chi2_breakdown(b_3x2, m_3x2["th_map"]),
        "at_3x2pt_xlens_global_map": _residual_chi2_breakdown(b_3x2_xl, m_3x2_xl["th_map"]),
    }

    out = {
        "blind_id": base2d["stamp"]["BLIND_ID"],
        "blind_sha256": base2d["stamp"]["BLIND_SHA256"],
        "blind_mode": base2d["stamp"]["BLIND_MODE"],
        "reference_frame": "zero_centered_at_w12_3x2pt_prod_map",
        "ref_fisher_sigma_S8": round(sig_s8_ref, 5),
        "ref_fisher_sigma_Om": round(sig_om_ref, 5),
        "xlens_diagnostics": xlens_results,
        "loo_and_subset_tensions": loo_results,
        "systematics_stress_tensions": sys_results,
        "residual_chi2_breakdown": resid_breakdown,
    }
    out_path = DATA_DIR / "wave12_map_forensics.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved strictly zero-centered Wave 12 MAP forensics -> {out_path}", t0)


def _run_mcmc_stage_w12(
    cfg: dict,
    t0: float,
    stage_name: str,
    stage_stem: str,
    tasks: list[tuple[str, dict[str, Any], int]],
    *,
    max_extra_rounds: int = 8,
) -> None:
    log(f"=== WAVE 12 STAGE: {stage_name} ({len(tasks)} exact-NL chains) ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)

    stage_path = DATA_DIR / f"_tmp_w12_{stage_stem}.json"
    npz_path = DATA_DIR / f"_tmp_w12_{stage_stem}_chains.npz"
    st, nz = _checkpoint_load(stage_path, npz_path, base2d["stamp"])

    nuis_prefixes = (
        "A_IA", "A2_TATT", "b_TA", "log10_T_AGN",
        "m_", "dz_s_", "dz_fr_", "sz_fr_", "b1_fr_", "b2_fr_", "alpha_fr_",
        "X_lens",
    )

    for idx_t, (key, sp, seed) in enumerate(tasks, 1):
        if key in st["fits"] and f"{key}_cosmo_samples" in nz:
            prev_rhat = float(st["fits"][key].get("rhat_max", 99.0))
            if prev_rhat < 1.01:
                log(f"  [{idx_t}/{len(tasks)}] SKIP (already converged, rhat_max={prev_rhat:.4f}): {key}", t0)
                continue
            log(f"  [{idx_t}/{len(tasks)}] RE-RUN (prev rhat_max={prev_rhat:.4f} >= 1.01): {key}", t0)

        log(f"  [{idx_t}/{len(tasks)}] Running exact-NL HMC: {key} ({sp})...", t0)
        b2d = slice_w12_2d_problem(base2d, cfg, **sp)
        make_grad = b2d["make_tab_2d"]
        if sp.get("split_cosmo", False):
            # Widen Chebyshev box so both (om_cs, S8_cs) and (om_2x2, S8_2x2) sit deep inside
            _orig_make = make_grad

            def make_grad(om_g: np.ndarray, s8_g: np.ndarray):
                om_lo = max(0.15, float(om_g[0]) - 0.06)
                om_hi = min(0.55, float(om_g[-1]) + 0.06)
                s8_lo = max(0.50, float(s8_g[0]) - 0.14)
                s8_hi = min(1.15, float(s8_g[-1]) + 0.08)
                return _orig_make(np.linspace(om_lo, om_hi, 17), np.linspace(s8_lo, s8_hi, 17))

        is_3x2 = sp.get("probe_split", "3x2pt").startswith("3x2pt")
        n_burn = 120 if is_3x2 else 100
        n_steps = 260 if is_3x2 else 220

        res = run_exact_nonlinear_mcmc(
            b2d["y_2d"],
            b2d["C_inv_2d"],
            b2d["pred_2d_jit"],
            b2d["pnames_2d"],
            b2d["pmean_2d"],
            b2d["psig_2d"],
            b2d["lo_2d"],
            b2d["hi_2d"],
            seed=seed,
            n_gn=10,
            init_center=None,
            n_chains=8,
            n_burn=n_burn,
            n_steps=n_steps,
            max_extra_rounds=max_extra_rounds,
            make_grad_predict_jax=make_grad,
            rhat_target_max=1.0085,
        )
        # Filter out pinned nuisances when recording nuisance calibration
        pinned_set = set(b2d["pinned_nuisances"])
        nuis_cal_all = extract_nuisance_calibration(
            res["samples"], b2d["pnames_2d"], b2d["pmean_2d"], b2d["psig_2d"], prefixes=nuis_prefixes
        )
        nuis_cal = {k: v for k, v in nuis_cal_all.items() if k not in pinned_set and k not in FORBIDDEN_EXTENDED}
        fom = _fom_s8_om(res["samples"][:, :2])
        log(
            f"    -> {key}: rhat_cosmo={[round(x, 4) for x in res['rhat_cosmo']]}, "
            f"rhat_max={res['rhat_max']:.4f}, nl_dchi2={res['nl_check_max_dchi2']:.2e}, "
            f"FoM={fom:.1f}, chi2={res['chi2_map']:.2f}/{res['dof_eff']:.1f}",
            t0,
        )
        extra: dict[str, Any] = {
            "stage": stage_name,
            "spec": sp,
            "n_counts": b2d["n_counts"],
            "nuisance_calibration": nuis_cal,
        }
        st["fits"][key] = _pack_raw_fit_for_stage(res, extra)
        nz[f"{key}_cosmo_samples"] = np.asarray(res["samples"][:, :2], dtype=np.float64)
        if sp.get("split_cosmo", False):
            i_om2 = b2d["pnames_2d"].index("omega_m_2x2")
            i_s82 = b2d["pnames_2d"].index("S_8_2x2")
            nz[f"{key}_cosmo2x2_samples"] = np.asarray(
                res["samples"][:, [i_om2, i_s82]], dtype=np.float64
            )
        _checkpoint_save(stage_path, npz_path, st, nz)

    log(f"Completed stage {stage_name} -> {stage_path}", t0)


def run_stage_mcmc_xlens(cfg: dict, t0: float) -> None:
    tasks = [
        ("cs_prod", {"probe_split": "cs"}, 20261401),
        ("two2pt_prod", {"probe_split": "2x2pt"}, 20261402),
        ("three2pt_prod", {"probe_split": "3x2pt"}, 20261403),
        ("three2pt_split_cosmo", {"probe_split": "3x2pt", "split_cosmo": True}, 20261404),
        ("two2pt_xlens_global", {"probe_split": "2x2pt", "xlens_mode": "global"}, 20261405),
        ("three2pt_xlens_global", {"probe_split": "3x2pt", "xlens_mode": "global"}, 20261406),
        ("three2pt_xlens_perbin", {"probe_split": "3x2pt", "xlens_mode": "per_bin"}, 20261407),
        ("three2pt_xlens_global_fixed_sz", {"probe_split": "3x2pt", "xlens_mode": "global", "lens_nz_mode": "dz_only"}, 20261408),
    ]
    _run_mcmc_stage_w12(cfg, t0, "mcmc_xlens", "mcmc_xlens", tasks)


def run_stage_mcmc_loo(cfg: dict, t0: float) -> None:
    tasks = [
        ("two2pt_drop_L1", {"probe_split": "2x2pt", "drop_bin": "L1"}, 20261411),
        ("two2pt_drop_L2", {"probe_split": "2x2pt", "drop_bin": "L2"}, 20261412),
        ("two2pt_drop_L3", {"probe_split": "2x2pt", "drop_bin": "L3"}, 20261413),
        ("two2pt_drop_L4", {"probe_split": "2x2pt", "drop_bin": "L4"}, 20261414),
        ("two2pt_drop_L5", {"probe_split": "2x2pt", "drop_bin": "L5"}, 20261415),
        ("two2pt_L1_L3_only", {"probe_split": "2x2pt", "drop_bin": "L1_L3_only"}, 20261416),
        ("two2pt_L4_L5_only", {"probe_split": "2x2pt", "drop_bin": "L4_L5_only"}, 20261417),
        ("two2pt_fr_only", {"probe_split": "2x2pt_fr_only"}, 20261418),
        ("two2pt_gt_rmin_12", {"probe_split": "2x2pt", "r_min_gk_mpch": 12.0}, 20261419),
    ]
    _run_mcmc_stage_w12(cfg, t0, "mcmc_loo", "mcmc_loo", tasks)


def run_stage_mcmc_sys(cfg: dict, t0: float) -> None:
    tasks = [
        ("cs_drop_S2", {"probe_split": "cs", "drop_bin": "S2"}, 20261421),
        ("two2pt_drop_S2", {"probe_split": "2x2pt", "drop_bin": "S2"}, 20261422),
        ("cs_drop_S4", {"probe_split": "cs", "drop_bin": "S4"}, 20261423),
        ("two2pt_drop_S4", {"probe_split": "2x2pt", "drop_bin": "S4"}, 20261424),
        ("cs_tatt", {"probe_split": "cs", "use_tatt": True}, 20261425),
        ("two2pt_tatt", {"probe_split": "2x2pt", "use_tatt": True}, 20261426),
        ("cs_dz_s_2x", {"probe_split": "cs", "dz_s_prior_scale": 2.0}, 20261427),
        ("two2pt_dz_s_2x", {"probe_split": "2x2pt", "dz_s_prior_scale": 2.0}, 20261428),
        ("cs_xi_p", {"probe_split": "xi_p"}, 20261429),
        ("cs_xi_m", {"probe_split": "xi_m"}, 20261430),
    ]
    _run_mcmc_stage_w12(cfg, t0, "mcmc_sys", "mcmc_sys", tasks)


def run_stage_mcmc_wrapup(cfg: dict, t0: float) -> None:
    """Lean < 4.5 core-hour wrap-up for the 5 highest-value X_lens and L5/L4-L5 chains."""
    tasks = [
        ("three2pt_xlens_global", {"probe_split": "3x2pt", "xlens_mode": "global"}, 20261406),
        ("three2pt_xlens_perbin", {"probe_split": "3x2pt", "xlens_mode": "per_bin"}, 20261407),
        ("three2pt_xlens_global_fixed_sz", {"probe_split": "3x2pt", "xlens_mode": "global", "lens_nz_mode": "dz_only"}, 20261408),
        ("two2pt_drop_L5", {"probe_split": "2x2pt", "drop_bin": "L5"}, 20261415),
        ("two2pt_L4_L5_only", {"probe_split": "2x2pt", "drop_bin": "L4_L5_only"}, 20261417),
    ]
    _run_mcmc_stage_w12(cfg, t0, "mcmc_wrapup", "mcmc_wrapup", tasks, max_extra_rounds=3)


def merge_stages_w12(t0: float) -> None:
    """Strictly zero-center all Wave 12 chains at `three2pt_prod`, compute tensions, and delete temps."""
    log("=== WAVE 12 MODE: merge (strict zero-centering + tensions + temp cleanup) ===", t0)
    stems = ("mcmc_xlens", "mcmc_loo", "mcmc_sys", "mcmc_wrapup")
    raw_fits: dict[str, Any] = {}
    raw_samples: dict[str, np.ndarray] = {}
    blind_meta: dict[str, str] = {}

    for stem in stems:
        sp = DATA_DIR / f"_tmp_w12_{stem}.json"
        np_p = DATA_DIR / f"_tmp_w12_{stem}_chains.npz"
        if not sp.exists() or not np_p.exists():
            raise FileNotFoundError(f"Missing temporary stage output for {stem}: {sp}")
        st = json.loads(sp.read_text())
        if st["blind_sha256"] != EXPECTED_BLIND_SHA256:
            raise RuntimeError(f"Blind SHA256 mismatch in {stem}: {st['blind_sha256']}")
        blind_meta = {
            "blind_id": st["blind_id"],
            "blind_sha256": st["blind_sha256"],
            "blind_mode": st["blind_mode"],
        }
        raw_fits.update(st["fits"])
        nz = np.load(np_p)
        for k in nz.files:
            raw_samples[k] = np.asarray(nz[k], dtype=np.float64)

    ref_key = "three2pt_prod"
    ref_raw = raw_samples[f"{ref_key}_cosmo_samples"]
    om_ref = float(np.mean(ref_raw[:, 0]))
    s8_ref = float(np.mean(ref_raw[:, 1]))
    sig_om_ref = float(np.std(ref_raw[:, 0], ddof=1))
    sig_s8_ref = float(np.std(ref_raw[:, 1], ddof=1))
    fom_ref = float(_fom_s8_om(ref_raw))

    zc_fits: dict[str, Any] = {}
    zc_npz: dict[str, np.ndarray] = {}
    for key, f in raw_fits.items():
        s_raw = raw_samples[f"{key}_cosmo_samples"]
        zc_arr = np.column_stack([s_raw[:, 0] - om_ref, s_raw[:, 1] - s8_ref])
        zc_npz[f"{key}_dOm_dS8"] = zc_arr

        dOm_mean = float(np.mean(zc_arr[:, 0]))
        dS8_mean = float(np.mean(zc_arr[:, 1]))
        sig_om = float(np.std(zc_arr[:, 0], ddof=1))
        sig_s8 = float(np.std(zc_arr[:, 1], ddof=1))
        fom = float(_fom_s8_om(zc_arr))
        entry: dict[str, Any] = {
            "dS8": round(dS8_mean, 6),
            "dOm": round(dOm_mean, 6),
            "dS8_sigma_ref": round(dS8_mean / sig_s8_ref, 4),
            "dOm_sigma_ref": round(dOm_mean / sig_om_ref, 4),
            "sigma_S8": round(sig_s8, 5),
            "sigma_Om": round(sig_om, 5),
            "fom_S8_Om": round(fom, 2),
            "fom_pct_vs_ref": round(100.0 * (fom / fom_ref - 1.0), 2),
            "chi2_map": round(float(f["chi2_map"]), 3),
            "dof_eff": round(float(f["dof_eff"]), 2),
            "rchi2": round(float(f["rchi2"]), 4),
            "n_pts": int(f["n_pts"]),
            "rhat_cosmo": [round(float(x), 4) for x in f["rhat_cosmo"]],
            "rhat_max": round(float(f["rhat_max"]), 4),
            "nl_check_max_dchi2": float(f["nl_check_max_dchi2"]),
            "stage": f["stage"],
            "spec": f["spec"],
            "n_counts": f["n_counts"],
            "nuisance_calibration": f["nuisance_calibration"],
        }
        if f"{key}_cosmo2x2_samples" in raw_samples:
            s2_raw = raw_samples[f"{key}_cosmo2x2_samples"]
            zc2 = np.column_stack([s2_raw[:, 0] - om_ref, s2_raw[:, 1] - s8_ref])
            zc_npz[f"{key}_cosmo2x2_dOm_dS8"] = zc2
            diff_arr = s_raw - s2_raw  # (dOm_cs - dOm_2x2, dS8_cs - dS8_2x2)
            zc_npz[f"{key}_diff_cs_minus_2x2"] = diff_arr
            cov_d = np.cov(diff_arr.T)
            mu_d = np.mean(diff_arr, axis=0)
            c2_d = float(mu_d @ np.linalg.solve(cov_d, mu_d))
            pte_d = float(chi2_dist.sf(c2_d, 2.0))
            nsig_d = float(np.sqrt(chi2_dist.isf(max(pte_d, 1e-15), 1.0))) if pte_d < 1.0 else 0.0
            entry["split_cosmo_posterior_diff"] = {
                "dOm_cs_minus_2x2": round(float(mu_d[0]), 5),
                "dS8_cs_minus_2x2": round(float(mu_d[1]), 5),
                "sigma_diff_Om": round(float(np.sqrt(cov_d[0, 0])), 5),
                "sigma_diff_S8": round(float(np.sqrt(cov_d[1, 1])), 5),
                "dS8_sigma": round(float(mu_d[1] / np.sqrt(cov_d[1, 1])), 3),
                "dOm_sigma": round(float(mu_d[0] / np.sqrt(cov_d[0, 0])), 3),
                "chi2_2d": round(c2_d, 3),
                "pte_2d": round(pte_d, 5),
                "n_sigma_2d": round(nsig_d, 3),
            }
        zc_fits[key] = entry

    ref_mean = np.mean(zc_npz[f"{ref_key}_dOm_dS8"], axis=0)
    if float(np.max(np.abs(ref_mean))) >= 1e-12:
        raise RuntimeError(f"Zero-centering invariant violated: {ref_mean}")

    def _rv(k: str) -> dict[str, np.ndarray]:
        arr = zc_npz[f"{k}_dOm_dS8"]
        return {"mean": np.mean(arr, axis=0), "samples": arr}

    # Pairwise CS vs 2x2pt tensions across all MCMC variants
    pair_specs = [
        ("baseline_prod", "cs_prod", "two2pt_prod"),
        ("xlens_global", "cs_prod", "two2pt_xlens_global"),
        ("drop_L1", "cs_prod", "two2pt_drop_L1"),
        ("drop_L2", "cs_prod", "two2pt_drop_L2"),
        ("drop_L3", "cs_prod", "two2pt_drop_L3"),
        ("drop_L4", "cs_prod", "two2pt_drop_L4"),
        ("drop_L5", "cs_prod", "two2pt_drop_L5"),
        ("L1_L3_only", "cs_prod", "two2pt_L1_L3_only"),
        ("L4_L5_only", "cs_prod", "two2pt_L4_L5_only"),
        ("2x2pt_fr_only", "cs_prod", "two2pt_fr_only"),
        ("gt_rmin_12", "cs_prod", "two2pt_gt_rmin_12"),
        ("drop_S2", "cs_drop_S2", "two2pt_drop_S2"),
        ("drop_S4", "cs_drop_S4", "two2pt_drop_S4"),
        ("tatt_ia", "cs_tatt", "two2pt_tatt"),
        ("dz_s_2x", "cs_dz_s_2x", "two2pt_dz_s_2x"),
        ("cs_xi_p_vs_2x2pt", "cs_xi_p", "two2pt_prod"),
        ("cs_xi_m_vs_2x2pt", "cs_xi_m", "two2pt_prod"),
    ]
    mcmc_tensions: dict[str, Any] = {}
    for lbl, ka, kb in pair_specs:
        if f"{ka}_dOm_dS8" in zc_npz and f"{kb}_dOm_dS8" in zc_npz:
            mcmc_tensions[lbl] = _tension_2d(_rv(ka), _rv(kb))

    all_rhat_cosmo_ok = all(max(f["rhat_cosmo"]) < 1.01 for f in zc_fits.values())
    all_rhat_max_ok = all(float(f["rhat_max"]) < 1.01 for f in zc_fits.values())
    all_nl_ok = all(float(f["nl_check_max_dchi2"]) < 1e-11 for f in zc_fits.values())

    final_summary = {
        **blind_meta,
        "reference_frame": "zero_centered_at_w12_three2pt_prod",
        "ref_zero_center_abs_mean": [float(abs(ref_mean[0])), float(abs(ref_mean[1]))],
        "fiducial_stats": {
            "sigma_S8": round(sig_s8_ref, 5),
            "sigma_Om": round(sig_om_ref, 5),
            "fom_S8_Om": round(fom_ref, 2),
            "chi2_map": zc_fits[ref_key]["chi2_map"],
            "n_pts": zc_fits[ref_key]["n_pts"],
            "dof_eff": zc_fits[ref_key]["dof_eff"],
            "rchi2": zc_fits[ref_key]["rchi2"],
            "rhat_max": zc_fits[ref_key]["rhat_max"],
        },
        "all_rhat_cosmo_lt_1p01": all_rhat_cosmo_ok,
        "all_rhat_max_lt_1p01": all_rhat_max_ok,
        "all_nl_dchi2_lt_1e11": all_nl_ok,
        "mcmc_cs_vs_2x2pt_tensions": mcmc_tensions,
        "fits": zc_fits,
    }

    out_json = DATA_DIR / "wave12_cs_vs_2x2pt_tension_forensics.json"
    out_npz = CHAIN_DIR / "wave12_tension_forensics_chains_zero_centered.npz"
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_summary, indent=2))
    np.savez_compressed(out_npz, **zc_npz)

    # Delete all temporary stage files immediately after merge!
    for stem in stems:
        for tmp in (
            DATA_DIR / f"_tmp_w12_{stem}.json",
            DATA_DIR / f"_tmp_w12_{stem}_chains.npz",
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="River 4 Wave 12: Blinded 5-Bin L5_unwise_bright CS vs 2x2pt Tension Forensics"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "audit_a1_a2",
            "map_forensics",
            "stage_mcmc_xlens",
            "stage_mcmc_loo",
            "stage_mcmc_sys",
            "stage_mcmc_wrapup",
            "merge",
        ],
        required=True,
    )
    parser.add_argument("--n-mocks", type=int, default=250)
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_analysis_config()
    if args.mode == "audit_a1_a2":
        run_audit_a1_a2(cfg, t0, n_mocks=args.n_mocks)
    elif args.mode == "map_forensics":
        run_map_forensics(cfg, t0)
    elif args.mode == "stage_mcmc_xlens":
        run_stage_mcmc_xlens(cfg, t0)
    elif args.mode == "stage_mcmc_loo":
        run_stage_mcmc_loo(cfg, t0)
    elif args.mode == "stage_mcmc_sys":
        run_stage_mcmc_sys(cfg, t0)
    elif args.mode == "stage_mcmc_wrapup":
        run_stage_mcmc_wrapup(cfg, t0)
    elif args.mode == "merge":
        merge_stages_w12(t0)


if __name__ == "__main__":
    main()
