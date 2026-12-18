#!/usr/bin/env python3
"""River 4 Wave 11: Blinded 5-Bin `L5_unwise_bright` Joint 3D+3x2pt 1-Loop Nonlinear/Tidal
Galaxy Bias (`b2`, `bs2`, `bk2`), 2x2pt Scale-Cut, and Lens Photo-z Shift/Stretch Closure.

Implements cheap-first exact-NL MAP/Fisher diagnostics (`--mode map_scan`) followed by
fast exact-nonlinear JAX HMC + Stage-2 exact MH (`rhat_cosmo < 1.01`, `rhat_max < 1.01`,
`|Delta chi^2| < 1e-11`, `< 40` core-hours total) across:
  1. 1-Loop Nonlinear & Tidal Galaxy Bias Ladder (Joint 3D+3x2pt & standalone 2x2pt):
     - `linear_b1_only` (linear `b_1` only at `R_min = (8, 6) Mpc/h`)
     - `nl_b1_b2_coev` (exact FAST-PT 1-loop `b_1 + b_2` + co-evolution `b_{s^2}, b_{3nl}`)
     - `nl_b1_b2_free_bs2` (exact FAST-PT 1-loop `b_1 + b_2 + free b_{s^2}`)
     - `nl_b1_b2_bk2` (exact FAST-PT 1-loop `b_1 + b_2 + free k^2` counterterm `b_{k^2}`)
     - `nl_b1_b2_coev_prior2x` (`2x` wider `b_2` prior sensitivity check)
  2. 2x2pt Scale-Cut Ladder (`R_min = (8, 6)` vs `(10, 8)` vs `(12, 8) Mpc/h`) under both
     `linear_b1_only` and `nl_b1_b2_coev` (Joint & standalone `2x2pt`).
  3. Lens Photo-z Shift & Stretch (`dz_L`, `sz_L`) Closure on `L1-L5`:
     - `fixed` vs `dz_only` (SOM/WZ `dz_L`) vs `dz_stretch` (`dz_L + sz_L`) vs `2x` inflated priors
     - Per-bin nuisance self-calibration (`sigma_post / sigma_prior`).
  4. Combined Production-Candidate Check (`nl_b1_b2_coev + dz_L + sz_L + alpha_5 + baryons`).

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER prints, logs, returns, or writes unshifted real-data `(Omega_m, S_8, sigma_8)`.
  - Every final JSON and NPZ output is strictly zero-centered relative to Wave 10's frozen
    blinded 5-bin Joint `phys_mod` fiducial (`|mean(ref)| < 1e-12`), and all `_tmp_w11_*`
    intermediate files are deleted immediately after merge.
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

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    build_w11_2d_exact_and_table_predictors,
    build_w11_2d_param_spec,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
    pin_uncoupled_nuisances_w11,
)

ensure_narcissus_compat()

from cov_3d_2d_crosscov import (  # noqa: E402
    R3W7_NBODY_NONLINEAR_BOOST,
    UNIONS_LSX_OVERLAP_DEG2,
    assemble_joint_2d3d_covariance,
    build_2d_3d_crosscov_block,
)
from exact_nonlinear_sampler import (  # noqa: E402
    build_jit_3d_exact_and_grad_predictors,
    run_exact_nonlinear_mcmc,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om, _tension_2d  # noqa: E402
from wave8_nonlinear_3d_joint_validation import _pack_raw_fit_for_stage  # noqa: E402
from wave9_kmax_forensics import build_3d_bundle_flex, solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    _pack_map_entry,
    load_base_5bin_hybrid_2d,
)
from wave10_systematics_templates import (  # noqa: E402
    assemble_keep_2d,
    build_probe_split_masks_2d,
)

COSMO_FORBIDDEN_NAMES = frozenset({"omega_m", "S_8", "sigma_8"})


def slice_w11_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    r_min_gg_mpch: float = 8.0,
    r_min_gk_mpch: float = 6.0,
    probe_split: str = "3x2pt",
    bias_mode: str = "nl_b1_b2_coev",
    b2_prior_scale: float = 1.0,
    lens_nz_mode: str = "dz_only",
    marg_alpha_fr_bins: tuple[int, ...] = (),
    pin_uncoupled: bool = True,
) -> dict[str, Any]:
    """Slice a Wave 11 2D problem with arbitrary scale cuts, bias ladder mode, and lens-nz mode."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    # Attach SOM stretch sigmas onto eng_fr metadata
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w11_scale_masks_2d(
        eng_lsx,
        eng_fr,
        cfg,
        r_min_gg_mpch=r_min_gg_mpch,
        r_min_gk_mpch=r_min_gk_mpch,
        theta_max_lens_arcmin=100.0,
    )
    ml_sub, mf_sub = build_probe_split_masks_2d(ml_base, mf_base, probe_split)
    keep_2d = assemble_keep_2d(ml_sub, mf_sub)
    y_2d = base2d["y_2d_full"][keep_2d].copy()

    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_w11_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode=bias_mode,
        b2_prior_scale=b2_prior_scale,
        lens_nz_mode=lens_nz_mode,
        marg_alpha_fr_bins=marg_alpha_fr_bins,
    )
    pinned: list[str] = []
    if pin_uncoupled:
        pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_w11(
            pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, ml_sub, mf_sub
        )

    pred_2d_jit, make_tab_2d = build_w11_2d_exact_and_table_predictors(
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
        "n_counts": n_counts,
    }


def assemble_w11_joint_problem(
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
        b2d["eng_lsx"],
        b2d["eng_fr"],
        b2d["cov2d_info"],
        b2d["keep_2d"],
        b3d["cal_blocks"],
        cfg,
        area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
        nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
        include_ssc=True,
    )
    _, C_inv_j, cov_diag = assemble_joint_2d3d_covariance(
        b2d["C_2d"], b3d["C_3d"], C_23, lw_2d_lam=0.02
    )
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
        "n_counts": {**b2d["n_counts"], "n_3d": len(b3d["y_3d"]), "n_total": len(y_j)},
    }


def extract_nuisance_calibration(
    samples: np.ndarray,
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    prefixes: tuple[str, ...] = ("dz_fr_", "sz_fr_", "b1_fr_", "b2_fr_", "dbs2_fr_", "bk2_fr_", "alpha_fr_", "log10_T_AGN"),
) -> dict[str, dict[str, float]]:
    """Extract strictly non-cosmological nuisance posterior summaries & `sigma_post / sigma_prior`."""
    out: dict[str, dict[str, float]] = {}
    for i, nm in enumerate(pnames):
        if nm in COSMO_FORBIDDEN_NAMES:
            continue
        if not any(nm == p or nm.startswith(p) for p in prefixes):
            continue
        col = np.asarray(samples[:, i], dtype=np.float64)
        mu_post = float(np.mean(col))
        sd_post = float(np.std(col, ddof=1))
        mu_pr = float(pmean[nm])
        sd_pr = float(psig[nm])
        out[nm] = {
            "prior_mean": round(mu_pr, 5),
            "prior_sigma": round(sd_pr, 5),
            "post_mean": round(mu_post, 5),
            "post_sigma": round(sd_post, 5),
            "pull_prior_sigma": round((mu_post - mu_pr) / max(sd_pr, 1e-8), 3),
            "sigma_post_over_prior": round(sd_post / max(sd_pr, 1e-8), 4),
        }
    return out


def _checkpoint_load(stage_path: Path, npz_path: Path, stamp: dict) -> tuple[dict, dict]:
    if stage_path.exists() and npz_path.exists():
        st = json.loads(stage_path.read_text())
        nz = dict(np.load(npz_path))
        return st, nz
    return (
        {
            "blind_id": stamp["BLIND_ID"],
            "blind_sha256": stamp["BLIND_SHA256"],
            "blind_mode": stamp["BLIND_MODE"],
            "fits": {},
        },
        {},
    )


def _checkpoint_save(stage_path: Path, npz_path: Path, st: dict, nz: dict) -> None:
    stage_path.write_text(json.dumps(st, indent=2))
    np.savez_compressed(npz_path, **nz)


def run_map_scan(cfg: dict, t0: float) -> None:
    """Cheap-first exact-NL MAP/Fisher scan over the full Wave 11 matrix (strictly zero-centered)."""
    log("=== WAVE 11 MODE: map_scan (exact-NL MAP + Fisher across bias, scale-cut, lens-nz) ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")

    # 1) Reference: Wave 10 Joint fiducial (`w10_phenom`, 8/6, dz_only)
    b2d_ref = slice_w11_2d_problem(base2d, cfg, bias_mode="w10_phenom", lens_nz_mode="dz_only")
    j_ref = assemble_w11_joint_problem(b2d_ref, b3d_k20, cfg)
    m_ref = solve_exact_map_and_fisher(
        j_ref["y"], j_ref["C_inv"], j_ref["pred_jit"],
        j_ref["pnames"], j_ref["pmean"], j_ref["psig"], j_ref["lo"], j_ref["hi"],
        n_gn=8,
    )
    om_ref, s8_ref = float(m_ref["th_map"][0]), float(m_ref["th_map"][1])
    sig_om_ref, sig_s8_ref = float(m_ref["sigma_Om"]), float(m_ref["sigma_S8"])
    log(
        f"  [MAP ref] joint_w10_ref: chi2={m_ref['chi2_map']:.2f}/{m_ref['dof_eff']:.1f} "
        f"(rchi2={m_ref['rchi2']:.3f}), sig(S8)={sig_s8_ref:.4f}, sig(Om)={sig_om_ref:.4f}, "
        f"FoM={m_ref['fom_fisher']:.1f}",
        t0,
    )

    specs: list[tuple[str, dict[str, Any]]] = [
        # Bias ladder (Joint)
        ("joint_w10_ref", {"probe": "joint", "bias_mode": "w10_phenom", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_linear_b1_only", {"probe": "joint", "bias_mode": "linear_b1_only", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_nl_b1_b2_coev", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_nl_b1_b2_free_bs2", {"probe": "joint", "bias_mode": "nl_b1_b2_free_bs2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_nl_b1_b2_bk2", {"probe": "joint", "bias_mode": "nl_b1_b2_bk2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_nl_b1_b2_coev_prior2x", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 2.0, "a5": False}),
        # Scale-cut ladder (Joint)
        ("joint_sc_10_8_linear", {"probe": "joint", "bias_mode": "linear_b1_only", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_sc_12_8_linear", {"probe": "joint", "bias_mode": "linear_b1_only", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_sc_10_8_coev", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("joint_sc_12_8_coev", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        # Lens photo-z ladder (Joint, under nl_b1_b2_coev)
        ("joint_lens_nz_fixed", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "fixed", "b2_s": 1.0, "a5": False}),
        ("joint_lens_nz_dz_stretch", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": False}),
        ("joint_lens_nz_2x_prior", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch_2x", "b2_s": 1.0, "a5": False}),
        ("joint_prod_candidate_full", {"probe": "joint", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": True}),
        # Standalone 2x2pt ladder
        ("two2pt_w10_ref", {"probe": "2x2pt", "bias_mode": "w10_phenom", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_linear_b1_only", {"probe": "2x2pt", "bias_mode": "linear_b1_only", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_nl_b1_b2_coev", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_nl_b1_b2_free_bs2", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_free_bs2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_nl_b1_b2_bk2", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_bk2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_sc_10_8_lin", {"probe": "2x2pt", "bias_mode": "linear_b1_only", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_sc_12_8_lin", {"probe": "2x2pt", "bias_mode": "linear_b1_only", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_sc_10_8_coev", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_coev", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_sc_12_8_coev", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_coev", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}),
        ("two2pt_dz_stretch", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": False}),
        ("two2pt_prod_candidate_full", {"probe": "2x2pt", "bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": True}),
    ]

    results: dict[str, Any] = {}
    for key, sp in specs:
        if key == "joint_w10_ref":
            results[key] = _pack_map_entry(
                m_ref, om_ref, s8_ref, sig_om_ref, sig_s8_ref,
                {"spec": sp, "n_counts": j_ref["n_counts"]},
            )
            continue
        is_joint = sp["probe"] == "joint"
        b2d = slice_w11_2d_problem(
            base2d,
            cfg,
            r_min_gg_mpch=sp["r_gg"],
            r_min_gk_mpch=sp["r_gk"],
            probe_split="3x2pt" if is_joint else "2x2pt",
            bias_mode=sp["bias_mode"],
            b2_prior_scale=sp["b2_s"],
            lens_nz_mode=sp["nz"],
            marg_alpha_fr_bins=(4,) if sp["a5"] else (),
        )
        if is_joint:
            prob = assemble_w11_joint_problem(b2d, b3d_k20, cfg)
            m = solve_exact_map_and_fisher(
                prob["y"], prob["C_inv"], prob["pred_jit"],
                prob["pnames"], prob["pmean"], prob["psig"], prob["lo"], prob["hi"],
                n_gn=8,
            )
            nc = prob["n_counts"]
        else:
            m = solve_exact_map_and_fisher(
                b2d["y_2d"], b2d["C_inv_2d"], b2d["pred_2d_jit"],
                b2d["pnames_2d"], b2d["pmean_2d"], b2d["psig_2d"], b2d["lo_2d"], b2d["hi_2d"],
                n_gn=8,
            )
            nc = b2d["n_counts"]
        entry = _pack_map_entry(m, om_ref, s8_ref, sig_om_ref, sig_s8_ref, {"spec": sp, "n_counts": nc})
        results[key] = entry
        log(
            f"  [MAP] {key}: dS8={entry['dS8_sigma_ref']:+.3f}sig, dOm={entry['dOm_sigma_ref']:+.3f}sig, "
            f"FoM={entry['fom_fisher']:.1f}, chi2={entry['chi2_map']:.2f}/{entry['dof_eff']:.1f}, "
            f"n_2d={nc['n_2d_total']}",
            t0,
        )

    out = {
        "blind_id": base2d["stamp"]["BLIND_ID"],
        "blind_sha256": base2d["stamp"]["BLIND_SHA256"],
        "blind_mode": base2d["stamp"]["BLIND_MODE"],
        "reference_frame": "zero_centered_at_joint_w10_ref_map",
        "ref_fisher_sigma_S8": round(sig_s8_ref, 5),
        "ref_fisher_sigma_Om": round(sig_om_ref, 5),
        "ref_fisher_fom": round(float(m_ref["fom_fisher"]), 2),
        "variants": results,
    }
    out_path = DATA_DIR / "wave11_map_profile_scan.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved strictly zero-centered Wave 11 MAP scan -> {out_path}", t0)


def _run_mcmc_stage(
    cfg: dict,
    t0: float,
    stage_name: str,
    stage_stem: str,
    tasks: list[tuple[str, dict[str, Any], int]],
    *,
    is_joint: bool,
) -> None:
    log(f"=== WAVE 11 STAGE: {stage_name} ({len(tasks)} exact-NL chains) ===", t0)
    base2d = load_base_5bin_hybrid_2d(cfg)
    b3d_k20 = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod") if is_joint else None

    stage_path = DATA_DIR / f"_tmp_w11_{stage_stem}.json"
    npz_path = DATA_DIR / f"_tmp_w11_{stage_stem}_chains.npz"
    st, nz = _checkpoint_load(stage_path, npz_path, base2d["stamp"])

    for idx_t, (key, sp, seed) in enumerate(tasks, 1):
        if key in st["fits"] and f"{key}_cosmo_samples" in nz:
            prev_rhat = float(st["fits"][key].get("rhat_max", 99.0))
            if prev_rhat < 1.01:
                log(f"  [{idx_t}/{len(tasks)}] SKIP (already converged, rhat_max={prev_rhat:.4f}): {key}", t0)
                continue
            log(f"  [{idx_t}/{len(tasks)}] RE-RUN (prev rhat_max={prev_rhat:.4f} >= 1.01): {key}", t0)

        log(f"  [{idx_t}/{len(tasks)}] Running exact-NL HMC: {key} ({sp})...", t0)
        b2d = slice_w11_2d_problem(
            base2d,
            cfg,
            r_min_gg_mpch=sp["r_gg"],
            r_min_gk_mpch=sp["r_gk"],
            probe_split="3x2pt" if is_joint else "2x2pt",
            bias_mode=sp["bias_mode"],
            b2_prior_scale=sp["b2_s"],
            lens_nz_mode=sp["nz"],
            marg_alpha_fr_bins=(4,) if sp["a5"] else (),
        )
        if is_joint:
            assert b3d_k20 is not None
            prob = assemble_w11_joint_problem(b2d, b3d_k20, cfg)
            y, C_inv, pred_jit, make_grad = prob["y"], prob["C_inv"], prob["pred_jit"], prob["make_grad"]
            pnames, pmean, psig, lo, hi = prob["pnames"], prob["pmean"], prob["psig"], prob["lo"], prob["hi"]
            nc = prob["n_counts"]
            if key == "joint_lens_nz_2x_prior":
                n_burn, n_steps = 160, 340
            else:
                n_burn, n_steps = 120, 280
        else:
            y, C_inv, pred_jit, make_grad = b2d["y_2d"], b2d["C_inv_2d"], b2d["pred_2d_jit"], b2d["make_tab_2d"]
            pnames, pmean, psig, lo, hi = b2d["pnames_2d"], b2d["pmean_2d"], b2d["psig_2d"], b2d["lo_2d"], b2d["hi_2d"]
            nc = b2d["n_counts"]
            n_burn, n_steps = 100, 220

        res = run_exact_nonlinear_mcmc(
            y, C_inv, pred_jit,
            pnames, pmean, psig, lo, hi,
            seed=seed,
            n_gn=8,
            init_center=None,
            n_chains=8,
            n_burn=n_burn,
            n_steps=n_steps,
            max_extra_rounds=8,
            make_grad_predict_jax=make_grad,
            rhat_target_max=1.0085,
        )
        nuis_cal = extract_nuisance_calibration(res["samples"], pnames, pmean, psig)
        fom = _fom_s8_om(res["samples"][:, :2])
        log(
            f"    -> {key}: rhat_cosmo={[round(x, 4) for x in res['rhat_cosmo']]}, "
            f"rhat_max={res['rhat_max']:.4f}, nl_dchi2={res['nl_check_max_dchi2']:.2e}, "
            f"FoM={fom:.1f}, chi2={res['chi2_map']:.2f}/{res['dof_eff']:.1f}",
            t0,
        )
        st["fits"][key] = _pack_raw_fit_for_stage(
            res,
            {
                "stage": stage_name,
                "spec": sp,
                "n_counts": nc,
                "nuisance_calibration": nuis_cal,
            },
        )
        nz[f"{key}_cosmo_samples"] = np.asarray(res["samples"][:, :2], dtype=np.float64)
        _checkpoint_save(stage_path, npz_path, st, nz)

    log(f"Completed stage {stage_name} -> {stage_path}", t0)


def run_stage_bias_joint(cfg: dict, t0: float) -> None:
    tasks = [
        ("joint_w10_ref", {"bias_mode": "w10_phenom", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261201),
        ("joint_linear_b1_only", {"bias_mode": "linear_b1_only", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261301),
        ("joint_nl_b1_b2_coev", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261302),
        ("joint_nl_b1_b2_free_bs2", {"bias_mode": "nl_b1_b2_free_bs2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261303),
        ("joint_nl_b1_b2_bk2", {"bias_mode": "nl_b1_b2_bk2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261304),
        ("joint_nl_b1_b2_coev_prior2x", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 2.0, "a5": False}, 20261305),
    ]
    _run_mcmc_stage(cfg, t0, "bias_joint", "bias_joint", tasks, is_joint=True)


def run_stage_2x2pt(cfg: dict, t0: float) -> None:
    tasks = [
        ("two2pt_w10_ref", {"bias_mode": "w10_phenom", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261310),
        ("two2pt_linear_b1_only", {"bias_mode": "linear_b1_only", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261311),
        ("two2pt_nl_b1_b2_coev", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261312),
        ("two2pt_nl_b1_b2_free_bs2", {"bias_mode": "nl_b1_b2_free_bs2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261313),
        ("two2pt_nl_b1_b2_bk2", {"bias_mode": "nl_b1_b2_bk2", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261314),
        ("two2pt_sc_10_8_lin", {"bias_mode": "linear_b1_only", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261315),
        ("two2pt_sc_12_8_lin", {"bias_mode": "linear_b1_only", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261316),
        ("two2pt_sc_12_8_coev", {"bias_mode": "nl_b1_b2_coev", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261318),
        ("two2pt_prod_candidate_full", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": True}, 20261320),
    ]
    _run_mcmc_stage(cfg, t0, "2x2pt", "2x2pt", tasks, is_joint=False)


def run_stage_scalecuts_joint(cfg: dict, t0: float) -> None:
    tasks = [
        ("joint_sc_10_8_linear", {"bias_mode": "linear_b1_only", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261331),
        ("joint_sc_12_8_linear", {"bias_mode": "linear_b1_only", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261332),
        ("joint_sc_10_8_coev", {"bias_mode": "nl_b1_b2_coev", "r_gg": 10.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261333),
        ("joint_sc_12_8_coev", {"bias_mode": "nl_b1_b2_coev", "r_gg": 12.0, "r_gk": 8.0, "nz": "dz_only", "b2_s": 1.0, "a5": False}, 20261334),
    ]
    _run_mcmc_stage(cfg, t0, "scalecuts_joint", "scalecuts_joint", tasks, is_joint=True)


def run_stage_lens_nz_joint(cfg: dict, t0: float) -> None:
    tasks = [
        ("joint_lens_nz_fixed", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "fixed", "b2_s": 1.0, "a5": False}, 20261341),
        ("joint_lens_nz_dz_stretch", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": False}, 20261342),
        ("joint_lens_nz_2x_prior", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch_2x", "b2_s": 1.0, "a5": False}, 20261343),
        ("joint_prod_candidate_full", {"bias_mode": "nl_b1_b2_coev", "r_gg": 8.0, "r_gk": 6.0, "nz": "dz_stretch", "b2_s": 1.0, "a5": True}, 20261344),
    ]
    _run_mcmc_stage(cfg, t0, "lens_nz_joint", "lens_nz_joint", tasks, is_joint=True)


def merge_stages_w11(t0: float) -> None:
    """Strictly zero-center all Wave 11 chains at `joint_w10_ref`, compute tensions, and delete temps."""
    log("=== WAVE 11 MODE: merge (strict zero-centering + CS vs 2x2pt tensions + temp cleanup) ===", t0)
    stems = ("bias_joint", "2x2pt", "scalecuts_joint", "lens_nz_joint")
    raw_fits: dict[str, Any] = {}
    raw_samples: dict[str, np.ndarray] = {}
    blind_meta: dict[str, str] = {}

    for stem in stems:
        sp = DATA_DIR / f"_tmp_w11_{stem}.json"
        np_p = DATA_DIR / f"_tmp_w11_{stem}_chains.npz"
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

    ref_key = "joint_w10_ref"
    ref_raw = raw_samples[f"{ref_key}_cosmo_samples"]
    om_ref = float(np.mean(ref_raw[:, 0]))
    s8_ref = float(np.mean(ref_raw[:, 1]))
    sig_om_ref = float(np.std(ref_raw[:, 0], ddof=1))
    sig_s8_ref = float(np.std(ref_raw[:, 1], ddof=1))
    fom_ref = float(_fom_s8_om(ref_raw))

    # Load Wave 10's frozen zero-centered `probe_cs` chain (same reference frame!)
    w10_npz_path = CHAIN_DIR / "wave10_preunblinding_chains_zero_centered.npz"
    w10_npz = np.load(w10_npz_path)
    cs_zc = np.asarray(w10_npz["probe_cs_dOm_dS8"], dtype=np.float64)

    zc_fits: dict[str, Any] = {}
    zc_npz: dict[str, np.ndarray] = {}
    for key, f in raw_fits.items():
        s_raw = raw_samples[f"{key}_cosmo_samples"]
        dOm_arr = s_raw[:, 0] - om_ref
        dS8_arr = s_raw[:, 1] - s8_ref
        zc_arr = np.column_stack([dOm_arr, dS8_arr])
        zc_npz[f"{key}_dOm_dS8"] = zc_arr

        dOm_mean = float(np.mean(dOm_arr))
        dS8_mean = float(np.mean(dS8_arr))
        sig_om = float(np.std(dOm_arr, ddof=1))
        sig_s8 = float(np.std(dS8_arr, ddof=1))
        fom = float(_fom_s8_om(zc_arr))
        dS8_sig = dS8_mean / sig_s8_ref
        dOm_sig = dOm_mean / sig_om_ref

        entry: dict[str, Any] = {
            "dS8": round(dS8_mean, 6),
            "dOm": round(dOm_mean, 6),
            "dS8_sigma_ref": round(dS8_sig, 4),
            "dOm_sigma_ref": round(dOm_sig, 4),
            "max_abs_sigma_ref": round(max(abs(dS8_sig), abs(dOm_sig)), 4),
            "within_0p3_sigma": bool(max(abs(dS8_sig), abs(dOm_sig)) <= 0.30),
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
        zc_fits[key] = entry

    ref_mean = np.mean(zc_npz[f"{ref_key}_dOm_dS8"], axis=0)
    if float(np.max(np.abs(ref_mean))) >= 1e-12:
        raise RuntimeError(f"Zero-centering invariant violated: {ref_mean}")

    # Compute CS vs 2x2pt tension for every standalone 2x2pt variant
    def _res_view(arr: np.ndarray) -> dict[str, np.ndarray]:
        return {"mean": np.mean(arr, axis=0), "samples": arr}

    cs_vs_2x2pt_tensions: dict[str, Any] = {}
    for key in zc_fits:
        if key.startswith("two2pt_"):
            t = _tension_2d(_res_view(cs_zc), _res_view(zc_npz[f"{key}_dOm_dS8"]))
            cs_vs_2x2pt_tensions[key] = {
                "dS8": round(float(t["dS8"]), 5),
                "dOm": round(float(t["dOm"]), 5),
                "sigma_diff_S8": round(float(t["sigma_diff_S8"]), 4),
                "sigma_diff_Om": round(float(t["sigma_diff_Om"]), 4),
                "dS8_sigma": round(float(t["dS8_sigma"]), 3),
                "dOm_sigma": round(float(t["dOm_sigma"]), 3),
                "chi2_2d": round(float(t["chi2_2d"]), 3),
                "pte_2d": round(float(t["pte_2d"]), 4),
                "n_sigma_2d": round(float(t["n_sigma_2d"]), 3),
            }

    # Build relative-to-coev shifts for lens-nz and scale-cut comparisons as well
    coev_dS8 = zc_fits["joint_nl_b1_b2_coev"]["dS8"]
    coev_dOm = zc_fits["joint_nl_b1_b2_coev"]["dOm"]
    coev_fom = zc_fits["joint_nl_b1_b2_coev"]["fom_S8_Om"]
    for key, f in zc_fits.items():
        if key.startswith("joint_"):
            ds8_c = (f["dS8"] - coev_dS8) / sig_s8_ref
            dom_c = (f["dOm"] - coev_dOm) / sig_om_ref
            f["dS8_sigma_vs_coev"] = round(ds8_c, 4)
            f["dOm_sigma_vs_coev"] = round(dom_c, 4)
            f["max_abs_sigma_vs_coev"] = round(max(abs(ds8_c), abs(dom_c)), 4)
            f["fom_pct_vs_coev"] = round(100.0 * (f["fom_S8_Om"] / coev_fom - 1.0), 2)

    all_rhat_cosmo_ok = all(max(f["rhat_cosmo"]) < 1.01 for f in zc_fits.values())
    all_rhat_max_ok = all(float(f["rhat_max"]) < 1.01 for f in zc_fits.values())
    all_nl_ok = all(float(f["nl_check_max_dchi2"]) < 1e-11 for f in zc_fits.values())

    final_summary = {
        **blind_meta,
        "reference_frame": "zero_centered_at_wave10_joint_5bin_l5_bright_phys_mod",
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
        "cs_vs_2x2pt_tensions": cs_vs_2x2pt_tensions,
        "fits": zc_fits,
    }

    out_json = DATA_DIR / "wave11_nlbias_and_lens_nz_closure.json"
    out_npz = CHAIN_DIR / "wave11_nlbias_lens_nz_chains_zero_centered.npz"
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_summary, indent=2))
    np.savez_compressed(out_npz, **zc_npz)

    # Delete all temporary stage files immediately after merge!
    for stem in stems:
        for tmp in (
            DATA_DIR / f"_tmp_w11_{stem}.json",
            DATA_DIR / f"_tmp_w11_{stem}_chains.npz",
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
        description="River 4 Wave 11: 1-Loop Nonlinear/Tidal Bias, 2x2pt Scale Cuts, and Lens n(z) Closure"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "map_scan",
            "stage_bias_joint",
            "stage_2x2pt",
            "stage_scalecuts_joint",
            "stage_lens_nz_joint",
            "merge",
        ],
        required=True,
    )
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_analysis_config()

    if args.mode == "map_scan":
        run_map_scan(cfg, t0)
    elif args.mode == "stage_bias_joint":
        run_stage_bias_joint(cfg, t0)
    elif args.mode == "stage_2x2pt":
        run_stage_2x2pt(cfg, t0)
    elif args.mode == "stage_scalecuts_joint":
        run_stage_scalecuts_joint(cfg, t0)
    elif args.mode == "stage_lens_nz_joint":
        run_stage_lens_nz_joint(cfg, t0)
    elif args.mode == "merge":
        merge_stages_w11(t0)


if __name__ == "__main__":
    main()
