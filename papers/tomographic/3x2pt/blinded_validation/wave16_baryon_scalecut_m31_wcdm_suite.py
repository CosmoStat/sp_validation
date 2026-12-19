#!/usr/bin/env python3
"""River 4 Wave 16: Blinded Option B1 Baryonic Feedback (A_mod / HMcode / S19),
Scale-Cut Ladder, Spin-2 M_31 PSF Marginalization & w0CDM Extension Stability Suite.

Staged exact-NL runner (`--stage map | s1 | s2 | s3 | s4 | merge`):
  - `map`: Cheap exact-NL Gauss-Newton MAP & Fisher diagnostics across all 16 configs
           (plus flat-prior M_31 check) BEFORE launching HMC.
  - `s1`:  Baryonic feedback ladder on Option B1 3x2pt (`hmcode`, `dmo`, `amod`, `s19`).
  - `s2`:  Baryonic feedback ladder on Option B1 Joint LSx 3D + 3x2pt (`hmcode`, `dmo`, `amod`, `s19`).
  - `s3`:  Scale-cut stability ladder on Option B1 3x2pt & Joint (`conservative`, `aggressive`).
  - `s4`:  Spin-2 M_31 PSF marginalization + blinded w0CDM extension on Option B1 3x2pt & Joint.
  - `merge`: Strictly zero-centers all chains (`|ref_mean| < 1e-12`), computes Gratton-Challinor
             `sigma_diff` shifts, 2D/3D FoM, `X_lens-w_0` correlation, writes summary JSON +
             zero-centered `.npz`, and deletes all temporary `_tmp_w16_*` files.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` and SHA256 parity (`b82796449dfc760e`) on every real file.
  - NEVER touches `.blind_secret.json`; NEVER prints, logs, returns, or writes unshifted
    real-data `(omega_m, S_8, sigma_8, w0)`.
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

from wave11_nlbias_lens_nz_model import ensure_narcissus_compat  # noqa: E402

ensure_narcissus_compat()

from exact_nonlinear_sampler import (  # noqa: E402
    compute_split_rhat_and_ess,
    run_exact_nonlinear_mcmc,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave5_frostz_closure import log  # noqa: E402
from wave7_lsx3d_joint_validation import _fom_s8_om  # noqa: E402
from wave9_kmax_forensics import build_3d_bundle_flex, solve_exact_map_and_fisher  # noqa: E402
from wave10_preunblinding_budget import (  # noqa: E402
    EXPECTED_BLIND_SHA256,
    load_base_5bin_hybrid_2d,
)
from wave11_nlbias_and_lens_nz_closure import extract_nuisance_calibration  # noqa: E402
from wave16_baryon_scalecut_m31_wcdm_model import (  # noqa: E402
    FORBIDDEN_W16,
    W0_BOUNDS,
    assemble_w16_joint_problem,
    build_w16_2d_problem,
    compute_fom_3d,
    compute_gratton_challinor_shift,
    load_r1_w22_m31_templates,
    pack_w16_2d_prob,
    sanitize_w16_blinded_dict,
)


def _build_all_specs(
    base2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    m31_tpl: dict[str, np.ndarray],
) -> dict[str, tuple[str, dict[str, Any]]]:
    """Lazy factory descriptors for all 16 Wave 16 configurations."""
    return {
        # Stage 1: Baryon feedback on Option B1 3x2pt
        "three2pt_optB1_hmcode": ("2d", dict(baryon_mode="hmcode", scalecut_mode="fiducial")),
        "three2pt_optB1_dmo": ("2d", dict(baryon_mode="dmo", scalecut_mode="fiducial")),
        "three2pt_optB1_amod": ("2d", dict(baryon_mode="amod", scalecut_mode="fiducial")),
        "three2pt_optB1_s19": ("2d", dict(baryon_mode="s19", scalecut_mode="fiducial")),
        # Stage 2: Baryon feedback on Option B1 Joint LSx 3D + 3x2pt
        "joint_optB1_hmcode": ("joint", dict(baryon_mode="hmcode", scalecut_mode="fiducial")),
        "joint_optB1_dmo": ("joint", dict(baryon_mode="dmo", scalecut_mode="fiducial")),
        "joint_optB1_amod": ("joint", dict(baryon_mode="amod", scalecut_mode="fiducial")),
        "joint_optB1_s19": ("joint", dict(baryon_mode="s19", scalecut_mode="fiducial")),
        # Stage 3: Scale-cut ladder on Option B1 3x2pt & Joint
        "three2pt_optB1_cons": ("2d", dict(baryon_mode="hmcode", scalecut_mode="conservative")),
        "three2pt_optB1_agg": ("2d", dict(baryon_mode="hmcode", scalecut_mode="aggressive")),
        "joint_optB1_cons": ("joint", dict(baryon_mode="hmcode", scalecut_mode="conservative")),
        "joint_optB1_agg": ("joint", dict(baryon_mode="hmcode", scalecut_mode="aggressive")),
        # Stage 4: Spin-2 M_31 marginalization & w0CDM extension on Option B1 3x2pt & Joint
        "three2pt_optB1_m31": ("2d", dict(baryon_mode="hmcode", scalecut_mode="fiducial", use_m31_marg=True)),
        "joint_optB1_m31": ("joint", dict(baryon_mode="hmcode", scalecut_mode="fiducial", use_m31_marg=True)),
        "three2pt_optB1_wcdm": ("2d", dict(baryon_mode="hmcode", scalecut_mode="fiducial", use_wcdm=True)),
        "joint_optB1_wcdm": ("joint", dict(baryon_mode="hmcode", scalecut_mode="fiducial", use_wcdm=True)),
    }


def _materialize_prob(
    kind: str,
    kwargs: dict[str, Any],
    base2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    m31_tpl: dict[str, np.ndarray],
) -> dict[str, Any]:
    p2d = build_w16_2d_problem(base2d, cfg, m31_templates=m31_tpl, **kwargs)
    if kind == "2d":
        return pack_w16_2d_prob(p2d)
    return assemble_w16_joint_problem(p2d, b3d, cfg)


def get_deterministic_anchors(
    base2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
    m31_tpl: dict[str, np.ndarray],
    *,
    need_wcdm: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute deterministic in-memory MAP anchors for strict pre-centering of stage checkpoints."""
    p_lcdm = _materialize_prob("joint", dict(baryon_mode="hmcode", scalecut_mode="fiducial"), base2d, b3d, cfg, m31_tpl)
    res_l = solve_exact_map_and_fisher(
        p_lcdm["y"], p_lcdm["C_inv"], p_lcdm["pred_jit"],
        p_lcdm["pnames"], p_lcdm["pmean"], p_lcdm["psig"], p_lcdm["lo"], p_lcdm["hi"], n_gn=8,
    )
    anchor_lcdm = np.asarray(res_l["th_map"][:2], dtype=np.float64)

    anchor_wcdm = None
    if need_wcdm:
        p_w = _materialize_prob("joint", dict(baryon_mode="hmcode", scalecut_mode="fiducial", use_wcdm=True), base2d, b3d, cfg, m31_tpl)
        res_w = solve_exact_map_and_fisher(
            p_w["y"], p_w["C_inv"], p_w["pred_jit"],
            p_w["pnames"], p_w["pmean"], p_w["psig"], p_w["lo"], p_w["hi"], n_gn=8,
        )
        anchor_wcdm = np.asarray(res_w["th_map"][:3], dtype=np.float64)

    return anchor_lcdm, anchor_wcdm


def run_w16_hmc_chain(
    name: str,
    prob: dict[str, Any],
    map_anchor: np.ndarray,
    *,
    seed: int,
    n_burn: int = 160,
    n_steps: int = 340,
    max_extra_rounds: int = 3,
    n_leapfrog: int = 8,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact-NL JAX HMC + Stage-2 exact MH and immediately subtract `map_anchor`."""
    use_wcdm = bool(prob.get("use_wcdm", False))
    n_cosmo = 3 if use_wcdm else 2
    n_chains = 8

    log(
        f"  Running exact-NL JAX HMC: {name} (n_data={prob['n_data']}, n_par={len(prob['pnames'])}, "
        f"wcdm={use_wcdm}, burn={n_burn}, steps={n_steps}, extra={max_extra_rounds}, lf={n_leapfrog})...",
        t0,
    )

    make_grad_fn = prob["make_grad"]
    if use_wcdm:
        # Bind a wide w0 Chebyshev bracket covering W0_BOUNDS cleanly
        def _bound_make_grad(om_g, s8_g):
            return make_grad_fn(om_g, s8_g, np.linspace(W0_BOUNDS[0], W0_BOUNDS[1], 5))
    else:
        _bound_make_grad = make_grad_fn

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
        n_chains=n_chains,
        n_burn=n_burn,
        n_steps=n_steps,
        n_leapfrog=n_leapfrog,
        max_extra_rounds=max_extra_rounds,
        make_grad_predict_jax=_bound_make_grad,
        rhat_target_max=1.008,
    )
    samples = np.asarray(res["samples"], dtype=np.float64)
    # Subtract deterministic MAP anchor immediately so unshifted cosmology never leaves memory
    dcosmo = samples[:, :n_cosmo] - map_anchor[None, :n_cosmo]

    # Compute split-Rhat across all cosmology parameters (2 for LCDM, 3 for w0CDM)
    chains_3d = samples.reshape(n_chains, -1, samples.shape[1])
    rhat_all, ess_all = compute_split_rhat_and_ess(chains_3d)
    rhat_cosmo = [round(float(x), 5) for x in rhat_all[:n_cosmo]]
    rhat_max = round(float(np.max(rhat_all)), 5)
    ess_cosmo = [round(float(x), 1) for x in ess_all[:n_cosmo]]

    fom_2d = float(_fom_s8_om(dcosmo[:, :2]))
    nuis_all = extract_nuisance_calibration(
        samples,
        prob["pnames"],
        prob["pmean"],
        prob["psig"],
        prefixes=("X_lens", "A_mod", "log10_T_AGN", "log10_M_c", "theta_ej", "alpha_31", "beta_31", "A_IA"),
    )
    nuis = {k: v for k, v in nuis_all.items() if k not in prob["pinned"] and k not in FORBIDDEN_W16}
    dchi2 = float(res["nl_check_max_dchi2"])

    meta: dict[str, Any] = {
        "name": name,
        "use_wcdm": use_wcdm,
        "n_data": int(prob["n_data"]),
        "n_params": int(len(prob["pnames"])),
        "chi2_map": round(float(res["chi2_map"]), 4),
        "rchi2_map": round(float(res["chi2_map"]) / max(prob["n_data"], 1), 4),
        "fom_2d": round(fom_2d, 2),
        "sigma_om": round(float(np.std(dcosmo[:, 0])), 6),
        "sigma_s8": round(float(np.std(dcosmo[:, 1])), 6),
        "rhat_cosmo": rhat_cosmo,
        "rhat_max": rhat_max,
        "ess_cosmo": ess_cosmo,
        "nl_check_max_dchi2": dchi2,
        "nuisances": nuis,
    }
    if use_wcdm:
        fom_3d = compute_fom_3d(dcosmo)
        sig_w0 = float(np.std(dcosmo[:, 2]))
        i_xl = prob["pnames"].index("X_lens")
        r_xl_w0 = float(np.corrcoef(samples[:, i_xl], dcosmo[:, 2])[0, 1])
        r_om_w0 = float(np.corrcoef(dcosmo[:, 0], dcosmo[:, 2])[0, 1])
        r_s8_w0 = float(np.corrcoef(dcosmo[:, 1], dcosmo[:, 2])[0, 1])
        meta.update(
            {
                "sigma_w0": round(sig_w0, 6),
                "fom_3d": round(fom_3d, 2),
                "corr_xlens_w0": round(r_xl_w0, 4),
                "corr_om_w0": round(r_om_w0, 4),
                "corr_s8_w0": round(r_s8_w0, 4),
            }
        )
        log(
            f"    Done {name}: FoM2D={fom_2d:.1f}, FoM3D={fom_3d:.1f}, sig_Om={meta['sigma_om']:.5f}, "
            f"sig_S8={meta['sigma_s8']:.5f}, sig_w0={sig_w0:.4f}, r(Xl,w0)={r_xl_w0:+.3f}, "
            f"rhat_cosmo={rhat_cosmo}, dchi2={dchi2:.2e}",
            t0,
        )
    else:
        log(
            f"    Done {name}: FoM2D={fom_2d:.1f}, sig_Om={meta['sigma_om']:.5f}, sig_S8={meta['sigma_s8']:.5f}, "
            f"chi2={meta['chi2_map']:.2f}/{prob['n_data']}, rhat_cosmo={rhat_cosmo}, dchi2={dchi2:.2e}",
            t0,
        )
    return meta, dcosmo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["map", "s1", "s2", "s3", "s4", "tighten", "merge"], required=True)
    args = parser.parse_args()
    t0 = time.time()

    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    stamp = base2d["stamp"]
    if stamp["BLIND_SHA256"] != EXPECTED_BLIND_SHA256:
        raise RuntimeError(f"Blind SHA256 mismatch: {stamp['BLIND_SHA256']} != {EXPECTED_BLIND_SHA256}")

    b3d = build_3d_bundle_flex(cfg, k_max=0.20, ells_fit=(0, 2), prior_preset="phys_mod")
    m31_tpl = load_r1_w22_m31_templates(base2d["eng_lsx"].theta_arcmin)
    specs = _build_all_specs(base2d, b3d, cfg, m31_tpl)

    st_files = {
        "map": DATA_DIR / "_tmp_w16_map.json",
        "s1_j": DATA_DIR / "_tmp_w16_s1.json",
        "s1_n": CHAIN_DIR / "_tmp_w16_s1.npz",
        "s2_j": DATA_DIR / "_tmp_w16_s2.json",
        "s2_n": CHAIN_DIR / "_tmp_w16_s2.npz",
        "s3_j": DATA_DIR / "_tmp_w16_s3.json",
        "s3_n": CHAIN_DIR / "_tmp_w16_s3.npz",
        "s4_j": DATA_DIR / "_tmp_w16_s4.json",
        "s4_n": CHAIN_DIR / "_tmp_w16_s4.npz",
    }

    if args.stage == "map":
        log("=== WAVE 16 STAGE MAP: Cheap Exact-NL MAP & Fisher Diagnostics ===", t0)
        anchor_lcdm, anchor_wcdm = get_deterministic_anchors(base2d, b3d, cfg, m31_tpl, need_wcdm=True)
        assert anchor_wcdm is not None
        scan: dict[str, Any] = {}
        for nm, (kind, kw) in specs.items():
            pr = _materialize_prob(kind, kw, base2d, b3d, cfg, m31_tpl)
            rm = solve_exact_map_and_fisher(
                pr["y"], pr["C_inv"], pr["pred_jit"],
                pr["pnames"], pr["pmean"], pr["psig"], pr["lo"], pr["hi"], n_gn=8,
            )
            use_w = bool(pr.get("use_wcdm", False))
            cov2 = np.asarray(rm["P_cov"][:2, :2], dtype=np.float64)
            fom2 = float(1.0 / np.sqrt(max(np.linalg.det(cov2), 1e-30)))
            if use_w:
                dth = np.asarray(rm["th_map"][:3], dtype=np.float64) - anchor_wcdm
                cov3 = np.asarray(rm["P_cov"][:3, :3], dtype=np.float64)
                fom3 = float(1.0 / np.sqrt(max(np.linalg.det(cov3), 1e-30)))
                sig_w0 = float(np.sqrt(max(cov3[2, 2], 0.0)))
                scan[nm] = {
                    "n_data": pr["n_data"],
                    "chi2_map": round(float(rm["chi2_map"]), 3),
                    "fom_2d_fisher": round(fom2, 1),
                    "fom_3d_fisher": round(fom3, 1),
                    "sigma_om_fisher": round(float(np.sqrt(max(cov2[0, 0], 0.0))), 5),
                    "sigma_s8_fisher": round(float(np.sqrt(max(cov2[1, 1], 0.0))), 5),
                    "sigma_w0_fisher": round(sig_w0, 4),
                    "delta_om_map": round(float(dth[0]), 5),
                    "delta_s8_map": round(float(dth[1]), 5),
                    "delta_w0_map": round(float(dth[2]), 5),
                }
                log(
                    f"  MAP {nm:24s}: chi2={rm['chi2_map']:.1f}/{pr['n_data']}, FoM2D={fom2:.0f}, "
                    f"FoM3D={fom3:.0f}, sig(w0)={sig_w0:.3f}, dS8={dth[1]:+.4f}, dw0={dth[2]:+.4f}",
                    t0,
                )
            else:
                dth = np.asarray(rm["th_map"][:2], dtype=np.float64) - anchor_lcdm
                scan[nm] = {
                    "n_data": pr["n_data"],
                    "chi2_map": round(float(rm["chi2_map"]), 3),
                    "fom_2d_fisher": round(fom2, 1),
                    "sigma_om_fisher": round(float(np.sqrt(max(cov2[0, 0], 0.0))), 5),
                    "sigma_s8_fisher": round(float(np.sqrt(max(cov2[1, 1], 0.0))), 5),
                    "delta_om_map": round(float(dth[0]), 5),
                    "delta_s8_map": round(float(dth[1]), 5),
                }
                log(
                    f"  MAP {nm:24s}: chi2={rm['chi2_map']:.1f}/{pr['n_data']}, FoM2D={fom2:.0f}, "
                    f"sig(S8)={np.sqrt(cov2[1,1]):.4f}, dS8={dth[1]:+.4f}, dOm={dth[0]:+.4f}",
                    t0,
                )
        st_files["map"].write_text(json.dumps(sanitize_w16_blinded_dict({"map_fisher_scan": scan}), indent=2))
        log(f"Stage MAP complete in {time.time() - t0:.1f}s", t0)
        return

    stage_keys = {
        "s1": [
            ("three2pt_optB1_hmcode", 20261601),
            ("three2pt_optB1_dmo", 20261602),
            ("three2pt_optB1_amod", 20261603),
            ("three2pt_optB1_s19", 20261604),
        ],
        "s2": [
            ("joint_optB1_hmcode", 20261605),
            ("joint_optB1_dmo", 20261606),
            ("joint_optB1_amod", 20261607),
            ("joint_optB1_s19", 20261608),
        ],
        "s3": [
            ("three2pt_optB1_cons", 20261609),
            ("three2pt_optB1_agg", 20261610),
            ("joint_optB1_cons", 20261611),
            ("joint_optB1_agg", 20261612),
        ],
        "s4": [
            ("three2pt_optB1_m31", 20261613),
            ("joint_optB1_m31", 20261614),
            ("three2pt_optB1_wcdm", 20261615),
            ("joint_optB1_wcdm", 20261616),
        ],
    }

    if args.stage in stage_keys:
        need_w = args.stage == "s4"
        log(f"=== WAVE 16 STAGE {args.stage.upper()} ===", t0)
        anchor_lcdm, anchor_wcdm = get_deterministic_anchors(base2d, b3d, cfg, m31_tpl, need_wcdm=need_w)
        meta_out: dict[str, Any] = {}
        npz_out: dict[str, np.ndarray] = {}
        for nm, seed in stage_keys[args.stage]:
            kind, kw = specs[nm]
            pr = _materialize_prob(kind, kw, base2d, b3d, cfg, m31_tpl)
            is_w = bool(pr.get("use_wcdm", False))
            anc = anchor_wcdm if is_w else anchor_lcdm
            assert anc is not None
            # Give w0CDM slightly more leapfrog steps for crisp rhat < 1.01
            m, dc = run_w16_hmc_chain(
                nm,
                pr,
                anc,
                seed=seed,
                n_burn=180 if is_w else 140,
                n_steps=380 if is_w else 300,
                max_extra_rounds=3,
                n_leapfrog=10 if is_w else 8,
                t0=t0,
            )
            meta_out[nm] = m
            npz_out[nm] = dc
        st_files[f"{args.stage}_j"].write_text(json.dumps(sanitize_w16_blinded_dict(meta_out), indent=2))
        np.savez_compressed(st_files[f"{args.stage}_n"], **npz_out)
        log(f"Stage {args.stage.upper()} complete in {time.time() - t0:.1f}s", t0)
        return

    if args.stage == "tighten":
        log("=== WAVE 16 STAGE TIGHTEN: Surgical Convergence Tightening for any rhat_cosmo >= 1.01 ===", t0)
        anchor_lcdm, _ = get_deterministic_anchors(base2d, b3d, cfg, m31_tpl, need_wcdm=False)
        for st_name, chain_name, new_seed in [
            ("s1", "three2pt_optB1_s19", 20261624),
            ("s3", "three2pt_optB1_cons", 20261629),
        ]:
            cur_meta = json.loads(st_files[f"{st_name}_j"].read_text())
            if max(cur_meta[chain_name]["rhat_cosmo"]) < 1.01:
                log(f"  Skipping {chain_name}: already converged ({cur_meta[chain_name]['rhat_cosmo']})", t0)
                continue
            cur_npz = {k: np.asarray(v, dtype=np.float64) for k, v in np.load(st_files[f"{st_name}_n"]).items()}
            kind, kw = specs[chain_name]
            pr = _materialize_prob(kind, kw, base2d, b3d, cfg, m31_tpl)
            m_new, dc_new = run_w16_hmc_chain(
                chain_name,
                pr,
                anchor_lcdm,
                seed=new_seed,
                n_burn=220,
                n_steps=480,
                max_extra_rounds=4,
                n_leapfrog=12,
                t0=t0,
            )
            cur_meta[chain_name] = m_new
            cur_npz[chain_name] = dc_new
            st_files[f"{st_name}_j"].write_text(json.dumps(sanitize_w16_blinded_dict(cur_meta), indent=2))
            np.savez_compressed(st_files[f"{st_name}_n"], **cur_npz)
        log(f"Stage TIGHTEN complete in {time.time() - t0:.1f}s", t0)
        return

    # Stage MERGE
    log("=== WAVE 16 STAGE MERGE: Zero-Centering, Comparisons & Archive ===", t0)
    d_map = json.loads(st_files["map"].read_text()) if st_files["map"].exists() else {}
    all_meta: dict[str, Any] = {}
    all_raw: dict[str, np.ndarray] = {}
    for st in ("s1", "s2", "s3", "s4"):
        all_meta.update(json.loads(st_files[f"{st}_j"].read_text()))
        nz = np.load(st_files[f"{st}_n"])
        all_raw.update({k: np.asarray(nz[k], dtype=np.float64) for k in nz.files})

    # Separate strict zero-centering frames:
    # 1. All 14 LCDM chains zero-centered relative to `joint_optB1_hmcode` posterior mean
    ref_lcdm = np.mean(all_raw["joint_optB1_hmcode"], axis=0)
    # 2. Both w0CDM chains zero-centered relative to `joint_optB1_wcdm` posterior mean (Om, S8, w0)
    ref_wcdm = np.mean(all_raw["joint_optB1_wcdm"], axis=0)

    all_zc: dict[str, np.ndarray] = {}
    for k, v in all_raw.items():
        if all_meta[k]["use_wcdm"]:
            all_zc[k] = v - ref_wcdm[None, :]
        else:
            all_zc[k] = v - ref_lcdm[None, :]

    ref_check_lcdm = float(np.max(np.abs(np.mean(all_zc["joint_optB1_hmcode"], axis=0))))
    ref_check_wcdm = float(np.max(np.abs(np.mean(all_zc["joint_optB1_wcdm"], axis=0))))
    if max(ref_check_lcdm, ref_check_wcdm) >= 1e-12:
        raise RuntimeError(f"Zero-centering check failed: lcdm={ref_check_lcdm}, wcdm={ref_check_wcdm}")

    # Attach zero-centered mean shifts per chain
    for k, m in all_meta.items():
        mu = np.mean(all_zc[k], axis=0)
        if m["use_wcdm"]:
            m["delta_om_vs_joint_wcdm"] = round(float(mu[0]), 6)
            m["delta_s8_vs_joint_wcdm"] = round(float(mu[1]), 6)
            m["delta_w0_vs_joint_wcdm"] = round(float(mu[2]), 6)
        else:
            m["delta_om_vs_joint_hmcode"] = round(float(mu[0]), 6)
            m["delta_s8_vs_joint_hmcode"] = round(float(mu[1]), 6)

    # 1. Baryonic feedback comparisons (vs DMO AND vs HMcode fiducial)
    baryon_cmp = {
        "three2pt_optB1": {
            "dmo_vs_hmcode": compute_gratton_challinor_shift(all_zc["three2pt_optB1_dmo"], all_zc["three2pt_optB1_hmcode"], is_subset=False),
            "amod_vs_dmo": compute_gratton_challinor_shift(all_zc["three2pt_optB1_amod"], all_zc["three2pt_optB1_dmo"], is_subset=False),
            "hmcode_vs_dmo": compute_gratton_challinor_shift(all_zc["three2pt_optB1_hmcode"], all_zc["three2pt_optB1_dmo"], is_subset=False),
            "s19_vs_dmo": compute_gratton_challinor_shift(all_zc["three2pt_optB1_s19"], all_zc["three2pt_optB1_dmo"], is_subset=False),
            "amod_vs_hmcode": compute_gratton_challinor_shift(all_zc["three2pt_optB1_amod"], all_zc["three2pt_optB1_hmcode"], is_subset=False),
            "s19_vs_hmcode": compute_gratton_challinor_shift(all_zc["three2pt_optB1_s19"], all_zc["three2pt_optB1_hmcode"], is_subset=False),
        },
        "joint_optB1": {
            "dmo_vs_hmcode": compute_gratton_challinor_shift(all_zc["joint_optB1_dmo"], all_zc["joint_optB1_hmcode"], is_subset=False),
            "amod_vs_dmo": compute_gratton_challinor_shift(all_zc["joint_optB1_amod"], all_zc["joint_optB1_dmo"], is_subset=False),
            "hmcode_vs_dmo": compute_gratton_challinor_shift(all_zc["joint_optB1_hmcode"], all_zc["joint_optB1_dmo"], is_subset=False),
            "s19_vs_dmo": compute_gratton_challinor_shift(all_zc["joint_optB1_s19"], all_zc["joint_optB1_dmo"], is_subset=False),
            "amod_vs_hmcode": compute_gratton_challinor_shift(all_zc["joint_optB1_amod"], all_zc["joint_optB1_hmcode"], is_subset=False),
            "s19_vs_hmcode": compute_gratton_challinor_shift(all_zc["joint_optB1_s19"], all_zc["joint_optB1_hmcode"], is_subset=False),
        },
    }

    # 2. Scale-cut ladder comparisons (with Gratton-Challinor sigma_diff)
    scalecut_cmp = {
        "three2pt_optB1": {
            "cons_vs_fid": compute_gratton_challinor_shift(all_zc["three2pt_optB1_cons"], all_zc["three2pt_optB1_hmcode"], is_subset=True),
            "agg_vs_fid": compute_gratton_challinor_shift(all_zc["three2pt_optB1_agg"], all_zc["three2pt_optB1_hmcode"], is_subset=True),
            "cons_vs_agg": compute_gratton_challinor_shift(all_zc["three2pt_optB1_cons"], all_zc["three2pt_optB1_agg"], is_subset=True),
        },
        "joint_optB1": {
            "cons_vs_fid": compute_gratton_challinor_shift(all_zc["joint_optB1_cons"], all_zc["joint_optB1_hmcode"], is_subset=True),
            "agg_vs_fid": compute_gratton_challinor_shift(all_zc["joint_optB1_agg"], all_zc["joint_optB1_hmcode"], is_subset=True),
            "cons_vs_agg": compute_gratton_challinor_shift(all_zc["joint_optB1_cons"], all_zc["joint_optB1_agg"], is_subset=True),
        },
    }

    # 3. Spin-2 M_31 PSF marginalization closure (Wave 15 Conditional #2)
    m31_3x2 = compute_gratton_challinor_shift(all_zc["three2pt_optB1_m31"], all_zc["three2pt_optB1_hmcode"], is_subset=False)
    m31_jnt = compute_gratton_challinor_shift(all_zc["joint_optB1_m31"], all_zc["joint_optB1_hmcode"], is_subset=False)
    m31_gate_pass = (
        abs(m31_3x2["delta_s8_sigma_ref"]) < 0.05
        and abs(m31_3x2["delta_om_sigma_ref"]) < 0.05
        and m31_3x2["fom_retention_pct"] > 98.0
        and abs(m31_jnt["delta_s8_sigma_ref"]) < 0.05
        and abs(m31_jnt["delta_om_sigma_ref"]) < 0.05
        and m31_jnt["fom_retention_pct"] > 98.0
    )
    m31_closure = {
        "three2pt_optB1": m31_3x2,
        "joint_optB1": m31_jnt,
        "closes_wave15_conditional_2": bool(m31_gate_pass),
    }

    # 4. Blinded w0CDM extension comparison (3x2pt-only vs Joint LSx 3D + 3x2pt)
    m_w_3x2 = all_meta["three2pt_optB1_wcdm"]
    m_w_jnt = all_meta["joint_optB1_wcdm"]
    fom3_gain_pct = round((m_w_jnt["fom_3d"] / m_w_3x2["fom_3d"] - 1.0) * 100.0, 2)
    fom2_gain_pct = round((m_w_jnt["fom_2d"] / m_w_3x2["fom_2d"] - 1.0) * 100.0, 2)
    w0_err_red_pct = round((1.0 - m_w_jnt["sigma_w0"] / m_w_3x2["sigma_w0"]) * 100.0, 2)
    wcdm_summary = {
        "three2pt_optB1_wcdm": {
            "sigma_om": m_w_3x2["sigma_om"],
            "sigma_s8": m_w_3x2["sigma_s8"],
            "sigma_w0": m_w_3x2["sigma_w0"],
            "fom_2d": m_w_3x2["fom_2d"],
            "fom_3d": m_w_3x2["fom_3d"],
            "corr_xlens_w0": m_w_3x2["corr_xlens_w0"],
            "corr_om_w0": m_w_3x2["corr_om_w0"],
            "corr_s8_w0": m_w_3x2["corr_s8_w0"],
            "delta_om_vs_joint_wcdm": m_w_3x2["delta_om_vs_joint_wcdm"],
            "delta_s8_vs_joint_wcdm": m_w_3x2["delta_s8_vs_joint_wcdm"],
            "delta_w0_vs_joint_wcdm": m_w_3x2["delta_w0_vs_joint_wcdm"],
        },
        "joint_optB1_wcdm": {
            "sigma_om": m_w_jnt["sigma_om"],
            "sigma_s8": m_w_jnt["sigma_s8"],
            "sigma_w0": m_w_jnt["sigma_w0"],
            "fom_2d": m_w_jnt["fom_2d"],
            "fom_3d": m_w_jnt["fom_3d"],
            "corr_xlens_w0": m_w_jnt["corr_xlens_w0"],
            "corr_om_w0": m_w_jnt["corr_om_w0"],
            "corr_s8_w0": m_w_jnt["corr_s8_w0"],
            "delta_om_vs_joint_wcdm": m_w_jnt["delta_om_vs_joint_wcdm"],
            "delta_s8_vs_joint_wcdm": m_w_jnt["delta_s8_vs_joint_wcdm"],
            "delta_w0_vs_joint_wcdm": m_w_jnt["delta_w0_vs_joint_wcdm"],
        },
        "joint_vs_3x2pt_fom_3d_gain_pct": fom3_gain_pct,
        "joint_vs_3x2pt_fom_2d_gain_pct": fom2_gain_pct,
        "joint_vs_3x2pt_sigma_w0_reduction_pct": w0_err_red_pct,
        "s8_error_inflation_wcdm_vs_lcdm_3x2pt": round(m_w_3x2["sigma_s8"] / all_meta["three2pt_optB1_hmcode"]["sigma_s8"], 4),
        "s8_error_inflation_wcdm_vs_lcdm_joint": round(m_w_jnt["sigma_s8"] / all_meta["joint_optB1_hmcode"]["sigma_s8"], 4),
    }

    all_rhat_cosmo_ok = all(max(m["rhat_cosmo"]) < 1.01 for m in all_meta.values())
    all_nl_ok = all(m["nl_check_max_dchi2"] < 1e-11 for m in all_meta.values())
    max_rhat_cosmo = max(max(m["rhat_cosmo"]) for m in all_meta.values())
    max_nl_dchi2 = max(m["nl_check_max_dchi2"] for m in all_meta.values())

    out = sanitize_w16_blinded_dict(
        {
            "blind_id": stamp["BLIND_ID"],
            "blind_sha256": stamp["BLIND_SHA256"],
            "blind_mode": stamp["BLIND_MODE"],
            "unblinded": False,
            "reference_frames": {
                "lcdm": "joint_optB1_hmcode (strictly zero-centered: |mean| < 1e-12)",
                "wcdm": "joint_optB1_wcdm (strictly zero-centered in Om, S8, w0: |mean| < 1e-12)",
            },
            "ref_zero_center_abs_mean_lcdm": ref_check_lcdm,
            "ref_zero_center_abs_mean_wcdm": ref_check_wcdm,
            "n_chains": len(all_meta),
            "all_rhat_cosmo_lt_1p01": all_rhat_cosmo_ok,
            "max_rhat_cosmo": round(max_rhat_cosmo, 5),
            "all_nl_dchi2_lt_1e11": all_nl_ok,
            "max_nl_check_dchi2": max_nl_dchi2,
            "map_fisher_scan": d_map.get("map_fisher_scan", {}),
            "baryonic_feedback_comparison": baryon_cmp,
            "scalecut_ladder_comparison": scalecut_cmp,
            "m31_psf_marginalization_closure": m31_closure,
            "wcdm_extension_summary": wcdm_summary,
            "chains": all_meta,
        }
    )

    out_json = DATA_DIR / "wave16_baryon_scalecut_m31_wcdm_summary.json"
    out_npz = CHAIN_DIR / "wave16_baryon_scalecut_m31_wcdm_chains_zero_centered.npz"
    out_json.write_text(json.dumps(out, indent=2))
    np.savez_compressed(out_npz, **all_zc)

    # Clean up temporary stage files
    for p in st_files.values():
        if p.exists():
            p.unlink()

    log(
        f"Merged {len(all_meta)} chains -> {out_json} | all_rhat_cosmo_lt_1p01={all_rhat_cosmo_ok} "
        f"(max={max_rhat_cosmo:.5f}) | all_nl_dchi2_lt_1e11={all_nl_ok} (max={max_nl_dchi2:.2e}) | "
        f"M31 closes Cond #2={m31_gate_pass} | wCDM 3D FoM gain={fom3_gain_pct:+.1f}%",
        t0,
    )


if __name__ == "__main__":
    main()
