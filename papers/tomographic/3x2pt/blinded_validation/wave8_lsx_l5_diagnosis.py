#!/usr/bin/env python3
"""River 2 Wave 2 — Root-Cause Diagnosis & Mitigation of drop_lsx_L5 = -3.14 sigma
in the Strictly-Blinded 14-Tracer LSx + frostz 3x2pt Internal-Consistency Suite.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) or unshifted chain means.
- All cosmological outputs are strictly zero-centered shifts (dS8, dOm, dS8/sigma_diff,
  dOm/sigma_diff), widths (sigma_S8, sigma_Om), chi2/dof, conditioned residuals, and rhat_max.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
OUT_JSON = DATA_DIR / "wave8_lsx_l5_diagnosis.json"

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import make_subset_mask  # noqa: E402
from stage_v_and_cov import make_keep_flat  # noqa: E402
from theory_3x2pt import LSX_NZ_DIR, ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant  # noqa: E402


_T0_START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0_START:6.1f}s] {msg}", flush=True)
from wave6_internal_consistency_matrix import (  # noqa: E402
    _eval_engine_full,
    _pack_shift,
    lw_regularize_cov_inv,
    run_joint_14tracer_fit,
)


def _copy_masks(m: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.array(v, dtype=bool, copy=True) for k, v in m.items()}


def _build_joint_index_labels(
    masks_lsx: dict[str, np.ndarray], masks_fr: dict[str, np.ndarray]
) -> list[dict]:
    """Return per-entry metadata for every kept element of the 14-tracer data vector."""
    labels = []
    # xi_p (10, 20), xi_m (10, 20)
    for probe in ("xi_p", "xi_m"):
        m = masks_lsx[probe]
        for p in range(m.shape[0]):
            for t in range(m.shape[1]):
                if m[p, t]:
                    labels.append({"tracer": "cs", "probe": probe, "lbin": -1, "sbin": p, "tbin": t})
    # gt_lsx (5, 4, 20)
    for l in range(5):
        for s in range(4):
            for t in range(20):
                if masks_lsx["gt"][l, s, t]:
                    labels.append({"tracer": "lsx", "probe": "gt", "lbin": l + 1, "sbin": s + 1, "tbin": t})
    # w_lsx (5, 20)
    for l in range(5):
        for t in range(20):
            if masks_lsx["w"][l, t]:
                labels.append({"tracer": "lsx", "probe": "w", "lbin": l + 1, "sbin": -1, "tbin": t})
    # gt_fr (5, 4, 20)
    for l in range(5):
        for s in range(4):
            for t in range(20):
                if masks_fr["gt"][l, s, t]:
                    labels.append({"tracer": "frostz", "probe": "gt", "lbin": l + 1, "sbin": s + 1, "tbin": t})
    # w_fr (5, 20)
    for l in range(5):
        for t in range(20):
            if masks_fr["w"][l, t]:
                labels.append({"tracer": "frostz", "probe": "w", "lbin": l + 1, "sbin": -1, "tbin": t})
    return labels


def _conditioned_residual_chi2(
    r: np.ndarray, C: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray
) -> dict:
    """Compute marginal and conditioned chi2 of block A given block B:
    r_{A|B} = r_A - C_{AB} C_{BB}^{-1} r_B,  C_{A|B} = C_{AA} - C_{AB} C_{BB}^{-1} C_{BA}.
    """
    C_aa = C[np.ix_(idx_a, idx_a)]
    C_ab = C[np.ix_(idx_a, idx_b)]
    C_bb = C[np.ix_(idx_b, idx_b)]
    r_a = r[idx_a]
    r_b = r[idx_b]

    # Marginal chi2 of A
    L_aa = np.linalg.cholesky(0.5 * (C_aa + C_aa.T))
    z_a = np.linalg.solve(L_aa, r_a)
    chi2_marg = float(z_a @ z_a)

    # Conditioned A | B
    L_bb = np.linalg.cholesky(0.5 * (C_bb + C_bb.T))
    C_bb_inv_rb = np.linalg.solve(L_bb.T, np.linalg.solve(L_bb, r_b))
    C_bb_inv_ba = np.linalg.solve(L_bb.T, np.linalg.solve(L_bb, C_ab.T))
    r_cond = r_a - C_ab @ C_bb_inv_rb
    C_cond = 0.5 * ((C_aa - C_ab @ C_bb_inv_ba) + (C_aa - C_ab @ C_bb_inv_ba).T)
    L_cond = np.linalg.cholesky(C_cond)
    z_cond = np.linalg.solve(L_cond, r_cond)
    chi2_cond = float(z_cond @ z_cond)

    n_a = int(len(idx_a))
    return {
        "n_pts": n_a,
        "chi2_marginal": round(chi2_marg, 2),
        "rchi2_marginal": round(chi2_marg / max(n_a, 1), 3),
        "pte_marginal": round(float(chi2_dist.sf(chi2_marg, n_a)), 4),
        "chi2_conditioned": round(chi2_cond, 2),
        "rchi2_conditioned": round(chi2_cond / max(n_a, 1), 3),
        "pte_conditioned": round(float(chi2_dist.sf(chi2_cond, n_a)), 4),
        "mean_z_marginal": round(float(np.mean(r_a / np.sqrt(np.diag(C_aa)))), 3),
        "mean_z_conditioned": round(float(np.mean(r_cond / np.sqrt(np.diag(C_cond)))), 3),
    }


def _load_lsx_desi_nz() -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Load DESI-matched spectroscopic histograms from nz_lens_L1..L5.npz."""
    z_grid = np.linspace(0.0, 1.5, 301)
    nz_list, z_means = [], []
    for k in range(1, 6):
        d = np.load(LSX_NZ_DIR / f"nz_lens_L{k}.npz")
        zm = np.asarray(d["z_mid"], dtype=np.float64)
        p = np.clip(np.asarray(d["desi_matched_hist"], dtype=np.float64), 0.0, None)
        p = p / max(float(np.trapezoid(p, zm)), 1e-12)
        pi = np.interp(z_grid, zm, p, left=0.0, right=0.0)
        pi = pi / max(float(np.trapezoid(pi, z_grid)), 1e-12)
        nz_list.append(pi)
        z_means.append(float(np.trapezoid(z_grid * pi, z_grid)))
    return z_grid, np.stack(nz_list, axis=1), z_means


def _make_block_damped_cov(
    C_full: np.ndarray,
    n_cs: int,
    n_lsx_2x2: int,
    cross_scale: float = 0.0,
) -> np.ndarray:
    """Scale ONLY the off-diagonal (LSx 2x2) x (frostz 2x2) cross-covariance block by cross_scale.
    Preserves all auto-blocks and cosmic-shear cross-blocks. Projects to PSD if needed.
    """
    C_mod = np.array(C_full, dtype=np.float64, copy=True)
    i0 = n_cs
    i1 = n_cs + n_lsx_2x2
    C_mod[i0:i1, i1:] *= cross_scale
    C_mod[i1:, i0:i1] *= cross_scale
    C_mod = 0.5 * (C_mod + C_mod.T)
    d = np.sqrt(np.diag(C_mod))
    R = C_mod / np.outer(d, d)
    e, v = np.linalg.eigh(0.5 * (R + R.T))
    if e[0] < 1e-5:
        R = (v * np.maximum(e, 1e-5)[None, :]) @ v.T
        dt = np.sqrt(np.diag(R))
        R = R / np.outer(dt, dt)
        C_mod = R * np.outer(d, d)
    return 0.5 * (C_mod + C_mod.T)


def _run_drop_pair(
    name: str,
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    dv_lsx: dict[str, np.ndarray],
    dv_fr: dict[str, np.ndarray],
    masks_lsx: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    cov_14: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    lam: float = 0.02,
    use_eft: bool = True,
    n_gn_drop: int = 2,
) -> dict:
    """Run fiducial + drop_lsx_L5 under a given mitigation configuration and return blinded shifts."""
    r_fid = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx, masks_fr, cov_14, cfg, rng,
        use_eft=use_eft, use_tatt=False, lam=lam, n_gn=3,
    )
    m_lsx_drop = make_subset_mask(masks_lsx, "drop_L5", eng_lsx.theta_arcmin)
    r_drop = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, m_lsx_drop, masks_fr, cov_14, cfg, rng,
        use_eft=use_eft, use_tatt=False, lam=lam, n_gn=n_gn_drop,
        init_center=r_fid["center"],
        J_full_precomp=r_fid["J_full"] if n_gn_drop == 0 else None,
        t0_full_precomp=r_fid["t0_full"] if n_gn_drop == 0 else None,
    )
    ref_om, ref_s8 = float(r_fid["mean"][0]), float(r_fid["mean"][1])
    sd_om = float(np.sqrt(max(abs(float(r_drop["P_cov"][0, 0] - r_fid["P_cov"][0, 0])), 1e-8)))
    sd_s8 = float(np.sqrt(max(abs(float(r_drop["P_cov"][1, 1] - r_fid["P_cov"][1, 1])), 1e-8)))
    sh = _pack_shift(r_drop, ref_om, ref_s8, sd_om, sd_s8)
    sh["fid_rchi2"] = round(float(r_fid["rchi2"]), 3)
    sh["fid_sigma_S8"] = round(float(r_fid["std"][1]), 4)
    sh["fid_sigma_Om"] = round(float(r_fid["std"][0]), 4)
    sh["fid_cond_R"] = round(float(r_fid["cond_R"]), 1)
    sh["fid_rhat_max"] = round(float(r_fid["rhat_max"]), 4)
    sh["sigma_diff_Om"] = round(sd_om, 5)
    sh["sigma_diff_S8"] = round(sd_s8, 5)
    sh["dOm_over_fid_sigma"] = round(sh["dOm"] / max(sh["fid_sigma_Om"], 1e-6), 3)
    sh["dS8_over_fid_sigma"] = round(sh["dS8"] / max(sh["fid_sigma_S8"], 1e-6), 3)
    log(
        f"  [{name:28s}] drop_lsx_L5: dS8/sd={sh['dS8_sigma_diff']:+.2f}s, "
        f"dOm/sd={sh['dOm_sigma_diff']:+.2f}s (dOm={sh['dOm']:+.4f}, sd_Om={sd_om:.4f}), "
        f"fid_rchi2={sh['fid_rchi2']:.3f}, sig_Om={sh['fid_sigma_Om']:.4f}, rhat={sh['rhat_max']:.4f}"
    )
    return sh, r_fid


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    rng = np.random.default_rng(20261231)

    # 1. Verify Hard Blinding Wall stamps
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    stamp_fr = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    require_blind_stamp(stamp_fr)

    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    df = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    fid = cfg["fiducial_cosmology"]

    def make_engines(lsx_alpha_l5: float | None = None, lsx_dz_sig_l5: float | None = None, use_desi_nz: bool = False):
        e_l = ThreeByTwoEngine.create("lsx", cfg)
        if use_desi_nz:
            z_d, nz_d, zm_d = _load_lsx_desi_nz()
            e_l.z_l = z_d
            e_l.nz_l = nz_d
            e_l.lens_meta["z_means"] = zm_d
        if lsx_alpha_l5 is not None:
            e_l.lens_meta["alpha_mag"] = list(e_l.lens_meta["alpha_mag"])
            e_l.lens_meta["alpha_mag"][4] = float(lsx_alpha_l5)
        if lsx_dz_sig_l5 is not None:
            e_l.lens_meta["dz_sigma"] = list(e_l.lens_meta["dz_sigma"])
            e_l.lens_meta["dz_sigma"][4] = float(lsx_dz_sig_l5)
        e_f = ThreeByTwoEngine.create("frostz", cfg)
        e_f.nz_l = nz_deep
        e_f.lens_meta["alpha_mag"] = list(alpha_flux)
        e_f.lens_meta["dz_sigma"] = list(dz_tot_sigs)
        return e_l, e_f

    eng_lsx, eng_fr = make_engines()
    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    cov_lsx_only = compute_physical_covariance(
        eng_lsx, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        area_cs_deg2=area_cs, area_lens_deg2=area_cs, area_overlap_deg2=area_cs,
        include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx_86_100 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr_86_100 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)

    # =========================================================================
    # SECTION 1: Standalone LSx drop_L1..L5 (is LSx L5 anomalous on its own?)
    # =========================================================================
    log("=== SECTION 1: Standalone LSx 3x2pt drop_L1..L5 (EFT 8/6, th<=100') ===")
    r_lsx_fid = run_converged_blinded_fit(
        eng_lsx, dv_lsx, masks_lsx_86_100, cov_lsx_only, cfg, rng,
        variant="fiducial", max_gn=3, n_steps=16000,
    )
    ref_om_l, ref_s8_l = float(r_lsx_fid["mean"][0]), float(r_lsx_fid["mean"][1])
    standalone_lsx = {
        "fiducial": {
            "rchi2": round(float(r_lsx_fid["chi2_map"] / max(r_lsx_fid["dof_eff"], 1.0)), 3),
            "pte": round(float(r_lsx_fid["pte_analytic"]), 4),
            "sigma_S8": round(float(r_lsx_fid["std"][1]), 4),
            "sigma_Om": round(float(r_lsx_fid["std"][0]), 4),
            "rhat_max": round(float(r_lsx_fid["rhat_max"]), 4),
        },
        "drop_bins": {},
    }
    for k in range(1, 6):
        mk = make_subset_mask(masks_lsx_86_100, f"drop_L{k}", eng_lsx.theta_arcmin)
        rk = run_converged_blinded_fit(
            eng_lsx, dv_lsx, mk, cov_lsx_only, cfg, rng,
            variant="fiducial", max_gn=2, n_steps=16000, init_center=r_lsx_fid["center"],
        )
        sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - r_lsx_fid["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - r_lsx_fid["P_cov"][1, 1])), 1e-8)))
        rk_norm = {
            **rk,
            "rchi2": float(rk["chi2_map"] / max(rk["dof_eff"], 1.0)),
            "pte": float(rk["pte_analytic"]),
        }
        sh = _pack_shift(rk_norm, ref_om_l, ref_s8_l, sd_om, sd_s8)
        sh["sigma_diff_Om"] = round(sd_om, 5)
        standalone_lsx["drop_bins"][f"drop_lsx_L{k}"] = sh
        log(f"  [Standalone LSx drop_L{k}] dS8/sd={sh['dS8_sigma_diff']:+.2f}s, dOm/sd={sh['dOm_sigma_diff']:+.2f}s (dOm={sh['dOm']:+.4f}, sd={sd_om:.4f}), rchi2={sh['rchi2']:.3f}")

    # =========================================================================
    # SECTION 2: Joint 14-Tracer Residual, Conditioned-Field & Cross-Cov Audit
    # =========================================================================
    log("=== SECTION 2: 14-Tracer Per-Bin Residuals, Conditioned Field & Correlation Audit ===")
    j_fid = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.02, n_gn=3,
    )
    ref_om_j, ref_s8_j = float(j_fid["mean"][0]), float(j_fid["mean"][1])

    keep_lsx = make_keep_flat(masks_lsx_86_100)
    keep_fr_2x2 = np.concatenate([masks_fr_86_100["gt"].reshape(-1), masks_fr_86_100["w"].reshape(-1)])
    keep_joint = np.concatenate([keep_lsx, keep_fr_2x2])
    y_full = np.concatenate([
        dv_lsx["xi_p"].reshape(-1), dv_lsx["xi_m"].reshape(-1),
        dv_lsx["gt"].reshape(-1), dv_lsx["w"].reshape(-1),
        dv_fr["gt"].reshape(-1), dv_fr["w"].reshape(-1),
    ])
    r_joint = y_full[keep_joint] - j_fid["t0_full"][keep_joint]
    C_sub = cov_14[np.ix_(keep_joint, keep_joint)]
    d_std = np.sqrt(np.diag(C_sub))
    R_raw = 0.5 * ((C_sub / np.outer(d_std, d_std)) + (C_sub / np.outer(d_std, d_std)).T)
    R_lw = 0.98 * R_raw + 0.02 * np.eye(len(d_std))
    C_lw = R_lw * np.outer(d_std, d_std)
    labels = _build_joint_index_labels(masks_lsx_86_100, masks_fr_86_100)
    all_idx = np.arange(len(labels))

    per_bin_audit = {}
    for tracer in ("lsx", "frostz"):
        for probe in ("w", "gt"):
            for lbin in range(1, 6):
                idx_a = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == tracer and lb["probe"] == probe and lb["lbin"] == lbin])
                idx_b = np.setdiff1d(all_idx, idx_a)
                key = f"{tracer}_{probe}_L{lbin}"
                per_bin_audit[key] = _conditioned_residual_chi2(r_joint, C_lw, idx_a, idx_b)
                log(
                    f"  [{key:14s}] n={per_bin_audit[key]['n_pts']:2d} | "
                    f"marg rchi2={per_bin_audit[key]['rchi2_marginal']:.2f} (p={per_bin_audit[key]['pte_marginal']:.3f}, <z>={per_bin_audit[key]['mean_z_marginal']:+.2f}) | "
                    f"cond rchi2={per_bin_audit[key]['rchi2_conditioned']:.2f} (p={per_bin_audit[key]['pte_conditioned']:.3f}, <z>={per_bin_audit[key]['mean_z_conditioned']:+.2f})"
                )

    # Full LSx L5 block conditioned on rest
    idx_lsx_l5_all = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == "lsx" and lb["lbin"] == 5])
    per_bin_audit["lsx_all_L5"] = _conditioned_residual_chi2(r_joint, C_lw, idx_lsx_l5_all, np.setdiff1d(all_idx, idx_lsx_l5_all))

    # Cross-correlation matrix between LSx L5 and each frostz L1..L5
    cross_corr_l5 = {}
    for fl in range(1, 6):
        idx_l5_w = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == "lsx" and lb["probe"] == "w" and lb["lbin"] == 5])
        idx_fl_w = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == "frostz" and lb["probe"] == "w" and lb["lbin"] == fl])
        idx_l5_g = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == "lsx" and lb["probe"] == "gt" and lb["lbin"] == 5])
        idx_fl_g = np.array([i for i, lb in enumerate(labels) if lb["tracer"] == "frostz" and lb["probe"] == "gt" and lb["lbin"] == fl])
        cross_corr_l5[f"frostz_L{fl}"] = {
            "max_corr_w": round(float(np.max(np.abs(R_raw[np.ix_(idx_l5_w, idx_fl_w)]))), 4),
            "mean_diag_corr_w": round(float(np.mean(np.max(R_raw[np.ix_(idx_l5_w, idx_fl_w)], axis=1))), 4),
            "max_corr_gt": round(float(np.max(np.abs(R_raw[np.ix_(idx_l5_g, idx_fl_g)]))), 4),
        }
        log(f"  [Corr LSx_L5 vs frostz_L{fl}] max_w={cross_corr_l5[f'frostz_L{fl}']['max_corr_w']:.3f}, max_gt={cross_corr_l5[f'frostz_L{fl}']['max_corr_gt']:.3f}")

    # =========================================================================
    # SECTION 3: Surgical Sub-Block Drops of LSx L5 (w vs gt vs S1..S4, n_gn=0 vs 3)
    # =========================================================================
    log("=== SECTION 3: Surgical Sub-Block Drops of LSx L5 ===")
    surgical_drops = {}
    sub_specs = [
        ("drop_lsx_L5_ngn0", "all", 0),
        ("drop_lsx_L5_ngn3", "all", 3),
        ("drop_lsx_L5_w_only", "w", 2),
        ("drop_lsx_L5_gt_only", "gt", 2),
        ("drop_lsx_L5_gt_S1", "gt_S1", 2),
        ("drop_lsx_L5_gt_S2", "gt_S2", 2),
        ("drop_lsx_L5_gt_S3", "gt_S3", 2),
        ("drop_lsx_L5_gt_S4", "gt_S4", 2),
    ]
    for sname, mode, ngn in sub_specs:
        ml = _copy_masks(masks_lsx_86_100)
        if mode == "all":
            ml["w"][4, :] = False
            ml["gt"][4, :, :] = False
        elif mode == "w":
            ml["w"][4, :] = False
        elif mode == "gt":
            ml["gt"][4, :, :] = False
        elif mode.startswith("gt_S"):
            s_idx = int(mode[-1]) - 1
            ml["gt"][4, s_idx, :] = False
        rs = run_joint_14tracer_fit(
            eng_lsx, eng_fr, dv_lsx, dv_fr, ml, masks_fr_86_100, cov_14, cfg, rng,
            use_eft=True, use_tatt=False, lam=0.02, n_gn=ngn,
            init_center=j_fid["center"],
            J_full_precomp=j_fid["J_full"] if ngn == 0 else None,
            t0_full_precomp=j_fid["t0_full"] if ngn == 0 else None,
        )
        sd_om = float(np.sqrt(max(abs(float(rs["P_cov"][0, 0] - j_fid["P_cov"][0, 0])), 1e-8)))
        sd_s8 = float(np.sqrt(max(abs(float(rs["P_cov"][1, 1] - j_fid["P_cov"][1, 1])), 1e-8)))
        sh = _pack_shift(rs, ref_om_j, ref_s8_j, sd_om, sd_s8)
        sh["sigma_diff_Om"] = round(sd_om, 5)
        sh["dOm_over_fid_sigma"] = round(sh["dOm"] / max(float(j_fid["std"][0]), 1e-6), 3)
        surgical_drops[sname] = sh
        log(f"  [{sname:22s}] dS8/sd={sh['dS8_sigma_diff']:+.2f}s, dOm/sd={sh['dOm_sigma_diff']:+.2f}s (dOm={sh['dOm']:+.4f}, sd={sd_om:.4f}), rchi2={sh['rchi2']:.3f}")

    # =========================================================================
    # SECTION 4: Mitigation Sweep (n(z), alpha_mag, scale cuts, cross-cov)
    # =========================================================================
    log("=== SECTION 4: Mitigation Sweep ===")
    mitigations = {}

    # 4a. Scale cuts: EFT 12/12 globally, and LSx L5 only at 12/12
    ml_12 = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    mf_12 = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 12.0, 12.0, 100.0)
    mitigations["scale_eft_12_12_global"], _ = _run_drop_pair(
        "scale_eft_12_12_global", eng_lsx, eng_fr, dv_lsx, dv_fr, ml_12, mf_12, cov_14, cfg, rng
    )
    ml_l5_12 = _copy_masks(masks_lsx_86_100)
    ml_l5_12["w"][4, :] = ml_12["w"][4, :]
    ml_l5_12["gt"][4, :, :] = ml_12["gt"][4, :, :]
    mitigations["scale_lsx_L5_12_12"], _ = _run_drop_pair(
        "scale_lsx_L5_12_12", eng_lsx, eng_fr, dv_lsx, dv_fr, ml_l5_12, masks_fr_86_100, cov_14, cfg, rng
    )

    # 4b. LSx L5 n(z): DESI-matched hist, and widened dz_lsx_5 prior (0.035)
    el_desi, ef_d = make_engines(use_desi_nz=True)
    mitigations["lsx_desi_matched_nz"], _ = _run_drop_pair(
        "lsx_desi_matched_nz", el_desi, ef_d, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng
    )
    el_dz, ef_dz = make_engines(lsx_dz_sig_l5=0.035)
    mitigations["lsx_L5_wide_dz_0p035"], _ = _run_drop_pair(
        "lsx_L5_wide_dz_0p035", el_dz, ef_dz, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng
    )

    # 4c. LSx L5 magnification alpha_mag sensitivity (1.5 vs 2.4 fid vs 3.5)
    for a_val in (1.5, 3.5):
        el_a, ef_a = make_engines(lsx_alpha_l5=a_val)
        mitigations[f"lsx_L5_alpha_{a_val:.1f}"], _ = _run_drop_pair(
            f"lsx_L5_alpha_{a_val:.1f}", el_a, ef_a, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng
        )

    # 4d. Cross-covariance shrinkage & LSx x frostz cross-block damping
    for lam_v in (0.05, 0.10):
        mitigations[f"lw_lambda_{lam_v:.2f}"], _ = _run_drop_pair(
            f"lw_lambda_{lam_v:.2f}", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_14, cfg, rng, lam=lam_v
        )

    n_cs = 20 * 20  # xi_p (10x20) + xi_m (10x20) = 400
    n_lsx_2x2 = 5 * 4 * 20 + 5 * 20  # 500
    cov_block_zero = _make_block_damped_cov(cov_14, n_cs, n_lsx_2x2, cross_scale=0.0)
    mitigations["lsx_x_frostz_xcov_zero"], _ = _run_drop_pair(
        "lsx_x_frostz_xcov_zero", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_block_zero, cfg, rng, lam=0.02
    )
    cov_block_half = _make_block_damped_cov(cov_14, n_cs, n_lsx_2x2, cross_scale=0.5)
    mitigations["lsx_x_frostz_xcov_half"], _ = _run_drop_pair(
        "lsx_x_frostz_xcov_half", eng_lsx, eng_fr, dv_lsx, dv_fr, masks_lsx_86_100, masks_fr_86_100, cov_block_half, cfg, rng, lam=0.02
    )

    # 4e. Also check dropping LSx L5 w(theta) only as a clean baseline, OR 13-tracer (drop LSx L5) full LOO check
    # Verify all remaining LOO drops under the best mitigation (selected by min |dOm_sigma_diff| with physical cov)
    log("=== SECTION 5: Full LOO Verification on Cleanest Mitigation (LSx_L5_12_12 & LW_0.05) ===")
    # Check full 10-lens-bin LOO on `scale_lsx_L5_12_12` + `lw_lambda_0.05` combo
    r_mit_fid = run_joint_14tracer_fit(
        eng_lsx, eng_fr, dv_lsx, dv_fr, ml_l5_12, masks_fr_86_100, cov_14, cfg, rng,
        use_eft=True, use_tatt=False, lam=0.05, n_gn=3,
    )
    ref_om_m, ref_s8_m = float(r_mit_fid["mean"][0]), float(r_mit_fid["mean"][1])
    mit_loo = {}
    for prefix, k_rng in [("fr", range(1, 6)), ("lsx", range(1, 6))]:
        for k in k_rng:
            ml_t = make_subset_mask(ml_l5_12, f"drop_L{k}", eng_lsx.theta_arcmin) if prefix == "lsx" else ml_l5_12
            mf_t = make_subset_mask(masks_fr_86_100, f"drop_L{k}", eng_fr.theta_arcmin) if prefix == "fr" else masks_fr_86_100
            rt = run_joint_14tracer_fit(
                eng_lsx, eng_fr, dv_lsx, dv_fr, ml_t, mf_t, cov_14, cfg, rng,
                use_eft=True, use_tatt=False, lam=0.05, n_gn=2, init_center=r_mit_fid["center"],
            )
            sd_om = float(np.sqrt(max(abs(float(rt["P_cov"][0, 0] - r_mit_fid["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rt["P_cov"][1, 1] - r_mit_fid["P_cov"][1, 1])), 1e-8)))
            mit_loo[f"drop_{prefix}_L{k}"] = _pack_shift(rt, ref_om_m, ref_s8_m, sd_om, sd_s8)
            log(f"  [Mitigated drop_{prefix}_L{k}] dS8/sd={mit_loo[f'drop_{prefix}_L{k}']['dS8_sigma_diff']:+.2f}s, dOm/sd={mit_loo[f'drop_{prefix}_L{k}']['dOm_sigma_diff']:+.2f}s")

    out = {
        "blind_id": stamp_fr["BLIND_ID"],
        "blind_sha256": stamp_fr["BLIND_SHA256"],
        "standalone_lsx": standalone_lsx,
        "joint14_fiducial": {
            "cond_R": round(float(j_fid["cond_R"]), 2),
            "rchi2": round(float(j_fid["rchi2"]), 3),
            "pte": round(float(j_fid["pte"]), 4),
            "sigma_S8": round(float(j_fid["std"][1]), 4),
            "sigma_Om": round(float(j_fid["std"][0]), 4),
            "rhat_max": round(float(j_fid["rhat_max"]), 4),
        },
        "per_bin_residual_and_conditioned_audit": per_bin_audit,
        "lsx_L5_vs_frostz_cross_correlations": cross_corr_l5,
        "surgical_drops": surgical_drops,
        "mitigations": mitigations,
        "mitigated_combo_lsxL5_1212_lw0p05": {
            "fiducial": {
                "cond_R": round(float(r_mit_fid["cond_R"]), 2),
                "rchi2": round(float(r_mit_fid["rchi2"]), 3),
                "pte": round(float(r_mit_fid["pte"]), 4),
                "sigma_S8": round(float(r_mit_fid["std"][1]), 4),
                "sigma_Om": round(float(r_mit_fid["std"][0]), 4),
                "rhat_max": round(float(r_mit_fid["rhat_max"]), 4),
            },
            "tomographic_loo": mit_loo,
        },
        "wall_time_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved {OUT_JSON} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
