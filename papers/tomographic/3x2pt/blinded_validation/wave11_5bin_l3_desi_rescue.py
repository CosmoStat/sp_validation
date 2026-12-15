#!/usr/bin/env python3
"""River 2 Wave 4 (Part 1): DESI DR1 Clustering-z Rescue Test for 5-Bin frostz L3.

Tests whether anchoring 5-bin `depth_stratified_q70` L3 (and all 5 bins) to the
independent DESI DR1 `w_ur` clustering-z mean/width — or freeing L3's delta-z prior —
cures the +3.54-sigma Omega_m `drop_L3` pull found in River 2 Wave 3.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file before loading.
- Uses machine-precision `reblind_dv_atomic` whenever n(z) changes.
- NEVER prints, logs, or writes absolute (Omega_m, S_8, sigma_8) on real data.
- All cosmology shifts are strictly zero-centered relative to the Wave 10 5-bin
  SOM baseline (`baseline_w10_som`) or each variant's own fiducial fit.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_atomic, reblind_dv_atomic, require_blind_stamp  # noqa: E402
from stage_p_blinded_chains import build_param_spec, make_subset_mask  # noqa: E402
from stage_v_and_cov import build_fast_surrogate_and_fisher  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import compute_physical_covariance, run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402
from wave6_bstar_eval import fast_subset_fit  # noqa: E402
from wave8_measure_depth_invariant_frostz import _build_engine_for_variant, _eval_w_gt_chi2  # noqa: E402
from wave10_4bin_vs_5bin_closure import build_calibrated_engine, eval_pred_center  # noqa: E402


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def shift_and_stretch_nz(
    z_grid: np.ndarray,
    nz: np.ndarray,
    dz: float = 0.0,
    stretch: float = 1.0,
) -> np.ndarray:
    """Shift mean by `dz` and stretch width around the mean by `stretch`, preserving norm."""
    z = np.asarray(z_grid, dtype=np.float64)
    p = np.clip(np.asarray(nz, dtype=np.float64), 0.0, None)
    norm = float(np.trapezoid(p, z))
    if norm <= 1e-12:
        return p
    p = p / norm
    z_mean = float(np.trapezoid(z * p, z))
    s = max(float(stretch), 0.2)
    z_eval = (z - (z_mean + float(dz))) / s + z_mean
    p_new = np.interp(z_eval, z, p, left=0.0, right=0.0)
    p_new = np.clip(p_new, 0.0, None)
    norm_new = float(np.trapezoid(p_new, z))
    if norm_new > 1e-12:
        p_new /= norm_new
    return p_new


def fit_clustering_z_template_bounded(
    z_mids: np.ndarray,
    y_wz: np.ndarray,
    y_err: np.ndarray,
    z_tpl: np.ndarray,
    nz_tpl: np.ndarray,
    z_window: tuple[float, float],
    alpha_bound: float = 1.5,
) -> dict:
    """Fit clustering-z template with bounded unknown-sample bias evolution |alpha_u| <= alpha_bound."""
    z_tpl = np.asarray(z_tpl, dtype=np.float64)
    nz_tpl = np.clip(np.asarray(nz_tpl, dtype=np.float64), 0.0, None)
    nz_tpl = nz_tpl / max(float(np.trapezoid(nz_tpl, z_tpl)), 1e-12)
    z_mean_tpl = float(np.trapezoid(z_tpl * nz_tpl, z_tpl))

    m = (
        np.isfinite(y_wz)
        & np.isfinite(y_err)
        & (y_err > 0)
        & (z_mids >= z_window[0])
        & (z_mids <= z_window[1])
    )
    z_f, y_f, e_f = z_mids[m], y_wz[m], y_err[m]
    if z_f.size < 5:
        return {"dz_wz": 0.0, "dz_wz_err": 0.05, "stretch_wz": 1.0, "stretch_wz_err": 0.1, "alpha_u": 0.0}

    def _model(z_arr: np.ndarray, amp: float, dz: float, stretch: float, alpha_u: float) -> np.ndarray:
        z_eval = (z_arr - (z_mean_tpl + dz)) / max(stretch, 0.3) + z_mean_tpl
        p = np.interp(z_eval, z_tpl, nz_tpl, left=0.0, right=0.0)
        return amp * p * ((1.0 + z_arr) / (1.0 + z_mean_tpl)) ** alpha_u

    res = least_squares(
        lambda th: (_model(z_f, th[0], th[1], th[2], th[3]) - y_f) / e_f,
        x0=[max(float(np.nanmax(y_f)) / max(float(np.max(nz_tpl)), 1e-3), 1e-4), 0.0, 1.0, 0.5],
        bounds=([0.0, -0.08, 0.55, -alpha_bound], [np.inf, 0.08, 1.50, alpha_bound]),
    )
    J = res.jac
    try:
        cov = np.linalg.inv(J.T @ J + 1e-12 * np.eye(4))
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    except np.linalg.LinAlgError:
        se = np.array([0.01, 0.02, 0.05, 1.0])

    chi2 = float(np.sum(res.fun ** 2))
    dof = max(int(z_f.size - 4), 1)
    return {
        "n_slices": int(z_f.size),
        "dz_wz": round(float(res.x[1]), 5),
        "dz_wz_err": round(float(se[1]), 5),
        "stretch_wz": round(float(res.x[2]), 4),
        "stretch_wz_err": round(float(se[2]), 4),
        "alpha_u": round(float(res.x[3]), 3),
        "chi2": round(chi2, 2),
        "dof": dof,
    }


def clone_engine_with_custom_nz(
    eng_base: ThreeByTwoEngine,
    nz_list: list[np.ndarray],
    dz_sigma: list[float],
) -> ThreeByTwoEngine:
    """Clone a calibrated ThreeByTwoEngine with modified n(z) curves and dz_sigma priors."""
    eng = ThreeByTwoEngine.create("frostz", eng_base.cfg)
    z_grid = np.asarray(eng_base.z_l, dtype=np.float64)
    z_means = [float(np.trapezoid(z_grid * p, z_grid)) for p in nz_list]
    eng.z_l = z_grid
    eng.nz_l = np.stack(nz_list, axis=1)
    eng.lens_meta = dict(eng_base.lens_meta)
    eng.lens_meta["z_means"] = z_means
    eng.lens_meta["dz_sigma"] = [float(s) for s in dz_sigma]
    eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]
    return eng


def run_mock_reblind_check(
    eng_old: ThreeByTwoEngine,
    eng_new: ThreeByTwoEngine,
    masks_old: dict[str, np.ndarray],
    masks_new: dict[str, np.ndarray],
    cfg: dict,
) -> dict:
    """Verify exact machine-precision invariance of `reblind_dv_atomic` for DESI-anchored n(z)."""
    fid = cfg["fiducial_cosmology"]
    b1_true = np.asarray(eng_new.lens_meta["b1_fid"], dtype=np.float64)
    dv_truth = eng_new.predict_real_space(omega_m=fid["omega_m"], S_8=fid["S_8"], b1=b1_true)
    dv_truth = {k: np.asarray(v, dtype=np.float64) for k, v in dv_truth.items()}
    throwaway = (0.33, 0.78)
    dv_b_old, _ = apply_blind_atomic(dv_truth, eng_old, masks_old, throwaway_point=throwaway)
    dv_b_rebl, _ = reblind_dv_atomic(dv_b_old, eng_old, masks_old, eng_new, masks_new, throwaway_point=throwaway)
    dv_b_new, _ = apply_blind_atomic(dv_truth, eng_new, masks_new, throwaway_point=throwaway)
    max_diff = float(max(np.max(np.abs(dv_b_rebl[k] - dv_b_new[k])) for k in ("xi_p", "xi_m", "gt", "w")))
    return {
        "throwaway_point": list(throwaway),
        "reblind_max_abs_diff": max_diff,
        "reblind_exact_pass": bool(max_diff < 1e-12),
    }


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    rng = np.random.default_rng(20261251)

    som_nz = json.loads((DATA_DIR / "wave10_frostz_som_nz.json").read_text())
    alpha_w10 = json.loads((DATA_DIR / "wave10_frostz_alpha_mag.json").read_text())
    desi_wz = json.loads((DATA_DIR / "wave10_desi_clustering_z.json").read_text())
    w10_close = json.loads((DATA_DIR / "wave10_4bin_vs_5bin_closure.json").read_text())
    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    w8_nz_cal = json.loads((DATA_DIR / "wave8_frostz_selection_nz.json").read_text())
    old_alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())

    area_eff = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    arcmin2_eff = area_eff * 3600.0
    scheme = "depth_stratified_q70"
    n_b = 5
    nbar_5b = [float(b["n_real_lenses"]) / arcmin2_eff for b in som_nz[scheme]["bins"]]
    alpha_new_5b = [float(b["alpha_mag_flux"]) for b in alpha_w10[scheme]["full_dk0p01"]["bins"]]
    alpha_old_5b = [float(b["alpha_mag_flux"]) for b in old_alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]

    # Enforce HARD BLINDING WALL on Wave 8 5-bin blinded data vector
    stem = f"unions_3x2pt_frostz_w8_{scheme}_blinded"
    st = json.loads((DATA_DIR / f"{stem}.stamp.json").read_text())
    require_blind_stamp(st)
    d_np = np.load(DATA_DIR / f"{stem}.npz")
    dv_w8_raw = {k: np.asarray(d_np[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    theta_meas = np.asarray(d_np["theta_arcmin"], dtype=np.float64)

    eng_w8_orig = _build_engine_for_variant(scheme, w8_nz_cal, nbar_5b, cfg, alpha_old_5b)
    masks_w8_eft = build_scale_cut_mask(eng_w8_orig.theta_arcmin, eng_w8_orig.lens_meta["z_means"], cfg, "eft_1loop")
    eng_som = build_calibrated_engine(scheme, som_nz, alpha_new_5b, nbar_5b, cfg, nz_key="nz_som_deep")

    z_grid = np.asarray(eng_som.z_l, dtype=np.float64)
    nz_som_list = [np.asarray(eng_som.nz_l[:, k], dtype=np.float64) for k in range(n_b)]
    dz_som_sigs = list(eng_som.lens_meta["dz_sigma"])

    # Fit DESI DR1 w_ur with bounded |alpha_u| <= 1.5 for all 5 bins
    z_mids = np.asarray(desi_wz["z_mids"], dtype=np.float64)
    desi_bounded = []
    desi_unbounded = []
    desi_direct = []
    for k in range(n_b):
        b_rec = desi_wz["schemes"][scheme][k]
        edges = b_rec["z_edges"]
        z_win = (max(0.11, float(edges[0]) - 0.18), min(1.04, float(edges[1]) + 0.18))
        y15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_wz_1_5"]], dtype=np.float64)
        e15 = np.array([np.nan if x is None else float(x) for x in b_rec["y_err_1_5"]], dtype=np.float64)
        fb = fit_clustering_z_template_bounded(z_mids, y15, e15, z_grid, nz_som_list[k], z_win, alpha_bound=1.5)
        fu = w10_close["desi_clustering_z_refit"][scheme][k]["vs_nz_som_deep_1_5"]
        dz_dir = float(fu["z_mean_wz_direct"] - fu["z_mean_template"])
        st_dir = float(fu["z_std_wz_direct"] / max(float(fu["z_std_template"]), 1e-4))
        desi_bounded.append(fb)
        desi_unbounded.append(fu)
        desi_direct.append({
            "bin": k + 1,
            "dz_direct": round(dz_dir, 5),
            "dz_direct_err": round(float(fu["z_mean_wz_direct_err"]), 5),
            "stretch_direct": round(st_dir, 4),
        })
        log(
            f"DESI B{k+1} {edges}: bounded(|a|<=1.5) dz={fb['dz_wz']:+.4f}+/-{fb['dz_wz_err']:.4f} st={fb['stretch_wz']:.3f} a={fb['alpha_u']:+.2f} | "
            f"unbounded dz={fu['dz_wz']:+.4f} st={fu['stretch_wz']:.3f} | direct dz={dz_dir:+.4f} st={st_dir:.3f}",
            t0,
        )

    # Build the 6 test engines
    # 1. Baseline Wave 10 SOM
    eng_variants: dict[str, tuple[ThreeByTwoEngine, str]] = {
        "baseline_w10_som": (eng_som, "Wave 10 calibrated 5-bin nz_som_deep + exact alpha_mag"),
    }

    # 2. Anchor L3 only using DESI template (dz=-0.0170, stretch=1.0989), DESI+sys sigma_dz
    nz_l3_tpl = list(nz_som_list)
    dz_l3_tpl = list(dz_som_sigs)
    nz_l3_tpl[2] = shift_and_stretch_nz(z_grid, nz_som_list[2], dz=float(desi_unbounded[2]["dz_wz"]), stretch=float(desi_unbounded[2]["stretch_wz"]))
    dz_l3_tpl[2] = float(np.hypot(float(desi_unbounded[2]["dz_wz_err"]), 0.005))
    eng_variants["anchor_L3_desi_template"] = (
        clone_engine_with_custom_nz(eng_som, nz_l3_tpl, dz_l3_tpl),
        "Anchor L3 only to DESI w_ur template (dz=-0.0170, stretch=1.099, sigma_dz=0.0051)",
    )

    # 3. Anchor L3 only using DESI direct mean & width
    nz_l3_dir = list(nz_som_list)
    dz_l3_dir = list(dz_som_sigs)
    nz_l3_dir[2] = shift_and_stretch_nz(z_grid, nz_som_list[2], dz=desi_direct[2]["dz_direct"], stretch=desi_direct[2]["stretch_direct"])
    dz_l3_dir[2] = float(np.hypot(desi_direct[2]["dz_direct_err"], 0.005))
    eng_variants["anchor_L3_desi_direct"] = (
        clone_engine_with_custom_nz(eng_som, nz_l3_dir, dz_l3_dir),
        "Anchor L3 only to DESI w_ur direct mean & std (dz=-0.0208, stretch=0.806)",
    )

    # 4. Anchor ALL 5 bins using DESI template (bounded |alpha_u| <= 1.5)
    nz_all_tpl = [
        shift_and_stretch_nz(z_grid, nz_som_list[k], dz=desi_bounded[k]["dz_wz"], stretch=desi_bounded[k]["stretch_wz"])
        for k in range(n_b)
    ]
    dz_all_tpl = [float(np.hypot(desi_bounded[k]["dz_wz_err"], 0.005)) for k in range(n_b)]
    eng_variants["anchor_all5_desi_template"] = (
        clone_engine_with_custom_nz(eng_som, nz_all_tpl, dz_all_tpl),
        "Anchor all 5 bins to DESI w_ur template (|alpha_u|<=1.5) with DESI+sys sigma_dz",
    )

    # 5. Anchor ALL 5 bins using DESI direct mean shift (keeping SOM shape & sigma_dz)
    nz_all_dir = [
        shift_and_stretch_nz(z_grid, nz_som_list[k], dz=desi_direct[k]["dz_direct"], stretch=1.0)
        for k in range(n_b)
    ]
    eng_variants["anchor_all5_desi_direct"] = (
        clone_engine_with_custom_nz(eng_som, nz_all_dir, dz_som_sigs),
        "Anchor all 5 bins to DESI w_ur direct mean shift, keeping SOM width & sigma_dz",
    )

    # 6. Free L3 dz prior (sigma_dz = 0.05) diagnostic: can ANY L3 redshift shift cure drop_L3?
    dz_free_l3 = list(dz_som_sigs)
    dz_free_l3[2] = 0.050
    eng_variants["free_L3_dz_wide_prior"] = (
        clone_engine_with_custom_nz(eng_som, nz_som_list, dz_free_l3),
        "Diagnostic: inflate L3 sigma_dz to 0.050 to test if any L3 mean-z shift cures drop_L3",
    )

    # Mock-first reblind_dv_atomic invariance check on DESI-anchored engine
    m_all_eft = build_scale_cut_mask(
        eng_variants["anchor_all5_desi_template"][0].theta_arcmin,
        eng_variants["anchor_all5_desi_template"][0].lens_meta["z_means"],
        cfg,
        "eft_1loop",
    )
    mock_reblind = run_mock_reblind_check(eng_w8_orig, eng_variants["anchor_all5_desi_template"][0], masks_w8_eft, m_all_eft, cfg)
    log(f"Mock reblind_dv_atomic check: max_diff={mock_reblind['reblind_max_abs_diff']:.2e} (pass={mock_reblind['reblind_exact_pass']})", t0)

    def _fit_converged(eng: ThreeByTwoEngine, dv_use: dict, masks: dict, cov: np.ndarray, init_c: dict | None = None, max_gn: int = 2) -> dict:
        r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=max_gn, n_steps=18000, init_center=init_c)
        for n_retry in (45000, 80000):
            if float(r["rhat_max"]) < 1.009:
                break
            r = run_converged_blinded_fit(eng, dv_use, masks, cov, cfg, rng, variant="fiducial", max_gn=1, n_steps=n_retry, init_center=r["center"])
        return r

    results = {}
    ref_om = ref_s8 = None
    ref_sig_om = ref_sig_s8 = None
    init_center = None

    for vname, (eng_v, desc) in eng_variants.items():
        cov_v = compute_physical_covariance(
            eng_v, fid["omega_m"], fid["S_8"],
            np.asarray(eng_v.lens_meta["b1_fid"], dtype=np.float64),
            area_cs_deg2=area_cs, area_lens_deg2=area_eff, area_overlap_deg2=area_eff,
            n_lens_arcmin2_override=nbar_5b, include_ssc=True, include_cng=True,
        )["cov_total"]
        m_v = build_custom_scale_mask(eng_v.theta_arcmin, eng_v.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
        m_v_eft = build_scale_cut_mask(eng_v.theta_arcmin, eng_v.lens_meta["z_means"], cfg, "eft_1loop")
        dv_v, _ = reblind_dv_atomic(dv_w8_raw, eng_w8_orig, masks_w8_eft, eng_v, m_v_eft)

        rv = _fit_converged(eng_v, dv_v, m_v, cov_v, init_center)
        v_om, v_s8 = float(rv["mean"][0]), float(rv["mean"][1])
        if ref_om is None:
            ref_om, ref_s8 = v_om, v_s8
            ref_sig_om, ref_sig_s8 = float(rv["std"][0]), float(rv["std"][1])
            init_center = rv["center"]

        probes_v = _eval_w_gt_chi2(dv_v, eval_pred_center(eng_v, rv["center"], cfg), cov_v, m_v, theta_meas, n_b)

        # Full drop_L1..L5 LOO
        pnames_v, pmean_d, psig_d, lo_v, hi_v = build_param_spec(eng_v, cfg, "fiducial")
        pmean_vec = np.array([pmean_d[p] for p in pnames_v], dtype=np.float64)
        prior_iv = np.array([1.0 / (psig_d[p] ** 2) for p in pnames_v], dtype=np.float64)
        all_t = {k: np.ones_like(v, dtype=bool) for k, v in m_v.items()}
        t0_all, J_all, _, _, _, _, _ = build_fast_surrogate_and_fisher(
            eng_v, all_t, np.eye(cov_v.shape[0]), rv["center"], pnames_v, psig_d, use_eft=True
        )
        loo = {}
        for sname in [f"drop_L{k}" for k in range(1, n_b + 1)]:
            mk = make_subset_mask(m_v, sname, eng_v.theta_arcmin)
            rk = fast_subset_fit(eng_v, dv_v, mk, cov_v, rv["center"], t0_all, J_all, pnames_v, pmean_vec, prior_iv, lo_v, hi_v, rng)
            if float(rk["rhat_max"]) >= 1.009:
                rk = run_converged_blinded_fit(eng_v, dv_v, mk, cov_v, cfg, rng, variant="fiducial", max_gn=1, n_steps=40000, init_center=rv["center"])
            sd_om = float(np.sqrt(max(abs(float(rk["P_cov"][0, 0] - rv["P_cov"][0, 0])), 1e-8)))
            sd_s8 = float(np.sqrt(max(abs(float(rk["P_cov"][1, 1] - rv["P_cov"][1, 1])), 1e-8)))
            loo[sname] = {
                "dS8_sigma_diff": round(float((rk["mean"][1] - v_s8) / sd_s8), 3),
                "dOm_sigma_diff": round(float((rk["mean"][0] - v_om) / sd_om), 3),
                "dS8_raw": round(float(rk["mean"][1] - v_s8), 5),
                "dOm_raw": round(float(rk["mean"][0] - v_om), 5),
                "rchi2": round(float(rk.get("rchi2", rk["chi2_map"] / max(rk["dof_eff"], 1.0))), 3),
                "rhat_max": round(float(rk["rhat_max"]), 4),
            }

        max_l_om = max(abs(x["dOm_sigma_diff"]) for x in loo.values())
        max_l_s8 = max(abs(x["dS8_sigma_diff"]) for x in loo.values())
        results[vname] = {
            "description": desc,
            "z_means": [round(float(x), 5) for x in eng_v.lens_meta["z_means"]],
            "dz_sigma": [round(float(x), 5) for x in eng_v.lens_meta["dz_sigma"]],
            "rchi2": round(float(rv["chi2_map"] / max(rv["dof_eff"], 1.0)), 3),
            "chi2_map": round(float(rv["chi2_map"]), 2),
            "dof_eff": round(float(rv["dof_eff"]), 2),
            "pte": round(float(rv["pte_analytic"]), 4),
            "sigma_S8": round(float(rv["std"][1]), 4),
            "sigma_Om": round(float(rv["std"][0]), 4),
            "fom_S8_Om": round(float(1.0 / np.sqrt(max(float(np.linalg.det(rv["P_cov"][:2, :2])), 1e-18))), 1),
            "dS8_vs_w10_som": round(v_s8 - ref_s8, 5),
            "dOm_vs_w10_som": round(v_om - ref_om, 5),
            "dS8_over_ref_sigma": round((v_s8 - ref_s8) / max(ref_sig_s8, 1e-6), 3),
            "dOm_over_ref_sigma": round((v_om - ref_om) / max(ref_sig_om, 1e-6), 3),
            "b1_fit": [round(float(rv["center"][f"b1_{k}"]), 3) for k in range(n_b)],
            "dz_l_fit": [round(float(rv["center"][f"dz_l_{k}"]), 5) for k in range(n_b)],
            "rhat_max": round(float(rv["rhat_max"]), 4),
            "max_abs_drop_L_S8": round(max_l_s8, 3),
            "max_abs_drop_L_Om": round(max_l_om, 3),
            **probes_v,
            "loo": loo,
        }
        log(
            f"[{vname:26s}] rchi2={results[vname]['rchi2']:.3f} sig(S8)={rv['std'][1]:.4f} sig(Om)={rv['std'][0]:.4f} "
            f"FoM={results[vname]['fom_S8_Om']:.0f} | drop_L3=({loo['drop_L3']['dS8_sigma_diff']:+.2f}s S8, {loo['drop_L3']['dOm_sigma_diff']:+.2f}s Om) "
            f"| max|drop_L|=({max_l_s8:.2f}s, {max_l_om:.2f}s) | rhat={rv['rhat_max']:.4f}",
            t0,
        )

    # Determine rescue verdict
    rescue_keys = ["anchor_L3_desi_template", "anchor_L3_desi_direct", "anchor_all5_desi_template", "anchor_all5_desi_direct"]
    best_rescue_key = min(rescue_keys, key=lambda k: abs(results[k]["loo"]["drop_L3"]["dOm_sigma_diff"]))
    best_l3_om = results[best_rescue_key]["loo"]["drop_L3"]["dOm_sigma_diff"]
    rescued = bool(abs(best_l3_om) < 2.0 and results[best_rescue_key]["max_abs_drop_L_Om"] < 2.5)
    verdict = {
        "rescued": rescued,
        "best_rescue_variant": best_rescue_key,
        "baseline_drop_L3_dOm_sigma": results["baseline_w10_som"]["loo"]["drop_L3"]["dOm_sigma_diff"],
        "best_rescue_drop_L3_dOm_sigma": best_l3_om,
        "free_L3_dz_drop_L3_dOm_sigma": results["free_L3_dz_wide_prior"]["loo"]["drop_L3"]["dOm_sigma_diff"],
        "free_L3_dz_fitted": results["free_L3_dz_wide_prior"]["dz_l_fit"][2],
        "summary": (
            f"5-bin L3 {'RESCUED' if rescued else 'NOT RESCUED'} by DESI DR1 clustering-z anchoring: "
            f"baseline drop_L3={results['baseline_w10_som']['loo']['drop_L3']['dOm_sigma_diff']:+.2f}s Om, "
            f"best DESI anchor ({best_rescue_key})={best_l3_om:+.2f}s Om, "
            f"free L3 dz diagnostic={results['free_L3_dz_wide_prior']['loo']['drop_L3']['dOm_sigma_diff']:+.2f}s Om."
        ),
    }

    out = {
        "blind_id": st["BLIND_ID"],
        "blind_sha256": st["BLIND_SHA256"],
        "blind_mode": st["BLIND_MODE"],
        "scheme": scheme,
        "area_eff_deg2": round(area_eff, 3),
        "mock_reblind_check": mock_reblind,
        "desi_bounded_fits": desi_bounded,
        "desi_direct_shifts": desi_direct,
        "variants": results,
        "verdict": verdict,
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = DATA_DIR / "wave11_5bin_l3_desi_rescue.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"VERDICT: {verdict['summary']}", t0)
    log(f"Saved {out_path}", t0)


if __name__ == "__main__":
    main()
