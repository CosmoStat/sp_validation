#!/usr/bin/env python3
"""River 4 Wave 10: Probe-Split, 9-Bin LOO, and Watershed Systematics Templates.

Constructs strictly blinding-safe (fiducial-theory and mock/star-derived ONLY; ZERO unblinded
real galaxy shear or cosmology) data-vector masks and systematic injection templates for the
frozen 5-bin `L5_unwise_bright` hybrid-covariance Joint `LSx 3D + UNIONS 3x2pt` pre-unblinding
systematics budget:
  1. Probe-split masks: `xi_p`, `xi_m`, `cs`, `2x2pt`, `3x2pt`.
  2. 9-bin Leave-One-Bin-Out (LOO) masks: `drop_L1`..`drop_L5` (`frostz` lens bins) and
     `drop_S1`..`drop_S4` (cosmic-shear source bins across `xi_p`, `xi_m`, `gt_lsx`, `gt_fr`).
  3. Conservative 2x wider `xi_pm` scale cuts (`theta_min(xi_+) = 5.0'`, `theta_min(xi_-) = 24.0'`).
  4. Empirical MegaCam chromatic PSF templates from Delta Burst 12/14
     (`burst12_footprint_cl_xip.json`, `uncorrected` vs `2col_tomo_local_ref`).
  5. Real-sky PSF ellipticity leakage templates from River 1 Wave 10
     (`r1_w10_genshear_psf_leakage_summary.json`, `coupled gs_0.4_smooth` vs
     `decoupled gs_0.4_smooth` vs `decoupled mcal_0.707`).
  6. Exact pinning of strictly data-uncoupled nuisances for clean HMC/NUTS convergence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from stage_v_and_cov import make_keep_flat
from theory_3x2pt import ThreeByTwoEngine
from wave5_frostz_closure import build_custom_scale_mask

DEFAULT_BURST12_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/delta/burst12_footprint_cl_xip.json"
)
DEFAULT_R1W10_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w10_genshear_psf_leakage_summary.json"
)

PAIRS_SS: list[tuple[int, int]] = [(i, j) for i in range(4) for j in range(i, 4)]


def assemble_keep_2d(
    masks_lsx_no_w: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
) -> np.ndarray:
    """Flatten `(xi_p, xi_m, gt_lsx, w_lsx[False], gt_fr, w_fr)` masks into 1D `keep_2d`."""
    return np.concatenate(
        [
            make_keep_flat(masks_lsx_no_w),
            masks_fr["gt"].reshape(-1),
            masks_fr["w"].reshape(-1),
        ]
    )


def build_base_masks_2d(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    cs_scale_factor: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build fiducial EFT 8/6, theta_max=100' masks with optional `cs_scale_factor` on `xi_pm`."""
    cfg_eff = cfg
    if cs_scale_factor != 1.0:
        cfg_eff = json.loads(json.dumps(cfg))
        sc = cfg_eff["scale_cuts"]["cosmic_shear"]
        sc["xi_plus_min_arcmin"] = float(sc["xi_plus_min_arcmin"]) * float(cs_scale_factor)
        sc["xi_minus_min_arcmin"] = float(sc["xi_minus_min_arcmin"]) * float(cs_scale_factor)

    masks_lsx = build_custom_scale_mask(
        eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg_eff, 8.0, 6.0, 100.0
    )
    masks_fr = build_custom_scale_mask(
        eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg_eff, 8.0, 6.0, 100.0
    )
    masks_lsx_no_w = {**masks_lsx, "w": np.zeros_like(masks_lsx["w"], dtype=bool)}
    return masks_lsx_no_w, masks_fr


def build_probe_split_masks_2d(
    masks_lsx_no_w: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    split_name: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return `(masks_lsx_sub, masks_fr_sub)` for a named 2D probe split."""
    ml = {k: v.copy() for k, v in masks_lsx_no_w.items()}
    mf = {k: v.copy() for k, v in masks_fr.items()}
    if split_name == "3x2pt":
        return ml, mf
    if split_name == "xi_p":
        ml["xi_m"][:] = False
        ml["gt"][:] = False
        mf["gt"][:] = False
        mf["w"][:] = False
        return ml, mf
    if split_name == "xi_m":
        ml["xi_p"][:] = False
        ml["gt"][:] = False
        mf["gt"][:] = False
        mf["w"][:] = False
        return ml, mf
    if split_name == "cs":
        ml["gt"][:] = False
        mf["gt"][:] = False
        mf["w"][:] = False
        return ml, mf
    if split_name == "2x2pt":
        ml["xi_p"][:] = False
        ml["xi_m"][:] = False
        return ml, mf
    raise ValueError(f"Unknown probe split: {split_name}")


def build_loo_masks_2d(
    masks_lsx_no_w: dict[str, np.ndarray],
    masks_fr: dict[str, np.ndarray],
    drop_bin: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return `(masks_lsx_sub, masks_fr_sub)` with lens bin `L1..L5` or source bin `S1..S4` dropped."""
    ml = {k: v.copy() for k, v in masks_lsx_no_w.items()}
    mf = {k: v.copy() for k, v in masks_fr.items()}
    if drop_bin.startswith("L"):
        k = int(drop_bin[1:]) - 1
        if not (0 <= k < mf["w"].shape[0]):
            raise ValueError(f"Invalid lens bin {drop_bin} for {mf['w'].shape[0]}-bin frostz")
        mf["w"][k, :] = False
        mf["gt"][k, :, :] = False
        return ml, mf
    if drop_bin.startswith("S"):
        s = int(drop_bin[1:]) - 1
        if not (0 <= s < 4):
            raise ValueError(f"Invalid source bin {drop_bin}")
        for p_idx, (i, j) in enumerate(PAIRS_SS):
            if i == s or j == s:
                ml["xi_p"][p_idx, :] = False
                ml["xi_m"][p_idx, :] = False
        ml["gt"][:, s, :] = False
        mf["gt"][:, s, :] = False
        return ml, mf
    raise ValueError(f"Unknown LOO bin label: {drop_bin}")


def pin_uncoupled_nuisances_2d(
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    masks_lsx_sub: dict[str, np.ndarray],
    masks_fr_sub: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, list[str]]:
    """Pin strictly data-uncoupled 2D nuisance parameters to their prior mean (`sigma = 1e-3`).

    Mathematically exact (integrating out a factorized independent prior leaves the cosmology
    posterior strictly invariant) while preventing HMC from wasting steps on zero-likelihood axes.
    """
    pm = dict(pmean)
    ps = dict(psig)
    lo_out = lo.copy()
    hi_out = hi.copy()
    pinned: list[str] = []

    has_cs = bool(np.any(masks_lsx_sub["xi_p"]) or np.any(masks_lsx_sub["xi_m"]))
    has_gt_lsx = bool(np.any(masks_lsx_sub["gt"]))
    has_gt_fr = bool(np.any(masks_fr_sub["gt"]))
    has_w_fr = bool(np.any(masks_fr_sub["w"]))
    has_any_shear = has_cs or has_gt_lsx or has_gt_fr

    # Source bin usage
    src_used = [False] * 4
    for s in range(4):
        for p_idx, (i, j) in enumerate(PAIRS_SS):
            if (i == s or j == s) and (
                np.any(masks_lsx_sub["xi_p"][p_idx]) or np.any(masks_lsx_sub["xi_m"][p_idx])
            ):
                src_used[s] = True
        if np.any(masks_lsx_sub["gt"][:, s, :]) or np.any(masks_fr_sub["gt"][:, s, :]):
            src_used[s] = True

    n_l1 = masks_lsx_sub["gt"].shape[0]
    n_l2 = masks_fr_sub["gt"].shape[0]
    lsx_used = [bool(np.any(masks_lsx_sub["gt"][k]) or np.any(masks_lsx_sub["w"][k])) for k in range(n_l1)]
    fr_used = [bool(np.any(masks_fr_sub["gt"][k]) or np.any(masks_fr_sub["w"][k])) for k in range(n_l2)]

    def _pin(idx_p: int, nm: str) -> None:
        mu = float(pm[nm])
        span = 0.01
        ps[nm] = 1e-3
        lo_out[idx_p] = max(float(lo_out[idx_p]), mu - span)
        hi_out[idx_p] = min(float(hi_out[idx_p]), mu + span)
        if hi_out[idx_p] <= lo_out[idx_p] + 1e-5:
            lo_out[idx_p] = mu - 5e-3
            hi_out[idx_p] = mu + 5e-3
        pinned.append(nm)

    for idx_p, nm in enumerate(pnames):
        if nm in ("A_IA", "A2_TATT", "b_TA") and not has_any_shear:
            _pin(idx_p, nm)
        elif nm.startswith("m_") or nm.startswith("dz_s_"):
            s = int(nm.split("_")[-1])
            if not src_used[s]:
                _pin(idx_p, nm)
        elif nm.startswith(("b1_lsx_", "b2_lsx_", "dz_lsx_")):
            k = int(nm.split("_")[-1])
            if not lsx_used[k]:
                _pin(idx_p, nm)
        elif nm.startswith(("b1_fr_", "b2_fr_", "dz_fr_", "alpha_fr_")):
            k = int(nm.split("_")[-1])
            if not fr_used[k]:
                _pin(idx_p, nm)

    return pm, ps, lo_out, hi_out, pinned


def _compute_fiducial_theory_2d_full(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
) -> dict[str, np.ndarray]:
    """Evaluate fiducial theory `(xi_p, xi_m, gt_lsx, w_lsx, gt_fr, w_fr)` (ZERO real data)."""
    fid = cfg["fiducial_cosmology"]
    d_lsx = eng_lsx.predict_real_space(
        omega_m=float(fid["omega_m"]),
        S_8=float(fid["S_8"]),
        A_IA=0.0,
        log10_T_AGN=float(fid["log10_T_AGN"]),
        b1=jnp.asarray(eng_lsx.lens_meta["b1_fid"], dtype=jnp.float64),
        b2=jnp.zeros(int(eng_lsx.nz_l.shape[1]), dtype=jnp.float64),
    )
    d_fr = eng_fr.predict_real_space(
        omega_m=float(fid["omega_m"]),
        S_8=float(fid["S_8"]),
        A_IA=0.0,
        log10_T_AGN=float(fid["log10_T_AGN"]),
        b1=jnp.asarray(eng_fr.lens_meta["b1_fid"], dtype=jnp.float64),
        b2=jnp.zeros(int(eng_fr.nz_l.shape[1]), dtype=jnp.float64),
    )
    return {
        "xi_p": np.asarray(d_lsx["xi_p"], dtype=np.float64),
        "xi_m": np.asarray(d_lsx["xi_m"], dtype=np.float64),
        "gt_lsx": np.asarray(d_lsx["gt"], dtype=np.float64),
        "w_lsx": np.asarray(d_lsx["w"], dtype=np.float64),
        "gt_fr": np.asarray(d_fr["gt"], dtype=np.float64),
        "w_fr": np.asarray(d_fr["w"], dtype=np.float64),
    }


def build_chromatic_psf_template_2d(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
    cfg: dict,
    *,
    variant: str = "uncorrected",
    burst12_path: Path = DEFAULT_BURST12_PATH,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build Delta Burst 12/14 empirical MegaCam chromatic PSF `Delta y_2d` template.

    Uses fiducial theory `(xi_p, xi_m, gt)` ONLY (strictly blinding-safe) and the exact
    per-bin `(m_mean, delta_xip_over_xip(theta))` measured in `burst12_footprint_cl_xip.json`.
    """
    d12 = json.loads(Path(burst12_path).read_text())
    theta = np.asarray(eng_lsx.theta_arcmin, dtype=np.float64)
    fid_dv = _compute_fiducial_theory_2d_full(eng_lsx, eng_fr, cfg)

    m_mean = np.zeros(4, dtype=np.float64)
    dm_theta = np.zeros((4, len(theta)), dtype=np.float64)
    max_frac_per_bin: dict[str, float] = {}
    for i, b in enumerate(["S1", "S2", "S3", "S4"]):
        entry = d12["tiers"][b][variant]
        m_mean[i] = float(entry["m_mean"])
        th_src = np.asarray(entry["theta_arcmin"], dtype=np.float64)
        dxip_src = np.asarray(entry["delta_xip_over_xip"], dtype=np.float64)
        # Log-theta interpolation clamped at edges [5', 250']
        dxip_interp = np.interp(np.log(theta), np.log(th_src), dxip_src)
        # Auto-bin fractional bias = (1 + dm_i)^2 - 1 = 2 dm_i + dm_i^2
        dm_theta[i] = np.sqrt(np.maximum(1.0 + dxip_interp, 1e-6)) - 1.0
        max_frac_per_bin[b] = float(entry["max_abs_dxip_over_xip"])

    d_xip = np.zeros_like(fid_dv["xi_p"])
    d_xim = np.zeros_like(fid_dv["xi_m"])
    for p_idx, (i, j) in enumerate(PAIRS_SS):
        fac = (1.0 + dm_theta[i]) * (1.0 + dm_theta[j]) - 1.0
        d_xip[p_idx] = fac * fid_dv["xi_p"][p_idx]
        d_xim[p_idx] = fac * fid_dv["xi_m"][p_idx]

    d_gt_lsx = fid_dv["gt_lsx"] * m_mean[None, :, None]
    d_w_lsx = np.zeros_like(fid_dv["w_lsx"])
    d_gt_fr = fid_dv["gt_fr"] * m_mean[None, :, None]
    d_w_fr = np.zeros_like(fid_dv["w_fr"])

    dy_full = np.concatenate(
        [
            d_xip.reshape(-1),
            d_xim.reshape(-1),
            d_gt_lsx.reshape(-1),
            d_w_lsx.reshape(-1),
            d_gt_fr.reshape(-1),
            d_w_fr.reshape(-1),
        ]
    )
    meta = {
        "source": str(burst12_path),
        "variant": variant,
        "m_mean_S1_S4": [round(float(x), 6) for x in m_mean],
        "max_abs_dxip_over_xip_S1_S4": {k: round(v, 6) for k, v in max_frac_per_bin.items()},
    }
    return dy_full[keep_2d], meta


def _extrapolate_log_powerlaw(
    th_src: np.ndarray,
    val_src: np.ndarray,
    th_dst: np.ndarray,
    n_tail: int = 5,
) -> np.ndarray:
    """Interpolate positive correlation function on `log(theta)` with smooth outer power-law decay."""
    log_s = np.log(th_src)
    log_d = np.log(th_dst)
    out = np.interp(log_d, log_s, val_src)
    hi_mask = log_d > log_s[-1]
    if np.any(hi_mask) and np.all(val_src[-n_tail:] > 0.0):
        slope, intercept = np.polyfit(log_s[-n_tail:], np.log(val_src[-n_tail:]), 1)
        # Ensure non-increasing extrapolation at large scales beyond MegaCam 1 deg FOV
        slope = min(float(slope), -0.15)
        v_end = float(val_src[-1])
        out[hi_mask] = v_end * np.exp(slope * (log_d[hi_mask] - log_s[-1]))
    elif np.any(hi_mask):
        # For signed small quantities (e.g. beta*rho1 or rho0_xim), decay smoothly with 1/theta
        out[hi_mask] = float(val_src[-1]) * (th_src[-1] / th_dst[hi_mask])
    return out


def build_psf_leakage_template_2d(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
    *,
    arm_budget_key: str,
    arm_summary_key: str,
    estimator: str,
    r1_w10_path: Path = DEFAULT_R1W10_PATH,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build River 1 Wave 10 real-sky PSF ellipticity leakage `Delta y_2d` template.

    Evaluates exact tomographic Paulin-Henriksson / Rowe PSF leakage:
      Delta xi_+^{ij}(theta) = alpha_i alpha_j rho_{0,+}(theta) + (alpha_i + alpha_j) beta rho_{1,+}(theta)
      Delta xi_-^{ij}(theta) = alpha_i alpha_j rho_{0,-}(theta)
    directly from `r1_w10_genshear_psf_leakage_summary.json` (real MegaCam star `rho_0` and
    20-tile real-sky Balrog `alpha_psf` per `S1..S4`). Reproduces `dxi_leakage_only` on auto-bins
    at `theta <= 35.2'`.
    """
    d10 = json.loads(Path(r1_w10_path).read_text())
    theta = np.asarray(eng_lsx.theta_arcmin, dtype=np.float64)

    rho = d10["real_star_rho0_and_ep_mx2"]
    th_rho = np.asarray(rho["theta_arcmin"], dtype=np.float64)
    rho0_xip = np.asarray(rho["rho0_xip"], dtype=np.float64)
    rho0_xim = np.asarray(rho["rho0_xim"], dtype=np.float64)

    arm_tomo = d10["arms_summary"][arm_summary_key]["tomo_det"]
    bud = d10["xi_plus_and_bmode_budgets_ge_3arcmin"][arm_budget_key]

    alphas = np.array([float(arm_tomo[b][estimator]["alpha_psf"]) for b in ("S1", "S2", "S3", "S4")], dtype=np.float64)
    max_frac_S1_S4 = {b: float(bud[b][estimator]["max_abs_frac_leakage"]) for b in ("S1", "S2", "S3", "S4")}

    # Extract universal beta * rho_1(theta) from the bin with largest |alpha_psf|
    i_ref = int(np.argmax(np.abs(alphas)))
    b_ref = ("S1", "S2", "S3", "S4")[i_ref]
    th_bud = np.asarray(bud[b_ref][estimator]["theta_arcmin"], dtype=np.float64)
    dxi_2ab = np.asarray(bud[b_ref][estimator]["dxi_2alphabeta"], dtype=np.float64)
    beta_rho1_src = dxi_2ab / (2.0 * alphas[i_ref])

    rho0_p_th = _extrapolate_log_powerlaw(th_rho, rho0_xip, theta)
    rho0_m_th = _extrapolate_log_powerlaw(th_rho, rho0_xim, theta)
    beta_rho1_th = _extrapolate_log_powerlaw(th_bud, beta_rho1_src, theta)

    n_th = len(theta)
    d_xip = np.zeros((10, n_th), dtype=np.float64)
    d_xim = np.zeros((10, n_th), dtype=np.float64)
    for p_idx, (i, j) in enumerate(PAIRS_SS):
        d_xip[p_idx] = alphas[i] * alphas[j] * rho0_p_th + (alphas[i] + alphas[j]) * beta_rho1_th
        d_xim[p_idx] = alphas[i] * alphas[j] * rho0_m_th

    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])
    dy_full = np.concatenate(
        [
            d_xip.reshape(-1),
            d_xim.reshape(-1),
            np.zeros(n_l1 * 4 * n_th, dtype=np.float64),
            np.zeros(n_l1 * n_th, dtype=np.float64),
            np.zeros(n_l2 * 4 * n_th, dtype=np.float64),
            np.zeros(n_l2 * n_th, dtype=np.float64),
        ]
    )
    meta = {
        "source": str(r1_w10_path),
        "arm_budget_key": arm_budget_key,
        "arm_summary_key": arm_summary_key,
        "estimator": estimator,
        "alpha_psf_S1_S4": [round(float(x), 6) for x in alphas],
        "max_abs_frac_leakage_S1_S4": {k: round(v, 6) for k, v in max_frac_S1_S4.items()},
    }
    return dy_full[keep_2d], meta
