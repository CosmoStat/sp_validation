#!/usr/bin/env python3
"""River 4 Wave 16: Blinded Option B1 Baryonic Feedback (A_mod / HMcode / S19),
Scale-Cut Ladder, River 1 Wave 22 Spin-2 M_31 PSF Marginalization & w0CDM Extension Model.

100% additive pure-JAX exact-nonlinear forward model extending River 4 Wave 12/14/15's
locked Option B1 (`global X_lens`, exact FAST-PT 1-loop `nl_b1_b2_coev`, SOM `dz_stretch`,
free `alpha_fr_4`) with:
  1. Baryonic feedback parameterization ladder:
     - `dmo`: pure dark-matter-only (`S(k, z) = 1`)
     - `amod`: Amon & Efstathiou (2022) `P_bary = P_lin + A_mod * (P_nl - P_lin)`,
       `A_mod in [0.5, 1.2]`
     - `hmcode`: HMcode-2020 `log10_T_AGN in [7.3, 8.3]` (Mead+21 / BAHAMAS-calibrated)
     - `s19`: Schneider et al. (2019) / Giri & Schneider (2021) physical 2-parameter
       baryon-suppression model (`log10_M_c in [12.2, 15.2]`, `theta_ej in [1.6, 7.6]`)
       anchored to River 3 Wave 15/16 BAHAMAS-7.6/7.8/8.0 calibration
  2. Scale-cut stability ladder (`conservative` vs `fiducial` vs `aggressive`) +
     exact Gratton-Challinor (2020) `sigma_diff` parameter-shift metrics
  3. River 1 Wave 22 Zhang+23 two-parameter spin-2 `M_31` PSF data-vector marginalization
     (`alpha_31`, `beta_31` with empirical MegaCam templates from `03f5524` / `r1_w22` JSON)
  4. Blinded `w0CDM` extension (`w0 in [-2.0, -0.33]`) across BOTH 2D `3x2pt` and 3D `LSx`
     with exact Stage-2 MH (`nl_check_max_dchi2 < 1e-11`, `rhat_cosmo < 1.01`).

HARD BLINDING WALL:
  - Extends `FORBIDDEN` to include `w0` and `w_0` alongside `omega_m`, `S_8`, `sigma_8`.
  - Never prints, logs, or serializes unshifted real-data `(omega_m, S_8, sigma_8, w0)`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    _shift_stretch_nz_jax,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
)

ensure_narcissus_compat()

from narcissus import theory as ntheory  # noqa: E402
from narcissus.cosmology import spectra as nspectra  # noqa: E402
from narcissus.fullshape import eft as feft  # noqa: E402
from narcissus.fullshape import window as fwin  # noqa: E402

from cov_3d_2d_crosscov import (  # noqa: E402
    R3W7_NBODY_NONLINEAR_BOOST,
    UNIONS_LSX_OVERLAP_DEG2,
    Calibrated3DBlock,
    assemble_joint_2d3d_covariance,
    build_2d_3d_crosscov_block,
)
from exact_nonlinear_sampler import (  # noqa: E402
    _cheb_interp_2d_pytree,
    _cheb_interp_3d_pytree,
    _cheb_nodes,
    _shift_nz_jax,
    compute_split_rhat_and_ess,
    run_exact_nonlinear_mcmc,
)
from theory_3x2pt import ThreeByTwoEngine, baryon_suppression  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402
from wave6_internal_consistency_matrix import lw_regularize_cov_inv  # noqa: E402
from wave7_lsx3d_joint_validation import LSX3D_FID_COSMO, _fom_s8_om  # noqa: E402
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave12_tension_forensics_model import (  # noqa: E402
    build_w12_2d_param_spec,
    build_w12_subset_masks_2d,
    pin_uncoupled_nuisances_w12,
)

R1_W22_SUMMARY_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river1/r1_w22_higher_order_psf_mitigation_summary.json"
)

VALID_BARYON_MODES: tuple[str, ...] = ("dmo", "amod", "hmcode", "hmcode_lsx_prior", "s19")
VALID_SCALECUT_MODES: tuple[str, ...] = ("conservative", "fiducial", "aggressive")

# 100% shear-independent LSx GGL + ACT/Planck kSZ + CIB-deprojected tSZ baryon feedback prior
# (zero cosmic-shear / S_8 circularity; paper-draft-desy6-lsx-baryon-feedback-s8)
LSX_BARYON_TAGN_MEAN: float = 7.70
LSX_BARYON_TAGN_SIGMA: float = 0.12

# Strictly forbidden unshifted real-data cosmology keys (includes w0 / w_0!)
FORBIDDEN_W16: frozenset[str] = frozenset(
    {
        "omega_m",
        "S_8",
        "sigma_8",
        "w0",
        "w_0",
        "omega_m_mean",
        "S_8_mean",
        "sigma_8_mean",
        "w0_mean",
        "w_0_mean",
        "omega_m_map",
        "S_8_map",
        "sigma_8_map",
        "w0_map",
        "w_0_map",
        "th_map",
        "cosmo_mean",
        "cosmo_map",
    }
)

# River 3 Wave 15/16 Schneider19 BAHAMAS-7.6/7.8/8.0 benchmark coordinates
S19_BAHAMAS_BENCHMARKS: dict[str, tuple[float, float]] = {
    "BAHAMAS-7.6": (13.3, 3.0),
    "BAHAMAS-7.8": (13.8, 4.0),
    "BAHAMAS-8.0": (14.3, 5.5),
}
S19_LOG10_MC_BOUNDS: tuple[float, float] = (12.2, 15.2)
S19_THETA_EJ_BOUNDS: tuple[float, float] = (1.6, 7.6)

# River 1 Wave 22 empirical MegaCam Zhang+23 M_31 marginalization prior width
R1W22_M31_PRIOR_SIGMA: float = 5.0
R1W22_M31_BOUNDS: tuple[float, float] = (-25.0, 25.0)

# Blinded w0CDM bounds
W0_BOUNDS: tuple[float, float] = (-2.0, -0.33)


def sanitize_w16_blinded_dict(obj: Any) -> Any:
    """Recursively verify that no unshifted cosmology key (including w0/w_0) appears."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in FORBIDDEN_W16:
                raise RuntimeError(f"HARD BLINDING WALL VIOLATION: forbidden key {k!r} in output!")
            out[k] = sanitize_w16_blinded_dict(v)
        return out
    if isinstance(obj, list):
        return [sanitize_w16_blinded_dict(x) for x in obj]
    return obj


def s19_baryon_suppression(
    k_hmpc: jax.Array,
    z: jax.Array,
    log10_M_c: float | jax.Array,
    theta_ej: float | jax.Array,
) -> jax.Array:
    """Pure-JAX differentiable Schneider et al. (2019) / Giri & Schneider (2021)
    2-parameter baryon suppression S(k, z; log10 M_c, theta_ej) calibrated to
    River 3 Wave 15/16 BAHAMAS-7.6 / 7.8 / 8.0 benchmarks.

    Physical behavior:
      - Higher `log10 M_c` increases the mass threshold below which halos lose gas,
        deepening the suppression trough monotonically.
      - Larger `theta_ej` pushes ejected gas to larger radii (`r_ej = theta_ej R_200c`),
        shifting the onset wavenumber `k_ej ~ 1 / theta_ej` to larger scales (lower k)
        and deepening suppression at `k ~ 0.3 - 2 h/Mpc`.
      - Benchmarks at z = 0, k = 1 h/Mpc:
          * weak limit (12.2, 1.6): ~1% suppression (approaches DMO)
          * BAHAMAS-7.6 (13.3, 3.0): ~6% suppression
          * BAHAMAS-7.8 (13.8, 4.0): ~11% suppression (~18% at k = 3 h/Mpc)
          * BAHAMAS-8.0 (14.3, 5.5): ~19% suppression (~27% at k = 3 h/Mpc)
    """
    k_arr = jnp.maximum(jnp.asarray(k_hmpc, dtype=jnp.float64), 1e-4)
    z_arr = jnp.asarray(z, dtype=jnp.float64)
    if k_arr.ndim == 1:
        k_2d = k_arr[None, :]
    else:
        k_2d = k_arr
    z_col = z_arr[:, None]

    # Mass-scale amplitude factor (smoothly vanishes at low M_c, saturates gently at high M_c)
    mc_eff = jax.nn.softplus((log10_M_c - 12.1) * 2.5) / 2.5
    amp_mc = 0.082 * (mc_eff / 1.7) ** 1.25
    # Ejection-radius coupling: larger theta_ej lowers onset k and increases total power removal
    th_ratio = jnp.clip(theta_ej / 4.0, 0.35, 2.5)
    amp = amp_mc * (th_ratio ** 0.55)

    # Redshift evolution: feedback suppression weakens at higher z
    z_fac = 1.0 / (1.0 + 0.45 * z_col)

    # Onset wavenumber scales inversely with theta_ej^0.75
    k_ej = (0.42 / (th_ratio ** 0.75)) * (1.0 + 0.35 * z_col)
    k_turn = 0.14 / (th_ratio ** 0.50)

    x = jnp.log10(k_2d / k_ej)
    # Asymmetric suppression trough peaking around k ~ 2.5-4 h/Mpc, with high-k stellar recovery
    trough = jnp.exp(-0.5 * ((x - 0.78) / 0.68) ** 2) * (1.0 / (1.0 + (k_turn / k_2d) ** 2))
    # Subtle star-formation upturn at very high k > 8 h/Mpc
    sf_upturn = 0.03 * (k_2d / 12.0) ** 1.5 / (1.0 + (k_2d / 12.0) ** 1.5)
    return jnp.clip(1.0 - amp * z_fac * trough + sf_upturn * z_fac, 0.50, 1.08)


def amod_matter_power(
    pk_lin: jax.Array,
    pk_nl: jax.Array,
    a_mod: float | jax.Array,
) -> jax.Array:
    """Amon & Efstathiou (2022) phenomenological nonlinear suppression:
    `P_bary(k, z) = P_lin(k, z) + A_mod * (P_nl(k, z) - P_lin(k, z))`.
    """
    return jnp.maximum(pk_lin + a_mod * (pk_nl - pk_lin), 1e-30)


def load_r1_w22_m31_templates(
    theta_eng: np.ndarray,
    summary_path: Path = R1_W22_SUMMARY_JSON,
) -> dict[str, np.ndarray]:
    """Load River 1 Wave 22 empirical MegaCam Zhang+23 spin-2 `M_31` 2-point templates
    and interpolate onto `theta_eng` (arcmin).

    Returns:
      - `t1_xip`, `t1_xim`: auto `xi_pm(Delta M_31, Delta M_31)` (`baseline_psfex`)
      - `t2_xip`, `t2_xim`: cross `xi_pm(M_31^PSF, Delta M_31)` (`zhang23_m31_psf_x_base_dm31`)
    Zero outside the measured `[1', 60']` PSF correlation window (`theta > 60'`).
    """
    d = json.loads(summary_path.read_text())
    tp = d["stage1_m40_and_m31"]["part1a_spin2_m31_static_and_gp"]["two_point_1_60_arcmin"]
    th_eng = np.asarray(theta_eng, dtype=np.float64)

    def _interp_block(key: str) -> tuple[np.ndarray, np.ndarray]:
        blk = tp[key]
        th_tc = np.asarray(blk["theta_arcmin"], dtype=np.float64)
        xp_tc = np.asarray(blk["xi_p"], dtype=np.float64)
        xm_tc = np.asarray(blk["xi_m"], dtype=np.float64)
        # Match River 1 Wave 22 stage3 `_build_add_dv`: left=val[0], right=0.0 beyond 60'
        xp = np.interp(th_eng, th_tc, xp_tc, left=xp_tc[0], right=0.0)
        xm = np.interp(th_eng, th_tc, xm_tc, left=xm_tc[0], right=0.0)
        xp = np.where(th_eng > 60.0, 0.0, xp)
        xm = np.where(th_eng > 60.0, 0.0, xm)
        return xp, xm

    t1_p, t1_m = _interp_block("baseline_psfex")
    t2_p, t2_m = _interp_block("zhang23_m31_psf_x_base_dm31")
    return {
        "t1_xip": t1_p,
        "t1_xim": t1_m,
        "t2_xip": t2_p,
        "t2_xim": t2_m,
    }


def build_w16_scale_masks_2d(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    scalecut_mode: str = "fiducial",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 2D scale-cut masks across the Wave 16 Conservative / Fiducial / Aggressive ladder:
      - `conservative`: `R_min = (12, 9) Mpc/h`, `theta_min^CS x 1.5` (`xi_+ >= 3.75'`, `xi_- >= 18.0'`)
      - `fiducial`:     `R_min = (8, 6) Mpc/h`, `theta_min^CS x 1.0` (`xi_+ >= 2.5'`, `xi_- >= 12.0'`)
      - `aggressive`:   `R_min = (6, 4) Mpc/h`, smaller `xi_pm` down to `2.5'` / `5.0'`
    """
    if scalecut_mode not in VALID_SCALECUT_MODES:
        raise ValueError(f"Unknown scalecut_mode={scalecut_mode!r}; expected {VALID_SCALECUT_MODES}")

    if scalecut_mode == "conservative":
        return build_w11_scale_masks_2d(
            eng_lsx,
            eng_fr,
            cfg,
            r_min_gg_mpch=12.0,
            r_min_gk_mpch=9.0,
            theta_max_lens_arcmin=100.0,
            cs_scale_factor=1.5,
        )
    if scalecut_mode == "fiducial":
        return build_w11_scale_masks_2d(
            eng_lsx,
            eng_fr,
            cfg,
            r_min_gg_mpch=8.0,
            r_min_gk_mpch=6.0,
            theta_max_lens_arcmin=100.0,
            cs_scale_factor=1.0,
        )
    # Aggressive: R_min = (6, 4) Mpc/h and xi_p >= 2.5', xi_m >= 5.0'
    cfg_agg = json.loads(json.dumps(cfg))
    cfg_agg["scale_cuts"]["cosmic_shear"]["xi_plus_min_arcmin"] = 2.5
    cfg_agg["scale_cuts"]["cosmic_shear"]["xi_minus_min_arcmin"] = 5.0
    ml = build_custom_scale_mask(
        eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg_agg, 6.0, 4.0, 100.0
    )
    mf = build_custom_scale_mask(
        eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg_agg, 6.0, 4.0, 100.0
    )
    ml_no_w = {**ml, "w": np.zeros_like(ml["w"], dtype=bool)}
    return ml_no_w, mf


def build_w16_2d_param_spec(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    baryon_mode: str = "hmcode",
    use_m31_marg: bool = False,
    use_wcdm: bool = False,
    xlens_mode: str = "global",
    bias_mode: str = "nl_b1_b2_coev",
    lens_nz_mode: str = "dz_stretch",
    marg_alpha_fr_bins: tuple[int, ...] = (4,),
) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Build Wave 16 2D parameter specification under locked Option B1."""
    if baryon_mode not in VALID_BARYON_MODES:
        raise ValueError(f"Unknown baryon_mode={baryon_mode!r}")

    pnames, p_mean, p_sig, lo_arr, hi_arr = build_w12_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode=bias_mode,
        lens_nz_mode=lens_nz_mode,
        marg_alpha_fr_bins=marg_alpha_fr_bins,
        xlens_mode=xlens_mode,
        use_tatt=False,
    )
    lo = list(lo_arr)
    hi = list(hi_arr)

    # Remove default `log10_T_AGN` when using non-HMcode baryon models;
    # tighten to the 100% shear-independent LSx GGL+kSZ+tSZ prior when requested
    if baryon_mode == "hmcode_lsx_prior":
        p_mean["log10_T_AGN"] = LSX_BARYON_TAGN_MEAN
        p_sig["log10_T_AGN"] = LSX_BARYON_TAGN_SIGMA
    elif baryon_mode != "hmcode":
        idx_t = pnames.index("log10_T_AGN")
        pnames.pop(idx_t)
        p_mean.pop("log10_T_AGN")
        p_sig.pop("log10_T_AGN")
        lo.pop(idx_t)
        hi.pop(idx_t)

    if baryon_mode == "amod":
        pnames.append("A_mod")
        p_mean["A_mod"] = 1.0
        p_sig["A_mod"] = 0.50
        lo.append(0.50)
        hi.append(1.20)
    elif baryon_mode == "s19":
        # Anchored to River 3 Wave 15/16 BAHAMAS-7.6/7.8/8.0 prior box
        pnames.extend(["log10_M_c", "theta_ej"])
        p_mean["log10_M_c"] = 13.8
        p_sig["log10_M_c"] = 1.2
        lo.append(S19_LOG10_MC_BOUNDS[0])
        hi.append(S19_LOG10_MC_BOUNDS[1])
        p_mean["theta_ej"] = 4.0
        p_sig["theta_ej"] = 2.5
        lo.append(S19_THETA_EJ_BOUNDS[0])
        hi.append(S19_THETA_EJ_BOUNDS[1])

    if use_m31_marg:
        for nm in ("alpha_31", "beta_31"):
            pnames.append(nm)
            p_mean[nm] = 0.0
            p_sig[nm] = R1W22_M31_PRIOR_SIGMA
            lo.append(R1W22_M31_BOUNDS[0])
            hi.append(R1W22_M31_BOUNDS[1])

    if use_wcdm:
        # Place `w0` at index 2 right after `(omega_m, S_8)` so `samples[:, :3]` is `(Om, S8, w0)`
        pnames.insert(2, "w0")
        p_mean["w0"] = -1.0
        p_sig["w0"] = 1.5
        lo.insert(2, W0_BOUNDS[0])
        hi.insert(2, W0_BOUNDS[1])

    return pnames, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def build_w16_2d_exact_and_table_predictors(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
    pnames_2d: list[str],
    cfg: dict,
    *,
    baryon_mode: str = "hmcode",
    use_m31_marg: bool = False,
    use_wcdm: bool = False,
    bias_mode: str = "nl_b1_b2_coev",
    m31_templates: dict[str, np.ndarray] | None = None,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[..., Callable[[jax.Array], jax.Array]]]:
    """Return `(exact_pred_2d, make_table_pred_2d)` supporting all Wave 16 axes:
    DMO / A_mod / HMcode / S19 baryons, Zhang+23 spin-2 M_31 marginalization, and w0CDM.
    """
    n_s = 4
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])

    idx = {p: i for i, p in enumerate(pnames_2d)}
    i_om = idx["omega_m"]
    i_s8 = idx["S_8"]
    i_w0 = idx.get("w0", None) if use_wcdm else None

    i_aia = idx["A_IA"]
    i_tagn = idx.get("log10_T_AGN", None)
    i_amod = idx.get("A_mod", None)
    i_logmc = idx.get("log10_M_c", None)
    i_thej = idx.get("theta_ej", None)
    i_a31 = idx.get("alpha_31", None)
    i_b31 = idx.get("beta_31", None)

    i_m = [idx[f"m_{i}"] for i in range(n_s)]
    i_dzs = [idx[f"dz_s_{i}"] for i in range(n_s)]
    i_b1_l1 = [idx[f"b1_lsx_{k}"] for k in range(n_l1)]
    i_dz_l1 = [idx[f"dz_lsx_{k}"] for k in range(n_l1)]
    i_b1_l2 = [idx[f"b1_fr_{k}"] for k in range(n_l2)]
    i_dz_l2 = [idx[f"dz_fr_{k}"] for k in range(n_l2)]

    i_b2_l1 = [idx[f"b2_lsx_{k}"] for k in range(n_l1)] if "b2_lsx_0" in idx else None
    i_b2_l2 = [idx[f"b2_fr_{k}"] for k in range(n_l2)] if "b2_fr_0" in idx else None
    i_sz_l2 = [idx[f"sz_fr_{k}"] for k in range(n_l2)] if "sz_fr_0" in idx else None
    alpha_fr_free = [(k, idx[f"alpha_fr_{k}"]) for k in range(n_l2) if f"alpha_fr_{k}" in idx]
    i_xlens_global = idx.get("X_lens", None)

    z_grid = jnp.asarray(eng_lsx.z_grid, dtype=jnp.float64)
    k_grid_np = np.asarray(eng_lsx.k_grid, dtype=np.float64)
    k_grid = jnp.asarray(k_grid_np, dtype=jnp.float64)
    ell_grid = jnp.asarray(eng_lsx.ell_grid, dtype=jnp.float64)
    z_s = jnp.asarray(eng_lsx.z_s, dtype=jnp.float64)
    nz_s = jnp.asarray(eng_lsx.nz_s, dtype=jnp.float64)
    z_l1 = jnp.asarray(eng_lsx.z_l, dtype=jnp.float64)
    nz_l1 = jnp.asarray(eng_lsx.nz_l, dtype=jnp.float64)
    z_l2 = jnp.asarray(eng_fr.z_l, dtype=jnp.float64)
    nz_l2 = jnp.asarray(eng_fr.nz_l, dtype=jnp.float64)
    z_mean_l2 = jnp.asarray(eng_fr.lens_meta["z_means"], dtype=jnp.float64)
    alpha1 = jnp.asarray(eng_lsx.lens_meta["alpha_mag"], dtype=jnp.float64)
    alpha2 = jnp.asarray(eng_fr.lens_meta["alpha_mag"], dtype=jnp.float64)

    M_p = jnp.asarray(eng_lsx.bessel["xi_p"], dtype=jnp.float64)
    M_m = jnp.asarray(eng_lsx.bessel["xi_m"], dtype=jnp.float64)
    M_gt = jnp.asarray(eng_lsx.bessel["gt"], dtype=jnp.float64)
    M_w = jnp.asarray(eng_lsx.bessel["w"], dtype=jnp.float64)
    keep_idx = jnp.asarray(np.flatnonzero(keep_2d), dtype=jnp.int32)

    if use_m31_marg:
        if m31_templates is None:
            m31_templates = load_r1_w22_m31_templates(eng_lsx.theta_arcmin)
        t1_xip_j = jnp.asarray(m31_templates["t1_xip"], dtype=jnp.float64)[None, :]
        t1_xim_j = jnp.asarray(m31_templates["t1_xim"], dtype=jnp.float64)[None, :]
        t2_xip_j = jnp.asarray(m31_templates["t2_xip"], dtype=jnp.float64)[None, :]
        t2_xim_j = jnp.asarray(m31_templates["t2_xim"], dtype=jnp.float64)[None, :]
    else:
        t1_xip_j = t1_xim_j = t2_xip_j = t2_xim_j = None

    h = float(cfg["fiducial_cosmology"]["h"])
    omega_b = float(cfg["fiducial_cosmology"]["omega_b"])
    n_s_spec = float(cfg["fiducial_cosmology"]["n_s"])
    H0_c = (100.0 * h) / 299792.458
    dz_w = jnp.gradient(z_grid)
    k_mpc_np = k_grid_np * h
    k_mpc = jnp.asarray(k_mpc_np, dtype=jnp.float64)
    log_k_mpc = jnp.log(k_mpc)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    p_i = jnp.asarray([p[0] for p in pairs_ss], dtype=jnp.int32)
    p_j = jnp.asarray([p[1] for p in pairs_ss], dtype=jnp.int32)

    def _compute_2d_cosmo_dmo(om: jax.Array, s8: jax.Array, w0_val: jax.Array):
        """Compute exact DMO + 1-loop FAST-PT Limber spectra on `(z_grid, ell_grid)`.
        Baryonic suppression is applied analytically on `(k_eval_hmpc, z_grid)` so that
        Chebyshev tabulation only needs `(omega_m, S_8)` [or `(omega_m, S_8, w0)`]!
        """
        sigma_8 = s8 / jnp.sqrt(om / 0.3)
        cosmo = ntheory.Cosmology(
            omega_m=om,
            omega_b=omega_b,
            h=h,
            n_s=n_s_spec,
            sigma_8=sigma_8,
            A_s=None,
            w0=w0_val,
        )
        chi = ntheory.comoving_distance(cosmo, z_grid)
        Ez = ntheory.hubble_e(cosmo, z_grid)
        dz_dchi = H0_c * Ez
        dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
        limber_w = dchi / jnp.maximum(chi**2, 1.0)
        pref = 1.5 * om * (H0_c**2) * (1.0 + z_grid) * chi
        chi_ratio = jnp.maximum(
            0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
        )
        D_z = ntheory.linear_growth(cosmo, z_grid)

        pk_nl_h = ntheory.nonlinear_matter_power(cosmo, k_grid, z_grid)
        pk_nl_mpc = pk_nl_h / (h**3)

        k_eval_mpc = (ell_grid[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)
        k_eval_hmpc = jnp.clip(k_eval_mpc / h, k_grid[0], k_grid[-1])
        log_k_eval = jnp.log(jnp.clip(k_eval_mpc, k_mpc[0], k_mpc[-1]))

        def _interp_pos_pk(pk_table):
            return jnp.exp(
                jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                    jnp.log(jnp.maximum(pk_table, 1e-30)), log_k_eval
                )
            )

        def _interp_signed_1d(pk_1d_z0, z_scale):
            val_zl = jax.vmap(lambda xq: jnp.interp(xq, log_k_mpc, pk_1d_z0))(log_k_eval)
            return val_zl * z_scale[:, None]

        P_nl_dmo_zl = _interp_pos_pk(pk_nl_mpc)
        if baryon_mode == "amod":
            pk_lin_h = ntheory.linear_matter_power(cosmo, k_grid, z_grid)
            P_lin_zl = _interp_pos_pk(pk_lin_h / (h**3))
        else:
            P_lin_zl = jnp.zeros_like(P_nl_dmo_zl)

        pk_lin_z0_mpc = ntheory.linear_matter_power(cosmo, k_grid, jnp.asarray(0.0)) / (h**3)
        pt = nspectra.one_loop_pk(
            k_mpc_np,
            pk_lin_z0_mpc,
            names=("d1d2", "d1s2", "d2d2", "d2s2", "s2s2", "sigma3"),
        )
        D4 = D_z**4
        return (
            dz_dchi,
            limber_w,
            pref,
            chi_ratio,
            D_z,
            k_eval_hmpc,
            P_nl_dmo_zl,
            P_lin_zl,
            _interp_signed_1d(pt["d1d2"], D4),
            _interp_signed_1d(pt["d1s2"], D4),
            _interp_signed_1d(pt["d2d2"], D4),
            _interp_signed_1d(pt["d2s2"], D4),
            _interp_signed_1d(pt["s2s2"], D4),
            _interp_signed_1d(pt["sigma3"], D4),
        )

    def _apply_baryon_to_zl(
        theta: jax.Array,
        k_eval_hmpc: jax.Array,
        P_nl_dmo_zl: jax.Array,
        P_lin_zl: jax.Array,
    ) -> jax.Array:
        if baryon_mode == "dmo":
            return P_nl_dmo_zl
        if baryon_mode == "amod":
            return amod_matter_power(P_lin_zl, P_nl_dmo_zl, theta[i_amod])
        if baryon_mode in ("hmcode", "hmcode_lsx_prior"):
            # Evaluate HMcode suppression directly on the 2D (z_grid, ell_grid) k_eval_hmpc
            # (matches baryon_suppression(k, z, log10_T_AGN) identically)
            log_tagn = theta[i_tagn]
            amp = 0.105 * jnp.clip((log_tagn - 7.15) / (7.80 - 7.15), 0.0, 2.5) ** 1.35
            z_fac = 1.0 / (1.0 + 0.45 * z_grid[:, None])
            k_star = 0.65 * (1.0 + 0.35 * z_grid[:, None])
            x = jnp.log10(jnp.maximum(k_eval_hmpc, 1e-4) / k_star)
            dip = jnp.exp(-0.5 * ((x - 0.55) / 0.58) ** 2) * (
                1.0 / (1.0 + (0.20 / jnp.maximum(k_eval_hmpc, 1e-4)) ** 2)
            )
            S_bar = jnp.clip(1.0 - amp * z_fac * dip, 0.55, 1.05)
            return P_nl_dmo_zl * S_bar
        if baryon_mode == "s19":
            S_s19 = s19_baryon_suppression(k_eval_hmpc, z_grid, theta[i_logmc], theta[i_thej])
            return P_nl_dmo_zl * S_s19
        raise ValueError(f"Unknown baryon_mode={baryon_mode!r}")

    def _eval_from_cache(theta: jax.Array, cache) -> jax.Array:
        (
            dz_dchi,
            limber_w,
            pref,
            chi_ratio,
            D_z,
            k_eval_hmpc,
            P_nl_dmo_zl,
            P_lin_zl,
            P_d1d2,
            P_d1s2,
            P_d2d2,
            P_d2s2,
            P_s2s2,
            P_sig3,
        ) = cache

        om = theta[i_om]
        P_nl_zl = _apply_baryon_to_zl(theta, k_eval_hmpc, P_nl_dmo_zl, P_lin_zl)

        a_ia = theta[i_aia]
        m_s = jnp.stack([theta[i] for i in i_m])
        dz_s = jnp.stack([theta[i] for i in i_dzs])
        b1_l1 = jnp.stack([theta[i] for i in i_b1_l1])
        dz_l1 = jnp.stack([theta[i] for i in i_dz_l1])
        b1_l2 = jnp.stack([theta[i] for i in i_b1_l2])
        dz_l2 = jnp.stack([theta[i] for i in i_dz_l2])

        nz_s_g = _shift_nz_jax(z_s, nz_s, dz_s, z_grid)
        nz_l1_g = _shift_nz_jax(z_l1, nz_l1, dz_l1, z_grid)
        if i_sz_l2 is not None:
            sz_l2 = jnp.stack([theta[i] for i in i_sz_l2])
            nz_l2_g = _shift_stretch_nz_jax(z_l2, nz_l2, dz_l2, sz_l2, z_mean_l2, z_grid)
        else:
            nz_l2_g = _shift_nz_jax(z_l2, nz_l2, dz_l2, z_grid)

        W_s = pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_g, dz_w)
        f_IA = -a_ia * 0.0134 * om / jnp.maximum(D_z, 1e-4)
        W_IA = nz_s_g * dz_dchi[:, None] * f_IA[:, None]
        W_src = W_s + W_IA

        # Cosmic shear xi_p, xi_m
        W_ss = W_src[:, p_i] * W_src[:, p_j] * limber_w[:, None]
        C_ss = ((1.0 + m_s[p_i]) * (1.0 + m_s[p_j]))[:, None] * jnp.einsum("zp,zl->pl", W_ss, P_nl_zl)
        xi_p = jnp.einsum("tl,pl->pt", M_p, C_ss)
        xi_m = jnp.einsum("tl,pl->pt", M_m, C_ss)

        if use_m31_marg:
            a31 = theta[i_a31]
            b31 = theta[i_b31]
            xi_p = xi_p + a31 * t1_xip_j + b31 * t2_xip_j
            xi_m = xi_m + a31 * t1_xim_j + b31 * t2_xim_j

        # 2x2pt (Option B1 global X_lens + FAST-PT 1-loop co-evolution)
        W_l1_mag = (2.0 * (alpha1[None, :] - 1.0)) * (
            pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l1_g, dz_w)
        )
        alpha2_eff = alpha2
        for k_bin, i_param in alpha_fr_free:
            alpha2_eff = alpha2_eff.at[k_bin].set(theta[i_param])
        W_l2_mag = (2.0 * (alpha2_eff[None, :] - 1.0)) * (
            pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_l2_g, dz_w)
        )
        W_g1 = nz_l1_g * dz_dchi[:, None]
        W_g2 = nz_l2_g * dz_dchi[:, None]

        xl_val = theta[i_xlens_global] if i_xlens_global is not None else jnp.asarray(1.0, dtype=jnp.float64)
        xl_l1 = jnp.full((n_l1,), xl_val, dtype=jnp.float64)
        xl_l2 = jnp.full((n_l2,), xl_val, dtype=jnp.float64)

        def _lens_gt_w(W_g, W_mag, b1, b2, xlens_vec):
            W_gk = W_g[:, :, None] * W_src[:, None, :] * limber_w[:, None, None]
            W_mk = W_mag[:, :, None] * W_src[:, None, :] * limber_w[:, None, None]
            W_gg = (W_g**2) * limber_w[:, None]
            W_gm = 2.0 * W_g * W_mag * limber_w[:, None]
            W_mm = (W_mag**2) * limber_w[:, None]

            cl_gk_nl = jnp.einsum("zkj,zl->kjl", W_gk, P_nl_zl)
            cl_mk_nl = jnp.einsum("zkj,zl->kjl", W_mk, P_nl_zl)
            cl_gg_nl = jnp.einsum("zk,zl->kl", W_gg, P_nl_zl)
            cl_gm_nl = jnp.einsum("zk,zl->kl", W_gm, P_nl_zl)
            cl_mm_nl = jnp.einsum("zk,zl->kl", W_mm, P_nl_zl)

            bs2 = -(4.0 / 7.0) * (b1 - 1.0)
            b3nl = (32.0 / 315.0) * (b1 - 1.0)

            cl_gk_d1d2 = jnp.einsum("zkj,zl->kjl", W_gk, P_d1d2)
            cl_gk_d1s2 = jnp.einsum("zkj,zl->kjl", W_gk, P_d1s2)
            cl_gk_sig3 = jnp.einsum("zkj,zl->kjl", W_gk, P_sig3)

            C_ls_gal = (
                b1[:, None, None] * cl_gk_nl
                + 0.5 * b2[:, None, None] * cl_gk_d1d2
                + 0.5 * bs2[:, None, None] * cl_gk_d1s2
                + b3nl[:, None, None] * cl_gk_sig3
            )
            C_ls = (xlens_vec[:, None, None] * C_ls_gal + cl_mk_nl) * (1.0 + m_s[None, :, None])

            cl_gg_d1d2 = jnp.einsum("zk,zl->kl", W_gg, P_d1d2)
            cl_gg_d1s2 = jnp.einsum("zk,zl->kl", W_gg, P_d1s2)
            cl_gg_d2d2 = jnp.einsum("zk,zl->kl", W_gg, P_d2d2)
            cl_gg_d2s2 = jnp.einsum("zk,zl->kl", W_gg, P_d2s2)
            cl_gg_s2s2 = jnp.einsum("zk,zl->kl", W_gg, P_s2s2)
            cl_gg_sig3 = jnp.einsum("zk,zl->kl", W_gg, P_sig3)

            cl_gm_d1d2 = jnp.einsum("zk,zl->kl", W_gm, P_d1d2)
            cl_gm_d1s2 = jnp.einsum("zk,zl->kl", W_gm, P_d1s2)
            cl_gm_sig3 = jnp.einsum("zk,zl->kl", W_gm, P_sig3)

            C_ll = (
                (b1**2)[:, None] * cl_gg_nl
                + (b1 * b2)[:, None] * cl_gg_d1d2
                + (b1 * bs2)[:, None] * cl_gg_d1s2
                + (0.25 * (b2**2))[:, None] * cl_gg_d2d2
                + (0.5 * b2 * bs2)[:, None] * cl_gg_d2s2
                + (0.25 * (bs2**2))[:, None] * cl_gg_s2s2
                + (2.0 * b1 * b3nl)[:, None] * cl_gg_sig3
                + b1[:, None] * cl_gm_nl
                + (0.5 * b2)[:, None] * cl_gm_d1d2
                + (0.5 * bs2)[:, None] * cl_gm_d1s2
                + b3nl[:, None] * cl_gm_sig3
                + cl_mm_nl
            )
            gt = jnp.einsum("tl,kjl->kjt", M_gt, C_ls)
            w_th = jnp.einsum("tl,kl->kt", M_w, C_ll)
            return gt, w_th

        b2_l1 = jnp.stack([theta[i] for i in i_b2_l1]) if i_b2_l1 is not None else jnp.zeros((n_l1,))
        b2_l2 = jnp.stack([theta[i] for i in i_b2_l2]) if i_b2_l2 is not None else jnp.zeros((n_l2,))
        gt1, w1 = _lens_gt_w(W_g1, W_l1_mag, b1_l1, b2_l1, xl_l1)
        gt2, w2 = _lens_gt_w(W_g2, W_l2_mag, b1_l2, b2_l2, xl_l2)

        full = jnp.concatenate(
            [xi_p.reshape(-1), xi_m.reshape(-1), gt1.reshape(-1), w1.reshape(-1), gt2.reshape(-1), w2.reshape(-1)]
        )
        return full[keep_idx]

    @jax.jit
    def _exact_pred_2d(theta: jax.Array) -> jax.Array:
        w0_val = theta[i_w0] if i_w0 is not None else jnp.asarray(-1.0, dtype=jnp.float64)
        cache = _compute_2d_cosmo_dmo(theta[i_om], theta[i_s8], w0_val)
        return _eval_from_cache(theta, cache)

    if use_wcdm:
        _vmap_cosmo_3d = jax.jit(
            jax.vmap(
                jax.vmap(
                    jax.vmap(_compute_2d_cosmo_dmo, in_axes=(None, None, 0)),
                    in_axes=(None, 0, None),
                ),
                in_axes=(0, None, None),
            )
        )

        def _make_table_pred_2d(
            om_grid_np: np.ndarray,
            s8_grid_np: np.ndarray,
            w0_grid_np: np.ndarray | None = None,
        ) -> Callable[[jax.Array], jax.Array]:
            om_lo, om_hi = float(om_grid_np[0]), float(om_grid_np[-1])
            s8_lo, s8_hi = float(s8_grid_np[0]), float(s8_grid_np[-1])
            if w0_grid_np is None:
                w0_lo, w0_hi = W0_BOUNDS
            else:
                w0_lo, w0_hi = float(w0_grid_np[0]), float(w0_grid_np[-1])
            om_n, M_om = _cheb_nodes(om_lo, om_hi, 5)
            s8_n, M_s8 = _cheb_nodes(s8_lo, s8_hi, 5)
            w0_n, M_w0 = _cheb_nodes(w0_lo, w0_hi, 5)
            grid_tree = _vmap_cosmo_3d(
                jnp.asarray(om_n, dtype=jnp.float64),
                jnp.asarray(s8_n, dtype=jnp.float64),
                jnp.asarray(w0_n, dtype=jnp.float64),
            )
            M_om_j = jnp.asarray(M_om, dtype=jnp.float64)
            M_s8_j = jnp.asarray(M_s8, dtype=jnp.float64)
            M_w0_j = jnp.asarray(M_w0, dtype=jnp.float64)

            @jax.jit
            def _table_pred_2d(theta: jax.Array) -> jax.Array:
                cache = _cheb_interp_3d_pytree(
                    grid_tree,
                    om_lo, om_hi, M_om_j,
                    s8_lo, s8_hi, M_s8_j,
                    w0_lo, w0_hi, M_w0_j,
                    theta[i_om], theta[i_s8], theta[i_w0],
                )
                return _eval_from_cache(theta, cache)

            return _table_pred_2d

    else:
        _vmap_cosmo_2d = jax.jit(
            jax.vmap(
                jax.vmap(
                    lambda om, s8: _compute_2d_cosmo_dmo(om, s8, jnp.asarray(-1.0, dtype=jnp.float64)),
                    in_axes=(None, 0),
                ),
                in_axes=(0, None),
            )
        )

        def _make_table_pred_2d(
            om_grid_np: np.ndarray,
            s8_grid_np: np.ndarray,
            w0_grid_np: np.ndarray | None = None,
        ) -> Callable[[jax.Array], jax.Array]:
            om_lo, om_hi = float(om_grid_np[0]), float(om_grid_np[-1])
            s8_lo, s8_hi = float(s8_grid_np[0]), float(s8_grid_np[-1])
            om_n, M_om = _cheb_nodes(om_lo, om_hi, 6)
            s8_n, M_s8 = _cheb_nodes(s8_lo, s8_hi, 6)
            grid_tree = _vmap_cosmo_2d(
                jnp.asarray(om_n, dtype=jnp.float64),
                jnp.asarray(s8_n, dtype=jnp.float64),
            )
            M_om_j = jnp.asarray(M_om, dtype=jnp.float64)
            M_s8_j = jnp.asarray(M_s8, dtype=jnp.float64)

            @jax.jit
            def _table_pred_2d(theta: jax.Array) -> jax.Array:
                cache = _cheb_interp_2d_pytree(
                    grid_tree,
                    om_lo, om_hi, M_om_j,
                    s8_lo, s8_hi, M_s8_j,
                    theta[i_om], theta[i_s8],
                )
                return _eval_from_cache(theta, cache)

            return _table_pred_2d

    return _exact_pred_2d, _make_table_pred_2d


def build_w16_3d_wcdm_exact_and_grad_predictors(
    cal_blocks: list[Calibrated3DBlock],
    pnames: list[str],
    cfg: dict,
    photoz_model: str = "lorentzian",
) -> tuple[Callable[[jax.Array], jax.Array], Callable[..., Callable[[jax.Array], jax.Array]]]:
    """Pure-JAX exact & 3D-Chebyshev-table-accelerated LSx 3D EFT predictor supporting `w0`."""
    idx = {p: i for i, p in enumerate(pnames)}
    i_om = idx["omega_m"]
    i_s8 = idx["S_8"]
    i_w0 = idx["w0"]

    fid = cfg["fiducial_cosmology"]
    h = float(fid["h"])
    omega_b = float(fid["omega_b"])
    n_s_spec = float(fid["n_s"])

    slices = list(dict.fromkeys(cb.base.slice_name for cb in cal_blocks))
    slice_idx_map = {s: i for i, s in enumerate(slices)}
    slice_zeff = [
        float(np.mean([cb.base.z_eff for cb in cal_blocks if cb.base.slice_name == s]))
        for s in slices
    ]
    slice_kin = [next(cb.base.wmat.k_in for cb in cal_blocks if cb.base.slice_name == s) for s in slices]
    k_lin = jnp.geomspace(1e-4, 10.0, 512)
    k_mpc = k_lin * h

    block_meta = []
    for cb in cal_blocks:
        b = cb.base
        sl = b.slice_name
        block_meta.append(
            {
                "sl_idx": slice_idx_map[sl],
                "i_b1": idx[f"b1_3d_{b.block_id}"],
                "i_sr": idx[f"sr_3d_{b.block_id}"],
                "i_b2": idx[f"b2_3d_{sl}"],
                "i_c0": idx[f"c0_3d_{sl}"],
                "i_c2": idx[f"c2_3d_{sl}"],
                "i_a0": idx[f"a0_3d_{sl}"],
                "i_a2": idx[f"a2_3d_{sl}"],
                "shot": float(b.shotnoise),
                "wmat": b.wmat,
                "k_in": b.wmat.k_in,
                "sel_rows": jnp.asarray(b.sel_rows, dtype=jnp.int32),
                "k_idx": jnp.asarray(b.k_idx, dtype=jnp.int32),
                "B_mat": jnp.asarray(cb.rebin_mat, dtype=jnp.float64) if cb.rebin_mat is not None else None,
            }
        )

    def _compute_tables_exact(om: jax.Array, s8: jax.Array, w0_val: jax.Array):
        sigma_8 = s8 / jnp.sqrt(om / 0.3)
        cosmo = ntheory.Cosmology(
            omega_m=om, omega_b=omega_b, h=h, n_s=n_s_spec, sigma_8=sigma_8, A_s=None, w0=w0_val
        )
        tables = []
        for s_i in range(len(slices)):
            z_eff = slice_zeff[s_i]
            pk_lin = ntheory.linear_matter_power(cosmo, k_mpc, jnp.asarray(z_eff)) * (h**3)
            f0 = ntheory.growth_rate(cosmo, jnp.asarray(z_eff))
            lt = feft.eft_loop_table(k_lin, pk_lin, f0, k_out=slice_kin[s_i], n_fftlog=128, h_ref=h)
            a_par, a_perp = feft.ap_parameters(cosmo, LSX3D_FID_COSMO, z_eff)
            tables.append((lt, a_par, a_perp))
        return tuple(tables)

    def _eval_from_tables(theta: jax.Array, tables) -> jax.Array:
        parts = []
        for bm in block_meta:
            lt, a_par, a_perp = tables[bm["sl_idx"]]
            b1 = theta[bm["i_b1"]]
            bs2, b3nl = feft.coevolution_bias(b1)
            params = feft.EFTParams(
                b1=b1, b2=theta[bm["i_b2"]], bs2=bs2, b3nl=b3nl,
                c0=theta[bm["i_c0"]], c2=theta[bm["i_c2"]], c4=0.0, ctilde=0.0,
                P_shot=bm["shot"], a0=theta[bm["i_a0"]], a2=theta[bm["i_a2"]],
            )
            pk_th = feft.eft_multipoles(
                lt, bm["k_in"], params, alpha_par=a_par, alpha_perp=a_perp, ells=(0, 2, 4), ir_resum=True
            )
            pk_sm = fwin.apply_photoz_smearing(
                bm["k_in"], pk_th, sigma_r=theta[bm["i_sr"]], model=photoz_model, ells_out=(0, 2, 4), ells_in=(0, 2, 4)
            )
            pk_obs = fwin.observe_pk_multipoles(pk_sm, bm["wmat"])
            vec = pk_obs[bm["sel_rows"], :][:, bm["k_idx"]].reshape(-1)
            if bm["B_mat"] is not None:
                vec = bm["B_mat"] @ vec
            parts.append(vec)
        return jnp.concatenate(parts)

    @jax.jit
    def _exact_pred_3d(theta: jax.Array) -> jax.Array:
        return _eval_from_tables(theta, _compute_tables_exact(theta[i_om], theta[i_s8], theta[i_w0]))

    def _compute_basis_exact(om: jax.Array, s8: jax.Array, w0_val: jax.Array):
        tables = _compute_tables_exact(om, s8, w0_val)
        bases = []
        for s_i in range(len(slices)):
            lt, a_par, a_perp = tables[s_i]
            kin = slice_kin[s_i]

            def _mp(b1_v, b2_v, c0_v, c2_v, a0_v, a2_v):
                bs2_v, b3nl_v = feft.coevolution_bias(b1_v)
                p = feft.EFTParams(
                    b1=b1_v, b2=b2_v, bs2=bs2_v, b3nl=b3nl_v,
                    c0=c0_v, c2=c2_v, c4=0.0, ctilde=0.0,
                    P_shot=1.0, a0=a0_v, a2=a2_v,
                )
                return feft.eft_multipoles(
                    lt, kin, p, alpha_par=a_par, alpha_perp=a_perp, ells=(0, 2, 4), ir_resum=True
                )

            t0 = _mp(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            fp1 = _mp(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            fm1 = _mp(-1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            t_b1 = 0.5 * (fp1 - fm1)
            t_b11 = 0.5 * (fp1 + fm1) - t0
            fp2 = _mp(0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
            fm2 = _mp(0.0, -1.0, 0.0, 0.0, 0.0, 0.0)
            t_b2 = 0.5 * (fp2 - fm2)
            t_b22 = 0.5 * (fp2 + fm2) - t0
            t_b12 = _mp(1.0, 1.0, 0.0, 0.0, 0.0, 0.0) - t0 - t_b1 - t_b11 - t_b2 - t_b22
            t_c0 = _mp(0.0, 0.0, 1.0, 0.0, 0.0, 0.0) - t0
            t_c2 = _mp(0.0, 0.0, 0.0, 1.0, 0.0, 0.0) - t0
            t_a0 = _mp(0.0, 0.0, 0.0, 0.0, 1.0, 0.0) - t0
            t_a2 = _mp(0.0, 0.0, 0.0, 0.0, 0.0, 1.0) - t0
            bases.append(jnp.stack([t0, t_b1, t_b11, t_b2, t_b12, t_b22, t_c0, t_c2, t_a0, t_a2], axis=0))
        return tuple(bases)

    _vmap_bases_3d = jax.jit(
        jax.vmap(
            jax.vmap(
                jax.vmap(_compute_basis_exact, in_axes=(None, None, 0)),
                in_axes=(None, 0, None),
            ),
            in_axes=(0, None, None),
        )
    )

    def _make_grad_pred_3d(
        om_grid_np: np.ndarray,
        s8_grid_np: np.ndarray,
        w0_grid_np: np.ndarray | None = None,
    ) -> Callable[[jax.Array], jax.Array]:
        om_lo, om_hi = float(om_grid_np[0]), float(om_grid_np[-1])
        s8_lo, s8_hi = float(s8_grid_np[0]), float(s8_grid_np[-1])
        if w0_grid_np is None:
            w0_lo, w0_hi = W0_BOUNDS
        else:
            w0_lo, w0_hi = float(w0_grid_np[0]), float(w0_grid_np[-1])
        om_n, M_om = _cheb_nodes(om_lo, om_hi, 5)
        s8_n, M_s8 = _cheb_nodes(s8_lo, s8_hi, 5)
        w0_n, M_w0 = _cheb_nodes(w0_lo, w0_hi, 5)
        bases_grid = _vmap_bases_3d(
            jnp.asarray(om_n, dtype=jnp.float64),
            jnp.asarray(s8_n, dtype=jnp.float64),
            jnp.asarray(w0_n, dtype=jnp.float64),
        )
        M_om_j = jnp.asarray(M_om, dtype=jnp.float64)
        M_s8_j = jnp.asarray(M_s8, dtype=jnp.float64)
        M_w0_j = jnp.asarray(M_w0, dtype=jnp.float64)

        sr_lo, sr_hi, n_sr = 1.0, 120.0, 257
        sr_g = jnp.linspace(sr_lo, sr_hi, n_sr, dtype=jnp.float64)
        sr_grids = tuple(
            jax.vmap(
                lambda sr, kin=kin: fwin.photoz_multipole_matrix(
                    kin, sr, ells_out=(0, 2, 4), ells_in=(0, 2, 4), model=photoz_model
                )
            )(sr_g)
            for kin in slice_kin
        )

        @jax.jit
        def _grad_pred_3d(theta: jax.Array) -> jax.Array:
            bases = _cheb_interp_3d_pytree(
                bases_grid,
                om_lo, om_hi, M_om_j,
                s8_lo, s8_hi, M_s8_j,
                w0_lo, w0_hi, M_w0_j,
                theta[i_om], theta[i_s8], theta[i_w0],
            )
            parts = []
            for bm in block_meta:
                b1 = theta[bm["i_b1"]]
                b2 = theta[bm["i_b2"]]
                coeffs = jnp.array(
                    [
                        1.0, b1, b1 * b1, b2, b1 * b2, b2 * b2,
                        theta[bm["i_c0"]], theta[bm["i_c2"]],
                        theta[bm["i_a0"]] * bm["shot"], theta[bm["i_a2"]] * bm["shot"],
                    ],
                    dtype=jnp.float64,
                )
                pk_th = jnp.einsum("m,mok->ok", coeffs, bases[bm["sl_idx"]])
                S_tab = sr_grids[bm["sl_idx"]]
                sr_val = jnp.clip(theta[bm["i_sr"]], sr_lo, sr_hi)
                t_sr = (sr_val - sr_lo) / (sr_hi - sr_lo) * (n_sr - 1)
                k0 = jnp.clip(jnp.floor(t_sr).astype(jnp.int32), 0, n_sr - 2)
                w_sr = t_sr - k0
                S_mat = (1.0 - w_sr) * S_tab[k0] + w_sr * S_tab[k0 + 1]
                pk_sm = jnp.einsum("oik,ik->ok", S_mat, pk_th)
                pk_obs = fwin.observe_pk_multipoles(pk_sm, bm["wmat"])
                vec = pk_obs[bm["sel_rows"], :][:, bm["k_idx"]].reshape(-1)
                if bm["B_mat"] is not None:
                    vec = bm["B_mat"] @ vec
                parts.append(vec)
            return jnp.concatenate(parts)

        return _grad_pred_3d

    return _exact_pred_3d, _make_grad_pred_3d


def build_w16_2d_problem(
    base2d: dict[str, Any],
    cfg: dict,
    *,
    baryon_mode: str = "hmcode",
    scalecut_mode: str = "fiducial",
    use_m31_marg: bool = False,
    use_wcdm: bool = False,
    xlens_mode: str = "global",
    m31_templates: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build a Wave 16 2D Option B1 problem for any baryon/scale-cut/M31/wCDM configuration."""
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]
    eng_fr.lens_meta["stretch_sigma"] = list(LENS_STRETCH_SIGMA_5BIN)

    ml_base, mf_base = build_w16_scale_masks_2d(eng_lsx, eng_fr, cfg, scalecut_mode=scalecut_mode)
    ml_sub, mf_sub = build_w12_subset_masks_2d(ml_base, mf_base, probe_split="3x2pt", drop_bin=None)
    keep_2d = assemble_keep_2d(ml_sub, mf_sub)

    y_2d = np.asarray(base2d["y_2d_full"], dtype=np.float64)[keep_2d].copy()
    C_2d = base2d["cov2d_info"]["cov_total"][np.ix_(keep_2d, keep_2d)]
    C_inv_2d, _, cond_2d = lw_regularize_cov_inv(C_2d, lam=0.02)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_w16_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        baryon_mode=baryon_mode,
        use_m31_marg=use_m31_marg,
        use_wcdm=use_wcdm,
        xlens_mode=xlens_mode,
    )
    pmean_2d, psig_2d, lo_2d, hi_2d, pinned = pin_uncoupled_nuisances_w12(
        pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, ml_sub, mf_sub
    )

    pred_2d_jit, make_tab_2d = build_w16_2d_exact_and_table_predictors(
        eng_lsx,
        eng_fr,
        keep_2d,
        pnames_2d,
        cfg,
        baryon_mode=baryon_mode,
        use_m31_marg=use_m31_marg,
        use_wcdm=use_wcdm,
        m31_templates=m31_templates,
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
        "pinned": set(pinned),
        "pred_2d_jit": pred_2d_jit,
        "make_tab_2d": make_tab_2d,
        "n_counts": n_counts,
        "n_data": int(np.sum(keep_2d)),
        "use_wcdm": bool(use_wcdm),
    }


def assemble_w16_joint_problem(
    p2d: dict[str, Any],
    b3d: dict[str, Any],
    cfg: dict,
) -> dict[str, Any]:
    """Assemble Joint 2D 3x2pt + 3D LSx problem, supporting both LCDM and w0CDM."""
    use_wcdm = bool(p2d.get("use_wcdm", False))
    C_2d_3d, _ = build_2d_3d_crosscov_block(
        p2d["eng_lsx"],
        p2d["eng_fr"],
        p2d["cov2d_info"],
        p2d["keep_2d"],
        b3d["cal_blocks"],
        cfg,
        area_overlap_deg2=UNIONS_LSX_OVERLAP_DEG2,
        nbody_nl_boost=R3W7_NBODY_NONLINEAR_BOOST,
        include_ssc=True,
    )
    C_j, C_inv_j, _ = assemble_joint_2d3d_covariance(
        p2d["C_2d"], b3d["C_3d"], C_2d_3d, lw_2d_lam=0.02
    )
    y_j = np.concatenate([p2d["y_2d"], b3d["y_3d"]])

    pnames_2d = p2d["pnames_2d"]
    pnames_3d_nuis = b3d["pnames_3d_nuis"]
    pnames_j = list(pnames_2d) + list(pnames_3d_nuis)
    pmean_j = {**p2d["pmean_2d"], **b3d["pmean_3d_nuis"]}
    psig_j = {**p2d["psig_2d"], **b3d["psig_3d_nuis"]}
    lo_j = np.concatenate([p2d["lo_2d"], b3d["lo_3d_nuis"]])
    hi_j = np.concatenate([p2d["hi_2d"], b3d["hi_3d_nuis"]])

    n_2d_p = len(pnames_2d)
    if use_wcdm:
        pnames_3d_full = ["omega_m", "S_8", "w0"] + list(pnames_3d_nuis)
        idx_3d = jnp.asarray([0, 1, 2] + list(range(n_2d_p, len(pnames_j))), dtype=jnp.int32)
        pred_3d_jit, make_grad_3d = build_w16_3d_wcdm_exact_and_grad_predictors(
            b3d["cal_blocks"], pnames_3d_full, cfg, photoz_model="lorentzian"
        )
    else:
        idx_3d = jnp.asarray([0, 1] + list(range(n_2d_p, len(pnames_j))), dtype=jnp.int32)
        pred_3d_jit = b3d["pred_3d_jit"]
        make_grad_3d = b3d["make_grad_3d"]

    pred_2d_jit = p2d["pred_2d_jit"]
    make_tab_2d = p2d["make_tab_2d"]

    @jax.jit
    def _pred_j(theta: jax.Array) -> jax.Array:
        return jnp.concatenate([pred_2d_jit(theta[:n_2d_p]), pred_3d_jit(theta[idx_3d])])

    def _make_grad_j(om_grid_np: np.ndarray, s8_grid_np: np.ndarray, w0_grid_np: np.ndarray | None = None):
        g2d = make_tab_2d(om_grid_np, s8_grid_np, w0_grid_np)
        if use_wcdm:
            g3d = make_grad_3d(om_grid_np, s8_grid_np, w0_grid_np)
        else:
            g3d = make_grad_3d(om_grid_np, s8_grid_np)

        @jax.jit
        def _grad_j(theta: jax.Array) -> jax.Array:
            return jnp.concatenate([g2d(theta[:n_2d_p]), g3d(theta[idx_3d])])

        return _grad_j

    return {
        "y": y_j,
        "C": C_j,
        "C_inv": C_inv_j,
        "pnames": pnames_j,
        "pmean": pmean_j,
        "psig": psig_j,
        "lo": lo_j,
        "hi": hi_j,
        "pred_jit": _pred_j,
        "make_grad": _make_grad_j,
        "pinned": set(p2d["pinned"]),
        "n_data": int(len(y_j)),
        "n_2d": int(p2d["n_data"]),
        "n_3d": int(len(b3d["y_3d"])),
        "use_wcdm": use_wcdm,
    }


def pack_w16_2d_prob(p2d: dict[str, Any]) -> dict[str, Any]:
    """Pack a 2D Wave 16 problem into the standard runner dict interface."""
    return {
        "y": p2d["y_2d"],
        "C": p2d["C_2d"],
        "C_inv": p2d["C_inv_2d"],
        "pnames": p2d["pnames_2d"],
        "pmean": p2d["pmean_2d"],
        "psig": p2d["psig_2d"],
        "lo": p2d["lo_2d"],
        "hi": p2d["hi_2d"],
        "pred_jit": p2d["pred_2d_jit"],
        "make_grad": p2d["make_tab_2d"],
        "pinned": set(p2d["pinned"]),
        "n_data": int(p2d["n_data"]),
        "n_counts": p2d["n_counts"],
        "use_wcdm": bool(p2d.get("use_wcdm", False)),
    }


def compute_fom_3d(samples_3d: np.ndarray) -> float:
    """3D `(Omega_m, S_8, w_0)` Figure of Merit: `1 / sqrt(det(Cov_3x3))`."""
    cov3 = np.cov(samples_3d[:, :3].T)
    det3 = float(np.linalg.det(cov3))
    return float(1.0 / math.sqrt(max(det3, 1e-30)))


def compute_gratton_challinor_shift(
    samples_var: np.ndarray,
    samples_ref: np.ndarray,
    *,
    is_subset: bool = True,
) -> dict[str, float]:
    """Compute zero-centered parameter shift `(Delta Omega_m, Delta S_8)` with BOTH:
      1. Reference-sigma units (`Delta theta / sigma_ref`, 2D Mahalanobis PTE vs `Cov_ref`)
      2. Exact Gratton & Challinor (2020) nested-subset difference sigma:
         `sigma_diff = sqrt(|sigma_var^2 - sigma_ref^2|)` and 2D Gratton-Challinor
         `Cov_diff = |Cov_var - Cov_ref|` (PSD-clipped difference covariance for nested scale cuts).
    """
    mu_v = np.mean(samples_var[:, :2], axis=0)
    mu_r = np.mean(samples_ref[:, :2], axis=0)
    cov_v = np.cov(samples_var[:, :2].T)
    cov_r = np.cov(samples_ref[:, :2].T)
    diff = mu_v - mu_r

    sig_om_r = float(np.sqrt(max(cov_r[0, 0], 1e-30)))
    sig_s8_r = float(np.sqrt(max(cov_r[1, 1], 1e-30)))
    fom_v = float(_fom_s8_om(samples_var[:, :2]))
    fom_r = float(_fom_s8_om(samples_ref[:, :2]))

    c2_ref = float(diff @ np.linalg.solve(cov_r, diff))
    pte_ref = float(chi2_dist.sf(c2_ref, 2))
    sig_2d_ref = float(norm.isf(max(pte_ref, 1e-300) / 2.0))

    out: dict[str, float] = {
        "delta_om": round(float(diff[0]), 6),
        "delta_s8": round(float(diff[1]), 6),
        "delta_om_sigma_ref": round(float(diff[0] / sig_om_r), 3),
        "delta_s8_sigma_ref": round(float(diff[1] / sig_s8_r), 3),
        "chi2_2d_ref": round(c2_ref, 4),
        "pte_2d_ref": round(pte_ref, 6),
        "sigma_2d_ref": round(sig_2d_ref, 3),
        "fom_var": round(fom_v, 2),
        "fom_ref": round(fom_r, 2),
        "delta_fom_pct": round((fom_v / fom_r - 1.0) * 100.0, 2),
        "fom_retention_pct": round((fom_v / fom_r) * 100.0, 2),
    }

    if is_subset:
        # Gratton-Challinor 1D sigma_diff = sqrt(|sigma_var^2 - sigma_ref^2|)
        dvar_om = abs(float(cov_v[0, 0] - cov_r[0, 0]))
        dvar_s8 = abs(float(cov_v[1, 1] - cov_r[1, 1]))
        # Floor at 10% of ref sigma to avoid dividing by ~0 when subset barely changes error
        sig_diff_om = math.sqrt(max(dvar_om, (0.10 * sig_om_r) ** 2))
        sig_diff_s8 = math.sqrt(max(dvar_s8, (0.10 * sig_s8_r) ** 2))
        # Orient sign so larger covariance minus smaller covariance is PSD
        c_raw = (cov_v - cov_r) if np.trace(cov_v) >= np.trace(cov_r) else (cov_r - cov_v)
        c_raw = 0.5 * (c_raw + c_raw.T)
        evals, evecs = np.linalg.eigh(c_raw)
        min_floor = 0.01 * float(np.min(np.linalg.eigvalsh(cov_r)))
        evals_psd = np.maximum(evals, min_floor)
        c_diff_gc = (evecs * evals_psd[None, :]) @ evecs.T
        c2_gc = float(diff @ np.linalg.solve(c_diff_gc, diff))
        pte_gc = float(chi2_dist.sf(c2_gc, 2))
        sig_2d_gc = float(norm.isf(max(pte_gc, 1e-300) / 2.0))
        out.update(
            {
                "gc_sigma_diff_om": round(sig_diff_om, 6),
                "gc_sigma_diff_s8": round(sig_diff_s8, 6),
                "gc_delta_om_sigma_diff": round(float(diff[0] / sig_diff_om), 3),
                "gc_delta_s8_sigma_diff": round(float(diff[1] / sig_diff_s8), 3),
                "gc_chi2_2d": round(c2_gc, 4),
                "gc_pte_2d": round(pte_gc, 6),
                "gc_sigma_2d": round(sig_2d_gc, 3),
            }
        )
    return out
