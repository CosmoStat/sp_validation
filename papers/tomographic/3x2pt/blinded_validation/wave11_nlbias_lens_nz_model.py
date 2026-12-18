#!/usr/bin/env python3
"""River 4 Wave 11: Exact 1-Loop Eulerian Nonlinear/Tidal Galaxy Bias, 2x2pt Scale Cuts,
and Lens Photo-z Shift + Stretch (`dz_L`, `sz_L`) Forward Model for 5-Bin `L5_unwise_bright`.

Bridges River 2 Wave 7's exact FAST-PT 1-loop Eulerian bias model (`narcissus.cosmology.spectra.one_loop_pk`)
directly onto the frozen re-blinded 5-bin `L5_unwise_bright` hybrid-cov Joint `LSx 3D + UNIONS 3x2pt`
data vector (`blind_sha256 = b82796449dfc760e`).

Bias ladder (`bias_mode`):
  - `w10_phenom`: Exact Wave 10 phenomenological loop reference (reproduces Wave 10 fiducial).
  - `linear_b1_only`: Linear bias `b_1` only on all lens bins (`b_2 = b_s2 = b_3nl = b_k2 = 0`).
  - `nl_b1_b2_coev`: Exact FAST-PT 1-loop `b_1 + b_2` with co-evolution
      `b_s2 = -4/7 (b_1 - 1)`, `b_3nl = 32/315 (b_1 - 1)`.
  - `nl_b1_b2_free_bs2`: Exact FAST-PT 1-loop `b_1 + b_2 + free dbs2` (`b_s2 = b_s2_coev + dbs2`),
      with co-evolution `b_3nl = 32/315 (b_1 - 1)`.
  - `nl_b1_b2_bk2`: Exact FAST-PT 1-loop `b_1 + b_2 + free b_k2` (`k^2 P_lin` counterterm in Mpc^2),
      with co-evolution `b_s2`, `b_3nl`.

Lens photo-z shift + stretch (`lens_nz_mode`):
  - `fixed`: `dz_L = 0`, `sz_L = 1` pinned on `frostz` `L1-L5`.
  - `dz_only`: SOM/WZ-calibrated `dz_L` priors (`dz_sigma_total`), `sz_L = 1` fixed.
  - `dz_stretch`: SOM/WZ `dz_L` + width stretch `sz_L ~ N(1.0, sigma_stretch_total^2)`.
  - `dz_stretch_2x`: 2x inflated `dz_L` and `sz_L` prior widths.

SOM-calibrated 5-bin stretch priors (`sigma_stretch_total`):
  - L1-L4: `[0.1945, 0.2276, 0.2423, 0.2455]` from `wave10_frostz_som_nz.json` (`opt_4bin_strat_q70`)
  - L5:    `0.0903` from `wave12_l5_bright_som_nz_and_alpha.json` (`m22p7_snr8_dopt15_q70`)
"""

from __future__ import annotations

import json
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def ensure_narcissus_compat() -> None:
    """Ensure `narcissus.theory` and `narcissus.fullshape.eft.coevolution_bias` resolve cleanly
    under the `narcissus.cosmology` subpackage layout."""
    import narcissus

    if not hasattr(narcissus, "theory"):
        from narcissus.cosmology import theory as _ctheory

        narcissus.theory = _ctheory

    from narcissus.fullshape import eft as _feft

    if not hasattr(_feft, "coevolution_bias"):
        from narcissus.cosmology.spectra import coevolution_bias as _coev

        _feft.coevolution_bias = _coev


ensure_narcissus_compat()

from narcissus import theory as ntheory  # noqa: E402
from narcissus.cosmology import spectra as nspectra  # noqa: E402

from exact_nonlinear_sampler import (  # noqa: E402
    _cheb_interp_3d_pytree,
    _cheb_nodes,
    _shift_nz_jax,
)
from theory_3x2pt import ThreeByTwoEngine, baryon_suppression  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask  # noqa: E402
from wave10_systematics_templates import PAIRS_SS  # noqa: E402

VALID_BIAS_MODES: tuple[str, ...] = (
    "w10_phenom",
    "linear_b1_only",
    "nl_b1_b2_coev",
    "nl_b1_b2_free_bs2",
    "nl_b1_b2_bk2",
)
VALID_LENS_NZ_MODES: tuple[str, ...] = (
    "fixed",
    "dz_only",
    "dz_stretch",
    "dz_stretch_2x",
)

# SOM-calibrated lens width-stretch uncertainties (L1-L4: wave10_frostz_som_nz.json; L5: wave12_l5_bright_som_nz_and_alpha.json)
LENS_STRETCH_SIGMA_5BIN: tuple[float, ...] = (0.1945, 0.2276, 0.2423, 0.2455, 0.0903)


def _shift_stretch_nz_jax(
    z_in: jax.Array,
    nz_in: jax.Array,
    dz: jax.Array,
    sz: jax.Array,
    z_mean: jax.Array,
    z_out: jax.Array,
) -> jax.Array:
    """Pure-JAX differentiable lens n(z) shift + width-stretch normalized on `z_out`.

    Maps `n'_k(z) proportional to n_k((z - z_mean_k - dz_k) / sz_k + z_mean_k)`.
    At `dz_k = 0, sz_k = 1`, reduces identically to `n_k(z)`.
    """

    def _one(nz_col, d, s, zm):
        z_q = (z_out - zm - d) / jnp.maximum(s, 0.2) + zm
        vals = jnp.interp(z_q, z_in, nz_col, left=0.0, right=0.0)
        vals = jnp.maximum(vals, 0.0)
        norm = jnp.trapezoid(vals, z_out)
        return vals / jnp.maximum(norm, 1e-12)

    return jax.vmap(_one, in_axes=(1, 0, 0, 0), out_axes=1)(nz_in, dz, sz, z_mean)


def build_w11_scale_masks_2d(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    r_min_gg_mpch: float = 8.0,
    r_min_gk_mpch: float = 6.0,
    theta_max_lens_arcmin: float = 100.0,
    cs_scale_factor: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 2D scale-cut masks at arbitrary `(r_min_gg_mpch, r_min_gk_mpch)` for `L1-L5` + `LSx`."""
    cfg_eff = cfg
    if cs_scale_factor != 1.0:
        cfg_eff = json.loads(json.dumps(cfg))
        sc = cfg_eff["scale_cuts"]["cosmic_shear"]
        sc["xi_plus_min_arcmin"] = float(sc["xi_plus_min_arcmin"]) * float(cs_scale_factor)
        sc["xi_minus_min_arcmin"] = float(sc["xi_minus_min_arcmin"]) * float(cs_scale_factor)

    masks_lsx = build_custom_scale_mask(
        eng_lsx.theta_arcmin,
        eng_lsx.lens_meta["z_means"],
        cfg_eff,
        float(r_min_gg_mpch),
        float(r_min_gk_mpch),
        float(theta_max_lens_arcmin),
    )
    masks_fr = build_custom_scale_mask(
        eng_fr.theta_arcmin,
        eng_fr.lens_meta["z_means"],
        cfg_eff,
        float(r_min_gg_mpch),
        float(r_min_gk_mpch),
        float(theta_max_lens_arcmin),
    )
    masks_lsx_no_w = {**masks_lsx, "w": np.zeros_like(masks_lsx["w"], dtype=bool)}
    return masks_lsx_no_w, masks_fr


def build_w11_2d_param_spec(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    bias_mode: str = "nl_b1_b2_coev",
    b2_prior_scale: float = 1.0,
    lens_nz_mode: str = "dz_only",
    marg_alpha_fr_bins: tuple[int, ...] = (),
    log10_T_AGN_prior: tuple[float, float, float, float] | None = None,
) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Build 2D parameter specification for Wave 11 bias ladder and lens photo-z shift/stretch."""
    if bias_mode not in VALID_BIAS_MODES:
        raise ValueError(f"Unknown bias_mode={bias_mode!r}; expected one of {VALID_BIAS_MODES}")
    if lens_nz_mode not in VALID_LENS_NZ_MODES:
        raise ValueError(f"Unknown lens_nz_mode={lens_nz_mode!r}; expected one of {VALID_LENS_NZ_MODES}")

    fid = cfg["fiducial_cosmology"]
    src_bins = cfg["survey"]["source_bins"]
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])

    if log10_T_AGN_prior is None:
        t_mean, t_sig, t_lo, t_hi = float(fid["log10_T_AGN"]), 0.35, 7.3, 8.3
    else:
        t_mean, t_sig, t_lo, t_hi = [float(x) for x in log10_T_AGN_prior]

    pnames: list[str] = ["omega_m", "S_8", "A_IA", "log10_T_AGN"]
    p_mean: dict[str, float] = {
        "omega_m": float(fid["omega_m"]),
        "S_8": float(fid["S_8"]),
        "A_IA": 0.0,
        "log10_T_AGN": t_mean,
    }
    p_sig: dict[str, float] = {
        "omega_m": 0.5,
        "S_8": 0.5,
        "A_IA": 2.0,
        "log10_T_AGN": t_sig,
    }
    lo: list[float] = [0.15, 0.50, -4.0, t_lo]
    hi: list[float] = [0.55, 1.15, 4.0, t_hi]

    for i in range(4):
        pnames.append(f"m_{i}")
        p_mean[f"m_{i}"] = float(src_bins[i]["m_prior_mean"])
        p_sig[f"m_{i}"] = float(src_bins[i]["m_prior_sigma"])
        lo.append(-0.15)
        hi.append(0.15)
    for i in range(4):
        pnames.append(f"dz_s_{i}")
        p_mean[f"dz_s_{i}"] = 0.0
        p_sig[f"dz_s_{i}"] = float(src_bins[i]["dz_prior_sigma"])
        lo.append(-0.30)
        hi.append(0.30)

    has_b2 = bias_mode != "linear_b1_only"
    has_dbs2 = bias_mode == "nl_b1_b2_free_bs2"
    has_bk2 = bias_mode == "nl_b1_b2_bk2"
    b2_sig = 1.5 * float(b2_prior_scale)
    b2_bound = 3.0 if bias_mode == "w10_phenom" else max(4.0, 2.5 * b2_sig)

    for tag, eng, n_l in [("lsx", eng_lsx, n_l1), ("fr", eng_fr, n_l2)]:
        for k in range(n_l):
            pnames.append(f"b1_{tag}_{k}")
            p_mean[f"b1_{tag}_{k}"] = float(eng.lens_meta["b1_fid"][k])
            p_sig[f"b1_{tag}_{k}"] = 2.0
            lo.append(0.5)
            hi.append(3.5)
        if has_b2:
            for k in range(n_l):
                pnames.append(f"b2_{tag}_{k}")
                p_mean[f"b2_{tag}_{k}"] = 0.0
                p_sig[f"b2_{tag}_{k}"] = b2_sig
                lo.append(-b2_bound)
                hi.append(b2_bound)
        if has_dbs2:
            for k in range(n_l):
                pnames.append(f"dbs2_{tag}_{k}")
                p_mean[f"dbs2_{tag}_{k}"] = 0.0
                p_sig[f"dbs2_{tag}_{k}"] = 1.0
                lo.append(-3.0)
                hi.append(3.0)
        if has_bk2:
            for k in range(n_l):
                pnames.append(f"bk2_{tag}_{k}")
                p_mean[f"bk2_{tag}_{k}"] = 0.0
                p_sig[f"bk2_{tag}_{k}"] = 3.0
                lo.append(-8.0)
                hi.append(8.0)

        for k in range(n_l):
            nm = f"dz_{tag}_{k}"
            pnames.append(nm)
            p_mean[nm] = 0.0
            base_dz_sig = float(eng.lens_meta["dz_sigma"][k])
            if tag == "fr" and lens_nz_mode == "fixed":
                p_sig[nm] = 1e-3
                lo.append(-0.01)
                hi.append(0.01)
            elif tag == "fr" and lens_nz_mode == "dz_stretch_2x":
                p_sig[nm] = 2.0 * base_dz_sig
                lo.append(-0.20)
                hi.append(0.20)
            else:
                p_sig[nm] = base_dz_sig
                lo.append(-0.15)
                hi.append(0.15)

        if tag == "fr" and lens_nz_mode in ("dz_stretch", "dz_stretch_2x"):
            s_mult = 2.0 if lens_nz_mode == "dz_stretch_2x" else 1.0
            stretch_sigs = eng.lens_meta.get("stretch_sigma", list(LENS_STRETCH_SIGMA_5BIN))
            for k in range(n_l):
                nm = f"sz_fr_{k}"
                pnames.append(nm)
                p_mean[nm] = 1.0
                p_sig[nm] = s_mult * float(stretch_sigs[k])
                lo.append(0.5)
                hi.append(1.8)

    if marg_alpha_fr_bins:
        a_means = eng_fr.lens_meta["alpha_mag"]
        a_sigs = eng_fr.lens_meta.get("alpha_mag_sigma", [0.2] * n_l2)
        for k in marg_alpha_fr_bins:
            nm = f"alpha_fr_{k}"
            mu_a = float(a_means[k])
            sig_a = float(a_sigs[k])
            pnames.append(nm)
            p_mean[nm] = mu_a
            p_sig[nm] = sig_a
            lo.append(max(mu_a - 5.0 * sig_a, -2.0))
            hi.append(min(mu_a + 5.0 * sig_a, 12.0))

    return pnames, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def pin_uncoupled_nuisances_w11(
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    masks_lsx_sub: dict[str, np.ndarray],
    masks_fr_sub: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, list[str]]:
    """Pin strictly data-uncoupled 2D nuisance parameters (including `dbs2`, `bk2`, `sz_fr`)."""
    pm = dict(pmean)
    ps = dict(psig)
    lo_out = lo.copy()
    hi_out = hi.copy()
    pinned: list[str] = []

    has_cs = bool(np.any(masks_lsx_sub["xi_p"]) or np.any(masks_lsx_sub["xi_m"]))
    has_gt_lsx = bool(np.any(masks_lsx_sub["gt"]))
    has_gt_fr = bool(np.any(masks_fr_sub["gt"]))
    has_any_shear = has_cs or has_gt_lsx or has_gt_fr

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
        elif nm.startswith(("b1_lsx_", "b2_lsx_", "dbs2_lsx_", "bk2_lsx_", "dz_lsx_")):
            k = int(nm.split("_")[-1])
            if not lsx_used[k]:
                _pin(idx_p, nm)
        elif nm.startswith(("b1_fr_", "b2_fr_", "dbs2_fr_", "bk2_fr_", "dz_fr_", "sz_fr_", "alpha_fr_")):
            k = int(nm.split("_")[-1])
            if not fr_used[k]:
                _pin(idx_p, nm)

    return pm, ps, lo_out, hi_out, pinned


def build_w11_2d_exact_and_table_predictors(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
    pnames_2d: list[str],
    cfg: dict,
    *,
    bias_mode: str = "nl_b1_b2_coev",
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[np.ndarray, np.ndarray], Callable[[jax.Array], jax.Array]]]:
    """Return `(exact_pred_2d, make_table_pred_2d)` with exact FAST-PT 1-loop bias and lens stretch.

    For `bias_mode == "w10_phenom"`, evaluates the exact Wave 10 phenomenological loop so that
    `joint_w10_ref` reproduces Wave 10's frozen blinded fiducial identically.
    For `"linear_b1_only"`, `"nl_b1_b2_coev"`, `"nl_b1_b2_free_bs2"`, and `"nl_b1_b2_bk2"`, uses
    exact FAST-PT 1-loop Eulerian spectra (`narcissus.cosmology.spectra.one_loop_pk`):
      P_gm = b1 P_nl + (b2/2) P_d1d2 + (bs2/2) P_d1s2 + b3nl P_sig3 + bk2 k^2 P_lin
      P_gg = b1^2 P_nl + b1 b2 P_d1d2 + b1 bs2 P_d1s2 + (b2^2/4) P_d2d2
             + (b2 bs2/2) P_d2s2 + (bs2^2/4) P_s2s2 + 2 b1 b3nl P_sig3 + 2 b1 bk2 k^2 P_lin
    """
    if bias_mode not in VALID_BIAS_MODES:
        raise ValueError(f"Unknown bias_mode={bias_mode!r}")

    n_s = 4
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])

    idx = {p: i for i, p in enumerate(pnames_2d)}
    i_om = idx["omega_m"]
    i_s8 = idx["S_8"]
    i_aia = idx["A_IA"]
    i_tagn = idx["log10_T_AGN"]
    i_m = [idx[f"m_{i}"] for i in range(n_s)]
    i_dzs = [idx[f"dz_s_{i}"] for i in range(n_s)]
    i_b1_l1 = [idx[f"b1_lsx_{k}"] for k in range(n_l1)]
    i_dz_l1 = [idx[f"dz_lsx_{k}"] for k in range(n_l1)]
    i_b1_l2 = [idx[f"b1_fr_{k}"] for k in range(n_l2)]
    i_dz_l2 = [idx[f"dz_fr_{k}"] for k in range(n_l2)]

    i_b2_l1 = [idx[f"b2_lsx_{k}"] for k in range(n_l1)] if f"b2_lsx_0" in idx else None
    i_b2_l2 = [idx[f"b2_fr_{k}"] for k in range(n_l2)] if f"b2_fr_0" in idx else None
    i_dbs2_l1 = [idx[f"dbs2_lsx_{k}"] for k in range(n_l1)] if f"dbs2_lsx_0" in idx else None
    i_dbs2_l2 = [idx[f"dbs2_fr_{k}"] for k in range(n_l2)] if f"dbs2_fr_0" in idx else None
    i_bk2_l1 = [idx[f"bk2_lsx_{k}"] for k in range(n_l1)] if f"bk2_lsx_0" in idx else None
    i_bk2_l2 = [idx[f"bk2_fr_{k}"] for k in range(n_l2)] if f"bk2_fr_0" in idx else None
    i_sz_l2 = [idx[f"sz_fr_{k}"] for k in range(n_l2)] if f"sz_fr_0" in idx else None
    alpha_fr_free = [(k, idx[f"alpha_fr_{k}"]) for k in range(n_l2) if f"alpha_fr_{k}" in idx]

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

    h = float(cfg["fiducial_cosmology"]["h"])
    omega_b = float(cfg["fiducial_cosmology"]["omega_b"])
    n_s_spec = float(cfg["fiducial_cosmology"]["n_s"])
    H0_c = (100.0 * h) / 299792.458
    dz_w = jnp.gradient(z_grid)
    k_mpc_np = k_grid_np * h
    k_mpc = jnp.asarray(k_mpc_np, dtype=jnp.float64)
    log_k_mpc = jnp.log(k_mpc)

    # Wave 10 phenomenological loop shape (used ONLY for `w10_phenom`)
    k_nl = 0.25 * (1.0 + z_grid[:, None]) ** 0.7
    loop_shape = (k_mpc[None, :] / k_nl) ** 1.6 / (1.0 + (k_mpc[None, :] / (3.0 * k_nl)) ** 1.6)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    p_i = jnp.asarray([p[0] for p in pairs_ss], dtype=jnp.int32)
    p_j = jnp.asarray([p[1] for p in pairs_ss], dtype=jnp.int32)

    use_fastpt = bias_mode in ("nl_b1_b2_coev", "nl_b1_b2_free_bs2", "nl_b1_b2_bk2")
    use_w10_phenom = bias_mode == "w10_phenom"

    def _compute_2d_cosmo(om: jax.Array, s8: jax.Array, log_tagn: jax.Array):
        sigma_8 = s8 / jnp.sqrt(om / 0.3)
        cosmo = ntheory.Cosmology(
            omega_m=om, omega_b=omega_b, h=h, n_s=n_s_spec, sigma_8=sigma_8, A_s=None
        )
        chi = ntheory.comoving_distance(cosmo, z_grid)
        Ez = ntheory.hubble_e(cosmo, z_grid)
        dz_dchi = H0_c * Ez
        dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
        limber_w = dchi / jnp.maximum(chi**2, 1.0)
        pref = 1.5 * om * (H0_c**2) * (1.0 + z_grid) * chi
        chi_ratio = jnp.maximum(0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6))
        D_z = ntheory.linear_growth(cosmo, z_grid)

        pk_nl_h = ntheory.nonlinear_matter_power(cosmo, k_grid, z_grid)
        S_bar = baryon_suppression(k_grid, z_grid, log_tagn)
        pk_nl_mpc = (pk_nl_h * S_bar) / (h**3)

        k_eval = (ell_grid[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)
        log_k_eval = jnp.log(jnp.clip(k_eval, k_mpc[0], k_mpc[-1]))

        def _interp_pos_pk(pk_table):
            return jnp.exp(
                jax.vmap(lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0))(
                    jnp.log(jnp.maximum(pk_table, 1e-30)), log_k_eval
                )
            )

        def _interp_signed_1d(pk_1d_z0, z_scale):
            # Linear interpolation in log(k) because 1-loop templates change sign across k
            val_zl = jax.vmap(lambda xq: jnp.interp(xq, log_k_mpc, pk_1d_z0))(log_k_eval)
            return val_zl * z_scale[:, None]

        P_nl_zl = _interp_pos_pk(pk_nl_mpc)

        if use_w10_phenom:
            pk_lin_h = ntheory.linear_matter_power(cosmo, k_grid, z_grid)
            pk_lin_mpc = pk_lin_h / (h**3)
            pk_loop_base = 0.18 * pk_lin_mpc * loop_shape * (D_z[:, None] ** 2)
            P_loop_zl = _interp_pos_pk(jnp.maximum(pk_loop_base, 1e-30))
            return (dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl, P_loop_zl)

        if use_fastpt:
            pk_lin_z0_mpc = ntheory.linear_matter_power(cosmo, k_grid, jnp.asarray(0.0)) / (h**3)
            pt = nspectra.one_loop_pk(
                k_mpc_np,
                pk_lin_z0_mpc,
                names=("d1d2", "d1s2", "d2d2", "d2s2", "s2s2", "sigma3"),
            )
            D4 = D_z**4
            D2 = D_z**2
            P_d1d2 = _interp_signed_1d(pt["d1d2"], D4)
            P_d1s2 = _interp_signed_1d(pt["d1s2"], D4)
            P_d2d2 = _interp_signed_1d(pt["d2d2"], D4)
            P_d2s2 = _interp_signed_1d(pt["d2s2"], D4)
            P_s2s2 = _interp_signed_1d(pt["s2s2"], D4)
            P_sig3 = _interp_signed_1d(pt["sigma3"], D4)
            P_k2lin = _interp_signed_1d((k_mpc**2) * pk_lin_z0_mpc, D2)
            return (
                dz_dchi,
                limber_w,
                pref,
                chi_ratio,
                D_z,
                P_nl_zl,
                P_d1d2,
                P_d1s2,
                P_d2d2,
                P_d2s2,
                P_s2s2,
                P_sig3,
                P_k2lin,
            )

        # `linear_b1_only`
        return (dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl)

    def _eval_2d_from_cosmo(theta: jax.Array, cache) -> jax.Array:
        if use_w10_phenom:
            dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl, P_loop_zl = cache
        elif use_fastpt:
            (
                dz_dchi,
                limber_w,
                pref,
                chi_ratio,
                D_z,
                P_nl_zl,
                P_d1d2,
                P_d1s2,
                P_d2d2,
                P_d2s2,
                P_s2s2,
                P_sig3,
                P_k2lin,
            ) = cache
        else:
            dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl = cache

        om = theta[i_om]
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

        f_IA = -a_ia * 0.0134 * om / jnp.maximum(D_z, 1e-4)
        W_IA = nz_s_g * dz_dchi[:, None] * f_IA[:, None]
        W_src = W_s + W_IA

        W_ss = W_src[:, p_i] * W_src[:, p_j] * limber_w[:, None]
        C_ss = ((1.0 + m_s[p_i]) * (1.0 + m_s[p_j]))[:, None] * jnp.einsum("zp,zl->pl", W_ss, P_nl_zl)
        xi_p = jnp.einsum("tl,pl->pt", M_p, C_ss)
        xi_m = jnp.einsum("tl,pl->pt", M_m, C_ss)

        def _lens_gt_w(W_g, W_mag, b1, b2, dbs2, bk2):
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

            if use_w10_phenom:
                cl_gk_lp = jnp.einsum("zkj,zl->kjl", W_gk, P_loop_zl)
                cl_gg_lp = jnp.einsum("zk,zl->kl", W_gg, P_loop_zl)
                C_ls = (b1[:, None, None] * cl_gk_nl + 0.5 * b2[:, None, None] * cl_gk_lp + cl_mk_nl) * (
                    1.0 + m_s[None, :, None]
                )
                C_ll = (
                    (b1**2)[:, None] * cl_gg_nl
                    + (b1 * b2 + 0.125 * (b2**2))[:, None] * cl_gg_lp
                    + b1[:, None] * cl_gm_nl
                    + cl_mm_nl
                )
            elif use_fastpt:
                bs2 = -(4.0 / 7.0) * (b1 - 1.0)
                if dbs2 is not None:
                    bs2 = bs2 + dbs2
                b3nl = (32.0 / 315.0) * (b1 - 1.0)

                cl_gk_d1d2 = jnp.einsum("zkj,zl->kjl", W_gk, P_d1d2)
                cl_gk_d1s2 = jnp.einsum("zkj,zl->kjl", W_gk, P_d1s2)
                cl_gk_sig3 = jnp.einsum("zkj,zl->kjl", W_gk, P_sig3)

                C_ls_core = (
                    b1[:, None, None] * cl_gk_nl
                    + 0.5 * b2[:, None, None] * cl_gk_d1d2
                    + 0.5 * bs2[:, None, None] * cl_gk_d1s2
                    + b3nl[:, None, None] * cl_gk_sig3
                    + cl_mk_nl
                )
                if bk2 is not None:
                    C_ls_core = C_ls_core + bk2[:, None, None] * jnp.einsum("zkj,zl->kjl", W_gk, P_k2lin)
                C_ls = C_ls_core * (1.0 + m_s[None, :, None])

                cl_gg_d1d2 = jnp.einsum("zk,zl->kl", W_gg, P_d1d2)
                cl_gg_d1s2 = jnp.einsum("zk,zl->kl", W_gg, P_d1s2)
                cl_gg_d2d2 = jnp.einsum("zk,zl->kl", W_gg, P_d2d2)
                cl_gg_d2s2 = jnp.einsum("zk,zl->kl", W_gg, P_d2s2)
                cl_gg_s2s2 = jnp.einsum("zk,zl->kl", W_gg, P_s2s2)
                cl_gg_sig3 = jnp.einsum("zk,zl->kl", W_gg, P_sig3)

                # Magnification x nonlinear-bias cross-term uses full P_gm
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
                if bk2 is not None:
                    cl_gg_k2 = jnp.einsum("zk,zl->kl", W_gg, P_k2lin)
                    cl_gm_k2 = jnp.einsum("zk,zl->kl", W_gm, P_k2lin)
                    C_ll = C_ll + (2.0 * b1 * bk2)[:, None] * cl_gg_k2 + bk2[:, None] * cl_gm_k2
            else:
                # `linear_b1_only`
                C_ls = (b1[:, None, None] * cl_gk_nl + cl_mk_nl) * (1.0 + m_s[None, :, None])
                C_ll = (b1**2)[:, None] * cl_gg_nl + b1[:, None] * cl_gm_nl + cl_mm_nl

            gt = jnp.einsum("tl,kjl->kjt", M_gt, C_ls)
            w = jnp.einsum("tl,kl->kt", M_w, C_ll)
            return gt, w

        b2_l1 = jnp.stack([theta[i] for i in i_b2_l1]) if i_b2_l1 is not None else None
        b2_l2 = jnp.stack([theta[i] for i in i_b2_l2]) if i_b2_l2 is not None else None
        dbs2_l1 = jnp.stack([theta[i] for i in i_dbs2_l1]) if i_dbs2_l1 is not None else None
        dbs2_l2 = jnp.stack([theta[i] for i in i_dbs2_l2]) if i_dbs2_l2 is not None else None
        bk2_l1 = jnp.stack([theta[i] for i in i_bk2_l1]) if i_bk2_l1 is not None else None
        bk2_l2 = jnp.stack([theta[i] for i in i_bk2_l2]) if i_bk2_l2 is not None else None

        gt_l1, w_l1 = _lens_gt_w(W_g1, W_l1_mag, b1_l1, b2_l1, dbs2_l1, bk2_l1)
        gt_l2, w_l2 = _lens_gt_w(W_g2, W_l2_mag, b1_l2, b2_l2, dbs2_l2, bk2_l2)

        full_vec = jnp.concatenate(
            [
                xi_p.reshape(-1),
                xi_m.reshape(-1),
                gt_l1.reshape(-1),
                w_l1.reshape(-1),
                gt_l2.reshape(-1),
                w_l2.reshape(-1),
            ]
        )
        return full_vec[keep_idx]

    @jax.jit
    def _exact_pred_2d(theta: jax.Array) -> jax.Array:
        return _eval_2d_from_cosmo(theta, _compute_2d_cosmo(theta[i_om], theta[i_s8], theta[i_tagn]))

    _vmap_cosmo_2d = jax.jit(
        jax.vmap(
            jax.vmap(
                jax.vmap(_compute_2d_cosmo, in_axes=(None, None, 0)),
                in_axes=(None, 0, None),
            ),
            in_axes=(0, None, None),
        )
    )

    def _make_table_pred_2d(om_grid_np: np.ndarray, s8_grid_np: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        om_lo, om_hi = float(om_grid_np[0]), float(om_grid_np[-1])
        s8_lo, s8_hi = float(s8_grid_np[0]), float(s8_grid_np[-1])
        t_lo, t_hi = 7.3, 8.3
        om_n, M_om = _cheb_nodes(om_lo, om_hi, 6)
        s8_n, M_s8 = _cheb_nodes(s8_lo, s8_hi, 6)
        t_n, M_t = _cheb_nodes(t_lo, t_hi, 5)
        cache_grid = _vmap_cosmo_2d(
            jnp.asarray(om_n, dtype=jnp.float64),
            jnp.asarray(s8_n, dtype=jnp.float64),
            jnp.asarray(t_n, dtype=jnp.float64),
        )
        M_om_j = jnp.asarray(M_om, dtype=jnp.float64)
        M_s8_j = jnp.asarray(M_s8, dtype=jnp.float64)
        M_t_j = jnp.asarray(M_t, dtype=jnp.float64)

        @jax.jit
        def _tab_pred_2d(theta: jax.Array) -> jax.Array:
            c = _cheb_interp_3d_pytree(
                cache_grid,
                om_lo,
                om_hi,
                M_om_j,
                s8_lo,
                s8_hi,
                M_s8_j,
                t_lo,
                t_hi,
                M_t_j,
                theta[i_om],
                theta[i_s8],
                theta[i_tagn],
            )
            return _eval_2d_from_cosmo(theta, c)

        return _tab_pred_2d

    return _exact_pred_2d, _make_table_pred_2d
