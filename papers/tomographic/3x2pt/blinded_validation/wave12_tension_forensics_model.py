#!/usr/bin/env python3
"""River 4 Wave 12: CS vs 2x2pt Tension Forensics Forward Model & Correlated-Probe Tension Metrics.

Extends Wave 11's exact FAST-PT 1-loop Eulerian bias + SOM lens photo-z shift/stretch model
(`wave11_nlbias_lens_nz_model.py`) with:
  1. DES Y3-style `X_lens` rescaling of galaxy-galaxy lensing (`gamma_t`) relative to clustering
     (`w(theta)`) at fixed galaxy bias: `xlens_mode` in `{"none", "global", "per_bin"}`.
  2. Intrinsic-alignment `TATT` (`A2_TATT`, `b_TA`) alongside exact FAST-PT 1-loop bias.
  3. Source photo-z prior scaling (`dz_s_prior_scale`) for shear-side nuisance stress tests.
  4. Split-cosmology `3x2pt` predictor (`split_cosmo=True`, separate `(omega_m, S_8)` for `CS`
     and `(omega_m_2x2, S_8_2x2)` for `2x2pt` under the full correlated hybrid covariance `C_3x2pt`)
     for exact correlated `Q_DMAP` and correlated-probe tension chains.
  5. Extended tomographic subset masks (`drop_L1..L5`, `drop_S1..S4`, `L1_L3_only`, `L4_L5_only`,
     `2x2pt_fr_only`, `3x2pt_fr_only`, `3x2pt_no_xim`).
  6. Exact correlated-probe tension metrics (`compute_correlated_probe_tension`):
     - Naive independent 2D tension (`Cov_A + Cov_B`, reproducing Wave 10/11 `_tension_2d`)
     - Exact Fisher/data-covariance sandwich correlated difference covariance (`K_A C_AB K_B^T`)
     - Correlated Raveri & Doux `Q_UDM` (exact update covariance `Cov(mu_3x2 - mu_A)`)
     - Correlated `Q_DMAP` (`chi2_MAP(3x2pt, shared) - chi2_MAP(3x2pt, split_cosmo)` under full `C_3x2pt`).
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

from wave11_nlbias_lens_nz_model import (  # noqa: E402
    LENS_STRETCH_SIGMA_5BIN,
    VALID_BIAS_MODES,
    VALID_LENS_NZ_MODES,
    _shift_stretch_nz_jax,
    build_w11_2d_param_spec,
    build_w11_scale_masks_2d,
    ensure_narcissus_compat,
    pin_uncoupled_nuisances_w11,
)

ensure_narcissus_compat()

from narcissus import theory as ntheory  # noqa: E402
from narcissus.cosmology import spectra as nspectra  # noqa: E402

from exact_nonlinear_sampler import (  # noqa: E402
    _cheb_interp_3d_pytree,
    _cheb_nodes,
    _shift_nz_jax,
)
from theory_3x2pt import ThreeByTwoEngine, baryon_suppression  # noqa: E402
from wave10_systematics_templates import (  # noqa: E402
    PAIRS_SS,
    assemble_keep_2d,
    build_loo_masks_2d,
    build_probe_split_masks_2d,
)

VALID_XLENS_MODES: tuple[str, ...] = ("none", "global", "per_bin")


def build_w12_subset_masks_2d(
    masks_lsx_base: dict[str, np.ndarray],
    masks_fr_base: dict[str, np.ndarray],
    *,
    probe_split: str = "3x2pt",
    drop_bin: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build 2D probe-split and tomographic-subset masks for Wave 12 forensics."""
    if probe_split == "2x2pt_fr_only":
        ml, mf = build_probe_split_masks_2d(masks_lsx_base, masks_fr_base, "2x2pt")
        ml["gt"][:] = False
    elif probe_split == "3x2pt_fr_only":
        ml, mf = build_probe_split_masks_2d(masks_lsx_base, masks_fr_base, "3x2pt")
        ml["gt"][:] = False
    elif probe_split == "3x2pt_no_xim":
        ml, mf = build_probe_split_masks_2d(masks_lsx_base, masks_fr_base, "3x2pt")
        ml["xi_m"][:] = False
    else:
        ml, mf = build_probe_split_masks_2d(masks_lsx_base, masks_fr_base, probe_split)

    if drop_bin is None or drop_bin == "none":
        return ml, mf
    if drop_bin == "L1_L3_only":
        # Keep only L1-L3 (indices 0, 1, 2); drop L4-L5 (indices 3, 4)
        mf["w"][3:, :] = False
        mf["gt"][3:, :, :] = False
        return ml, mf
    if drop_bin == "L4_L5_only":
        # Keep only L4-L5 (indices 3, 4); drop L1-L3 (indices 0, 1, 2)
        mf["w"][:3, :] = False
        mf["gt"][:3, :, :] = False
        return ml, mf
    return build_loo_masks_2d(ml, mf, drop_bin)


def build_w12_2d_param_spec(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    cfg: dict,
    *,
    bias_mode: str = "nl_b1_b2_coev",
    b2_prior_scale: float = 1.0,
    lens_nz_mode: str = "dz_stretch",
    marg_alpha_fr_bins: tuple[int, ...] = (4,),
    log10_T_AGN_prior: tuple[float, float, float, float] | None = None,
    xlens_mode: str = "none",
    use_tatt: bool = False,
    dz_s_prior_scale: float = 1.0,
    split_cosmo: bool = False,
) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Build Wave 12 2D parameter specification with optional X_lens, TATT, dz_s scaling, and split cosmo."""
    if xlens_mode not in VALID_XLENS_MODES:
        raise ValueError(f"Unknown xlens_mode={xlens_mode!r}; expected one of {VALID_XLENS_MODES}")

    pnames, p_mean, p_sig, lo_arr, hi_arr = build_w11_2d_param_spec(
        eng_lsx,
        eng_fr,
        cfg,
        bias_mode=bias_mode,
        b2_prior_scale=b2_prior_scale,
        lens_nz_mode=lens_nz_mode,
        marg_alpha_fr_bins=marg_alpha_fr_bins,
        log10_T_AGN_prior=log10_T_AGN_prior,
    )
    lo = list(lo_arr)
    hi = list(hi_arr)

    if dz_s_prior_scale != 1.0:
        for i in range(4):
            p_sig[f"dz_s_{i}"] = float(p_sig[f"dz_s_{i}"]) * float(dz_s_prior_scale)

    if use_tatt:
        for nm, mu, sig, l_b, h_b in [
            ("A2_TATT", 0.0, 2.0, -5.0, 5.0),
            ("b_TA", 1.0, 1.0, -2.0, 4.0),
        ]:
            pnames.append(nm)
            p_mean[nm] = mu
            p_sig[nm] = sig
            lo.append(l_b)
            hi.append(h_b)

    if xlens_mode == "global":
        pnames.append("X_lens")
        p_mean["X_lens"] = 1.0
        p_sig["X_lens"] = 0.5
        lo.append(0.3)
        hi.append(1.8)
    elif xlens_mode == "per_bin":
        pnames.append("X_lens_lsx")
        p_mean["X_lens_lsx"] = 1.0
        p_sig["X_lens_lsx"] = 0.5
        lo.append(0.3)
        hi.append(1.8)
        n_l2 = int(eng_fr.nz_l.shape[1])
        for k in range(n_l2):
            nm = f"X_lens_fr_{k}"
            pnames.append(nm)
            p_mean[nm] = 1.0
            p_sig[nm] = 0.5
            lo.append(0.3)
            hi.append(1.8)

    if split_cosmo:
        fid = cfg["fiducial_cosmology"]
        for nm, mu, sig, l_b, h_b in [
            ("omega_m_2x2", float(fid["omega_m"]), 0.5, 0.15, 0.55),
            ("S_8_2x2", float(fid["S_8"]), 0.5, 0.50, 1.15),
        ]:
            pnames.append(nm)
            p_mean[nm] = mu
            p_sig[nm] = sig
            lo.append(l_b)
            hi.append(h_b)

    return pnames, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def pin_uncoupled_nuisances_w12(
    pnames: list[str],
    pmean: dict[str, float],
    psig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    masks_lsx_sub: dict[str, np.ndarray],
    masks_fr_sub: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray, list[str]]:
    """Pin strictly data-uncoupled 2D nuisance parameters including X_lens parameters."""
    pm, ps, lo_out, hi_out, pinned = pin_uncoupled_nuisances_w11(
        pnames, pmean, psig, lo, hi, masks_lsx_sub, masks_fr_sub
    )
    has_gt_lsx = bool(np.any(masks_lsx_sub["gt"]))
    has_gt_fr = bool(np.any(masks_fr_sub["gt"]))
    has_any_gt = has_gt_lsx or has_gt_fr

    def _pin(idx_p: int, nm: str) -> None:
        mu = float(pm[nm])
        ps[nm] = 1e-3
        lo_out[idx_p] = max(float(lo_out[idx_p]), mu - 0.01)
        hi_out[idx_p] = min(float(hi_out[idx_p]), mu + 0.01)
        pinned.append(nm)

    for idx_p, nm in enumerate(pnames):
        if nm == "X_lens" and not has_any_gt:
            _pin(idx_p, nm)
        elif nm == "X_lens_lsx" and not has_gt_lsx:
            _pin(idx_p, nm)
        elif nm.startswith("X_lens_fr_"):
            k = int(nm.split("_")[-1])
            if not bool(np.any(masks_fr_sub["gt"][k])):
                _pin(idx_p, nm)

    return pm, ps, lo_out, hi_out, pinned


def build_w12_2d_exact_and_table_predictors(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
    pnames_2d: list[str],
    cfg: dict,
    *,
    bias_mode: str = "nl_b1_b2_coev",
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[np.ndarray, np.ndarray], Callable[[jax.Array], jax.Array]]]:
    """Return `(exact_pred_2d, make_table_pred_2d)` supporting exact 1-loop bias, lens stretch,
    `X_lens` (global or per-bin), `TATT`, and `split_cosmo`."""
    if bias_mode not in VALID_BIAS_MODES:
        raise ValueError(f"Unknown bias_mode={bias_mode!r}")

    n_s = 4
    n_l1 = int(eng_lsx.nz_l.shape[1])
    n_l2 = int(eng_fr.nz_l.shape[1])

    idx = {p: i for i, p in enumerate(pnames_2d)}
    i_om = idx["omega_m"]
    i_s8 = idx["S_8"]
    i_om_2x2 = idx.get("omega_m_2x2", None)
    i_s8_2x2 = idx.get("S_8_2x2", None)
    is_split = (i_om_2x2 is not None) and (i_s8_2x2 is not None)

    i_aia = idx["A_IA"]
    i_tagn = idx["log10_T_AGN"]
    i_a2_tatt = idx.get("A2_TATT", None)
    i_b_ta = idx.get("b_TA", None)

    i_m = [idx[f"m_{i}"] for i in range(n_s)]
    i_dzs = [idx[f"dz_s_{i}"] for i in range(n_s)]
    i_b1_l1 = [idx[f"b1_lsx_{k}"] for k in range(n_l1)]
    i_dz_l1 = [idx[f"dz_lsx_{k}"] for k in range(n_l1)]
    i_b1_l2 = [idx[f"b1_fr_{k}"] for k in range(n_l2)]
    i_dz_l2 = [idx[f"dz_fr_{k}"] for k in range(n_l2)]

    i_b2_l1 = [idx[f"b2_lsx_{k}"] for k in range(n_l1)] if "b2_lsx_0" in idx else None
    i_b2_l2 = [idx[f"b2_fr_{k}"] for k in range(n_l2)] if "b2_fr_0" in idx else None
    i_dbs2_l1 = [idx[f"dbs2_lsx_{k}"] for k in range(n_l1)] if "dbs2_lsx_0" in idx else None
    i_dbs2_l2 = [idx[f"dbs2_fr_{k}"] for k in range(n_l2)] if "dbs2_fr_0" in idx else None
    i_bk2_l1 = [idx[f"bk2_lsx_{k}"] for k in range(n_l1)] if "bk2_lsx_0" in idx else None
    i_bk2_l2 = [idx[f"bk2_fr_{k}"] for k in range(n_l2)] if "bk2_fr_0" in idx else None
    i_sz_l2 = [idx[f"sz_fr_{k}"] for k in range(n_l2)] if "sz_fr_0" in idx else None
    alpha_fr_free = [(k, idx[f"alpha_fr_{k}"]) for k in range(n_l2) if f"alpha_fr_{k}" in idx]

    i_xlens_global = idx.get("X_lens", None)
    i_xlens_lsx = idx.get("X_lens_lsx", None)
    i_xlens_fr = [idx[f"X_lens_fr_{k}"] for k in range(n_l2)] if "X_lens_fr_0" in idx else None

    z_grid = jnp.asarray(eng_lsx.z_grid, dtype=jnp.float64)
    k_grid_np = np.asarray(eng_lsx.k_grid, dtype=jnp.float64)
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

    k_nl = 0.25 * (1.0 + z_grid[:, None]) ** 0.7
    loop_shape = (k_mpc[None, :] / k_nl) ** 1.6 / (1.0 + (k_mpc[None, :] / (3.0 * k_nl)) ** 1.6)

    pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
    p_i = jnp.asarray([p[0] for p in pairs_ss], dtype=jnp.int32)
    p_j = jnp.asarray([p[1] for p in pairs_ss], dtype=jnp.int32)

    use_fastpt = bias_mode in ("nl_b1_b2_coev", "nl_b1_b2_free_bs2", "nl_b1_b2_bk2")
    use_w10_phenom = bias_mode == "w10_phenom"
    need_loop_for_tatt = i_a2_tatt is not None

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
            val_zl = jax.vmap(lambda xq: jnp.interp(xq, log_k_mpc, pk_1d_z0))(log_k_eval)
            return val_zl * z_scale[:, None]

        P_nl_zl = _interp_pos_pk(pk_nl_mpc)

        if use_w10_phenom or need_loop_for_tatt:
            pk_lin_h = ntheory.linear_matter_power(cosmo, k_grid, z_grid)
            pk_lin_mpc = pk_lin_h / (h**3)
            pk_loop_base = 0.18 * pk_lin_mpc * loop_shape * (D_z[:, None] ** 2)
            P_loop_zl = _interp_pos_pk(jnp.maximum(pk_loop_base, 1e-30))
        else:
            P_loop_zl = jnp.zeros_like(P_nl_zl)

        if use_fastpt:
            pk_lin_z0_mpc = ntheory.linear_matter_power(cosmo, k_grid, jnp.asarray(0.0)) / (h**3)
            pt = nspectra.one_loop_pk(
                k_mpc_np,
                pk_lin_z0_mpc,
                names=("d1d2", "d1s2", "d2d2", "d2s2", "s2s2", "sigma3"),
            )
            D4 = D_z**4
            D2 = D_z**2
            return (
                dz_dchi,
                limber_w,
                pref,
                chi_ratio,
                D_z,
                P_nl_zl,
                P_loop_zl,
                _interp_signed_1d(pt["d1d2"], D4),
                _interp_signed_1d(pt["d1s2"], D4),
                _interp_signed_1d(pt["d2d2"], D4),
                _interp_signed_1d(pt["d2s2"], D4),
                _interp_signed_1d(pt["s2s2"], D4),
                _interp_signed_1d(pt["sigma3"], D4),
                _interp_signed_1d((k_mpc**2) * pk_lin_z0_mpc, D2),
            )

        return (dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl, P_loop_zl)

    def _eval_cs_from_cache(theta: jax.Array, cache_cs, om_cs: jax.Array):
        dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl, P_loop_zl = cache_cs[:7]
        a_ia = theta[i_aia]
        m_s = jnp.stack([theta[i] for i in i_m])
        dz_s = jnp.stack([theta[i] for i in i_dzs])
        nz_s_g = _shift_nz_jax(z_s, nz_s, dz_s, z_grid)

        W_s = pref[:, None] * jnp.einsum("ij,jk,j->ik", chi_ratio, nz_s_g, dz_w)
        f_IA = -a_ia * 0.0134 * om_cs / jnp.maximum(D_z, 1e-4)
        if i_b_ta is not None:
            b_ta = theta[i_b_ta]
            W_IA = nz_s_g * dz_dchi[:, None] * (f_IA[:, None] * (1.0 + 0.25 * b_ta))
        else:
            W_IA = nz_s_g * dz_dchi[:, None] * f_IA[:, None]
        W_src = W_s + W_IA

        if i_a2_tatt is not None:
            a2_tatt = theta[i_a2_tatt]
            f_IA_tatt = 5.0 * a2_tatt * 0.0134 * om_cs / jnp.maximum(D_z**2, 1e-4)
            P_ss_zl = P_nl_zl + (f_IA_tatt[:, None] ** 2) * P_loop_zl * 0.15
        else:
            P_ss_zl = P_nl_zl

        W_ss = W_src[:, p_i] * W_src[:, p_j] * limber_w[:, None]
        C_ss = ((1.0 + m_s[p_i]) * (1.0 + m_s[p_j]))[:, None] * jnp.einsum("zp,zl->pl", W_ss, P_ss_zl)
        xi_p = jnp.einsum("tl,pl->pt", M_p, C_ss)
        xi_m = jnp.einsum("tl,pl->pt", M_m, C_ss)
        return xi_p, xi_m

    def _eval_2x2_from_cache(theta: jax.Array, cache_2x2, om_2x2: jax.Array):
        if use_fastpt:
            (
                dz_dchi,
                limber_w,
                pref,
                chi_ratio,
                D_z,
                P_nl_zl,
                P_loop_zl,
                P_d1d2,
                P_d1s2,
                P_d2d2,
                P_d2s2,
                P_s2s2,
                P_sig3,
                P_k2lin,
            ) = cache_2x2
        else:
            dz_dchi, limber_w, pref, chi_ratio, D_z, P_nl_zl, P_loop_zl = cache_2x2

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

        f_IA = -a_ia * 0.0134 * om_2x2 / jnp.maximum(D_z, 1e-4)
        if i_b_ta is not None:
            b_ta = theta[i_b_ta]
            W_IA = nz_s_g * dz_dchi[:, None] * (f_IA[:, None] * (1.0 + 0.25 * b_ta))
        else:
            W_IA = nz_s_g * dz_dchi[:, None] * f_IA[:, None]
        W_src = W_s + W_IA

        if i_xlens_global is not None:
            xl_l1 = jnp.full((n_l1,), theta[i_xlens_global], dtype=jnp.float64)
            xl_l2 = jnp.full((n_l2,), theta[i_xlens_global], dtype=jnp.float64)
        elif i_xlens_fr is not None:
            xl_l1 = jnp.full((n_l1,), theta[i_xlens_lsx], dtype=jnp.float64)
            xl_l2 = jnp.stack([theta[i] for i in i_xlens_fr])
        else:
            xl_l1 = jnp.ones((n_l1,), dtype=jnp.float64)
            xl_l2 = jnp.ones((n_l2,), dtype=jnp.float64)

        def _lens_gt_w(W_g, W_mag, b1, b2, dbs2, bk2, xlens_vec):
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
                C_ls_gal = b1[:, None, None] * cl_gk_nl + 0.5 * b2[:, None, None] * cl_gk_lp
                C_ls = (xlens_vec[:, None, None] * C_ls_gal + cl_mk_nl) * (1.0 + m_s[None, :, None])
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

                C_ls_gal = (
                    b1[:, None, None] * cl_gk_nl
                    + 0.5 * b2[:, None, None] * cl_gk_d1d2
                    + 0.5 * bs2[:, None, None] * cl_gk_d1s2
                    + b3nl[:, None, None] * cl_gk_sig3
                )
                if bk2 is not None:
                    C_ls_gal = C_ls_gal + bk2[:, None, None] * jnp.einsum("zkj,zl->kjl", W_gk, P_k2lin)
                # DES Y3 X_lens rescales galaxy-shear bias relative to clustering bias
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
                if bk2 is not None:
                    cl_gg_k2 = jnp.einsum("zk,zl->kl", W_gg, P_k2lin)
                    cl_gm_k2 = jnp.einsum("zk,zl->kl", W_gm, P_k2lin)
                    C_ll = C_ll + (2.0 * b1 * bk2)[:, None] * cl_gg_k2 + bk2[:, None] * cl_gm_k2
            else:
                C_ls = (xlens_vec[:, None, None] * b1[:, None, None] * cl_gk_nl + cl_mk_nl) * (
                    1.0 + m_s[None, :, None]
                )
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

        gt_l1, w_l1 = _lens_gt_w(W_g1, W_l1_mag, b1_l1, b2_l1, dbs2_l1, bk2_l1, xl_l1)
        gt_l2, w_l2 = _lens_gt_w(W_g2, W_l2_mag, b1_l2, b2_l2, dbs2_l2, bk2_l2, xl_l2)
        return gt_l1, w_l1, gt_l2, w_l2

    def _assemble(xi_p, xi_m, gt_l1, w_l1, gt_l2, w_l2):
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
        c_cs = _compute_2d_cosmo(theta[i_om], theta[i_s8], theta[i_tagn])
        xi_p, xi_m = _eval_cs_from_cache(theta, c_cs, theta[i_om])
        if is_split:
            c_2x2 = _compute_2d_cosmo(theta[i_om_2x2], theta[i_s8_2x2], theta[i_tagn])
            gt_l1, w_l1, gt_l2, w_l2 = _eval_2x2_from_cache(theta, c_2x2, theta[i_om_2x2])
        else:
            gt_l1, w_l1, gt_l2, w_l2 = _eval_2x2_from_cache(theta, c_cs, theta[i_om])
        return _assemble(xi_p, xi_m, gt_l1, w_l1, gt_l2, w_l2)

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
            c_cs = _cheb_interp_3d_pytree(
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
            xi_p, xi_m = _eval_cs_from_cache(theta, c_cs, theta[i_om])
            if is_split:
                c_2x2 = _cheb_interp_3d_pytree(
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
                    theta[i_om_2x2],
                    theta[i_s8_2x2],
                    theta[i_tagn],
                )
                gt_l1, w_l1, gt_l2, w_l2 = _eval_2x2_from_cache(theta, c_2x2, theta[i_om_2x2])
            else:
                gt_l1, w_l1, gt_l2, w_l2 = _eval_2x2_from_cache(theta, c_cs, theta[i_om])
            return _assemble(xi_p, xi_m, gt_l1, w_l1, gt_l2, w_l2)

        return _tab_pred_2d

    return _exact_pred_2d, _make_table_pred_2d


def compute_exact_jacobian(
    predict_jax: Callable[[jax.Array], jax.Array],
    th_map: np.ndarray,
    pnames: list[str],
    p_sig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Compute central-difference Jacobian J = d(pred)/d(theta) of shape `(n_data, n_dim)`."""
    n_dim = len(pnames)
    lo_np = np.asarray(lo, dtype=np.float64)
    hi_np = np.asarray(hi, dtype=np.float64)
    step_vec = np.array(
        [
            0.002
            if p in ("omega_m", "S_8", "omega_m_2x2", "S_8_2x2")
            else (0.001 if (p.startswith("dz_") or p.startswith("m_")) else 0.005)
            for p in pnames
        ],
        dtype=np.float64,
    )
    step_vec = np.minimum(step_vec, 0.25 * np.array([p_sig[p] for p in pnames], dtype=np.float64))
    step_vec = np.maximum(step_vec, 1e-5)

    hi_pts = np.repeat(th_map[None, :], n_dim, axis=0)
    lo_pts = np.repeat(th_map[None, :], n_dim, axis=0)
    dp = np.zeros(n_dim, dtype=np.float64)
    for j in range(n_dim):
        hi_pts[j, j] = min(th_map[j] + step_vec[j], hi_np[j] - 1e-7)
        lo_pts[j, j] = max(th_map[j] - step_vec[j], lo_np[j] + 1e-7)
        dp[j] = hi_pts[j, j] - lo_pts[j, j]

    vpred = jax.jit(jax.vmap(predict_jax))
    f_hi = np.asarray(vpred(jnp.asarray(hi_pts)), dtype=np.float64)
    f_lo = np.asarray(vpred(jnp.asarray(lo_pts)), dtype=np.float64)
    return ((f_hi - f_lo) / dp[:, None]).T


def _chi2_to_nsigma(chi2_val: float, dof: float) -> tuple[float, float]:
    c2 = max(float(chi2_val), 0.0)
    pte = float(chi2_dist.sf(c2, float(dof)))
    nsig = float(np.sqrt(chi2_dist.isf(max(pte, 1e-15), 1.0))) if pte < 1.0 else 0.0
    return pte, nsig


def compute_correlated_probe_tension(
    *,
    diff_cosmo_AB: np.ndarray,
    cov_post_A: np.ndarray,
    cov_post_B: np.ndarray,
    J_A: np.ndarray,
    C_inv_A: np.ndarray,
    prior_iv_A: np.ndarray,
    J_B: np.ndarray,
    C_inv_B: np.ndarray,
    prior_iv_B: np.ndarray,
    C_AA: np.ndarray,
    C_BB: np.ndarray,
    C_AB: np.ndarray,
    diff_cosmo_3x2_minus_B: np.ndarray | None = None,
    J_3x2: np.ndarray | None = None,
    C_inv_3x2: np.ndarray | None = None,
    prior_iv_3x2: np.ndarray | None = None,
    C_full: np.ndarray | None = None,
    idx_B_in_full: np.ndarray | None = None,
    chi2_A: float | None = None,
    chi2_B: float | None = None,
    chi2_3x2_shared: float | None = None,
    chi2_3x2_split: float | None = None,
) -> dict[str, Any]:
    """Compute naive independent vs exact correlated-probe tension metrics (sandwich, Q_UDM, Q_DMAP).

    All inputs are strictly parameter-difference or covariance quantities — ZERO absolute
    cosmology values are accepted or returned.
    """
    diff = np.asarray(diff_cosmo_AB, dtype=np.float64)
    cA = np.asarray(cov_post_A, dtype=np.float64)
    cB = np.asarray(cov_post_B, dtype=np.float64)

    # 1. Naive independent tension (Wave 10/11 `_tension_2d`)
    cov_indep = cA + cB
    c2_indep = float(diff @ np.linalg.solve(cov_indep, diff))
    pte_indep, nsig_indep = _chi2_to_nsigma(c2_indep, 2.0)

    # 2. Exact Fisher/data-covariance sandwich for Cov(hat_theta_A, hat_theta_B)
    F_A = J_A.T @ C_inv_A @ J_A + np.diag(prior_iv_A)
    F_B = J_B.T @ C_inv_B @ J_B + np.diag(prior_iv_B)
    K_A = np.linalg.solve(F_A, J_A.T @ C_inv_A)[:2, :]  # (2, n_A)
    K_B = np.linalg.solve(F_B, J_B.T @ C_inv_B)[:2, :]  # (2, n_B)

    cov_data_AA = K_A @ C_AA @ K_A.T
    cov_data_BB = K_B @ C_BB @ K_B.T
    cov_data_AB = K_A @ C_AB @ K_B.T
    cov_diff_sandwich = cov_data_AA + cov_data_BB - cov_data_AB - cov_data_AB.T
    # Posterior-calibrated version (uses MCMC/Fisher posterior covs minus exact cross-cov)
    cov_diff_post_corr = cA + cB - cov_data_AB - cov_data_AB.T
    # Ensure positive definiteness
    eig_min = float(np.min(np.linalg.eigvalsh(cov_diff_post_corr)))
    if eig_min <= 1e-12:
        cov_diff_post_corr = cov_diff_sandwich

    c2_sand = float(diff @ np.linalg.solve(cov_diff_sandwich, diff))
    pte_sand, nsig_sand = _chi2_to_nsigma(c2_sand, 2.0)

    c2_pcorr = float(diff @ np.linalg.solve(cov_diff_post_corr, diff))
    pte_pcorr, nsig_pcorr = _chi2_to_nsigma(c2_pcorr, 2.0)

    rho_om = float(cov_data_AB[0, 0] / max(np.sqrt(cov_data_AA[0, 0] * cov_data_BB[0, 0]), 1e-12))
    rho_s8 = float(cov_data_AB[1, 1] / max(np.sqrt(cov_data_AA[1, 1] * cov_data_BB[1, 1]), 1e-12))

    out: dict[str, Any] = {
        "dOm": round(float(diff[0]), 5),
        "dS8": round(float(diff[1]), 5),
        "rho_data_Om_AB": round(rho_om, 4),
        "rho_data_S8_AB": round(rho_s8, 4),
        "indep": {
            "sigma_diff_Om": round(float(np.sqrt(cov_indep[0, 0])), 5),
            "sigma_diff_S8": round(float(np.sqrt(cov_indep[1, 1])), 5),
            "dS8_sigma": round(float(diff[1] / np.sqrt(cov_indep[1, 1])), 3),
            "dOm_sigma": round(float(diff[0] / np.sqrt(cov_indep[0, 0])), 3),
            "chi2_2d": round(c2_indep, 3),
            "pte_2d": round(pte_indep, 5),
            "n_sigma_2d": round(nsig_indep, 3),
        },
        "corr_post_cov": {
            "sigma_diff_Om": round(float(np.sqrt(cov_diff_post_corr[0, 0])), 5),
            "sigma_diff_S8": round(float(np.sqrt(cov_diff_post_corr[1, 1])), 5),
            "dS8_sigma": round(float(diff[1] / np.sqrt(cov_diff_post_corr[1, 1])), 3),
            "dOm_sigma": round(float(diff[0] / np.sqrt(cov_diff_post_corr[0, 0])), 3),
            "chi2_2d": round(c2_pcorr, 3),
            "pte_2d": round(pte_pcorr, 5),
            "n_sigma_2d": round(nsig_pcorr, 3),
        },
        "corr_data_sandwich": {
            "sigma_diff_Om": round(float(np.sqrt(cov_diff_sandwich[0, 0])), 5),
            "sigma_diff_S8": round(float(np.sqrt(cov_diff_sandwich[1, 1])), 5),
            "dS8_sigma": round(float(diff[1] / np.sqrt(cov_diff_sandwich[1, 1])), 3),
            "dOm_sigma": round(float(diff[0] / np.sqrt(cov_diff_sandwich[0, 0])), 3),
            "chi2_2d": round(c2_sand, 3),
            "pte_2d": round(pte_sand, 5),
            "n_sigma_2d": round(nsig_sand, 3),
        },
    }

    # 3. Correlated Raveri & Doux Q_UDM: Cov(hat_theta_3x2 - hat_theta_B) via linear operator K_3x2 - K_B_pad
    if (
        diff_cosmo_3x2_minus_B is not None
        and J_3x2 is not None
        and C_inv_3x2 is not None
        and prior_iv_3x2 is not None
        and C_full is not None
        and idx_B_in_full is not None
    ):
        F_3 = J_3x2.T @ C_inv_3x2 @ J_3x2 + np.diag(prior_iv_3x2)
        K_3 = np.linalg.solve(F_3, J_3x2.T @ C_inv_3x2)[:2, :]  # (2, n_full)
        K_B_pad = np.zeros_like(K_3)
        K_B_pad[:, idx_B_in_full] = K_B
        D_op = K_3 - K_B_pad
        cov_udm = D_op @ C_full @ D_op.T
        d_udm = np.asarray(diff_cosmo_3x2_minus_B, dtype=np.float64)
        c2_udm = float(d_udm @ np.linalg.solve(cov_udm, d_udm))
        pte_udm, nsig_udm = _chi2_to_nsigma(c2_udm, 2.0)
        out["q_udm_corr"] = {
            "dOm_3x2_minus_2x2": round(float(d_udm[0]), 5),
            "dS8_3x2_minus_2x2": round(float(d_udm[1]), 5),
            "Q_UDM": round(c2_udm, 3),
            "dof": 2,
            "pte": round(pte_udm, 5),
            "n_sigma": round(nsig_udm, 3),
        }

    # 4. Q_DMAP (correlated split-cosmology LRT under full C_3x2pt, plus naive indep Q_DMAP)
    if chi2_3x2_shared is not None and chi2_3x2_split is not None:
        qdmap_corr = max(float(chi2_3x2_shared) - float(chi2_3x2_split), 0.0)
        pte_qd, nsig_qd = _chi2_to_nsigma(qdmap_corr, 2.0)
        out["q_dmap_corr"] = {
            "chi2_3x2pt_shared": round(float(chi2_3x2_shared), 3),
            "chi2_3x2pt_split_cosmo": round(float(chi2_3x2_split), 3),
            "Q_DMAP": round(qdmap_corr, 3),
            "dof": 2,
            "pte": round(pte_qd, 5),
            "n_sigma": round(nsig_qd, 3),
        }
    if chi2_3x2_shared is not None and chi2_A is not None and chi2_B is not None:
        qdmap_ind = float(chi2_3x2_shared) - (float(chi2_A) + float(chi2_B))
        pte_qi, nsig_qi = _chi2_to_nsigma(max(qdmap_ind, 0.0), 2.0)
        out["q_dmap_indep_naive"] = {
            "chi2_3x2pt_shared": round(float(chi2_3x2_shared), 3),
            "chi2_CS": round(float(chi2_A), 3),
            "chi2_2x2pt": round(float(chi2_B), 3),
            "Q_DMAP_naive": round(qdmap_ind, 3),
            "dof": 2,
            "pte": round(pte_qi, 5),
            "n_sigma": round(nsig_qi, 3),
        }

    return out
