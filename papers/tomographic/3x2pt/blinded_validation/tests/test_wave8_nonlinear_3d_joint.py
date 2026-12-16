#!/usr/bin/env python3
"""Unit tests for River 4 Wave 8: exact nonlinear MCMC, 3D covariance calibration,
and physical 2D x 3D transverse cross-covariance (strictly synthetic, no real data)."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent.parent
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

NARC_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w5/src")
if NARC_SRC.exists() and str(NARC_SRC) not in sys.path:
    sys.path.insert(0, str(NARC_SRC))


def test_exact_nonlinear_mcmc_curved_posterior() -> None:
    """Verify exact nonlinear MCMC recovers a curved (non-Gaussian) posterior with rhat<1.01 and nl_dchi2==0."""
    from exact_nonlinear_sampler import run_exact_nonlinear_mcmc

    # Synthetic 3-parameter strongly nonlinear model: y = [x0, x1 + 0.6*x0^2, x2 * exp(0.3*x0)]
    pnames = ["omega_m", "S_8", "nuis_0"]
    p_mean = {"omega_m": 0.30, "S_8": 0.80, "nuis_0": 1.0}
    p_sig = {"omega_m": 0.5, "S_8": 0.5, "nuis_0": 1.0}
    lo = np.array([0.05, 0.30, 0.1], dtype=np.float64)
    hi = np.array([0.65, 1.30, 3.0], dtype=np.float64)

    @jax.jit
    def pred_fn(theta: jax.Array) -> jax.Array:
        dx = (theta[0] - 0.30) * 10.0
        dy = (theta[1] - 0.80) * 10.0
        return jnp.array([
            dx,
            dy + 0.45 * (dx**2),
            theta[2] * jnp.exp(0.25 * dx),
            dx - 0.3 * dy + 0.15 * (theta[2] - 1.0) ** 2,
        ])

    th_true = np.array([0.32, 0.78, 1.15], dtype=np.float64)
    p_mean = {"omega_m": float(th_true[0]), "S_8": float(th_true[1]), "nuis_0": float(th_true[2])}
    y_obs = np.asarray(pred_fn(jnp.asarray(th_true)), dtype=np.float64)
    C_inv = np.diag([4.0, 4.0, 25.0, 4.0])

    res = run_exact_nonlinear_mcmc(
        y_obs, C_inv, pred_fn, pnames, p_mean, p_sig, lo, hi,
        seed=42, n_gn=6, init_center={"omega_m": 0.29, "S_8": 0.81, "nuis_0": 0.95},
        n_chains=8, n_burn=300, n_steps=1000, check_nl_samples=16,
    )
    assert res["chi2_map"] < 1e-5
    assert res["rhat_max"] < 1.01
    assert res["nl_check_max_dchi2"] < 1e-10
    assert res["nl_check_med_dchi2"] < 1e-10
    # Nonlinear surrogate must actually differ from exact on this curved model!
    assert res["linearized_comparison"]["surrogate_med_dchi2_at_nl_draws"] > 0.01
    # MAP recovers truth
    assert np.isclose(res["center"]["omega_m"], th_true[0], atol=1e-3)
    assert np.isclose(res["center"]["S_8"], th_true[1], atol=1e-3)


def test_rebin_matrix_k2_and_joint_cov_psd() -> None:
    """Verify k^2-weighted rebinning weights sum to 1 and assemble_joint_2d3d_covariance PSD/Schur checks."""
    from cov_3d_2d_crosscov import _rebin_matrix_k2, assemble_joint_2d3d_covariance

    k_fit = np.linspace(0.0225, 0.1975, 36)
    B, k_eff = _rebin_matrix_k2(k_fit, n_ells=2, group_size=3)
    assert B.shape == (24, 72)
    assert len(k_eff) == 12
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diff(k_eff) > 0)

    # Synthetic PSD 2D + 3D + valid cross-covariance
    rng = np.random.default_rng(7)
    n2, n3 = 20, 12
    A = rng.normal(size=(n2 + n3, n2 + n3 + 10))
    C_full = (A @ A.T) / (n2 + n3 + 10)
    C_2d = C_full[:n2, :n2]
    C_3d = C_full[n2:, n2:]
    C_23 = 0.25 * C_full[:n2, n2:]

    C_j, C_j_inv, diag = assemble_joint_2d3d_covariance(C_2d, C_3d, C_23, lw_2d_lam=0.02)
    assert diag["psd_verified"] is True
    assert diag["min_eig_R_joint"] > 0.0
    assert diag["min_eig_schur_norm"] > 0.0
    assert np.allclose(C_j @ C_j_inv, np.eye(n2 + n3), atol=1e-9)

    # Non-PSD cross-covariance must raise ValueError
    with pytest.raises(ValueError, match="NOT strictly PSD"):
        assemble_joint_2d3d_covariance(C_2d, C_3d, 5.0 * C_full[:n2, n2:], lw_2d_lam=0.02)


def test_calibrated_3d_window_cov_and_rebin3() -> None:
    """Verify window-coupled 3D covariance reduces diagonal vs C_G and improves conditioning under rebin3."""
    from cov_3d_2d_crosscov import build_3d_calibrated_block
    from narcissus.fullshape import window as fwin
    from wave7_lsx3d_joint_validation import LSx3DBlock

    # Construct a synthetic LSx3DBlock with a realistic Gaussian-smoothed WindowMatrix (width ~ 0.012 h/Mpc)
    n_k_out = 40
    n_k_in = 100
    k_out = np.linspace(0.0075, 0.2025, n_k_out)
    k_in = np.linspace(0.002, 0.25, n_k_in)
    dk_in = np.gradient(k_in)
    W_00 = np.exp(-0.5 * ((k_out[:, None] - k_in[None, :]) / 0.012) ** 2) * dk_in[None, :]
    W_00 /= np.maximum(W_00.sum(axis=1, keepdims=True), 1e-12)
    W = np.zeros((3, n_k_out, 3, n_k_in), dtype=np.float64)
    W[0, :, 0, :] = W_00
    W[1, :, 1, :] = W_00
    W[2, :, 2, :] = W_00

    m_k = (k_out >= 0.02) & (k_out <= 0.20)
    k_idx = np.flatnonzero(m_k)
    k_fit = k_out[k_idx]
    n_k = len(k_fit)
    p0 = 15000.0 / (1.0 + (k_fit / 0.05) ** 1.8)
    p2 = 0.25 * p0
    y_raw = np.concatenate([p0, p2])
    # Unwindowed diagonal Gaussian cov
    vol = 5.5e8
    dk = float(np.median(np.diff(k_fit)))
    vk = 4.0 * np.pi * (k_fit**2) * dk
    var0 = 2.0 * ((2.0 * np.pi) ** 3) / (vol * vk) * ((p0 + 130.0) ** 2)
    cov_g = np.diag(np.concatenate([var0, 5.0 * var0]))
    wmat = fwin.WindowMatrix(
        matrix=jnp.asarray(W),
        k_out=jnp.asarray(k_out),
        k_in=jnp.asarray(k_in),
        ells_out=(0, 2, 4),
        ells_in=(0, 2, 4),
        wa_orders_in=(0, 0, 0),
        w_k0=jnp.zeros((3, n_k_out)),
    )
    blk = LSx3DBlock(
        block_id="synth_z1_t0", slice_name="z1_mid", tier_name="spx_t0", z_eff=0.27,
        k_fit=k_fit, k_idx=k_idx, sel_rows=[0, 1], y_raw=y_raw,
        cov=cov_g, cov_inv=np.linalg.inv(cov_g), shotnoise=130.0,
        vol_survey=vol, sigma_r_cat=35.0, wmat=wmat,
    )

    cb_rebin = build_3d_calibrated_block(blk, cov_mode="window_coupled_rebin3", include_ssc=True)
    cb_lw = build_3d_calibrated_block(blk, cov_mode="window_coupled_lw", include_ssc=True)
    assert cb_rebin.diagnostics["lag1_corr_win_p0"] > 0.5
    assert cb_rebin.diagnostics["diag_ratio_win_over_g_p0"] < 0.5
    assert cb_rebin.diagnostics["expected_rchi2_under_Cg"] < 0.5
    assert cb_rebin.diagnostics["min_eig_R"] > 0.0
    assert cb_rebin.diagnostics["cond_R"] < 500.0
    assert cb_lw.diagnostics["min_eig_R"] > 0.0


def test_multitracer_param_spec_4bin_and_5bin() -> None:
    """Verify build_multitracer_param_spec handles both 4-bin (opt_4bin_strat_q70) and 5-bin frostz."""
    from exact_nonlinear_sampler import build_multitracer_param_spec
    from theory_3x2pt import ThreeByTwoEngine, load_analysis_config

    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr5 = ThreeByTwoEngine.create("frostz", cfg)
    p5, _, _, lo5, hi5 = build_multitracer_param_spec(eng_lsx, eng_fr5, cfg, use_eft=True)
    assert len(p5) == 4 + 8 + 3 * 5 + 3 * 5  # 42
    assert len(lo5) == len(hi5) == 42

    # 4-bin frostz engine
    eng_fr4 = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr4.nz_l = eng_fr4.nz_l[:, :4]
    eng_fr4.lens_meta = dict(eng_fr4.lens_meta)
    eng_fr4.lens_meta["n_bins"] = 4
    eng_fr4.lens_meta["b1_fid"] = eng_fr4.lens_meta["b1_fid"][:4]
    eng_fr4.lens_meta["dz_sigma"] = eng_fr4.lens_meta["dz_sigma"][:4]
    p4, _, _, lo4, hi4 = build_multitracer_param_spec(eng_lsx, eng_fr4, cfg, use_eft=True)
    assert len(p4) == 4 + 8 + 3 * 5 + 3 * 4  # 39
    assert len(lo4) == len(hi4) == 39
