#!/usr/bin/env python3
"""Unit tests for River 4 Wave 9: multi-footprint hybrid covariance, alpha_mag marginalization,
EFT prior presets, and exact nonlinear MAP/profile-likelihood forensics (strictly synthetic)."""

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


def test_hybrid_multitracer_cov_psd_and_area_scaling() -> None:
    """Verify per-bin hybrid footprint areas produce strictly PSD cov and scale L5 variance properly."""
    from cov_3d_2d_crosscov import compute_joint_multitracer_covariance
    from theory_3x2pt import ThreeByTwoEngine, load_analysis_config

    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    b1_lsx = np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64)
    b1_fr = np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64)
    n_fr = list(eng_fr.lens_meta["n_bar_arcmin2"])

    c_unif = compute_joint_multitracer_covariance(
        eng_lsx, eng_fr, 0.30, 0.80, b1_lsx, b1_fr,
        area_cs=4582.41, area_lsx=4582.41, area_fr=3722.43,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
        area_fr_per_bin=[3722.43] * 5,
    )
    c_hyb = compute_joint_multitracer_covariance(
        eng_lsx, eng_fr, 0.30, 0.80, b1_lsx, b1_fr,
        area_cs=4582.41, area_lsx=4582.41, area_fr=3722.43,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
        area_fr_per_bin=[3722.43, 3722.43, 3722.43, 3722.43, 3073.17],
    )
    eigs_hyb = np.linalg.eigvalsh(c_hyb["cov_total"])
    assert float(eigs_hyb[0]) > 0.0
    # L1-L4 w(theta) diagonal must match identically; L5 w(theta) diagonal must be strictly larger!
    n_th = len(eng_lsx.theta_arcmin)
    # w_fr blocks are the last 5 blocks
    w_l1_slice = slice((len(c_hyb["blocks"]) - 5) * n_th, (len(c_hyb["blocks"]) - 4) * n_th)
    w_l5_slice = slice((len(c_hyb["blocks"]) - 1) * n_th, len(c_hyb["blocks"]) * n_th)
    assert np.allclose(
        np.diag(c_hyb["cov_total"])[w_l1_slice],
        np.diag(c_unif["cov_total"])[w_l1_slice],
        rtol=1e-12,
    )
    ratio_l5 = np.diag(c_hyb["cov_total"])[w_l5_slice] / np.diag(c_unif["cov_total"])[w_l5_slice]
    assert np.all(ratio_l5 > 1.15)


def test_alpha_mag_marginalization_jit_parity() -> None:
    """Verify dynamic alpha_fr_4 sampling in JIT 2D predictor matches exact ThreeByTwoEngine."""
    from exact_nonlinear_sampler import (
        build_jit_2d_exact_and_table_predictors,
        build_multitracer_param_spec,
    )
    from theory_3x2pt import ThreeByTwoEngine, load_analysis_config
    from wave7_lsx3d_joint_validation import _make_2d_predictor

    cfg = load_analysis_config()
    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta = dict(eng_fr.lens_meta)
    eng_fr.lens_meta["alpha_mag"] = [0.84, 0.62, 1.27, 2.61, 5.43]
    eng_fr.lens_meta["alpha_mag_sigma"] = [0.11, 0.11, 0.12, 0.17, 0.60]

    n_th = len(eng_lsx.theta_arcmin)
    n_full = (10 + 10 + 20 + 5 + 20 + 5) * n_th
    keep_2d = np.zeros(n_full, dtype=bool)
    keep_2d[::7] = True

    pnames, pmean, psig, lo, hi = build_multitracer_param_spec(
        eng_lsx, eng_fr, cfg, use_eft=True, marg_alpha_fr_bins=(4,)
    )
    assert "alpha_fr_4" in pnames
    assert np.isclose(pmean["alpha_fr_4"], 5.43)
    assert np.isclose(psig["alpha_fr_4"], 0.60)

    exact_jit, _ = build_jit_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep_2d, pnames, cfg)
    th = np.array([pmean[p] for p in pnames], dtype=np.float64)
    # Perturb alpha_fr_4 by +1.0 and compare against engine with updated alpha_mag[4]
    th[pnames.index("alpha_fr_4")] = 6.43
    y_jit = np.asarray(exact_jit(jnp.asarray(th)), dtype=np.float64)

    eng_fr_ref = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr_ref.lens_meta = dict(eng_fr.lens_meta)
    eng_fr_ref.lens_meta["alpha_mag"] = [0.84, 0.62, 1.27, 2.61, 6.43]
    pred_ref = _make_2d_predictor(eng_lsx, eng_fr_ref, keep_2d)
    y_ref = pred_ref(dict(zip(pnames, th)))
    rel = float(np.max(np.abs(y_jit - y_ref) / np.maximum(np.abs(y_ref), 1e-12)))
    assert rel < 1e-11


def test_eft_prior_presets_and_map_profile() -> None:
    """Verify EFT prior presets, P0-only tightening, and exact MAP/profile-likelihood solver."""
    from wave9_kmax_forensics import (
        analyze_eft_nuisance_eigenmodes,
        apply_eft_prior_preset,
        solve_exact_map_and_fisher,
    )

    pnames = ["omega_m", "S_8", "b1_3d_z1", "b2_3d_z1", "c0_3d_z1", "c2_3d_z1", "a0_3d_z1", "a2_3d_z1", "sr_3d_z1"]
    pmean = {p: 0.0 for p in pnames}
    pmean["omega_m"], pmean["S_8"], pmean["b1_3d_z1"], pmean["sr_3d_z1"] = 0.30, 0.80, 1.5, 35.0
    psig = {p: 1.0 for p in pnames}
    lo = np.full(len(pnames), -100.0)
    hi = np.full(len(pnames), 100.0)

    pm_p0, ps_p0, _, _ = apply_eft_prior_preset(pnames, pmean, psig, lo, hi, "phys_mod", ells_fit=(0,))
    assert np.isclose(ps_p0["c0_3d_z1"], 15.0)
    assert np.isclose(ps_p0["c2_3d_z1"], 1e-2)
    assert np.isclose(ps_p0["a2_3d_z1"], 1e-2)

    # Synthetic nonlinear test for solve_exact_map_and_fisher & profile scan
    p_s = ["omega_m", "S_8", "c0_3d_z1"]
    pm_s = {"omega_m": 0.30, "S_8": 0.80, "c0_3d_z1": 0.0}
    ps_s = {"omega_m": 0.5, "S_8": 0.5, "c0_3d_z1": 15.0}
    lo_s = np.array([0.1, 0.4, -50.0])
    hi_s = np.array([0.6, 1.2, 50.0])

    @jax.jit
    def pred_fn(th: jax.Array) -> jax.Array:
        dx = (th[0] - 0.31) * 100.0
        dy = (th[1] - 0.79) * 50.0
        return jnp.array([dx + 0.02 * th[2], dy + 0.1 * dx**2, 0.1 * th[2]])

    th_true = np.array([0.32, 0.78, 2.0])
    pm_s = {"omega_m": float(th_true[0]), "S_8": float(th_true[1]), "c0_3d_z1": float(th_true[2])}
    y_obs = np.asarray(pred_fn(jnp.asarray(th_true)), dtype=np.float64)
    C_inv = np.diag([1.0, 1.0, 4.0])
    res = solve_exact_map_and_fisher(
        y_obs, C_inv, pred_fn, p_s, pm_s, ps_s, lo_s, hi_s,
        init_center={"omega_m": 0.30, "S_8": 0.80, "c0_3d_z1": 0.0}, n_gn=8,
    )
    assert res["chi2_map"] < 1e-4
    assert np.isclose(res["th_map"][0], th_true[0], atol=2e-3)

    # Profile scan at fixed omega_m = true must have lower obj than offset omega_m
    r_at = solve_exact_map_and_fisher(
        y_obs, C_inv, pred_fn, p_s, pm_s, ps_s, lo_s, hi_s,
        init_center=res["center"], fixed_params={"omega_m": float(res["th_map"][0])},
    )
    r_off = solve_exact_map_and_fisher(
        y_obs, C_inv, pred_fn, p_s, pm_s, ps_s, lo_s, hi_s,
        init_center=res["center"], fixed_params={"omega_m": float(res["th_map"][0]) + 0.02},
    )
    assert r_off["obj_map"] > r_at["obj_map"] + 1.0

    eig = analyze_eft_nuisance_eigenmodes(res, ps_s)
    assert eig["n_eft_nuis"] == 1
    assert "c0_3d_z1" in eig["per_param"]
