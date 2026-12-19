"""Unit and blinding-wall tests for Curiosity Delta Burst 32."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sr_and_split_model import (
    EXPECTED_BLIND_ID,
    EXPECTED_BLIND_SHA256,
    assert_blinding_wall,
    assert_positive_definite,
    compute_gx_null_ratios,
    compute_scale_averaged_sr,
    compute_scale_averaged_sr_prediction,
    evaluate_pure_null_chi2,
    evaluate_split_difference_null,
    evaluate_sr_goodness_of_fit,
    fisher_laplace_split_cosmo_shift,
    select_sr_theta_mask,
    zero_center_deltas,
)


def _synthetic_gt_and_cov():
    theta = np.geomspace(2.834, 225.505, 20)
    chi_l = np.array([835.0, 1170.0, 1545.0, 1855.0, 2130.0])
    # Synthetic geometric efficiency matrix (5 lens x 4 source)
    geom = np.array(
        [
            [0.12, 0.42, 0.68, 1.00],
            [0.03, 0.20, 0.52, 1.00],
            [0.01, 0.08, 0.34, 1.00],
            [0.00, 0.03, 0.19, 1.00],
            [0.00, 0.01, 0.11, 1.00],
        ]
    )
    amp_l = np.array([1.2e-3, 1.0e-3, 0.9e-3, 0.8e-3, 0.7e-3])
    gt = amp_l[:, None, None] * geom[:, :, None] * ((theta / 10.0) ** (-0.8))[None, None, :]
    n_tot = 5 * 4 * 20
    # Correlated positive-definite covariance with ~2% noise on S4
    diag = np.full(n_tot, (1.5e-5) ** 2)
    idx = np.arange(n_tot)
    corr = 0.25 * np.exp(-np.abs(idx[:, None] - idx[None, :]) / 3.0) + 0.75 * np.eye(n_tot)
    cov_gt = np.sqrt(diag)[:, None] * corr * np.sqrt(diag)[None, :]
    return theta, chi_l, geom, gt, cov_gt


def test_blinding_wall_enforces_unblinded_false_and_zero_centering():
    good = {
        "unblinded": False,
        "blind_id": EXPECTED_BLIND_ID,
        "blind_sha256": EXPECTED_BLIND_SHA256,
        "ref_zero_center_abs_mean": 0.0,
        "splits": {"north_vs_south": {"delta_S_8": 0.003, "delta_omega_m": -0.004}},
    }
    assert_blinding_wall(good)

    bad_unblind = dict(good, unblinded=True)
    with pytest.raises(AssertionError, match="unblinded"):
        assert_blinding_wall(bad_unblind)

    bad_ref = dict(good, ref_zero_center_abs_mean=1e-9)
    with pytest.raises(AssertionError, match="ref_zero_center_abs_mean"):
        assert_blinding_wall(bad_ref)

    bad_key = dict(good, nested={"S_8_mean": 0.78})
    with pytest.raises(AssertionError, match="forbidden"):
        assert_blinding_wall(bad_key)

    deltas, ref_check = zero_center_deltas(np.array([0.81, 0.79]), 0.80)
    assert np.allclose(deltas, np.array([0.01, -0.01]))
    assert ref_check < 1e-12


def test_shear_ratio_exact_noiseless_recovery_and_jacobian_vs_mc():
    theta, chi_l, geom, gt, cov_gt = _synthetic_gt_and_cov()
    mask = select_sr_theta_mask(theta, chi_l, r_min_mpch=2.0, r_max_mpch=6.0)
    assert mask.shape == (5, 20)
    assert np.all(mask.sum(axis=1) >= 4)

    sr = compute_scale_averaged_sr(gt, cov_gt, theta, chi_l, r_min_mpch=2.0, r_max_mpch=6.0, n_mc=3000, seed=42)
    r_pred = compute_scale_averaged_sr_prediction(gt, theta, chi_l, r_min_mpch=2.0, r_max_mpch=6.0)

    expected = geom[:, :3].reshape(-1)
    assert np.allclose(sr["ratios"], expected, atol=1e-12)
    assert np.allclose(r_pred, expected, atol=1e-12)
    assert assert_positive_definite(sr["cov_sr_analytic"], "cov_sr_analytic") > 0.0
    # MC std matches analytic Jacobian std closely
    assert abs(sr["mc_check"]["median_std_mc_over_analytic"] - 1.0) < 0.08
    assert sr["mc_check"]["max_abs_mc_bias_over_sigma"] < 0.15

    gof = evaluate_sr_goodness_of_fit(sr["ratios"], r_pred, sr["cov_sr_analytic"])
    assert gof["chi2"] < 1e-20
    assert gof["dof"] == 15
    assert gof["pte"] > 0.9999


def test_gx_null_ratios_and_covariance_positivity():
    theta, chi_l, _, gt, _ = _synthetic_gt_and_cov()
    rng = np.random.default_rng(7)
    gx = rng.normal(0.0, 1e-5, size=gt.shape)
    bar_gt_ref = np.full(5, 1e-3)
    cov_gx_bar = np.eye(20) * (1e-5) ** 2
    res = compute_gx_null_ratios(gx, bar_gt_ref, cov_gx_bar, theta, chi_l)
    assert assert_positive_definite(res["cov_rx"], "cov_rx") > 0.0
    assert res["dof"] == 15
    assert 0.0 <= res["pte"] <= 1.0


def test_split_difference_null_and_fisher_shift_cancel_blind():
    rng = np.random.default_rng(123)
    n = 40
    A = rng.normal(size=(n, n))
    cov_full = (A @ A.T) / n + 0.5 * np.eye(n)
    blind_shift = rng.normal(0.5, 0.2, size=n)
    dv_low = rng.normal(0.0, 0.1, size=n) + blind_shift
    dv_high = dv_low + rng.normal(0.0, 0.01, size=n)

    # Identical blind shift cancels algebraically
    r1 = evaluate_split_difference_null(dv_high, dv_low, cov_full, np.ones(n, dtype=bool))
    r2 = evaluate_split_difference_null(dv_high - blind_shift, dv_low - blind_shift, cov_full, np.ones(n, dtype=bool))
    assert np.isclose(r1["chi2"], r2["chi2"], rtol=1e-12, atol=1e-12)
    assert r1["area_factor"] == pytest.approx(4.0)

    J = rng.normal(size=(n, 3))
    P = np.diag([1.0 / 0.1**2, 1.0 / 0.1**2, 1.0 / 0.5**2])
    sh = fisher_laplace_split_cosmo_shift(dv_high - dv_low, 4.0 * cov_full, J, P)
    assert np.isfinite(sh["delta_S_8"])
    assert np.isfinite(sh["delta_omega_m"])
    assert sh["sigma_delta_S_8"] > 0.0
    assert 0.0 <= sh["pte_2d"] <= 1.0


def test_exported_summary_json_if_present():
    p = Path("/project/6001537/cmurray/holiday_watershed/delta/delta_burst32_sr_and_split_nulls_summary.json")
    if not p.exists():
        pytest.skip("Summary JSON not yet generated")
    with open(p) as f:
        data = json.load(f)
    assert_blinding_wall(data)
    assert data["shear_ratio"]["cov_sr_analytic_min_eig"] > 0.0
    assert data["shear_ratio"]["cov_sr_jk_min_eig"] > 0.0
    assert len(data["survey_splits"]) >= 5
