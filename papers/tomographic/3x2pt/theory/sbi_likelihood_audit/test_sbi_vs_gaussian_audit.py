"""Physics & statistical invariant tests for the UNIONS 3x2pt + beyond-2pt SBI likelihood audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_THEORY_DIR = Path(__file__).resolve().parents[1]
if str(_THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(_THEORY_DIR))

from sbi_likelihood_audit.sbi_npe_and_calibration import (  # noqa: E402
    compare_posteriors,
    compute_sbc,
    compute_tarp,
    train_mdn_npe,
)
from sbi_likelihood_audit.unions_3x2pt_forward import (  # noqa: E402
    compute_patchy_mask_nu_eff,
    eval_grid_posteriors,
    make_bandpowers,
    precompute_grid_likelihood_ingredients,
    sample_wishart_bandpowers,
    wishart_cov_vech,
)


def test_tarp_and_sbc_exact_vs_miscalibrated():
    """TARP & SBC pass on an exact 2D Gaussian-Gaussian posterior and catch overconfidence/bias."""
    rng = np.random.default_rng(0)
    n_sim = 400
    n_samp = 500
    # Prior: N(0, I_2); Likelihood: x | theta ~ N(theta, 0.5^2 I_2)
    # Exact posterior: theta | x ~ N(0.8 x, (0.2)^0.5^2 I_2) -> var = 1 / (1 + 4) = 0.2
    sigma_n = 0.5
    post_var = 1.0 / (1.0 + 1.0 / sigma_n**2)
    post_sd = np.sqrt(post_var)

    theta_true = rng.standard_normal((n_sim, 2))
    x_obs = theta_true + sigma_n * rng.standard_normal((n_sim, 2))
    post_mean = (post_var / sigma_n**2) * x_obs

    exact_samp = post_mean[:, None, :] + post_sd * rng.standard_normal((n_sim, n_samp, 2))
    tarp_ex = compute_tarp(theta_true, exact_samp, n_alpha=41, seed=1)
    sbc_ex = compute_sbc(theta_true, exact_samp, ["p0", "p1"])

    assert tarp_ex["ece"] < 0.035, f"Exact posterior failed TARP: ECE={tarp_ex['ece']}"
    assert abs(tarp_ex["delta_cov_68"]) < 0.05
    assert sbc_ex["p0"]["ks_pvalue"] > 0.01
    assert abs(sbc_ex["p0"]["rank_std_ratio"] - 1.0) < 0.12

    # 2x overconfident posterior (half the true std) must trigger strong under-coverage
    overconf_samp = post_mean[:, None, :] + (0.5 * post_sd) * rng.standard_normal(
        (n_sim, n_samp, 2)
    )
    tarp_oc = compute_tarp(theta_true, overconf_samp, n_alpha=41, seed=1)
    sbc_oc = compute_sbc(theta_true, overconf_samp, ["p0", "p1"])
    assert tarp_oc["delta_cov_68"] < -0.08
    assert sbc_oc["p0"]["cov_68_1d"] < 0.45
    assert sbc_oc["p0"]["rank_std_ratio"] > 1.15

    # +0.6 sigma biased posterior must trigger SBC rank-mean bias
    biased_samp = exact_samp + 0.6 * post_sd
    sbc_b = compute_sbc(theta_true, biased_samp, ["p0", "p1"])
    assert sbc_b["p0"]["rank_mean_bias"] < -0.10


def test_mdn_npe_recovers_analytic_correlated_posterior():
    """Pure-JAX Ensemble MDN-NPE + MOPED recovers an analytic correlated 2D posterior to <0.10 sigma."""
    from sbi_likelihood_audit.sbi_npe_and_calibration import fit_moped_compressor

    rng = np.random.default_rng(7)
    n_tr, n_te = 2400, 250
    # Prior: N(0, I_2), Observation: x = A theta + eps, eps ~ N(0, R)
    A = np.array([[1.2, 0.5], [-0.4, 1.0], [0.7, -0.8]])
    R = np.diag([0.25, 0.30, 0.20])
    R_inv = np.linalg.inv(R)
    post_prec = np.eye(2) + A.T @ R_inv @ A
    post_cov = np.linalg.inv(post_prec)
    post_L = np.linalg.cholesky(post_cov)

    th_tr = rng.standard_normal((n_tr, 2))
    x_tr = th_tr @ A.T + rng.multivariate_normal(np.zeros(3), R, size=n_tr)
    th_te = rng.standard_normal((n_te, 2))
    x_te = th_te @ A.T + rng.multivariate_normal(np.zeros(3), R, size=n_te)

    comp_moped = fit_moped_compressor(np.zeros(3), A, R_inv)
    z_tr = comp_moped.transform(x_tr)
    z_te = comp_moped.transform(x_te)

    npe = train_mdn_npe(
        z_tr,
        th_tr,
        n_ensemble=3,
        n_comp=3,
        hidden_dims=(48, 48),
        n_epochs=220,
        seed=42,
    )
    sbi_samp = npe.sample(z_te, n_samples=1000, seed=43)

    # Exact analytic posterior samples
    mu_exact = (x_te @ R_inv @ A) @ post_cov.T
    ex_samp = mu_exact[:, None, :] + np.einsum(
        "ij,nmj->nmi", post_L, rng.standard_normal((n_te, 1000, 2))
    )

    comp = compare_posteriors(sbi_samp, ex_samp, ["p0", "p1"])
    tarp = compute_tarp(th_te, sbi_samp, n_alpha=41, seed=44)
    assert abs(comp["p0"]["mean_bias_sigma"]) < 0.10
    assert abs(comp["p1"]["mean_bias_sigma"]) < 0.10
    assert comp["p0"]["rms_shift_sigma"] < 0.18
    assert comp["p1"]["rms_shift_sigma"] < 0.18
    assert abs(comp["p0"]["mean_width_err_pct"]) < 8.0
    assert tarp["ece"] < 0.04


def test_wishart_bartlett_moments_and_high_nu_gaussian_limit():
    """Bartlett Wishart matches exact Knox covariance and converges to Gaussian at high nu."""
    rng = np.random.default_rng(12)
    C0 = np.array([[2.0, 0.7, 0.2], [0.7, 1.5, 0.4], [0.2, 0.4, 1.0]])
    nu_nonint = 43.7
    draws = sample_wishart_bandpowers(C0[None, :, :], np.array([nu_nonint]), 8000, rng)[:, 0]

    # Exact mean and covariance of vech(C_hat)
    iu, ju = np.triu_indices(3)
    vech_draws = draws[:, iu, ju]
    mean_emp = np.mean(vech_draws, axis=0)
    cov_emp = np.cov(vech_draws, rowvar=False, ddof=1)
    cov_ana = wishart_cov_vech(C0, nu_nonint)

    np.testing.assert_allclose(mean_emp, C0[iu, ju], rtol=0.02)
    np.testing.assert_allclose(cov_emp, cov_ana, rtol=0.08, atol=0.01)

    # High-nu convergence: Wishart vs fixed-C Gaussian posteriors agree to <0.05 sigma at nu=20000
    om_vals = np.linspace(0.29, 0.33, 65)
    s8_vals = np.linspace(0.80, 0.84, 65)
    C_grid = np.zeros((65, 65, 1, 2, 2))
    for io, om in enumerate(om_vals):
        for is8, s8 in enumerate(s8_vals):
            C_grid[io, is8, 0] = np.array(
                [
                    [1.0 + 3.0 * (s8 - 0.82), 0.3 + 1.5 * (om - 0.31)],
                    [0.3 + 1.5 * (om - 0.31), 0.9 + 2.0 * (om - 0.31) + 2.0 * (s8 - 0.82)],
                ]
            )
    nu_hi = np.array([20000.0])
    C_fid = C_grid[32, 32]
    C_hat = sample_wishart_bandpowers(C_fid, nu_hi, 40, rng)
    ing = precompute_grid_likelihood_ingredients(C_grid, nu_hi, C_fid)
    posts = eval_grid_posteriors(
        C_hat, ing, om_vals, s8_vals, n_samples=2500, seed=5, methods=("wishart", "gauss_fix")
    )
    comp = compare_posteriors(posts["gauss_fix"], posts["wishart"], ["om", "s8"])
    assert comp["s8"]["rms_shift_sigma"] < 0.05
    assert abs(comp["s8"]["mean_width_err_pct"]) < 4.0


def test_patchy_mask_reduces_effective_modes():
    """Decoupled curved-sky UNIONS patchy mask reduces nu_eff below naive f_sky at low ell."""
    edges, B, ell_eff, _ = make_bandpowers(ell_min=20, ell_max=600, n_bands=12)
    nu = compute_patchy_mask_nu_eff(edges, B, lmax=600, nside=128)
    assert np.all(nu["nu_patchy_gg"] < nu["nu_naive_gg"])
    assert np.all(nu["nu_patchy_ll"] < nu["nu_naive_ll"])
    # Lowest ell band loses at least 15% of independent modes to patchy-mask coupling
    assert nu["ratio_patchy_gg"][0] < 0.85
    assert nu["ratio_patchy_ll"][0] < 0.85
