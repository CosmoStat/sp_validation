"""Unit smoke tests for fullshape_obs core utilities, CV systematics, and radial smearing."""

from __future__ import annotations

import numpy as np

from fullshape_obs.radial_smearing import predict_p2_over_p0
from fullshape_obs.systematics import fit_cv_ridge_weights
from fullshape_obs.utils import FlatLCDMBackground, radec_z_to_cartesian


def test_background_and_coords():
    bg = FlatLCDMBackground(0.31)
    z = np.array([0.0, 0.1, 0.3, 0.5])
    chi = bg.chi(z)
    assert chi[0] == 0.0
    assert np.all(np.diff(chi) > 0)
    # At z=0.5, chi ~ 1300 Mpc/h for Omega_m=0.31
    assert 1250.0 < chi[-1] < 1360.0
    pos = radec_z_to_cartesian(np.array([0.0, 90.0]), np.array([0.0, 0.0]), np.array([0.3, 0.3]), bg)
    assert np.isclose(np.linalg.norm(pos[0]), bg.chi(0.3))
    assert np.isclose(pos[1, 1], bg.chi(0.3))


def test_cv_ridge_weights_recovers_signal_and_rejects_noise():
    rng = np.random.default_rng(7)
    n_pix = 4000
    pix = np.arange(n_pix, dtype=np.int32) * 100
    ran = rng.uniform(50.0, 150.0, size=n_pix)
    X = rng.normal(size=(n_pix, 4))

    # Case 1: pure noise -> OOF R^2 should be <= ~0, weights stay near 1
    gal_noise = ran * (1.0 + rng.normal(0.0, 0.05, size=n_pix))
    w_noise, diag_noise = fit_cv_ridge_weights(gal_noise, ran, X, pix)
    assert diag_noise["oof_r2"] < 0.02
    assert np.std(w_noise) < 0.05

    # Case 2: strong linear systematic trend -> positive OOF R^2 and weights flatten it
    gal_sys = ran * np.clip(1.0 + 0.15 * X[:, 0] - 0.10 * X[:, 1] + rng.normal(0.0, 0.03, size=n_pix), 0.3, 3.0)
    w_sys, diag_sys = fit_cv_ridge_weights(gal_sys, ran, X, pix)
    assert diag_sys["oof_r2"] > 0.7
    assert diag_sys["applied"] is True
    # Weighted galaxy count should have much smaller correlation with X[:, 0]
    corr_before = abs(np.corrcoef(gal_sys / ran, X[:, 0])[0, 1])
    corr_after = abs(np.corrcoef((gal_sys * w_sys) / ran, X[:, 0])[0, 1])
    assert corr_after < 0.2 * corr_before


def test_predict_p2_over_p0_limits():
    k_par = np.linspace(0.0, 0.5, 501)
    # No damping (D=1): Kaiser P2/P0 = (4/3 beta + 4/7 beta^2) / (1 + 2/3 beta + 1/5 beta^2)
    beta = 0.4
    d_one = np.ones_like(k_par)
    r_kaiser = predict_p2_over_p0(np.array([0.05, 0.10]), k_par, d_one, beta=beta)
    expected = (4.0 / 3.0 * beta + 4.0 / 7.0 * beta ** 2) / (1.0 + 2.0 / 3.0 * beta + 1.0 / 5.0 * beta ** 2)
    assert np.allclose(r_kaiser, expected, rtol=1e-4)

    # Strong Gaussian damping (sigma = 30 Mpc/h): at k=0.15, P2/P0 must be strongly negative
    d_gauss = np.exp(-((k_par * 30.0) ** 2))
    r_damp = predict_p2_over_p0(np.array([0.01, 0.15]), k_par, d_gauss, beta=beta)
    assert r_damp[0] > 0.0
    assert r_damp[1] < -0.5


if __name__ == "__main__":
    test_background_and_coords()
    test_cv_ridge_weights_recovers_signal_and_rejects_noise()
    test_predict_p2_over_p0_limits()
    print("ALL SMOKE TESTS PASSED")
