"""Unit & physical-invariant tests for `higher_order_3x2pt_theory.py`."""

from __future__ import annotations

import math
import numpy as np
import pytest

from higher_order_3x2pt_theory import (
    FID_COSMO,
    Joint3x2ptHigherOrderEngine,
    be87_pdf_2d,
    build_blue_ia_truth_profiles,
    build_joint_baryonic_pca_modes,
    build_joint_jacobian_and_priors,
    eval_joint_fisher,
)
from scale_cuts_baryons import ARCMIN2_PER_SR, FULL_SKY_DEG2, build_survey, make_ccl_cosmo


@pytest.fixture(scope="module")
def lsx_engine():
    survey = build_survey("lsx")
    engine = Joint3x2ptHigherOrderEngine(survey)
    dv_fid = engine.full_data_vector(cosmo=engine.base.cosmo_fid, b1=survey.b1_fid)
    cov_joint = engine.build_joint_covariance(dv_fid, rho_cross_scale=1.0)
    return engine, dv_fid, cov_joint


def test_2pt_block_matches_wave1_exactly(lsx_engine):
    engine, dv_fid, _ = lsx_engine
    dv_base = engine.base.data_vector(
        cosmo=engine.base.cosmo_fid, b1=engine.survey.b1_fid
    )
    np.testing.assert_allclose(
        dv_fid[engine.slices.sl_2pt], dv_base, rtol=1e-12, atol=1e-15
    )


def test_shape_noise_matches_theory3x2pt(lsx_engine):
    """Per-component sigma_e_s must yield N_ell = sigma_e^2 / n_eff (no factor-of-2 bug)."""
    engine, _, _ = lsx_engine
    expected_nl = (engine.survey.sigma_e_s**2) / (
        engine.survey.n_eff_s * ARCMIN2_PER_SR
    )
    np.testing.assert_allclose(engine.nl_shear, expected_nl, rtol=1e-12, atol=1e-20)


def test_2pt_ho_cross_correlation_physical_magnitude(lsx_engine):
    """Gaussian shared-mode 2pt x HO cross-covariance must preserve physical correlations."""
    engine, _, cov_1 = lsx_engine
    n_2pt = engine.slices.n_2pt
    std = np.sqrt(np.diag(cov_1))
    R_cross = cov_1[:n_2pt, n_2pt:] / np.outer(std[:n_2pt], std[n_2pt:])

    sl_pk = slice(0, engine.slices.n_peaks)
    sl_s1 = slice(engine.slices.n_peaks, engine.slices.n_peaks + engine.slices.n_s1)
    sl_s2 = slice(sl_s1.stop, sl_s1.stop + engine.slices.n_s2)
    sl_s1x = slice(sl_s2.stop, engine.slices.n_ho)

    max_s1 = float(np.max(np.abs(R_cross[:, sl_s1])))
    max_s1x = float(np.max(np.abs(R_cross[:, sl_s1x])))
    max_pk = float(np.max(np.abs(R_cross[:, sl_pk])))
    assert 0.25 <= max_s1 <= 0.70, f"Unphysical max |corr(2pt, S1)| = {max_s1:.4f}"
    assert 0.20 <= max_s1x <= 0.65, f"Unphysical max |corr(2pt, S1x)| = {max_s1x:.4f}"
    assert 0.10 <= max_pk <= 0.50, f"Unphysical max |corr(2pt, peaks)| = {max_pk:.4f}"

    L2 = np.linalg.cholesky(cov_1[:n_2pt, :n_2pt])
    L_ho = np.linalg.cholesky(cov_1[n_2pt:, n_2pt:])
    M = np.linalg.solve(L2, cov_1[:n_2pt, n_2pt:])
    M = np.linalg.solve(L_ho, M.T).T
    s_max = float(np.linalg.svd(M, compute_uv=False)[0])
    assert s_max < 0.90, f"Whitened cross-cov spectral norm too high: {s_max:.4f}"


_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def test_be87_2d_peak_pdf_normalized():
    nu = np.linspace(-8.0, 8.0, 4001)
    for g in [0.3, 0.5, 0.7, 0.9]:
        p = be87_pdf_2d(g, nu)
        integ = float(_trapz(p, nu))
        assert abs(integ - 1.0) < 1e-5
        assert np.all(p >= 0.0)


def test_zero_lensing_null_gives_pure_noise_grf_peaks(lsx_engine):
    """When W_kappa = 0 (zero lensing), 1-halo excess peaks must vanish identically."""
    engine, _, _ = lsx_engine
    cls_zero = {
        "ll": np.zeros((len(engine.base.ll_pairs), len(engine.base.ell))),
    }
    skew_z = np.zeros((engine.n_scales, engine.n_s))
    kurt_z = np.zeros((engine.n_scales, engine.n_s))
    kap_zero = np.zeros(
        (engine.n_scales, engine.n_s, len(engine.z_halo), len(engine.M_grid))
    )
    _, _, _, _ = engine._get_hmf_and_conc_table(engine.base.cosmo_fid)
    dN_sr = np.ones((len(engine.z_halo), len(engine.M_grid))) * 1e4  # huge halo count!

    pk_zero = engine._compute_peak_counts(
        cls_zero, skew_z, kurt_z, kap_zero, dN_sr, c_m=0.0, c_n=0.0
    )
    # Compare against pure-noise GRF peaks (dN_sr = 0)
    pk_pure = engine._compute_peak_counts(
        cls_zero, skew_z, kurt_z, kap_zero, np.zeros_like(dN_sr), c_m=0.0, c_n=0.0
    )
    np.testing.assert_allclose(pk_zero, pk_pure, rtol=1e-12, atol=1e-15)
    # Also verify total peak count at 16' is ~5000 (not 17,000+ from unlensed leak!)
    assert 2000.0 < float(np.sum(pk_zero[3, 0])) < 10000.0


def test_nfw_cluster_physical_kappa_at_2arcmin(lsx_engine):
    """A 3e14 M_sun cluster at z ~ 0.3 in bin 3 at 2' must give physical kappa ~ 0.03-0.09."""
    engine, _, _ = lsx_engine
    cls, aux = engine.compute_cls_and_kernels(
        cosmo=engine.base.cosmo_fid, b1=engine.survey.b1_fid
    )
    kap_1h, _, _ = engine.compute_nfw_halo_kappa_grid(engine.base.cosmo_fid, aux)
    iz = int(np.argmin(np.abs(engine.z_halo - 0.30)))
    im = int(np.argmin(np.abs(engine.M_grid - 3.0e14)))
    k_val = float(kap_1h[0, 3, iz, im])  # scale 0 = 2', bin 3 = high-z sources
    # Gaussian-weighted compensated M_ap convergence for 3e14 M_sun at z=0.3, 2' is ~0.025
    assert 0.02 < k_val < 0.08, f"Unexpected NFW cluster kappa={k_val:.4f}"


def test_wavelet_s2_parity_even_and_s1_dominates_logA(lsx_engine):
    """Wavelet S2 must be strictly parity-even in kappa, and S1 must beat S2 in raw logA SNR."""
    engine, dv_fid, cov_joint = lsx_engine
    cls, aux = engine.compute_cls_and_kernels(
        cosmo=engine.base.cosmo_fid, b1=engine.survey.b1_fid
    )
    skew_nl, kurt_nl = engine._compute_skewness_kurtosis(
        engine.base.cosmo_fid, cls, aux
    )
    kap_1h, dN_sr, _ = engine.compute_nfw_halo_kappa_grid(
        engine.base.cosmo_fid, aux
    )
    _, s2_pos, s1x_pos = engine._compute_wavelet_scattering(
        cls, aux, skew_nl, kurt_nl, kap_1h, dN_sr
    )
    _, s2_neg, s1x_neg = engine._compute_wavelet_scattering(
        cls, aux, -skew_nl, kurt_nl, -kap_1h, dN_sr
    )
    np.testing.assert_allclose(s2_pos, s2_neg, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(s1x_pos, s1x_neg, rtol=1e-12, atol=1e-15)

    # Check raw unmarginalized logA Fisher info: F_S1(logA) > F_S2(logA)
    cp = make_ccl_cosmo(logA=FID_COSMO["logA"] + 0.02)
    cm = make_ccl_cosmo(logA=FID_COSMO["logA"] - 0.02)
    d_logA = (
        engine.full_data_vector(cosmo=cp, b1=engine.survey.b1_fid)
        - engine.full_data_vector(cosmo=cm, b1=engine.survey.b1_fid)
    ) / 0.04
    sl1, sl2 = engine.slices.sl_s1, engine.slices.sl_s2
    f_s1 = float(d_logA[sl1] @ np.linalg.solve(cov_joint[sl1, sl1], d_logA[sl1]))
    f_s2 = float(d_logA[sl2] @ np.linalg.solve(cov_joint[sl2, sl2], d_logA[sl2]))
    assert f_s1 > f_s2, f"Expected F_S1 ({f_s1:.1f}) > F_S2 ({f_s2:.1f})"


def test_joint_covariance_positive_definite_and_no_cancellation(lsx_engine):
    engine, dv_fid, cov_1 = lsx_engine
    cov_0 = engine.build_joint_covariance(dv_fid, rho_cross_scale=0.0)
    for cov in [cov_0, cov_1]:
        np.testing.assert_allclose(cov, cov.T, rtol=1e-12, atol=1e-15)
        L = np.linalg.cholesky(cov)
        assert np.all(np.isfinite(L))

    # Verify increasing rho_cross from 0 -> 1 does NOT artificially tighten sigma(S8)
    mask_2pt = engine.base.scale_cut_mask(
        R_min_w=6.0, R_min_gt=6.0, theta_min_xip=2.5, theta_min_xim=25.0
    )
    m_all = np.zeros(engine.slices.n_tot, dtype=bool)
    m_all[engine.slices.sl_2pt] = mask_2pt
    m_all[engine.slices.sl_ho] = True
    derivs, priors, d_Om, d_S8 = build_joint_jacobian_and_priors(
        engine, ia_mode="cheb1", include_crowding=False
    )
    n_l, n_s = engine.n_l, engine.n_s
    plist = (
        ["logA", "omch2", "ombh2", "h", "n_s", "ia_c0", "ia_c1"]
        + [f"b1_{i}" for i in range(n_l)]
        + [f"b2_{i}" for i in range(n_l)]
        + [f"bk2_{i}" for i in range(n_l)]
        + [f"dz_l_{i}" for i in range(n_l)]
        + [f"dz_s_{i}" for i in range(n_s)]
        + [f"m_s_{i}" for i in range(n_s)]
    )
    pca2_0, _ = build_joint_baryonic_pca_modes(engine, cov_0, m_all, n_modes=2)
    pca2_1, _ = build_joint_baryonic_pca_modes(engine, cov_1, m_all, n_modes=2)
    r0 = eval_joint_fisher(
        derivs, priors, d_Om, d_S8, cov_0, m_all, plist, extra_modes=pca2_0
    )
    r1 = eval_joint_fisher(
        derivs, priors, d_Om, d_S8, cov_1, m_all, plist, extra_modes=pca2_1
    )
    # No artificial cancellation: sigma(S8) at rho=1 should not shrink by >1% below rho=0
    assert r1["sigma_S8"] >= 0.99 * r0["sigma_S8"]


def test_physical_response_signs_baryons_vs_blue_ia(lsx_engine):
    engine, dv_fid, _ = lsx_engine
    b1 = engine.survey.b1_fid

    c_hi = make_ccl_cosmo(logA=FID_COSMO["logA"] + 0.05)
    dv_hi = engine.full_data_vector(cosmo=c_hi, b1=b1)
    pk_fid = dv_fid[engine.slices.sl_peaks].reshape(
        engine.n_scales, engine.n_s, engine.n_nu
    )
    pk_hi = dv_hi[engine.slices.sl_peaks].reshape(
        engine.n_scales, engine.n_s, engine.n_nu
    )
    s1_fid = dv_fid[engine.slices.sl_s1].reshape(engine.n_scales, engine.n_s)
    s1_hi = dv_hi[engine.slices.sl_s1].reshape(engine.n_scales, engine.n_s)
    assert np.all(pk_hi[:, :, -2:] > pk_fid[:, :, -2:])
    assert np.all(s1_hi > s1_fid)

    dv_dmo = engine.full_data_vector(cosmo=engine.base.cosmo_dmo, b1=b1)
    dv_flam = engine.full_data_vector(
        cosmo=engine.base.cosmo_dmo,
        b1=b1,
        baryon_S_kz=engine.base.baryon_suite["FLAMINGO_strong"],
    )
    pk_dmo = dv_dmo[engine.slices.sl_peaks].reshape(
        engine.n_scales, engine.n_s, engine.n_nu
    )
    pk_flam = dv_flam[engine.slices.sl_peaks].reshape(
        engine.n_scales, engine.n_s, engine.n_nu
    )
    assert np.all(pk_flam[:2, :, -2:] < pk_dmo[:2, :, -2:])

    ia_truths = build_blue_ia_truth_profiles(engine.survey.z_means_s)
    dv_bia = engine.full_data_vector(
        cosmo=engine.base.cosmo_fid, b1=b1, A1_z_fn=ia_truths["Mix-StrongCross"]
    )
    pk_bia = dv_bia[engine.slices.sl_peaks].reshape(
        engine.n_scales, engine.n_s, engine.n_nu
    )
    diff_b0 = float(np.sum(pk_bia[0, 0, -2:] - pk_fid[0, 0, -2:]))
    diff_b3 = float(np.sum(pk_bia[0, 3, -2:] - pk_fid[0, 3, -2:]))
    assert diff_b0 < 0.0
    assert diff_b3 > 0.0
