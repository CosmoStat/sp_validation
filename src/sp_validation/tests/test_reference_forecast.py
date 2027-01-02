"""Tests for sp_validation.reference_forecast."""

from __future__ import annotations

import numpy as np

from sp_validation.reference_forecast import (
    DEFAULT_RECIPE,
    REAL_SKY_FIVEBAND,
    _load_offline_survey,
    merged_source_sample,
    project_desi_clustering_z,
    reference_forecast,
)


def test_project_desi_clustering_z_identity_and_norm():
    """Exact partition-of-unity projection must return nz unchanged when nz_true == nz_model."""
    z = np.linspace(0.005, 3.995, 400)
    nz = np.vstack(
        [np.exp(-0.5 * ((z - mu) / 0.25) ** 2) for mu in (0.35, 0.55, 0.75, 1.05)]
    )
    nz /= np.trapezoid(nz, z, axis=1)[:, None]

    proj = project_desi_clustering_z(z, nz, nz)
    assert np.max(np.abs(proj - nz)) < 1e-14
    assert np.allclose(np.trapezoid(proj, z, axis=1), 1.0, atol=1e-14)

    # Unnormalized nz_model must give the exact same result without negative densities
    proj_unnorm = project_desi_clustering_z(z, 5.0 * nz, 10.0 * nz)
    assert np.max(np.abs(proj_unnorm - nz)) < 1e-14
    assert np.all(proj_unnorm >= 0.0)


def test_project_desi_clustering_z_preserves_tail_and_updates_core():
    """High-z tail (z >= 1.5) stays at nz_model while z < 1.5 core follows nz_true."""
    z = np.linspace(0.005, 3.995, 400)
    nz_m = np.vstack(
        [np.exp(-0.5 * ((z - mu) / 0.30) ** 2) for mu in (0.35, 0.55, 0.75, 1.05)]
    )
    nz_m /= np.trapezoid(nz_m, z, axis=1)[:, None]
    nz_t = np.vstack(
        [
            np.exp(-0.5 * ((z - (mu + 0.05)) / 0.30) ** 2)
            for mu in (0.35, 0.55, 0.75, 1.05)
        ]
    )
    nz_t /= np.trapezoid(nz_t, z, axis=1)[:, None]

    proj = project_desi_clustering_z(z, nz_t, nz_m)
    w_hi = (z >= 1.5).astype(float)
    for k in range(4):
        assert np.isclose(
            np.trapezoid(proj[k] * w_hi, z), np.trapezoid(nz_m[k] * w_hi, z), atol=1e-12
        )
        assert np.isclose(np.trapezoid(proj[k], z), 1.0, atol=1e-12)


def test_merged_source_sample_conserves_shear_info():
    n_eff, sig_e = merged_source_sample(REAL_SKY_FIVEBAND)
    fs, fp = REAL_SKY_FIVEBAND["frac_subaru"], REAL_SKY_FIVEBAND["frac_panstarrs"]
    for i in range(4):
        i_sub = (
            REAL_SKY_FIVEBAND["subaru_z"]["n_eff"][i]
            / REAL_SKY_FIVEBAND["subaru_z"]["sigma_e"][i] ** 2
        )
        i_ps = (
            REAL_SKY_FIVEBAND["panstarrs_z"]["n_eff"][i]
            / REAL_SKY_FIVEBAND["panstarrs_z"]["sigma_e"][i] ** 2
        )
        assert np.isclose(n_eff[i] / sig_e[i] ** 2, fs * i_sub + fp * i_ps, rtol=1e-12)


def test_reference_forecast_zero_and_linear_bias():
    """Forecast returns sensible S8 widths and linear bias scaling for delta_d."""
    base = reference_forecast(
        baryon="lsx_gas", ia="proposal", parts=1, n_samples=4000, seed=7
    )
    assert 0.010 < base.sigma_s8 < 0.020
    assert base.delta_s8 is None

    # Zero error vector -> exact zero bias
    zero = reference_forecast(
        np.zeros(base.n_data),
        baryon="lsx_gas",
        ia="proposal",
        parts=1,
        n_samples=4000,
        seed=7,
    )
    assert abs(zero.delta_s8) < 1e-12
    assert abs(zero.delta_s8_box) < 1e-12
    assert zero.chi2_raw == 0.0

    # Linear scaling: 2 * delta_d doubles linear delta_s8
    rng = np.random.default_rng(123)
    dd = rng.normal(0.0, 1e-9, size=base.n_data)
    r1 = reference_forecast(
        dd, baryon="lsx_gas", ia="proposal", parts=1, n_samples=4000, seed=7
    )
    r2 = reference_forecast(
        2.0 * dd, baryon="lsx_gas", ia="proposal", parts=1, n_samples=4000, seed=7
    )
    assert np.isclose(r2.delta_s8, 2.0 * r1.delta_s8, rtol=1e-10)
    assert np.isclose(r2.chi2_raw, 4.0 * r1.chi2_raw, rtol=1e-10)
    assert r1.chi2_residual <= r1.chi2_raw + 1e-12


def test_reference_forecast_twopart_matches_onepart_close():
    """Two-part sky (Subaru-z + Pan-STARRS-z) includes extra m + u_k modes and matches 1-part closely."""
    r1 = reference_forecast(
        baryon="lsx_gas", ia="proposal", parts=1, n_samples=4000, seed=7
    )
    r2 = reference_forecast(
        baryon="lsx_gas", ia="proposal", parts=2, n_samples=4000, seed=7
    )
    assert r2.n_data == 2 * r1.n_data
    assert r2.n_params == r1.n_params + 13  # 4 extra m_u + 9 extra u_k n(z) modes
    assert 0.99 * r1.sigma_s8 < r2.sigma_s8 < 1.05 * r1.sigma_s8


def test_offline_survey_keeps_lens_density_with_seven_bins():
    """Lens counts follow the area for any number of bins, so densities stay the recipe's."""
    n_eff, sigma_e = merged_source_sample()
    sv = _load_offline_survey(
        n_eff,
        sigma_e,
        area_lens=4049.9,
        area_src=4649.6,
        recipe_path=DEFAULT_RECIPE.with_name("unions_full_area_lsx_m34.yaml"),
        model="full_area_m34",
    )
    want = np.asarray(sv["lenses"]["fractions"], float) / 4099.28 / 3600
    assert sv.n_lens == 7
    assert np.allclose(sv.lens_density, want, rtol=1e-6)
