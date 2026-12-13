"""Unit and physics-invariant verification tests for the UNIONS x Euclid DR1 x SPHEREx LSx
synergy & cross-calibration forecast suite.
"""

from __future__ import annotations

import numpy as np

from euclid_spherex_synergy.survey_specs import (
    FID_COSMO,
    FootprintGeometry,
    SkyPatch,
    build_euclid_dr1_lenses,
    build_euclid_dr1_sources,
    compute_shared_shear_noise_matrix,
    load_lsx_lenses,
    load_unions_sources,
)
from euclid_spherex_synergy.synergy_engine import (
    MultiSurveyForecast,
    PatchModel,
    build_default_params_and_priors,
    make_log_ell_bins,
    object_level_ellipticity_consistency,
)


def _samples():
    u = load_unions_sources()
    return {
        "unions_src": u,
        "lsx_lens": load_lsx_lenses(),
        "euclid_src": build_euclid_dr1_sources(u.z),
        "euclid_lens": build_euclid_dr1_lenses(u.z),
    }


def test_disjoint_footprint_partition_exact():
    """Disjoint patches sum exactly to UNIONS shear, UNIONS n LSx, and Euclid DR1 areas."""
    geom = FootprintGeometry()
    patches = geom.build_patches()

    a_unions = sum(p.area_deg2 for p in patches.values() if p.has_unions_shear)
    a_unions_lsx = sum(
        p.area_deg2 for p in patches.values() if p.has_unions_shear and p.has_lsx_lens
    )
    a_euclid = sum(p.area_deg2 for p in patches.values() if p.has_euclid_shear)

    assert np.isclose(a_unions, geom.unions_shear_deg2, rtol=0, atol=1e-9)
    assert np.isclose(a_unions_lsx, geom.unions_lsx_deg2, rtol=0, atol=1e-9)
    assert np.isclose(a_euclid, geom.euclid_north_deg2 + geom.euclid_south_deg2, rtol=0, atol=1e-9)


def test_shared_shear_noise_matrix_positive_definite():
    """Matched-galaxy UNIONS x Euclid shape-noise matrix must be symmetric positive definite."""
    s = _samples()
    for rho in (0.0, 0.5, 0.85, 0.95):
        N, n_sh = compute_shared_shear_noise_matrix(
            s["unions_src"], s["euclid_src"], rho_int=rho, f_match=0.85
        )
        assert np.allclose(N, N.T, atol=1e-18)
        eigvals = np.linalg.eigvalsh(N)
        assert np.all(eigvals > 0.0), f"Non-PD noise matrix at rho={rho}: min eig={eigvals.min()}"
        # Matched density per UNIONS bin cannot exceed f_match * n_eff_U
        assert np.all(np.sum(n_sh, axis=1) <= 0.85 * s["unions_src"].n_eff_arcmin2 + 1e-12)


def test_triple_patch_covariance_positive_definite_and_symmetric():
    """Full 4-sample Gaussian+SSC covariance on the triple-overlap patch must be strictly PD."""
    s = _samples()
    ell, dell, _ = make_log_ell_bins(30.0, 2000.0, n_bins=10)
    patch = FootprintGeometry().build_patches()["triple_north"]
    pm = PatchModel(patch=patch, samples=s, ell=ell, dell=dell, rho_int=0.85, f_match=0.85)
    cov = pm.compute_covariance(FID_COSMO)
    assert cov.shape == (pm.n_data, pm.n_data)
    assert np.allclose(cov, cov.T, atol=1e-18)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)


def test_theory_as_data_map_zero_chi2():
    """Theory-as-data MAP fit must return chi2 ~ 0 and zero S_8 bias."""
    s = _samples()
    ell, dell, _ = make_log_ell_bins(30.0, 2000.0, n_bins=8)
    p = SkyPatch("test_ul", 4099.0, has_unions_shear=True, has_lsx_lens=True)
    pm = PatchModel(patch=p, samples=s, ell=ell, dell=dell)
    fc = MultiSurveyForecast([pm])
    names, fid, _, priors = build_default_params_and_priors(s, fc.active_samples)
    out = fc.run_map_recovery(["logA", "omch2", "A_IA", "m_U_4"], fid, fid, priors)
    assert out["success"]
    assert out["chi2_data"] < 1e-10
    assert abs(out["delta_S8"]) < 1e-6


def test_euclid_overlap_strictly_tightens_unions_calibration():
    """Adding Euclid DR1 North overlap must strictly tighten UNIONS m_i, dz_s_i, and S_8."""
    s = _samples()
    ell, dell, _ = make_log_ell_bins(30.0, 2000.0, n_bins=10)
    geom = FootprintGeometry()
    patches = geom.build_patches()

    fc_u = MultiSurveyForecast(
        [
            PatchModel(
                SkyPatch("ul", geom.unions_lsx_deg2, has_unions_shear=True, has_lsx_lens=True),
                s,
                ell,
                dell,
            ),
            PatchModel(patches["unions_shear_only"], s, ell, dell),
        ]
    )
    fc_joint = MultiSurveyForecast(
        [
            PatchModel(patches["triple_north"], s, ell, dell, rho_int=0.85, f_match=0.85),
            PatchModel(patches["unions_lsx_only"], s, ell, dell),
            PatchModel(patches["unions_shear_only"], s, ell, dell),
        ]
    )

    n_u, f_u, st_u, pr_u = build_default_params_and_priors(
        s, fc_u.active_samples, unions_m_prior=0.10, unions_dz_prior=0.05
    )
    n_j, f_j, st_j, pr_j = build_default_params_and_priors(
        s, fc_joint.active_samples, unions_m_prior=0.10, unions_dz_prior=0.05
    )
    res_u = fc_u.summarize_fisher("u", n_u, f_u, st_u, pr_u)
    res_j = fc_joint.summarize_fisher("j", n_j, f_j, st_j, pr_j)

    assert res_j.sigma_s8 < res_u.sigma_s8
    for i in range(1, 5):
        assert res_j.sigmas[f"m_U_{i}"] < res_u.sigmas[f"m_U_{i}"]
        assert res_j.sigmas[f"dz_s_U_{i}"] < res_u.sigmas[f"dz_s_U_{i}"]


def test_object_level_ellipticity_consistency_scaling():
    """Object-level matched ellipticity-response statistical error must scale as 1/sqrt(area)."""
    u = load_unions_sources()
    c1 = object_level_ellipticity_consistency(u, area_overlap_deg2=250.0)
    c4 = object_level_ellipticity_consistency(u, area_overlap_deg2=1000.0)
    for b1, b4 in zip(c1["bins"], c4["bins"]):
        assert np.isclose(
            b1["sigma_ellipticity_slope_stat"] / b4["sigma_ellipticity_slope_stat"],
            2.0,
            rtol=1e-3,
        )
        assert b1["sigma_ellipticity_slope_stat"] < 1e-3
