"""Regression tests for confirmed correctness bugs fixed in the sp_validation audit.

Every test here fails against the pre-fix baseline (``ref-spv-edge``) and passes
with the corresponding fix in place.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
import yaml
from astropy.table import Table
from scipy.stats import norm

from sp_validation import (
    blinding,
    cloe,
    container,
    full_area_3x2pt,
    leakage_fit,
    onecovariance,
    pipeline_3x2pt,
    pseudo_cl,
    sacc_io,
    scale_cuts,
)
from sp_validation.cloe import operators as cloe_ops
from sp_validation.cloe.cosmology import Background, Basis, Perturbations
from sp_validation.cloe.data import camb_background
from sp_validation.cloe.theory import (
    CloeTheory,
    default_correction_reference,
    in_emulator_box,
)
from sp_validation.nz import clustering as nz_clustering
from sp_validation.nz import modes as nz_modes

REPO = Path(container.__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. full_area_3x2pt: COSEBIs min_sep=2.0 silently truncated [1, 2]'
# ---------------------------------------------------------------------------
def test_cosebis_b_operators_cover_1_arcmin_cut():
    """Default _cosebis_b_operators must span down to 1' so (1, 250)' != (2, 250)'."""
    ops = full_area_3x2pt._cosebis_b_operators(
        full_area_3x2pt.COSEBIS_SCALE_CUTS, nmodes=6
    )
    assert not np.allclose(ops[(1.0, 250.0)], ops[(2.0, 250.0)])
    # Bins below 2' must have non-zero weights for the (1.0, 12.0) cut.
    left, right = full_area_3x2pt.b_modes.log_bin_edges(1.0, 250.0, 200)
    below_two = right <= 2.0
    assert np.any(ops[(1.0, 12.0)][:, :200][:, below_two] != 0.0)
    with pytest.raises(ValueError, match="min_sep"):
        full_area_3x2pt._cosebis_b_operators([(1.0, 250.0)], nmodes=6, min_sep=2.0)


# ---------------------------------------------------------------------------
# 2. leakage_fit: 'degrees' unit crashed star_sky_weights
# ---------------------------------------------------------------------------
def test_leakage_fit_accepts_degrees_units_with_match_rho_sky():
    """measure_sample_inputs must normalize 'degrees' -> 'deg' for star_sky_weights."""
    rng = np.random.default_rng(11)
    n_gal, n_star = 300, 120
    cat_gal = Table(
        {
            "RA": rng.uniform(10.0, 15.0, n_gal),
            "Dec": rng.uniform(20.0, 25.0, n_gal),
            "e1": rng.normal(0.0, 0.2, n_gal),
            "e2": rng.normal(0.0, 0.2, n_gal),
            "w": rng.uniform(0.5, 1.5, n_gal),
        }
    )
    cat_psf = Table(
        {
            "RA": rng.uniform(10.0, 15.0, n_star),
            "DEC": rng.uniform(20.0, 25.0, n_star),
            "E1_PSF_HSM": rng.normal(0.0, 0.02, n_star),
            "E2_PSF_HSM": rng.normal(0.0, 0.02, n_star),
            "E1_STAR_HSM": rng.normal(0.0, 0.02, n_star),
            "E2_STAR_HSM": rng.normal(0.0, 0.02, n_star),
            "SIGMA_PSF_HSM": rng.uniform(0.20, 0.30, n_star),
            "SIGMA_STAR_HSM": rng.uniform(0.20, 0.30, n_star),
        }
    )
    params = {
        "ra_col": "RA",
        "dec_col": "Dec",
        "e1_col": "e1",
        "e2_col": "e2",
        "w_col": "w",
        "ra_PSF_col": "RA",
        "dec_PSF_col": "DEC",
        "e1_PSF_col": "E1_PSF_HSM",
        "e2_PSF_col": "E2_PSF_HSM",
        "e1_star_col": "E1_STAR_HSM",
        "e2_star_col": "E2_STAR_HSM",
        "PSF_size": "SIGMA_PSF_HSM",
        "star_size": "SIGMA_STAR_HSM",
    }
    base_cfg = {"min_sep": 5.0, "max_sep": 60.0, "nbins": 4, "sep_units": "arcmin"}
    r_grid = np.geomspace(0.05, 1000.0, 40)
    xi_p = (r_grid, 1e-4 * r_grid**-0.8)
    xi_m = (r_grid, 3e-5 * r_grid**-0.6)
    res_deg = leakage_fit.measure_sample_inputs(
        cat_gal,
        cat_psf,
        {**base_cfg, "ra_units": "deg", "dec_units": "deg"},
        xi_plus=xi_p,
        xi_minus=xi_m,
        params=params,
        match_rho_sky=True,
        nside=32,
    )
    res_degrees = leakage_fit.measure_sample_inputs(
        cat_gal,
        cat_psf,
        {**base_cfg, "ra_units": "degrees", "dec_units": "degrees"},
        xi_plus=xi_p,
        xi_minus=xi_m,
        params=params,
        match_rho_sky=True,
        nside=32,
    )
    npt.assert_allclose(res_degrees["tau"], res_deg["tau"], rtol=1e-13, atol=1e-15)
    npt.assert_allclose(
        res_degrees["design"], res_deg["design"], rtol=1e-13, atol=1e-15
    )


# ---------------------------------------------------------------------------
# 3. cloe/theory: nz vs nz_norm discrepancy in exact, TATT, and NL-bias
# ---------------------------------------------------------------------------
def test_cloe_theory_nz_normalization_invariance_exact_tatt_nlbias():
    """Projection must use nz_norm consistently across Limber, exact, TATT, and NL-bias."""
    z_n = np.linspace(0.0, 2.0, 41)
    nz_low = np.exp(-z_n / 0.15)  # non-zero at z=0 -> norm_trap != 1 on th.z
    base = dict(
        logA=3.044,
        omch2=0.12,
        ombh2=0.0224,
        h=0.67,
        n_s=0.96,
        HMCode_logT_AGN=7.8,
        m_nu=0.06,
        bias_0=1.5,
        b2_0=1.0,
        mag_slope_0=0.8,
        A_IA=1.0,
        eta_IA=0.0,
        A2_IA=1.0,
        eta2_IA=0.0,
        b_TA=1.0,
    )

    def gp(name, default):
        return jnp.asarray(base.get(name, default), dtype=float)

    # (a) Nonlinear bias GG + TATT LL (non-chunked path)
    vec_nl = cloe.DataVector(
        [cloe.Block("cl", [("G0", "G0"), ("L0", "L0")], np.ones((1, 201)))],
        {"G0": (z_n, nz_low), "L0": (z_n, nz_low)},
        ia_model="TATT",
        nonlinear_bias=True,
        nlbias_coevolution=True,
    )
    th_nl = CloeTheory(vec_nl, m_nu=0.06)
    nz_nl, _ = th_nl.nz_model.evaluate(gp)
    pert_nl = th_nl._make_perturbations(th_nl.cosmology(gp))
    dz = float(th_nl.z[1] - th_nl.z[0])
    norm_nl = (-0.5 * (nz_nl[:, 0] + nz_nl[:, -1]) + jnp.sum(nz_nl, axis=1)) * dz
    assert float(norm_nl[0]) < 0.995
    c_raw = np.asarray(th_nl._project(gp, pert_nl, nz_nl))
    c_norm = np.asarray(th_nl._project(gp, pert_nl, nz_nl / norm_nl[:, None]))
    npt.assert_allclose(c_raw, c_norm, rtol=1e-11, atol=1e-20)

    # (b) Chunked TATT + exact projection path
    vec_ex = cloe.DataVector(
        [cloe.Block("cl", [("G0", "G0"), ("L0", "L0")], np.ones((1, 201)))],
        {"G0": (z_n, nz_low), "L0": (z_n, nz_low)},
        ia_model="TATT",
        exact=("GG",),
        exact_ell_max=100,
        rsd=False,
    )
    th_ex = CloeTheory(vec_ex, m_nu=0.06)
    nz_ex, _ = th_ex.nz_model.evaluate(gp)
    pert_ex = th_ex._make_perturbations(th_ex.cosmology(gp))
    norm_ex = (-0.5 * (nz_ex[:, 0] + nz_ex[:, -1]) + jnp.sum(nz_ex, axis=1)) * dz
    c_ex_raw = np.asarray(th_ex._project(gp, pert_ex, nz_ex))
    c_ex_norm = np.asarray(th_ex._project(gp, pert_ex, nz_ex / norm_ex[:, None]))
    npt.assert_allclose(c_ex_raw, c_ex_norm, rtol=1e-11, atol=1e-20)


# ---------------------------------------------------------------------------
# 4. cloe/theory: default_correction_reference missing m_nu
# ---------------------------------------------------------------------------
def test_default_correction_reference_works_with_camb_background():
    """default_correction_reference() must include m_nu so camb_background succeeds."""
    ref = default_correction_reference()
    assert "m_nu" in ref
    bg = camb_background(ref)
    assert np.isfinite(float(bg.comoving_distance(1.0)))


# ---------------------------------------------------------------------------
# 5. cloe/theory: in_emulator_box checked w0 instead of w for wcdm
# ---------------------------------------------------------------------------
def test_in_emulator_box_wcdm_matches_w_bounds():
    """wcdm checks CP_EMULATOR_BOUNDS['w'] ([-3, 0]), while w0wa checks w0 ([-3, 1])."""
    base = dict(
        omch2=0.12,
        ombh2=0.022,
        h=0.67,
        n_s=0.96,
        logA=3.044,
        m_nu=0.06,
        HMCode_logT_AGN=7.8,
    )
    p_wcdm_oob = {**base, "w0": 0.5}  # wa = 0 -> wcdm, outside w in [-3, 0]
    assert in_emulator_box(p_wcdm_oob) is False
    basis = Basis.from_names(p_wcdm_oob)
    cosmo = basis.resolve(
        lambda n, d: jnp.asarray(p_wcdm_oob.get(n, d), float),
        log_t=jnp.asarray(7.8),
        n_nu=1,
        nonlinear_model="mead2020_feedback",
    )
    with pytest.raises(ValueError, match="out of emulator range"):
        Perturbations(
            Background.from_cosmo(cosmo),
            np.linspace(0.0, 2.0, 10),
            cosmo["logT"],
            dark_energy=basis.dark_energy,
        )
    # In w0wa (wa != 0), w0 = 0.5 is inside [-3, 1].
    assert in_emulator_box({**base, "w0": 0.5, "wa": -0.1}) is True


# ---------------------------------------------------------------------------
# 6. cloe/operators: _xi_points_cached unsorted rnom gave negative step
# ---------------------------------------------------------------------------
def test_xi_points_cached_invariant_to_rnom_order():
    """_xi_points_cached(kind='angular') must handle unsorted nominal theta cleanly."""
    op_sorted = cloe_ops._xi_points_cached(
        "xip", (10.0, 20.0, 100.0), (10.0, 20.0, 100.0), 1000, "angular"
    )
    op_unsorted = cloe_ops._xi_points_cached(
        "xip", (10.0, 100.0, 20.0), (10.0, 100.0, 20.0), 1000, "angular"
    )
    npt.assert_allclose(op_unsorted[[0, 2, 1]], op_sorted, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 7. cloe/data: _select_cl lens_bins ignored second leg b of lens_crosses
# ---------------------------------------------------------------------------
def test_select_cl_lens_bins_filters_both_legs_of_lens_crosses():
    """lens_bins=[0, 1] must drop (lens_0, lens_2) even if in lens_crosses."""
    z = np.linspace(0.0, 2.0, 51)
    nz_s = [(z, np.exp(-(((z - 0.8) / 0.1) ** 2)))]
    nz_l = [(z, np.exp(-(((z - m) / 0.05) ** 2))) for m in (0.2, 0.4, 0.6)]
    s = sacc_io.new_sacc(nz_s, lens_nz=nz_l)
    ell_w = np.arange(51.0)
    w_w = np.ones((51, 2)) / 51.0
    for a, b in [(0, 0), (0, 1), (0, 2), (2, 2)]:
        sacc_io.add_cl(
            s,
            sacc_io.CL_GG,
            (f"lens_{a}", f"lens_{b}"),
            [20.0, 40.0],
            [1e-5, 1e-5],
            window_ells=ell_w,
            window_weights=w_w,
        )
    s.add_covariance(np.eye(len(s.mean)))
    ref = dict(Omega_c=0.26, Omega_b=0.05, h=0.67, n_s=0.96, A_s=2.1e-9, m_nu=0.06)
    kept = cloe.cut(
        s,
        statistic="cl",
        families=("GG",),
        lens_bins=[0, 1],
        lens_crosses=[(0, 1), (0, 2)],
        lens_k_max={"GG": 1.0},
        reference=ref,
    )
    pairs = {dp.tracers for dp in kept.data}
    assert ("lens_0", "lens_1") in pairs
    assert ("lens_0", "lens_2") not in pairs
    assert ("lens_2", "lens_2") not in pairs


# ---------------------------------------------------------------------------
# 8. cloe/likelihood: scaled_bias=True OOB gradient NaN through jnp.where
# ---------------------------------------------------------------------------
def test_likelihood_scaled_bias_oob_grad_is_zero_not_nan():
    """JIT value_and_grad with scaled_bias=True must stay finite (zero) out of box."""
    z = np.arange(0.01, 2.0, 0.02)
    nz = {"G0": (z, np.exp(-0.5 * ((z - 0.4) / 0.05) ** 2))}
    vec = cloe.DataVector([cloe.Block("cl", [("G0", "G0")], np.ones((1, 101)))], nz)
    fixed = dict(
        m_nu=0.06, ombh2=0.0224, n_s=0.965, h=0.67, omch2=0.12, HMCode_logT_AGN=7.8
    )
    like = cloe.Likelihood(vec, ["logA", "bias_0"], fixed=fixed, scaled_bias=True)
    # logA = 500 overflows exp(logA) -> sigma8 = inf -> log(sigma8) grad is NaN outside custom_vjp
    th_oob = jnp.array([500.0, 1.5])
    val, grad = jax.jit(jax.value_and_grad(like.loglike))(th_oob)
    assert float(val) == -1e300
    assert np.all(np.isfinite(np.asarray(grad)))
    npt.assert_array_equal(np.asarray(grad), np.zeros(2))


# ---------------------------------------------------------------------------
# 9. unions_v2_lsx.yaml: omch2 <= 0.20 clipped the blinding box above h = 0.74
# ---------------------------------------------------------------------------
def test_data_model_omch2_prior_covers_blinding_box_across_h():
    """models.data omch2 upper bound must cover Omega_m=0.41 up to h=0.80, inside emulator box."""
    from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS

    recipe_path = REPO / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
    if not recipe_path.exists():
        pytest.skip("papers directory not installed")
    recipe = yaml.safe_load(recipe_path.read_text())
    omch2_prior = recipe["models"]["data"]["priors"]["cosmology"]["omch2"]
    # At Omega_m = 0.41 (fiducial 0.31 + 0.10 blind edge), ombh2 = 0.022, h = 0.80:
    omch2_needed = 0.41 * 0.80**2 - 0.022 - 0.06 / 93.14
    assert omch2_prior["max"] >= omch2_needed
    assert omch2_prior["max"] <= float(CP_EMULATOR_BOUNDS["omch2"][1])
    # Frozen blinding reference remains completely untouched.
    assert blinding.fiducial()["logT_AGN"] == 7.5


# ---------------------------------------------------------------------------
# 10. scale_cuts.contour_sigma: float64 overflow to +inf at d >= 8.6
# ---------------------------------------------------------------------------
def test_contour_sigma_finite_and_accurate_at_large_distance():
    """contour_sigma must remain finite and exact for large Mahalanobis distances."""
    assert scale_cuts.contour_sigma(0.0) == 0.0
    for d in (1.51517, 5.0, 8.6, 10.0, 50.0):
        n = scale_cuts.contour_sigma(d)
        assert np.isfinite(n) and n > 0.0
        # Exact identity: 2 * sf(n) = exp(-d^2 / 2) => log(2) + logsf(n) = -d^2 / 2
        npt.assert_allclose(
            math.log(2.0) + float(norm.logsf(n)), -0.5 * d * d, rtol=1e-12, atol=1e-12
        )


# ---------------------------------------------------------------------------
# 11. onecovariance.read_list_covariance: distinct probe angular grids
# ---------------------------------------------------------------------------
def test_read_list_covariance_distinct_probe_theta_grids(tmp_path):
    """read_list_covariance must build per-probe theta grids when wtheta != xip."""
    cov_path = tmp_path / "cov.dat"
    lines = [
        "# obs th1 th2 p1 p2 t1 t2 t3 t4 cov covg covng covssc",
        "xipxip 2.0 2.0 0 0 1 1 1 1 10.0 10 0 0",
        "xipxip 2.0 4.0 0 0 1 1 1 1 1.0 1 0 0",
        "xipxip 4.0 4.0 0 0 1 1 1 1 8.0 8 0 0",
        "xipgg 2.0 1.0 0 0 1 1 1 1 0.1 0.1 0 0",
        "xipgg 2.0 2.0 0 0 1 1 1 1 0.2 0.2 0 0",
        "xipgg 2.0 4.0 0 0 1 1 1 1 0.3 0.3 0 0",
        "xipgg 4.0 1.0 0 0 1 1 1 1 0.4 0.4 0 0",
        "xipgg 4.0 2.0 0 0 1 1 1 1 0.5 0.5 0 0",
        "xipgg 4.0 4.0 0 0 1 1 1 1 0.6 0.6 0 0",
        "gggg 1.0 1.0 0 0 1 1 1 1 5.0 5 0 0",
        "gggg 1.0 2.0 0 0 1 1 1 1 0.5 0.5 0 0",
        "gggg 1.0 4.0 0 0 1 1 1 1 0.2 0.2 0 0",
        "gggg 2.0 2.0 0 0 1 1 1 1 4.0 4 0 0",
        "gggg 2.0 4.0 0 0 1 1 1 1 0.3 0.3 0 0",
        "gggg 4.0 4.0 0 0 1 1 1 1 3.0 3 0 0",
    ]
    cov_path.write_text("\n".join(lines) + "\n")
    row_map = {
        ("xip", 1, 1, 0): 0,
        ("xip", 1, 1, 1): 1,
        ("wtheta", 1, 1, 0): 2,
        ("wtheta", 1, 1, 1): 3,
        ("wtheta", 1, 1, 2): 4,
    }
    mats = onecovariance.read_list_covariance(cov_path, row_map)
    npt.assert_allclose(np.diag(mats["cov"]), [10.0, 8.0, 5.0, 4.0, 3.0])
    npt.assert_allclose(mats["cov"][0, 2:], [0.1, 0.2, 0.3])
    npt.assert_allclose(mats["cov"][1, 2:], [0.4, 0.5, 0.6])


# ---------------------------------------------------------------------------
# 12. nz/modes._source_tracers: mixed lens_* into source tracers on 3x2pt SACC
# ---------------------------------------------------------------------------
def test_nz_modes_source_tracers_excludes_lenses_on_3x2pt_sacc():
    """_source_tracers must ignore lens_* tracers after cut_sacc(s, 'xi')."""
    z = np.linspace(0.0, 2.0, 51)
    nz_s = [
        (z, np.exp(-(((z - 0.5) / 0.1) ** 2))),
        (z, np.exp(-(((z - 0.9) / 0.1) ** 2))),
    ]
    nz_l = [
        (z, np.exp(-(((z - 0.3) / 0.05) ** 2))),
        (z, np.exp(-(((z - 0.6) / 0.05) ** 2))),
    ]
    s = sacc_io.new_sacc(nz_s, lens_nz=nz_l)
    th = np.array([5.0, 15.0, 50.0])
    sacc_io.add_xi(s, (0, 0), th, np.zeros(3), np.zeros(3), grid="reporting")
    sacc_io.add_xi(s, (1, 1), th, np.zeros(3), np.zeros(3), grid="reporting")
    sacc_io.add_w(s, (0, 0), th, np.zeros(3))
    s.add_covariance(np.eye(len(s.mean)))
    s_cut = nz_modes.cut_sacc(s, statistic="xi")
    assert nz_modes._source_tracers(s_cut) == ["source_0", "source_1"]


# ---------------------------------------------------------------------------
# 13. nz/clustering: profiled_shift_fit and amplitude 0/0 NaN on zero overlap
# ---------------------------------------------------------------------------
def test_clustering_profiled_shift_fit_handles_zero_overlap_shift():
    """Zero-overlap shift must yield finite chi2 = y^T P y, never NaN."""
    grid = np.linspace(0.0, 2.0, 201)
    nz_narrow = np.where((grid >= 0.4) & (grid <= 0.55), 1.0 / 0.15, 0.0)
    edges = nz_clustering.slice_edges(0.4, 0.55, 0.05)
    lo, hi = edges[:-1], edges[1:]
    zc = 0.5 * (lo + hi)
    y = nz_clustering.slice_average(grid, nz_narrow, lo, hi, 0.0)
    prec = np.eye(len(y)) * 100.0
    assert nz_clustering.amplitude(y, prec, np.zeros_like(y)) == 0.0
    res = nz_clustering.profiled_shift_fit(
        y,
        prec,
        lambda s: nz_clustering.slice_average(grid, nz_narrow, lo, hi, s),
        zc,
    )
    assert np.isfinite(res["chi2"])
    assert res["best"] == pytest.approx(0.0, abs=1e-12)
    assert res["chi2"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 14. container.DEFAULT_BINDS synced with workflow/profiles/candide/config.yaml
# ---------------------------------------------------------------------------
def test_container_default_binds_match_candide_profile():
    """container.DEFAULT_BINDS must stay identical to candide profile --bind."""
    profile_path = REPO / "workflow/profiles/candide/config.yaml"
    if not profile_path.exists():
        pytest.skip("workflow directory not installed")
    profile = yaml.safe_load(profile_path.read_text())
    m = re.search(r"--bind\s+(\S+)", profile["apptainer-args"])
    assert m is not None
    assert container.DEFAULT_BINDS.split(",") == m.group(1).split(",")


# ---------------------------------------------------------------------------
# 15. pseudo_cl: close_pair_white_noise + get_pseudo_cls_catalog + harmonic_eb_leakage
# ---------------------------------------------------------------------------
def test_pseudo_cl_close_pair_white_noise_and_catalog_option():
    """Shared close-pair white-noise subtraction matches analytic pair sum."""
    # Two pairs within 3" (in bin 0 and cross 0-1) plus one wide pair at 60"
    ra0 = np.array([10.0, 10.0 + 2.0 / 3600.0, 10.0 + 60.0 / 3600.0])
    dec0 = np.array([0.0, 0.0, 0.0])
    w0 = np.array([1.2, 0.8, 1.0])
    e1_0 = np.array([0.3, 0.2, 0.5])
    e2_0 = np.array([-0.1, 0.4, 0.1])

    ra1 = np.array([10.0 + 1.0 / 3600.0, 11.0])
    dec1 = np.array([0.0, 0.0])
    w1 = np.array([0.9, 1.1])
    e1_1 = np.array([0.25, -0.3])
    e2_1 = np.array([0.15, 0.2])

    pwr = pseudo_cl.close_pair_white_noise(
        [(ra0, dec0, w0, e1_0, e2_0), (ra1, dec1, w1, e1_1, e2_1)],
        radius_arcsec=5.0,
    )
    # Exact auto (0,0): pair (0, 1) within 2" counted twice / (8 pi)
    want_00 = (
        2.0 * w0[0] * w0[1] * (e1_0[0] * e1_0[1] + e2_0[0] * e2_0[1]) / (8 * np.pi)
    )
    # Exact cross (0,1): pairs (bin0[0], bin1[0]) at 1" and (bin0[1], bin1[0]) at 1"
    want_01 = (
        w0[0] * w1[0] * (e1_0[0] * e1_1[0] + e2_0[0] * e2_1[0])
        + w0[1] * w1[0] * (e1_0[1] * e1_1[0] + e2_0[1] * e2_1[0])
    ) / (8 * np.pi)
    npt.assert_allclose(pwr[0, 0], want_00, rtol=1e-13)
    npt.assert_allclose(pwr[0, 1], want_01, rtol=1e-13)
    npt.assert_allclose(pwr[1, 0], want_01, rtol=1e-13)
    npt.assert_allclose(pwr[1, 1], 0.0, atol=1e-15)

    # End-to-end check of get_pseudo_cls_catalog(..., close_pair_arcsec=5.0)
    rng = np.random.default_rng(42)
    n_bg = 600
    ra = np.concatenate([rng.uniform(0.0, 360.0, n_bg), [10.0, 10.0 + 1.5 / 3600.0]])
    dec = np.concatenate(
        [np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_bg))), [0.0, 0.0]]
    )
    e1 = np.concatenate([rng.normal(0.0, 0.2, n_bg), [0.8, 0.8]])
    e2 = np.concatenate([rng.normal(0.0, 0.2, n_bg), [0.0, 0.0]])
    w = np.concatenate([np.ones(n_bg), [5.0, 5.0]])
    dtype = [("RA", "f8"), ("Dec", "f8"), ("e1", "f8"), ("e2", "f8"), ("w", "f8")]
    cat = np.empty(len(ra), dtype=dtype)
    cat["RA"], cat["Dec"], cat["e1"], cat["e2"], cat["w"] = ra, dec, e1, e2, w
    params = dict(ra_col="RA", dec_col="Dec", e1_col="e1", e2_col="e2", w_col="w")

    _, cl_raw, wsp = pseudo_cl.get_pseudo_cls_catalog(
        cat, params, nside=16, binning="linear", ell_step=8
    )
    _, cl_sub, _ = pseudo_cl.get_pseudo_cls_catalog(
        cat,
        params,
        nside=16,
        binning="linear",
        ell_step=8,
        wsp=wsp,
        close_pair_arcsec=5.0,
    )
    # Subtracted coupled white noise shifts decoupled EE & BB by exact wsp.decouple_cell(delta)
    cp = float(
        pseudo_cl.close_pair_white_noise([(ra, dec, w, e1, e2)], radius_arcsec=5.0)[
            0, 0
        ]
    )
    lmax = wsp.wsp.lmax
    delta = np.zeros((4, lmax + 1))
    delta[[0, 3], 2:] = cp
    npt.assert_allclose(
        cl_raw - cl_sub, wsp.decouple_cell(delta), rtol=1e-12, atol=1e-15
    )


def test_harmonic_eb_leakage_uses_per_sample_cl_ee_and_fallback():
    """harmonic_eb_leakage uses custom cl_ee when passed and power-law fallback when None."""
    lmax = 20
    n_ell = lmax + 1
    m = np.zeros((4 * n_ell, 4 * n_ell))
    # Construct analytic EE->EE diagonal = 1 and EE->BE coupling proportional to ell^2
    for ell in range(2, n_ell):
        m[4 * ell, 4 * ell] = 1.0
        m[4 * ell + 3, 4 * ell] = 1e-4 * ell**2
    B = np.zeros((2, n_ell))
    B[0, 2:11] = 1.0 / 9.0
    B[1, 11:21] = 1.0 / 10.0

    # Custom steeply tilted Cl_EE vs flat Cl_EE must yield distinct leakage ratios
    cl_flat = np.ones(n_ell)
    cl_steep = (np.arange(n_ell) + 1.0) ** -3.0
    leak_flat = pseudo_cl.harmonic_eb_leakage(m, B, cl_ee=cl_flat)
    leak_steep = pseudo_cl.harmonic_eb_leakage(m, B, cl_ee=cl_steep)
    leak_default = pseudo_cl.harmonic_eb_leakage(m, B)

    ell_grid = np.arange(n_ell, dtype=float)
    ell_grid[:2] = 0.0
    want_flat = (B @ (1e-4 * ell_grid**2 * (ell_grid >= 2))) / (
        B @ (ell_grid >= 2).astype(float)
    )
    npt.assert_allclose(leak_flat, want_flat, rtol=1e-13)
    assert not np.allclose(leak_steep, leak_flat, rtol=1e-2)
    assert not np.allclose(leak_steep, leak_default, rtol=1e-2)


# ---------------------------------------------------------------------------
# 16. pipeline_3x2pt sacc-real: record xi_lmax metadata & warn on low lmax_cov
# ---------------------------------------------------------------------------
def test_pipeline_sacc_real_records_xi_lmax_and_warns_when_truncated(tmp_path):
    """sacc-real must record xi_lmax in metadata and warn when defaulting below 25000."""
    z = np.arange(0.005, 2.0, 0.02)
    np.savetxt(
        tmp_path / "l.txt", np.column_stack([z, np.exp(-(((z - 0.35) / 0.06) ** 2))])
    )
    np.savetxt(
        tmp_path / "s.txt", np.column_stack([z, np.exp(-(((z - 0.80) / 0.12) ** 2))])
    )
    (tmp_path / "sv.json").write_text(
        json.dumps({"samples": {"bin1": {"n_eff": 2.0, "sigma_e_per_component": 0.25}}})
    )
    recipe = dict(
        nside=16,
        lmax=120,
        real_lmax=100,
        z_grid=[0.005, 1.995, 0.02],
        theta=dict(min_arcmin=10.0, max_arcmin=100.0, nbins=3),
        cosmology=dict(
            logA=3.044,
            omch2=0.12,
            ombh2=0.022,
            h=0.67,
            n_s=0.96,
            HMCode_logT_AGN=7.7,
            m_nu=0.06,
            A_IA=0.0,
            eta_IA=0.0,
        ),
        probe=dict(
            engine="cosmopower_mead2020_feedback", ia_z_pivot=0.62, magnification=False
        ),
        covariance=dict(terms=[]),
        sources=dict(nz=str(tmp_path / "s.txt"), survey=str(tmp_path / "sv.json")),
        lenses=dict(
            count=1e6,
            area_deg2=4000.0,
            nz=str(tmp_path / "l.txt"),
            bias=[1.5],
            fractions=[1.0],
            mag_slope=0.4,
        ),
    )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))

    from sp_validation.cloe.survey import Survey

    sv = Survey.load(recipe_path)
    n_pts = len(sv.real_blocks) * len(sv.theta_nom)
    cov_path = tmp_path / "cov_real.npz"
    np.savez(cov_path, gauss=np.eye(n_pts), lmax_cov=100)
    spec_path = tmp_path / "spectra.npz"
    np.savez(spec_path, cl=np.full((len(sv.pairs), 121), 1e-8))

    out_default = tmp_path / "default.sacc"
    with pytest.warns(
        UserWarning, match="truncating real-space theory at lmax_cov=100"
    ):
        pipeline_3x2pt.main(
            [
                "sacc-real",
                str(recipe_path),
                "--spectra",
                str(spec_path),
                "--covariance",
                str(cov_path),
                "--out",
                str(out_default),
            ]
        )
    s_default = sacc_io.load(out_default, blind="none")
    assert int(s_default.metadata["xi_lmax"]) == 100

    out_explicit = tmp_path / "explicit.sacc"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline_3x2pt.main(
            [
                "sacc-real",
                str(recipe_path),
                "--spectra",
                str(spec_path),
                "--covariance",
                str(cov_path),
                "--lmax",
                "120",
                "--out",
                str(out_explicit),
            ]
        )
    assert not any("truncating real-space theory" in str(w.message) for w in caught)
    s_explicit = sacc_io.load(out_explicit, blind="none")
    assert int(s_explicit.metadata["xi_lmax"]) == 120
