"""Unit tests for sp_validation.zslice_blending."""

import numpy as np

from sp_validation import response
from sp_validation import zslice_blending as zb
from sp_validation.nz import calibration as nz_cal
from sp_validation.nz import modes as nz_modes


def _synthetic_catalog(n_obj, n_tiles, rng, g_applied_1, g_applied_2, r_true=0.85, sigma_e=0.05):
    """Build a synthetic 5-branch NGMIX catalogue with known linear shear response."""
    tiles = rng.integers(0, n_tiles, size=n_obj)
    e1_int = rng.normal(0.0, sigma_e, size=n_obj)
    e2_int = rng.normal(0.0, sigma_e, size=n_obj)
    snr = rng.uniform(20.0, 120.0, size=n_obj)
    size = rng.uniform(1.1, 4.0, size=n_obj)
    step = 0.01

    g1_ns = e1_int + r_true * g_applied_1
    g2_ns = e2_int + r_true * g_applied_2

    rows = {}
    for b, (dg1, dg2) in [
        ("NOSHEAR", (0.0, 0.0)),
        ("1P", (step, 0.0)),
        ("1M", (-step, 0.0)),
        ("2P", (0.0, step)),
        ("2M", (0.0, -step)),
    ]:
        rows[f"NGMIX_G1_{b}"] = g1_ns + r_true * dg1
        rows[f"NGMIX_G2_{b}"] = g2_ns + r_true * dg2
        rows[f"NGMIX_FLUX_{b}"] = snr
        rows[f"NGMIX_FLUX_ERR_{b}"] = np.ones(n_obj)
        rows[f"NGMIX_T_{b}"] = size
        rows[f"NGMIX_T_PSF_RECONV_{b}"] = np.ones(n_obj)
        rows[f"NGMIX_FLAGS_{b}"] = np.zeros(n_obj, dtype=np.int32)
    return rows, tiles


def test_ngamma_exact_closure_and_blending_matrix():
    """Known cross-redshift blending response is recovered exactly in both minus and zero modes."""
    rng_base = np.random.default_rng(123)
    n_obj, n_tiles = 6000, 12
    g_in = 0.025
    # Suppose objects in bin i respond with weights N_true across 4 slices, summing to 1 + m_true
    n_true = np.array([0.04, 0.18, 0.72, 0.035])
    r_bar_true = n_true.sum()  # 0.975 -> m = -0.025

    cuts = response.Cuts(10.0, 500.0, 0.707, 9.0, False)
    edges = response.table_edges(cuts, num_bins=5)
    tab = response.unit_table(edges)
    labels = np.arange(n_tiles)

    def make_sums(slice_shears_1, slice_shears_2):
        # Shared noise realization across every branch
        rng = np.random.default_rng(999)
        g_eff_1 = float(np.dot(n_true, slice_shears_1))
        g_eff_2 = float(np.dot(n_true, slice_shears_2))
        rows, tiles = _synthetic_catalog(n_obj, n_tiles, rng, g_eff_1, g_eff_2)
        return response.accumulate(rows, cuts, edges, groups=tiles, labels=labels)

    ones = np.ones(4)
    s_1p = make_sums(+g_in * ones, 0.0 * ones)
    s_1m = make_sums(-g_in * ones, 0.0 * ones)
    s_2p = make_sums(0.0 * ones, +g_in * ones)
    s_2m = make_sums(0.0 * ones, -g_in * ones)

    # Mode A: DES Y3 minus-background (+g in slice a, -g outside)
    slice_1_minus = []
    slice_2_minus = []
    for a in range(4):
        sh = -g_in * ones
        sh[a] = +g_in
        slice_1_minus.append((make_sums(sh, 0.0 * ones), s_1m))
        slice_2_minus.append((make_sums(0.0 * ones, sh), s_2m))

    jk_minus = zb.ngamma_jackknife(
        {0: (s_1p, s_1m), 1: (s_2p, s_2m)},
        {0: slice_1_minus, 1: slice_2_minus},
        g_in,
        tab,
    )
    est = jk_minus["estimate"]
    np.testing.assert_allclose(est["R_bar"], r_bar_true, atol=1e-12)
    np.testing.assert_allclose(est["N_gamma"], n_true, atol=1e-12)
    np.testing.assert_allclose(est["closure_residual"], 0.0, atol=1e-12)
    assert jk_minus["cov"].shape == (5, 5)

    # Mode B: paired +-g around zero
    slice_1_zero = []
    slice_2_zero = []
    for a in range(4):
        sh_p = np.zeros(4)
        sh_p[a] = +g_in
        sh_m = np.zeros(4)
        sh_m[a] = -g_in
        slice_1_zero.append((make_sums(sh_p, 0.0 * ones), make_sums(sh_m, 0.0 * ones)))
        slice_2_zero.append((make_sums(0.0 * ones, sh_p), make_sums(0.0 * ones, sh_m)))

    jk_zero = zb.ngamma_jackknife(
        {0: (s_1p, s_1m), 1: (s_2p, s_2m)},
        {0: slice_1_zero, 1: slice_2_zero},
        g_in,
        tab,
    )
    np.testing.assert_allclose(jk_zero["estimate"]["N_gamma"], n_true, atol=1e-12)
    np.testing.assert_allclose(jk_zero["estimate"]["closure_residual"], 0.0, atol=1e-12)


def test_ngamma_mcal_prediction():
    z_slices = [(0.0, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.05), (1.05, 3.0)]
    z_true = np.array([0.2, 0.45, 0.65, 0.9, 1.5])
    weights = np.array([1.0, 2.0, 3.0, 2.0, 2.0])
    r_g = np.ones(5)
    z_grid = np.linspace(0.0, 3.0, 61)
    pred = zb.ngamma_mcal_prediction(z_true, weights, r_g, z_slices, z_grid=z_grid)
    np.testing.assert_allclose(pred["N_gamma_mcal"], [0.1, 0.2, 0.3, 0.2, 0.2])
    np.testing.assert_allclose(np.trapezoid(pred["nz_mcal"], z_grid), 1.0, atol=1e-6)


def test_match_truth_and_blended_mags():
    truth_ra = np.array([150.0, 150.0 + 0.3 / 3600.0, 150.1])
    truth_dec = np.array([30.0, 30.0, 30.0])
    truth_z = np.array([0.4, 0.9, 0.6])
    # First galaxy is 3x brighter than second
    truth_flux = np.array([300.0, 100.0, 200.0])
    det_ra = np.array([150.0 + 0.2 / 3600.0, 150.1, 151.0])
    det_dec = np.array([30.0, 30.0, 30.0])

    m = zb.match_truth(det_ra, det_dec, truth_ra, truth_dec, truth_z, truth_flux, max_radius_arcsec=1.0)
    assert list(m["matched"]) == [True, True, False]
    assert list(m["n_within"]) == [2, 1, 0]
    # Detection 0 is closer to galaxy 1 (0.1") than galaxy 0 (0.2"), but galaxy 0 is brighter
    assert m["nearest_idx"][0] == 1
    assert m["brightest_idx"][0] == 0
    np.testing.assert_allclose(m["z_flux_weighted"][0], (300 * 0.4 + 100 * 0.9) / 400)
    np.testing.assert_allclose(m["flux_frac_primary"][0], 0.75)

    # Blended magnitudes: sum of 300 and 100 -> flux 400
    truth_mags = 30.0 - 2.5 * np.log10(truth_flux[:, None] * np.ones((1, 5)))
    bmags = zb.blended_truth_magnitudes(m["neighbors"], truth_mags, zp=30.0)
    np.testing.assert_allclose(bmags[0], 30.0 - 2.5 * np.log10(400.0), atol=1e-10)
    assert np.all(np.isnan(bmags[2]))


def test_route1_and_route2_bin_assignment():
    edges = [0.10, 0.38, 0.55, 0.75, 1.20]
    z = np.array([0.05, 0.10, 0.37, 0.38, 0.60, 1.19, 1.20, np.nan])
    bins = zb.assign_bins_true_z(z, edges)
    assert list(bins) == [0, 1, 1, 2, 3, 4, 0, 0]

    # Route 2 with a tiny synthetic SOM
    rng = np.random.default_rng(7)
    train_mag = rng.uniform(20.0, 23.0, size=(200, 5))
    som = nz_cal.train(train_mag, side=4, epochs=5, seed=1)
    som["group_map"] = np.arange(16, dtype=np.int32)
    cell_photoz = np.linspace(0.2, 1.0, 16)
    gold = np.ones((4, 16), dtype=bool)
    gold[0, 0] = False  # mask one cell in bin 1

    noisy = zb.perturb_magnitudes(train_mag[:20], rng=rng)
    res = zb.assign_bins_som_photoz(noisy, som, cell_photoz, edges, gold=gold)
    assert res["tom_bin"].shape == (20,)
    assert np.all((res["tom_bin"] >= 0) & (res["tom_bin"] <= 4))


def test_fit_ngamma_model_recovers_known_m_and_dz():
    """Smooth MacCrann+22 fitter recovers injected (m, Delta z) within <0.2 sigma."""
    z = np.linspace(0.0, 2.5, 251)
    # Realistic UNIONS-like bin 3 n(z) centred near 0.61
    nz_mcal = (z ** 4.0) * np.exp(-((z / 0.55) ** 2.2))
    nz_mcal /= np.trapezoid(nz_mcal, z)
    zbar_mcal = np.trapezoid(z * nz_mcal, z)

    z_slices = [(0.0, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.05), (1.05, 2.5)]
    # Inject a known shift dz = -0.015 and multiplicative bias m = -0.022
    m_inj = -0.022
    dz_inj = -0.015
    nz_true = (1.0 + m_inj) * np.interp(z - dz_inj, z, nz_mcal, left=0.0, right=0.0)
    r_bar_obs = float(np.trapezoid(nz_true, z))
    n_gamma_obs = zb._integrate_slices(z, nz_true, z_slices)
    cov = np.diag([0.002 ** 2] + [0.0025 ** 2] * len(z_slices))

    fit = zb.fit_ngamma_model(
        z, nz_mcal, z_slices, r_bar_obs, n_gamma_obs, cov,
        n_walkers=12, n_steps=1500, burn_in=500, thin=4, seed=11,
    )
    assert abs(fit["m_mean"] - m_inj) < 0.0015
    assert abs(fit["dz_mean"] - dz_inj) < 0.0025
    assert fit["mdz_cov"].shape == (2, 2)
    assert fit["chi2_map"] < 2.0


def test_project_shift_onto_modes():
    z = np.linspace(0.0, 2.0, 41)
    rng = np.random.default_rng(42)
    base = np.stack([
        np.exp(-0.5 * ((z - z0) / 0.12) ** 2) for z0 in (0.3, 0.5, 0.7, 0.95)
    ])
    base /= np.trapezoid(base, z, axis=-1)[..., None]
    # Ensemble of shifted realisations
    shifts = rng.normal(0.0, 0.015, size=(300, 4))
    reals = nz_modes.shift_stretch(z, base, shifts, np.ones_like(shifts))
    fisher = np.eye(4 * len(z))
    m = nz_modes.fit(z, reals, nz_modes.fisher_metric(fisher), n_modes=4)

    shifted = nz_modes.shift_stretch(z, base, np.array([-0.008, -0.010, -0.006, -0.012]), np.ones(4))
    proj = zb.project_shift_onto_modes(m, base, shifted)
    np.testing.assert_allclose(proj["dz_reconstructed"], proj["dz_true"], atol=1e-3)
