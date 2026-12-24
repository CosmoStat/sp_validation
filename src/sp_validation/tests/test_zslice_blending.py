"""Unit tests for sp_validation.zslice_blending."""

import numpy as np

from sp_validation import zslice_blending as zb
from sp_validation.nz import calibration as nz_cal
from sp_validation.nz import modes as nz_modes


def _sliced_sky(seed=5, shear=0.025, share=0.3, r_true=0.85, step=0.01):
    """Rows of the + and - simulation of each of three slices: a galaxy takes ``share``
    of the shear of the slice's brightest galaxy within 2 arcsec if it lies within 1."""
    rng = np.random.default_rng(seed)
    n, side = 6000, 300.0
    xy, mag = rng.uniform(0, side, (n, 2)), rng.uniform(21, 26, n)
    slices, seen = rng.integers(0, 3, n), np.flatnonzero(mag < 24.5)
    seen = seen[zb.brightest_within(xy[seen], xy, mag, 1.0) == seen]
    noise, weight = rng.normal(0, 0.2, (2, len(seen))), rng.uniform(0.5, 1, len(seen))
    patch = (xy[seen] / side * 3).astype(int) @ [3, 1]
    metacal = step * np.array([[0, 1, -1, 0, 0], [0, 0, 0, 1, -1]])
    simulations, takes = [], np.zeros((3, len(seen)))
    for s in range(3):
        own, cell = zb.neighbor_cell(xy[seen], xy, mag, slices == s)
        close = cell < np.searchsorted(zb.SEPARATION, 1.0) * zb.N_CONTRAST
        takes[s] = np.where(slices[seen] == s, 1.0, share * close)
        near = np.min(np.hypot(*(xy[seen][:, None] - xy[slices == s]).T), 0) <= 5
        for sign in (1, -1):
            e = noise + r_true * sign * shear * takes[s]
            e = (e[..., None] + r_true * metacal[:, None]).reshape(2, -1)
            rows = dict(
                at=xy[seen], group=slices[seen], patch=patch, own=own, cell=cell
            )
            rows |= dict(weight=weight, near=near)
            rows = {k: np.repeat(v, 5, 0) for k, v in rows.items()}
            simulations.append(
                rows | dict(shape=e, image=np.tile(np.arange(5), len(seen)))
            )
    weights = np.array([weight * (slices[seen] == g) for g in range(3)])
    return simulations, weights @ takes.T / weights.sum(1, keepdims=True), patch


def test_slice_response_and_neighbor_response():
    """Both estimators return the share of its shear each group takes from each slice."""
    shear, own = 0.025, np.arange(3)
    simulations, truth, _ = _sliced_sky(shear=shear)
    assert 0.002 < truth[0, 1] < 0.1
    columns = ("group", "image", "patch", "weight", "shape")
    sums = np.stack(
        [zb.slice_sums(*(t[k] for k in columns), 3, 9, t["near"]) for t in simulations]
    )
    table, far = zb.slice_response(sums.sum(-1), own, shear)
    other = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(table[other], truth[other], atol=1e-12)
    np.testing.assert_allclose(np.diag(table), 1 + 2 * shear**2, atol=1e-12)
    np.testing.assert_allclose(far[other], 0, atol=1e-12)

    changes = [zb.neighbor_sums(*simulations[2 * s : 2 * s + 2], 3, 9) for s in own]
    calibration = zb.metacal_response(sums[:, :3].sum((0, -1)))
    np.testing.assert_allclose(calibration, 0.85, atol=1e-12)
    pooled = zb.NeighborResponse(np.stack(changes, 3), calibration, own, shear)
    value, deviations = zb.patch_jackknife(pooled.table, 9)
    np.testing.assert_allclose(value, truth * other, atol=1e-12)
    assert deviations.shape == (9, 3, 3)
    np.testing.assert_allclose(pooled.alike(np.eye(3)), 1, atol=1e-12)

    # The neighbors of some patches alone, with the pair response of all.
    half = np.arange(9) < 4
    some = zb.NeighborResponse(
        np.stack(changes, 3), calibration, own, shear, count_in=half
    )
    alone = zb.NeighborResponse(np.stack(changes, 3)[:, half], calibration, own, shear)
    np.testing.assert_allclose(some.table(), alone.table(), atol=1e-12)


def test_a_row_without_a_partner_counts_alone():
    simulations, _, _ = _sliced_sky()
    plus, minus = simulations[:2]
    fewer = {k: v[..., 5:] if k == "shape" else v[5:] for k, v in minus.items()}
    both, lost = (
        zb.neighbor_sums(plus, minus, 3, 9),
        zb.neighbor_sums(plus, fewer, 3, 9),
    )
    lost_weight = minus["weight"][:5] * minus["shape"][:, :5]
    np.testing.assert_allclose((lost - both).sum((1, 2, 3, 4))[1:], lost_weight.sum(1))


def test_distant_bright_neighbor_does_not_eclipse_close_neighbor():
    """A brighter neighbor at 2–5 arcsec must not hide a fainter neighbor within reach."""
    # Host at origin (mag 23), faint close neighbor at 0.4" (mag 24.5),
    # brighter distant neighbor at 3.5" (mag 21.0), plus an isolated host with only 3.5".
    xy = np.array([[0.0, 0.0], [0.4, 0.0], [3.5, 0.0], [50.0, 0.0], [53.5, 0.0]])
    mag = np.array([23.0, 24.5, 21.0, 23.0, 21.0])
    in_slice = np.array([False, True, True, False, True])
    at = np.array([[0.0, 0.0], [50.0, 0.0]])
    _, cell = zb.neighbor_cell(at, xy, mag, in_slice, reach=2.0)

    sep_bin = cell // zb.N_CONTRAST
    contrast_bin = cell % zb.N_CONTRAST
    # Host 0 gets the 0.4" neighbor (sep bin 1: 0.3–0.5", contrast +1.5 -> bin 6)
    assert sep_bin[0] == 1
    assert contrast_bin[0] == np.digitize(1.5, zb.CONTRAST[1:-1])
    # Host 1 has no <2" neighbor, so it falls back to the 3.5" neighbor (sep bin 7: 3–5")
    assert sep_bin[1] == 7
    assert contrast_bin[1] == np.digitize(-2.0, zb.CONTRAST[1:-1])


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

    m = zb.match_truth(
        det_ra, det_dec, truth_ra, truth_dec, truth_z, truth_flux, max_radius_arcsec=1.0
    )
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
    nz_mcal = (z**4.0) * np.exp(-((z / 0.55) ** 2.2))
    nz_mcal /= np.trapezoid(nz_mcal, z)

    z_slices = [(0.0, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.05), (1.05, 2.5)]
    # Inject a known shift dz = -0.015 and multiplicative bias m = -0.022
    m_inj = -0.022
    dz_inj = -0.015
    nz_true = (1.0 + m_inj) * np.interp(z - dz_inj, z, nz_mcal, left=0.0, right=0.0)
    r_bar_obs = float(np.trapezoid(nz_true, z))
    n_gamma_obs = zb._integrate_slices(z, nz_true, z_slices)
    cov = np.diag([0.002**2] + [0.0025**2] * len(z_slices))

    fit = zb.fit_ngamma_model(
        z,
        nz_mcal,
        z_slices,
        r_bar_obs,
        n_gamma_obs,
        cov,
        n_walkers=12,
        n_steps=1500,
        burn_in=500,
        thin=4,
        seed=11,
    )
    assert abs(fit["m_mean"] - m_inj) < 0.0015
    assert abs(fit["dz_mean"] - dz_inj) < 0.0025
    assert fit["mdz_cov"].shape == (2, 2)
    assert fit["chi2_map"] < 2.0


def test_project_shift_onto_modes():
    z = np.linspace(0.0, 2.0, 41)
    rng = np.random.default_rng(42)
    base = np.stack(
        [np.exp(-0.5 * ((z - z0) / 0.12) ** 2) for z0 in (0.3, 0.5, 0.7, 0.95)]
    )
    base /= np.trapezoid(base, z, axis=-1)[..., None]
    # Ensemble of shifted realisations
    shifts = rng.normal(0.0, 0.015, size=(300, 4))
    reals = nz_modes.shift_stretch(z, base, shifts, np.ones_like(shifts))
    fisher = np.eye(4 * len(z))
    m = nz_modes.fit(z, reals, nz_modes.fisher_metric(fisher), n_modes=4)

    shifted = nz_modes.shift_stretch(
        z, base, np.array([-0.008, -0.010, -0.006, -0.012]), np.ones(4)
    )
    proj = zb.project_shift_onto_modes(m, base, shifted)
    np.testing.assert_allclose(proj["dz_reconstructed"], proj["dz_true"], atol=1e-3)
