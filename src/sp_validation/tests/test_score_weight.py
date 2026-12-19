"""The score shear estimator (``sp_validation.score_weight``) on known answers.

A noise-free Gaussian ellipticity distribution, whose score is linear in ``e``
(the optimum is the standard estimator); a two-Gaussian mixture under a shape
cut, sheared by a known amount, whose weighted mean of ``e_score`` recovers the
shear; additivity over chunks, the floor ``r0`` and the FITS round trip.
"""

import numpy as np

from sp_validation import score_weight as sw

STEP = 0.01
SHIFT = np.array([(0, 0), (STEP, 0), (-STEP, 0), (0, STEP), (0, -STEP)])


def population(e, shear=(0.0, 0.0), cut=None, seed=1):
    """Branches of galaxies with intrinsic shapes ``e`` (2, n), sheared by
    ``shear`` plus each branch's metacal step (shapes add to first order), and
    S/N, size uniform in [0, 1); ``cut`` keeps ``|e| < cut`` on each branch."""
    rng = np.random.default_rng(seed)
    n = e.shape[1]
    g = e[None] + (SHIFT + shear)[:, :, None]
    snr = np.broadcast_to(rng.random(n), (5, n))
    size = np.broadcast_to(rng.random(n), (5, n))
    sel = (
        np.ones((5, n), bool) if cut is None else np.hypot(*g.transpose(1, 0, 2)) < cut
    )
    return g, snr, size, sel


def mixture(n, seed=0):
    """Shapes from a mixture of Gaussians of widths 0.08 and 0.3, with every
    galaxy's 90-degree rotation (``-e``) so that the intrinsic mean is zero."""
    rng = np.random.default_rng(seed)
    sigma = np.where(rng.random(n) < 0.5, 0.08, 0.3)
    e = rng.normal(size=(2, n)) * sigma
    return np.concatenate([e, -e], axis=1)


def edges_2x2(groups):
    return np.full((groups, 1), 0.5), np.full((groups, 1), 0.5)


ONE_CELL = np.zeros((1, 0)), np.zeros((1, 0))


def test_gaussian_optimum_is_the_standard_estimator():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(2, 1_000_000)) * 0.2
    g, snr, size, sel = population(e)
    group = np.zeros(e.shape[1], int)
    sums = sw.accumulate(g, snr, size, sel, group, ONE_CELL)
    table = sw.fit(sums)
    # the fit's excess over the standard information is the noise of its
    # coefficients, relative ~ K / n; its rho is the standard 1 / sigma^2
    R = sums.R_shear + sums.R_selection
    standard = R.sum(1) ** 2 / sums.C.sum((1, 2))
    np.testing.assert_allclose(table.information().ravel(), standard, rtol=3e-3)
    sigma2 = sums.C.sum((1, 2)) / sums.n
    np.testing.assert_allclose(table.rho.ravel(), 1 / sigma2, rtol=2e-3)


def test_weighted_mean_of_e_score_recovers_shear():
    e = mixture(200_000)
    group = np.repeat([0, 1], e.shape[1] // 2)
    rng = np.random.default_rng(3)
    group = rng.permutation(group)
    edges = edges_2x2(2)
    table = sw.fit(sw.accumulate(*population(e, cut=0.6), group, edges))
    assert np.all(table.information() > 0)
    # the mixture's score is not linear in e: the optimum gains over W = 1
    sums = sw.accumulate(*population(e, cut=0.6), group, edges)
    R = sums.R_shear + sums.R_selection
    assert table.information().sum() > 1.2 * (R.sum(1) ** 2 / sums.C.sum((1, 2))).sum()
    for shear in [(0.005, -0.003), (-0.004, 0.002)]:
        g, snr, size, sel = population(e, shear, cut=0.6)
        ns = sel[0]
        e_score, w_score = sw.evaluate(
            table, g[0][:, ns], snr[0][ns], size[0][ns], group[ns]
        )
        mean = e_score @ w_score / w_score.sum()
        np.testing.assert_allclose(mean, shear, rtol=0.01)


def test_sums_add_over_chunks_and_floor_flattens_w():
    e = mixture(20_000)
    g, snr, size, sel = population(e, cut=0.6)
    group = np.zeros(e.shape[1], int)
    group[::3] = -1  # outside every group
    edges = edges_2x2(1)
    whole = sw.accumulate(g, snr, size, sel, group, edges, r0=0.05)
    half = e.shape[1] // 2
    parts = sum(
        sw.accumulate(
            g[..., s], snr[:, s], size[:, s], sel[:, s], group[s], edges, r0=0.05
        )
        for s in (slice(None, half), slice(half, None))
    )
    for k in ("n", "C", "R_shear", "R_selection"):
        np.testing.assert_allclose(getattr(parts, k), getattr(whole, k), atol=1e-9)
    assert whole.n.sum() == np.sum(sel[0] & (group == 0))
    table = sw.fit(whole)
    assert table.knots[0] == 0.05 and len(table.knots) == len(sw.KNOTS) - 1
    W = table.weight(np.array([0.0, 0.02, 0.05]), np.zeros(3, int))
    np.testing.assert_allclose(W, W[0])
    _, w_score = sw.evaluate(table, g[0], snr[0], size[0], group)
    assert np.all(w_score[group < 0] == 0) and np.all(w_score[group == 0] > 0)


def test_table_round_trip(tmp_path):
    e = mixture(5_000)
    group = np.zeros(e.shape[1], int)
    table = sw.fit(sw.accumulate(*population(e), group, edges_2x2(1), r0=0.01))
    sw.write_table(tmp_path / "score.fits", table)
    back = sw.read_table(tmp_path / "score.fits")
    for k in sw.Table._fields:
        np.testing.assert_array_equal(getattr(back, k), getattr(table, k))


def test_nonfinite_noshear_shape_and_coordinates_do_not_crash_or_weight():
    e = mixture(2_000)
    g, snr, size, sel = population(e, cut=0.6)
    g = g.copy()
    snr = snr.copy()
    size = size.copy()
    sel = sel.copy()
    # Row 0: NaN no-shear shape, deselected in ns but selected in 1P (triggered IndexError)
    g[0, :, 0] = np.nan
    sel[0, 0] = False
    sel[1, 0] = True
    # Row 1: non-finite S/N; Row 2: non-finite size
    snr[0, 1] = np.nan
    size[0, 2] = np.inf
    group = np.zeros(e.shape[1], int)
    edges = edges_2x2(1)
    sums = sw.accumulate(g, snr, size, sel, group, edges)
    assert np.all(np.isfinite(sums.C))
    assert np.all(np.isfinite(sums.R_shear))
    assert np.all(np.isfinite(sums.R_selection))
    table = sw.fit(sums)
    e_score, w_score = sw.evaluate(table, g[0], snr[0], size[0], group)
    assert w_score[0] == 0.0 and w_score[1] == 0.0 and w_score[2] == 0.0
    assert np.all(e_score[:, 0] == 0.0)
    assert np.all(e_score[:, 1] == 0.0) and np.all(e_score[:, 2] == 0.0)


def test_sums_add_rejects_mismatched_edges_or_knots():
    e = mixture(1_000)
    g, snr, size, sel = population(e)
    group = np.zeros(e.shape[1], int)
    s1 = sw.accumulate(g, snr, size, sel, group, edges_2x2(1), r0=0.03)
    s2 = sw.accumulate(g, snr, size, sel, group, edges_2x2(1), r0=0.05)
    try:
        _ = s1 + s2
    except ValueError:
        pass
    else:
        raise AssertionError("Adding Sums with different knots must raise ValueError")
