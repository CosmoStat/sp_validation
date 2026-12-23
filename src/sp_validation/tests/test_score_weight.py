"""The score shear estimator (``sp_validation.score_weight``) on known answers.

A noise-free Gaussian ellipticity distribution, whose score is linear in ``e``
(the optimum is the standard estimator); a two-Gaussian mixture under a shape
cut, sheared by a known amount, whose weighted mean of ``e_score`` recovers the
shear; additivity over chunks, the floor ``r0`` and the FITS round trip.
"""

import numpy as np
import pytest
import yaml

from sp_validation import response
from sp_validation import score_weight as sw
from sp_validation.sample import pipeline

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
    R = sums.R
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
    R = sums.R
    assert table.information().sum() > 1.2 * (R.sum(1) ** 2 / sums.C.sum((1, 2))).sum()
    for shear in [(0.005, -0.003), (-0.004, 0.002)]:
        g, snr, size, sel = population(e, shear, cut=0.6)
        ns = sel[0]
        e_score, w_score = sw.evaluate(
            table, g[0][:, ns], snr[0][ns], size[0][ns], group[ns]
        )
        mean = e_score @ w_score / w_score.sum()
        np.testing.assert_allclose(mean, shear, rtol=0.01)


def test_smooth_table_is_bounded_where_it_was_fitted_on_few_galaxies():
    # Shapes that reach |e| = 0.6 in only a handful of the fitted galaxies.
    rng = np.random.default_rng(4)
    e = rng.normal(size=(2, 100_000)) * 0.14
    g, snr, size, sel = population(e)
    g = g + rng.normal(size=g.shape) * 0.05  # each image has its own noise
    sums = sw.accumulate(g, snr, size, sel, np.zeros(e.shape[1], int), ONE_CELL)
    expected = 1 / (0.14**2 + 0.05**2)
    r, cell = np.linspace(0.05, 1, 50), np.zeros(50, int)
    rough = sw.fit(sums).weight(r, cell) / expected
    smooth = sw.fit(sums, smooth=1.0).weight(r, cell) / expected
    assert np.abs(rough - 1).max() > 0.5
    np.testing.assert_allclose(smooth, 1, atol=0.25)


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
    for k in ("n", "C", "R"):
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
    assert np.all(np.isfinite(sums.R))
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


def per_image_rows(n, shear=(0.0, 0.0), seed=7):
    """A catalogue detected on each metacal image: every image holds its own
    subset of the galaxies, in its own row order, with a size cut and a shape
    that respond to shear."""
    rng = np.random.default_rng(seed)
    e = mixture(n // 2, seed)
    n = e.shape[1]
    snr = np.exp(rng.uniform(np.log(8), np.log(200), n))
    size = rng.uniform(0.2, 3, n)
    rows = {}
    for b, step in zip(sw.BRANCHES, SHIFT, strict=True):
        g = e + (step + shear)[:, None]
        # Round galaxies are detected more often, so detection responds to shear.
        found = np.flatnonzero(np.hypot(*g) < 0.6)
        found = np.random.default_rng(len(rows)).permutation(found)
        pad = n - len(found)
        s = response.SUFFIX[b]
        for name, v in dict(
            G1=g[0], G2=g[1], SNR=snr, FLUX=1.6 * snr, T=size, T_PSF_RECONV=1 + 0 * snr
        ).items():
            rows[f"NGMIX_{name}_{s}"] = np.r_[v[found], np.zeros(pad)]
        rows[f"NGMIX_FLUX_ERR_{s}"] = np.ones(n)
        rows[f"NGMIX_FLAGS_{s}"] = np.r_[np.zeros(len(found)), np.ones(pad)]
    return rows


METACAL = dict(
    gal_snr="NGMIX_SNR",
    gal_snr_min=10,
    gal_snr_max=500,
    gal_rel_size_min=0.4,
    gal_rel_size_max=9,
    gal_size_corr_ell=False,
)


def per_image_table(rows):
    """The table of ``rows``, with the response of each image's own rows."""
    g, snr, size, sel = sw.branches(rows, response.Cuts.from_config(METACAL))
    group = np.zeros(g.shape[-1], int)
    edges = sw.quantile_edges(snr[0], size[0], group, sel[0], 1, shape=(2, 2))
    sums = sw.accumulate(g, snr, size, sel, group, edges, estimator="joint")
    return sw.fit(sums, snr="NGMIX_SNR")


def test_joint_response_does_not_depend_on_row_order():
    rows = per_image_rows(40_000)
    shuffled = dict(rows)
    order = np.random.default_rng(0).permutation(len(rows["NGMIX_G1_1P"]))
    for name in rows:
        if name.endswith("_1P"):
            shuffled[name] = rows[name][order]
    np.testing.assert_allclose(per_image_table(shuffled).a, per_image_table(rows).a)


def test_score_scheme_calibrates_a_per_image_catalogue(tmp_path):
    # Fitted on one catalogue, applied to others with a known shear.
    path = tmp_path / "score.fits"
    sw.write_table(path, per_image_table(per_image_rows(400_000, seed=1)))
    score = METACAL | dict(weight_scheme="score", weight_table=str(path))
    unit = METACAL | dict(weight_scheme="des", des_num_bins=1)
    g_in = 0.02
    mean, error = {}, {}
    for name, metacal in (("score", score), ("unit", unit)):
        plus, minus = (
            response.calibrate_catalogue(
                per_image_rows(400_000, (s * g_in, 0)),
                metacal | dict(additive_correction=False),
            )
            for s in (1, -1)
        )
        mean[name] = (
            np.average(plus["e"][0], weights=plus["w"])
            - np.average(minus["e"][0], weights=minus["w"])
        ) / 2
        w, e = plus["w"], plus["e"]
        error[name] = np.sqrt(np.sum(w**2 * e**2) / 2) / w.sum()
        np.testing.assert_allclose(mean[name], g_in, rtol=0.02)
    assert error["score"] < 0.9 * error["unit"]


def test_score_table_must_share_the_cuts_snr(tmp_path):
    path = tmp_path / "score.fits"
    sw.write_table(path, per_image_table(per_image_rows(20_000)))
    metacal = METACAL | dict(weight_scheme="score", weight_table=str(path))
    assert response.Weighting.from_config(metacal).fixed.scheme == "score"
    with pytest.raises(ValueError, match="S/N"):
        response.Weighting.from_config(metacal | dict(gal_snr="FLUX/FLUX_ERR"))


def test_shipped_per_image_config_weights_what_it_selects():
    """The table of ``mask_per_image_detection.yaml`` reads with its cuts, every
    cell has weight, and W is bounded, never negative, and positive where most
    shapes are."""
    path = response.ROOT / "config/calibration/mask_per_image_detection.yaml"
    weighting = response.Weighting.from_config(
        yaml.safe_load(path.read_text())["metacal"]
    )
    assert weighting.scheme == "score" and weighting.cuts.snr == "NGMIX_SNR"
    assert np.all(weighting.fixed.w > 0)
    r = np.linspace(0, 1, 101)
    cells = range(weighting.score.rho.size)
    W = np.array([weighting.score.weight(r, np.full(101, c)) for c in cells])
    assert W.min() >= 0 and W.max() < 200 and W[:, 10:41].min() > 0


def test_a_joint_fit_is_cut_on_r_and_weighted_on_both_bands():
    rows = per_image_rows(4_000)
    cuts = response.Cuts.from_config(METACAL)
    in_r = response.branch_columns(rows, "p1", snr=cuts.snr)
    joint = dict(rows)
    for s in response.SUFFIX.values():
        joint[f"NGMIX_SNR_R_{s}"] = rows[f"NGMIX_SNR_{s}"]
        joint[f"NGMIX_SNR_{s}"] = 1.2 * rows[f"NGMIX_SNR_{s}"]
    both = response.branch_columns(joint, "p1", snr=cuts.snr)
    np.testing.assert_array_equal(
        response.select(both, cuts), response.select(in_r, cuts)
    )
    np.testing.assert_array_equal(both["snr"], 1.2 * in_r["snr"])
    selection = dict(dat=[], metacal=METACAL)
    assert "NGMIX_SNR_R_1P" in pipeline.source_columns(selection, joint)
    assert "NGMIX_SNR_R_1P" not in pipeline.source_columns(selection, rows)
