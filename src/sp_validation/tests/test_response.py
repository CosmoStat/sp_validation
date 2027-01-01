"""The metacal response core (``sp_validation.response``), against its definitions.

Small hand-computable cases, additivity over chunks and groups, the table's
pooling rule, the jackknife against brute-force deletion, the self-weighting
bias of a self-fitted table, the recovery of a known shear from synthetic
simulations, and the in-memory catalogue calibration.
"""

from itertools import product

import numpy as np
import pytest
from astropy.io import fits

from sp_validation import response
from sp_validation.response import (
    BRANCHES,
    ESTIMATES,
    SUFFIX,
    Cuts,
    Table,
    accumulate,
    estimate,
    fit_table,
    jackknife,
    refit,
    shear_bias,
    shear_bias_jackknife,
    unit_table,
)

STEP = 0.01
SHIFT = dict(ns=(0, 0), p1=(STEP, 0), m1=(-STEP, 0), p2=(0, STEP), m2=(0, -STEP))
CUTS = Cuts(10.0, 500.0, 0.5, 3.0, True)
SIGMA_E = 0.34


def rows_from(g, snr, size, flags=None, errors=None, extra=None):
    """Catalogue columns from per-branch shapes ``g[b]`` (2, n), ``snr[b]``,
    ``size[b]`` and optionally ``flags[b]`` and ``errors[b]`` (2, n)."""
    rows = {}
    for b in BRANCHES:
        s = SUFFIX[b]
        n = len(snr[b])
        rows[f"NGMIX_G1_{s}"], rows[f"NGMIX_G2_{s}"] = np.asarray(g[b], float)
        rows[f"NGMIX_FLUX_{s}"] = np.asarray(snr[b], float)
        rows[f"NGMIX_FLUX_ERR_{s}"] = np.ones(n)
        rows[f"NGMIX_T_{s}"] = np.asarray(size[b], float)
        rows[f"NGMIX_T_ERR_{s}"] = np.zeros(n)
        rows[f"NGMIX_T_PSF_RECONV_{s}"] = np.ones(n)
        rows[f"NGMIX_FLAGS_{s}"] = np.zeros(n) if flags is None else flags[b]
        if errors is not None:
            rows[f"NGMIX_G1_ERR_{s}"], rows[f"NGMIX_G2_ERR_{s}"] = errors[b]
    rows.update(extra or {})
    return rows


def synthetic(n, shear=(0.0, 0.0), seed=0, noise_seed=None, tiles=6):
    """A metacal catalogue of ``n`` galaxies sheared by ``shear``.

    Galaxies (from ``seed``) carry an intrinsic shape, a per-object response
    matrix, and an S/N and size that move with the applied shear ``s`` through
    ``e_int . s``, so both the cuts and the table weights respond to shear.
    Every branch applies ``shear`` plus its metacal step. Measurement noise
    (from ``noise_seed``) is shared by the branches. A few rows have nonfinite
    or degenerate coordinates, and a few are flagged.
    """
    rng = np.random.default_rng(seed)
    e_int = rng.normal(0, 0.25, (2, n))
    e_int /= np.maximum(1, np.hypot(*e_int) / 0.9)
    diag = rng.uniform(0.5, 1.0, n)
    matrix = np.array(
        [[diag, 0.05 * rng.normal(size=n)], [0.03 * rng.normal(size=n), 0.9 * diag]]
    )
    snr0 = np.exp(rng.normal(np.log(30), 0.9, n))
    size0 = np.exp(rng.normal(np.log(1.1), 0.45, n))
    tpsf = rng.uniform(0.8, 1.2, n)
    tile = rng.integers(0, tiles, n)
    flagged = rng.random(n) < 0.02
    noise_rng = np.random.default_rng(seed + 1 if noise_seed is None else noise_seed)
    noise = noise_rng.normal(0, 1, (2, n)) * 2 / snr0
    names = ("G1", "G2", "G1_ERR", "G2_ERR", "FLUX", "FLUX_ERR", "T", "T_ERR")
    fields = [
        (f"NGMIX_{k}_{SUFFIX[b]}", "f8")
        for b in BRANCHES
        for k in (*names, "T_PSF_RECONV", "FLAGS")
    ]
    data = np.zeros(n, dtype=fields + [("TILE_ID", "U8"), ("RA", "f8"), ("Dec", "f8")])
    for b in BRANCHES:
        s = np.add(shear, SHIFT[b])
        e = e_int + np.einsum("ijn,j->in", matrix, s) + noise
        projection = e_int[0] * s[0] + e_int[1] * s[1]
        snr = snr0 * (1 + 6 * projection)
        size = size0 * (1 + 4 * projection)
        x = SUFFIX[b]
        data[f"NGMIX_G1_{x}"], data[f"NGMIX_G2_{x}"] = e
        data[f"NGMIX_G1_ERR_{x}"] = data[f"NGMIX_G2_ERR_{x}"] = 1.5 / snr
        data[f"NGMIX_FLUX_{x}"] = 2 * snr
        data[f"NGMIX_FLUX_ERR_{x}"] = 2
        data[f"NGMIX_T_{x}"] = size * tpsf
        data[f"NGMIX_T_PSF_RECONV_{x}"] = tpsf
        data[f"NGMIX_FLAGS_{x}"] = flagged
    # Nonfinite and degenerate coordinates, on every branch and on one only.
    for b in BRANCHES:
        x = SUFFIX[b]
        data[f"NGMIX_FLUX_{x}"][:3] = np.nan
        data[f"NGMIX_T_PSF_RECONV_{x}"][3:5] = 0
        data[f"NGMIX_T_{x}"][5:7] = np.nan
    data["NGMIX_FLUX_1P"][7:9] = np.inf
    data["NGMIX_T_2M"][9:11] = np.nan
    data["TILE_ID"] = [f"t{t:02d}" for t in tile]
    data["RA"] = rng.uniform(0, 10, n)
    data["Dec"] = rng.uniform(0, 10, n)
    return data


def relative(new, old):
    """Largest absolute difference relative to the largest reference value."""
    new, old = np.asarray(new, float), np.asarray(old, float)
    return np.max(np.abs(new - old)) / np.max(np.abs(old))


# Behaviour of the core, from its definitions


def hand_case():
    """Four objects, a two-cell table, every branch in its own cells."""
    e = np.array([[0.2, -0.1, 0.4, -0.2], [0.1, 0.3, -0.2, 0.2]])
    matrix = np.array([[0.8, 0.1], [-0.04, 0.9]])
    g = {}
    for b in BRANCHES:
        g[b] = e + (matrix @ np.array(SHIFT[b]))[:, None]
    snr = dict(
        ns=[20, 20, 100, 100],
        p1=[100, 20, 100, 20],
        m1=[20, 100, 20, 100],
        p2=[100, 100, 20, 100],
        m2=[20, 20, 100, 20],
    )
    size = {b: np.ones(4) for b in BRANCHES}
    flags = {b: np.zeros(4) for b in BRANCHES}
    flags["m1"][3] = 1
    errors = {b: np.array([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.1, 0.3]]) for b in g}
    errors["p2"] = errors["p2"][:, ::-1]
    rows = rows_from(g, snr, size, flags, errors)
    edges = (np.array([10.0, 50.0, 500.0]), np.array([0.5, 3.0]))
    table = Table(*edges, np.array([[1.0], [4.0]]), np.zeros((2, 1), int), 0)
    cuts = Cuts(10.0, 500.0, 0.5, 3.0, False)
    return rows, g, snr, flags, errors, matrix, edges, table, cuts


@pytest.mark.parametrize("sigma_e", [None, 0.3])
def test_estimate_by_hand(sigma_e):
    rows, g, snr, flags, errors, matrix, edges, table, cuts = hand_case()
    result = estimate(accumulate(rows, cuts, edges, sigma_e=sigma_e), table)

    def mean(x, b):
        keep = flags[b] == 0
        w = np.where(np.array(snr[b]) < 50, 1.0, 4.0)
        if sigma_e is not None:
            w = w / (2 * sigma_e**2 + errors[b][0] ** 2 + errors[b][1] ** 2)
        return np.average(x[:, keep], axis=1, weights=w[keep])

    expected_selection = np.empty((2, 2))
    expected_joint = np.empty((2, 2))
    for j, (p, m) in enumerate(response.PAIRS):
        expected_selection[:, j] = (mean(g["ns"], p) - mean(g["ns"], m)) / 0.02
        expected_joint[:, j] = (mean(g[p], p) - mean(g[m], m)) / 0.02
    np.testing.assert_allclose(result["shear"], matrix, rtol=1e-12)
    np.testing.assert_allclose(result["selection"], expected_selection, rtol=1e-12)
    np.testing.assert_allclose(result["joint"], expected_joint, rtol=1e-12)
    np.testing.assert_allclose(result["total"], matrix + expected_selection)
    np.testing.assert_allclose(result["R"], expected_joint, rtol=1e-12)
    assert result["estimator"] == "joint"
    np.testing.assert_allclose(result["c_e"], mean(g["ns"], "ns"), rtol=1e-12)
    np.testing.assert_allclose(
        result["c_g"], np.linalg.solve(result["joint"], result["c_e"])
    )
    split = estimate(
        accumulate(rows, cuts, edges, sigma_e=sigma_e), table, estimator="total"
    )
    np.testing.assert_allclose(split["R"], split["total"], rtol=1e-12)
    assert split["estimator"] == "total"
    np.testing.assert_allclose(
        split["c_g"], np.linalg.solve(split["total"], split["c_e"])
    )
    assert result["counts"] == dict(ns=4, p1=4, m1=3, p2=4, m2=4)
    # Pure cell migration moves every element of the selection response.
    assert np.all(np.abs(expected_selection) > 1)


def test_iv_calibration_weights_each_branch_with_its_own_errors():
    """IV weights through ``calibrate_catalogue`` take each metacal branch's own
    shape errors; DES weights run on rows with no-shear errors only, and IV
    on them names the missing columns."""
    rows, g, snr, flags, errors, matrix, _, _, cuts = hand_case()
    metacal = dict(
        weight_scheme="iv",
        gal_snr_min=cuts.snr_min,
        gal_snr_max=cuts.snr_max,
        gal_rel_size_min=cuts.size_min,
        gal_rel_size_max=cuts.size_max,
        gal_size_corr_ell=cuts.size_corr_ell,
        sigma_eps_prior=0.3,
        des_num_bins=2,
    )
    result = response.calibrate_catalogue(rows, metacal)["result"]

    def mean(b):
        u = 1 / (2 * 0.3**2 + errors[b][0] ** 2 + errors[b][1] ** 2)
        keep = flags[b] == 0
        return np.average(g["ns"][:, keep], axis=1, weights=u[keep])

    expected = np.array([(mean(p) - mean(m)) / 0.02 for p, m in response.PAIRS]).T
    np.testing.assert_allclose(result["selection"], expected, rtol=1e-12)

    sheared = {f"NGMIX_G{i}_ERR_{SUFFIX[b]}" for b in BRANCHES[1:] for i in (1, 2)}
    no_shear_only = {k: v for k, v in rows.items() if k not in sheared}
    response.calibrate_catalogue(
        no_shear_only, dict(metacal, weight_scheme="des", des_min_count=1)
    )
    with pytest.raises(ValueError, match="NGMIX_G1_ERR_1P"):
        response.calibrate_catalogue(no_shear_only, metacal)


def test_unit_table_and_weights():
    rows, g, snr, flags, errors, matrix, edges, table, cuts = hand_case()
    unit = estimate(accumulate(rows, cuts, edges), unit_table(edges))
    np.testing.assert_allclose(unit["c_e"], g["ns"].mean(axis=1))
    sums = accumulate(rows, cuts, edges, sigma_e=0.3)
    result = estimate(sums, table)
    columns = response.branch_columns(rows, "p2")
    w = response.weights(table, columns, sigma_e=0.3)
    assert w.sum() == pytest.approx(result["weight_sums"]["p2"], rel=1e-14)
    np.testing.assert_allclose(
        table.evaluate([5.0, 50.0, 50.1, 1e4, np.nan], [1, 1, 1, 9, 1]),
        [1, 1, 4, 4, 0],
    )
    # Calibrated no-shear shapes have zero weighted mean.
    ns = response.branch_columns(rows, "ns")
    shapes = response.calibrate(np.array([ns["g1"], ns["g2"]]), result)
    np.testing.assert_allclose(
        np.average(shapes, axis=1, weights=response.weights(table, ns, 0.3)),
        0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        response.calibrate(np.array([ns["g1"], ns["g2"]]), result, additive=False)
        - shapes,
        np.repeat(result["c_g"][:, None], 4, axis=1),
    )


def test_sums_add_over_chunks_and_groups():
    data = synthetic(3000)
    edges = response.table_edges(CUTS)
    pre = np.random.default_rng(3).random(len(data)) < 0.9
    labels = np.unique(data["TILE_ID"])
    whole = accumulate(data, CUTS, edges, preselection=pre, groups=data["TILE_ID"])
    cuts = [0, 7, 1000, 1001, 2500, len(data)]
    chunks = sum(
        accumulate(
            data[a:b],
            CUTS,
            edges,
            preselection=pre[a:b],
            groups=data["TILE_ID"][a:b],
            labels=labels,
        )
        for a, b in zip(cuts[:-1], cuts[1:], strict=True)
    )
    ungrouped = accumulate(data, CUTS, edges, preselection=pre)
    assert ungrouped.labels is None
    for key, value in whole.arrays.items():
        assert value.shape[-2] == len(labels)
        np.testing.assert_allclose(chunks.arrays[key], value, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(
            whole.total().arrays[key], ungrouped.arrays[key], rtol=1e-12, atol=1e-15
        )
    np.testing.assert_array_equal(chunks.arrays["count"], whole.arrays["count"])
    # Chunks over only the groups they hold, gathered into every group.
    gathered = response.Sums.gather(
        (
            accumulate(
                data[a:b],
                CUTS,
                edges,
                preselection=pre[a:b],
                groups=data["TILE_ID"][a:b],
            )
            for a, b in zip(cuts[:-1], cuts[1:], strict=True)
        ),
        np.append(labels, "t99"),
    )
    np.testing.assert_array_equal(gathered.labels[:-1], labels)
    for key, value in whole.arrays.items():
        np.testing.assert_allclose(
            gathered.arrays[key][..., :-1, :], value, rtol=1e-12, atol=1e-15
        )
        assert not gathered.arrays[key][..., -1, :].any()
    with pytest.raises(ValueError, match="labels lacks"):
        response.Sums.gather([whole], labels[1:])
    # Rows with nonfinite coordinates on a branch are left out of it alone.
    counts = estimate(ungrouped, unit_table(edges))["counts"]
    assert counts["p1"] < counts["ns"]
    with pytest.raises(ValueError, match="labels lacks"):
        accumulate(data, CUTS, edges, groups=data["TILE_ID"], labels=labels[1:])


def sparse_moments():
    count = np.array([[40, 0], [2, 0]])
    rsum = 0.8 * count.astype(float)
    esum = np.array([[40 * 0.04, 0], [2 * 1e-6, 0]])
    return count, rsum, esum


def test_pool_sparse_cell_takes_its_window_moments():
    count, rsum, esum = sparse_moments()
    raw = response.pool(count, rsum, esum, 0)
    pooled = response.pool(count, rsum, esum, 3)
    assert raw[1, 0] == pytest.approx(0.8**2 / 1e-6)
    expected = (0.8 * 42) ** 2 / (42 * (40 * 0.04 + 2e-6))
    np.testing.assert_allclose(pooled[[1, 0, 1], [0, 1, 1]], expected, rtol=1e-14)
    assert pooled[0, 0] == raw[0, 0]
    # Above the total, every cell takes the whole table's moments.
    np.testing.assert_allclose(response.pool(count, rsum, esum, 100), expected)


def test_pool_window_is_clipped_square():
    count = np.array([[1, 1, 50], [1, 1, 50], [50, 50, 50]])
    rsum = np.arange(9.0).reshape(3, 3) + count
    esum = 0.1 * count + 0.01 * np.arange(9).reshape(3, 3)
    pooled = response.pool(count, rsum, esum, 3)
    corner = np.s_[:2, :2]
    assert pooled[0, 0] == pytest.approx(
        rsum[corner].sum() ** 2 / (count[corner].sum() * esum[corner].sum())
    )
    middle = np.s_[0:3, 0:3]
    assert pooled[1, 1] == pytest.approx(
        rsum[middle].sum() ** 2 / (count[middle].sum() * esum[middle].sum())
    )
    assert pooled[2, 2] == rsum[2, 2] ** 2 / (count[2, 2] * esum[2, 2])


def test_table_fit_and_product_roundtrip(tmp_path):
    data = synthetic(2000)
    sums = accumulate(data, CUTS, response.table_edges(CUTS, 5))
    table = fit_table(sums, 3)
    assert table.count.sum() == estimate(sums, table)["counts"]["ns"]
    path = tmp_path / "table.fits"
    response.write_table(path, table)
    response.write_table(path, table)
    read = response.read_table(path)
    for a, b in zip(read, table, strict=True):
        np.testing.assert_array_equal(a, b)
    with fits.open(path, mode="update") as hdus:
        del hdus[0].header["WSIZDEF"]
    with pytest.raises(ValueError, match="coordinates"):
        response.read_table(path)


@pytest.mark.parametrize("rule", ["fixed", "refit", "iv"])
def test_jackknife_is_brute_force_deletion(rule):
    data = synthetic(3000)
    edges = response.table_edges(CUTS, 8)
    sigma_e = SIGMA_E if rule == "iv" else None
    sums = accumulate(data, CUTS, edges, groups=data["TILE_ID"], sigma_e=sigma_e)
    table = dict(fixed=fit_table(sums, 3), refit=refit(10), iv=unit_table(edges))[rule]
    labels, deleted, cov = jackknife(sums, table)
    vectors = []
    for k, label in enumerate(labels):
        kept = accumulate(
            data, CUTS, edges, preselection=data["TILE_ID"] != label, sigma_e=sigma_e
        )
        brute = estimate(kept, table)
        for key in ESTIMATES:
            np.testing.assert_allclose(deleted[key][k], brute[key], rtol=1e-10)
        vectors.append(np.concatenate([np.ravel(brute[key]) for key in ESTIMATES]))
    vectors = np.array(vectors)
    delta = vectors - vectors.mean(axis=0)
    expected = (len(labels) - 1) / len(labels) * delta.T @ delta
    np.testing.assert_allclose(cov, expected, rtol=1e-8, atol=1e-20)
    assert cov.shape == (20, 20)


@pytest.mark.parametrize("occupancy", [3, 4, 8])
def test_self_fitted_table_bias_is_inverse_cell_occupancy(occupancy):
    """A table fitted on the measured shapes suppresses their shear: m = -1/N.

    Every Rademacher sample of ``occupancy`` signs is one cell; each appears
    twice, so cells carry independent training signs. A table fitted on other
    shapes leaves the shear intact.
    """
    signs = np.array(list(product((-1.0, 1.0), repeat=occupancy)))
    e1 = (np.repeat(signs, 2, axis=0) * 0.25).ravel()
    independent = np.repeat(np.tile([-0.25, 0.25], len(signs)), occupancy)
    cells = len(e1) // occupancy
    snr = np.repeat(np.arange(cells) + 0.5, occupancy)
    edges = (np.arange(cells + 1.0), np.array([0.0, 2.0]))
    cuts = Cuts(0.0, cells + 1.0, 0.0, 2.0, False)
    shear = 1e-5

    def sums(x, sheared):
        e = np.array([x + sheared, np.full_like(x, 0.25)])
        g = {b: e + np.array(SHIFT[b])[:, None] for b in BRANCHES}
        rows = rows_from(g, {b: snr for b in g}, {b: np.ones(len(x)) for b in g})
        return accumulate(rows, cuts, edges)

    pairs = {0: (sums(e1, shear), sums(e1, -shear))}
    self_fitted = shear_bias(pairs, shear, refit(3))["m1"]
    independent_table = fit_table(sums(independent, 0), 3)
    other = shear_bias(pairs, shear, independent_table)["m1"]
    assert self_fitted == pytest.approx(-1 / occupancy, abs=3e-9)
    assert other == pytest.approx(0, abs=3e-9)


def simulations(sigma_e, n=200_000, g=0.02, tiles=16):
    """+-g simulations of shared galaxies and noise, grouped by shared tiles."""
    edges = response.table_edges(CUTS)
    labels = np.array([f"t{t:02d}" for t in range(tiles)])
    pairs = {}
    for j in range(2):
        sims = []
        for sign in (1, -1):
            shear = np.zeros(2)
            shear[j] = sign * g
            data = synthetic(n, shear, seed=7 + j, tiles=tiles)
            sims.append(
                accumulate(
                    data,
                    CUTS,
                    edges,
                    groups=data["TILE_ID"],
                    labels=labels,
                    sigma_e=sigma_e,
                )
            )
        pairs[j] = tuple(sims)
    return pairs, edges


@pytest.mark.slow
@pytest.mark.parametrize("sigma_e", [None, SIGMA_E])
def test_known_shear_is_recovered(sigma_e):
    """With a table independent of the simulations, m is consistent with zero.

    Shear moves S/N and size, so the cuts and the weights respond: calibrating
    with the shear response alone leaves a significant m, the total response
    removes it.
    """
    pairs, edges = simulations(sigma_e)
    if sigma_e is None:
        table = fit_table(accumulate(synthetic(200_000, seed=100), CUTS, edges), 3)
    else:
        table = unit_table(edges)
    for calibration, consistent in (("joint", True), ("total", True), ("shear", False)):
        m = shear_bias(pairs, 0.02, table, calibration)
        _, _, cov = shear_bias_jackknife(pairs, 0.02, table, calibration)
        error = dict(zip(m, np.sqrt(np.diag(cov)), strict=True))
        for key in ("m1", "m2", "c1", "c2"):
            pull = abs(m[key] / error[key])
            assert (pull < 3) if consistent or key[0] == "c" else (pull > 5), (
                calibration,
                key,
                m[key],
                error[key],
            )


def test_response_across_the_shear_leaves_large_shear_out_of_m():
    """Exactly composed shears on isotropic galaxies: m = 0 across, not along."""
    g, turns = 0.05, np.exp(2j * np.pi * np.arange(16) / 16)
    e = (np.linspace(0, 0.7, 40)[:, None] * turns).ravel()

    def sheared(e, s):
        return (e + s) / (1 + np.conj(s) * e)

    def simulation(s):
        shapes = {b: sheared(sheared(e, s), complex(*SHIFT[b])) for b in BRANCHES}
        snr = {b: np.full(len(e), 30.0) for b in BRANCHES}
        size = {b: np.full(len(e), 2.5) for b in BRANCHES}  # every row passes
        rows = rows_from({b: (x.real, x.imag) for b, x in shapes.items()}, snr, size)
        return accumulate(rows, CUTS, edges)

    edges = (np.array([10.0, 500.0]), np.array([0.5, 3.0]))
    pairs = {j: (simulation(u * g), simulation(-u * g)) for j, u in enumerate((1, 1j))}
    across = shear_bias(pairs, g, unit_table(edges), across=True)
    along = shear_bias(pairs, g, unit_table(edges))
    for key in ("m1", "m2"):
        assert abs(across[key]) < 1e-5
        assert along[key] == pytest.approx(g**2, rel=0.05)


def test_sums_save_and_load(tmp_path):
    data = synthetic(500)
    edges = response.table_edges(CUTS, 4)
    for sums in (
        accumulate(data, CUTS, edges, groups=data["TILE_ID"]),
        accumulate(data, CUTS, edges, sigma_e=SIGMA_E),
    ):
        sums.save(tmp_path / "sums.npz")
        loaded = response.Sums.load(tmp_path / "sums.npz")
        assert loaded.step == sums.step and loaded.sigma_e == sums.sigma_e
        np.testing.assert_array_equal(
            loaded.labels if sums.labels is not None else [],
            sums.labels if sums.labels is not None else [],
        )
        for key, value in sums.arrays.items():
            np.testing.assert_array_equal(loaded.arrays[key], value)
        loaded + sums  # same groups, cells, step and weights


def metacal_block(**overrides):
    block = dict(
        weight_scheme="des",
        gal_snr_min=CUTS.snr_min,
        gal_snr_max=CUTS.snr_max,
        gal_rel_size_min=CUTS.size_min,
        gal_rel_size_max=CUTS.size_max,
        gal_size_corr_ell=CUTS.size_corr_ell,
        sigma_eps_prior=SIGMA_E,
        des_num_bins=8,
        des_min_count=3,
    )
    return {**block, **overrides}


@pytest.mark.parametrize("scheme", ["des", "iv", "external"])
def test_calibrate_catalogue(tmp_path, scheme):
    """Per-object weights and shapes are those the response was measured with."""
    data = synthetic(3000)
    pre = np.random.default_rng(4).random(len(data)) < 0.9
    edges = response.table_edges(CUTS, 8)
    if scheme == "external":
        table = fit_table(accumulate(synthetic(3000, seed=9), CUTS, edges), 3)
        response.write_table(tmp_path / "table.fits", table)
        metacal = metacal_block(weight_table=str(tmp_path / "table.fits"))
    else:
        metacal = metacal_block(weight_scheme=scheme)
    cal = response.calibrate_catalogue(
        data, metacal, preselection=pre, groups=data["TILE_ID"]
    )
    result = cal["result"]
    assert pre[cal["index"]].all()
    assert len(cal["index"]) == result["counts"]["ns"]
    assert cal["w"].sum() == pytest.approx(result["weight_sums"]["ns"], rel=1e-12)
    np.testing.assert_allclose(
        np.average(cal["g"], axis=1, weights=cal["w"]), result["c_e"], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.average(cal["e"], axis=1, weights=cal["w"]), 0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.average(cal["R_g"], axis=2, weights=cal["w"]), result["shear"], rtol=1e-12
    )
    labels, deleted, cov = cal["jackknife"]
    np.testing.assert_array_equal(labels, np.unique(data["TILE_ID"][pre]))
    if scheme == "external":
        np.testing.assert_array_equal(cal["table"].w, table.w)
    # A self-fitted table is refitted on every deletion.
    rule = refit(3) if scheme == "des" else cal["table"]
    np.testing.assert_allclose(cov, jackknife(cal["sums"], rule)[2])
    record = response.record(result, metacal["weight_scheme"], cov)
    assert record["weights"] == metacal["weight_scheme"]
    assert record["response_estimator"] == "joint"
    assert record["R"] == result["joint"].tolist()
    assert record["covariance_order"] == list(ESTIMATES)
    sim = response.calibrate_catalogue(
        data, dict(metacal, additive_correction=False), preselection=pre
    )
    np.testing.assert_allclose(
        np.average(sim["e"], axis=1, weights=sim["w"]), result["c_g"], rtol=1e-10
    )


def test_external_table_must_span_the_selection(tmp_path):
    """A table from a differently selected catalogue would give objects outside
    its range an edge cell's weight; calibrate_catalogue refuses it."""
    wider = Cuts(5.0, 500.0, 0.25, 10.0, CUTS.size_corr_ell)
    data = synthetic(2000, seed=9)
    table = fit_table(accumulate(data, wider, response.table_edges(wider, 8)), 3)
    response.write_table(tmp_path / "table.fits", table)
    metacal = metacal_block(weight_table=str(tmp_path / "table.fits"))
    with pytest.raises(ValueError, match="other cells"):
        response.calibrate_catalogue(data, metacal)
    with pytest.raises(ValueError, match="other cells"):
        response.calibrate_catalogue(data, dict(metacal, des_num_bins=10))


def test_calibrate_catalogue_needs_a_weight_scheme():
    metacal = metacal_block()
    del metacal["weight_scheme"]
    with pytest.raises(ValueError, match="weight_scheme"):
        response.calibrate_catalogue(synthetic(100), metacal)


def test_additive_bias_of_rows_is_the_estimate_of_sums():
    """``additive_bias`` on the selected no-shear rows and their weights gives
    the ``c_e`` and jackknife of ``estimate`` and ``jackknife`` on the sums."""
    data = synthetic(3000)
    cal = response.calibrate_catalogue(data, metacal_block(), groups=data["TILE_ID"])
    rows = response.additive_bias(cal["g"], cal["w"], data["TILE_ID"][cal["index"]])
    np.testing.assert_allclose(rows["c"], cal["result"]["c_e"], rtol=1e-12)
    # A refitted table moves the weights per deletion; with the table fixed the
    # deleted means are those of the rows. c_e is elements 16, 17 of 20.
    _, _, fixed_cov = jackknife(cal["sums"], cal["table"])
    c_e = slice(16, 18)
    np.testing.assert_allclose(rows["covariance"], fixed_cov[c_e, c_e], rtol=1e-10)
    np.testing.assert_allclose(
        rows["jackknife"], np.sqrt(np.diag(fixed_cov[c_e, c_e])), rtol=1e-10
    )
    w, e = cal["w"], cal["g"]
    expected = np.sqrt((w**2 * (e - rows["c"][:, None]) ** 2).sum(1)) / w.sum()
    np.testing.assert_allclose(rows["shape_noise"], expected)
    # Unit weights: sigma_e / sqrt(n).
    flat = response.additive_bias(e, np.ones(len(w)))
    np.testing.assert_allclose(flat["shape_noise"], e.std(axis=1) / np.sqrt(len(w)))
    # Zero-weight groups do not dilute the jackknife error.
    tiles = data["TILE_ID"][cal["index"]]
    padded = response.additive_bias(
        np.concatenate([e, np.zeros((2, 3))], axis=1),
        np.concatenate([w, np.zeros(3)]),
        groups=np.concatenate([tiles, np.full(3, "empty")]),
    )
    np.testing.assert_allclose(padded["jackknife"], rows["jackknife"], rtol=1e-12)


def test_table_value_from_rows():
    """W = (sum r)^2 / (n sum |e|^2/2) with r = (R_g11 + R_g22) / 2, from rows."""
    e = np.array([[0.3, -0.1, 0.2], [0.1, 0.2, -0.4]])
    r11, r22 = np.array([0.8, 0.6, 0.7]), np.array([0.4, 0.5, 0.6])
    r12, r21 = np.array([0.05, -0.02, 0.0]), np.array([0.01, 0.03, -0.04])
    columns = {
        ("p1", 0): r11, ("p1", 1): r21, ("p2", 0): r12, ("p2", 1): r22,
    }  # fmt: skip
    g = {"ns": e}
    for p, m in response.PAIRS:
        shift = STEP * np.array([columns[(p, 0)], columns[(p, 1)]])
        g[p], g[m] = e + shift, e - shift
    ones = {b: np.full(3, 20.0) for b in BRANCHES}
    rows = rows_from(g, ones, {b: np.ones(3) for b in BRANCHES})
    edges = (np.array([10.0, 500.0]), np.array([0.5, 3.0]))
    table = fit_table(accumulate(rows, Cuts(10, 500, 0.5, 3, False), edges), 0)
    r = (r11 + r22) / 2
    expected = r.sum() ** 2 / (3 * (0.5 * (e**2).sum()))
    assert table.w[0, 0] == pytest.approx(expected, rel=1e-12)
    assert table.count[0, 0] == 3


def test_table_edges_are_logarithmic_between_the_cuts():
    snr, size = response.table_edges(Cuts(10.0, 1000.0, 0.5, 8.0, False), 2)
    np.testing.assert_allclose(snr, [10, 100, 1000], rtol=1e-14)
    np.testing.assert_allclose(size, [0.5, 2, 8], rtol=1e-14)


def test_pooling_threshold():
    """A cell with exactly min_count objects keeps its own moments, and a window
    holding exactly min_count objects is enough; fewer pools further."""
    count = np.array([[3], [0], [0], [40]])
    rsum = np.array([[2.4], [0.0], [0.0], [30.0]])
    esum = np.array([[0.3], [0.0], [0.0], [5.0]])
    pooled = response.pool(count, rsum, esum, 3)
    own = 2.4**2 / (3 * 0.3)
    # Cell 0 holds 3; cell 1's radius-1 window (cells 0-2) holds exactly 3.
    np.testing.assert_allclose(pooled[:2, 0], own, rtol=1e-14)
    # Cell 2's radius-1 window (cells 1-3) holds 40.
    assert pooled[2, 0] == pytest.approx(30.0**2 / (40 * 5.0))
    assert pooled[3, 0] == pytest.approx(30.0**2 / (40 * 5.0))


def test_calibrate_catalogue_default_min_count_is_three():
    """The release's metacal block sets no des_min_count; the default pools
    below three training objects."""
    data = synthetic(1500)
    metacal = metacal_block(des_num_bins=20)
    del metacal["des_min_count"]
    cal = response.calibrate_catalogue(data, metacal)
    assert cal["table"].min_count == 3
    np.testing.assert_array_equal(cal["table"].w, fit_table(cal["sums"], 3).w)
    assert not np.array_equal(cal["table"].w, fit_table(cal["sums"], 0).w)


def test_nonfinite_shape_in_the_selection_is_loud():
    """A nonfinite shape the estimator reads raises, not NaN: for the split
    response on any branch of a selected row, for the joint one on the branch
    that selects it."""
    data = synthetic(2000)
    cuts = CUTS._replace(size_corr_ell=False)
    edges = response.table_edges(cuts, 8)
    table = fit_table(accumulate(data, cuts, edges), 3)
    selected = [
        response.select(response.branch_columns(data, b), cuts) for b in ("ns", "p1")
    ]
    data["NGMIX_G2_1P"][np.flatnonzero(selected[0] & selected[1])[0]] = np.nan
    for estimator in response.RESPONSE_ESTIMATORS:
        with pytest.raises(ValueError, match="not finite"):
            estimate(accumulate(data, cuts, edges), table, estimator=estimator)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("sigma_e", [None, SIGMA_E])
def test_rjoint_algebraic_recovery_with_cross_type_coupling(seed, sigma_e):
    """Randomized cross-type coupling: R_joint equals the exact same-type
    finite-difference derivative and calibrates shapes consistently;
    estimator='total' recovers split R_shear + R_selection."""
    rng = np.random.default_rng(seed)
    n = 1500
    e_int = rng.normal(0, 0.22, (2, n))
    R_obj = np.array(
        [
            [rng.uniform(0.6, 0.95, n), rng.normal(0, 0.04, n)],
            [rng.normal(0, 0.04, n), rng.uniform(0.6, 0.95, n)],
        ]
    )
    snr0 = np.exp(rng.normal(np.log(25), 0.7, n))
    size0 = np.exp(rng.normal(np.log(1.2), 0.4, n))
    shared = rng.normal(0, 1, (2, n))
    g, snr, size, flags, errors = {}, {}, {}, {}, {}
    for b in BRANCHES:
        s = np.array(SHIFT[b])
        # Partially decorrelated branch noise coupled to branch SNR and size.
        indep = rng.normal(0, 1, (2, n))
        eta = (0.5 * shared + np.sqrt(0.75) * indep) * (2.5 / snr0)
        g[b] = e_int + np.einsum("ijn,j->in", R_obj, s) + eta
        # Selection correlates with the branch's own shape + noise.
        snr[b] = snr0 * (1 + 2.0 * (g[b][0] * s[0] + g[b][1] * s[1]) + 0.15 * eta[0])
        size[b] = size0 * (1 + 1.5 * (g[b][0] * s[0] + g[b][1] * s[1]) + 0.15 * eta[1])
        flags[b] = (rng.random(n) < 0.02).astype(float)
        errors[b] = np.full((2, n), 1.5 / np.maximum(snr[b], 1.0))

    rows = rows_from(g, snr, size, flags, errors)
    edges = response.table_edges(CUTS, 5)
    sums = accumulate(rows, CUTS, edges, sigma_e=sigma_e)
    table = fit_table(sums, 3) if sigma_e is None else unit_table(edges)
    res_joint = estimate(sums, table)
    res_total = estimate(sums, table, estimator="total")

    def branch_mean(b):
        cols = response.branch_columns(rows, b)
        keep = response.select(cols, CUTS)
        w = response.weights(table, cols, sigma_e)[keep]
        return np.average(g[b][:, keep], axis=1, weights=w)

    expected_joint = np.column_stack(
        [(branch_mean(p) - branch_mean(m)) / (2 * STEP) for p, m in response.PAIRS]
    )
    np.testing.assert_allclose(res_joint["R"], expected_joint, rtol=1e-12)
    np.testing.assert_allclose(res_joint["joint"], expected_joint, rtol=1e-12)
    assert res_joint["estimator"] == "joint"
    assert res_total["estimator"] == "total"
    np.testing.assert_allclose(res_total["R"], res_total["total"], rtol=1e-12)
    # Cross-type noise coupling separates R_joint from split R_shear + R_selection.
    assert np.max(np.abs(res_joint["R"] - res_total["R"])) > 1e-3

    # Calibration and record consistency for both estimators.
    ns_cols = response.branch_columns(rows, "ns")
    keep_ns = response.select(ns_cols, CUTS)
    g_ns = np.array([ns_cols["g1"][keep_ns], ns_cols["g2"][keep_ns]])
    w_ns = response.weights(table, ns_cols, sigma_e)[keep_ns]
    for est_name, res in (("joint", res_joint), ("total", res_total)):
        e_cal = response.calibrate(g_ns, res)
        np.testing.assert_allclose(
            np.average(e_cal, axis=1, weights=w_ns), 0, atol=1e-14
        )
        np.testing.assert_allclose(
            res["R"] @ e_cal + res["c_e"][:, None], g_ns, rtol=1e-12, atol=1e-14
        )
        rec = response.record(res, "des" if sigma_e is None else "iv")
        assert rec["response_estimator"] == est_name
        assert rec["R"] == res["R"].tolist()

    with pytest.raises(ValueError, match="response estimator"):
        estimate(sums, table, estimator="invalid")


def test_rjoint_unbiased_under_fusionfilter_noise_decorrelation():
    """With partially decorrelated per-branch noise (FusionFilter) coupled to
    selection (size_corr_ell=True), R_joint recovers m = 0 while split
    R_shear + R_selection suffers a statistically significant bias."""
    n_half = 25_000
    g_in = 0.02
    rho = 0.25  # partial cross-branch noise correlation (FusionFilter regime)
    tiles = 10
    edges = response.table_edges(CUTS, 6)
    labels = np.array([f"t{t:02d}" for t in range(tiles)])

    def make_sim(shear, seed):
        rng = np.random.default_rng(seed)
        # Paired +/- intrinsic shapes and noise cancel shape noise cleanly.
        e0 = rng.normal(0, 0.22, (2, n_half))
        e_int = np.concatenate([e0, -e0], axis=1)
        snr0 = np.tile(np.exp(rng.normal(np.log(20), 0.55, n_half)), 2)
        size0 = np.tile(np.exp(rng.normal(np.log(0.95), 0.45, n_half)), 2)
        tile = np.tile(rng.integers(0, tiles, n_half), 2)
        R_true = 0.85
        shared0 = rng.normal(0, 1, (2, n_half))
        shared = np.concatenate([shared0, -shared0], axis=1)
        g_b, snr_b, size_b = {}, {}, {}
        for b in BRANCHES:
            ind0 = rng.normal(0, 1, (2, n_half))
            ind = np.concatenate([ind0, -ind0], axis=1)
            eta = (np.sqrt(rho) * shared + np.sqrt(1 - rho) * ind) * (5.0 / snr0)
            s = np.add(shear, SHIFT[b])
            e = e_int + R_true * s[:, None] + eta
            # Clip |e| < 0.98 so size_corr_ell = size * (1-|e|^2)/(1+|e|^2) stays valid
            e = e / np.maximum(1.0, np.hypot(*e) / 0.98)
            g_b[b] = e
            snr_b[b] = snr0
            size_b[b] = size0
        rows = rows_from(
            g_b, snr_b, size_b, extra={"TILE_ID": np.array([f"t{t:02d}" for t in tile])}
        )
        return accumulate(rows, CUTS, edges, groups=rows["TILE_ID"], labels=labels)

    pairs = {}
    for j in range(2):
        gp, gm = np.zeros(2), np.zeros(2)
        gp[j], gm[j] = g_in, -g_in
        pairs[j] = (make_sim(gp, 100 + j), make_sim(gm, 100 + j))

    table = unit_table(edges)
    m_joint = shear_bias(pairs, g_in, table)  # default is "joint"
    _, _, cov_joint = shear_bias_jackknife(pairs, g_in, table)
    m_total = shear_bias(pairs, g_in, table, response="total")
    _, _, cov_total = shear_bias_jackknife(pairs, g_in, table, response="total")

    err_joint = dict(zip(m_joint, np.sqrt(np.diag(cov_joint)), strict=True))
    err_total = dict(zip(m_total, np.sqrt(np.diag(cov_total)), strict=True))
    for k in ("m1", "m2"):
        assert abs(m_joint[k] / err_joint[k]) < 3.0, (k, m_joint[k], err_joint[k])
        assert abs(m_total[k] / err_total[k]) > 6.0, (k, m_total[k], err_total[k])


@pytest.mark.parametrize("seed", [10, 11, 12])
@pytest.mark.parametrize("sigma_e", [None, SIGMA_E])
def test_rjoint_equals_split_when_selection_decouples(seed, sigma_e):
    """Exact algebraic invariant: R_joint == R_shear + R_selection when
    (1) selection and weights are identical across branches (for arbitrary
    nonlinear/noisy shapes), or (2) selection and weights respond strongly
    to shear while R_g is constant and branch noise is shared (delta_j = 0)."""
    rng = np.random.default_rng(seed)
    n = 1200
    edges = response.table_edges(CUTS, 5)
    cuts_plain = Cuts(CUTS.snr_min, CUTS.snr_max, CUTS.size_min, CUTS.size_max, False)

    # Case 1: identical selection & weights across branches, arbitrary nonlinear shapes.
    snr_fixed = np.exp(rng.normal(np.log(35), 0.7, n))
    size_fixed = np.exp(rng.normal(np.log(1.3), 0.4, n))
    err_fixed = np.full((2, n), 1.5 / snr_fixed)
    flags_fixed = (rng.random(n) < 0.03).astype(float)
    g_arb = {b: rng.normal(0, 0.3, (2, n)) for b in BRANCHES}
    rows_decoupled = rows_from(
        g_arb,
        {b: snr_fixed for b in BRANCHES},
        {b: size_fixed for b in BRANCHES},
        {b: flags_fixed for b in BRANCHES},
        {b: err_fixed for b in BRANCHES},
    )
    sums1 = accumulate(rows_decoupled, cuts_plain, edges, sigma_e=sigma_e)
    tab1 = fit_table(sums1, 3) if sigma_e is None else unit_table(edges)
    res1 = estimate(sums1, tab1)
    np.testing.assert_allclose(res1["selection"], 0, atol=1e-13)
    np.testing.assert_allclose(res1["joint"], res1["total"], rtol=1e-12, atol=1e-13)

    # Case 2: strong shear-dependent selection/weights, constant linear R_g & shared noise.
    e_int = rng.normal(0, 0.25, (2, n))
    R_const = np.array([[0.82, 0.03], [-0.02, 0.78]])
    g_lin, snr_s, size_s, err_s = {}, {}, {}, {}
    for b in BRANCHES:
        s = np.array(SHIFT[b])
        g_lin[b] = e_int + (R_const @ s)[:, None]
        gain = 1 + 12.0 * (e_int[0] * s[0] + e_int[1] * s[1])
        snr_s[b] = snr_fixed * gain
        size_s[b] = size_fixed * gain
        err_s[b] = np.full((2, n), 1.5 / np.maximum(snr_s[b], 1.0))
    rows_lin = rows_from(
        g_lin, snr_s, size_s, {b: flags_fixed for b in BRANCHES}, err_s
    )
    sums2 = accumulate(rows_lin, cuts_plain, edges, sigma_e=sigma_e)
    tab2 = fit_table(sums2, 3) if sigma_e is None else unit_table(edges)
    res2 = estimate(sums2, tab2)
    assert np.min(np.abs(np.diag(res2["selection"]))) > 1e-2
    np.testing.assert_allclose(res2["joint"], res2["total"], rtol=1e-12, atol=1e-12)


def test_des_weights_refit_convergence_and_roundtrip(tmp_path):
    """response.refit converges to analytic R^2 / (sigma_int^2 + sigma_meas^2),
    adapts cleanly to lower noise schemes (FusionFilter), round-trips through
    des_weights.fits and HATS dicts, and matches brute-force jackknife with R_joint."""
    cuts_plain = Cuts(10.0, 500.0, 0.5, 3.0, False)
    edges = response.table_edges(cuts_plain, 3)
    R_cell = np.array([[0.55, 0.60, 0.65], [0.75, 0.80, 0.85], [0.88, 0.92, 0.95]])
    sig_int = 0.25

    def make_sums(n, sig_meas_scale, seed, tiles=None):
        rng = np.random.default_rng(seed)
        ix = rng.integers(0, 3, n)
        iy = rng.integers(0, 3, n)
        snr_c = np.sqrt(edges[0][ix] * edges[0][ix + 1])
        size_c = np.sqrt(edges[1][iy] * edges[1][iy + 1])
        r = R_cell[ix, iy]
        sig_m = sig_meas_scale / (ix + 1.0)
        e_ns = rng.normal(0, np.sqrt(sig_int**2 + sig_m**2), (2, n))
        g = {b: e_ns + r * np.array(SHIFT[b])[:, None] for b in BRANCHES}
        rows = rows_from(g, {b: snr_c for b in BRANCHES}, {b: size_c for b in BRANCHES})
        groups = rng.integers(0, tiles, n) if tiles is not None else None
        return accumulate(rows, cuts_plain, edges, groups=groups)

    sig_fix, sig_fus = 0.30, 0.12
    # Analytic expected weight per cell: R^2 / (sig_int^2 + sig_meas^2)
    ix_grid = np.arange(3)[:, None]
    w_true_fix = R_cell**2 / (sig_int**2 + (sig_fix / (ix_grid + 1.0)) ** 2)
    w_true_fus = R_cell**2 / (sig_int**2 + (sig_fus / (ix_grid + 1.0)) ** 2)

    sums_small = make_sums(18_000, sig_fix, seed=21)
    sums_large = make_sums(180_000, sig_fix, seed=22)
    t_small = refit(3)(sums_small)
    t_large = refit(3)(sums_large)
    np.testing.assert_array_equal(t_large.w, fit_table(sums_large, 3).w)
    err_small = np.max(np.abs(t_small.w - w_true_fix) / w_true_fix)
    err_large = np.max(np.abs(t_large.w - w_true_fix) / w_true_fix)
    assert err_large < 0.03 and err_large < err_small

    # Lower measurement noise (FusionFilter) strictly raises refitted cell weights.
    sums_fus = make_sums(120_000, sig_fus, seed=23)
    t_fus = refit(3)(sums_fus)
    assert np.all(t_fus.w > t_large.w)
    np.testing.assert_allclose(t_fus.w, w_true_fus, rtol=0.03)

    # Round-trip through des_weights.fits and header dict.
    fits_path = tmp_path / "des_weights.fits"
    response.write_table(fits_path, t_fus)
    loaded = response.read_table(fits_path)
    from_dict = response.table_from_dict(response.table_to_dict(t_fus))
    for tab in (loaded, from_dict):
        for a, b in zip(tab, t_fus, strict=True):
            np.testing.assert_array_equal(a, b)

    # Jackknife with refit + R_joint matches brute-force leave-one-group-out refit.
    sums_jk = make_sums(6000, sig_fus, seed=24, tiles=6)
    labels, deleted, cov = jackknife(sums_jk, refit(3), estimator="joint")
    vecs = []
    for k, ret in enumerate(sums_jk.deletions()):
        brute = estimate(ret, fit_table(ret, 3), estimator="joint")
        for key in ESTIMATES:
            np.testing.assert_allclose(deleted[key][k], brute[key], rtol=1e-11)
        vecs.append(np.concatenate([np.ravel(brute[key]) for key in ESTIMATES]))
    vecs = np.array(vecs)
    delta = vecs - vecs.mean(axis=0)
    np.testing.assert_allclose(
        cov, (len(labels) - 1) / len(labels) * delta.T @ delta, rtol=1e-10, atol=1e-20
    )


def test_joint_response_follows_no_object_across_branches():
    """Branches may hold different objects in one row (per-image detection).

    Reordering each branch's rows on their own within a tile, and leaving a
    branch without an object where it detected none, changes neither the joint
    response nor its jackknife; only the split response needs the match.
    """
    rows = synthetic(20_000, seed=11)
    rng = np.random.default_rng(3)
    for b in BRANCHES:  # rows this branch did not detect
        lost = rng.random(len(rows)) < 0.03
        rows[f"NGMIX_FLAGS_{SUFFIX[b]}"][lost] = 4096
        for k in ("G1", "G2", "FLUX", "T"):
            rows[f"NGMIX_{k}_{SUFFIX[b]}"][lost] = np.nan
    mixed = rows.copy()
    for tile in np.unique(rows["TILE_ID"]):
        here = np.flatnonzero(rows["TILE_ID"] == tile)
        for b in BRANCHES:
            order = rng.permutation(here)
            for name in rows.dtype.names:
                if name.endswith(f"_{SUFFIX[b]}"):
                    mixed[name][here] = rows[name][order]

    edges = response.table_edges(CUTS, 4)
    kept = np.isfinite(rows["NGMIX_G1_1P"]) & np.isfinite(rows["NGMIX_G1_1M"])
    kept &= np.isfinite(rows["NGMIX_G1_2P"]) & np.isfinite(rows["NGMIX_G1_2M"])
    table = fit_table(accumulate(rows[kept], CUTS, edges), 3)
    sums = [accumulate(r, CUTS, edges, groups=r["TILE_ID"]) for r in (rows, mixed)]
    matched, unmatched = (estimate(s, table) for s in sums)
    assert relative(unmatched["R"], matched["R"]) < 1e-10
    assert unmatched["counts"] == matched["counts"]
    np.testing.assert_allclose(unmatched["c_e"], matched["c_e"], atol=1e-12)
    joint = [jackknife(s, table)[1]["joint"] for s in sums]
    assert relative(*joint) < 1e-10
    assert not np.isfinite(unmatched["total"]).all()
    with pytest.raises(ValueError, match="joint response"):
        estimate(sums[1], table, estimator="total")


def test_across_response_leaves_the_simulations_shear_out_of_m():
    """Shapes that bend with shear, ``e -> e exp(-|e|^2 / 2 s^2)``: calibrated
    with the response along the shear m is ``-2 a g^2``, across it zero."""
    rng = np.random.default_rng(0)
    e0 = rng.normal(0, 0.05, (2, 100_000))
    # Every galaxy in four orientations, so that shape noise cancels.
    e0 = np.concatenate([e0, -e0, [-e0[1], e0[0]], [e0[1], -e0[0]]], axis=1)
    g_in, n = 0.025, e0.shape[1]
    edges = (np.array([0.0, 2.0]), np.array([0.0, 2.0]))
    cuts = Cuts(0.0, 2.0, 0.0, 2.0, False)

    def sums(shear):
        g = {b: e0 + np.array(SHIFT[b])[:, None] + shear[:, None] for b in BRANCHES}
        g = {b: x * np.exp(-(x**2).sum(0) / (2 * 0.1**2)) for b, x in g.items()}
        return accumulate(rows_from(g, *[{b: np.ones(n) for b in g}] * 2), cuts, edges)

    pairs = {j: tuple(sums(s * g_in * np.eye(2)[j]) for s in (1, -1)) for j in (0, 1)}
    table = unit_table(edges)
    along, across = (shear_bias(pairs, g_in, table, across=x) for x in (False, True))
    for key in ("m1", "m2"):
        assert along[key] > 0.03
        assert abs(across[key]) < 0.1 * along[key]


def test_gal_snr_min_band_splits_lower_and_upper_snr_cuts():
    """On a joint r+z fit, ``gal_snr_min_band`` selects the lower cut's S/N
    (``"r"`` by default, or ``"both"``), while the upper cut always reads r."""
    # Five galaxies on every branch:
    # 0: faint in both (r=5, rz=6)          -> dropped by both
    # 1: faint in r, passes joint (r=5, 9)  -> dropped by r, kept by both
    # 2: normal (r=20, rz=28)               -> kept by both
    # 3: bright in joint only (r=420, 620)  -> kept by both (upper cut reads r)
    # 4: bright in r too (r=520, rz=720)    -> dropped by both
    snr_r = np.array([5.0, 5.0, 20.0, 420.0, 520.0])
    snr_rz = np.array([6.0, 9.0, 28.0, 620.0, 720.0])
    n = len(snr_r)
    e = np.array([[0.1, -0.2, 0.05, 0.15, -0.1], [-0.05, 0.1, -0.15, 0.05, 0.2]])
    g = {b: e + 0.8 * np.array(SHIFT[b])[:, None] for b in BRANCHES}
    extra = {}
    for b in BRANCHES:
        s = SUFFIX[b]
        extra[f"NGMIX_SNR_{s}"] = snr_rz
        extra[f"NGMIX_SNR_R_{s}"] = snr_r
    rows = rows_from(
        g,
        {b: snr_rz for b in BRANCHES},
        {b: np.ones(n) for b in BRANCHES},
        extra=extra,
    )

    base = dict(
        weight_scheme="des",
        gal_snr="NGMIX_SNR",
        gal_snr_min=7.0,
        gal_snr_max=500.0,
        gal_rel_size_min=0.2,
        gal_rel_size_max=9.0,
        gal_size_corr_ell=False,
        des_num_bins=4,
        des_min_count=1,
    )
    cuts_default = Cuts.from_config(base)
    cuts_r = Cuts.from_config({**base, "gal_snr_min_band": "r"})
    cuts_both = Cuts.from_config({**base, "gal_snr_min_band": "both"})
    assert cuts_default == cuts_r and cuts_default.snr_min_band == "r"
    assert cuts_both.snr_min_band == "both"

    cols = response.branch_columns(rows, "ns", snr=cuts_default.snr)
    sel_default = response.select(cols, cuts_default)
    sel_r = response.select(cols, cuts_r)
    sel_both = response.select(cols, cuts_both)
    np.testing.assert_array_equal(sel_default, [False, False, True, True, False])
    np.testing.assert_array_equal(sel_r, sel_default)
    np.testing.assert_array_equal(sel_both, [False, True, True, True, False])

    # Default and explicit "r" calibrate identically to the last digit; "both"
    # keeps galaxy 1 (faint in r, passes joint) and galaxy 3 (r < 500, joint > 500).
    cal_default = response.calibrate_catalogue(rows, base)
    cal_r = response.calibrate_catalogue(rows, {**base, "gal_snr_min_band": "r"})
    cal_both = response.calibrate_catalogue(rows, {**base, "gal_snr_min_band": "both"})
    np.testing.assert_array_equal(cal_default["index"], cal_r["index"])
    np.testing.assert_array_equal(cal_default["result"]["R"], cal_r["result"]["R"])
    np.testing.assert_array_equal(cal_default["e"], cal_r["e"])
    np.testing.assert_array_equal(cal_both["index"], [1, 2, 3])
    assert np.all(np.isfinite(cal_both["w"]) & (cal_both["w"] > 0))

    # Without NGMIX_SNR_R (r-only catalogue), both settings select identically.
    r_only = {k: v for k, v in rows.items() if not k.startswith("NGMIX_SNR_R_")}
    cols_ro = response.branch_columns(r_only, "ns", snr=cuts_both.snr)
    np.testing.assert_array_equal(
        response.select(cols_ro, cuts_both), response.select(cols_ro, cuts_r)
    )

    with pytest.raises(ValueError, match="gal_snr_min_band"):
        Cuts.from_config({**base, "gal_snr_min_band": "z"})


def test_gal_snr_r_min_cuts_each_metacal_branch():
    """``gal_snr_r_min`` enforces ``NGMIX_SNR_R_<TYPE> >= value`` on each metacal
    branch independently while keeping joint S/N for ``gal_snr_min_band: both``."""
    # Six rows on noshear:
    # 0: r=-0.5, joint=15 (g-only asteroid) -> dropped
    # 1: r=1.99, joint=15                   -> dropped
    # 2: r=2.0,  joint=15 (boundary)        -> kept (>= 2)
    # 3: r=5.0,  joint=15                   -> kept
    # 4: r=NaN,  joint=15                   -> dropped
    # 5: r=2.5,  joint=6.5 (below snr_min)  -> dropped
    snr_r_ns = np.array([-0.5, 1.99, 2.0, 5.0, np.nan, 2.5])
    snr_joint = np.array([15.0, 15.0, 15.0, 15.0, 15.0, 6.5])
    n = len(snr_r_ns)
    e = np.array(
        [[0.2, -0.1, 0.05, 0.12, -0.05, 0.0], [-0.1, 0.15, -0.08, 0.04, 0.1, 0.0]]
    )
    g = {b: e + 0.8 * np.array(SHIFT[b])[:, None] for b in BRANCHES}
    extra = {}
    for b in BRANCHES:
        s = SUFFIX[b]
        extra[f"NGMIX_SNR_{s}"] = snr_joint.copy()
        r_b = snr_r_ns.copy()
        # Row 1 crosses the threshold on 1P only; row 2 drops below on 1M only.
        if b == "p1":
            r_b[1] = 2.1
        elif b == "m1":
            r_b[2] = 1.9
        extra[f"NGMIX_SNR_R_{s}"] = r_b
    rows = rows_from(
        g,
        {b: snr_joint for b in BRANCHES},
        {b: np.ones(n) for b in BRANCHES},
        extra=extra,
    )

    metacal = dict(
        weight_scheme="des",
        gal_snr="NGMIX_SNR",
        gal_snr_min_band="both",
        gal_snr_min=7.0,
        gal_snr_r_min=2.0,
        gal_snr_max=500.0,
        gal_rel_size_min=0.2,
        gal_rel_size_max=9.0,
        gal_size_corr_ell=False,
        des_num_bins=4,
        des_min_count=1,
    )
    cuts = Cuts.from_config(metacal)
    assert cuts.snr_r_min == 2.0
    assert (
        Cuts.from_config(
            {k: v for k, v in metacal.items() if k != "gal_snr_r_min"}
        ).snr_r_min
        is None
    )

    for branch, expected in [
        ("ns", [False, False, True, True, False, False]),
        ("p1", [False, True, True, True, False, False]),
        ("m1", [False, False, False, True, False, False]),
        ("p2", [False, False, True, True, False, False]),
        ("m2", [False, False, True, True, False, False]),
    ]:
        cols = response.branch_columns(rows, branch, snr=cuts.snr)
        np.testing.assert_array_equal(response.select(cols, cuts), expected)

    cal = response.calibrate_catalogue(rows, metacal)
    np.testing.assert_array_equal(cal["index"], [2, 3])
    assert cal["result"]["counts"] == dict(ns=2, p1=3, m1=1, p2=2, m2=2)

    # Without NGMIX_SNR_R (r-only catalogue), snr_r_min falls back to NGMIX_SNR.
    r_only = {k: v for k, v in rows.items() if not k.startswith("NGMIX_SNR_R_")}
    cols_ro = response.branch_columns(r_only, "ns", snr=cuts.snr)
    np.testing.assert_array_equal(
        response.select(cols_ro, cuts), [True, True, True, True, True, False]
    )

    # Shipped per-image config sets gal_snr_r_min: 2.
    import yaml

    shipped = yaml.safe_load(
        (response.ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )["metacal"]
    assert Cuts.from_config(shipped).snr_r_min == 2


def test_joint_psf_and_response_cell():
    """Joint-fit PSF area is the S/N^2-weighted inverse-area mean over fitted bands,
    equals NGMIX_T_PSF_RECONV exactly when r-only, and feeds branch_columns and 32 cells."""
    t_r = np.array([0.20, 0.20, 0.25, 0.25, 0.18, 0.0])
    # Rows: 0=r-only (g/z NaN), 1=r+g, 2=r+z, 3=r+g+z, 4=r+g with negative g S/N, 5=r-only t_r=0
    rows = {
        "NGMIX_T_NOSHEAR": np.full(6, 0.30),
        "NGMIX_G1_NOSHEAR": np.zeros(6),
        "NGMIX_G2_NOSHEAR": np.zeros(6),
        "NGMIX_FLAGS_NOSHEAR": np.zeros(6),
        "NGMIX_SNR_NOSHEAR": np.array([15.0, 25.0, 25.0, 30.0, 15.0, 10.0]),
        "NGMIX_SNR_R_NOSHEAR": np.array([15.0, 15.0, 15.0, 15.0, 15.0, 10.0]),
        "NGMIX_SNR_G_NOSHEAR": np.array([np.nan, 20.0, np.nan, 20.0, -3.0, np.nan]),
        "NGMIX_SNR_Z_NOSHEAR": np.array([np.nan, np.nan, 20.0, 15.0, np.nan, np.nan]),
        "NGMIX_T_PSF_RECONV_NOSHEAR": t_r,
        "NGMIX_T_PSF_RECONV_G": np.array([np.nan, 0.10, np.nan, 0.50, 0.10, np.nan]),
        "NGMIX_T_PSF_RECONV_Z": np.array([np.nan, np.nan, 0.10, 0.25, np.nan, np.nan]),
    }
    area, g_share, z_fit = response.joint_psf(rows, "ns")
    # Rows 0 and 5 (r-only) match NGMIX_T_PSF_RECONV_NOSHEAR identically.
    assert area[0] == t_r[0] and area[5] == t_r[5]
    # Row 1: r(15, 0.20) + g(20, 0.10) -> (225+400)/(225/0.20 + 400/0.10) = 625 / 5125
    np.testing.assert_allclose(area[1], 625.0 / (225.0 / 0.20 + 400.0 / 0.10))
    # Row 2: r(15, 0.25) + z(20, 0.10)
    np.testing.assert_allclose(area[2], 625.0 / (225.0 / 0.25 + 400.0 / 0.10))
    # Row 3: r(15, 0.25) + g(20, 0.50) + z(15, 0.25)
    np.testing.assert_allclose(
        area[3],
        (225.0 + 400.0 + 225.0) / (225.0 / 0.25 + 400.0 / 0.50 + 225.0 / 0.25),
    )
    # Row 4: negative finite g S/N squares to +9
    np.testing.assert_allclose(area[4], 234.0 / (225.0 / 0.18 + 9.0 / 0.10))
    np.testing.assert_allclose(
        g_share,
        [0.0, 400.0 / 625.0, 0.0, 400.0 / 850.0, 9.0 / 234.0, 0.0],
    )
    np.testing.assert_array_equal(z_fit, [False, False, True, True, False, False])

    # branch_columns divides T by joint PSF area
    cols = response.branch_columns(rows, "ns", snr="NGMIX_SNR")
    np.testing.assert_allclose(cols["size"][:5], 0.30 / area[:5])

    # Missing multi-band columns -> exact r PSF area, zero g_share, False z_fitted
    r_only = {
        k: v
        for k, v in rows.items()
        if not k.endswith(("_G", "_Z"))
        and "_G_" not in k
        and "_Z_" not in k
        and "_R_" not in k
    }
    a_ro, gs_ro, z_ro = response.joint_psf(r_only, "ns")
    np.testing.assert_array_equal(a_ro, t_r)
    np.testing.assert_array_equal(gs_ro, 0.0)
    np.testing.assert_array_equal(z_ro, False)

    # 32 response cells: (g_bin * 2 + z_bin) * 4 + fwhm_bin
    psf_edges = [0.65, 0.72, 0.80]
    g_edges = [0.25, 0.45]
    assert response.n_response_cells(psf_edges, g_edges) == 32
    assert response.n_response_cells(psf_edges) == 4
    fwhm = 2.0 * np.sqrt(np.log(2.0)) * np.sqrt(np.maximum(area, 0.0))
    expected_fwhm = np.digitize(fwhm, psf_edges)
    expected_g = np.digitize(g_share, [1e-6, *g_edges])
    expected_cell = (expected_g * 2 + z_fit.astype(int)) * 4 + expected_fwhm
    np.testing.assert_array_equal(
        response.response_cell(area, psf_edges, g_share, g_edges, z_fit),
        expected_cell,
    )
    np.testing.assert_array_equal(
        response.response_cell(area, psf_edges), expected_fwhm
    )

    # Zero z S/N gets zero weight in the area and z_fitted=False.
    zero_z = dict(rows, NGMIX_SNR_Z_NOSHEAR=np.zeros(6))
    a_zz, _, z_zz = response.joint_psf(zero_z, "ns")
    assert not z_zz[2] and a_zz[2] == t_r[2]

    # NGMIX_HSC_Z set without its PSF/SNR columns raises instead of silently falling back to r.
    missing_z = {
        **r_only,
        "NGMIX_HSC_Z_NOSHEAR": np.array([False, True, False, False, False, False]),
    }
    with pytest.raises(ValueError, match="NGMIX_HSC_Z_NOSHEAR"):
        response.joint_psf(missing_z, "ns")
