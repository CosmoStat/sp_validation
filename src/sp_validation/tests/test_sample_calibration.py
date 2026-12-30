"""Each sample cosmo_val measures is calibrated with its own response.

A release catalogue carries the whole sample's response in its ``e1``, ``e2``;
its response record holds each tomographic bin's own. Two populations of
different response, each its own bin, are sheared by a known shear through
metacal branches; cosmo_val recovers that shear in each bin.
"""

import contextlib

import numpy as np
import pytest

from sp_validation import response
from sp_validation.cosmo_val.core import CosmologyValidation
from sp_validation.response import BRANCHES, accumulate, estimate, record
from sp_validation.tests.test_response import CUTS, SHIFT, rows_from


class _CatalogueDict(dict):
    """In-memory catalogue mapping carrying ``.record``, like ``io.open_catalogue``."""

    def __init__(self, *args, record=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.record = record


G_IN = np.array([0.02, -0.01])
RESPONSES = {
    1: np.array([[0.90, 0.02], [-0.01, 0.85]]),
    2: np.array([[0.60, -0.03], [0.02, 0.65]]),
}
OFFSET = {1: np.array([3e-3, -1e-3]), 2: np.array([-2e-3, 4e-3])}


def population(R, offset, n=4000, seed=0):
    """Metacal branches of ``n`` galaxies of response ``R`` and additive bias
    ``offset``, half sheared by ``+G_IN`` and half by ``-G_IN``.

    Each intrinsic shape comes with its opposite under each shear sign, so
    every mean is exact. Returns the branch columns and the shear signs.
    """
    rng = np.random.default_rng(seed)
    e_int = rng.uniform(-0.2, 0.2, (2, n // 4))
    e_int = np.concatenate([e_int, -e_int, e_int, -e_int], axis=1)
    sign = np.repeat([1.0, 1.0, -1.0, -1.0], n // 4)
    g = {
        b: R @ (np.outer(G_IN, sign) + np.array(SHIFT[b])[:, None])
        + e_int
        + offset[:, None]
        for b in BRANCHES
    }
    snr = {b: np.full(n, 30.0) for b in BRANCHES}
    size = {b: np.full(n, 1.1) for b in BRANCHES}
    return rows_from(g, snr, size), sign


@pytest.fixture
def release():
    """The catalogue and calibration record as the release exposes them."""
    parts = [population(RESPONSES[k], OFFSET[k], seed=k) for k in (1, 2)]
    rows = {key: np.concatenate([p[0][key] for p in parts]) for key in parts[0][0]}
    sign = np.concatenate([p[1] for p in parts])
    tomo_bin = np.repeat([1, 2], [len(p[1]) for p in parts])
    edges = response.table_edges(CUTS)
    table = response.unit_table(edges)

    def measure(selection):
        sums = accumulate({k: v[selection] for k, v in rows.items()}, CUTS, edges)
        result = estimate(sums, table)
        # Every galaxy is selected on every branch: no selection response.
        assert set(result["counts"].values()) == {selection.sum()}
        return result

    whole = measure(np.ones(len(sign), bool))
    rec = record(whole, "des")
    rec["bins"] = {
        "column": "TOM_BIN_ID",
        "records": {str(k): record(measure(tomo_bin == k), "des") for k in (1, 2)},
    }

    g_ns = np.array([rows["NGMIX_G1_NOSHEAR"], rows["NGMIX_G2_NOSHEAR"]])
    e = response.calibrate(g_ns, whole)
    catalogue = _CatalogueDict(
        e1=e[0], e2=e[1], w=np.ones(len(sign)), TOM_BIN_ID=tomo_bin, record=rec
    )
    cv = object.__new__(CosmologyValidation)
    cv.cc = {
        "SP": {
            "shear": dict(
                e1_col="e1",
                e2_col="e2",
                w_col="w",
                tomo_bin_col="TOM_BIN_ID",
            )
        }
    }
    return cv, catalogue, sign, tomo_bin


def recovered(g, sign):
    """Shear of the ``+G_IN`` half minus that of the ``-G_IN`` half, over 2."""
    return (g[:, sign > 0].mean(axis=1) - g[:, sign < 0].mean(axis=1)) / 2


def assert_each_bin_recovers_its_input_shear(g, sign, tomo_bin):
    for k in (1, 2):
        rows = tomo_bin == k
        np.testing.assert_allclose(recovered(g[:, rows], sign[rows]), G_IN, rtol=1e-9)


def test_each_bin_recovers_its_input_shear(release):
    cv, catalogue, sign, tomo_bin = release
    g = cv._calibrated_g("SP", catalogue, tomography=True)
    whole = cv._calibrated_g("SP", catalogue)
    assert_each_bin_recovers_its_input_shear(g, sign, tomo_bin)
    for k in (1, 2):
        rows = tomo_bin == k
        np.testing.assert_allclose(g[:, rows].mean(axis=1), 0, atol=1e-15)
        # The whole sample's response applied to a bin misses its shear by
        # that bin's response relative to the whole sample's.
        off = recovered(whole[:, rows], sign[rows]) / G_IN - 1
        assert np.all(np.abs(off) > 0.05), off


def test_response_cells_give_every_pair_the_same_response():
    """A bin whose response rises with PSF size while its density falls: with
    its mean response a pair weights the shear wrongly, with each cell's it
    does not."""
    R = np.array([RESPONSES[2], RESPONSES[1]])  # sharp, blurred
    n = np.array([3000, 1000])  # galaxies of each, on two equal areas
    mean = np.tensordot(n, R, 1) / n.sum()
    psf_area = np.repeat([0.16, 0.24], n)
    cells_1d = dict(psf_size_edges=[0.74], R=R.tolist())
    rec = dict(
        R=mean.tolist(),
        bins=dict(column="TOM_BIN_ID", records={"1": dict(R=mean.tolist())}),
    )
    raw = np.einsum("nij,j->in", np.repeat(R, n, axis=0), G_IN)

    def pair_response(calibrating):  # xi+ at separations within one area
        g = response.recalibrate(raw, calibrating)
        means = [g[:, :3000].mean(1), g[:, 3000:].mean(1)]
        return (n**2 @ np.square(means).sum(1)) / (n**2).sum() / np.sum(G_IN**2)

    assert pair_response(response.sample_response(rec, "TOM_BIN_ID", 1)) < 0.9
    rec["bins"]["records"]["1"]["cells"] = cells_1d
    stepped = response.sample_response(rec, "TOM_BIN_ID", 1, psf_area)
    np.testing.assert_allclose(pair_response(stepped), 1, rtol=1e-12)

    # Same check at fixed PSF size when response varies with g-band share and z-fitted.
    t_fit = np.full(sum(n), (0.70 / 2.0) ** 2 / np.log(2.0))
    g_share = np.repeat([0.0, 0.40], n)
    z_fitted = np.repeat([False, True], n)
    g_edges = [0.25, 0.45]
    # 2 PSF steps ([0.75]) x 4 g-share bins x 2 z? = 16 cells
    # (g=0, z=0, s=0) -> cell 0; (g=2 [0.25..0.45], z=1, s=0) -> (2*2+1)*2+0 = 10
    R_grid = [np.eye(2).tolist()] * 16
    R_grid[0] = R[0].tolist()
    R_grid[10] = R[1].tolist()
    rec["bins"]["records"]["1"]["cells"] = dict(
        psf_size_edges=[0.75], g_share_edges=g_edges, R=R_grid
    )
    with pytest.raises(ValueError, match="G_SHARE"):
        response.sample_response(rec, "TOM_BIN_ID", 1, t_fit)
    with pytest.raises(ValueError, match="Z_FITTED"):
        response.sample_response(rec, "TOM_BIN_ID", 1, t_fit, g_share)
    stepped_3d = response.sample_response(rec, "TOM_BIN_ID", 1, t_fit, g_share, z_fitted)
    np.testing.assert_allclose(pair_response(stepped_3d), 1, rtol=1e-12)

    # A superseded seeing-cell record raises instead of silently returning scalar R.
    old_rec = dict(
        R=mean.tolist(),
        bins=dict(
            column="TOM_BIN_ID",
            records={"1": dict(R=mean.tolist(), seeing=dict(edges=[0.74], R=R.tolist()))},
        ),
    )
    with pytest.raises(ValueError, match="superseded 'seeing'"):
        response.sample_response(old_rec, "TOM_BIN_ID", 1)


def test_whole_sample_is_the_released_shear_centred(release):
    cv, catalogue, _, _ = release
    e = np.array([catalogue["e1"], catalogue["e2"]])
    g = cv._calibrated_g("SP", catalogue)
    np.testing.assert_allclose(g, e - e.mean(axis=1)[:, None], atol=1e-15)


def test_xi_measures_each_bins_own_shear(release):
    cv, catalogue, sign, tomo_bin = release
    n = len(sign)
    dat = _CatalogueDict(
        catalogue, RA=np.zeros(n), Dec=np.zeros(n), record=catalogue.record
    )

    class Results:
        dat_shear = dat

        @contextlib.contextmanager
        def temporarily_read_data(self, shear=True, psf=True):
            assert not psf, "ξ± reads the galaxies only, not the star catalogue"
            yield

    cv._results = {"SP": Results()}
    cols = cv._shear_columns("SP", compute_tomography=True)
    g = np.array([cols["g1"], cols["g2"]])
    assert_each_bin_recovers_its_input_shear(g, sign, cols["tomo_bin"])


def test_pseudo_cl_measures_each_bins_own_shear(release, monkeypatch):
    from sp_validation.cosmo_val import pseudo_cl

    cv, catalogue, sign, tomo_bin = release
    monkeypatch.setattr(pseudo_cl, "open_entry", lambda entry: catalogue)
    cat = cv._pseudo_cl_catalogue("SP", tomography=True)
    g = np.array([cat["e1"], cat["e2"]])
    assert_each_bin_recovers_its_input_shear(g, sign, tomo_bin)


def test_tau_measures_each_bins_own_shear(release, monkeypatch, tmp_path):
    from sp_validation.cosmo_val import psf_systematics

    cv, catalogue, sign, tomo_bin = release
    handed = []

    def measure(*args, shear, **kwargs):
        handed.append(shear)
        raise StopIteration

    monkeypatch.setattr(psf_systematics, "open_entry", lambda entry: catalogue)
    monkeypatch.setattr(psf_systematics, "get_rho_tau_w_cov", measure)
    cv.cc["paths"] = {"output": str(tmp_path)}
    cv.versions = ["SP"]
    cv.treecorr_config = cv.npatch = cv.cov_estimate_method = None
    cv.compute_cov_rho = False
    for name in ("print_start", "print_cyan"):
        setattr(cv, name, lambda msg: None)
    cv._get_tomo_bins = lambda ver: ([1, 2], [(1, 1), (1, 2), (2, 2)])
    cv._get_star_mask = cv._get_galaxy_mask = lambda *args: None
    cv.basename = lambda *args, **kwargs: "base"
    with pytest.raises(StopIteration):
        cv.calculate_rho_tau_stats(tomography=True)
    assert_each_bin_recovers_its_input_shear(handed[0], sign, tomo_bin)


def test_a_bin_missing_from_the_record_is_an_error(release):
    cv, catalogue, _, _ = release
    del catalogue.record["bins"]["records"]["2"]
    with pytest.raises(KeyError, match="TOM_BIN_ID == 2"):
        cv._calibrated_g("SP", catalogue, tomography=True)


def test_rho_tau_reads_the_calibrated_shear(tmp_path):
    """The τ galaxies take the shear they are handed, with no second response."""
    from astropy.table import Table

    from sp_validation.rho_tau import _CatalogueLoader, get_params_rho_tau

    path = tmp_path / "shear.fits"
    n = 5
    Table(
        dict(
            RA=np.arange(n),
            Dec=np.arange(n),
            e1=np.ones(n),
            e2=np.ones(n),
            w=np.ones(n),
            R11=np.full(n, 0.5),
            R22=np.full(n, 0.5),
        )
    ).write(path)
    entry = dict(
        path=str(path), e1_col="e1", e2_col="e2", w_col="w", R11="R11", R22="R22"
    )
    cat = dict(
        shear=entry,
        psf=dict(
            ra_col="RA",
            dec_col="Dec",
            e1_PSF_col="a",
            e2_PSF_col="b",
            e1_star_col="c",
            e2_star_col="d",
            PSF_size="s",
            star_size="t",
        ),
        patch_number=1,
    )
    params = get_params_rho_tau(cat, calibrated=True)
    assert params["R11"] is None and params["R22"] is None
    shear = np.array([np.arange(n) * 0.1, -np.arange(n) * 0.1])
    with _CatalogueLoader(cat, params, shear) as load:
        written = Table.read(load("shear"))
    np.testing.assert_array_equal([written["e1"], written["e2"]], shear)

    # Pre-masking drops unbinned rows (which carry NaN shear in tomographic runs)
    # before shear_psf_leakage centres the galaxy ellipticity.
    shear_tomo = shear.copy()
    shear_tomo[:, :2] = np.nan
    mask_gal = np.array([False, False, True, True, True])
    with _CatalogueLoader(cat, params, shear_tomo, mask_gal=mask_gal) as load:
        sliced = Table.read(load("shear"))
    assert len(sliced) == 3
    np.testing.assert_array_equal([sliced["e1"], sliced["e2"]], shear[:, mask_gal])
    assert np.all(np.isfinite(sliced["e1"])) and np.all(np.isfinite(sliced["e2"]))
