"""Regression and parity tests for sp_validation performance optimizations."""

import math

import h5py
import numpy as np
import numpy.testing as npt
import pytest
from astropy.io import fits
from scipy import fft as sp_fft

from sp_validation import (
    b_modes,
    circles,
    io,
    preferred_axis,
    response,
    star_probability,
)
from sp_validation.sample import pipeline

pytestmark = pytest.mark.fast


def test_ring_cross_correlations_matches_irfft2_exact_float64():
    """Parseval ring projection matches explicit irfft2 + bincount to ~1e-13."""
    rng = np.random.default_rng(7)
    nx, ny = 64, 48
    pixel = 0.5
    edges = np.array([1.0, 3.0, 7.0, 12.0])
    core = rng.normal(size=(3, nx, ny))
    all_f = rng.normal(size=(3, nx, ny))
    pairs = [
        (0, 1),
        (2, 0),
        ((0, 1, 1.0), (1, 0, 1.0)),
        ((0, 0, 1.0), (1, 1, -1.0), (2, 2, 0.5)),
    ]

    got = preferred_axis.ring_cross_correlations(
        core, all_f, pairs, pixel, edges, dtype=np.float64
    )

    ox = sp_fft.fftfreq(nx, 1.0 / nx) * pixel
    oy = sp_fft.fftfreq(ny, 1.0 / ny) * pixel
    r = np.hypot(ox[:, None], oy[None, :]).ravel()
    at = np.flatnonzero((r >= edges[0]) & (r < edges[-1]))
    ring = np.digitize(r[at], edges) - 1

    def ref_pair(i, j):
        c = sp_fft.irfft2(
            np.conj(sp_fft.rfft2(core[i])) * sp_fft.rfft2(all_f[j]), (nx, ny)
        ).ravel()[at]
        return np.bincount(ring, c, len(edges) - 1)

    expected = np.vstack(
        [
            ref_pair(0, 1),
            ref_pair(2, 0),
            ref_pair(0, 1) + ref_pair(1, 0),
            ref_pair(0, 0) - ref_pair(1, 1) + 0.5 * ref_pair(2, 2),
        ]
    )
    npt.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_sky_ring_sums_per_square_and_totals():
    """sky_ring_sums totals match sum of per_square arrays across grids."""
    rng = np.random.default_rng(13)
    n = 1500
    ra = rng.uniform(10.0, 13.0, n)
    dec = rng.uniform(30.0, 33.0, n)
    f0 = rng.uniform(0.5, 2.0, n)
    f1 = rng.uniform(0.5, 2.0, n)
    grids = ((0.5, 1.5, (2.0, 6.0, 15.0)), (1.0, 3.0, (15.0, 35.0)))
    pairs = [((0, 1, 1.0), (1, 0, 1.0)), (0, 0)]

    totals = preferred_axis.sky_ring_sums(
        ra, dec, [f0, f1], pairs, grids, dtype=np.float64, workers=2, per_square=False
    )
    per_sq = preferred_axis.sky_ring_sums(
        ra, dec, [f0, f1], pairs, grids, dtype=np.float64, workers=2, per_square=True
    )
    assert isinstance(per_sq, list) and len(per_sq) == 2
    assert totals.shape == (2, 3)
    recombined = np.concatenate([g.sum(axis=0) for g in per_sq], axis=-1)
    npt.assert_allclose(totals, recombined, rtol=1e-14, atol=1e-14)
    assert np.all(totals > 0)


def test_star_probability_packed_matches_generic_bit_for_bit():
    """Packed branchless float32 forest matches generic tree walk across edge values."""
    m = star_probability.read_model()
    rng = np.random.default_rng(29)
    n = 600
    x = rng.normal(0.0, 3.0, size=(n, star_probability.N_FEATURES)).astype(np.float32)
    x[:, 4] = rng.uniform(17.0, 24.4, n).astype(np.float32)
    # Inject exact tree thresholds, NaNs, +/-0, +/-inf, and faint (> MAG_MAX) rows
    flat_thr = m["threshold"][m["left"] != np.arange(m["left"].shape[1])[None, :]]
    flat_feat = m["feature"][m["left"] != np.arange(m["left"].shape[1])[None, :]]
    for i in range(min(100, len(flat_thr))):
        x[i, int(flat_feat[i])] = flat_thr[i]
    x[100:120, 4] = np.nan
    x[120:140, 0] = np.nan
    x[140:150, 1] = np.float32(-0.0)
    x[150:160, 2] = np.float32(np.inf)
    x[160:170, 3] = np.float32(-np.inf)

    p_packed = star_probability.probability(x)
    p_generic = star_probability.probability(x.astype(np.float64))
    npt.assert_array_equal(np.isnan(p_packed), np.isnan(p_generic))
    ok = ~np.isnan(p_packed)
    npt.assert_allclose(p_packed[ok], p_generic[ok], rtol=0.0, atol=0.0)


def test_primary_mask_vectorized_matches_scalar_definition():
    """Vectorized primary_mask matches the per-tile scalar rule across seam and pole."""
    rng = np.random.default_rng(5)
    tiles = np.array([0.180, 0.280, 359.180, 100.250, 200.310, 0.344])
    n = 3000
    tid = rng.choice(tiles, size=n)
    ra = rng.uniform(-5.0, 365.0, size=n)
    dec = rng.uniform(-1.0, 83.0, size=n)

    got = pipeline.primary_mask(tid, ra, dec)

    # Direct reference from scalar definition
    keys = pipeline.tile_key(tid)
    ra_mod = ra % 360.0
    ref = np.zeros(n, dtype=bool)
    for k in np.unique(keys):
        x, y = int(k // 1000), int(k % 1000)
        m = keys == k
        dec0 = y / 2.0 - 90.0
        cos_dec = math.cos(math.radians(dec0))
        x_max = math.ceil(720.0 * cos_dec) - 1
        in_dec = (dec[m] >= dec0 - 0.25) & (dec[m] < dec0 + 0.25)
        if x_max <= 0:
            ref[m] = in_dec & np.isfinite(ra_mod[m])
        else:
            ra_seam = (x_max / (2.0 * cos_dec) + 360.0) / 2.0
            ra_hi = ra_seam if x == x_max else (x + 0.5) / (2.0 * cos_dec)
            if x == 0:
                in_ra = (ra_mod[m] >= ra_seam) | (ra_mod[m] < ra_hi)
            else:
                ra_lo = (x - 0.5) / (2.0 * cos_dec)
                in_ra = (ra_mod[m] >= ra_lo) & (ra_mod[m] < ra_hi)
            ref[m] = in_dec & in_ra
    npt.assert_array_equal(got, ref)
    with pytest.raises(ValueError, match="outside the UNIONS tile universe"):
        pipeline.primary_mask([999.180], [0.0], [0.0])


def test_response_fixed_jackknife_and_32cell_calibration_parity():
    """Vectorized fixed-table jackknife and 32-cell calibration match reference."""
    rng = np.random.default_rng(17)
    G, C = 25, 16
    cuts = response.Cuts(10.0, 500.0, 0.5, 10.0, False)
    edges = response.table_edges(cuts, 4)
    counts = rng.integers(5, 50, size=(5, G, C), dtype=np.int64)
    weight = counts.astype(np.float64) * rng.uniform(0.5, 2.0, size=(5, G, C))
    ns_e = rng.normal(0.0, 0.02, size=(5, 2, G, C)) * weight[:, None, :, :]
    own_e = ns_e.copy()
    own_e[1, 0] += 0.007 * weight[1]
    own_e[2, 0] -= 0.007 * weight[2]
    own_e[3, 1] += 0.007 * weight[3]
    own_e[4, 1] -= 0.007 * weight[4]
    rg = np.zeros((2, 2, G, C))
    rg[0, 0] = 0.72 * weight[0]
    rg[1, 1] = 0.68 * weight[0]
    rg[0, 1] = 0.01 * weight[0]
    sums = response.Sums(
        arrays=dict(
            count=counts,
            weight=weight,
            ns_e=ns_e,
            own_e=own_e,
            rg=rg,
            train_count=counts[0],
            train=np.array([0.7 * counts[0], 0.08 * counts[0]], dtype=float),
        ),
        edges=edges,
        labels=np.arange(G),
    )
    table = response.fit_table(sums, min_count=1)
    for est in ("joint", "total"):
        lbl, deleted, cov = response.jackknife(sums, table, estimator=est)
        samples = [
            response.estimate(ret, table, estimator=est) for ret in sums.deletions()
        ]
        for key in response.ESTIMATES:
            ref_k = np.array([s[key] for s in samples])
            npt.assert_allclose(deleted[key], ref_k, rtol=1e-13, atol=1e-14)
        vecs = np.concatenate(
            [
                np.array([s[k] for s in samples]).reshape(G, -1)
                for k in response.ESTIMATES
            ],
            axis=1,
        )
        npt.assert_allclose(cov, response._covariance(vecs), rtol=1e-13, atol=1e-15)

    # 32-cell calibrate_sample parity against recalibrate(g, R[cell])
    n = 1000
    g = rng.normal(0.0, 0.25, size=(2, n))
    psf_area = rng.uniform(0.12, 0.35, size=n)
    g_share = rng.uniform(0.0, 0.7, size=n)
    z_fitted = rng.random(n) < 0.5
    psf_edges = [0.65, 0.72, 0.80]
    g_edges = [0.24, 0.48]
    nc = response.n_response_cells(psf_edges, g_edges)
    r_cells = np.broadcast_to(np.eye(2), (nc, 2, 2)).copy()
    r_cells[:, 0, 0] = np.linspace(0.6, 0.85, nc)
    r_cells[:, 1, 1] = np.linspace(0.62, 0.83, nc)
    r_cells[:, 0, 1] = 0.015
    r_cells[:, 1, 0] = -0.012
    rec = {
        "R": np.eye(2).tolist(),
        "c_e": [0.0, 0.0],
        "cells": {
            "psf_size_edges": psf_edges,
            "g_share_edges": g_edges,
            "R": r_cells.tolist(),
            "c_g": [1e-4, -2e-4],
        },
    }
    got = response.calibrate_sample(
        g, rec, psf_area=psf_area, g_share=g_share, z_fitted=z_fitted, additive=False
    )
    cell = response.response_cell(psf_area, psf_edges, g_share, g_edges, z_fitted)
    ref = response.recalibrate(g, r_cells[cell])
    npt.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)


def test_circles_grid_prefilter_matches_bruteforce_including_poles(tmp_path):
    """0.25-deg prefilter matches brute-force spherical chord checks at poles and RA=0."""
    csv_path = tmp_path / "circles.csv"
    csv_path.write_text(
        "# test circles\n"
        "ra,dec,radius_arcmin\n"
        "0.01,0.0,30.0\n"
        "180.0,89.4,60.0\n"
        "359.9,-89.6,45.0\n"
        "123.45,45.67,111.0\n"
    )
    sky = circles.read(csv_path)
    rng = np.random.default_rng(42)
    ra = np.concatenate([rng.uniform(0, 360, 5000), [0.0, 359.99, 123.45, np.nan]])
    dec = np.concatenate(
        [
            rng.uniform(-90, 90, 5000),
            [0.0, -89.7, 46.5, 10.0],
        ]
    )
    got = circles.inside(ra, dec, sky)

    # Brute-force chord distance on unit sphere
    finite = np.isfinite(ra) & np.isfinite(dec)
    ref = np.zeros(len(ra), dtype=bool)
    xyz = circles._unit_xyz(ra[finite], dec[finite])
    dists = np.linalg.norm(xyz[:, None, :] - sky.xyz[None, :, :], axis=2)
    ref[finite] = np.any(dists <= sky.chord[None, :], axis=1)
    npt.assert_array_equal(got, ref)


def test_fits_streaming_and_hdf5_core_parity(tmp_path):
    """Streaming FITS reader and driver='core' HDF5 match standard paths bit-for-bit."""
    rng = np.random.default_rng(11)
    n = 500
    cols = [
        fits.Column(name="RA", format="D", array=rng.uniform(0, 360, n)),
        fits.Column(name="Dec", format="E", array=rng.uniform(-30, 60, n).astype("f4")),
        fits.Column(name="ID", format="K", array=np.arange(n, dtype=np.int64)),
        fits.Column(
            name="VEC", format="2E", array=rng.normal(size=(n, 2)).astype("f4")
        ),
        fits.Column(name="FLAG", format="L", array=(np.arange(n) % 3 == 0)),
    ]
    fpath = tmp_path / "test.fits"
    fits.BinTableHDU.from_columns(cols).writeto(fpath)

    with io.Catalogue(fpath) as cat:
        got_cols = cat.read_columns(["RA", "Dec", "ID", "VEC"])
        got_all = cat.read_columns(["RA", "FLAG"])
        got_slice = cat.whole[17:123].read(["RA", "ID"])

    with fits.open(fpath) as hdus:
        ref = hdus[1].data
        for k in ("RA", "Dec", "ID", "VEC"):
            npt.assert_array_equal(got_cols[k], ref[k])
        npt.assert_array_equal(got_all["FLAG"], ref["FLAG"])
        npt.assert_array_equal(got_slice["RA"], ref["RA"][17:123])
        npt.assert_array_equal(got_slice["ID"], ref["ID"][17:123])

    # Columnar HDF5: driver='core' vs disk-backed
    hpath = tmp_path / "tile.hdf5"
    with h5py.File(hpath, "w") as hf:
        hf["RA"] = rng.uniform(0, 360, n)
        hf["Dec"] = rng.uniform(-10, 10, n)
    with (
        io.Catalogue(hpath, in_memory=True) as c_mem,
        io.Catalogue(hpath, in_memory=False) as c_disk,
    ):
        for k in ("RA", "Dec"):
            npt.assert_array_equal(
                c_mem.read_columns([k])[k], c_disk.read_columns([k])[k]
            )


def test_bmodes_pure_eb_and_cosebis_match_cosmo_numba():
    """Fast pure-NumPy/mpmath pure-EB and COSEBIs match cosmo_numba reference."""
    from cosmo_numba.B_modes.cosebis import COSEBIS
    from cosmo_numba.B_modes.schneider2022 import get_pure_EB_operator

    edges_int = np.geomspace(0.2, 250.0, 121)
    nodes = np.sqrt(edges_int[:-1] * edges_int[1:])
    ref_op = np.stack(
        get_pure_EB_operator(
            nodes,
            nodes,
            tmin=nodes[0] * (1 - 1e-9),
            tmax=nodes[-1] * (1 + 1e-9),
            local_from_int=True,
        )
    )
    got_op = b_modes._fixed_quadrature_operator(edges_int)
    npt.assert_array_equal(np.isnan(got_op), np.isnan(ref_op))
    fin = np.isfinite(ref_op)
    npt.assert_allclose(got_op[fin], ref_op[fin], rtol=1e-12, atol=1e-13)

    # COSEBIs parity for nmodes=6 on a 200-bin grid
    edges_c = np.geomspace(1.0, 200.0, 201)
    theta_c = np.sqrt(edges_c[:-1] * edges_c[1:])
    xip_c = 1e-4 * (theta_c / 10.0) ** -0.8
    xim_c = 3e-5 * (theta_c / 30.0) ** -0.9
    cov_c = np.diag(np.concatenate([(1e-6 / np.sqrt(theta_c)) ** 2] * 2))
    res = b_modes.cosebis_scan_from_xi(
        theta_c,
        xip_c,
        xim_c,
        cov_c,
        edges_c[:-1],
        edges_c[1:],
        nmodes=6,
        scale_cuts=[(2.0, 100.0)],
    )[(2.0, 100.0)]

    start, stop = b_modes.bins_from_edges(edges_c[:-1], edges_c[1:], 2.0, 100.0)
    cut = theta_c[start:stop]
    cn = COSEBIS(theta_min=cut.min(), theta_max=cut.max(), N_max=6, precision=120)
    en_ref, bn_ref = cn.cosebis_from_xipm(cut, xip_c[start:stop], xim_c[start:stop])
    idx = np.concatenate(
        [np.arange(start, stop), np.arange(start, stop) + len(theta_c)]
    )
    cov_ref = cn.cosebis_covariance_from_xipm_covariance(cut, cov_c[np.ix_(idx, idx)])
    npt.assert_allclose(res["En"], en_ref, rtol=1e-11, atol=1e-16)
    npt.assert_allclose(res["Bn"], bn_ref, rtol=1e-11, atol=1e-16)
    npt.assert_allclose(res["cov"], cov_ref, rtol=1e-11, atol=1e-24)

    # High-order nmodes=20 convergence across narrow and wide scale cuts
    for ratio in (20.0, 83.0 / 12.0, 250.0):
        roots20, norms20 = b_modes._cosebis_roots_norms(ratio, 20, precision=120)
        assert len(roots20) == 20 and len(norms20) == 20
        assert np.all(np.isfinite(norms20)) and np.all(norms20 > 0)
        zm = math.log(ratio)
        for n, r_arr in enumerate(roots20, start=1):
            assert len(r_arr) == n + 1
            assert np.all((r_arr > 0.0) & (r_arr < zm))
            assert np.all(np.diff(r_arr) > 0.0)


def test_pipeline_select_evaluates_each_metacal_branch_once(monkeypatch):
    """sample.pipeline.select evaluates each of the five metacal images once."""
    import yaml

    from sp_validation import score_weight
    from sp_validation.nz import inputs as nz_inputs

    sel = yaml.safe_load(
        (pipeline.ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    # Keep cuts simple/offline (drop external star-light map)
    sel["dat"] = [
        c
        for c in sel["dat"]
        if c.get("col_name") not in ("MASK_STAR_LIGHT", "MASK_BRIGHT_STARS")
    ]
    n = 120
    rng = np.random.default_rng(99)
    data = {
        "TILE_ID": np.full(n, 200.290, dtype=np.float64),
        "NUMBER": np.arange(n, dtype=np.int32),
        "RA": rng.uniform(149.8, 150.2, n),
        "DEC": rng.uniform(54.8, 55.2, n),
        "PRIMARY": np.ones(n, dtype=bool),
        "NGMIX_SLOT": np.zeros(n, dtype=np.int16),
        "FLAGS": np.zeros(n, dtype=np.int16),
        "MASK_4_Stars": np.zeros(n, dtype=bool),
        "MASK_8_Manual": np.zeros(n, dtype=bool),
        "MASK_64_r": np.zeros(n, dtype=bool),
        "MASK_1024_Maximask": np.zeros(n, dtype=bool),
        "N_EPOCH": np.full(n, 4, dtype=np.int16),
        "NGMIX_N_EPOCH": np.full(n, 4, dtype=np.int16),
        "MAG_AUTO": rng.uniform(20.0, 23.5, n),
        "NGMIX_G1_PSF_ORIG_NOSHEAR": np.zeros(n),
        "NGMIX_G2_PSF_ORIG_NOSHEAR": np.zeros(n),
        "NGMIX_T_PSF_ORIG_NOSHEAR": np.full(n, 0.2),
    }
    for q in star_probability.BANDS:
        data[f"EXTINCTION_{q}"] = np.zeros(n, dtype=np.float32)
    for b in response.BRANCHES:
        s = response.SUFFIX[b]
        data[f"NGMIX_FLAGS_{s}"] = np.zeros(n, dtype=np.int16)
        data[f"NGMIX_G1_{s}"] = rng.normal(0.0, 0.2, n)
        data[f"NGMIX_G2_{s}"] = rng.normal(0.0, 0.2, n)
        data[f"NGMIX_T_{s}"] = rng.uniform(0.15, 0.8, n)
        data[f"NGMIX_T_ERR_{s}"] = np.full(n, 0.01)
        data[f"NGMIX_T_PSF_RECONV_{s}"] = np.full(n, 0.2)
        data[f"NGMIX_SNR_{s}"] = rng.uniform(15.0, 100.0, n)
        data[f"NGMIX_SNR_R_{s}"] = data[f"NGMIX_SNR_{s}"].copy()
        data[f"Z_PHOT_{s}"] = rng.uniform(0.2, 1.0, n)
        for q in nz_inputs.BANDS:
            data[f"FLUX_AP_{q}_{s}"] = rng.uniform(2.0, 20.0, n).astype(np.float32)
            data[f"FLUXERR_AP_{q}_{s}"] = np.full(n, 0.2, dtype=np.float32)

    counts = {}

    def spy(mod, attr):
        orig = getattr(mod, attr)

        def wrapped(*a, **kw):
            counts[attr] = counts.get(attr, 0) + 1
            return orig(*a, **kw)

        monkeypatch.setattr(mod, attr, wrapped)

    for mod, attr in (
        (response, "branch_columns"),
        (response, "joint_psf"),
        (response, "select"),
        (star_probability, "probability"),
        (score_weight, "score_shapes"),
    ):
        spy(mod, attr)

    res = pipeline.select(
        data,
        sel,
        None,
        r_limit=24.5,
        bin_edges=(0.1, 0.46, 0.59, 0.834, 1.2),
        tile_sums=True,
    )
    assert res["sums"] is not None and res["cell_sums"] is not None
    assert counts["branch_columns"] == 5
    assert counts["joint_psf"] == 5
    assert counts["select"] == 5
    assert counts["probability"] == 5
    assert counts["score_shapes"] == 5
