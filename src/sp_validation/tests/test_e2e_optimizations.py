"""Seeded property and parity tests for E2E I/O, memory, 2pt/3x2pt, and CLOE-JAX optimizations."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest

from sp_validation import b_modes, correlation, device, io, measure_3x2pt, pseudo_cl
from sp_validation.tables import ArrayTable, ConcatTable


def _write_synthetic_hats(root, tables, *, stale_metadata=False):
    """Write a minimal multi-partition HATS directory with optional stale _metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = root / "dataset"
    part_dir = ds / "Norder=5" / "Dir=0"
    part_dir.mkdir(parents=True)
    (root / "hats.properties").write_text("hats_npix_suffix=.parquet\n")
    rows_csv = ["Norder,Npix"]
    meta_list = []
    part_paths = []
    for idx, data in enumerate(tables):
        npix = 10 + idx
        rows_csv.append(f"5,{npix}")
        tbl = pa.table(data)
        p = part_dir / f"Npix={npix}.parquet"
        pq.write_table(tbl, p, metadata_collector=meta_list)
        meta_list[-1].set_file_path(f"Norder=5/Dir=0/Npix={npix}.parquet")
        part_paths.append(p)
        if idx == 0:
            pq.write_metadata(tbl.schema, ds / "_common_metadata")
    (root / "partition_info.csv").write_text("\n".join(rows_csv) + "\n")
    combined = meta_list[0]
    for m in meta_list[1:]:
        combined.append_row_groups(m)
    meta_path = ds / "_metadata"
    combined.write_metadata_file(meta_path)
    if stale_metadata:
        # Mirror real transfer ordering where partition mtimes exceed _metadata mtime.
        old = time.time() - 3600.0
        os.utime(meta_path, (old, old))
        newer = old + 1200.0
        for p in part_paths:
            os.utime(p, (newer, newer))
    return part_paths


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("stale", [False, True])
def test_hats_filtered_streaming_and_read_entry_columns_parity(tmp_path, seed, stale):
    """Streaming PyArrow predicate pushdown and column-packed reads match unfiltered reads."""
    rng = np.random.default_rng(seed)
    tables = []
    for part in range(4):
        n = 500 + 100 * part
        # Partition 2 has zero rows matching TOM_BIN_ID > 0 to exercise empty chunks.
        bins = (
            np.zeros(n, dtype=np.int16)
            if part == 2
            else rng.integers(0, 5, size=n, dtype=np.int16)
        )
        tables.append(
            {
                "RA": rng.uniform(0.0, 360.0, n),
                "Dec": rng.uniform(-60.0, 60.0, n),
                "e1": rng.normal(0.0, 0.25, n).astype(np.float32),
                "e2": rng.normal(0.0, 0.25, n).astype(np.float32),
                "w_des": rng.uniform(0.5, 4.0, n).astype(np.float32),
                "TOM_BIN_ID": bins,
            }
        )
    _write_synthetic_hats(tmp_path, tables, stale_metadata=stale)

    cols = ["RA", "Dec", "e1", "e2", "w_des", "TOM_BIN_ID"]
    with io.Catalogue(tmp_path) as cat:
        full = cat.read_columns(cols)
        mask = full["TOM_BIN_ID"] > 0
        filtered_pa = cat.read_filtered_columns(
            cols, pyarrow_filters=[("TOM_BIN_ID", ">", 0)], max_workers=2
        )
        filtered_pred = cat.read_filtered_columns(
            cols,
            filter_col="TOM_BIN_ID",
            predicate=lambda a: a > 0,
            max_workers=2,
        )
        for k in cols:
            np.testing.assert_array_equal(filtered_pa[k], full[k][mask])
            np.testing.assert_array_equal(filtered_pred[k], full[k][mask])

        # Empty match and empty columns return cleanly.
        empty = cat.read_filtered_columns(
            cols, pyarrow_filters=[("TOM_BIN_ID", ">", 99)], max_workers=2
        )
        for k in cols:
            assert len(empty[k]) == 0
            assert empty[k].dtype == full[k].dtype
        assert (
            cat.read_filtered_columns([], pyarrow_filters=[("TOM_BIN_ID", ">", 0)])
            == {}
        )

        # Filter column omitted from output columns + dtype override.
        sub_cols = cat.read_filtered_columns(
            ["RA", "w_des"],
            pyarrow_filters=[("TOM_BIN_ID", ">", 0)],
            dtypes={"w_des": np.float64},
            max_workers=2,
        )
        np.testing.assert_array_equal(sub_cols["RA"], full["RA"][mask])
        assert sub_cols["w_des"].dtype == np.float64

    # column_map rename + FITS fallback parity.
    from astropy.io import fits

    with io.Catalogue(tmp_path, column_map={"MY_RA": "RA"}) as cat_map:
        mapped = cat_map.read_filtered_columns(
            ["MY_RA"], pyarrow_filters=[("TOM_BIN_ID", ">", 0)], max_workers=2
        )
        np.testing.assert_array_equal(mapped["MY_RA"], full["RA"][mask])

    fits_path = tmp_path / "fallback.fits"
    arr_fits = np.empty(len(full["RA"]), dtype=[("RA", "f8"), ("TOM_BIN_ID", "i2")])
    arr_fits["RA"] = full["RA"]
    arr_fits["TOM_BIN_ID"] = full["TOM_BIN_ID"]
    fits.BinTableHDU(arr_fits).writeto(fits_path)
    with io.Catalogue(fits_path) as cat_fits:
        fb = cat_fits.read_filtered_columns(
            ["RA"], pyarrow_filters=[("TOM_BIN_ID", ">", 0)]
        )
        np.testing.assert_array_equal(fb["RA"], full["RA"][mask])

    # read_entry_columns with measures_union=True matches open_entry(measures_union=True).
    entry = {
        "path": str(tmp_path),
        "tomo_bin_col": "TOM_BIN_ID",
        "full_sample": "union_of_bins",
    }
    entry_cols, _ = io.read_entry_columns(entry, cols, max_workers=2)
    tbl = io.open_entry(entry)
    for k in cols:
        np.testing.assert_array_equal(entry_cols[k], np.asarray(tbl[k]))


def test_concat_table_sorted_index_fast_path_matches_unsorted():
    """ConcatTable.read sorted-index slice path matches arbitrary index order."""
    rng = np.random.default_rng(7)
    p1 = np.empty(300, dtype=[("x", "f8"), ("id", "i4")])
    p2 = np.empty(250, dtype=[("x", "f8"), ("id", "i4")])
    p3 = np.empty(180, dtype=[("x", "f8"), ("id", "i4")])
    off = 0
    for arr in (p1, p2, p3):
        arr["x"] = rng.normal(size=len(arr))
        arr["id"] = np.arange(off, off + len(arr), dtype=np.int32)
        off += len(arr)

    ct = ConcatTable([ArrayTable(p1), ArrayTable(p2), ArrayTable(p3)])
    # Include duplicates and exact chunk boundaries (0, 299, 300, 549, 550, off-1).
    idx_sorted = np.sort(
        np.concatenate(
            [
                rng.choice(off, size=400, replace=True),
                np.array([0, 299, 300, 300, 549, 550, off - 1]),
            ]
        )
    )
    idx_shuffled = rng.permutation(idx_sorted)

    sub_sorted = ct.read(["x", "id"], rows=idx_sorted)
    sub_shuf = ct.read(["x", "id"], rows=idx_shuffled)
    order = np.argsort(sub_shuf["id"], kind="stable")
    np.testing.assert_array_equal(sub_sorted["id"], sub_shuf["id"][order])
    np.testing.assert_array_equal(sub_sorted["x"], sub_shuf["x"][order])
    assert len(ct.read(["x"], rows=np.array([], dtype=np.intp))["x"]) == 0
    np.testing.assert_array_equal(
        ct.read(["id"], rows=np.array([300]))["id"], np.array([300])
    )


@pytest.mark.parametrize("seed", [3, 4])
def test_stream_tomographic_maps_matches_materialized(tmp_path, seed):
    """Streaming HATS->HEALPix maps match materialized pseudo_cl map builders."""
    rng = np.random.default_rng(seed)
    nside = 32
    tables = []
    for _ in range(3):
        n = 1500
        tables.append(
            {
                "RA": rng.uniform(0.0, 360.0, n),
                "Dec": np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n))),
                "e1": rng.normal(0.0, 0.25, n),
                "e2": rng.normal(0.0, 0.25, n),
                "w_des": rng.uniform(0.5, 5.0, n),
                "TOM_BIN_ID": rng.integers(0, 4, size=n, dtype=np.int16),
            }
        )
    _write_synthetic_hats(tmp_path, tables)

    with io.Catalogue(tmp_path) as cat:
        streamed = pseudo_cl.stream_tomographic_maps(
            cat, nside, [1, 2, 3, 2], max_workers=2
        )
        assert pseudo_cl.stream_tomographic_maps(cat, nside, []) == {}
        full = cat.read_columns(["RA", "Dec", "e1", "e2", "w_des", "TOM_BIN_ID"])

    for b in (1, 2, 3):
        m = full["TOM_BIN_ID"] == b
        ng_ref = pseudo_cl.get_n_gal_map(
            nside, full["RA"][m], full["Dec"][m], weights=full["w_des"][m]
        )
        e1_ref, e2_ref = pseudo_cl.get_shear_map(
            full["RA"][m],
            full["Dec"][m],
            full["e1"][m],
            full["e2"][m],
            full["w_des"][m],
            nside,
        )
        v_ref = pseudo_cl.get_variance_map(
            nside,
            full["RA"][m],
            full["Dec"][m],
            full["e1"][m],
            full["e2"][m],
            full["w_des"][m],
        )
        np.testing.assert_allclose(streamed[b]["n_gal"], ng_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(streamed[b]["e1"], e1_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(streamed[b]["e2"], e2_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(
            streamed[b]["variance"], v_ref, rtol=1e-13, atol=1e-14
        )


class _MockSurvey(SimpleNamespace):
    """Minimal Survey stub supporting dict-style recipe lookup."""

    def __getitem__(self, key):
        return getattr(self, key)


def test_measure_3x2pt_windows_matches_nmt_workspace():
    """Two-band NmtWorkspace windows and norms match full-resolution NmtWorkspace."""
    nmt = pytest.importorskip("pymaster")
    rng = np.random.default_rng(19)
    nside = 32
    npix = hp.nside2npix(nside)
    lmax = 64
    edges = np.array([8, 20, 36, 52, lmax + 1])
    B = np.zeros((len(edges) - 1, lmax + 1))
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        B[i, a:b] = 1.0 / (b - a)

    # Mix map-backed lens field (shared mask, Nw=0) and catalogue shear fields (Nw>0).
    mask_g = (rng.random(npix) < 0.45).astype(float)
    n_cat = 4000
    ra = rng.uniform(0.0, 360.0, n_cat)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_cat)))
    w = rng.uniform(0.5, 2.0, n_cat)
    e1, e2 = rng.normal(0.0, 0.25, n_cat), rng.normal(0.0, 0.25, n_cat)

    f_g0 = nmt.NmtField(mask_g, [rng.normal(size=npix)], lmax=lmax, lmax_mask=2 * lmax)
    f_g1 = nmt.NmtField(mask_g, [rng.normal(size=npix)], lmax=lmax, lmax_mask=2 * lmax)
    f_l0 = nmt.NmtFieldCatalog(
        [ra[:2000], dec[:2000]],
        w[:2000],
        [e1[:2000], e2[:2000]],
        lmax=lmax,
        lmax_mask=2 * lmax,
        spin=2,
        lonlat=True,
    )
    f_l1 = nmt.NmtFieldCatalog(
        [ra[2000:], dec[2000:]],
        w[2000:],
        [e1[2000:], e2[2000:]],
        lmax=lmax,
        lmax_mask=2 * lmax,
        spin=2,
        lonlat=True,
    )
    nmt_fields = {"g0": f_g0, "g1": f_g1, "l0": f_l0, "l1": f_l1}
    pairs = [("g0", "g0"), ("g0", "g1"), ("g0", "l0"), ("l0", "l0"), ("l0", "l1")]
    survey = _MockSurvey(
        fields=["g0", "g1", "l0", "l1"],
        pairs=pairs,
        lmax=lmax,
        binning=B,
    )

    op_fast, norm_fast = measure_3x2pt.windows(survey, nmt_fields)

    # Independent NmtWorkspace and mask-norm reference
    bins = nmt.NmtBin.from_lmax_linear(lmax, 1)
    for idx, (a, b) in enumerate(pairs):
        cl_m = hp.alm2cl(nmt_fields[a].get_mask_alms(), nmt_fields[b].get_mask_alms())
        if a == b and hasattr(nmt_fields[a], "Nw"):
            cl_m = cl_m - nmt_fields[a].Nw
        ell_m = np.arange(len(cl_m))
        norm_ref = float(np.sum((2 * ell_m + 1) * cl_m) / (4 * np.pi))
        np.testing.assert_allclose(norm_fast[idx], norm_ref, rtol=1e-13, atol=1e-15)
        wsp = nmt.NmtWorkspace.from_fields(nmt_fields[a], nmt_fields[b], bins)
        n_cl = 1 if (a[0] == "g" and b[0] == "g") else (2 if "g" in (a[0], b[0]) else 4)
        m_full = wsp.get_coupling_matrix().reshape(lmax + 1, n_cl, lmax + 1, n_cl)
        m_ee = m_full[:, 0, :, 0]
        op_ref = (B @ m_ee) / norm_ref
        np.testing.assert_allclose(op_fast[idx], op_ref, rtol=1e-12, atol=1e-13)


def test_measure_3x2pt_bin_indices_matches_boolean_masks():
    """Single-pass _bin_indices matches per-bin boolean indexing with out-of-range labels."""
    rng = np.random.default_rng(13)
    labels = rng.integers(-2, 7, size=5000)
    valid = rng.random(5000) < 0.8
    groups = measure_3x2pt._bin_indices(labels, 4, valid=valid)
    assert len(groups) == 4
    for b in range(4):
        expected = np.flatnonzero(valid & (labels == b))
        np.testing.assert_array_equal(groups[b], expected)


def test_cloe_covariance_gaussian_factored_matches_direct_formula():
    """Grouped-by-Xi factored iNKA matches the direct formula across threads and JAX import."""
    from sp_validation.cloe import covariance as cloe_cov

    rng = np.random.default_rng(29)
    lmax = 40
    edges = np.array([4, 12, 22, 32, lmax + 1])
    B = np.zeros((len(edges) - 1, lmax + 1))
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        B[i, a:b] = rng.uniform(0.5, 1.5, b - a)
        B[i] /= B[i].sum()

    fields = ["g0", "l0", "l1"]
    pairs = [
        ("g0", "g0"),
        ("g0", "l0"),
        ("g0", "l1"),
        ("l0", "l0"),
        ("l0", "l1"),
        ("l1", "l1"),
    ]
    survey = _MockSurvey(
        fields=fields,
        pairs=pairs,
        lmax=lmax,
        binning=B,
        edges=edges,
        noise={"g0": 1e-5, "l0": 2e-5, "l1": 3e-5},
    )

    npix = 256
    masks = {
        "g": rng.uniform(0.3, 1.0, npix),
        "l0": rng.uniform(0.3, 1.0, npix),
        "l1": rng.uniform(0.3, 1.0, npix),
        "vl0": rng.uniform(0.1, 0.5, npix) * 1e-4,
    }
    cl = np.stack(
        [
            1e-4 / (np.arange(lmax + 1) + 5.0) ** 1.5 * (1.0 + 0.2 * i)
            for i in range(len(pairs))
        ]
    )

    # Deterministic mock Couplings obeying NaMaster's M_{l1,l2}/(2*l2+1) symmetry.
    mats = {}
    two_l1 = (2 * np.arange(lmax + 1) + 1).astype(float)

    class _MockCouplings:
        def __call__(self, p, q, sa, sb):
            a_key, b_key = (p, sa), (q, sb)
            k = (a_key, b_key) if a_key <= b_key else (b_key, a_key)
            if k not in mats:
                seed = int.from_bytes(
                    hashlib.blake2b(repr(k).encode("ascii"), digest_size=4).digest(),
                    "little",
                )
                r = np.random.default_rng(seed)
                a = r.uniform(0.0, 1.0, (lmax + 1, lmax + 1))
                mats[k] = 0.5 * (a + a.T) * two_l1[None, :]
            return mats[k]

    couplings = _MockCouplings()
    cov_1 = cloe_cov.gaussian(
        survey, masks, cl, couplings, processes=1, noise_bias=survey.noise
    )
    # Verify thread-pool execution succeeds even when "jax" is in sys.modules.
    had_jax = "jax" in sys.modules
    if not had_jax:
        sys.modules["jax"] = SimpleNamespace()
    try:
        cov_4 = cloe_cov.gaussian(
            survey, masks, cl, couplings, processes=4, noise_bias=survey.noise
        )
    finally:
        if not had_jax:
            sys.modules.pop("jax", None)
    np.testing.assert_allclose(cov_4, cov_1, rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(cov_1, cov_1.T, rtol=1e-14, atol=1e-16)

    # Direct reference formula: 0.5 / (N_ab N_cd) * B @ [Xi * (u v^T + v u^T)] @ B^T
    mk = {f: "g" if f[0] == "g" else f for f in fields}
    mnames = sorted(set(mk.values()))
    means = {
        (a, b): float((masks[a] * masks[b]).mean()) for a in mnames for b in mnames
    }
    norm = {(a, b): means[mk[a], mk[b]] for a, b in pairs}
    index = {p: i for i, p in enumerate(pairs)}
    ell = np.arange(lmax + 1)
    lo, hi = int(edges[0]), int(edges[-1])
    B_sub = B[:, lo:hi]
    inv_2l1 = 1.0 / (2 * ell[lo:hi] + 1)
    legs = {}
    for a in fields:
        for c in fields:
            sp = cl[index[(a, c)] if (a, c) in index else index[(c, a)]]
            m = couplings(
                (mk[a],), (mk[c],), 2 if a[0] == "l" else 0, 2 if c[0] == "l" else 0
            )
            u = m @ sp / means[mk[a], mk[c]]
            win = tuple(sorted((mk[a], mk[c])))
            k_spin = 2 if a[0] == "l" and c[0] == "l" else 0
            legs[a, c] = [(win, k_spin, u[lo:hi])]
            if a == c and "v" + a in masks:
                legs[a, c].append((("v" + a,), k_spin, np.ones(hi - lo)))
            elif a == c:
                legs[a, c] = [(win, k_spin, (u + survey.noise[a])[lo:hi])]

    n, k = len(pairs), len(B)
    cov_ref = np.zeros((n, k, n, k))
    for i, (a, b) in enumerate(pairs):
        for j, (c, d) in enumerate(pairs):
            acc = np.zeros((k, k))
            for p, q in ((a, c), (b, d)), ((a, d), (b, c)):
                for wp, sp_p, u in legs[p]:
                    for wq, sp_q, v in legs[q]:
                        (w1, s1), (w2, s2) = (
                            ((wp, sp_p), (wq, sp_q))
                            if (wp, sp_p) <= (wq, sp_q)
                            else ((wq, sp_q), (wp, sp_p))
                        )
                        xi = couplings(w1, w2, s1, s2)[lo:hi, lo:hi] * inv_2l1[None, :]
                        acc += (
                            B_sub @ (xi * (np.outer(u, v) + np.outer(v, u))) @ B_sub.T
                        )
            cov_ref[i, :, j, :] = 0.5 * acc / (norm[a, b] * norm[c, d])
    np.testing.assert_allclose(
        cov_1, cov_ref.reshape(n * k, n * k), rtol=1e-13, atol=1e-16
    )


def test_cloe_covariance_catalogue_masks_matches_ring_reference():
    """Single-ang2pix NESTED catalogue_masks matches two-ang2pix RING reference."""
    pytest.importorskip("pymaster")
    from sp_validation.cloe import covariance as cloe_cov

    rng = np.random.default_rng(41)
    nside = 64
    coarse = 16
    npix = hp.nside2npix(nside)
    footprint = (rng.random(npix) < 0.4).astype(float)
    lens_mask = (rng.random(npix) < 0.45).astype(float)
    n_gal = 8000
    sources = {
        "ra": rng.uniform(0.0, 360.0, n_gal),
        "dec": np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_gal))),
        "e1": rng.normal(0.0, 0.25, n_gal),
        "e2": rng.normal(0.0, 0.25, n_gal),
        "w": rng.uniform(0.5, 4.0, n_gal),
        "bin": rng.integers(0, 2, size=n_gal),
    }
    survey = _MockSurvey(
        n_source=2,
        n_lens=1,
        fields=["g0", "l0", "l1"],
        pairs=[("g0", "g0"), ("g0", "l0"), ("l0", "l0"), ("l0", "l1"), ("l1", "l1")],
        lmax=64,
        variance=lambda f: 0.25 if f[0] == "l" else 1.0,
        density=lambda f: 1e7,
        masks=lambda ns: {"g": lens_mask.copy(), "l": footprint.copy()},
    )
    masks, noise, norm, shot = cloe_cov.catalogue_masks(
        survey, sources, lens_mask, nside=nside, coarse=coarse
    )

    # Independent RING reference
    pixarea = hp.nside2pixarea(nside)
    area_c = hp.ud_grade(footprint, coarse) * hp.nside2pixarea(coarse)
    safe_area = np.where(area_c > 0, area_c, 1.0)
    for i in range(2):
        m = sources["bin"] == i
        pc = hp.ang2pix(coarse, sources["ra"][m], sources["dec"][m], lonlat=True)
        dens = np.bincount(pc, sources["w"][m], minlength=len(area_c)) / safe_area
        l_ref = footprint * hp.ud_grade(dens, nside)
        np.testing.assert_allclose(masks[f"l{i}"], l_ref, rtol=1e-13, atol=1e-14)
        pf = hp.ang2pix(nside, sources["ra"][m], sources["dec"][m], lonlat=True)
        v = (
            0.5
            * (sources["w"][m] ** 2)
            * (sources["e1"][m] ** 2 + sources["e2"][m] ** 2)
        )
        vl_ref = np.bincount(pf, v, minlength=npix) / pixarea
        np.testing.assert_allclose(masks[f"vl{i}"], vl_ref, rtol=1e-13, atol=1e-14)
        shot_ref = float(np.sum(v**2) / (4 * np.pi))
        np.testing.assert_allclose(shot[f"vl{i}"], shot_ref, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("n", [3, 4, 5, 16, 17, 100, 101])
@pytest.mark.parametrize("log_grid", [False, True])
def test_bmodes_simpson_weights_exact_parity(n, log_grid):
    """O(N) _simpson_weights matches scipy.integrate.simpson(eye(n), x=x, axis=1)."""
    from scipy.integrate import simpson

    x = np.geomspace(1.0, 250.0, n) if log_grid else np.linspace(0.5, 10.0, n)
    w_fast = b_modes._simpson_weights(x)
    w_ref = simpson(np.eye(n), x=x, axis=1)
    np.testing.assert_allclose(w_fast, w_ref, rtol=1e-12, atol=1e-12)


def test_bmodes_cached_operators_and_cosebis_kernel():
    """LRU-cached Pure E/B quadrature operator and COSEBIs kernel are deterministic."""
    edges = np.geomspace(1.0, 250.0, 61)
    op1 = b_modes._fixed_quadrature_operator(edges)
    op2 = b_modes._fixed_quadrature_operator(edges)
    assert op1 is op2

    k1 = b_modes._cosebis_kernel(2.0, 100.0, 5)
    k2 = b_modes._cosebis_kernel(2.0, 100.0, 5)
    assert k1 is k2


def test_correlation_process_gg_prebuilt_unpatched_parity():
    """process_gg with prebuilt unpatched catalogs is bit-identical to default."""
    treecorr = pytest.importorskip("treecorr")
    rng = np.random.default_rng(55)
    n = 1500
    ra1, dec1 = rng.uniform(0.0, 5.0, n), rng.uniform(0.0, 5.0, n)
    g1a, g2a = rng.normal(0.0, 0.25, n), rng.normal(0.0, 0.25, n)
    w1 = rng.uniform(0.5, 2.0, n)
    ra2, dec2 = rng.uniform(0.0, 5.0, n), rng.uniform(0.0, 5.0, n)
    g1b, g2b = rng.normal(0.0, 0.25, n), rng.normal(0.0, 0.25, n)
    w2 = rng.uniform(0.5, 2.0, n)

    base_p = treecorr.Catalog(
        ra=ra1,
        dec=dec1,
        g1=g1a,
        g2=g2a,
        w=w1,
        ra_units="deg",
        dec_units="deg",
        npatch=5,
    )
    cat2_p = treecorr.Catalog(
        ra=ra2,
        dec=dec2,
        g1=g1b,
        g2=g2b,
        w=w2,
        ra_units="deg",
        dec_units="deg",
        patch_centers=base_p.patch_centers,
    )
    cat1_u = treecorr.Catalog(
        ra=ra1, dec=dec1, g1=g1a, g2=g2a, w=w1, ra_units="deg", dec_units="deg"
    )
    cat2_u = treecorr.Catalog(
        ra=ra2, dec=dec2, g1=g1b, g2=g2b, w=w2, ra_units="deg", dec_units="deg"
    )
    cfg = {
        "min_sep": 1.0,
        "max_sep": 60.0,
        "nbins": 6,
        "sep_units": "arcmin",
        "var_method": "jackknife",
    }

    # Auto
    gg_ref = correlation.process_gg(cfg, base_p)
    gg_opt = correlation.process_gg(cfg, base_p, unpatched1=cat1_u)
    np.testing.assert_allclose(gg_opt.xip, gg_ref.xip, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(gg_opt.xim, gg_ref.xim, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(gg_opt.cov, gg_ref.cov, rtol=1e-13, atol=1e-16)

    # Cross
    gg_x_ref = correlation.process_gg(cfg, base_p, cat2_p)
    gg_x_opt = correlation.process_gg(
        cfg, base_p, cat2_p, unpatched1=cat1_u, unpatched2=cat2_u
    )
    np.testing.assert_allclose(gg_x_opt.xip, gg_x_ref.xip, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(gg_x_opt.xim, gg_x_ref.xim, rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(gg_x_opt.cov, gg_x_ref.cov, rtol=1e-13, atol=1e-16)


def test_rho_tau_catalogue_loader_in_memory_zero_temp_fits(tmp_path, monkeypatch):
    """_CatalogueLoader loads HATS directly into memory without temp FITS writes."""
    from astropy.table import Table

    from sp_validation import rho_tau

    temp_probe = tmp_path / "sys_tmp"
    temp_probe.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_probe))

    rng = np.random.default_rng(77)
    n = 400
    tables = [
        {
            "RA": rng.uniform(0.0, 10.0, n),
            "Dec": rng.uniform(0.0, 10.0, n),
            "e1": rng.normal(0.0, 0.2, n),
            "e2": rng.normal(0.0, 0.2, n),
            "w_des": rng.uniform(0.5, 2.0, n),
            "TOM_BIN_ID": rng.integers(0, 3, size=n, dtype=np.int16),
        }
    ]
    hats_dir = tmp_path / "shear_hats"
    _write_synthetic_hats(hats_dir, tables)
    info = {
        "patch_number": 5,
        "shear": {
            "path": str(hats_dir),
            "ra_col": "RA",
            "dec_col": "Dec",
            "e1_col": "e1",
            "e2_col": "e2",
            "w_col": "w_des",
            "tomo_bin_col": "TOM_BIN_ID",
            "full_sample": "union_of_bins",
        },
        "psf": {
            "path": str(hats_dir),
            "ra_col": "RA",
            "dec_col": "Dec",
            "e1_PSF_col": "e1",
            "e2_PSF_col": "e2",
            "e1_star_col": "e1",
            "e2_star_col": "e2",
            "PSF_size": "w_des",
            "star_size": "w_des",
        },
    }
    raw_union = tables[0]["TOM_BIN_ID"] > 0
    n_union = int(raw_union.sum())
    cal_shear = np.vstack(
        [rng.normal(0.0, 0.1, n_union), rng.normal(0.0, 0.1, n_union)]
    )
    mask_gal = rng.random(n_union) < 0.6
    params = rho_tau.get_params_rho_tau(info, calibrated=True)

    with rho_tau._CatalogueLoader(
        info, params, cal_shear, mask_gal=mask_gal, in_memory=True
    ) as load:
        assert load._temporary_directory is None
        tbl = load("shear")
        assert isinstance(tbl, Table)
        assert len(tbl) == int(mask_gal.sum())
        np.testing.assert_array_equal(tbl["e1"], cal_shear[0][mask_gal])
        np.testing.assert_array_equal(tbl["e2"], cal_shear[1][mask_gal])
        # Verify zero temporary FITS files or temp dirs written under TMPDIR.
        assert list(temp_probe.glob("**/*")) == []
        # Repeated call returns a fresh shallow Table backed by the same read-only buffers.
        tbl2 = load("shear")
        assert tbl2 is not tbl
        np.testing.assert_array_equal(tbl2["RA"], tbl["RA"])
        assert not tbl["RA"].flags.writeable


def test_device_selector_and_runtime_config(monkeypatch):
    """Canonical device selector and configure_jax_runtime set flags before backend init."""
    monkeypatch.delenv("SPV_DEVICE", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    monkeypatch.delenv("JAX_DEFAULT_MATMUL_PRECISION", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.setattr(device, "has_jax_gpu", lambda: False)
    assert device.resolve_device("auto") == "cpu"
    assert device.resolve_device("cpu") == "cpu"
    assert device.recommended_cloe_chunk("auto", nonlinear=False) == 64
    assert device.recommended_cloe_chunk("auto", nonlinear=True) == 32
    with pytest.raises(RuntimeError, match="no GPU"):
        device.resolve_device("gpu")
    with pytest.raises(ValueError, match="unknown device"):
        device.resolve_device("tpu")

    # Verify configure_jax_runtime sets env vars BEFORE probing has_jax_gpu().
    seen_env = {}

    def _probe_gpu():
        seen_env["prealloc"] = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
        seen_env["matmul"] = os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
        seen_env["xla_flags"] = os.environ.get("XLA_FLAGS")
        return True

    monkeypatch.setattr(device, "has_jax_gpu", _probe_gpu)
    assert device.configure_jax_runtime("auto", threads=4) == "gpu"
    assert seen_env["prealloc"] == "false"
    assert seen_env["matmul"] == "highest"
    assert "intra_op_parallelism_threads=4" in seen_env["xla_flags"]

    assert device.resolve_device("auto") == "gpu"
    assert device.resolve_device("cpu") == "cpu"
    assert device.recommended_cloe_chunk("auto", nonlinear=False) == 512
    assert device.recommended_cloe_chunk("auto", nonlinear=True) == 256

    monkeypatch.setenv("SPV_DEVICE", "cpu")
    assert device.resolve_device(None) == "cpu"
    assert device.configure_jax_runtime(None, threads=2) == "cpu"
    assert os.environ.get("JAX_PLATFORMS") == "cpu"
    assert "intra_op_parallelism_threads=2" in os.environ["XLA_FLAGS"]


def test_cloe_tatt_and_nlbias_deduplicated_fft_parity():
    """Deduplicated TATT and NonlinearBias FFT engines match un-deduplicated reference."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from sp_validation.cloe.nlbias import (
        _BIAS_PMAT,
        _NU,
        NonlinearBiasEngine,
        _g_m_vals,
        _gamsn,
    )
    from sp_validation.cloe.tatt import TATTEngine, _expand_j_terms

    k = np.geomspace(1e-4, 10.0, 200)
    # Smooth power-law + turnover mock linear spectrum
    p_lin = 1e4 * (k / 0.02) / (1.0 + (k / 0.02) ** 2) ** 1.8

    # TATT: compare include_bmodes=False against include_bmodes=True and full complex IFFT reference
    eng_full = TATTEngine(k, include_bmodes=True)
    eng_eonly = TATTEngine(k, include_bmodes=False)
    out_full = {name: np.asarray(v) for name, v in eng_full.kernels(p_lin).items()}
    out_eonly = {name: np.asarray(v) for name, v in eng_eonly.kernels(p_lin).items()}
    assert set(out_eonly) == {
        "A_0_0E",
        "C_0_0E",
        "A_0E_0E",
        "A_E2_E2",
        "A_0_E2",
        "B_0_E2",
        "D_0E_E2",
    }
    for name in out_eonly:
        np.testing.assert_allclose(
            out_eonly[name], out_full[name], rtol=1e-13, atol=1e-13
        )

    # Independent un-deduplicated reference for TATT (all 23 terms via full complex ifft)
    terms, comb = _expand_j_terms()
    p_ext = np.asarray(eng_full._extrapolate(p_lin))
    n_tot = eng_full._n_total
    omega = 2.0 * np.pi / (n_tot * eng_full.dl)
    m = np.arange(-n_tot // 2, n_tot // 2 + 1)
    n_l = 2 * m.size - 1
    ell = np.arange(-n_l // 2 + 1, n_l // 2 + 1)
    q_m = -0.5 + 1j * omega * m
    q_l = -0.5 - 1j * omega * ell
    ord_idx = np.concatenate([eng_full._l_pos, eng_full._l_neg])
    term_rows = []
    for alpha, beta, j1, j2, jk in terms:
        c_list = []
        for nu in (-2 - alpha, -2 - beta):
            pb = np.pad(
                p_ext * eng_full.k_ext ** (-float(nu)),
                (eng_full._n_pad, eng_full._n_pad),
            )
            cp = np.fft.rfft(pb)
            cm = np.concatenate([np.conj(cp[1:])[::-1], cp]) / n_tot * eng_full._c_win
            c_list.append(cm)
        u1 = np.fft.fft(c_list[0] * _g_m_vals(j1 + 0.5, q_m), n=eng_full._conv_fft_len)
        u2 = np.fft.fft(c_list[1] * _g_m_vals(j2 + 0.5, q_m), n=eng_full._conv_fft_len)
        cl = np.fft.ifft(u1 * u2)[:n_l] * _g_m_vals(jk + 0.5, q_l)
        ak = np.real(np.fft.ifft(cl[ord_idx]) * len(ord_idx))
        term_rows.append(ak[::2][eng_full._pad_slice][eng_full._ext_slice] / k)
    ref_stacked = comb @ np.stack(term_rows)
    for idx, key in enumerate(
        (
            "A_0_0E",
            "A_0E_0E",
            "A_E2_E2",
            "A_0_E2",
            "D_0E_E2",
            "A_0B_0B",
            "A_B2_B2",
            "D_0B_B2",
        )
    ):
        np.testing.assert_allclose(
            out_full[key], ref_stacked[idx], rtol=1e-11, atol=1e-11
        )

    # NonlinearBiasEngine parity against full complex IFFT over all 5 rows
    nl_eng = NonlinearBiasEngine(k)
    nl_out = {name: np.asarray(v) for name, v in nl_eng.kernels(p_lin).items()}
    p_ext_nl = np.asarray(nl_eng._extrapolate(p_lin))
    pb_nl = np.pad(p_ext_nl * nl_eng.k_ext ** (-_NU), (nl_eng._n_pad, nl_eng._n_pad))
    cp_nl = np.fft.rfft(pb_nl)
    cp_nl[-1] *= 0.5
    cm_nl = (
        np.concatenate([np.conj(cp_nl[1:])[::-1], cp_nl])
        / nl_eng._n_total
        * nl_eng._c_win
    )
    omega_nl = 2.0 * np.pi / (nl_eng._n_total * nl_eng.dl)
    m_nl = np.arange(-nl_eng._n_total // 2, nl_eng._n_total // 2 + 1)
    n_l_nl = 2 * m_nl.size - 1
    ell_nl = np.arange(-n_l_nl // 2 + 1, n_l_nl // 2 + 1)
    ord_nl = np.concatenate([nl_eng._l_pos, nl_eng._l_neg])
    mat_ref = []
    for i in range(_BIAS_PMAT.shape[0]):
        alpha, beta, l_bes = _BIAS_PMAT[i]
        p_i = -5.0 - 2.0 * _NU - alpha - beta
        gm = _g_m_vals(l_bes + 0.5, 1.5 + _NU + alpha + 1j * omega_nl * m_nl)
        gn = _g_m_vals(l_bes + 0.5, 1.5 + _NU + beta + 1j * omega_nl * m_nl)
        u1 = np.fft.fft(cm_nl * gm, n=nl_eng._conv_fft_len)
        u2 = np.fft.fft(cm_nl * gn, n=nl_eng._conv_fft_len)
        hl = _gamsn(p_i + 1.0 - 1j * omega_nl * ell_nl) * np.exp(
            1j * omega_nl * ell_nl * np.log(2.0)
        )
        cl = np.fft.ifft(u1 * u2)[:n_l_nl] * hl
        ak = np.real(np.fft.ifft(cl[ord_nl]) * len(ord_nl))
        pf = ((-1.0) ** l_bes) / (np.pi**2) * (2.0 ** (2.0 + 2.0 * _NU + alpha + beta))
        mat_ref.append((ak[::2] * pf * nl_eng.k_pad ** (-p_i - 2.0))[nl_eng._pad_slice])
    sl = nl_eng._ext_slice
    m0, m1, m2, m4, m5 = mat_ref
    np.testing.assert_allclose(
        nl_out["Pd1d2"],
        (2.0 * (17.0 / 21.0 * m0 + m4 + 4.0 / 21.0 * m1))[sl],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(nl_out["Pd2d2"], (2.0 * m0)[sl], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        nl_out["Pd1s2"],
        (
            2.0
            * (
                8.0 / 315.0 * m0
                + 4.0 / 15.0 * m4
                + 254.0 / 441.0 * m1
                + 2.0 / 5.0 * m5
                + 16.0 / 245.0 * m2
            )
        )[sl],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        nl_out["Pd2s2"], (2.0 * (2.0 / 3.0 * m1))[sl], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        nl_out["Ps2s2"],
        (2.0 * (4.0 / 45.0 * m0 + 8.0 / 63.0 * m1 + 8.0 / 35.0 * m2))[sl],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("limber_precision", ["double", "mixed"])
def test_cloe_fused_limber_matches_angular_two_point(limber_precision):
    """Fused single-GEMM CloeTheory._project matches cloelib.AngularTwoPoint across 3x2pt+mag."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)
    from cloelib.observables.photo import PositionsTracer, ShearTracer
    from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

    from sp_validation.cloe.data import Block, DataVector
    from sp_validation.cloe.likelihood import Likelihood
    from sp_validation.cloe.theory import CloeTheory, _make_background

    assert jax.config.jax_default_matmul_precision == "highest"

    z = np.linspace(0.0, 2.0, 121)
    nz = {}
    for name, mu in (("G0", 0.35), ("G1", 0.55), ("L0", 0.50), ("L1", 0.90)):
        p = np.exp(-0.5 * ((z - mu) / 0.12) ** 2)
        nz[name] = (z, p / np.trapezoid(p, z))

    lmax = 400
    op = np.zeros((3, lmax + 1))
    for i, (a, b) in enumerate([(20, 100), (100, 220), (220, 380)]):
        op[i, a:b] = 1.0 / (b - a)
    blocks = [
        Block("cl_gg", [("G0", "G0"), ("G0", "G1"), ("G1", "G1")], op),
        Block("cl_gl", [("G0", "L0"), ("G1", "L1")], op),
        Block("cl_ee", [("L0", "L0"), ("L0", "L1"), ("L1", "L1")], op),
    ]
    n_pts = sum(len(b.pairs) * 3 for b in blocks)
    dv = DataVector(
        blocks,
        nz,
        data=np.zeros(n_pts),
        cov=np.eye(n_pts) * 1e-14,
        engine="cosmopower_mead2020_feedback",
        magnification=True,
    )
    params = {
        "omch2": 0.12,
        "ombh2": 0.0224,
        "h": 0.674,
        "n_s": 0.965,
        "m_nu": 0.06,
        "logA": 3.044,
        "HMCode_logT_AGN": 7.8,
        "A_IA": 0.5,
        "eta_IA": 0.3,
        "bias_0": 1.3,
        "bias_1": 1.6,
        "mag_slope_0": 0.6,
        "mag_slope_1": 0.8,
        "m_0": 0.01,
        "m_1": -0.02,
    }
    th = CloeTheory(dv, limber_precision=limber_precision)

    def get_p(k, default=np.nan):
        return jnp.asarray(params.get(k, default), dtype=float)

    cls_fused, _ = th.spectra(get_p)
    cls_fused = np.asarray(cls_fused)

    # Independent AngularTwoPoint reference
    cosmo = th.cosmology(get_p)
    bg = _make_background(cosmo, th.m_nu)
    pert = th._make_perturbations(bg, cosmo)
    nz_eval, _ = th.nz_model.evaluate(get_p)
    pos = {
        "b1_photo_bin0": jnp.asarray(1.3),
        "b1_photo_bin1": jnp.asarray(1.6),
        "dz_pos_1": 0.0,
        "width_pos_1": 1.0,
        "magnification_bias_1": 0.0,
        "dz_pos_2": 0.0,
        "width_pos_2": 1.0,
        "magnification_bias_2": 0.0,
    }
    mag = dict(
        pos,
        b1_photo_bin0=0.0,
        b1_photo_bin1=0.0,
        magnification_bias_1=5.0 * 0.6 - 2.0,
        magnification_bias_2=5.0 * 0.8 - 2.0,
    )
    she = {
        "AIA": 0.5,
        "CIA": th.c1_rho_crit,
        "EtaIA": 0.3,
        "z0IA": th.ia_z_pivot,
        "multiplicative_bias_1": 0.01,
        "dz_shear_1": 0.0,
        "width_shear_1": 1.0,
        "multiplicative_bias_2": -0.02,
        "dz_shear_2": 0.0,
        "width_shear_2": 1.0,
    }
    t_g = PositionsTracer(pert, nz_eval[jnp.asarray(th._g_idx)], th.z, "per_bin", pos)
    t_m = PositionsTracer(pert, nz_eval[jnp.asarray(th._g_idx)], th.z, "per_bin", mag)
    t_l = ShearTracer(pert, nz_eval[jnp.asarray(th._l_idx)], th.z, she, ia_model="NLA")
    ells = jnp.asarray(th.ells)

    def a2p(a, b):
        return np.asarray(AngularTwoPoint(a, b).get_Cl_tensor(ells, 0, pert.k))

    kappa = np.asarray(ells * (ells + 1.0) / (ells + 0.5) ** 2)[:, None, None]
    gg = (
        a2p(t_g, t_g)
        + a2p(t_m, t_g) * kappa
        + a2p(t_g, t_m) * kappa
        + a2p(t_m, t_m) * (kappa**2)
    )
    gl = a2p(t_g, t_l) + a2p(t_m, t_l) * kappa
    ll = a2p(t_l, t_l)
    ref_slots = []
    for fam, i, j in th._slots:
        ref_slots.append({"GG": gg, "GL": gl, "LL": ll}[fam][:, i, j])
    cls_ref = np.stack(ref_slots)

    tol = 1e-13 if limber_precision == "double" else 1e-5
    np.testing.assert_allclose(cls_fused, cls_ref, rtol=tol, atol=1e-18)

    # Also verify batched_loglike(chunk="auto") and nonlinear_bias + TATT autodiff.
    if limber_precision == "double":
        fixed = {k: v for k, v in params.items() if k != "logA"}
        lik = Likelihood(dv, ["logA"], fixed=fixed)
        pts = jnp.asarray([[2.95], [3.044], [3.12]], dtype=float)
        ll_auto, _ = lik.batched_loglike(chunk="auto")(pts)
        ll_one, _ = lik.batched_loglike(chunk=1)(pts)
        np.testing.assert_allclose(
            np.asarray(ll_auto), np.asarray(ll_one), rtol=1e-13, atol=1e-13
        )

        dv_nl = DataVector(
            blocks,
            nz,
            data=np.zeros(n_pts),
            cov=np.eye(n_pts) * 1e-14,
            engine="cosmopower_mead2020_feedback",
            magnification=True,
            nonlinear_bias=True,
            nlbias_coevolution=True,
            ia_model="TATT",
        )
        p_nl = {
            **params,
            "A2_IA": 0.25,
            "eta2_IA": 0.1,
            "b_TA": 0.6,
            "b2_0": 0.15,
            "b2_1": 0.2,
        }
        fixed_nl = {k: v for k, v in p_nl.items() if k != "logA"}
        lik_nl = Likelihood(dv_nl, ["logA"], fixed=fixed_nl)
        th0_nl = jnp.asarray([3.044], dtype=float)
        val_nl = float(lik_nl.loglike(th0_nl))
        grad_nl = np.asarray(jax.jit(jax.grad(lik_nl.loglike))(th0_nl))
        assert (
            np.isfinite(val_nl)
            and np.all(np.isfinite(grad_nl))
            and abs(float(grad_nl[0])) > 0.0
        )
