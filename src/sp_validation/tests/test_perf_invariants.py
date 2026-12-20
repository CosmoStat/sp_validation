"""Regression and invariance tests for catalogue memory/runtime optimizations."""

import healpy as hp
import numpy as np
import pytest

from sp_validation import pseudo_cl, response
from sp_validation.dashboard import catalogue_diagnostics as diag


def test_partition_map_distinguishes_same_npix_across_orders(tmp_path):
    """Mixed-order HATS partitions with identical Npix names must not collide."""
    p4 = tmp_path / "dataset" / "Norder=4" / "Dir=0" / "Npix=100.parquet"
    p5 = tmp_path / "dataset" / "Norder=5" / "Dir=0" / "Npix=100.parquet"
    for p in (p4, p5):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")

    pmap = diag._partition_map(tmp_path)
    assert len(pmap) == 2
    assert pmap[("Norder=4", "Npix=100.parquet")] == p4
    assert pmap[("Norder=5", "Npix=100.parquet")] == p5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_direct_and_unique_pix_maps_match_exactly(seed):
    """Direct O(N) bincount maps match the precomputed unique_pix/idx_rep path."""
    rng = np.random.default_rng(seed)
    n = 20_000
    nside = 32
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    e1 = rng.normal(0.0, 0.25, n)
    e2 = rng.normal(0.0, 0.25, n)
    w = rng.uniform(0.5, 5.0, n)

    upix, idx, irep = pseudo_cl.get_pixels(ra, dec, nside)
    ng_direct = pseudo_cl.get_n_gal_map(nside, ra, dec, weights=w)
    ng_cached = pseudo_cl.get_n_gal_map(
        nside, ra, dec, weights=w, unique_pix=upix, idx=idx, idx_rep=irep
    )
    np.testing.assert_allclose(ng_direct, ng_cached, rtol=1e-14, atol=1e-14)

    e1_d, e2_d = pseudo_cl.get_shear_map(ra, dec, e1, e2, w, nside)
    e1_c, e2_c = pseudo_cl.get_shear_map(
        ra, dec, e1, e2, w, nside, unique_pix=upix, idx=idx, idx_rep=irep
    )
    np.testing.assert_allclose(e1_d, e1_c, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(e2_d, e2_c, rtol=1e-14, atol=1e-14)

    v_d = pseudo_cl.get_variance_map(nside, ra, dec, e1, e2, w)
    v_c = pseudo_cl.get_variance_map(
        nside, ra, dec, e1, e2, w, unique_pix=upix, idx=idx, idx_rep=irep
    )
    np.testing.assert_allclose(v_d, v_c, rtol=1e-14, atol=1e-14)


def test_float32_footprint_degrade_is_exact_for_binary_mask():
    """Averaging a 0/1 mask over 256 subpixels is exact in float32."""
    rng = np.random.default_rng(42)
    nside_hi, nside_lo = (
        256,
        16,
    )  # (256/16)^2 = 256 subpixels, exact same ratio as 4096->256
    raw = (rng.random(hp.nside2npix(nside_hi)) < 0.35).astype(np.uint8)
    f64 = hp.ud_grade(
        raw.astype(np.float64), nside_lo, order_in="RING", order_out="RING"
    )
    f32 = hp.ud_grade(
        raw.astype(np.float32), nside_lo, order_in="RING", order_out="RING"
    ).astype(np.float64)
    np.testing.assert_array_equal(f32, f64)


def test_response_accumulate_accepts_column_mapping_and_matches_structured():
    """response.accumulate produces identical Sums for dict vs structured array."""
    rng = np.random.default_rng(11)
    n = 4_000
    suffixes = ("NOSHEAR", "1P", "1M", "2P", "2M")
    cols = {}
    for s in suffixes:
        cols[f"NGMIX_G1_{s}"] = rng.normal(0.0, 0.25, n).astype(np.float32)
        cols[f"NGMIX_G2_{s}"] = rng.normal(0.0, 0.25, n).astype(np.float32)
        cols[f"NGMIX_FLUX_{s}"] = rng.lognormal(4.5, 0.5, n).astype(np.float32)
        cols[f"NGMIX_FLUX_ERR_{s}"] = np.full(n, 2.0, dtype=np.float32)
        cols[f"NGMIX_T_{s}"] = rng.lognormal(-1.0, 0.4, n).astype(np.float32)
        cols[f"NGMIX_T_PSF_RECONV_{s}"] = np.full(n, 0.2, dtype=np.float32)
        cols[f"NGMIX_FLAGS_{s}"] = (rng.random(n) < 0.05).astype(np.int16)
        cols[f"NGMIX_G1_ERR_{s}"] = rng.uniform(0.01, 0.05, n).astype(np.float32)
        cols[f"NGMIX_G2_ERR_{s}"] = rng.uniform(0.01, 0.05, n).astype(np.float32)
    struct = np.empty(n, dtype=[(k, v.dtype) for k, v in cols.items()])
    for k, v in cols.items():
        struct[k] = v

    cuts = response.Cuts(10.0, 500.0, 0.5, 10.0, True)
    edges = response.table_edges(cuts, 8)
    pre = rng.random(n) < 0.7
    groups = rng.integers(0, 5, size=n)

    for sigma_e in (None, 0.26):
        s_dict = response.accumulate(
            cols, cuts, edges, preselection=pre, groups=groups, sigma_e=sigma_e
        )
        s_arr = response.accumulate(
            struct, cuts, edges, preselection=pre, groups=groups, sigma_e=sigma_e
        )
        for k in s_dict.arrays:
            np.testing.assert_allclose(s_dict.arrays[k], s_arr.arrays[k], rtol=1e-14)


def test_cloe_loglike_gradient_finite_outside_emulator_box():
    """Out-of-box and NaN-producing rejected points yield finite zero gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from sp_validation.cloe.data import Block, DataVector
    from sp_validation.cloe.likelihood import Likelihood

    z = np.linspace(0.0, 2.0, 101)
    p = np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2)
    p /= np.trapezoid(p, z)
    lmax = 512
    op = np.zeros((4, lmax + 1))
    for i, (a, b) in enumerate([(20, 80), (80, 180), (180, 320), (320, 500)]):
        op[i, a:b] = 1.0 / (b - a)
    dv = DataVector(
        [Block("cl_ee", [("L0", "L0")], op)],
        {"L0": (z, p)},
        data=np.zeros(4),
        cov=np.eye(4) * 1e-16,
        engine="cosmopower_mead2020_feedback",
    )
    lik = Likelihood(
        dv,
        ["S8"],
        fixed={
            "omch2": 0.12,
            "ombh2": 0.0224,
            "h": 0.674,
            "n_s": 0.965,
            "m_nu": 0.06,
            "HMCode_logT_AGN": 7.8,
            "A_IA": 0.0,
            "eta_IA": 0.0,
        },
    )
    grad_fn = jax.jit(jax.grad(lik.loglike))
    # Out-of-box finite point and negative S8 (produces NaN in log(target/sigma))
    for bad_s8 in (3.5, -0.5):
        g_out = np.asarray(grad_fn(jnp.asarray([bad_s8])))
        assert np.all(np.isfinite(g_out))
        np.testing.assert_allclose(g_out, 0.0, atol=0.0)
    # In-box point matches direct -0.5 * chi2 analytic gradient bit-for-bit
    s8_0 = jnp.asarray([0.80])
    g_in = np.asarray(grad_fn(s8_0))
    g_direct = np.asarray(
        jax.jit(jax.grad(lambda t: -0.5 * lik._chi2_with_status(t)[0]))(s8_0)
    )
    assert np.all(np.isfinite(g_in)) and abs(float(g_in[0])) > 0.0
    np.testing.assert_allclose(g_in, g_direct, rtol=1e-13, atol=0.0)


def test_cloe_predict_cl_cache_and_in_emulator_box():
    """Cached predict_cl matches full derived mode and reuses compiled bundle."""
    pytest.importorskip("jax")
    from sp_validation.cloe import theory as cloe_theory

    z = np.linspace(0.0, 2.0, 101)
    p = np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2)
    p /= np.trapezoid(p, z)
    nz = {"L0": (z, p)}
    base = {
        "S8": 0.80,
        "omch2": 0.12,
        "ombh2": 0.0224,
        "h": 0.674,
        "n_s": 0.965,
        "m_nu": 0.06,
        "HMCode_logT_AGN": 7.8,
        "A_IA": 0.5,
        "eta_IA": 0.0,
    }
    assert cloe_theory.in_emulator_box(base) is True
    assert cloe_theory.in_emulator_box({**base, "S8": 2.5}) is False

    cl_full, derived = cloe_theory.predict_cl(
        base, [("L0", "L0")], nz, 256, return_derived=True
    )
    cl_fast, empty = cloe_theory.predict_cl(
        base, [("L0", "L0")], nz, 256, return_derived=False
    )
    assert empty == {}
    assert "sigma8" in derived
    np.testing.assert_allclose(cl_fast, cl_full, rtol=1e-13, atol=0.0)

    # Second cosmology hits the same cached compiled bundle and shifts amplitude
    cl_hi, _ = cloe_theory.predict_cl(
        {**base, "S8": 0.85}, [("L0", "L0")], nz, 256, return_derived=False
    )
    assert float(cl_hi.sum()) > float(cl_full.sum())


def test_cloe_xi_points_cache_parity():
    """xi_points returns identical operator matrices on repeated calls."""
    from types import SimpleNamespace

    from sp_validation.cloe import operators

    pts = [
        SimpleNamespace(tags={"theta": t, "theta_nom": t})
        for t in (2.0, 5.0, 12.0, 30.0)
    ]
    a = operators.xi_points("xip", pts, 512, "hankel")
    b = operators.xi_points("xip", pts, 512, "hankel")
    np.testing.assert_array_equal(a, b)


def test_hats_metadata_fast_path_and_read_columns_parity(tmp_path):
    """Single-file _metadata HATS open and read_columns match structured read."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sp_validation import io

    ds = tmp_path / "dataset"
    part_dir = ds / "Norder=5" / "Dir=0"
    part_dir.mkdir(parents=True)
    (tmp_path / "hats.properties").write_text("hats_npix_suffix=.parquet\n")
    (tmp_path / "partition_info.csv").write_text("Norder,Npix\n5,10\n5,11\n")

    t1 = pa.table({"RA": [1.0, 2.0, 3.0], "Dec": [0.1, 0.2, 0.3], "ID": [10, 20, 30]})
    t2 = pa.table({"RA": [4.0, 5.0], "Dec": [0.4, 0.5], "ID": [40, 50]})
    p1 = part_dir / "Npix=10.parquet"
    p2 = part_dir / "Npix=11.parquet"
    meta_list = []
    pq.write_table(t1, p1, metadata_collector=meta_list)
    meta_list[-1].set_file_path("Norder=5/Dir=0/Npix=10.parquet")
    pq.write_table(t2, p2, metadata_collector=meta_list)
    meta_list[-1].set_file_path("Norder=5/Dir=0/Npix=11.parquet")
    pq.write_metadata(t1.schema, ds / "_common_metadata")
    combined = meta_list[0]
    for m in meta_list[1:]:
        combined.append_row_groups(m)
    combined.write_metadata_file(ds / "_metadata")

    with io.Catalogue(tmp_path) as cat:
        struct = cat.read(["RA", "Dec", "ID"])
        cols = cat.read_columns(["RA", "Dec", "ID"])
    for k in ("RA", "Dec", "ID"):
        np.testing.assert_array_equal(cols[k], struct[k])
    assert len(struct) == 5
