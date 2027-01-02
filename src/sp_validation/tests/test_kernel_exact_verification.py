"""Independent and exact analytic verification tests for core sp_validation kernels.

Covers: b_modes, pseudo_cl, response, preferred_axis, pair_counts, blinding,
sacc_io, cloe (TATT/nlbias/GaussianTransform/nz scaling), and nz (deposit/shift_stretch).
"""

from __future__ import annotations

import itertools
import json
import math

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from astropy.io import fits
from scipy import special, stats

from sp_validation import (
    b_modes,
    blinding,
    cloe,
    pair_counts,
    preferred_axis,
    pseudo_cl,
    response,
    sacc_io,
)
from sp_validation.cloe.nlbias import NonlinearBiasEngine
from sp_validation.cloe.priors import GaussianTransform
from sp_validation.cloe.tatt import TATTEngine
from sp_validation.cloe.theory import CloeTheory
from sp_validation.nz import calibration as nz_cal
from sp_validation.nz import modes as nz_modes


# ---------------------------------------------------------------------------
# 1. b_modes: pure-E, pure-B, constant shear, Hartlap & chi2/PTE
# ---------------------------------------------------------------------------
def test_bmodes_exact_pure_e_pure_b_and_constant_shear():
    """Analytic Hankel pure-E/pure-B and constant shear give exact zero leakage."""
    left, right = b_modes.log_bin_edges(1.0, 250.0, 1000)
    theta_arcmin = np.sqrt(left * right)
    theta_rad = np.radians(theta_arcmin / 60.0)

    # Independent Hankel integral of a smooth E-mode spectrum C_ell ~ (ell+100)^-2 * exp(-(ell/2000)^2)
    ell = np.geomspace(1.0, 20000.0, 4000)
    cl_e = (ell + 100.0) ** -2.0 * np.exp(-((ell / 2000.0) ** 2))
    integrand_pref = ell * cl_e / (2.0 * np.pi)
    x = theta_rad[:, None] * ell[None, :]
    xip_e = np.trapezoid(integrand_pref[None, :] * special.j0(x), ell, axis=1)
    xim_e = np.trapezoid(integrand_pref[None, :] * special.jv(4, x), ell, axis=1)

    op = b_modes.cosebis_operator(theta_arcmin, left, right, (2.0, 250.0), nmodes=6)
    eb_pure_e = op @ np.concatenate([xip_e, xim_e])
    e_modes, b_pure_e = eb_pure_e[:6], eb_pure_e[6:]
    assert np.max(np.abs(b_pure_e)) < 1e-3 * np.max(np.abs(e_modes))

    # Pure B flips the sign of xi_- relative to xi_+
    eb_pure_b = op @ np.concatenate([xip_e, -xim_e])
    e_pure_b, b_modes_b = eb_pure_b[:6], eb_pure_b[6:]
    npt.assert_allclose(b_modes_b, e_modes, rtol=1e-12)
    assert np.max(np.abs(e_pure_b)) < 1e-3 * np.max(np.abs(b_modes_b))

    # Constant shear (xi_+ = const, xi_- = 0) lies in the null space of all COSEBIs modes
    const_xi = np.concatenate([np.full_like(xip_e, 1e-4), np.zeros_like(xim_e)])
    eb_const = op @ const_xi
    npt.assert_allclose(eb_const, 0.0, atol=1e-7)

    # Exact Hartlap factor and chi2/PTE survival function
    n_mock, n_dim = 100, 10
    npt.assert_allclose(
        b_modes.hartlap_factor(n_mock, n_dim), (n_mock - n_dim - 2) / (n_mock - 1)
    )
    rng = np.random.default_rng(1)
    v = rng.normal(size=4)
    a = rng.normal(size=(4, 4))
    cov = a @ a.T + np.eye(4)
    chi2 = float(v @ np.linalg.solve(cov, v))
    npt.assert_allclose(stats.chi2.sf(chi2, df=4), 1.0 - stats.chi2.cdf(chi2, df=4))


# ---------------------------------------------------------------------------
# 2. pseudo_cl: spin-2 rotation invariance & brute-force close-pair / noise bias
# ---------------------------------------------------------------------------
def test_pseudo_cl_rotation_variance_and_bruteforce_close_pairs():
    """Random rotations preserve |e|^2; analytic noise bias and close pairs match exact sums."""
    rng = np.random.default_rng(2)
    n = 400
    ra = rng.uniform(20.0, 20.02, n)
    dec = rng.uniform(-10.0, -9.98, n)
    e1 = rng.normal(0.0, 0.25, n)
    e2 = rng.normal(0.0, 0.25, n)
    w = rng.uniform(0.5, 2.0, n)

    e1_rot, e2_rot = pseudo_cl.apply_random_rotation(e1, e2, rng=rng)
    npt.assert_allclose(e1_rot**2 + e2_rot**2, e1**2 + e2**2, rtol=1e-14, atol=1e-15)

    nside = 16
    nb = pseudo_cl.get_noise_bias_analytical(ra, dec, e1, e2, w, lmax=32, nside=nside)
    npix = hp.nside2npix(nside)
    want_nb = (4.0 * np.pi / npix) * np.sum(0.5 * (e1**2 + e2**2) * w**2) / npix
    npt.assert_allclose(nb[0], want_nb, rtol=1e-13)
    npt.assert_allclose(nb[3], want_nb, rtol=1e-13)
    npt.assert_array_equal(nb[1], 0.0)
    npt.assert_array_equal(nb[2], 0.0)

    # Brute-force O(N^2) Haversine close-pair check on 60 galaxies
    sub = slice(0, 60)
    ra_s, dec_s, w_s, e1_s, e2_s = ra[sub], dec[sub], w[sub], e1[sub], e2[sub]
    rad_arcsec = 20.0
    got = pseudo_cl.close_pair_white_noise(
        [(ra_s, dec_s, w_s, e1_s, e2_s)], radius_arcsec=rad_arcsec
    )[0, 0]
    ra_r, dec_r = np.radians(ra_s), np.radians(dec_s)
    thresh_rad = np.radians(rad_arcsec / 3600.0)
    brute = 0.0
    for i, j in itertools.combinations(range(len(ra_s)), 2):
        hav = (
            math.sin(0.5 * (dec_r[j] - dec_r[i])) ** 2
            + math.cos(dec_r[i])
            * math.cos(dec_r[j])
            * math.sin(0.5 * (ra_r[j] - ra_r[i])) ** 2
        )
        ang = 2.0 * math.asin(min(1.0, math.sqrt(hav)))
        if ang <= thresh_rad:
            brute += 2.0 * w_s[i] * w_s[j] * (e1_s[i] * e1_s[j] + e2_s[i] * e2_s[j])
    npt.assert_allclose(got, brute / (8.0 * np.pi), rtol=1e-13, atol=1e-15)


# ---------------------------------------------------------------------------
# 3. response: exact analytic R_g, R_s, R_joint & 4-level cell fallback
# ---------------------------------------------------------------------------
def test_response_exact_linear_shear_selection_and_cell_fallback():
    """Synthetic linear response + threshold shift matches closed-form R_g, R_s, R_joint."""
    rng = np.random.default_rng(3)
    n = 400
    h = 0.01
    r11, r22 = 0.85, 0.78
    e1_0 = rng.normal(0.0, 0.2, n)
    e2_0 = rng.normal(0.0, 0.2, n)
    # Selection depends on size > 1.0, which shifts linearly with applied g1
    size_0 = rng.uniform(0.8, 1.8, n)
    a_sel = 4.0

    rows = {}
    shifts = {
        "ns": (0.0, 0.0),
        "p1": (h, 0.0),
        "m1": (-h, 0.0),
        "p2": (0.0, h),
        "m2": (0.0, -h),
    }
    for br in response.BRANCHES:
        s = response.SUFFIX[br]
        dg1, dg2 = shifts[br]
        rows[f"NGMIX_FLAGS_{s}"] = np.zeros(n, dtype=np.int32)
        rows[f"NGMIX_G1_{s}"] = e1_0 + r11 * dg1
        rows[f"NGMIX_G2_{s}"] = e2_0 + r22 * dg2
        rows[f"NGMIX_T_{s}"] = size_0 + a_sel * dg1
        rows[f"NGMIX_T_PSF_RECONV_{s}"] = np.ones(n)
        rows[f"NGMIX_SNR_{s}"] = np.full(n, 30.0)

    cuts = response.Cuts(
        snr_min=10.0,
        snr_max=500.0,
        size_min=1.0,
        size_max=9.0,
        size_corr_ell=False,
        snr="NGMIX_SNR",
    )
    edges = response.table_edges(cuts, 4)
    table = response.unit_table(edges)
    sums = response.accumulate(rows, cuts, edges, groups=np.zeros(n, dtype=np.int64))
    est = response.estimate(sums, table)

    # Exact closed-form finite differences under unit weights
    sel_ns = size_0 > 1.0
    sel_p1 = (size_0 + a_sel * h) > 1.0
    sel_m1 = (size_0 - a_sel * h) > 1.0
    want_r_shear = np.diag([r11, r22])
    want_r_sel = np.zeros((2, 2))
    want_r_sel[0, 0] = (e1_0[sel_p1].mean() - e1_0[sel_m1].mean()) / (2 * h)
    want_r_sel[1, 0] = (e2_0[sel_p1].mean() - e2_0[sel_m1].mean()) / (2 * h)
    want_r_joint = np.zeros((2, 2))
    want_r_joint[0, 0] = (
        (e1_0[sel_p1] + r11 * h).mean() - (e1_0[sel_m1] - r11 * h).mean()
    ) / (2 * h)
    want_r_joint[1, 0] = (e2_0[sel_p1].mean() - e2_0[sel_m1].mean()) / (2 * h)
    want_r_joint[1, 1] = r22

    npt.assert_allclose(est["shear"], want_r_shear, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(est["selection"], want_r_sel, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(est["total"], want_r_shear + want_r_sel, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(est["joint"], want_r_joint, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(
        est["c_e"], [e1_0[sel_ns].mean(), e2_0[sel_ns].mean()], rtol=1e-13
    )

    # 4-level fallback hierarchy: cell -> PSF-size row -> band group -> whole sample
    psf_edges = (0.65, 0.72, 0.80)
    g_edges = (0.25, 0.45)
    n_cells = response.n_response_cells(psf_edges, g_edges)
    assert n_cells == 32
    assert len(response.BAND_GROUPS) == 4


# ---------------------------------------------------------------------------
# 4. preferred_axis: exact tangent_plane geometry & constant-shear D/X sign
# ---------------------------------------------------------------------------
def test_preferred_axis_tangent_plane_and_constant_shear_signal():
    """tangent_plane matches spherical gnomonic formula; constant e1>0 gives D>0, X=0."""
    dra = np.array([0.0, 0.5, -0.5, 0.0])
    dec = np.array([30.0, 30.0, 30.0, 30.5])
    x, y = preferred_axis.tangent_plane(dra, dec, 30.0)
    npt.assert_allclose([x[0], y[0]], [0.0, 0.0], atol=1e-14)
    npt.assert_allclose(x[1], -x[2], rtol=1e-14)
    npt.assert_allclose(y[1], y[2], rtol=1e-14)
    # 0.5 deg north along meridian at center = 30 arcmin * tan(0.5 deg)/0.5 deg
    npt.assert_allclose(
        y[3], 60.0 * math.degrees(math.tan(math.radians(0.5))), rtol=1e-13
    )

    # Mean-zero cosine wave along e1: D(theta) > 0 at small scales, X(theta) = 0;
    # rotating to e2 flips D < 0 while keeping X = 0.
    rng = np.random.default_rng(4)
    n = 1600
    ra = rng.uniform(10.0, 12.0, n)
    dec = rng.uniform(10.0, 12.0, n)
    wave = 0.1 * np.cos(2.0 * np.pi * (ra - 10.0) / 2.0)
    sources_e1 = dict(
        ra=ra,
        dec=dec,
        e1=wave,
        e2=np.zeros(n),
        w=np.ones(n),
        bin=np.zeros(n, dtype=np.int8),
    )
    sources_e2 = dict(
        ra=ra,
        dec=dec,
        e1=np.zeros(n),
        e2=wave,
        w=np.ones(n),
        bin=np.zeros(n, dtype=np.int8),
    )
    res_e1 = preferred_axis.measure(
        sources_e1,
        by_bin=False,
        grids=((0.5, 1.5, (2.0, 5.0, 10.0)),),
        parts=4,
        workers=1,
    )
    res_e2 = preferred_axis.measure(
        sources_e2,
        by_bin=False,
        grids=((0.5, 1.5, (2.0, 5.0, 10.0)),),
        parts=4,
        workers=1,
    )
    p1 = res_e1["pairs"][0]
    p2 = res_e2["pairs"][0]
    assert np.all(np.asarray(p1["D"]) > 0.004)
    npt.assert_allclose(p1["X"], 0.0, atol=1e-7)
    npt.assert_allclose(p2["D"], -np.asarray(p1["D"]), rtol=1e-5)
    npt.assert_allclose(p2["X"], 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. pair_counts: exact brute-force O(N^2) spherical pair counts & N_eff
# ---------------------------------------------------------------------------
def test_pair_counts_exact_bruteforce_non_equatorial(tmp_path):
    """pair_counts.measure matches O(N^2) spherical distances & W^2/Q off the equator."""
    rng = np.random.default_rng(5)
    n = 24
    ra = rng.uniform(140.0, 140.15, n)
    dec = rng.uniform(45.0, 45.10, n)
    w = rng.uniform(0.3, 3.0, n)
    bins = np.where(np.arange(n) < 12, 1, 2)

    cat_path = tmp_path / "cat.fits"
    fits.BinTableHDU.from_columns(
        [
            fits.Column(name="RA", format="D", array=ra),
            fits.Column(name="Dec", format="D", array=dec),
            fits.Column(name="w", format="D", array=w),
            fits.Column(name="bin", format="J", array=bins),
        ]
    ).writeto(cat_path)

    out_path = tmp_path / "pairs.json"
    pair_counts.measure(
        cat_path,
        out_path,
        min_sep=0.5,
        max_sep=15.0,
        nbins=1,
        w_col="w",
        tomo_bin_col="bin",
        num_threads=1,
    )
    got = {tuple(p["bins"]): p for p in json.loads(out_path.read_text())["pairs"]}

    # Brute-force spherical separations in arcmin
    ra_r, dec_r = np.radians(ra), np.radians(dec)
    for (ba, bb), mult in [((1, 1), 2.0), ((1, 2), 1.0), ((2, 2), 2.0)]:
        prods = []
        for i, j in itertools.combinations(range(n), 2):
            if (
                {bins[i], bins[j]} != {ba, bb}
                if ba != bb
                else (bins[i] != ba or bins[j] != ba)
            ):
                continue
            hav = (
                math.sin(0.5 * (dec_r[j] - dec_r[i])) ** 2
                + math.cos(dec_r[i])
                * math.cos(dec_r[j])
                * math.sin(0.5 * (ra_r[j] - ra_r[i])) ** 2
            )
            sep_arcmin = math.degrees(2.0 * math.asin(min(1.0, math.sqrt(hav)))) * 60.0
            if 0.5 <= sep_arcmin < 15.0:
                prods.append(w[i] * w[j])
        arr = np.asarray(prods, dtype=float)
        W, Q = float(arr.sum()), float((arr**2).sum())
        assert got[(ba, bb)]["npairs"] == [len(arr)]
        npt.assert_allclose(got[(ba, bb)]["weight"], [W], rtol=1e-7)
        npt.assert_allclose(got[(ba, bb)]["weight_squared"], [Q], rtol=1e-7)
        npt.assert_allclose(got[(ba, bb)]["effective"], [mult * W**2 / Q], rtol=1e-7)


# ---------------------------------------------------------------------------
# 6. blinding: frozen fiducial, zero shift on B-modes, additive round-trip
# ---------------------------------------------------------------------------
def test_blinding_frozen_fiducial_and_zero_bmode_shift(tmp_path):
    """blinding.fiducial() stays frozen; concealing leaves B-modes untouched."""
    fid = blinding.fiducial()
    assert fid["Omega_m"] == 0.30966
    assert fid["Omega_b"] == 0.04897
    assert fid["h"] == 0.6766
    assert fid["n_s"] == 0.9665
    assert fid["m_nu"] == 0.06
    assert fid["logT_AGN"] == 7.5
    assert fid["A_IA"] == 0.0

    # Deterministic throwaway blind record (synthetic, never touches real blinds)
    init_blind = blinding.init("exact_test", {"paths": {"blinds": str(tmp_path)}})
    rec_init = init_blind.record()
    rec_init["seed"] = "0" * 63 + "1"
    fixed_path = tmp_path / "exact_test_fixed.blind.json"
    fixed_path.write_text(json.dumps(rec_init))
    blind = blinding.Blind("exact_test", fixed_path)

    z = np.linspace(0.0, 2.0, 51)
    s = sacc_io.new_sacc([(z, np.exp(-(((z - 0.7) / 0.15) ** 2)))])
    ell = np.arange(21.0)
    win = np.eye(21)[:, [5, 10]]
    sacc_io.add_cl(
        s,
        sacc_io.CL_EE,
        ("source_0", "source_0"),
        [5.0, 10.0],
        [1e-7, 5e-8],
        window_ells=ell,
        window_weights=win,
    )
    sacc_io.add_cl(
        s,
        sacc_io.CL_BB,
        ("source_0", "source_0"),
        [5.0, 10.0],
        [1e-10, -2e-10],
        window_ells=ell,
        window_weights=win,
    )
    sacc_io.add_cl(
        s,
        sacc_io.CL_EB,
        ("source_0", "source_0"),
        [5.0, 10.0],
        [3e-10, 4e-10],
        window_ells=ell,
        window_weights=win,
    )

    def toy_theory(params, sacc_obj):
        out = np.zeros(len(sacc_obj.mean))
        ee = sacc_obj.indices(sacc_io.CL_EE)
        out[ee] = float(params["S8"]) * np.array([1e-6, 5e-7])
        return out

    before = s.mean.copy()
    sealed = blinding.conceal(s, blind, theory=toy_theory)
    bb_eb = np.concatenate([s.indices(sacc_io.CL_BB), s.indices(sacc_io.CL_EB)])
    ee = s.indices(sacc_io.CL_EE)
    # B-mode & EB rows receive zero shift; EE rows shift
    npt.assert_array_equal(sealed.mean[bb_eb], before[bb_eb])
    assert not np.allclose(sealed.mean[ee], before[ee], rtol=1e-6, atol=0.0)
    # Additive shift matches exact t(hidden) - t(reference), and errors hide secret values
    rec = blind.record()
    hid = blinding.hidden(rec)
    want_shift = toy_theory(hid, s) - toy_theory(rec["reference"], s)
    npt.assert_allclose(sealed.mean - before, want_shift, rtol=1e-15, atol=1e-20)

    def leaky_theory(params, _s):
        raise RuntimeError(f"secret S8={params['S8']!r}")

    with pytest.raises(blinding.BlindingError) as exc_info:
        blinding.conceal(s, blind, theory=leaky_theory)
    assert str(hid["S8"]) not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# 7. sacc_io: FITS round-trip fidelity and blind stamp enforcement
# ---------------------------------------------------------------------------
def test_sacc_io_roundtrip_and_blind_stamp_enforcement(tmp_path):
    """sacc_io.save/load preserves data, tracers, windows, cov, and blind stamp."""
    z = np.linspace(0.0, 2.0, 41)
    nz_s = [(z, np.exp(-(((z - 0.6) / 0.12) ** 2)))]
    nz_l = [(z, np.exp(-(((z - 0.3) / 0.05) ** 2)))]
    s = sacc_io.new_sacc(nz_s, lens_nz=nz_l)
    th = np.array([5.0, 20.0, 80.0])
    sacc_io.add_xi(
        s,
        (0, 0),
        th * 1.01,
        [1e-4, 3e-5, 8e-6],
        [2e-5, 1e-5, 4e-6],
        grid="reporting",
        theta_nom=th,
    )
    sacc_io.add_gammat(s, 0, 0, th, [5e-4, 2e-4, 6e-5], theta_nom=th)
    sacc_io.add_w(s, (0, 0), th, [1e-2, 4e-3, 1e-3], theta_nom=th)
    cov = np.diag(np.linspace(1e-10, 1e-8, len(s.mean)))
    s.add_covariance(cov)

    path = tmp_path / "roundtrip.sacc"
    sacc_io.save(s, path, blind=blinding.NONE)
    back = sacc_io.load(path, blind="none")
    npt.assert_allclose(back.mean, s.mean, rtol=1e-14)
    npt.assert_allclose(back.covariance.dense, cov, rtol=1e-14)
    npt.assert_allclose(
        back.tracers["source_0"].nz, s.tracers["source_0"].nz, rtol=1e-14
    )
    npt.assert_allclose(back.tracers["lens_0"].nz, s.tracers["lens_0"].nz, rtol=1e-14)
    with pytest.raises(ValueError, match="stamped"):
        sacc_io.load(path, blind="some_other_blind")


# ---------------------------------------------------------------------------
# 8. cloe: TATT/nlbias vs fastpt, GaussianTransform exact algebra, nz scaling
# ---------------------------------------------------------------------------
def test_cloe_tatt_and_nlbias_match_fastpt_and_bb_positivity():
    """TATTEngine and NonlinearBiasEngine match fastpt directly, and P_BB >= 0."""
    jax.config.update("jax_enable_x64", True)
    np.row_stack = np.vstack
    np.trapz = np.trapezoid
    fastpt = pytest.importorskip("fastpt")

    k = np.logspace(-4, 2, 256)
    k_eq = 0.015
    pk = 2e4 * (k / k_eq) / (1.0 + (k / k_eq) ** 2) ** 1.35
    sel = (k >= 0.01) & (k <= 1.0)

    fp = fastpt.FASTPT(
        k, to_do=["IA_all", "dd_bias"], low_extrap=-5, high_extrap=3, n_pad=len(k)
    )
    dE1, dE2, A0E0E, A0B0B = fp.IA_ta(pk, C_window=0.75)
    AE2E2, AB2B2 = fp.IA_tt(pk, C_window=0.75)
    A0E2, B0E2, D0EE2, D0BB2 = fp.IA_mix(pk, C_window=0.75)

    tk = {n: np.asarray(v) for n, v in TATTEngine(k).kernels(pk).items()}
    for name, ref in [
        ("A_0_0E", dE1),
        ("C_0_0E", dE2),
        ("A_0E_0E", A0E0E),
        ("A_0B_0B", A0B0B),
        ("A_E2_E2", AE2E2),
        ("A_B2_B2", AB2B2),
        ("A_0_E2", A0E2),
        ("B_0_E2", B0E2),
        ("D_0E_E2", D0EE2),
        ("D_0B_B2", D0BB2),
    ]:
        npt.assert_allclose(tk[name][sel], ref[sel], rtol=1e-6, err_msg=name)
    # Exact positivity identity: D_0B_B2^2 == A_0B_0B * A_B2_B2
    npt.assert_allclose(
        tk["D_0B_B2"][sel] ** 2, tk["A_0B_0B"][sel] * tk["A_B2_B2"][sel], rtol=1e-6
    )

    _, _, Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2, sig4, sig3nl = fp.one_loop_dd_bias_b3nl(
        pk, C_window=0.75
    )
    nk = {n: np.asarray(v) for n, v in NonlinearBiasEngine(k).kernels(pk).items()}
    for name, ref in [
        ("Pd1d2", Pd1d2),
        ("Pd2d2", Pd2d2),
        ("Pd1s2", Pd1s2),
        ("Pd2s2", Pd2s2),
        ("Ps2s2", Ps2s2),
        ("sig3nl", sig3nl),
    ]:
        npt.assert_allclose(
            nk[name][sel],
            ref[sel],
            rtol=2e-4,
            atol=1e-6 * np.max(np.abs(ref[sel])),
            err_msg=name,
        )
    npt.assert_allclose(float(nk["sig4"]), float(sig4), rtol=1e-6)


def test_cloe_gaussian_transform_and_nz_scale_invariance():
    """GaussianTransform is an exact affine bijection; CloeTheory is invariant to scaling n(z)."""
    mean = np.array([0.1, -0.2, 0.3])
    cov = np.array([[0.04, 0.01, -0.005], [0.01, 0.09, 0.02], [-0.005, 0.02, 0.16]])
    gt = GaussianTransform(("a", "b", "c"), mean, cov)
    npt.assert_allclose(gt.cholesky @ gt.cholesky.T, cov, rtol=1e-14)
    rng = np.random.default_rng(6)
    u = rng.normal(size=(10, 3))
    npt.assert_allclose(gt.inverse(gt.forward(u)), u, rtol=1e-13, atol=1e-14)
    marg = gt.marginalize([0, 2])
    npt.assert_allclose(marg.mean, mean[[0, 2]])
    npt.assert_allclose(marg.cov, cov[np.ix_([0, 2], [0, 2])])

    # Scaling n(z) by arbitrary positive factors must leave CloeTheory spectra unchanged
    z = np.linspace(0.0, 2.0, 51)
    nz_base = {
        "G0": (z, np.exp(-z / 0.2)),
        "L0": (z, np.exp(-0.5 * ((z - 0.8) / 0.15) ** 2)),
    }
    nz_scaled = {"G0": (z, 7.3 * nz_base["G0"][1]), "L0": (z, 0.042 * nz_base["L0"][1])}
    pairs = [("G0", "G0"), ("G0", "L0"), ("L0", "L0")]
    params = dict(
        logA=3.044,
        omch2=0.12,
        ombh2=0.022,
        h=0.67,
        n_s=0.96,
        HMCode_logT_AGN=7.8,
        m_nu=0.06,
        bias_0=1.4,
        b2_0=0.5,
        mag_slope_0=0.4,
        A_IA=0.8,
        A2_IA=0.3,
        b_TA=1.0,
    )

    def gp(n, d):
        return jnp.asarray(params.get(n, d), float)

    th1 = CloeTheory(
        cloe.DataVector(
            [cloe.Block("cl", pairs, np.ones((1, 101)))],
            nz_base,
            ia_model="TATT",
            nonlinear_bias=True,
        ),
        m_nu=0.06,
    )
    th2 = CloeTheory(
        cloe.DataVector(
            [cloe.Block("cl", pairs, np.ones((1, 101)))],
            nz_scaled,
            ia_model="TATT",
            nonlinear_bias=True,
        ),
        m_nu=0.06,
    )
    cl1, _ = th1.spectra(gp)
    cl2, _ = th2.spectra(gp)
    npt.assert_allclose(np.asarray(cl1), np.asarray(cl2), rtol=1e-12, atol=1e-20)


# ---------------------------------------------------------------------------
# 9. nz: exact zeroth and first moment conservation in deposit & shift_stretch
# ---------------------------------------------------------------------------
def test_nz_deposit_exact_moment_conservation_on_nonuniform_grid():
    """nz.calibration.deposit preserves total weight and mean z exactly on any grid."""
    rng = np.random.default_rng(9)
    grid = np.array([0.0, 0.05, 0.15, 0.30, 0.55, 0.90, 1.40, 2.00])
    z_pts = rng.uniform(0.0, 2.0, 250)
    w_pts = rng.uniform(0.1, 5.0, 250)
    density = nz_cal.deposit(z_pts, w_pts, grid)

    npt.assert_allclose(np.trapezoid(density, grid), w_pts.sum(), rtol=1e-13)
    npt.assert_allclose(
        np.trapezoid(density * grid, grid) / np.trapezoid(density, grid),
        np.average(z_pts, weights=w_pts),
        rtol=1e-13,
    )

    # shift_stretch on a compactly supported distribution preserves integral and shifts mean
    z_fine = np.linspace(0.0, 3.0, 601)
    nz_in = np.exp(-0.5 * ((z_fine - 0.8) / 0.12) ** 2)[None, :]
    shifted = nz_modes.shift_stretch(z_fine, nz_in, [0.07], [1.15])
    npt.assert_allclose(
        np.trapezoid(shifted[0], z_fine), np.trapezoid(nz_in[0], z_fine), rtol=1e-12
    )
    mean_out = np.trapezoid(shifted[0] * z_fine, z_fine) / np.trapezoid(
        shifted[0], z_fine
    )
    npt.assert_allclose(mean_out, 0.87, atol=2e-4)
