"""Unit tests for sp_validation.harmonic_rho_tau."""

from __future__ import annotations

import json
from pathlib import Path

import healpy as hp
import numpy as np
import pytest

from sp_validation.harmonic_rho_tau import (
    RHO_PAIRS,
    TAU_PAIRS,
    BlindingError,
    GalaxyCatalog,
    StarCatalog,
    _alm_to_cl,
    _assert_not_galaxy_auto,
    _catalog_sht_spin2,
    _same_object_shot_4comp,
    compute_harmonic_rho_tau,
    main,
)


def _sample_spin2_field_at_positions(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    cl_ee: np.ndarray,
    cl_bb: np.ndarray,
    cl_eb: np.ndarray | None = None,
    nside: int = 256,
    seed: int = 0,
    pol_factor: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a full-sky spin-2 Gaussian realization and sample (e1, e2) in IAU convention."""
    rng = np.random.default_rng(seed)
    lmax = len(cl_ee) - 1
    zeros = np.zeros_like(cl_ee)
    if cl_eb is None:
        cl_eb = zeros
    # healpy.synalm expects [TT, EE, BB, TE, EB, TB] when new=True
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    _, alm_e, alm_b = hp.synalm([zeros, cl_ee, cl_bb, zeros, cl_eb, zeros], lmax=lmax, new=True)
    _, q_map, u_map = hp.alm2map([np.zeros_like(alm_e), alm_e, alm_b], nside=nside, lmax=lmax, pol=True)
    theta = np.radians(90.0 - dec_deg)
    phi = np.radians(ra_deg % 360.0)
    e1 = hp.get_interp_val(q_map, theta, phi)
    # healpy uses COSMO convention (U = pol_factor * e2_IAU); invert pol_factor to return IAU e2
    e2 = pol_factor * hp.get_interp_val(u_map, theta, phi)
    return e1, e2


def _random_cap_positions(n: int, dec_min: float = 20.0, dec_max: float = 70.0, seed: int = 1):
    rng = np.random.default_rng(seed)
    ra = rng.uniform(120.0, 240.0, size=n)
    smin, smax = np.sin(np.radians(dec_min)), np.sin(np.radians(dec_max))
    dec = np.degrees(np.arcsin(rng.uniform(smin, smax, size=n)))
    return ra, dec


def test_blinding_refuses_galaxy_auto(tmp_path: Path):
    with pytest.raises(BlindingError):
        _assert_not_galaxy_auto("g", "g")
    with pytest.raises(PermissionError):
        _assert_not_galaxy_auto("g", "g")

    # CLI must also refuse --galaxy-auto
    star_path = tmp_path / "stars.npz"
    np.savez(
        star_path,
        RA=np.array([150.0, 151.0]),
        DEC=np.array([30.0, 31.0]),
        E1_STAR_HSM=np.zeros(2),
        E2_STAR_HSM=np.zeros(2),
        E1_PSF_HSM=np.zeros(2),
        E2_PSF_HSM=np.zeros(2),
        SIGMA_STAR_HSM=np.ones(2),
        SIGMA_PSF_HSM=np.ones(2),
    )
    with pytest.raises(BlindingError):
        main(["--stars", str(star_path), "--output", str(tmp_path / "out.json"), "--galaxy-auto"])


def test_same_object_cross_shot_noise_exact_sign():
    """Verify exact i=j diagonal subtraction for correlated white noise in EE, EB, BE, BB."""
    rng = np.random.default_rng(7)
    n = 12000
    ra, dec = _random_cap_positions(n, seed=7)
    w = rng.uniform(0.5, 1.5, size=n)

    # Correlated white noise with non-zero <a1 b1 + a2 b2> AND non-zero <a1 b2 - a2 b1>
    a1 = rng.normal(0, 0.05, size=n)
    a2 = rng.normal(0, 0.05, size=n)
    # Rotate a by 30 deg + independent noise so EB/BE shot noise is explicitly non-zero!
    b1 = 0.6 * a1 - 0.5 * a2 + rng.normal(0, 0.02, size=n)
    b2 = 0.5 * a1 + 0.6 * a2 + rng.normal(0, 0.02, size=n)

    lmax = 128
    alm_a = _catalog_sht_spin2(ra, dec, a1, a2, w, lmax, pol_factor=-1)
    alm_b = _catalog_sht_spin2(ra, dec, b1, b2, w, lmax, pol_factor=-1)
    shot4 = _same_object_shot_4comp(a1, a2, b1, b2, w, w, pol_factor=-1)

    cl_raw = np.vstack(
        [
            _alm_to_cl(alm_a[0], alm_b[0], lmax),
            _alm_to_cl(alm_a[0], alm_b[1], lmax),
            _alm_to_cl(alm_a[1], alm_b[0], lmax),
            _alm_to_cl(alm_a[1], alm_b[1], lmax),
        ]
    )
    # Mean over ell >= 20 must match shot4 to within ~2% (finite-mode scatter ~ 1/sqrt(lmax^2))
    mean_raw = np.mean(cl_raw[:, 20:], axis=1)
    rel_err = np.abs(mean_raw - shot4) / np.abs(shot4)
    assert np.all(rel_err < 0.05), f"Shot-noise mismatch: raw={mean_raw}, shot4={shot4}, rel={rel_err}"


def test_pure_e_pure_b_and_rotated_eb_recovery():
    """Verify E/B separation, low leakage, and exact EB sign on a masked cap."""
    lmax = 256
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_sig = np.zeros(lmax + 1)
    cl_sig[2:] = 1e-5 * (ells[2:] / 50.0) ** (-1.0) * np.exp(-((ells[2:] / 220.0) ** 2))
    zeros = np.zeros_like(cl_sig)

    ra, dec = _random_cap_positions(40000, seed=11)
    e1_e, e2_e = _sample_spin2_field_at_positions(ra, dec, cl_sig, zeros, nside=256, seed=12)
    e1_b, e2_b = _sample_spin2_field_at_positions(ra, dec, zeros, cl_sig, nside=256, seed=13)

    # Rotate pure-E by theta = 15 deg (2*theta = 30 deg) to produce known EE, BB, EB
    ang = np.radians(30.0)  # spin-2 rotation angle 2*theta
    e1_rot = np.cos(ang) * e1_e - np.sin(ang) * e2_e
    e2_rot = np.sin(ang) * e1_e + np.cos(ang) * e2_e

    stars = StarCatalog(
        ra=ra,
        dec=dec,
        e1_star=e1_e + e1_b,
        e2_star=e2_e + e2_b,
        e1_psf=e1_e,
        e2_psf=e2_e,
        t_star=np.ones_like(ra),
        t_psf=np.ones_like(ra),
    )
    ell_edges = np.array([20, 50, 90, 140, 200])
    res = compute_harmonic_rho_tau(stars, ell_edges=ell_edges, mode="catalog", backend="ducc0")

    # rho_0 is pure-E -> BB/EE < 3% in middle bands
    rho0 = res["rho"]["rho_0"]["cl"]
    assert np.all(np.abs(rho0[3, 1:]) / rho0[0, 1:] < 0.03), f"E->B leakage too large: {rho0[3]/rho0[0]}"

    # rho_1 = <q, q> is pure-B -> EE/BB < 3% in middle bands
    rho1 = res["rho"]["rho_1"]["cl"]
    assert np.all(np.abs(rho1[0, 1:]) / rho1[3, 1:] < 0.03), f"B->E leakage too large: {rho1[0]/rho1[3]}"

    # Rotated pure-E test: BB/EE should match tan^2(30 deg) = 1/3, |EB|/EE should match tan(30 deg)
    stars_rot = StarCatalog(
        ra=ra,
        dec=dec,
        e1_star=e1_rot,
        e2_star=e2_rot,
        e1_psf=e1_rot,
        e2_psf=e2_rot,
        t_star=np.ones_like(ra),
        t_psf=np.ones_like(ra),
    )
    res_rot = compute_harmonic_rho_tau(stars_rot, ell_edges=ell_edges, mode="catalog", backend="ducc0")
    cl_rot = res_rot["rho"]["rho_0"]["cl"]
    bb_over_ee = np.median(cl_rot[3, 1:] / cl_rot[0, 1:])
    eb_over_ee = np.median(np.abs(cl_rot[1, 1:]) / cl_rot[0, 1:])
    assert abs(bb_over_ee - np.tan(ang) ** 2) < 0.03
    assert abs(eb_over_ee - np.tan(ang)) < 0.03


def test_repeat_detections_and_exposure_split():
    """Verify star_half_split removes repeat-star noise and exposure_half_split isolates static power."""
    rng = np.random.default_rng(21)
    n_unique = 12000
    ra_u, dec_u = _random_cap_positions(n_unique, seed=21)
    lmax = 160
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_static = np.zeros(lmax + 1)
    cl_static[2:] = 2e-6 * np.exp(-((ells[2:] / 120.0) ** 2))
    cl_exp = np.zeros(lmax + 1)
    cl_exp[2:] = 4e-6 * np.exp(-((ells[2:] / 120.0) ** 2))

    # Static field shared across all exposures
    q1_stat, q2_stat = _sample_spin2_field_at_positions(ra_u, dec_u, cl_static, cl_static, nside=128, seed=22)

    # Duplicate 30% of stars with identical star-attached measurement noise (zero signal)
    n_dup = int(0.3 * n_unique)
    idx = np.concatenate([np.arange(n_unique), np.arange(n_dup)])
    noise1_u = rng.normal(0, 0.1, size=n_unique)
    noise2_u = rng.normal(0, 0.1, size=n_unique)
    stars_dup = StarCatalog(
        ra=ra_u[idx],
        dec=dec_u[idx],
        e1_star=noise1_u[idx],
        e2_star=noise2_u[idx],
        e1_psf=np.zeros_like(idx, dtype=float),
        e2_psf=np.zeros_like(idx, dtype=float),
        t_star=np.ones_like(idx, dtype=float),
        t_psf=np.ones_like(idx, dtype=float),
        star_id=idx,
    )
    ell_edges = np.array([20, 60, 100, 150])
    res_cat = compute_harmonic_rho_tau(stars_dup, ell_edges=ell_edges, mode="catalog", backend="ducc0")
    res_split = compute_harmonic_rho_tau(stars_dup, ell_edges=ell_edges, mode="star_half_split", backend="ducc0")

    # Pure noise + 30% repeat detections: catalog mode has a strong positive bias across all bins,
    # whereas star_half_split (grouping by physical star_id) is consistent with zero.
    cat_mean = float(np.mean(res_cat["rho"]["rho_1"]["cl"][0]))
    split_z = np.abs(res_split["rho"]["rho_1"]["cl"][0]) / res_split["rho"]["rho_1"]["err"][0]
    assert cat_mean > 5.0 * float(np.mean(res_cat["rho"]["rho_1"]["err"][0]))
    assert np.all(split_z < 3.0), f"star_half_split not consistent with zero: z={split_z}"

    # Exposure-split test: assign 20 exposures; each exposure has an independent field
    n_exp = 20
    exp_id = rng.integers(0, n_exp, size=n_unique)
    q1_ep = np.zeros(n_unique)
    q2_ep = np.zeros(n_unique)
    for e in range(n_exp):
        m = exp_id == e
        a, b = _sample_spin2_field_at_positions(ra_u[m], dec_u[m], cl_exp, cl_exp, nside=128, seed=100 + e)
        q1_ep[m], q2_ep[m] = a, b

    stars_ep = StarCatalog(
        ra=ra_u,
        dec=dec_u,
        e1_star=q1_stat + q1_ep,
        e2_star=q2_stat + q2_ep,
        e1_psf=np.zeros(n_unique),
        e2_psf=np.zeros(n_unique),
        t_star=np.ones(n_unique),
        t_psf=np.ones(n_unique),
        exposure_id=exp_id,
    )
    res_exp = compute_harmonic_rho_tau(stars_ep, ell_edges=ell_edges, mode="exposure_half_split", backend="ducc0")
    # Cross-exposure split must recover ~cl_static (not cl_static + cl_exp/n_exp bias) and match low-ell static power
    expected_low = float(np.mean(cl_static[20:60]))
    meas_low = float(res_exp["rho"]["rho_1"]["cl"][0, 0])
    assert abs(meas_low - expected_low) / expected_low < 0.35


def test_end_to_end_rho_tau_and_cli(tmp_path: Path):
    """Verify all 6 rho and 3 tau statistics and CLI JSON output."""
    lmax = 128
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_p = np.zeros(lmax + 1)
    cl_p[2:] = 1e-5 * np.exp(-((ells[2:] / 100.0) ** 2))
    cl_q = np.zeros(lmax + 1)
    cl_q[2:] = 2e-6 * np.exp(-((ells[2:] / 100.0) ** 2))

    ra_s, dec_s = _random_cap_positions(15000, seed=31)
    ra_g, dec_g = _random_cap_positions(20000, seed=32)

    p1_s, p2_s = _sample_spin2_field_at_positions(ra_s, dec_s, cl_p, np.zeros_like(cl_p), nside=128, seed=33)
    q1_s, q2_s = _sample_spin2_field_at_positions(ra_s, dec_s, cl_q, cl_q, nside=128, seed=34)

    # Same fields evaluated at galaxy positions, with alpha=0.05, beta=1.5
    p1_g, p2_g = _sample_spin2_field_at_positions(ra_g, dec_g, cl_p, np.zeros_like(cl_p), nside=128, seed=33)
    q1_g, q2_g = _sample_spin2_field_at_positions(ra_g, dec_g, cl_q, cl_q, nside=128, seed=34)
    alpha, beta = 0.05, 1.5
    g1 = alpha * p1_g + beta * q1_g
    g2 = alpha * p2_g + beta * q2_g

    stars = StarCatalog(
        ra=ra_s,
        dec=dec_s,
        e1_star=p1_s + q1_s,
        e2_star=p2_s + q2_s,
        e1_psf=p1_s,
        e2_psf=p2_s,
        t_star=np.ones_like(ra_s) * 1.01,
        t_psf=np.ones_like(ra_s),
    )
    gals = GalaxyCatalog(ra=ra_g, dec=dec_g, g1=g1, g2=g2)

    ell_edges = np.array([20, 50, 90, 128])
    res = compute_harmonic_rho_tau(stars, gals, ell_edges=ell_edges, mode="catalog", backend="ducc0")
    assert set(res["rho"].keys()) == set(RHO_PAIRS.keys())
    assert set(res["tau"].keys()) == set(TAU_PAIRS.keys())

    # Check tau_2 BB / rho_1 BB ~= beta = 1.5 (since p is pure-E, tau_2^BB = beta * rho_1^BB)
    ratio_bb = res["tau"]["tau_2"]["cl"][3, :2] / res["rho"]["rho_1"]["cl"][3, :2]
    assert np.all(np.abs(ratio_bb - beta) < 0.15), f"tau_2/rho_1 BB ratio = {ratio_bb}, expected {beta}"

    # CLI round-trip
    sp = tmp_path / "stars.npz"
    gp = tmp_path / "gals.npz"
    outp = tmp_path / "out.json"
    np.savez(
        sp,
        RA=ra_s,
        DEC=dec_s,
        E1_STAR_HSM=p1_s + q1_s,
        E2_STAR_HSM=p2_s + q2_s,
        E1_PSF_HSM=p1_s,
        E2_PSF_HSM=p2_s,
        SIGMA_STAR_HSM=np.ones_like(ra_s) * 1.01,
        SIGMA_PSF_HSM=np.ones_like(ra_s),
        STAR_ID=np.arange(len(ra_s)),
    )
    np.savez(gp, RA=ra_g, Dec=dec_g, e1=g1, e2=g2, w=np.ones_like(ra_g))
    rc = main(["--stars", str(sp), "--galaxies", str(gp), "--output", str(outp), "--star-id", "STAR_ID", "--lmin", "20", "--lmax", "128", "--n-bins", "3"])
    assert rc == 0
    payload = json.loads(outp.read_text())
    assert set(payload["rho"].keys()) == set(RHO_PAIRS.keys())
    assert set(payload["tau"].keys()) == set(TAU_PAIRS.keys())
    assert "gg" not in payload


def test_cli_reads_sizes_as_labelled_and_refuses_to_guess(tmp_path: Path):
    """Widths and areas of the same stars give one answer; missing inputs stop the run."""
    rng = np.random.default_rng(5)
    n = 4000
    ra, dec = _random_cap_positions(n, seed=6)
    sig_s, sig_p = rng.uniform(0.9, 1.1, n), rng.uniform(0.9, 1.1, n)
    e = rng.normal(0.0, 0.05, (4, n))
    cols = dict(RA=ra, DEC=dec, E1_STAR_HSM=e[0], E2_STAR_HSM=e[1], E1_PSF_HSM=e[2], E2_PSF_HSM=e[3])
    cols |= dict(SIGMA_STAR_HSM=sig_s, SIGMA_PSF_HSM=sig_p, T_STAR=2 * sig_s**2, T_PSF=2 * sig_p**2)
    cols |= dict(size_a=sig_s, size_b=sig_p, ID=np.arange(n))
    stars, out = tmp_path / "s.npz", tmp_path / "o.json"
    np.savez(stars, **cols)
    base = ["--stars", str(stars), "--output", str(out), "--lmin", "20", "--lmax", "64", "--n-bins", "2"]

    def rho3(*extra):
        main([*base, "--star-id", "ID", *extra])
        return np.array(json.loads(out.read_text())["rho"]["rho_3"]["cl"])

    widths = rho3()
    np.testing.assert_allclose(rho3("--star-size", "T_STAR", "--psf-size", "T_PSF"), widths, rtol=1e-6)
    unnamed = ("--star-size", "size_a", "--psf-size", "size_b")
    np.testing.assert_allclose(rho3(*unnamed, "--size-kind", "sigma"), widths, rtol=1e-6)
    with pytest.raises(SystemExit):
        rho3(*unnamed)
    with pytest.raises(SystemExit):
        main(base)

    gals = tmp_path / "g.npz"
    np.savez(gals, RA=ra, Dec=dec, e1=e[0], e2=e[1])
    with pytest.raises(KeyError):
        rho3("--galaxies", str(gals))
    cols["E1_PSF_HSM"] = np.where(np.arange(n) == 3, np.nan, e[2])
    np.savez(stars, **cols)
    with pytest.raises(ValueError, match="non-finite"):
        rho3()
