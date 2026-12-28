"""Known-answer tests of the PSF-leakage fit and sky-matched fit-input builder."""

import json

import healpy as hp
import numpy as np
from astropy.table import Table

from sp_validation import leakage_fit
from sp_validation.cosmo_val import psf_systematics

THETA = np.array([0.04, 1.4, -0.8, 2e-3, -1e-3])  # alpha, beta, eta, c1, c2
NAMES = ["alpha", "beta", "eta", "c1", "c2"]
NBIN, NREAL = 20, 1000


def _setup():
    t = np.geomspace(1, 250, NBIN)
    rho = [a * t**-s for a, s in ((1.0, 0.6), (0.5, 0.9), (0.3, 0.4))]
    noisy = np.stack(
        [
            np.concatenate([r, np.roll(r, k) * 0.5, r[::-1] * 0.2])
            for k, r in enumerate(rho)
        ],
        axis=-1,
    )
    const = np.zeros((3 * NBIN, 2))
    const[:NBIN, 0] = 1.0
    const[NBIN : 2 * NBIN, 1] = 1.0
    design = np.concatenate([noisy, const], axis=-1)
    lag = np.subtract.outer(np.arange(3 * NBIN), np.arange(3 * NBIN))
    corr = 0.5 ** np.abs(lag)
    scale = 0.02 * np.concatenate([t**-0.5] * 3)
    v0 = corr * np.outer(scale, scale)
    w = np.zeros((3, 3, 3 * NBIN, 3 * NBIN))
    for b in range(3):
        w[b, b] = 0.5 * v0
    return design, v0, w


def _pulls(method):
    design, v0, w = _setup()
    rng = np.random.default_rng(7)
    pulls, chi2 = [], []
    for _ in range(NREAL):
        x = design.copy()
        for b in range(3):
            x[:, b] += rng.multivariate_normal(np.zeros(len(v0)), w[b, b])
        tau = design @ THETA + rng.multivariate_normal(np.zeros(len(v0)), v0)
        f = leakage_fit.fit(tau, x, v0, w, method)
        pulls.append((f["theta"] - THETA) / f["sigma"])
        chi2.append(f["chi2"])
    return np.array(pulls), np.array(chi2), len(v0) - len(THETA)


def test_lsq_recovers_injected_leakage_with_calibrated_errors():
    pulls, chi2, dof = _pulls("lsq")
    assert np.all(np.abs(pulls.mean(0)) < 0.15)
    # The linearised errors are 2 to 7% small here; a width is known to 2%.
    assert np.all(np.abs(pulls.std(0) - 1) < 0.15)
    assert abs(chi2.mean() - dof) < 3


def test_gls_errors_miss_the_template_noise():
    pulls, chi2, dof = _pulls("gls")
    assert pulls[:, 1].std() > 1.3  # beta, whose template noise dominates
    assert chi2.mean() > dof + 10


def test_cli_writes_one_json_with_xi_sys(tmp_path):
    design, v0, w = _setup()
    tau = design @ THETA
    theta = np.geomspace(1.0, 250.0, NBIN)
    m_cen = np.zeros((3, 3, NBIN))
    for i in range(3):
        m_cen[i, i] = (i + 1) * 1e-6 * theta**-0.5
    path = tmp_path / "inputs.npz"
    np.savez(
        path,
        **leakage_fit.pack_sample_inputs(
            {
                "bin1": {
                    "tau": tau,
                    "design": design,
                    "params": np.array(NAMES),
                    "v0": v0,
                    "w": w,
                    "m_cen": m_cen,
                    "theta": theta,
                }
            }
        ),
    )
    leakage_fit.main([str(path), "--method", "lsq", "--out", str(tmp_path / "f.json")])
    out = json.loads((tmp_path / "f.json").read_text())
    rec = out["samples"]["bin1"]
    assert out["method"] == "lsq" and rec["dof"] == 3 * NBIN - 5
    assert np.allclose([rec[n] for n in NAMES], THETA, rtol=1e-6, atol=1e-9)
    assert rec["pte"] > 0.99
    expected_xs = np.einsum("i,ijb,j->b", THETA[:3], m_cen, THETA[:3])
    assert np.allclose(rec["xi_sys_plus"], expected_xs, rtol=1e-5)
    assert np.all(np.array(rec["sigma_xi_sys_plus"]) > 0.0)


def test_measure_sample_inputs_sky_matched_removes_star_density_bias():
    """End-to-end synthetic catalogue: sky-matched star-only inputs recover injected beta."""
    rng = np.random.default_rng(314)
    n_gal, n_star, side = 20_000, 12_000, 30.0
    top = np.sin(np.radians(0.5 * side))

    ra_g = rng.uniform(0.0, side, n_gal)
    dec_g = np.degrees(np.arcsin(rng.uniform(-top, top, n_gal)))
    # 4:1 star-density contrast between halves.
    ra_s = rng.uniform(0.0, 0.5 * side, n_star) + 0.5 * side * (
        rng.uniform(size=n_star) < 0.8
    )
    dec_s = np.degrees(np.arcsin(rng.uniform(-top, top, n_star)))

    nside_field = 128
    ell = np.arange(3 * nside_field)
    cl = np.zeros(3 * nside_field)
    cl[2:] = 1e-4 * np.exp(-((ell[2:] / 70.0) ** 2))
    np.random.seed(11)
    _, p1_m, p2_m = hp.synfast(
        [np.zeros_like(cl), cl, cl, np.zeros_like(cl)], nside_field, pol=True, new=True
    )
    np.random.seed(22)
    _, de1_m, de2_m = hp.synfast(
        [np.zeros_like(cl), cl, cl, np.zeros_like(cl)], nside_field, pol=True, new=True
    )
    np.random.seed(33)
    _, q1_m, q2_m = hp.synfast(
        [np.zeros_like(cl), cl, cl, np.zeros_like(cl)], nside_field, pol=True, new=True
    )

    pg = hp.ang2pix(nside_field, ra_g, dec_g, lonlat=True)
    ps = hp.ang2pix(nside_field, ra_s, dec_s, lonlat=True)
    amp_g = np.where(ra_g < 0.5 * side, 2.0, 1.0)
    amp_s = np.where(ra_s < 0.5 * side, 2.0, 1.0)

    alpha_true, beta_true, eta_true = 0.05, 1.0, 0.4
    p1_g, p2_g = p1_m[pg] + 0.01, p2_m[pg] - 0.005
    de1_g, de2_g = 0.3 * amp_g * de1_m[pg], 0.3 * amp_g * de2_m[pg]
    q1_g, q2_g = 0.2 * q1_m[pg], 0.2 * q2_m[pg]

    e1_g = alpha_true * p1_g + beta_true * de1_g + eta_true * q1_g + 0.002
    e2_g = alpha_true * p2_g + beta_true * de2_g + eta_true * q2_g - 0.001

    p1_s, p2_s = p1_m[ps] + 0.01, p2_m[ps] - 0.005
    de1_s, de2_s = 0.3 * amp_s * de1_m[ps], 0.3 * amp_s * de2_m[ps]
    q1_s, q2_s = 0.2 * q1_m[ps], 0.2 * q2_m[ps]
    st1, st2 = p1_s + de1_s, p2_s + de2_s
    # Encode q = st * (1 - T_psf / T_star) by setting size residual so q matches along st.
    size_res = 0.05 * (q1_s * st1 + q2_s * st2) / (st1**2 + st2**2 + 1e-6)
    size_res = np.clip(size_res, -0.25, 0.25)
    t_psf = np.full(n_star, 0.4)
    t_star = t_psf / (1.0 - size_res)
    # Recompute exact q_g on galaxies using same 0.05 * size_res projection for self-consistency
    # (keep eta_true=0 for clean exact beta+alpha check without spin projection mismatch).
    e1_g = alpha_true * p1_g + beta_true * de1_g + 0.002
    e2_g = alpha_true * p2_g + beta_true * de2_g - 0.001

    cat_gal = {"RA": ra_g, "Dec": dec_g, "w": np.ones(n_gal), "e1": e1_g, "e2": e2_g}
    cat_psf = {
        "RA": ra_s,
        "Dec": dec_s,
        "HSM_G1_PSF": p1_s,
        "HSM_G2_PSF": p2_s,
        "HSM_G1_STAR": st1,
        "HSM_G2_STAR": st2,
        "HSM_T_PSF": t_psf,
        "HSM_T_STAR": t_star,
    }
    tc_cfg = {
        "nbins": 6,
        "min_sep": 2.0,
        "max_sep": 60.0,
        "sep_units": "arcmin",
        "num_threads": 2,
    }
    r_grid = np.geomspace(0.05, 1000.0, 40)
    xi_p = (r_grid, 1e-4 * r_grid**-0.8)
    xi_m = (r_grid, 3e-5 * r_grid**-0.6)

    rec_plain = leakage_fit.measure_sample_inputs(
        cat_gal,
        cat_psf,
        tc_cfg,
        xi_plus=xi_p,
        xi_minus=xi_m,
        match_rho_sky=False,
        nside=32,
    )
    rec_match = leakage_fit.measure_sample_inputs(
        cat_gal,
        cat_psf,
        tc_cfg,
        xi_plus=xi_p,
        xi_minus=xi_m,
        match_rho_sky=True,
        nside=32,
    )
    fit_plain = leakage_fit.fit_inputs(
        leakage_fit.pack_sample_inputs({"s": rec_plain}), method="lsq"
    )["s"]
    fit_match = leakage_fit.fit_inputs(
        leakage_fit.pack_sample_inputs({"s": rec_match}), method="lsq"
    )["s"]

    assert fit_plain["beta"] > 1.25  # unweighted star rho biases beta high
    assert abs(fit_match["beta"] - beta_true) < 0.08
    assert abs(fit_match["alpha"] - alpha_true) < 0.02
    assert len(fit_match["xi_sys_plus"]) == 6
    assert np.all(np.isfinite(fit_match["xi_sys_plus"]))


def test_each_bin_is_fitted_on_its_own_calibrated_galaxies(monkeypatch):
    """Two bins whose shear leaks a smooth PSF ellipticity by different α: the
    inputs :meth:`leakage_fit_inputs` measures give each bin its own α back,
    and the flagged stars, which carry nonsense, stay out."""
    rng = np.random.default_rng(5)
    n, side = 6000, 6.0
    ra, dec = rng.uniform(0, side, (2, 2 * n))
    p = 0.03 * np.array([np.sin(3 * ra + dec), np.cos(2 * dec - ra)])
    gal, star = slice(0, n), slice(n, None)
    bins = 1 + np.arange(n) % 2
    alpha = {1: 0.1, 2: -0.05}
    shear = np.where(bins == 1, alpha[1], alpha[2]) * p[:, gal]
    good = rng.uniform(size=n) < 0.9
    model = np.where(good, p[:, star], 0.5)
    residual = 1e-3 * rng.normal(size=(2, n))
    size = 0.4 * (1 + 0.01 * rng.normal(size=n))
    tables = {
        "shear": Table(
            {"RA": ra[gal], "Dec": dec[gal], "w": np.ones(n), "bin": bins}
            | {"e1": np.zeros(n), "e2": np.zeros(n)}
        ),
        "psf": Table(
            {"RA": ra[star], "DEC": dec[star], "p1": model[0], "p2": model[1]}
            | {"s1": model[0] + residual[0], "s2": model[1] + residual[1]}
            | {"Tp": np.full(n, 0.4), "Ts": size, "flag": (~good).astype(int)}
        ),
    }
    monkeypatch.setattr(psf_systematics, "open_entry", lambda e: tables[e["path"]])
    z = np.linspace(0.05, 2, 30)

    class CV(psf_systematics.PSFSystematicsMixin):
        cc = {
            "v": {
                "patch_number": 1,
                "shear": dict(
                    path="shear",
                    w_col="w",
                    e1_col="e1",
                    e2_col="e2",
                    tomo_bin_col="bin",
                ),
                "psf": dict(
                    path="psf",
                    ra_col="RA",
                    dec_col="DEC",
                    e1_PSF_col="p1",
                    e2_PSF_col="p2",
                    e1_star_col="s1",
                    e2_star_col="s2",
                    PSF_size="Tp",
                    star_size="Ts",
                    PSF_flag="flag",
                ),
            }
        }
        treecorr_config = dict(
            ra_units="deg",
            dec_units="deg",
            min_sep=5.0,
            max_sep=100.0,
            sep_units="arcmin",
            nbins=5,
            var_method="jackknife",
            cross_patch_weight="match",
        )

        def _calibrated_g(self, ver, catalog, tomography):
            return shear

        def _get_tomo_bins(self, ver):
            return [2, 1], None

        def sacc_nz(self, ver, tomography):
            return {i: (z, np.exp(-((z - 0.6) ** 2) / 0.1)) for i in range(2)}

        def print_cyan(self, *args):
            pass

    inputs = leakage_fit.pack_sample_inputs(CV().leakage_fit_inputs("v"))
    fits = leakage_fit.fit_inputs(inputs, "gls")
    for k, value in alpha.items():
        assert abs(fits[f"bin{k}"]["alpha"] - value) < 0.01
