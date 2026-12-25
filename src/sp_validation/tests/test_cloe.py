"""Known-answer checks of sp_validation.cloe: operators, data vectors, scale cuts,
systematics, pure-JAX theory, likelihood, and sampler probe."""

import json
import re

import numpy as np
import numpy.testing as npt
import pytest
from scipy.special import eval_legendre

from sp_validation import cloe, sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import operators as ops
from sp_validation.cloe.survey import Survey


# --------------------------------------------------------------------------- #
# operators
# --------------------------------------------------------------------------- #
def test_wigner_d_closed_forms():
    theta = np.linspace(0.01, 3.1, 7)
    x = np.cos(theta)
    d00 = ops.wigner_d(10, 0, 0, theta)
    for ell in range(11):
        npt.assert_allclose(d00[ell], eval_legendre(ell, x), atol=1e-12)
    npt.assert_allclose(ops.wigner_d(2, 2, 2, theta)[2], ((1 + x) / 2) ** 2, atol=1e-14)
    npt.assert_allclose(
        ops.wigner_d(2, 2, -2, theta)[2], ((1 - x) / 2) ** 2, atol=1e-14
    )
    npt.assert_allclose(
        ops.wigner_d(2, 2, 0, theta)[2], np.sqrt(3 / 8) * np.sin(theta) ** 2, atol=1e-14
    )


@pytest.mark.parametrize("stat", ["xip", "xim", "gammat", "w"])
def test_points_invert_by_orthogonality(stat):
    """C_ell = 2 pi int xi(theta) d^ell_{mn} sin(theta) dtheta, back from points."""
    lmax = 40
    rng = np.random.default_rng(1)
    cl = rng.uniform(0.5, 1.5, lmax + 1)
    cl[:2] = 0
    x, w = np.polynomial.legendre.leggauss(200)
    theta = np.arccos(x)
    xi = ops.points(stat, theta, lmax) @ cl
    m, n = ops.WIGNER[stat]
    d = ops.wigner_d(lmax, m, n, theta)
    back = 2 * np.pi * d @ (w * xi)
    npt.assert_allclose(back[2:], cl[2:], rtol=1e-10)


def test_angular_is_the_area_average_of_points():
    edges = np.radians([1.0, 1.5])  # one annulus, 1 to 1.5 degrees
    lmax = 300
    t = np.linspace(*edges, 4001)
    weight = np.sin(t) / np.trapezoid(np.sin(t), t)
    direct = np.trapezoid(weight[:, None] * ops.points("xip", t, lmax), t, axis=0)
    npt.assert_allclose(ops.angular("xip", edges, lmax)[0], direct, atol=1e-6)


@pytest.mark.parametrize("stat", ["w", "gammat", "xip", "xim"])
def test_angular_resolves_wide_annuli_at_high_lmax(stat):
    """Adaptive quadrature resolves rapid Wigner-d oscillations across wide bins."""
    edges = np.array([190.0, 250.0]) * ops.ARCMIN
    lmax = 12000
    got = ops.angular(stat, edges, lmax)[0]
    ref = ops.angular(stat, edges, lmax, nodes=1024)[0]
    npt.assert_allclose(got, ref, atol=1e-8, rtol=1e-10)


# --------------------------------------------------------------------------- #
# the SACC data vector and its cuts
# --------------------------------------------------------------------------- #
def three_by_two(order):
    """A small 3x2pt SACC: one lens, two sources, three bands per spectrum,
    random windows and covariance, spectra inserted in ``order``."""
    rng = np.random.default_rng(0)
    z = np.linspace(0.01, 2.0, 200)
    nz = [np.exp(-((z - m) ** 2) / 0.02) for m in (0.4, 0.8, 0.3)]
    s = sacc_io.new_sacc([(z, nz[0]), (z, nz[1])], lens_nz=[(z, nz[2])])
    spectra = {
        "gg": (sacc_io.CL_GG, ("lens_0", "lens_0")),
        "gl0": (sacc_io.CL_GE, ("source_0", "lens_0")),
        "ll01": (sacc_io.CL_EE, ("source_0", "source_1")),
    }
    ell = np.arange(51.0)
    windows = {}
    for key in order:
        dtype, tracers = spectra[key]
        windows[key] = rng.uniform(size=(51, 3))
        sacc_io.add_cl(
            s,
            dtype,
            tracers,
            [10.0, 25.0, 40.0],
            rng.normal(size=3),
            window_ells=ell,
            window_weights=windows[key],
        )
    a = rng.normal(size=(9, 9))
    s.add_covariance(a @ a.T + 9 * np.eye(9))
    return s, windows


def test_vector_from_sacc_reads_windows_data_and_covariance():
    s, windows = three_by_two(["ll01", "gg", "gl0"])
    vec = cloe.DataVector.from_sacc(s)
    assert sorted(vec.pairs) == [("G0", "G0"), ("L0", "G0"), ("L0", "L1")]
    assert vec.gc_bins == [0] and vec.wl_bins == [0, 1]
    for i, (key, pair) in enumerate(zip(vec.keys, vec.pairs)):
        name = {("G0", "G0"): "gg", ("L0", "G0"): "gl0", ("L0", "L1"): "ll01"}[pair]
        cl = 1 / np.maximum(np.arange(51.0) * np.arange(1.0, 52.0), 1)
        cl[:2] = 0
        nodes = cl[vec.ells.astype(int)]
        npt.assert_allclose(
            vec.operators[i] @ nodes, windows[name].T @ cl, rtol=1e-10, atol=1e-15
        )
        rows = s.indices(
            *{
                "gg": (sacc_io.CL_GG, ("lens_0", "lens_0")),
                "gl0": (sacc_io.CL_GE, ("source_0", "lens_0")),
                "ll01": (sacc_io.CL_EE, ("source_0", "source_1")),
            }[name]
        )
        npt.assert_array_equal(vec.data[3 * i : 3 * i + 3], s.mean[rows])
    index = np.concatenate(
        [
            s.indices(d, t)
            for d, t in [
                (dt, tuple(p))
                for dt in s.get_data_types()
                for p in s.get_tracer_combinations(dt)
            ]
        ]
    )
    npt.assert_allclose(
        vec.icov @ s.covariance.dense[np.ix_(index, index)], np.eye(9), atol=1e-10
    )


def test_vector_reads_e_modes_only():
    """A pseudo-C_ell SACC with EE, BB and EB gives the DataVector of its EE alone,
    and cut drops the B modes."""
    rng = np.random.default_rng(2)
    z = np.linspace(0.01, 2.0, 200)
    nz = [(z, np.exp(-((z - m) ** 2) / 0.02)) for m in (0.4, 0.8)]
    ell, w = np.arange(51.0), rng.uniform(size=(51, 3))
    cl = rng.normal(size=(3, 3))
    a = rng.normal(size=(9, 9))
    cov = a @ a.T + 9 * np.eye(9)
    full, ee = sacc_io.new_sacc(nz), sacc_io.new_sacc(nz)
    kw = dict(window_ells=ell, window_weights=w)
    sacc_io.add_pseudo_cl(full, (0, 1), [10.0, 25.0, 40.0], *cl, **kw)
    sacc_io.add_pseudo_cl(ee, (0, 1), [10.0, 25.0, 40.0], cl[0], **kw)
    full.add_covariance(cov)
    ee.add_covariance(cov[:3, :3])
    a, b = cloe.DataVector.from_sacc(full), cloe.DataVector.from_sacc(ee)
    assert a.keys == b.keys == [f"{sacc_io.CL_EE}:L0xL1"]
    npt.assert_array_equal(a.operators, b.operators)
    npt.assert_array_equal(a.data, b.data)
    npt.assert_allclose(a.icov, b.icov)
    kept = cloe.cut(full, families=("LL",), shear=(0, 100))
    assert {d.data_type for d in kept.data} == {sacc_io.CL_EE}


def test_reads_follows_magnification_and_engine():
    z = np.arange(0.005, 2.0, 0.01)
    nz = {"G0": (z, np.exp(-((z - 0.3) ** 2) / 0.01))}
    block = [cloe.Block("cl", [("G0", "G0")], np.ones((1, 101)))]
    on = cloe.DataVector(block, nz, magnification=True)
    off = cloe.DataVector(block, nz, engine="camb_mead2020")
    assert cloe.reads(on, "mag_slope_0") and cloe.reads(on, "HMCode_logT_AGN")
    assert not cloe.reads(off, "mag_slope_0") and not cloe.reads(off, "HMCode_logT_AGN")
    assert cloe.reads(off, "bias_0") and not cloe.reads(off, "bias_1")


def test_cut_keeps_shear_range_lens_autos_and_pairs():
    s, _ = three_by_two(["gg", "gl0", "ll01"])
    shear = cloe.cut(s, families=("LL",), shear=(20, 50))
    assert [d.get_tag("ell") for d in shear.data] == [25.0, 40.0]
    assert shear.covariance.dense.shape == (2, 2)
    reference = dict(Omega_c=0.26, Omega_b=0.05, h=0.7, n_s=0.96, A_s=2.1e-9, m_nu=0.06)
    lens = cloe.cut(
        s,
        shear=(0, 100),
        lens_ell_min=15,
        lens_k_max={"GG": 0.1, "GL": 0.1},
        lens_source_pairs=[],
        reference=reference,
    )
    kinds = [(d.data_type, d.get_tag("ell")) for d in lens.data]
    assert kinds == [(sacc_io.CL_GG, 25.0), (sacc_io.CL_GG, 40.0)] + [
        (sacc_io.CL_EE, e) for e in (10.0, 25.0, 40.0)
    ]
    tight = cloe.cut(
        s,
        families=("GG",),
        lens_ell_min=15,
        lens_k_max={"GG": 0.04},
        reference=reference,
    )
    assert [d.get_tag("ell") for d in tight.data] == [25.0]


# --------------------------------------------------------------------------- #
# the theory and likelihood
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_likelihood_noiseless_vector_and_s8_basis():
    """A filled vector has chi^2 = 0 at its point and a finite gradient; in the S8
    basis the derived S8 is the sampled one."""
    import jax
    import jax.numpy as jnp

    z = np.arange(0.005, 3.0, 0.01)
    nz = {
        "L0": (z, np.exp(-((z - 0.6) ** 2) / 0.05)),
        "L1": (z, np.exp(-((z - 1.0) ** 2) / 0.08)),
    }
    ell = np.arange(1001)
    edges = np.geomspace(30, 1000, 9).astype(int)
    window = np.array([(ell >= a) & (ell < b) for a, b in zip(edges[:-1], edges[1:])])
    window = window / window.sum(1, keepdims=True)
    pairs = [("L0", "L0"), ("L0", "L1"), ("L1", "L1")]
    vec = cloe.DataVector([cloe.Block("cl", pairs, window)], nz, cov=np.eye(24) * 1e-20)
    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    names = ["S8", "omch2", "h", "A_IA"]
    model = cloe.Likelihood(vec, names, fixed=fixed)
    theta = jnp.array([0.8, 0.12, 0.68, 0.5])
    model.fill(theta)
    assert float(model.chi2(theta)) == pytest.approx(0, abs=1e-6)
    grad = jax.grad(model.loglike)(theta + jnp.array([0.01, 0, 0, 0]))
    assert np.all(np.isfinite(np.asarray(grad))) and float(grad[0]) < 0
    npt.assert_allclose(float(model.derived(theta)[1]), 0.8, rtol=1e-4)


# --------------------------------------------------------------------------- #
# multi-statistic SACC: xi_pm, COSEBIs, and PSF leakage
# --------------------------------------------------------------------------- #
def _multi_stat_shear_sacc():
    """A 2-bin cosmic-shear SACC holding reporting + integration xi_pm, pseudo-C_l,
    COSEBIs E/B, and PSF rho/tau with a block-diagonal covariance."""
    rng = np.random.default_rng(7)
    z = np.arange(0.0, 2.51, 0.05)
    nz = [
        (z, np.exp(-((z - 0.5) ** 2) / 0.02)),
        (z, np.exp(-((z - 0.9) ** 2) / 0.03)),
    ]
    s = sacc_io.new_sacc(nz)
    edges = np.geomspace(1.0, 250.0, 11)
    theta_nom = np.sqrt(edges[:-1] * edges[1:])
    theta = theta_nom * 1.01
    blocks = []

    def _pd_cov(n, scale=1e-10):
        a = rng.normal(size=(n, n))
        return scale * (a @ a.T + n * np.eye(n))

    xi_start = len(s.data)
    for pair in [(0, 0), (0, 1), (1, 1)]:
        sacc_io.add_xi(
            s,
            pair,
            theta,
            rng.normal(scale=1e-5, size=len(theta)),
            rng.normal(scale=1e-5, size=len(theta)),
            grid="reporting",
            theta_nom=theta_nom,
        )
    blocks.append((range(xi_start, len(s.data)), _pd_cov(len(s.data) - xi_start)))

    int_start = len(s.data)
    theta_int = np.geomspace(0.5, 300.0, 12)
    sacc_io.add_xi(
        s,
        (0, 0),
        theta_int,
        np.zeros_like(theta_int),
        np.zeros_like(theta_int),
        grid="integration",
    )
    blocks.append((range(int_start, len(s.data)), _pd_cov(len(s.data) - int_start)))

    cl_start = len(s.data)
    ell = np.arange(51.0)
    w = rng.uniform(size=(51, 4))
    for pair in [(0, 0), (0, 1), (1, 1)]:
        sacc_io.add_pseudo_cl(
            s,
            pair,
            [10.0, 20.0, 30.0, 40.0],
            rng.normal(scale=1e-8, size=4),
            cl_bb=rng.normal(scale=1e-9, size=4),
            window_ells=ell,
            window_weights=w,
        )
    blocks.append((range(cl_start, len(s.data)), _pd_cov(len(s.data) - cl_start)))

    cos_start = len(s.data)
    for pair in [(0, 0), (0, 1), (1, 1)]:
        sacc_io.add_cosebis(
            s,
            pair,
            rng.normal(scale=1e-10, size=6),
            (12.0, 83.0),
            Bn=rng.normal(scale=1e-11, size=6),
        )
    blocks.append((range(cos_start, len(s.data)), _pd_cov(len(s.data) - cos_start)))

    rho_start = len(s.data)
    rho_shapes = [
        (theta / 10.0) ** (-0.4),
        (theta / 10.0) ** (-0.9),
        (theta / 10.0) ** (-0.65) * 0.7,
        (theta / 10.0) ** (-1.15) * 0.5,
        (theta / 10.0) ** (-0.8) * 0.4,
        (theta / 10.0) ** (-0.55) * 0.3,
    ]
    for k in range(6):
        sacc_io.add_rho(
            s,
            k,
            theta,
            (k + 1) * 1e-6 * rho_shapes[k],
            (k + 1) * 2e-6 * rho_shapes[k],
        )
    blocks.append((range(rho_start, len(s.data)), _pd_cov(len(s.data) - rho_start)))

    tau_start = len(s.data)
    for b in (0, 1):
        for k in (0, 2, 5):
            sacc_io.add_tau(
                s,
                (b, 0),
                k,
                theta,
                rng.normal(scale=1e-6, size=len(theta)),
                rng.normal(scale=1e-6, size=len(theta)),
            )
    blocks.append((range(tau_start, len(s.data)), _pd_cov(len(s.data) - tau_start)))

    sacc_io.assemble_covariance(s, blocks)
    return s


def test_cut_and_vector_from_sacc_xi_cosebis_and_psf():
    s = _multi_stat_shear_sacc()
    with pytest.raises(ValueError, match="pass statistic="):
        cloe.DataVector.from_sacc(s)

    kept_xi = cloe.cut(s, statistic="xi", theta=(10.0, 100.0), drop_bins=(1,))
    assert {d.data_type for d in kept_xi.data} == {sacc_io.XI_PLUS, sacc_io.XI_MINUS}
    assert all(d.tracers == ("source_0", "source_0") for d in kept_xi.data)
    for kind in ("hankel", "points", "angular"):
        vec = cloe.DataVector.from_sacc(kept_xi, xi_operator=kind, xi_lmax=500)
        assert vec.wl_bins == [0]
        assert len(vec.data) == len(kept_xi.data)
        npt.assert_allclose(vec.icov @ vec.cov, np.eye(len(vec.data)), atol=1e-9)

    kept_cos = cloe.cut(s, statistic="cosebis", scale_cut=(12.0, 83.0), modes=(1, 4))
    assert len(kept_cos.data) == 3 * 4
    vec_cos = cloe.DataVector.from_sacc(
        kept_cos, cosebis_lmax=500, cosebis_n_fine=200, xi_operator="hankel"
    )
    assert len(vec_cos.data) == 12
    assert vec_cos.wl_bins == [0, 1]

    kept_psf = cloe.cut(s, statistic="xi", theta=(10.0, 100.0), include_psf=True)
    vec_psf = cloe.DataVector.from_sacc(kept_psf, statistic="xi", xi_lmax=500, psf=True)
    assert vec_psf.psf is not None and vec_psf.psf.use_eta is True
    assert (
        cloe.reads(vec_psf, "psf_alpha")
        and cloe.reads(vec_psf, "psf_beta")
        and cloe.reads(vec_psf, "psf_eta")
    )
    assert (
        cloe.reads(vec_psf, "psf_alpha_0")
        and cloe.reads(vec_psf, "psf_eta_1")
        and not cloe.reads(vec_psf, "psf_alpha_5")
        and not cloe.reads(vec_psf, "psf_eta_5")
    )
    n_xi = sum(
        1 for d in kept_psf.data if d.data_type in (sacc_io.XI_PLUS, sacc_io.XI_MINUS)
    )
    n_tau = 3 * 2 * 10
    assert len(vec_psf.data) == n_xi + n_tau
    assert len(vec_psf.labels) == n_xi + n_tau

    kept_2p = cloe.cut(
        s, statistic="xi", theta=(10.0, 100.0), include_psf=True, psf_use_eta=False
    )
    vec_2p = cloe.DataVector.from_sacc(
        kept_2p, statistic="xi", xi_lmax=500, psf=True, psf_use_eta=False
    )
    assert vec_2p.psf.use_eta is False
    assert not cloe.reads(vec_2p, "psf_eta") and not cloe.reads(vec_2p, "psf_eta_0")
    assert len(vec_2p.data) == n_xi + 2 * 2 * 10

    kept_notau = cloe.cut(
        s,
        statistic="xi",
        theta=(10.0, 100.0),
        include_psf=True,
        psf_include_tau=False,
    )
    assert not any("tau" in d.data_type for d in kept_notau.data)
    vec_notau = cloe.DataVector.from_sacc(
        kept_notau, statistic="xi", xi_lmax=500, psf=True, psf_include_tau=False
    )
    assert len(vec_notau.data) == n_xi and len(vec_notau.psf.tau_bin) == 0


@pytest.mark.slow
def test_rung1_noiseless_readback_xi_cosebis_and_psf():
    """Rung-1 defining property: noiseless read-back gives chi^2 = 0 and finite
    gradients matching finite differences for xi_pm, COSEBIs, and xi_pm + PSF
    (with xi_sys added after multiplicative shear bias m)."""
    import jax
    import jax.numpy as jnp

    s = _multi_stat_shear_sacc()
    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)

    kept_psf = cloe.cut(
        s, statistic="xi", theta=(10.0, 100.0), drop_bins=(1,), include_psf=True
    )
    vec_psf = cloe.DataVector.from_sacc(
        kept_psf, statistic="xi", xi_lmax=2000, psf=True
    )
    names = ["S8", "omch2", "h", "A_IA", "m_0", "psf_alpha", "psf_beta", "psf_eta"]
    model_psf = cloe.Likelihood(vec_psf, names, fixed=fixed)
    theta0 = jnp.array([0.8, 0.12, 0.68, 0.5, 0.02, 0.05, 1.2, -0.35])
    model_psf.fill(theta0)
    assert float(model_psf.chi2(theta0)) == pytest.approx(0.0, abs=1e-6)

    theta_nopsf = jnp.array([0.8, 0.12, 0.68, 0.5, 0.02, 0.0, 0.0, 0.0])
    diff_psf = np.asarray(model_psf.model(theta0) - model_psf.model(theta_nopsf))
    n_xi = len(vec_psf.psf.xi_indices)
    alpha, beta, eta = 0.05, 1.2, -0.35
    expect_xi_sys = (
        alpha**2 * vec_psf.psf.xi_rho0
        + beta**2 * vec_psf.psf.xi_rho1
        + 2 * alpha * beta * vec_psf.psf.xi_rho2
        + eta**2 * vec_psf.psf.xi_rho3
        + 2 * beta * eta * vec_psf.psf.xi_rho4
        + 2 * alpha * eta * vec_psf.psf.xi_rho5
    )
    expect_tau = (
        alpha * vec_psf.psf.tau_rho_alpha
        + beta * vec_psf.psf.tau_rho_beta
        + eta * vec_psf.psf.tau_rho_eta
    )
    npt.assert_allclose(diff_psf[:n_xi], expect_xi_sys, rtol=1e-12)
    npt.assert_allclose(diff_psf[n_xi:], expect_tau, rtol=1e-12)

    pt = theta0 + jnp.array([0.005, 0, 0, 0, 0, 0.01, -0.05, 0.08])
    grad = np.asarray(jax.grad(model_psf.loglike)(pt))
    assert np.all(np.isfinite(grad))
    eps = 1e-6
    for idx in (5, 7):
        fd = (
            float(model_psf.loglike(pt.at[idx].add(eps)))
            - float(model_psf.loglike(pt.at[idx].add(-eps)))
        ) / (2 * eps)
        npt.assert_allclose(grad[idx], fd, rtol=1e-4)

    kept_cos = cloe.cut(s, statistic="cosebis", scale_cut=(12.0, 83.0), modes=(1, 4))
    vec_cos = cloe.DataVector.from_sacc(kept_cos, cosebis_lmax=2000, cosebis_n_fine=200)
    model_cos = cloe.Likelihood(vec_cos, ["S8", "omch2", "h", "A_IA"], fixed=fixed)
    th_cos = jnp.array([0.8, 0.12, 0.68, 0.5])
    model_cos.fill(th_cos)
    assert float(model_cos.chi2(th_cos)) == pytest.approx(0.0, abs=1e-6)
    g_cos = np.asarray(jax.grad(model_cos.loglike)(th_cos + jnp.array([0.01, 0, 0, 0])))
    assert np.all(np.isfinite(g_cos)) and g_cos[0] < 0

    oob = jnp.array([0.20, 0.24, 0.65, 0.0])
    assert not bool(jax.jit(model_cos.spectra)(oob)[1]["in_box"])
    assert float(jax.jit(model_cos.loglike)(oob)) <= -1e299

    from sp_validation.cloe import probe as cloe_probe

    model_probe = cloe_probe.build_model(
        {
            "engine": "cosmopower_mead2020_feedback",
            "statistic": "xi",
            "psf": True,
            "xi_lmax": 2000,
        },
        {"theta": (10.0, 100.0), "drop_bins": (1,), "grid": "reporting"},
        s,
        ["S8", "omch2", "h", "A_IA", "m_0", "psf_alpha", "psf_beta", "psf_eta"],
        fixed,
    )
    assert model_probe.vector.psf is not None
    assert model_probe.enforce_box is True
    assert len(model_probe.data) == len(vec_psf.data)
    npt.assert_allclose(
        np.asarray(model_probe.model(theta0)),
        np.asarray(model_psf.model(theta0)),
        rtol=1e-12,
    )
    assert (
        float(
            jax.jit(model_probe.loglike)(jnp.array([0.20, 0.24, 0.65, 0, 0, 0, 0, 0]))
        )
        <= -1e299
    )


@pytest.mark.slow
def test_predict_multi_stat_sacc_in_box_and_box_edge_fraction():
    """cloe.predict evaluates xi_pm (all grids), pseudo-C_l, and COSEBIs in one pass,
    leaves B-modes and rho/tau at zero, matches Likelihood.model, and enforces LCDM/box."""
    import jax
    import jax.numpy as jnp

    from sp_validation.cloe import theory as cloe_theory

    s = _multi_stat_shear_sacc()
    fid = dict(
        S8=0.82,
        Omega_m=0.315,
        Omega_b=0.049,
        h=0.674,
        n_s=0.965,
        m_nu=0.06,
        w0=-1.0,
        wa=0.0,
        logT_AGN=7.8,
        A_IA=0.5,
    )
    pred = cloe.predict(fid, s, xi_lmax=2000, cosebis_lmax=2000, cosebis_n_fine=200)
    assert pred.shape == (len(s.mean),)
    assert np.all(np.isfinite(pred))

    nu0 = cloe_theory.nu_density_today(0.06)
    ombh2 = fid["Omega_b"] * fid["h"] ** 2
    omch2 = fid["Omega_m"] * fid["h"] ** 2 - ombh2 - nu0
    native = dict(
        S8=fid["S8"],
        omch2=omch2,
        ombh2=ombh2,
        h=fid["h"],
        n_s=fid["n_s"],
        m_nu=fid["m_nu"],
        HMCode_logT_AGN=fid["logT_AGN"],
        A_IA=fid["A_IA"],
    )
    pred_native = cloe.predict(
        native, s, xi_lmax=2000, cosebis_lmax=2000, cosebis_n_fine=200
    )
    npt.assert_allclose(pred, pred_native, rtol=1e-12, atol=1e-16)

    for i, dp in enumerate(s.data):
        if dp.data_type in cloe_data.ZERO_COSMO_TYPES:
            assert pred[i] == 0.0
        else:
            assert pred[i] != 0.0

    sampled_names = [k for k in native if k != "m_nu"]
    sampled_theta = jnp.asarray([native[k] for k in sampled_names], dtype=float)
    for stat, extra in [
        ("xi", dict(xi_lmax=2000)),
        ("cosebis", dict(cosebis_lmax=2000, cosebis_n_fine=200)),
        ("cl", {}),
    ]:
        sub = cloe.cut(s, statistic=stat)
        vec = cloe.DataVector.from_sacc(sub, statistic=stat, **extra)
        mod = cloe.Likelihood(vec, sampled_names, fixed={"m_nu": native["m_nu"]})
        expected = np.asarray(jax.jit(mod.model)(sampled_theta))
        sub_pred = cloe.predict(
            fid, sub, xi_lmax=2000, cosebis_lmax=2000, cosebis_n_fine=200
        )
        assert vec.rows is not None and len(vec.rows) == len(expected)
        npt.assert_allclose(sub_pred[vec.rows], expected, rtol=1e-12, atol=1e-16)

    assert cloe.in_emulator_box(fid) is True
    assert cloe.in_emulator_box(native) is True
    assert cloe.in_emulator_box({**fid, "S8": 0.20, "Omega_m": 0.55}) is False

    lcdm = cloe.predict(fid, sub, xi_lmax=500, cosebis_lmax=500)
    same = cloe.predict({**fid, "w0": -1.0}, sub, xi_lmax=500, cosebis_lmax=500)
    npt.assert_array_equal(same, lcdm)
    with pytest.raises(ValueError, match="emulator training box"):
        cloe.predict(
            {**fid, "S8": 0.20, "Omega_m": 0.55}, s, xi_lmax=500, cosebis_lmax=500
        )

    s3, _ = three_by_two(["gg", "gl0", "ll01"])
    pred3 = cloe.predict({**fid, "bias_0": 1.6}, s3)
    assert pred3.shape == (len(s3.mean),) and np.all(pred3 > 0)

    sub_xi = cloe.cut(s, statistic="xi", drop_bins=(1,))
    vec_xi = cloe.DataVector.from_sacc(sub_xi, statistic="xi", xi_lmax=500)
    fixed_base = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    mod_s8 = cloe.Likelihood(vec_xi, ["S8", "omch2", "h"], fixed=fixed_base)
    interior = np.array([0.82, 0.12, 0.68])
    edge = np.array([0.20, 0.24, 0.65])
    arr = np.vstack([interior, interior, edge])
    assert cloe.box_edge_fraction(mod_s8, arr) == pytest.approx(1.0 / 3.0)
    assert cloe.box_edge_fraction(
        mod_s8,
        {"S8": arr[:, 0], "omch2": arr[:, 1], "h": arr[:, 2]},
        weights=np.array([0.25, 0.25, 0.5]),
    ) == pytest.approx(0.5)


@pytest.mark.slow
def test_custom_additive_systematic_extensibility():
    """A new AdditiveSystematic composes cleanly into DataVector + Likelihood."""
    import jax.numpy as jnp

    class ConstantOffset:
        extra_labels = []

        def parameter_names(self, wl_bins, gc_bins):
            return {"c_offset"}

        def apply(self, vec, get_param, wl_bins):
            return vec + get_param("c_offset", 0.0)

    z = np.arange(0.005, 2.0, 0.01)
    nz = {"L0": (z, np.exp(-((z - 0.6) ** 2) / 0.05))}
    op = np.ones((2, 101)) / 101.0
    vec = cloe.DataVector(
        [cloe.Block("cl", [("L0", "L0")], op)],
        nz,
        systematics=(ConstantOffset(),),
    )
    assert cloe.reads(vec, "c_offset")
    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    mod = cloe.Likelihood(vec, ["S8", "omch2", "h", "c_offset"], fixed=fixed)
    th0 = jnp.array([0.8, 0.12, 0.68, 0.0])
    th1 = jnp.array([0.8, 0.12, 0.68, 1e-4])
    npt.assert_allclose(np.asarray(mod.model(th1) - mod.model(th0)), 1e-4, rtol=1e-12)


def test_cut_rejects_misspelled_and_mismatched_kwargs():
    s = _multi_stat_shear_sacc()
    with pytest.raises(TypeError):
        cloe.cut(s, statistic="xi", xi_minu=(10.0, 100.0))
    with pytest.raises(TypeError):
        cloe.cut(s, statistic="cl", shaer=(20.0, 50.0))
    with pytest.raises(TypeError):
        cloe.cut(s, statistic="cosebis", theta=(10.0, 100.0))


@pytest.mark.slow
def test_validation_rejects_missing_required_and_misspelled_params():
    """Missing required parameters and unknown/misspelled names raise loudly."""
    s3, _ = three_by_two(["gg", "gl0", "ll01"])
    fid = dict(
        S8=0.82,
        Omega_m=0.315,
        Omega_b=0.049,
        h=0.674,
        n_s=0.965,
        m_nu=0.06,
        logT_AGN=7.8,
        A_IA=0.5,
        eta_IA=1.0,
    )
    # Missing required lens bias_0 raises instead of returning NaN
    with pytest.raises(ValueError, match="bias_0"):
        cloe.predict(fid, s3)
    # Misspelled parameter in predict raises instead of being silently dropped
    with pytest.raises(ValueError, match="A_ia"):
        cloe.predict({**fid, "bias_0": 1.5, "A_ia": 0.5}, s3)
    # z_pivot_IA from AnalysisCosmology.to_params() is accepted and respected
    p_a = cloe.predict({**fid, "bias_0": 1.5, "z_pivot_IA": 0.62}, s3)
    p_b = cloe.predict({**fid, "bias_0": 1.5, "z_pivot_IA": 1.20}, s3)
    assert not np.allclose(p_a, p_b)

    # Misspelled parameter in probe.build_model raises instead of being pruned away
    from sp_validation.cloe import probe as cloe_probe

    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    with pytest.raises(ValueError, match="A_ia"):
        cloe_probe.build_model(
            {"engine": "cosmopower_mead2020_feedback"},
            {"families": ("LL",)},
            s3,
            ["S8", "omch2", "h", "A_ia"],
            fixed,
        )
    with pytest.raises(ValueError, match="logT_AGN"):
        cloe_probe.build_model(
            {"engine": "cosmopower_mead2020_feedback"},
            {"families": ("LL",)},
            s3,
            ["S8", "omch2", "h"],
            {**fixed, "logT_AGN": 7.3},
        )


# --------------------------------------------------------------------------- #
# multiplicative shear bias
# --------------------------------------------------------------------------- #
def test_shared_shear_bias_scales_xi_pm():
    """xi_pm scales by (1 + m_i)(1 + m_j), with the shared ``m`` setting bin 0
    and ``m_1`` overriding it for bin 1; one probe, one likelihood, for CI."""
    import jax.numpy as jnp

    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    fixed |= dict(S8=0.8, omch2=0.12, h=0.68, A_IA=0.5)
    s = cloe.cut(_multi_stat_shear_sacc(), statistic="xi")
    vec = cloe.DataVector.from_sacc(s, statistic="xi", xi_lmax=2000)
    like = cloe.Likelihood(vec, ["m", "m_1"], fixed=fixed)
    unbiased = np.asarray(like.model(jnp.zeros(2)))

    sources = [[int(i) for i in re.findall(r"L(\d)", str(lab))] for lab in vec.labels]
    assert {tuple(b) for b in sources} == {(0, 0), (0, 1), (1, 1)}
    m = (0.03, -0.02)
    expected = unbiased * np.array([np.prod([1 + m[i] for i in b]) for b in sources])
    npt.assert_allclose(like.model(jnp.array(m)), expected, rtol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("statistic", ["xi", "cosebis", "cl", "3x2pt"])
def test_shear_bias_scaling_and_gaussian_prior_gradient(statistic):
    """Shear scales by (1 + m_i)(1 + m_j), galaxy-galaxy lensing by (1 + m_i) and
    clustering not at all, for per-bin ``m_<i>`` and a shared ``m``; the posterior
    gradient in ``m`` under a Gaussian prior is the closed form."""
    import jax
    import jax.numpy as jnp

    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    fixed |= dict(S8=0.8, omch2=0.12, h=0.68, A_IA=0.5)
    if statistic == "3x2pt":
        s, _ = three_by_two(["gg", "gl0", "ll01"])
        vec = cloe.DataVector.from_sacc(s, magnification=True)
        fixed |= dict(bias_0=1.5, mag_slope_0=0.7)
    else:
        s = cloe.cut(_multi_stat_shear_sacc(), statistic=statistic)
        vec = cloe.DataVector.from_sacc(
            s, statistic=statistic, xi_lmax=2000, cosebis_lmax=2000, cosebis_n_fine=200
        )
    per_bin = cloe.Likelihood(vec, ["m_0", "m_1"], fixed=fixed)
    shared = cloe.Likelihood(vec, ["m"], fixed=fixed)
    override = cloe.Likelihood(vec, ["m", "m_1"], fixed=fixed)
    unbiased = np.asarray(per_bin.model(jnp.zeros(2)))

    # the source bins of each data point, from its "<...>L<i><...>" tracer labels
    sources = [[int(i) for i in re.findall(r"L(\d)", str(lab))] for lab in vec.labels]
    assert {len(b) for b in sources} == ({0, 1, 2} if statistic == "3x2pt" else {2})

    def scaled(m):
        return unbiased * np.array([np.prod([1 + m[i] for i in b]) for b in sources])

    m0, m1 = np.random.default_rng(3).normal(scale=0.03, size=2)
    for model, theta, m in [
        (per_bin, [m0, m1], (m0, m1)),
        (shared, [m0], (m0, m0)),
        (override, [m0, m1], (m0, m1)),
    ]:
        npt.assert_allclose(model.model(jnp.array(theta)), scaled(m), rtol=1e-10)

    mean, sigma = -0.017, 0.005
    prior = cloe.GaussianTransform(["m"], [mean], [[sigma**2]])
    sampled = cloe.Likelihood(vec, ["m_u"], fixed=fixed, transforms=(prior,))
    sampled.fill(jnp.zeros(1))
    u = 0.8
    m = mean + sigma * u
    n_shear = np.array([len(b) for b in sources])
    dmodel = n_shear * scaled((m, m)) / (1 + m)
    residual = scaled((m, m)) - sampled.data
    expected = -(residual @ vec.icov @ dmodel) - (m - mean) / sigma**2
    grad = jax.grad(lambda x: sampled.loglike(x) - 0.5 * x @ x)(jnp.array([u]))
    npt.assert_allclose(float(grad[0]) / sigma, expected, rtol=1e-8)


# --------------------------------------------------------------------------- #
# correlated Gaussian priors and three-parameter (alpha, beta, eta) PSF model
# --------------------------------------------------------------------------- #
def test_gaussian_transform_cholesky_roundtrip_and_samples():
    rng = np.random.default_rng(11)
    mean = np.array([0.005, 1.25, -0.4])
    a = np.array([[0.02, 0.0, 0.0], [0.05, 0.12, 0.0], [-0.25, 0.08, 0.30]])
    cov = a @ a.T
    t = cloe.GaussianTransform(("psf_alpha", "psf_beta", "psf_eta"), mean, cov)
    assert t.latent == ("psf_alpha_u", "psf_beta_u", "psf_eta_u")
    npt.assert_allclose(t.cholesky @ t.cholesky.T, cov, rtol=1e-13, atol=1e-16)

    u1 = np.array([0.5, -1.2, 0.8])
    x1 = t.forward(u1)
    npt.assert_allclose(x1, mean + t.cholesky @ u1, rtol=1e-14)
    npt.assert_allclose(t.inverse(x1), u1, rtol=1e-13)

    u_batch = rng.normal(size=(200_000, 3))
    x_batch = t.forward(u_batch)
    npt.assert_allclose(t.inverse(x_batch), u_batch, rtol=1e-12, atol=1e-13)
    npt.assert_allclose(x_batch.mean(axis=0), mean, atol=3e-3)
    npt.assert_allclose(np.cov(x_batch, rowvar=False), cov, rtol=2e-2, atol=1e-4)

    u_3d = rng.normal(size=(4, 5, 3))
    npt.assert_allclose(t.inverse(t.forward(u_3d)), u_3d, rtol=1e-12, atol=1e-13)

    t_marg = t.marginalize([0, 2])
    assert t_marg.parameters == ("psf_alpha", "psf_eta")
    assert t_marg.latent == ("psf_alpha_u", "psf_eta_u")
    npt.assert_allclose(t_marg.mean, mean[[0, 2]])
    npt.assert_allclose(t_marg.cov, cov[np.ix_([0, 2], [0, 2])])

    t_samp = cloe.GaussianTransform.from_samples(t.parameters, x_batch)
    npt.assert_allclose(t_samp.mean, mean, atol=3e-3)
    npt.assert_allclose(t_samp.cov, cov, rtol=2e-2, atol=1e-4)

    weights = np.ones(len(x_batch))
    t_w = cloe.GaussianTransform.from_samples(t.parameters, x_batch, weights=weights)
    npt.assert_allclose(t_w.mean, t_samp.mean, rtol=1e-13)
    npt.assert_allclose(t_w.cov, t_samp.cov, rtol=1e-13)


def test_gaussian_transform_validation_and_from_dict():
    mean = [0.0, 1.0]
    cov = [[1.0, 0.5], [0.5, 2.0]]
    t = cloe.GaussianTransform.from_dict(
        {"parameters": ["a", "b"], "mean": mean, "cov": cov, "latent": ["u0", "u1"]}
    )
    assert t.parameters == ("a", "b") and t.latent == ("u0", "u1")

    with pytest.raises(ValueError, match="unknown"):
        cloe.GaussianTransform.from_dict(
            {"parameters": ["a"], "mean": [0.0], "cov": [[1.0]], "extra": 1}
        )
    with pytest.raises(ValueError, match="missing"):
        cloe.GaussianTransform.from_dict({"parameters": ["a"], "mean": [0.0]})
    with pytest.raises(ValueError, match="symmetric"):
        cloe.GaussianTransform(["a", "b"], mean, [[1.0, 0.2], [0.9, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        cloe.GaussianTransform(["a", "b"], mean, [[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="latent length"):
        cloe.GaussianTransform(["a", "b"], mean, cov, latent=["u0"])


def test_data_vector_rejects_non_positive_definite_covariance():
    z = np.arange(0.005, 2.0, 0.01)
    nz = {"L0": (z, np.exp(-((z - 0.6) ** 2) / 0.05))}
    block = [cloe.Block("cl", [("L0", "L0")], np.ones((2, 51)))]
    with pytest.raises(ValueError, match="positive definite"):
        cloe.DataVector(block, nz, cov=np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="strictly positive"):
        cloe.DataVector(block, nz, cov=np.array([[1.0, 0.0], [0.0, -0.5]]))


def test_parameter_space_transform_validation():
    t = cloe.GaussianTransform(
        ("psf_alpha_0", "psf_beta_0", "psf_eta_0"),
        [0.0, 1.0, 0.0],
        np.diag([0.01, 0.04, 0.09]),
    )
    req = {"m_nu", "S8", "omch2", "ombh2", "h", "n_s"}
    allowed = req | {"psf_alpha_0", "psf_beta_0", "psf_eta_0"}
    base_fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965)

    space = cloe.ParameterSpace(
        ["S8", "omch2", "h", "psf_alpha_0_u", "psf_beta_0_u", "psf_eta_0_u"],
        base_fixed,
        required=req,
        allowed=allowed,
        transforms=(t,),
    )
    assert space.transformed_names == ("psf_alpha_0", "psf_beta_0", "psf_eta_0")

    with pytest.raises(ValueError, match="cannot be passed directly"):
        cloe.ParameterSpace(
            [
                "S8",
                "omch2",
                "h",
                "psf_alpha_0",
                "psf_alpha_0_u",
                "psf_beta_0_u",
                "psf_eta_0_u",
            ],
            base_fixed,
            required=req,
            allowed=allowed,
            transforms=(t,),
        )
    with pytest.raises(ValueError, match="neither sampled nor fixed"):
        cloe.ParameterSpace(
            ["S8", "omch2", "h", "psf_alpha_0_u", "psf_beta_0_u"],
            base_fixed,
            required=req,
            allowed=allowed,
            transforms=(t,),
        )
    with pytest.raises(ValueError, match="does not evaluate"):
        cloe.ParameterSpace(
            ["S8", "omch2", "h", "psf_alpha_0_u", "psf_beta_0_u", "psf_eta_0_u"],
            base_fixed,
            required=req,
            allowed=req,
            transforms=(t,),
        )
    with pytest.raises(ValueError, match="collide"):
        bad_latent = cloe.GaussianTransform(
            ("psf_alpha_0",), [0.0], [[0.01]], latent=("h",)
        )
        cloe.ParameterSpace(
            ["S8", "omch2", "h"],
            base_fixed,
            required=req,
            allowed=allowed,
            transforms=(bad_latent,),
        )


@pytest.mark.slow
def test_per_bin_psf_alpha_beta_eta_and_correlated_prior_equivalence():
    """Per-tomographic-bin (alpha_i, beta_i, eta_i) matches the exact quadratic
    form on auto and cross pairs, and xi-only + correlated unit-Gaussian prior
    from fit_tau_prior reproduces the joint xi+tau log-posterior and gradient
    to machine precision (both block-diagonal and cross-bin correlated)."""
    import jax
    import jax.numpy as jnp

    from sp_validation.cloe import probe as cloe_probe

    s = _multi_stat_shear_sacc()
    kept_joint = cloe.cut(s, statistic="xi", theta=(10.0, 100.0), include_psf=True)
    kept_notau = cloe.cut(
        s,
        statistic="xi",
        theta=(10.0, 100.0),
        include_psf=True,
        psf_include_tau=False,
    )
    fixed = dict(m_nu=0.06, ombh2=0.0224, n_s=0.965, HMCode_logT_AGN=7.8)
    cosmo_names = ["S8", "omch2", "h", "A_IA"]
    psf_names = [
        "psf_alpha_0",
        "psf_beta_0",
        "psf_eta_0",
        "psf_alpha_1",
        "psf_beta_1",
        "psf_eta_1",
    ]

    # Joint xi + tau likelihood with per-bin (alpha_i, beta_i, eta_i)
    vec_joint = cloe.DataVector.from_sacc(
        kept_joint, statistic="xi", xi_lmax=1500, psf=True
    )
    mod_joint = cloe.Likelihood(vec_joint, cosmo_names + psf_names, fixed=fixed)

    cosmo_pt = [0.8, 0.12, 0.68, 0.5]
    psf_vals = [0.04, 1.3, -0.5, -0.02, 0.9, 0.7]
    th_phys = jnp.array(cosmo_pt + psf_vals)
    th_zero = jnp.array(cosmo_pt + [0.0] * 6)
    diff = np.asarray(mod_joint.model(th_phys) - mod_joint.model(th_zero))
    psf = vec_joint.psf
    n_xi = len(psf.xi_indices)

    a_arr = np.array([psf_vals[0], psf_vals[3]])
    b_arr = np.array([psf_vals[1], psf_vals[4]])
    e_arr = np.array([psf_vals[2], psf_vals[5]])
    ia, ib = psf.xi_bin_a, psf.xi_bin_b
    expect_xi = (
        a_arr[ia] * a_arr[ib] * psf.xi_rho0
        + b_arr[ia] * b_arr[ib] * psf.xi_rho1
        + (a_arr[ia] * b_arr[ib] + b_arr[ia] * a_arr[ib]) * psf.xi_rho2
        + e_arr[ia] * e_arr[ib] * psf.xi_rho3
        + (b_arr[ia] * e_arr[ib] + e_arr[ia] * b_arr[ib]) * psf.xi_rho4
        + (a_arr[ia] * e_arr[ib] + e_arr[ia] * a_arr[ib]) * psf.xi_rho5
    )
    expect_tau = (
        a_arr[psf.tau_bin] * psf.tau_rho_alpha
        + b_arr[psf.tau_bin] * psf.tau_rho_beta
        + e_arr[psf.tau_bin] * psf.tau_rho_eta
    )
    npt.assert_allclose(diff[:n_xi], expect_xi, rtol=1e-12)
    npt.assert_allclose(diff[n_xi:], expect_tau, rtol=1e-12)

    # Exact equivalence: xi-only + correlated unit-Gaussian prior from fit_tau_prior
    # (_multi_stat_shear_sacc has dense tau covariance across bins, so joint=None yields 1 joint transform)
    transforms = cloe.PsfLeakage.fit_tau_prior(kept_joint)
    assert len(transforms) == 1 and transforms[0].parameters == tuple(psf_names)
    t_joint = transforms[0]
    latent_names = list(t_joint.latent)

    vec_notau = cloe.DataVector.from_sacc(
        kept_notau, statistic="xi", xi_lmax=1500, psf=True, psf_include_tau=False
    )
    mod_prior = cloe.Likelihood(
        vec_notau, cosmo_names + latent_names, fixed=fixed, transforms=transforms
    )
    assert mod_prior.derived_names == cloe.Likelihood.DERIVED + tuple(psf_names)

    rng = np.random.default_rng(19)
    offsets = []
    for _ in range(4):
        u = rng.normal(size=6)
        x = t_joint.forward(u)
        th_u = jnp.array(cosmo_pt + u.tolist())
        th_x = jnp.array(cosmo_pt + x.tolist())
        npt.assert_allclose(
            np.asarray(mod_prior.model(th_u)),
            np.asarray(mod_joint.model(th_x))[:n_xi],
            rtol=1e-12,
        )
        ll_prior_post = float(mod_prior.loglike(th_u)) - 0.5 * float(np.dot(u, u))
        ll_joint_post = float(mod_joint.loglike(th_x))
        offsets.append(ll_prior_post - ll_joint_post)
        derived = np.asarray(mod_prior.derived(th_u))
        npt.assert_allclose(derived[3:], x, rtol=1e-12)

    # Difference is a pure constant (0.5 * chi2_tau_min) independent of u
    npt.assert_allclose(offsets, offsets[0], rtol=1e-10, atol=1e-10)

    # Chain-rule gradient check w.r.t. u
    u0 = rng.normal(size=6)
    x0 = t_joint.forward(u0)
    th_u0 = jnp.array(cosmo_pt + u0.tolist())
    th_x0 = jnp.array(cosmo_pt + x0.tolist())
    grad_prior_post = np.asarray(
        jax.grad(lambda th: mod_prior.loglike(th) - 0.5 * jnp.sum(th[4:] ** 2))(th_u0)
    )
    grad_joint = np.asarray(jax.grad(mod_joint.loglike)(th_x0))
    npt.assert_allclose(grad_prior_post[:4], grad_joint[:4], rtol=1e-6)
    npt.assert_allclose(
        grad_prior_post[4:], t_joint.cholesky.T @ grad_joint[4:], rtol=1e-6
    )

    # probe.build_model with a joint cross-bin correlated prior + drop_bins marginalization
    # (and psf_include_tau defaulting to False so tau is never double-counted)
    joint_spec = {
        "parameters": list(t_joint.parameters),
        "mean": t_joint.mean.tolist(),
        "cov": t_joint.cov.tolist(),
    }
    mod_probe = cloe_probe.build_model(
        {
            "engine": "cosmopower_mead2020_feedback",
            "statistic": "xi",
            "psf": True,
            "xi_lmax": 1500,
            "correlated_priors": [joint_spec],
        },
        {"theta": (10.0, 100.0), "drop_bins": (1,), "grid": "reporting"},
        s,
        cosmo_names + latent_names,
        fixed,
    )
    expected_marg = t_joint.marginalize([0, 1, 2])
    assert len(mod_probe.vector.psf.tau_bin) == 0
    assert mod_probe.names == cosmo_names + list(expected_marg.latent)
    assert mod_probe.derived_names == cloe.Likelihood.DERIVED + expected_marg.parameters
    mod_probe.scalar_derived = jax.jit(mod_probe.derived)
    mod_probe.batch_derived = mod_probe._batched(mod_probe.derived, 2)
    u_b0 = np.array([0.2, -0.5, 1.1])
    p_dict = dict(zip(mod_probe.names, [*cosmo_pt, *u_b0.tolist()]))
    got_phys = cloe_probe.derived_outputs(
        mod_probe, p_dict, ["psf_alpha_0", "psf_beta_0", "psf_eta_0"]
    )
    npt.assert_allclose(got_phys, expected_marg.forward(u_b0), rtol=1e-12)
    p_batch = {k: np.array([v, v]) for k, v in p_dict.items()}
    got_batch = cloe_probe.derived_outputs_batch(mod_probe, p_batch, ["psf_eta_0"])
    npt.assert_allclose(
        got_batch[0], np.full(2, expected_marg.forward(u_b0)[2]), rtol=1e-12
    )

    # Passing a produced PSF parameter directly (sampled or fixed) must raise
    with pytest.raises(ValueError, match="cannot be passed directly"):
        cloe_probe.build_model(
            {
                "engine": "cosmopower_mead2020_feedback",
                "statistic": "xi",
                "psf": True,
                "xi_lmax": 1500,
                "correlated_priors": [joint_spec],
            },
            {"theta": (10.0, 100.0), "drop_bins": (1,), "grid": "reporting"},
            s,
            cosmo_names + latent_names,
            {**fixed, "psf_alpha_0": 0.3},
        )

    # Marginalizing out eta when psf_use_eta=False
    mod_2p_marg = cloe_probe.build_model(
        {
            "engine": "cosmopower_mead2020_feedback",
            "statistic": "xi",
            "psf": True,
            "psf_use_eta": False,
            "xi_lmax": 1500,
            "correlated_priors": [joint_spec],
        },
        {"theta": (10.0, 100.0), "drop_bins": (1,), "grid": "reporting"},
        s,
        cosmo_names + latent_names,
        fixed,
    )
    assert mod_2p_marg.names == cosmo_names + ["psf_alpha_0_u", "psf_beta_0_u"]
    assert mod_2p_marg.derived_names == cloe.Likelihood.DERIVED + (
        "psf_alpha_0",
        "psf_beta_0",
    )


# --------------------------------------------------------------------------- #
# coupled bandpowers on the full sky (#532)
# --------------------------------------------------------------------------- #
@pytest.fixture
def full_sky_survey(tmp_path):
    z = np.linspace(0, 2, 41)
    np.savetxt(tmp_path / "nz.txt", np.c_[z, np.exp(-((z - 0.7) ** 2) / 0.05)])
    samples = {"bin1": {"n_eff": 2.0, "sigma_e_per_component": 0.3}}
    (tmp_path / "survey.json").write_text(json.dumps({"samples": samples}))
    return Survey(
        dict(
            nside=16,
            lmax=47,
            bands=dict(ell_min=4, ell_max=40, n=4),
            z_grid=[0.01, 1.99, 0.01],
            sources=dict(
                nz=str(tmp_path / "nz.txt"), survey=str(tmp_path / "survey.json")
            ),
            lenses=dict(
                count=1e6,
                area_deg2=41253.0,
                edges=[0.1, 0.3],
                bias=[1.0],
                fractions=[1.0],
                mag_slope=0.4,
                dndz_z0=0.2,
                sigma_z=0.01,
            ),
        )
    )


def test_full_sky_white_noise_covariance(full_sky_survey):
    """On the full sky the window is the binning, and white noise N alone gives
    Var(band) = sum_l w_l^2 2 N^2 / (2l + 1) for an auto (N^2 for counts x shear)."""
    from sp_validation.cloe import covariance as cv

    sv = full_sky_survey
    npix = 12 * 16**2
    masks = {"g": np.ones(npix), "l": np.ones(npix)}
    geometry = cv.Geometry(masks, sv["lmax"])
    op = cv.operators(sv, masks, geometry)
    for o in op:
        npt.assert_allclose(o, sv.binning, rtol=1e-4, atol=1e-7)
    cl = np.zeros((len(sv.pairs), sv["lmax"] + 1))
    cov = cv.gaussian(sv, masks, cl, geometry)
    noise = cv.noise(sv, masks)
    ell = np.arange(sv["lmax"] + 1)
    nb = len(sv.binning)
    for p, (a, b) in enumerate(sv.pairs):
        block = cov[p * nb : (p + 1) * nb, p * nb : (p + 1) * nb]
        factor = 2 if a == b else 1
        expect = sv.binning**2 @ (factor * noise[a] * noise[b] / (2 * ell + 1))
        npt.assert_allclose(np.diag(block), expect, rtol=1e-4)


def test_weighted_lenses_and_the_random_points_kept_set_their_noise(full_sky_survey):
    """``covariance.lens_noise`` scales a lens bin's shot noise; the random points
    count inside the lens mask only, per bin where each bin has its own."""
    from sp_validation.cloe import covariance as cv

    sv = full_sky_survey
    lens_mask = (np.arange(12 * 16**2) < 6 * 16**2).astype(float)  # the north
    masks = {"g": lens_mask, "l": lens_mask}
    weighted = Survey({**sv.recipe, "covariance": {"lens_noise": [1.5]}})
    before, after = (cv.noise(s, masks) for s in (sv, weighted))
    npt.assert_allclose(after["g0"], 1.5 * before["g0"])
    assert after["l0"] == before["l0"]

    rng = np.random.default_rng(1)
    ra, z = rng.uniform(0, 360, 400), rng.uniform(-1, 1, 400)
    north = z > 0.1
    randoms = dict(ra=ra, dec=np.degrees(np.arcsin(np.where(abs(z) > 0.1, z, -0.5))))
    assert cv.random_power(sv, randoms, lens_mask) == {
        ("g0", "g0"): pytest.approx(2 * np.pi / north.sum())
    }
    own = dict(randoms, bin=(np.arange(400) % 4 > 0).astype(int))
    kept = np.sum(north & (own["bin"] == 0))
    assert cv.random_power(sv, own, lens_mask) == {
        ("g0", "g0"): pytest.approx(2 * np.pi / kept)
    }


def test_a_field_s_own_mask_is_read_in_place_of_its_kind_s(full_sky_survey):
    """Masks given per field (``l0``) enter windows and covariance where the
    kind's (``l``) did: the same map either way gives the same result, and a
    given noise bias replaces the survey's."""
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    sv = full_sky_survey
    theta, _ = hp.pix2ang(16, np.arange(12 * 16**2))
    cap = (theta < 1.2).astype(float)
    ell = np.arange(sv["lmax"] + 1.0)
    cl = np.array([1e-7 * 10 / (ell + 10)] * len(sv.pairs))
    out = []
    for masks in ({"g": cap, "l": cap}, {"g": cap, "l0": cap}):
        geometry = cv.Geometry(masks, sv["lmax"])
        noise = cv.noise(sv, masks)
        cov = cv.gaussian(sv, masks, cl, geometry, noise)
        out.append((cv.operators(sv, masks, geometry), cov, noise))
    npt.assert_allclose(out[0][0], out[1][0])
    npt.assert_allclose(out[0][1], out[1][1])
    assert out[0][2] == out[1][2]
    double = {f: 2 * n for f, n in out[0][2].items()}
    masks = {"g": cap, "l": cap}
    doubled = cv.gaussian(sv, masks, cl, cv.Geometry(masks, sv["lmax"]), double)
    assert not np.allclose(doubled, out[0][1], rtol=0.1, atol=0)


def test_a_noise_variance_map_carries_the_noise_leg(full_sky_survey):
    """A source noise-variance map proportional to the mask, with the survey's
    noise bias, gives the covariance of thinned objects on that mask; given
    estimator norms divide it in place of the mask means."""
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    sv = full_sky_survey
    theta, phi = hp.pix2ang(16, np.arange(12 * 16**2))
    cap = (theta < 1.2) * (1 + 0.3 * np.cos(3 * phi))
    ell = np.arange(sv["lmax"] + 1.0)
    cl = np.array([1e-7 * 10 / (ell + 10)] * len(sv.pairs))
    masks = {"g": cap, "l": cap}
    noise = cv.noise(sv, masks)
    geometry = cv.Geometry(masks, sv["lmax"])
    plain = cv.gaussian(sv, masks, cl, geometry)
    leg = dict(masks, vl0=noise["l0"] * np.mean(cap**2) / np.mean(cap) * cap)
    split = cv.gaussian(sv, leg, cl, cv.Geometry(leg, sv["lmax"]))
    npt.assert_allclose(split, plain, rtol=1e-9, atol=1e-12 * np.abs(plain).max())
    means = cv.mask_means(masks)
    norm = {(a, b): 2 * means[a[0], b[0]] for a, b in sv.pairs}
    npt.assert_allclose(
        cv.gaussian(sv, masks, cl, geometry, norm=norm), plain / 4, rtol=1e-10
    )
    npt.assert_allclose(
        cv.operators(sv, masks, geometry, norm),
        cv.operators(sv, masks, geometry) / 2,
        rtol=1e-12,
    )


def test_a_galaxy_map_couples_without_its_shot_noise():
    """Galaxies scattered uniformly over the sky make a map whose correlation
    function, its shot noise removed, is its mean squared; with the shot noise
    left in it rises at small separations."""
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    nside, n, lmax = 16, 5000, 40
    rng = np.random.default_rng(3)
    pix = hp.ang2pix(
        nside, np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n)
    )
    v = np.bincount(pix, minlength=12 * nside**2) / hp.nside2pixarea(nside)
    with_shot = cv.Geometry({"v": v}, lmax)
    cl = hp.anafast(v, lmax=3 * nside - 1) - n / (4 * np.pi)
    without = cv.Geometry({"v": v}, lmax, {("v", "v"): cl})
    expect = (n / (4 * np.pi)) ** 2
    near = np.argsort(without.theta)[:3]
    npt.assert_allclose(without.xi(("v",), ("v",))[near], expect, rtol=0.1)
    assert with_shot.xi(("v",), ("v",))[near[0]] > 1.25 * expect


@pytest.mark.parametrize("spins", [(0, 0), (0, 2), (2, 2)])
def test_the_coupling_is_namaster_s(spins):
    """Rows seen through the mask's correlation function are the rows times
    NaMaster's coupling matrix."""
    nmt = pytest.importorskip("pymaster")
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    lmax, nside = 60, 32
    theta, phi = hp.pix2ang(nside, np.arange(12 * nside**2))
    masks = {"a": (theta < 1.1) * (1 + 0.5 * np.cos(4 * phi)), "b": theta < 0.9}
    geometry = cv.Geometry(masks, lmax)
    m = nmt.get_general_coupling_matrix(
        geometry.spectrum(("a",), ("b",)), *spins, *spins, parity="even"
    )[: lmax + 1, : lmax + 1]
    ours = geometry.couple(np.eye(lmax + 1), ("a",), ("b",), cv._kernels(*spins))
    npt.assert_allclose(ours[2:, 2:], m[2:, 2:], atol=1e-9 * np.abs(m).max())


@pytest.mark.parametrize("white", [0.1, 0.01])
def test_gaussian_covariance_is_the_scatter_of_masked_skies(white):
    """Gaussian E-mode skies with noise, on a mask full of holes: the scatter of
    their correlation functions and bandpowers is the covariance's, also in the
    combination of xi_+ and xi_- that E modes nearly cancel in."""
    from types import SimpleNamespace

    import healpy as hp

    from sp_validation.cloe import covariance as cv
    from sp_validation.cloe import operators as ops

    nside, lmax, n_sky = 32, 64, 600
    rng = np.random.default_rng(5)
    npix = 12 * nside**2
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = (theta < 1.3) * (rng.uniform(size=npix) > 0.15)
    ell = np.arange(lmax + 1.0)
    pairs = [("g0", "g0"), ("g0", "l0"), ("l0", "l0")]
    shape = (ell > 1) * (10 / (ell + 10)) ** 2
    cl = np.array([1.0, 0.5, 1.0])[:, None] * shape
    edges = np.radians([8.0, 12.0, 17.0, 24.0])
    blocks = [("xip", "l0", "l0"), ("xim", "l0", "l0")]
    blocks += [("gammat", "g0", "l0"), ("w", "g0", "g0")]
    band_edges = [4, 10, 20, 40]
    binning = np.zeros((3, lmax + 1))
    for i, (lo, hi) in enumerate(zip(band_edges, band_edges[1:])):
        binning[i, lo:hi] = (2 * ell[lo:hi] + 1) / np.sum(2 * ell[lo:hi] + 1)
    sv = SimpleNamespace(fields=["g0", "l0"], pairs=pairs)
    masks = {"g": mask.astype(float), "l": mask.astype(float)}
    geometry = cv.Geometry(masks, lmax)
    rows = {st: ops.angular(st, edges, lmax) for st in ("xip", "xim", "gammat", "w")}
    counts = geometry.annuli(("g",), ("l",), edges)
    bias = dict.fromkeys(sv.fields, white * np.mean(mask) / np.mean(mask**2))
    legs = cv._legs(sv, masks, cl, geometry, bias)
    real = cv._wick(geometry, legs, blocks, rows, dict.fromkeys(blocks, counts))
    bands = [("band", *p) for p in pairs]
    harmonic = cv._wick(
        geometry, legs, bands, {"band": binning}, dict.fromkeys(bands, np.mean(mask))
    )

    np.random.seed(5)
    sigma = np.sqrt(white / hp.nside2pixarea(nside))
    out = []
    for _ in range(n_sky):
        g, e = hp.synalm([cl[0], cl[2], 0 * ell, cl[1]], lmax=lmax, new=True)[:2]
        noise = sigma * rng.standard_normal((3, npix))
        g = hp.map2alm((hp.alm2map(g, nside) + noise[0]) * mask, lmax=lmax, iter=1)
        q, u = hp.alm2map_spin([e, 0 * e], nside, 2, lmax)
        maps = [(q + noise[1]) * mask, (u + noise[2]) * mask]
        e, b = hp.map2alm_spin(maps, 2, lmax)
        ee, bb = hp.alm2cl(e), hp.alm2cl(b)
        gg, ge = hp.alm2cl(g), hp.alm2cl(g, e)
        x = [rows["xip"] @ (ee + bb), rows["xim"] @ (ee - bb)]
        x += [rows["gammat"] @ ge, rows["w"] @ gg]
        out.append(
            np.concatenate([np.ravel(x), np.ravel([binning @ c for c in (gg, ge, ee)])])
        )
    out = np.array(out)
    n = real.shape[0]
    for x, cov in (
        (out[:, :n] * np.tile(1 / counts, 4), real),
        (out[:, n:] / np.mean(mask), harmonic),
    ):
        ratio = x.std(0, ddof=1) / np.sqrt(np.diag(cov))
        npt.assert_allclose(ratio, 1, atol=0.12)
        npt.assert_allclose(np.mean(ratio), 1, atol=0.04)
        d = x - x.mean(0)
        chi2 = np.einsum("si,ij,sj->", d, np.linalg.inv(cov), d) / (n_sky - 1)
        npt.assert_allclose(chi2 / len(cov), 1, atol=0.1)

    shear = slice(0, 2 * (len(edges) - 1))
    error = np.sqrt(np.diag(real)[shear])
    _, modes = np.linalg.eigh(real[shear, shear] / np.outer(error, error))
    scatter = (out[:, shear] / np.tile(counts, 2) / error @ modes[:, 0]).var(ddof=1)
    predicted = (
        modes[:, 0] @ (real[shear, shear] / np.outer(error, error)) @ modes[:, 0]
    )
    npt.assert_allclose(scatter / predicted, 1, atol=0.17)


def test_random_points_add_noise_common_to_the_lens_bins():
    """Unclustered lenses in two bins and unlensed sources, one set of random
    points subtracted from both: the scatter over draws of all three is the
    covariance's, within a bin and between the bins."""
    from types import SimpleNamespace

    import treecorr

    from sp_validation.cloe import covariance as cv

    n_lens, n_source, n_random, sigma = 300, 500, 600, 0.3
    edges = np.geomspace(8.0, 20.0, 3)
    fields = ["g0", "g1", "l0"]
    pairs = [(a, b) for i, a in enumerate(fields) for b in fields[i:]]
    blocks = [("", "gammat", "g0", "l0"), ("", "gammat", "g1", "l0")]
    blocks += [("", "w", "g0", "g0"), ("", "w", "g1", "g1")]
    count = dict(g0=n_lens, g1=n_lens, l0=n_source)
    sv = SimpleNamespace(
        fields=fields,
        pairs=pairs,
        real_blocks=blocks,
        theta_edges=edges * 60,
        density=lambda f: count[f] / (4 * np.pi),
        variance=lambda f: sigma**2 if f[0] == "l" else 1.0,
    )
    lmax = 40
    masks = {k: np.ones(12 * 16**2) for k in "gl"}
    geometry, cl = cv.Geometry(masks, lmax), np.zeros((len(pairs), lmax + 1))
    shared = dict.fromkeys(
        [("g0", "g0"), ("g0", "g1"), ("g1", "g1")], 4 * np.pi / n_random
    )
    cov = cv.real_space_gaussian(sv, masks, cl, geometry, randoms=shared)
    # a measured pair noise has each row's own share already, not the common one
    own = np.diag(cov).reshape(len(blocks), -1)
    given = cv.real_space_gaussian(
        sv, masks, cl, geometry, randoms=shared, pair_variances=own
    )
    npt.assert_allclose(given, cov, rtol=1e-10, atol=1e-12 * own.min())

    rng = np.random.default_rng(3)

    def catalogue(n, **kw):
        ra, dec = rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(-1, 1, n))
        return treecorr.Catalog(ra=ra, dec=dec, ra_units="rad", dec_units="rad", **kw)

    def correlate(kind, *cats):
        x = kind(
            min_sep=edges[0],
            max_sep=edges[-1],
            nbins=len(edges) - 1,
            sep_units="deg",
            metric="Arc",
            bin_slop=0,
            num_threads=1,
        )
        x.process(*cats)
        return x

    out = []
    for _ in range(700):
        randoms = catalogue(n_random)
        e1, e2 = sigma * rng.standard_normal((2, n_source))
        sources = catalogue(n_source, g1=e1, g2=e2)
        lenses = [catalogue(n_lens) for _ in range(2)]
        ng, nn = treecorr.NGCorrelation, treecorr.NNCorrelation
        rg, rr = correlate(ng, randoms, sources).xi, correlate(nn, randoms)
        x = [correlate(ng, c, sources).xi - rg for c in lenses]
        for c in lenses:
            dr = correlate(nn, c, randoms)
            x.append(correlate(nn, c).calculateXi(rr=rr, dr=dr)[0])
        out.append(np.ravel(x))
    scatter = np.cov(np.array(out).T)
    sd = np.sqrt(np.diag(cov))
    npt.assert_allclose(scatter / np.outer(sd, sd), cov / np.outer(sd, sd), atol=0.18)
    assert cov[0, 2] / (sd[0] * sd[2]) > 0.3 and cov[4, 6] / (sd[4] * sd[6]) > 0.1


def test_decoupling_inverts_the_window_on_band_constant_spectra():
    """Decoupled bandpowers of a spectrum constant within each band are its band
    values, and chi^2 is the same in either form."""
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    recipe = dict(nside=16, lmax=47, bands=dict(ell_min=4, ell_max=40, n=4))
    sv = Survey(dict(recipe, lenses=dict(bias=[1.0]), sources={}))
    sv.__dict__["source_survey"] = [{}]
    theta, _ = hp.pix2ang(16, np.arange(12 * 16**2))
    cap = (theta < 1.2).astype(float)
    masks = {"g": cap, "l": cap}
    op = cv.operators(sv, masks, cv.Geometry(masks, sv["lmax"]))
    t = cv.decoupling(sv, op)
    values = np.array([4.0, 3.0, 2.0, 1.0])
    cl = np.zeros(sv["lmax"] + 1)
    for i, value in enumerate(values):
        cl[sv.edges[i] : sv.edges[i + 1]] = value
    for o, ti in zip(op, t):
        npt.assert_allclose(ti @ o @ cl, values, rtol=1e-10)

    rng = np.random.default_rng(0)
    n = op.shape[0] * op.shape[1]
    a = rng.standard_normal((n, n))
    cov = a @ a.T + n * np.eye(n)
    d = rng.standard_normal(n)
    td = np.einsum("pab,pb->pa", t, d.reshape(len(t), -1)).ravel()
    npt.assert_allclose(
        td @ np.linalg.solve(cv.transform(t, cov), td),
        d @ np.linalg.solve(cov, d),
        rtol=1e-8,
    )


# --------------------------------------------------------------------------- #
# Non-Gaussian covariance; real-space 3x2pt, 1-loop NL bias, pure-JAX TATT IA
# --------------------------------------------------------------------------- #
def _mini_real_survey(tmp_path):
    z = np.arange(0.005, 2.0, 0.01)
    lens_nz = np.column_stack(
        [z, np.exp(-((z - 0.30) ** 2) / 0.004), np.exp(-((z - 0.50) ** 2) / 0.006)]
    )
    src_nz = np.column_stack(
        [z, np.exp(-((z - 0.55) ** 2) / 0.015), np.exp(-((z - 0.90) ** 2) / 0.020)]
    )
    lp, sp, jp = tmp_path / "l.txt", tmp_path / "s.txt", tmp_path / "sv.json"
    np.savetxt(lp, lens_nz)
    np.savetxt(sp, src_nz)
    jp.write_text(
        json.dumps(
            {
                "samples": {
                    "bin1": {"n_eff": 1.5, "sigma_e_per_component": 0.25},
                    "bin2": {"n_eff": 1.5, "sigma_e_per_component": 0.25},
                }
            }
        )
    )
    return Survey(
        dict(
            nside=16,
            lmax=1200,
            z_grid=[0.005, 1.995, 0.01],
            theta=dict(min_arcmin=10.0, max_arcmin=120.0, nbins=6),
            cosmology=dict(
                logA=3.044,
                omch2=0.12057,
                ombh2=0.022,
                h=0.67,
                n_s=0.96,
                HMCode_logT_AGN=7.7,
                m_nu=0.06,
                A_IA=0.7,
                eta_IA=-0.5,
            ),
            probe=dict(
                engine="cosmopower_mead2020_feedback",
                ia_z_pivot=0.62,
                magnification=True,
            ),
            sources=dict(nz=str(sp), survey=str(jp)),
            lenses=dict(
                count=2e6,
                area_deg2=4000.0,
                nz=str(lp),
                bias=[1.2, 1.5],
                fractions=[0.5, 0.5],
                mag_slope=0.4,
            ),
        )
    )


def test_super_sample_term_is_pyccl_s(tmp_path):
    """The super-sample covariance of cosmic shear is pyccl's own integral over
    the same response and background variance, and lens magnification enters."""
    ccl = pytest.importorskip("pyccl")
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    sv = _mini_real_survey(tmp_path)
    nside, lmax = 32, 400
    theta, _ = hp.pix2ang(nside, np.arange(12 * nside**2))
    cap = (theta < 0.8).astype(float)
    masks = {"g": cap, "l": cap}
    ells = np.array([20, 100, 390])
    rows = np.zeros((1, 3, lmax + 1))
    rows[0, range(3), ells] = 1
    ours = cv.non_gaussian(sv, masks, [("l1", "l1")], rows, ("ssc",))["ssc"]

    cosmo = cv._cosmology(sv)
    a, lk = np.linspace(0.2, 1, 64), np.linspace(np.log(1e-4), np.log(1e2), 400)
    r0 = cv._responses(cosmo, a, np.exp(lk))[0]
    tk = ccl.Tk3D(a_arr=a, lk_arr=lk, pk1_arr=r0, pk2_arr=r0, is_logt=False)
    c = sv["cosmology"]
    ia = c["A_IA"] * ((1 + sv.z) / (1 + sv["probe"]["ia_z_pivot"])) ** c["eta_IA"]
    tracer = ccl.WeakLensingTracer(cosmo, dndz=(sv.z, sv.nz["l1"]), ia_bias=(sv.z, ia))
    wl = hp.anafast(cap / (np.sum(cap) * hp.nside2pixarea(nside)), iter=0)
    a_s = np.linspace(1 / 5.5, 1, 400)
    s2 = ccl.sigma2_B_from_mask(cosmo, a_s, mask_wl=wl * (2 * np.arange(len(wl)) + 1))
    theirs = ccl.angular_cl_cov_SSC(
        cosmo, tracer, tracer, ell=ells, t_of_kk_a=tk, sigma2_B=(a_s, s2)
    )
    npt.assert_allclose(ours, theirs, rtol=0.01)
    from_zero = Survey(dict(sv.recipe, z_grid=[0.0, 1.99, 0.01]))
    both = cv.non_gaussian(from_zero, masks, [("l1", "l1")], rows)
    npt.assert_allclose(both["ssc"], ours, rtol=0.01)
    assert np.all(np.isfinite(both["cng"]))

    def lensing(slope):
        sv.recipe["lenses"]["mag_slope"] = slope
        return cv.non_gaussian(sv, masks, [("g1", "l1")], rows, ("ssc",))["ssc"]

    assert np.all(np.diag(lensing(0.9)) != np.diag(lensing(0.4)))


def test_non_gaussian_kernels_read_per_bin_ia_amplitude(tmp_path):
    """_tracer_kernels reads per-bin A_IA_<i> when present in survey.truth and
    falls back to scalar A_IA / eta_IA otherwise."""
    pytest.importorskip("pyccl")
    from sp_validation.cloe import covariance as cv

    sv_scalar = _mini_real_survey(tmp_path)
    cosmo = cv._cosmology(sv_scalar)
    a = 1 / (1 + np.linspace(0.05, 1.8, 40))
    ell = np.array([20.0, 100.0, 300.0])

    k_scalar = cv._tracer_kernels(sv_scalar, cosmo, a, ell)

    # Override bin 1 with A_IA_1 = 2.5 while keeping bin 0 on fallback scalar A_IA
    sv_per_bin = Survey(
        dict(sv_scalar.recipe, input=dict(A_IA_1=2.5))
    )
    k_per_bin = cv._tracer_kernels(sv_per_bin, cosmo, a, ell)
    npt.assert_allclose(k_per_bin["l0"][0][0], k_scalar["l0"][0][0], rtol=1e-12)
    assert not np.allclose(k_per_bin["l1"][0][0], k_scalar["l1"][0][0], rtol=1e-3)

    # Matching per-bin A_IA_1 to scalar A_IA reproduces scalar kernel exactly
    sv_match = Survey(
        dict(sv_scalar.recipe, input=dict(A_IA_1=sv_scalar["cosmology"]["A_IA"]))
    )
    k_match = cv._tracer_kernels(sv_match, cosmo, a, ell)
    npt.assert_allclose(k_match["l1"][0][0], k_scalar["l1"][0][0], rtol=1e-12)


def test_covariance_moves_to_its_own_point_and_takes_a_weights_difference(tmp_path):
    from sp_validation.cloe import covariance as cv
    from sp_validation.pipeline_3x2pt import (
        covariance_spectra,
        spectra,
        weights_difference,
    )

    sv = _mini_real_survey(tmp_path)
    assert sv.covariance_point is sv
    assert cv.weights_term(sv, "real") == {}
    cl = spectra(sv, lmax=60)[0]
    np.savez(tmp_path / "cl.npz", cl=cl)
    npt.assert_array_equal(covariance_spectra(sv, tmp_path / "cl.npz"), cl)

    # twice the bias: four times the clustering, the shear unchanged
    bias = {k: 2 * v for k, v in sv.truth.items() if k.startswith("bias_")}
    sv.recipe["covariance"] = dict(at=bias, weights=str(tmp_path / "delta.npz"))
    moved = type(sv)(sv.recipe)
    new = covariance_spectra(moved, tmp_path / "cl.npz")
    kinds = [a[0] + b[0] for a, b in sv.pairs]
    ratio = {"gg": 4, "gl": 2, "ll": 1}
    for k, a, b in zip(kinds, new, cl):
        npt.assert_allclose(a[10:], ratio[k] * b[10:], rtol=1e-6)

    # a difference confined to w, as one vector a lens bin
    n, w = len(sv.theta_nom), [b[1] == "w" for b in sv.real_blocks]
    t = sv.theta_nom
    shape = np.array([1 + t / t[-1] + t[0] / t, 0.3 * t / t[-1]])[: sv.n_lens]
    x = np.zeros((2, len(w), n))
    x[0, w] = shape
    noise = np.random.default_rng(1).normal(size=x.shape)
    kw = dict(metadata=dict(space="real"), cov=np.eye(len(w) * n))
    delta = weights_difference(sv, *(sv.sacc_real(v, **kw) for v in x))
    npt.assert_allclose(delta, shape, atol=1e-10)
    # the fit keeps three combinations of the noise of a difference
    rough = weights_difference(sv, *(sv.sacc_real(v, **kw) for v in noise))
    assert np.sum(rough**2) < 0.9 * np.sum((noise[0] - noise[1])[w] ** 2)
    np.savez(tmp_path / "delta.npz", real=delta)
    term = cv.weights_term(moved, "real")["weights"]
    npt.assert_allclose(np.diag(term).reshape(-1, n)[w], delta**2)
    assert np.linalg.matrix_rank(term) == sv.n_lens
    assert not np.any(np.diag(term).reshape(-1, n)[~np.array(w)])


def test_total_refuses_what_is_not_a_term(tmp_path):
    from sp_validation.cloe import covariance as cv

    gauss, terms, eye = tmp_path / "g.npz", tmp_path / "t.npz", np.eye(3)
    np.savez(gauss, gauss=eye)
    np.savez(terms, ssc=eye, cng=eye, lmax_cov=5)
    npt.assert_array_equal(cv.total(gauss, terms), 3 * eye)
    for wrong in (dict(ssc=np.eye(2)), dict(ssc=eye, total=eye)):
        np.savez(terms, **wrong)
        with pytest.raises(ValueError, match="is no term"):
            cv.total(gauss, terms)


def test_real_space_3x2pt_sacc_cuts_and_covariance(tmp_path):
    """Real-space 3x2pt SACC roundtrip, lens_r_min scale cuts, and Gaussian cov."""
    import healpy as hp

    from sp_validation.cloe import covariance as cv

    sv = _mini_real_survey(tmp_path)
    n_blk, n_th = len(sv.real_blocks), len(sv.theta_nom)
    assert n_blk == 3 * 2 + 2 * 2 + 2  # 3 shear pairs x2 + 4 GGL + 2 lens autos

    # Synthetic smooth spectra and binary cap masks
    ell = np.arange(sv["lmax"] + 1, dtype=float)
    cl = np.zeros((len(sv.pairs), len(ell)))
    for k, (a, b) in enumerate(sv.pairs):
        amp = (
            1e-4 if (a[0] == "g" and b[0] == "g") else (1e-6 if a[0] != b[0] else 1e-8)
        )
        cl[k, 2:] = amp * (30.0 / (ell[2:] + 30.0)) ** 1.5
    theta_p, _ = hp.pix2ang(16, np.arange(12 * 16**2))
    masks = {"g": (theta_p < 1.0).astype(float), "l": (theta_p < 1.2).astype(float)}

    geometry = cv.Geometry(masks, sv["lmax"])
    cov = cv.real_space_gaussian(sv, masks, cl, geometry)
    assert cov.shape == (n_blk * n_th, n_blk * n_th)
    npt.assert_allclose(cov, cov.T, atol=1e-18)
    eigvals = np.linalg.eigvalsh(cov)
    assert eigvals.min() > 0

    # Pure-noise xi+ x xi- cross vanishes identically when signal = 0
    cov_zero_sig = cv.real_space_gaussian(sv, masks, np.zeros_like(cl), geometry)
    xip_x_xim = cov_zero_sig[:n_th, n_th : 2 * n_th]
    npt.assert_allclose(xip_x_xim, 0.0, atol=1e-22)

    # where noise is all, clustered lenses have 1 + w times the variance of random
    # ones: their pairs, not the random ones, are counted. 100 simulated skies of
    # UNIONS size scatter so below 4 arcmin
    loud = dict.fromkeys(sv.fields, 1e3)
    clustered, random = (
        np.diag(cv.real_space_gaussian(sv, masks, c, geometry, noise_bias=loud))
        for c in (1e4 * cl, 0 * cl)
    )
    row = sv.pairs.index(("g0", "g0"))
    w = cv.real_space_operators(sv, lmax=sv["lmax"])["w"] @ (1e4 * cl[row])
    first = 10 * n_th  # w of the first lens bin
    npt.assert_allclose(clustered[first:][:n_th] / random[first:][:n_th], 1 + w, 1e-2)
    assert w.max() > 0.1
    npt.assert_allclose(clustered[:n_th], random[:n_th], 1e-2)

    # pair_variances replaces pure-noise diagonal cleanly
    pv = np.full((n_blk, n_th), 1e-10)
    cov_pv = cv.real_space_gaussian(
        sv, masks, np.zeros_like(cl), geometry, pair_variances=pv
    )
    npt.assert_allclose(np.diag(cov_pv), pv.ravel(), rtol=1e-12)

    # SACC roundtrip and real-space scale cuts (including lens_r_min)
    real_ops = cv.real_space_operators(sv, lmax=sv["lmax"])
    pidx = {p: k for k, p in enumerate(sv.pairs)}
    vals = np.array([real_ops[st] @ cl[pidx[(a, b)]] for _, st, a, b in sv.real_blocks])
    s = sv.sacc_real(vals, cov=cov, metadata={"origin": "unit test"})
    th_g, gt = sacc_io.get_gammat(s, 0, 1)
    npt.assert_allclose(th_g, sv.theta_nom)
    npt.assert_allclose(gt, vals[6 + 1])
    th_w, wv = sacc_io.get_w(s, (1, 1))
    npt.assert_allclose(th_w, sv.theta_nom)
    npt.assert_allclose(wv, vals[-1])

    kept = cloe.cut(
        s,
        statistic="xi",
        families=("GG", "GL", "LL"),
        xi_plus=(12.0, 83.0),
        xi_minus=(12.0, 83.0),
        gammat=(10.0, 120.0),
        w=(10.0, 120.0),
        lens_r_min={"GG": 8.0, "GL": 6.0},
        lens_source_pairs=[(0, 0), (0, 1), (1, 1)],
        lens_autos_only=True,
        reference=sv.reference,
    )
    assert len(kept.mean) > 0 and len(kept.mean) < len(s.mean)
    # Lens 1 x Source 0 was excluded by lens_source_pairs
    assert len(kept.indices(sacc_io.GAMMA_T, ("source_0", "lens_1"))) == 0
    # Survey.probe overrides keys that also appear in the recipe's probe section
    assert sv.probe(magnification=False)["magnification"] is False


def test_alignment_amplitude_per_source_bin():
    """``A_IA_<i>`` sets one source bin: pairs of that bin alone follow the shared
    amplitude of the same value, and pairs of two bins are linear in each one's."""
    pytest.importorskip("cloelib")
    z = np.arange(0.005, 2.2, 0.01)
    nz = {
        "G0": (z, np.exp(-0.5 * ((z - 0.45) / 0.05) ** 2)),
        "L0": (z, np.exp(-0.5 * ((z - 0.55) / 0.12) ** 2)),
        "L1": (z, np.exp(-0.5 * ((z - 0.80) / 0.15) ** 2)),
    }
    pairs = [("G0", "L0"), ("G0", "L1"), ("L0", "L0"), ("L0", "L1"), ("L1", "L1")]
    base = dict(logA=3.044, omch2=0.12057, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06)
    base |= dict(HMCode_logT_AGN=7.7, bias_0=1.35, mag_slope_0=0.8, eta_IA=-1.2)
    base |= dict(A2_IA=-1.2, eta2_IA=1.3, b_TA=1.1, m_0=0.02, m_1=-0.03)

    def cl(**amplitudes):
        out, _ = cloe.predict_cl(
            base | amplitudes, pairs, nz, 800, ia_model="TATT", magnification=True
        )
        return out[:, 20:]

    split = cl(A_IA=5.0, A_IA_0=0.8, A_IA_1=-0.6)
    near, far = cl(A_IA=0.8), cl(A_IA=-0.6)
    npt.assert_allclose(split[[0, 2]], near[[0, 2]], rtol=1e-10)
    npt.assert_allclose(split[[1, 4]], far[[1, 4]], rtol=1e-10)
    npt.assert_allclose(cl(A_IA=-0.6, A_IA_0=0.8), split, rtol=1e-10)
    none, half = cl(A_IA_0=0.0, A_IA_1=-0.6), cl(A_IA_0=0.4, A_IA_1=-0.6)
    npt.assert_allclose((none + split)[3] / 2, half[3], rtol=1e-10)
    assert np.max(np.abs(split[3] / none[3] - 1)) > 1e-3


def test_nlbias_and_tatt_pure_jax(tmp_path):
    """Pure-JAX 1-loop NL bias and TATT IA: NLA limit, cloelib TATT parity, and jax.grad."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    cloelib = pytest.importorskip("cloelib")
    del cloelib

    from sp_validation.cloe.theory import CloeTheory

    z = np.arange(0.005, 2.2, 0.01)
    nz = {
        "G0": (z, np.exp(-0.5 * ((z - 0.30) / 0.05) ** 2)),
        "L0": (z, np.exp(-0.5 * ((z - 0.55) / 0.12) ** 2)),
        "L1": (z, np.exp(-0.5 * ((z - 0.90) / 0.15) ** 2)),
    }
    pairs = [
        ("G0", "G0"),
        ("G0", "L0"),
        ("G0", "L1"),
        ("L0", "L0"),
        ("L0", "L1"),
        ("L1", "L1"),
    ]
    base = dict(
        logA=3.044,
        omch2=0.12057,
        ombh2=0.022,
        h=0.67,
        n_s=0.96,
        HMCode_logT_AGN=7.7,
        m_nu=0.06,
        bias_0=1.35,
        mag_slope_0=0.8,
        A_IA=0.7,
        eta_IA=-1.2,
        m_0=0.02,
        m_1=-0.03,
    )

    # 1. TATT with A2_IA = 0, b_TA = 0 reduces identically to NLA
    cl_nla, _ = cloe.predict_cl(
        base, pairs, nz, 1200, ia_model="NLA", magnification=True
    )
    cl_tatt0, _ = cloe.predict_cl(
        dict(base, A2_IA=0.0, eta2_IA=0.0, b_TA=0.0),
        pairs,
        nz,
        1200,
        ia_model="TATT",
        magnification=True,
    )
    npt.assert_allclose(cl_tatt0, cl_nla, atol=1e-18, rtol=1e-12)

    # 2. Nonzero TATT shifts LL and GL while leaving GG untouched, and matches
    #    cloelib's ShearTracer(ia_model="TATT", PBJTATTLoopComputer) when fastpt is available
    p_tatt = dict(base, A2_IA=-1.2, eta2_IA=1.3, b_TA=1.1)
    cl_tatt, _ = cloe.predict_cl(
        p_tatt, pairs, nz, 1200, ia_model="TATT", magnification=True
    )
    npt.assert_allclose(cl_tatt[0], cl_nla[0], atol=1e-18)
    assert np.max(np.abs(cl_tatt[3, 50:500] - cl_nla[3, 50:500])) > 1e-10

    try:
        np.row_stack = np.vstack  # NumPy 2 compatibility shim for fastpt 3.2
        from cloelib.cosmology.cosmopower_jax_cosmology import (
            CosmoPowerJAXLCDMPerturbations,
        )
        from cloelib.observables.photo import PositionsTracer, ShearTracer
        from cloelib.observables.photo.shear import PBJTATTLoopComputer
        from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

        from sp_validation.cloe.theory import C1_RHO_CRIT

        vec = cloe.DataVector(
            [cloe.Block("cl", pairs, np.ones((1, 1201)))],
            nz,
            ia_model="TATT",
            magnification=True,
        )
        th = CloeTheory(vec, m_nu=0.06)
        point = {**p_tatt, "m_nu": 0.06}
        pert = th._make_perturbations(th.cosmology(lambda n, d: point.get(n, d)))
        bg = pert.background
        pert.linearperturbations = CosmoPowerJAXLCDMPerturbations.Linear(bg, th.z_tab)
        nz_arr, _ = th.nz_model.evaluate(lambda n, d: 0.0)
        pos = {
            "b1_photo_bin0": 1.35,
            "dz_pos_1": 0.0,
            "width_pos_1": 1.0,
            "magnification_bias_1": 0.0,
        }
        mag = {
            "b1_photo_bin0": 0.0,
            "dz_pos_1": 0.0,
            "width_pos_1": 1.0,
            "magnification_bias_1": 5 * 0.8 - 2,
        }
        she = {
            "AIA": p_tatt["A_IA"],
            "CIA": C1_RHO_CRIT,
            "EtaIA": p_tatt["eta_IA"],
            "z0IA": 0.62,
            "A2IA": p_tatt["A2_IA"],
            "Eta2IA": p_tatt["eta2_IA"],
            "bTA": p_tatt["b_TA"],
            "multiplicative_bias_1": p_tatt["m_0"],
            "dz_shear_1": 0.0,
            "width_shear_1": 1.0,
            "multiplicative_bias_2": p_tatt["m_1"],
            "dz_shear_2": 0.0,
            "width_shear_2": 1.0,
        }
        G = PositionsTracer(pert, nz_arr[:1], th.z, "per_bin", pos)
        M = PositionsTracer(pert, nz_arr[:1], th.z, "per_bin", mag)
        L = ShearTracer(
            pert,
            nz_arr[1:],
            th.z,
            she,
            ia_model="TATT",
            tatt_loop_computer=PBJTATTLoopComputer(pert),
        )
        ells = np.array([30, 100, 300, 700, 1100], dtype=float)
        kappa = ells * (ells + 1) / (ells + 0.5) ** 2
        cl_ll = np.asarray(AngularTwoPoint(L, L).get_Cl_tensor(ells, 0, pert.k))
        cl_gl = (
            np.asarray(AngularTwoPoint(G, L).get_Cl_tensor(ells, 0, pert.k))
            + np.asarray(AngularTwoPoint(M, L).get_Cl_tensor(ells, 0, pert.k))
            * kappa[:, None, None]
        )
        for p_idx, ref_arr in (
            (1, cl_gl[:, 0, 0]),
            (2, cl_gl[:, 0, 1]),
            (3, cl_ll[:, 0, 0]),
            (4, cl_ll[:, 0, 1]),
            (5, cl_ll[:, 1, 1]),
        ):
            npt.assert_allclose(cl_tatt[p_idx, ells.astype(int)], ref_arr, rtol=1e-3)
    except ImportError:
        pass

    # 3. 1-loop NL bias coevolution matches explicit FAST-PT b3nl = b1 - 1, bs2 = -4/7 (b1 - 1)
    cl_coev, _ = cloe.predict_cl(
        dict(base, b2_0=-0.4),
        pairs,
        nz,
        500,
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=True,
    )
    cl_expl, _ = cloe.predict_cl(
        dict(
            base,
            b2_0=-0.4,
            bs2_0=(-4.0 / 7.0) * (base["bias_0"] - 1.0),
            b3nl_0=base["bias_0"] - 1.0,
        ),
        pairs,
        nz,
        500,
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=False,
    )
    npt.assert_allclose(cl_coev, cl_expl, rtol=1e-12, atol=1e-18)

    # 4. Real-space TATT adds +C_BB to xi_+ and -C_BB to xi_- with A_0B_0B = 9 A_B2_B2, D_0B_B2 = 3 A_B2_B2
    op_dummy = np.ones((1, 501))
    vec_xi_tatt = cloe.DataVector(
        [
            cloe.Block(sacc_io.CL_EE, [("L0", "L0")], op_dummy),
            cloe.Block(sacc_io.XI_PLUS, [("L0", "L0")], op_dummy),
            cloe.Block(sacc_io.XI_MINUS, [("L0", "L0")], op_dummy),
        ],
        nz,
        ia_model="TATT",
    )
    th_xi = CloeTheory(vec_xi_tatt, m_nu=0.06)
    cls_xi, _ = th_xi.spectra(lambda n, d: p_tatt.get(n, d))
    cls_xi = np.asarray(cls_xi)
    # xi_+ - EE == +(EE - xi_-) == +C_BB > 0
    bb_from_plus = cls_xi[1] - cls_xi[0]
    bb_from_minus = cls_xi[0] - cls_xi[2]
    npt.assert_allclose(bb_from_plus, bb_from_minus, rtol=1e-12, atol=1e-18)
    assert np.all(bb_from_plus[1:] > 0.0)

    # 5. cloe.predict() on a real-space SACC with TATT + NL bias matches Likelihood.model()
    sv_mini = _mini_real_survey(tmp_path)
    n_blk, n_th = len(sv_mini.real_blocks), len(sv_mini.theta_nom)
    s_real = sv_mini.sacc_real(np.zeros((n_blk, n_th)), cov=np.eye(n_blk * n_th) * 1e-6)
    p_full = dict(
        sv_mini.truth, b2_0=-0.4, b2_1=-0.3, A2_IA=-1.1, eta2_IA=0.5, b_TA=1.0
    )
    pred_vec = cloe.predict(
        p_full,
        s_real,
        ia_z_pivot=sv_mini["probe"]["ia_z_pivot"],
        ia_model="TATT",
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=True,
        xi_operator="angular",
        xi_lmax=600,
    )
    dv_real = cloe.DataVector.from_sacc(
        s_real,
        statistic="xi",
        xi_operator="angular",
        xi_lmax=600,
        ia_z_pivot=sv_mini["probe"]["ia_z_pivot"],
        ia_model="TATT",
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=True,
    )
    like_real = cloe.Likelihood(
        dv_real,
        ["logA"],
        fixed={k: v for k, v in p_full.items() if k != "logA"},
    )
    npt.assert_allclose(
        pred_vec[dv_real.rows],
        np.asarray(like_real.model(jnp.array([p_full["logA"]]))),
        rtol=1e-6,
        atol=1e-13,
    )

    # 6. Pure noise in real_space_gaussian is the closed-form annulus noise, to the
    # quadrature error of the pair counts taken from an nside-16 mask
    from sp_validation.cloe import covariance as cv
    from sp_validation.cloe import operators as cloe_ops

    masks_full = {"g": np.ones(12 * 16**2), "l": np.ones(12 * 16**2)}
    cl_zero = np.zeros((len(sv_mini.pairs), 601))
    nb_mini = cv.noise(sv_mini, masks_full)
    cov_n = cv.real_space_gaussian(
        sv_mini, masks_full, cl_zero, cv.Geometry(masks_full, 600), noise_bias=nb_mini
    )
    edges_rad = sv_mini.theta_edges * cloe_ops.ARCMIN
    d_omega = 2.0 * np.pi * (np.cos(edges_rad[:-1]) - np.cos(edges_rad[1:]))
    diag_n = np.diag(cov_n).reshape(n_blk, n_th)
    for b_i, (_, st, a, b) in enumerate(sv_mini.real_blocks):
        c_fac = (2.0 if st in ("xip", "xim") else 1.0) * (2.0 if a == b else 1.0)
        expect = c_fac * nb_mini[a] * nb_mini[b] / (4.0 * np.pi * d_omega)
        npt.assert_allclose(diag_n[b_i], expect, rtol=1e-4)
    # Off-diagonal blocks vanish for pure noise
    npt.assert_allclose(cov_n - np.diag(np.diag(cov_n)), 0.0, atol=1e-30)

    # 7. 1-loop NL bias + TATT combined: finite jax.grad matching central FD
    vec_both = cloe.DataVector(
        [cloe.Block("cl", pairs, np.ones((1, 501)))],
        nz,
        data=np.zeros(len(pairs)),
        cov=1e-10 * np.eye(len(pairs)),
        ia_model="TATT",
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=True,
    )
    sampled = ["logA", "bias_0", "b2_0", "A2_IA", "b_TA"]
    fixed = {k: v for k, v in p_tatt.items() if k not in sampled}
    like = cloe.Likelihood(vec_both, sampled, fixed=fixed)
    theta = jnp.array(
        [p_tatt["logA"], p_tatt["bias_0"], 0.4, p_tatt["A2_IA"], p_tatt["b_TA"]]
    )
    grad = np.asarray(jax.grad(like.loglike)(theta))
    assert np.all(np.isfinite(grad))
    for k in range(len(sampled)):
        eps = 1e-4
        tp = theta.at[k].add(eps)
        tm = theta.at[k].add(-eps)
        fd = float(like.loglike(tp) - like.loglike(tm)) / (2 * eps)
        npt.assert_allclose(grad[k], fd, rtol=1e-3, atol=1e-5)


def test_real_space_point_mass_marginalization_and_lsx_baryon_prior(tmp_path):
    """Analytic real-space gamma_t point-mass marginalization (MacCrann+20) null-space
    invariance, finite-sigma Schur-complement equivalence, probe/DataVector wiring,
    and selectable 100% shear-independent LSx baryon prior preset."""
    from sp_validation.cloe import probe as cloe_probe

    sv = _mini_real_survey(tmp_path)
    n_blk, n_th = len(sv.real_blocks), len(sv.theta_nom)
    rng = np.random.default_rng(31)
    n_tot = n_blk * n_th
    a = rng.normal(size=(n_tot, n_tot))
    cov = 1e-8 * ((a @ a.T) / n_tot + 0.5 * np.eye(n_tot))
    vals = rng.normal(scale=1e-4, size=(n_blk, n_th))
    s_real = sv.sacc_real(vals, cov=cov)

    for mode, expected_rank in (
        ("geometric", sv.n_lens),
        ("per_pair", sv.n_lens * sv.n_source),
        ("uniform_per_lens", sv.n_lens),
    ):
        dv = cloe.DataVector.from_sacc(
            s_real,
            statistic="xi",
            xi_operator="angular",
            xi_lmax=600,
            point_mass=mode,
            point_mass_reference=sv.reference,
        )
        assert dv.point_mass_mode == mode
        u = dv.point_mass_templates
        assert u is not None and u.shape == (n_tot, expected_rank)
        # Exact null-space invariance in the uninformative limit
        rel_null = np.max(np.abs(dv.icov @ u)) / np.max(np.abs(dv.icov_raw @ u))
        assert rel_null < 1e-13
        npt.assert_allclose(dv.icov, dv.icov.T, atol=1e-14)
        # Injected point-mass perturbation leaves chi2 strictly invariant
        b_inj = np.linspace(0.5, 1.5, expected_rank) * (5e-3 / np.max(np.abs(u)))
        chi2_0 = float(dv.data @ dv.icov @ dv.data)
        d_inj = dv.data + u @ b_inj
        chi2_raw = float(d_inj @ dv.icov_raw @ d_inj)
        chi2_1 = float(d_inj @ dv.icov @ d_inj)
        assert chi2_raw > chi2_0 + 100.0
        assert abs(chi2_1 - chi2_0) / max(abs(chi2_0), 1.0) < 1e-10
        assert abs(chi2_1 - chi2_0) / max(chi2_raw, 1.0) < 1e-14

        # Finite prior_sigma (O(10x) cov scale so direct inv is well-conditioned) matches (C + sigma^2 U U^T)^{-1}
        sig = 5e-4 / np.max(np.abs(u))
        icov_fin = cloe.point_mass_icov(dv.icov_raw, u, prior_sigma=sig)
        icov_direct = np.linalg.inv(dv.cov + (sig**2) * (u @ u.T))
        npt.assert_allclose(icov_fin, icov_direct, rtol=1e-10, atol=1e-6)

    # probe.build_model passes point_mass through; shear-only (LL) is a clean no-op
    mod_pm = cloe_probe.build_model(
        sv.probe(statistic="xi", xi_operator="angular", xi_lmax=600, point_mass=True),
        {"statistic": "xi", "families": ["GG", "GL", "LL"]},
        s_real,
        ["logA"],
        {k: v for k, v in sv.truth.items() if k != "logA"},
    )
    assert mod_pm.vector.point_mass_mode == "geometric"
    assert mod_pm.vector.point_mass_templates.shape[1] == sv.n_lens

    mod_ll = cloe_probe.build_model(
        sv.probe(statistic="xi", xi_operator="angular", xi_lmax=600, point_mass=True),
        {"statistic": "xi", "families": ["LL"]},
        s_real,
        ["logA"],
        {k: v for k, v in sv.truth.items() if k != "logA"},
    )
    assert mod_ll.vector.point_mass_templates.shape[1] == 0
    npt.assert_allclose(mod_ll.icov, mod_ll.vector.icov_raw, rtol=1e-14)

    # Harmonic statistic rejects point_mass cleanly
    with pytest.raises(
        ValueError, match="point_mass is only supported for statistic='xi'"
    ):
        cloe.DataVector.from_sacc(s_real, statistic="cl", point_mass=True)

    # Pre-registered 100% shear-independent LSx baryon prior preset (strictly inside [7.3, 8.5])
    from cloerun._core.priors import _distribution

    sv.recipe["priors"] = {
        "cosmology": {"HMCode_logT_AGN": {"dist": "flat", "min": 7.3, "max": 8.5}},
        "lenses": {},
        "sources": {},
    }
    assert cloe.LSX_BARYON_PRIOR["dist"] == "truncnorm"
    assert cloe.LSX_BARYON_PRIOR["loc"] == 7.70
    assert cloe.LSX_BARYON_PRIOR["scale"] == 0.12
    dist_lsx = _distribution(cloe.LSX_BARYON_PRIOR)
    npt.assert_allclose(dist_lsx.support(), (7.3, 8.5), rtol=1e-12)
    p_lsx = sv.priors_with_baryon("lsx_ggl_ksz_tsz")
    assert p_lsx["HMCode_logT_AGN"] == cloe.LSX_BARYON_PRIOR
    p_flat = sv.priors_with_baryon("uninformative")
    assert p_flat["HMCode_logT_AGN"] == {"dist": "flat", "min": 7.3, "max": 8.5}
    with pytest.raises(ValueError, match="unknown baryon prior preset"):
        sv.priors_with_baryon("nonexistent_preset")


def test_scaled_bias_prior_is_the_jacobian_of_b1_sigma8(tmp_path):
    """``scaled_bias`` adds ln sigma8 per sampled b1 to the log-likelihood, and nothing
    to chi2 or for biases held fixed. ``db2`` is b2 above the halos' of the same b1."""
    from sp_validation.cloe import probe as cloe_probe
    from sp_validation.cloe.theory import halo_b2

    sv = _mini_real_survey(tmp_path)
    n = len(sv.real_blocks) * len(sv.theta_nom)
    s = sv.sacc_real(
        np.zeros((len(sv.real_blocks), len(sv.theta_nom))), cov=1e-8 * np.eye(n)
    )
    truth = dict(sv.truth) | {"b2_0": -0.5}

    def build(names, **kw):
        return cloe_probe.build_model(
            sv.probe(
                statistic="xi",
                xi_operator="angular",
                xi_lmax=600,
                nonlinear_bias=True,
                **kw,
            ),
            {"statistic": "xi", "families": ["GG", "GL", "LL"]},
            s,
            names,
            {k: v for k, v in truth.items() if k not in names},
        )

    for names, power in ((["logA", "bias_0", "b2_0"], 1), (["logA"], 0)):
        flat, scaled = build(names), build(names, scaled_bias=True)
        assert scaled.sigma8_power == power
        for logA in (2.9, 3.1):
            x = flat.params(dict(truth, logA=logA))
            sigma8 = float(flat.derived(x)[0])
            npt.assert_allclose(
                float(scaled.loglike(x) - flat.loglike(x)),
                power * np.log(sigma8),
                atol=1e-6,
            )
            npt.assert_allclose(scaled.chi2(x), flat.chi2(x), rtol=1e-12)

    given = build(["logA", "bias_0", "b2_0"])
    above = build(["logA", "bias_0", "db2_0"])
    for b1 in (1.0, 1.6):
        point = dict(truth, bias_0=b1, db2_0=0.3, b2_0=halo_b2(b1) + 0.3)
        npt.assert_allclose(
            above.model(above.params(point)),
            given.model(given.params(point)),
            rtol=1e-10,
        )
