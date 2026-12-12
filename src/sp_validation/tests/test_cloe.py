"""Known-answer checks of sp_validation.cloe: operators, data vectors, scale cuts,
systematics, pure-JAX theory, likelihood, and sampler probe."""

import json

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
    vec_cos = cloe.DataVector.from_sacc(
        kept_cos, cosebis_lmax=2000, cosebis_n_fine=200, xi_operator="hankel"
    )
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
            "xi_operator": "hankel",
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

    for stat, extra in [
        ("xi", dict(xi_lmax=2000)),
        ("cosebis", dict(cosebis_lmax=2000, cosebis_n_fine=200, xi_operator="hankel")),
        ("cl", {}),
    ]:
        sub = cloe.cut(s, statistic=stat)
        vec = cloe.DataVector.from_sacc(sub, statistic=stat, **extra)
        mod = cloe.Likelihood(vec, [], fixed=native)
        expected = np.asarray(jax.jit(mod.model)(jnp.zeros(0)))
        sub_pred = cloe.predict(
            fid, sub, xi_lmax=2000, cosebis_lmax=2000, cosebis_n_fine=200
        )
        assert vec.rows is not None and len(vec.rows) == len(expected)
        npt.assert_allclose(sub_pred[vec.rows], expected, rtol=1e-12, atol=1e-16)

    assert cloe.in_emulator_box(fid) is True
    assert cloe.in_emulator_box(native) is True
    assert cloe.in_emulator_box({**fid, "S8": 0.20, "Omega_m": 0.55}) is False

    with pytest.raises(ValueError, match="flat LCDM"):
        cloe.predict({**fid, "w0": -0.9}, s, xi_lmax=500, cosebis_lmax=500)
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


def test_full_sky_white_noise_covariance(full_sky_survey, tmp_path):
    """On the full sky the window is the binning, and white noise N alone gives
    Var(band) = sum_l w_l^2 2 N^2 / (2l + 1) for an auto (N^2 for counts x shear)."""
    from sp_validation.cloe import covariance as cv

    sv = full_sky_survey
    npix = 12 * 16**2
    masks = {"g": np.ones(npix), "l": np.ones(npix)}
    couplings = cv.Couplings(masks, sv["lmax"], tmp_path / "couplings")
    op = cv.operators(sv, masks, couplings)
    for o in op:
        npt.assert_allclose(o, sv.binning, rtol=1e-4, atol=1e-7)
    cl = np.zeros((len(sv.pairs), sv["lmax"] + 1))
    cov = cv.gaussian(sv, masks, cl, couplings, processes=1)
    noise = cv.noise(sv, masks)
    ell = np.arange(sv["lmax"] + 1)
    nb = len(sv.binning)
    for p, (a, b) in enumerate(sv.pairs):
        block = cov[p * nb : (p + 1) * nb, p * nb : (p + 1) * nb]
        factor = 2 if a == b else 1
        expect = sv.binning**2 @ (factor * noise[a] * noise[b] / (2 * ell + 1))
        npt.assert_allclose(np.diag(block), expect, rtol=1e-4)


def test_decoupling_inverts_the_window_on_band_constant_spectra(tmp_path):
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
    op = cv.operators(sv, masks, cv.Couplings(masks, sv["lmax"], tmp_path))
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
# real-space 3x2pt (xi_pm + gamma_t + w) and pure-JAX nonlinear galaxy bias
# --------------------------------------------------------------------------- #
def _realspace_3x2pt_sacc(*, with_psf: bool = False, w_first: bool = False):
    """A 2-lens, 2-source real-space 3x2pt SACC with xi_pm, gamma_t, w(theta), and optional PSF."""
    rng = np.random.default_rng(42)
    z = np.arange(0.01, 2.01, 0.02)
    src_nz = [
        (z, np.exp(-((z - 0.5) ** 2) / 0.02)),
        (z, np.exp(-((z - 0.9) ** 2) / 0.03)),
    ]
    lens_nz = [
        (z, np.exp(-((z - 0.25) ** 2) / 0.005)),
        (z, np.exp(-((z - 0.45) ** 2) / 0.005)),
    ]
    s = sacc_io.new_sacc(src_nz, lens_nz=lens_nz)
    edges = np.geomspace(2.0, 200.0, 9)
    theta_nom = np.sqrt(edges[:-1] * edges[1:])
    theta = theta_nom * 1.005

    def _add_xi():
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

    def _add_gg_gl():
        for pair in [(0, 0), (0, 1), (1, 1)]:
            sacc_io.add_w(
                s,
                pair,
                theta,
                rng.normal(scale=1e-3, size=len(theta)),
                grid="reporting",
                theta_nom=theta_nom,
            )
        for lb in (0, 1):
            for sb in (0, 1):
                sacc_io.add_gammat(
                    s,
                    lb,
                    sb,
                    theta,
                    rng.normal(scale=1e-4, size=len(theta)),
                    grid="reporting",
                    theta_nom=theta_nom,
                )

    if w_first:
        _add_gg_gl()
        _add_xi()
    else:
        _add_xi()
        _add_gg_gl()

    if with_psf:
        for k in range(6):
            sacc_io.add_rho(
                s,
                k,
                theta,
                (k + 1) * 1e-6 * (theta / 10.0) ** (-0.5),
                (k + 1) * 2e-6 * (theta / 10.0) ** (-0.5),
                grid="reporting",
            )
        for b in (0, 1):
            for k in (0, 2, 5):
                sacc_io.add_tau(
                    s,
                    (b, 0),
                    k,
                    theta,
                    rng.normal(scale=1e-6, size=len(theta)),
                    rng.normal(scale=1e-6, size=len(theta)),
                    grid="reporting",
                )

    n = len(s.data)
    a = rng.normal(size=(n, n))
    s.add_covariance(1e-10 * (a @ a.T + n * np.eye(n)))
    return s


def test_realspace_3x2pt_sacc_cut_and_datavector():
    """Real-space 3x2pt SACC roundtrip, family/pair/R_min cuts, and DataVector."""
    s = _realspace_3x2pt_sacc()
    th_g, gt = sacc_io.get_gammat(s, 0, 1)
    th_w, w0 = sacc_io.get_w(s, (0, 0))
    assert len(th_g) == 8 and len(gt) == 8 and len(th_w) == 8 and len(w0) == 8
    assert cloe_data.detect_statistics(s) == ["xi"]

    reference = dict(Omega_c=0.26, Omega_b=0.05, h=0.7, n_s=0.96, A_s=2.1e-9, m_nu=0.06)
    kept = cloe.cut(
        s,
        statistic="xi",
        families=("GG", "GL", "LL"),
        xi_plus=(5.0, 150.0),
        xi_minus=(15.0, 150.0),
        gammat=(5.0, 150.0),
        w=(5.0, 150.0),
        lens_r_min={"GG": 8.0, "GL": 6.0},
        lens_source_pairs=[(0, 0), (0, 1), (1, 1)],
        lens_autos_only=True,
        reference=reference,
    )
    dtypes = {d.data_type for d in kept.data}
    assert dtypes == {
        sacc_io.XI_PLUS,
        sacc_io.XI_MINUS,
        sacc_io.GAMMA_T,
        sacc_io.W_THETA,
    }
    # Cross-lens w(theta) and dropped (lens_1, source_0) pair must be excluded
    for d in kept.data:
        if d.data_type == sacc_io.W_THETA:
            assert d.tracers[0] == d.tracers[1]
        if d.data_type == sacc_io.GAMMA_T:
            assert d.tracers != ("source_0", "lens_1")

    for op_kind in ("hankel", "points", "angular"):
        vec = cloe.DataVector.from_sacc(
            kept, statistic="xi", xi_operator=op_kind, xi_lmax=500, magnification=True
        )
        assert vec.gc_bins == [0, 1] and vec.wl_bins == [0, 1]
        assert len(vec.data) == len(kept.data)
        npt.assert_allclose(vec.icov @ vec.cov, np.eye(len(vec.data)), atol=1e-9)

    shear_only = cloe.cut(s, statistic="xi", families=("LL",), theta=(5.0, 150.0))
    assert {d.data_type for d in shear_only.data} == {sacc_io.XI_PLUS, sacc_io.XI_MINUS}
    vec_sh = cloe.DataVector.from_sacc(
        shear_only, statistic="xi", xi_lmax=500, nonlinear_bias=True
    )
    assert not vec_sh.include_nl_bias
    assert not cloe.reads(vec_sh, "b2_0")

    # PSF leakage on real-space 3x2pt with w/gammat preceding xi_pm (vec_pos != pos),
    # and psf=True safely ignored when LL is excluded.
    s_psf = _realspace_3x2pt_sacc(with_psf=True, w_first=True)
    kept_psf = cloe.cut(
        s_psf,
        statistic="xi",
        families=("GG", "GL", "LL"),
        theta=(10.0, 150.0),
        lens_autos_only=True,
        include_psf=True,
    )
    vec_psf = cloe.DataVector.from_sacc(kept_psf, statistic="xi", xi_lmax=500, psf=True)
    assert len(vec_psf.systematics) == 1
    psf_sys = vec_psf.systematics[0]
    xi_rows = {
        pos
        for pos, r in enumerate(vec_psf.rows)
        if kept_psf.data[int(r)].data_type in (sacc_io.XI_PLUS, sacc_io.XI_MINUS)
    }
    assert set(psf_sys.xi_indices.tolist()) == xi_rows
    assert min(psf_sys.xi_indices.tolist()) > 0

    for fam in (("GG",), ("GG", "GL")):
        kept_no_ll = cloe.cut(
            s_psf,
            statistic="xi",
            families=fam,
            theta=(10.0, 150.0),
            lens_autos_only=True,
            include_psf=True,
        )
        vec_no_ll = cloe.DataVector.from_sacc(
            kept_no_ll, statistic="xi", xi_lmax=500, psf=True, nonlinear_bias=True
        )
        assert vec_no_ll.systematics == ()
        assert vec_no_ll.include_nl_bias
        if fam == ("GG",):
            assert vec_no_ll.wl_bins == []

    # NonlinearBiasEngine extrapolation clamps cleanly when k_in exceeds bounds
    from sp_validation.cloe.nlbias import NonlinearBiasEngine

    k_wide = np.geomspace(1e-6, 1e4, 600)
    eng_wide = NonlinearBiasEngine(k_wide, low_extrap=-5.0, high_extrap=3.0)
    assert eng_wide.k_low.size == 0 and eng_wide.k_high.size == 0


@pytest.mark.slow
def test_realspace_3x2pt_likelihood_and_nonlinear_bias(monkeypatch):
    """Real-space 3x2pt Rung-1 chi^2=0, finite gradients, and pure-JAX 1-loop bias."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from sp_validation.cloe.nlbias import NonlinearBiasEngine

    # 1. Verify NonlinearBiasEngine matches fastpt if installed
    k = np.geomspace(1e-4, 50.0, 600)
    q = k / 0.015
    p_lin = (
        3e4
        * (k / 0.05) ** 0.96
        / (1.0 + (q + (1.5 * q) ** 1.5 + (0.6 * q) ** 2) ** 1.1) ** (2.0 / 1.1)
    )
    eng = NonlinearBiasEngine(k)
    got = jax.jit(eng.kernels)(jnp.asarray(p_lin))
    for name in ("Pd1d2", "Pd2d2", "Pd1s2", "Pd2s2", "Ps2s2", "sig3nl"):
        assert np.all(np.isfinite(np.asarray(got[name])))
    assert np.isfinite(float(got["sig4"])) and float(got["sig4"]) > 0.0
    try:
        import fastpt

        if not hasattr(np, "trapz"):
            monkeypatch.setattr(np, "trapz", np.trapezoid, raising=False)
        fpt = fastpt.FASTPT(
            k, to_do=["dd_bias"], low_extrap=-5.0, high_extrap=3.0, n_pad=len(k)
        )
        _, _, pd1d2, pd2d2, pd1s2, pd2s2, ps2s2, sig4, sig3nl = (
            fpt.one_loop_dd_bias_b3nl(p_lin, P_window=None, C_window=0.75)
        )
        for name, ref in [
            ("Pd1d2", pd1d2),
            ("Pd2d2", pd2d2),
            ("Pd1s2", pd1s2),
            ("Pd2s2", pd2s2),
            ("Ps2s2", ps2s2),
            ("sig3nl", sig3nl),
            ("sig4", sig4),
        ]:
            # Exact Toeplitz Y1 contraction avoids fastpt's ~1e-6 fftconvolve cancellation floor
            peak = float(np.max(np.abs(ref)))
            npt.assert_allclose(
                np.asarray(got[name]), ref, rtol=1e-5, atol=1e-5 * max(peak, 1e-12)
            )
    except ImportError:
        pass

    # 2. Real-space 3x2pt Likelihood (linear vs nonlinear bias collapse & autodiff)
    s = _realspace_3x2pt_sacc()
    kept = cloe.cut(
        s,
        statistic="xi",
        families=("GG", "GL", "LL"),
        theta=(10.0, 150.0),
        lens_source_pairs=[(0, 0), (0, 1), (1, 1)],
        lens_autos_only=True,
    )
    fixed = dict(
        m_nu=0.06,
        ombh2=0.0224,
        n_s=0.965,
        HMCode_logT_AGN=7.8,
        mag_slope_0=0.4,
        mag_slope_1=0.6,
    )
    vec_lin = cloe.DataVector.from_sacc(
        kept, statistic="xi", xi_lmax=2000, magnification=True, nonlinear_bias=False
    )
    vec_nl = cloe.DataVector.from_sacc(
        kept, statistic="xi", xi_lmax=2000, magnification=True, nonlinear_bias=True
    )
    assert cloe.reads(vec_nl, "b2_0") and not cloe.reads(vec_lin, "b2_0")

    base_names = ["S8", "omch2", "h", "A_IA", "bias_0", "bias_1"]
    mod_lin = cloe.Likelihood(vec_lin, base_names, fixed=fixed)
    mod_nl = cloe.Likelihood(
        vec_nl, base_names + ["b2_0", "bs2_0", "b3nl_0", "bk2_0"], fixed=fixed
    )
    th_lin = jnp.array([0.82, 0.12, 0.67, 0.5, 1.3, 1.5])
    th_nl0 = jnp.array([0.82, 0.12, 0.67, 0.5, 1.3, 1.5, 0.0, 0.0, 0.0, 0.0])
    v_lin = np.asarray(jax.jit(mod_lin.model)(th_lin))
    v_nl0 = np.asarray(jax.jit(mod_nl.model)(th_nl0))
    npt.assert_allclose(v_nl0, v_lin, rtol=1e-13, atol=1e-16)

    th_nl = jnp.array([0.82, 0.12, 0.67, 0.5, 1.3, 1.5, 0.4, -0.2, 0.1, 0.05])
    mod_nl.fill(th_nl)
    assert float(mod_nl.chi2(th_nl)) == pytest.approx(0.0, abs=1e-6)
    v_nl = np.asarray(jax.jit(mod_nl.model)(th_nl))
    assert not np.allclose(v_nl, v_lin)

    # Check autodiff gradient vs finite differences on b2_0 and bias_0
    pt = th_nl + jnp.array([0.005, 0, 0, 0, 0.02, 0, 0.05, 0, 0, 0])
    grad = np.asarray(jax.jit(jax.grad(mod_nl.loglike))(pt))
    assert np.all(np.isfinite(grad))
    eps = 1e-6
    for idx in (4, 6, 7):
        fd = (
            float(jax.jit(mod_nl.loglike)(pt.at[idx].add(eps)))
            - float(jax.jit(mod_nl.loglike)(pt.at[idx].add(-eps)))
        ) / (2.0 * eps)
        npt.assert_allclose(grad[idx], fd, rtol=1e-4)

    # 3. cloe.predict matches Likelihood.model for real-space 3x2pt
    params = dict(
        **fixed,
        S8=0.82,
        omch2=0.12,
        h=0.67,
        A_IA=0.5,
        bias_0=1.3,
        bias_1=1.5,
        b2_0=0.4,
        bs2_0=-0.2,
        b3nl_0=0.1,
        bk2_0=0.05,
    )
    pred = cloe.predict(
        params, kept, xi_lmax=2000, magnification=True, nonlinear_bias=True
    )
    npt.assert_allclose(pred[vec_nl.rows], v_nl, rtol=1e-12, atol=1e-16)
