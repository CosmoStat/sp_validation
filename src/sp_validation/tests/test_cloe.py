"""Known-answer checks of sp_validation.cloe: operators, data vectors, scale cuts,
systematics, pure-JAX theory, likelihood, and sampler probe."""

import numpy as np
import numpy.testing as npt
import pytest
from scipy.special import eval_legendre

from sp_validation import cloe, sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import operators as ops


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
    for k in (0, 1, 2):
        sacc_io.add_rho(
            s,
            k,
            theta,
            np.full_like(theta, (k + 1) * 1e-6),
            np.full_like(theta, (k + 1) * 2e-6),
        )
    blocks.append((range(rho_start, len(s.data)), _pd_cov(len(s.data) - rho_start)))

    tau_start = len(s.data)
    for b in (0, 1):
        for k in (0, 2):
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
    assert vec_psf.psf is not None
    assert cloe.reads(vec_psf, "psf_alpha") and cloe.reads(vec_psf, "psf_beta")
    assert cloe.reads(vec_psf, "psf_alpha_0") and not cloe.reads(vec_psf, "psf_alpha_5")
    n_xi = sum(
        1 for d in kept_psf.data if d.data_type in (sacc_io.XI_PLUS, sacc_io.XI_MINUS)
    )
    n_tau = 2 * 2 * 10
    assert len(vec_psf.data) == n_xi + n_tau
    assert len(vec_psf.labels) == n_xi + n_tau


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
    names = ["S8", "omch2", "h", "A_IA", "m_0", "psf_alpha", "psf_beta"]
    model_psf = cloe.Likelihood(vec_psf, names, fixed=fixed)
    theta0 = jnp.array([0.8, 0.12, 0.68, 0.5, 0.02, 0.05, 1.2])
    model_psf.fill(theta0)
    assert float(model_psf.chi2(theta0)) == pytest.approx(0.0, abs=1e-6)

    theta_nopsf = jnp.array([0.8, 0.12, 0.68, 0.5, 0.02, 0.0, 0.0])
    diff_psf = np.asarray(model_psf.model(theta0) - model_psf.model(theta_nopsf))
    n_xi = len(vec_psf.psf.xi_indices)
    alpha, beta = 0.05, 1.2
    expect_xi_sys = (
        alpha**2 * vec_psf.psf.xi_rho0
        + beta**2 * vec_psf.psf.xi_rho1
        + 2 * alpha * beta * vec_psf.psf.xi_rho2
    )
    expect_tau = alpha * vec_psf.psf.tau_rho_alpha + beta * vec_psf.psf.tau_rho_beta
    npt.assert_allclose(diff_psf[:n_xi], expect_xi_sys, rtol=1e-12)
    npt.assert_allclose(diff_psf[n_xi:], expect_tau, rtol=1e-12)

    pt = theta0 + jnp.array([0.005, 0, 0, 0, 0, 0.01, -0.05])
    grad = np.asarray(jax.grad(model_psf.loglike)(pt))
    assert np.all(np.isfinite(grad))
    eps = 1e-6
    fd_alpha = (
        float(model_psf.loglike(pt.at[5].add(eps)))
        - float(model_psf.loglike(pt.at[5].add(-eps)))
    ) / (2 * eps)
    npt.assert_allclose(grad[5], fd_alpha, rtol=1e-4)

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
        ["S8", "omch2", "h", "A_IA", "m_0", "psf_alpha", "psf_beta"],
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
        float(jax.jit(model_probe.loglike)(jnp.array([0.20, 0.24, 0.65, 0, 0, 0, 0])))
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
