"""Known-answer checks of the model options of sp_validation.cloe: projection
without the Limber approximation, neutrinos and dark energy, n(z) modes."""

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.special import spherical_jn

from sp_validation import cloe
from sp_validation.cloe.cosmology import Background, Basis, Perturbations
from sp_validation.cloe.data import Block, DataVector
from sp_validation.cloe.exact import ExactProjection
from sp_validation.cloe.systematics import NzModes

Z = np.arange(0.005, 2.0, 0.01)
NZ = {
    name: (Z, np.exp(-0.5 * ((Z - m) / s) ** 2))
    for name, m, s in (("G0", 0.3, 0.035), ("G1", 0.6, 0.05), ("L0", 1.0, 0.2))
}
TRUTH = dict(
    Omega_m=0.31,
    Omega_b=0.049,
    h=0.67,
    n_s=0.96,
    A_s_1e9=2.1,
    m_nu=0.15,
    HMCode_logT_AGN=7.7,
    A_IA=0.5,
    bias_0=1.3,
    bias_1=1.6,
    mag_slope_0=0.2,
    mag_slope_1=0.7,
)
PAIRS = [("G0", "G0"), ("G1", "G1"), ("G1", "L0"), ("L0", "L0")]


def test_exact_projection_against_quadrature():
    """Density, distortions and lensing-like windows against direct Bessel integrals."""
    z = np.arange(0.002, 1.0, 0.002)
    chi = 4200.0 * z * (1 - 0.2 * z)
    window = np.exp(-0.5 * ((z - 0.35) / 0.04) ** 2) / 170.0
    broad = np.exp(-0.5 * ((z - 0.4) / 0.12) ** 2) / 500.0
    k_eq = 0.015

    def power(k):
        return 2e4 * (k / k_eq) / (1 + (k / k_eq) ** 2) ** 1.3

    proj = ExactProjection(z, 0.95, 200)
    kinds = ("density", "rsd", "potential")
    delta = {
        kind: proj.transfer(
            jnp.asarray(chi),
            **{kind: jnp.asarray(broad if kind == "potential" else window)[None]},
        )
        for kind in kinds
    }
    k_grid = np.geomspace(1e-4, 0.6, 6000)
    x = k_grid[:, None] * chi
    weight = np.gradient(chi)
    for ell in (2, 10, 73, 200):
        n = np.flatnonzero(proj.ells == ell)
        if not len(n):
            n = [np.argmin(abs(proj.ells - ell))]
            ell = int(proj.ells[n[0]])
        j = spherical_jn(ell, x)
        dj = spherical_jn(ell, x, derivative=True)
        ddj = -2 / x * dj + (ell * (ell + 1) / x**2 - 1) * j
        direct = {
            "density": (j * window * weight).sum(1),
            "rsd": -(ddj * window * weight).sum(1),
            "potential": ell * (ell + 1) * (j / x**2 * broad * weight).sum(1),
        }
        wave = proj.wavenumbers(jnp.asarray(chi))
        for a, b in (("density",) * 2, ("density", "rsd"), ("potential",) * 2):
            got = proj.spectra(delta[a], delta[b], wave, power(wave))[n[0], 0, 0]
            integrand = k_grid**3 * power(k_grid) * direct[a] * direct[b]
            want = 2 / np.pi * np.trapezoid(integrand, np.log(k_grid))
            npt.assert_allclose(got, want, rtol=2e-3, err_msg=f"{a} {b} {ell}")


def _likelihood(names, nz_modes=None, **model):
    vector = DataVector(
        [Block("cl", PAIRS, np.eye(301)[10:300:30])],
        NZ,
        magnification=True,
        nz_modes=nz_modes,
        **model,
    )
    fixed = {k: v for k, v in TRUTH.items() if k not in names}
    return cloe.Likelihood(vector, names, fixed=fixed)


def test_exact_changes_only_its_spectra_and_multipoles():
    limber = _likelihood(["Omega_m"])
    exact = _likelihood(["Omega_m"], exact=("GG",), exact_ell_max=100, rsd=True)
    theta = jnp.array([TRUTH["Omega_m"]])
    a, b = (np.asarray(m.model(theta)).reshape(4, -1) for m in (limber, exact))
    npt.assert_allclose(b[2:], a[2:], rtol=1e-12)
    npt.assert_allclose(b[:, 4:], a[:, 4:], rtol=1e-5)
    ratio = b[:2, :3] / a[:2, :3] - 1
    assert ratio[1, 0] > 0.05  # distortions raise the lowest multipoles
    assert abs(ratio[1, 2]) < 0.03


def test_gradient_with_every_option_sampled():
    names = ["Omega_m", "Omega_b", "A_s_1e9", "m_nu", "w0", "bias_1", "u_0"]
    d = np.zeros((1, 1, len(Z)))
    d[0, 0] = np.gradient(NZ["G1"][1])
    modes = NzModes(("u_0",), ("G1",), Z, d)
    model = _likelihood(names, modes, exact=("GG", "GL"), rsd=True, n_massive_nu=3)
    truth = {**TRUTH, "w0": -0.95, "u_0": 0.2}
    theta = jnp.array([truth[n] for n in names])
    model.fill(theta)
    model.icov = np.diag(1 / (0.01 * model.data) ** 2)
    start = theta * 1.01
    grad = np.asarray(jax.grad(model.loglike)(start))
    for i in range(len(names)):
        step = 1e-2 * float(theta[i])
        up, down = (model.loglike(start.at[i].add(s)) for s in (step, -step))
        npt.assert_allclose(grad[i], (up - down) / (2 * step), rtol=0.03)


@pytest.mark.parametrize("n_nu, m_nu, w0, wa", [(1, 0.06, -1, 0), (3, 0.4, -0.8, -0.4)])
def test_background_and_growth_against_camb(n_nu, m_nu, w0, wa):
    import camb

    given = {**{k: TRUTH[k] for k in ("Omega_m", "Omega_b", "h", "n_s", "A_s_1e9")}}
    given |= {"m_nu": m_nu} | ({"w0": w0, "wa": wa} if wa else {})
    basis = Basis.from_names(given)
    cosmo = basis.resolve(
        lambda n, d: jnp.asarray(given.get(n, d), float),
        log_t=jnp.asarray(7.7),
        n_nu=n_nu,
        nonlinear_model="mead2020_feedback",
    )
    pert = Perturbations(
        Background.from_cosmo(cosmo),
        np.linspace(0, 3, 61),
        cosmo["logT"],
        dark_energy=basis.dark_energy,
    )
    p = camb.CAMBparams()
    p.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    p.set_cosmology(
        H0=67,
        ombh2=0.049 * 0.67**2,
        omch2=float(cosmo["omch2"]),
        mnu=m_nu,
        nnu=3.044,
        num_massive_neutrinos=n_nu,
    )
    p.InitPower.set_params(As=2.1e-9, ns=0.96)
    p.set_matter_power(redshifts=[1.0, 0.0], kmax=20.0)
    r = camb.get_results(p)
    assert abs(p.omegam - 0.31) < 1e-6
    z = np.array([0.3, 1.0, 2.0])
    npt.assert_allclose(
        pert.background.comoving_distance(z), r.comoving_radial_distance(z), rtol=1e-7
    )
    s8 = r.get_sigma8()
    npt.assert_allclose(float(pert.sigma8_0()), s8[1], rtol=2e-3)
    npt.assert_allclose(
        pert.growth_rate(np.array([1.0]))[0], r.get_fsigma8()[0] / s8[0], rtol=2e-3
    )


def test_nz_modes_load_and_move_their_bins(tmp_path):
    d = np.zeros((2, 2, len(Z)))
    d[0, 1] = np.gradient(NZ["L0"][1] / 0.5, Z)
    d[1, 0] = np.gradient(NZ["G0"][1] / 0.1, Z)
    grid = np.linspace(-5, 5, 11)
    path = tmp_path / "modes.npz"
    np.savez(
        path,
        param_names=["u_0", "u_1", "m_0"],
        bins=["g0", "l0"],
        z=Z,
        directions=0.01 * d,
        gauss_grid=grid,
        percentiles=np.stack([grid, 2 * grid]),
        prior_mean=np.array([0, 0, 0.002]),
        prior_cov=np.array([[1, 0, 1e-3], [0, 1, 0], [1e-3, 0, 1e-4]]),
    )
    modes, prior = NzModes.load(path)
    assert prior.parameters == ("u_0", "u_1", "m_0")
    both = modes.on(["G0", "L0"], Z).shift(lambda n, _: {"u_0": 1.0, "u_1": 1.5}[n])
    npt.assert_allclose(both[1], 0.01 * d[0, 1], atol=1e-20)
    npt.assert_allclose(
        both[0], 0.03 * d[1, 0], atol=1e-20
    )  # through the percentile table
    assert modes.on(["L0"], Z).names == ("u_0",)
    with pytest.raises(ValueError, match="share one redshift grid"):
        modes.on(["L0"], Z + 0.001)


def test_recipe_priors_and_models(monkeypatch):
    """UNIONS's recipe: the shear biases share one Gaussian, and the data block
    names only parameters the likelihood reads."""
    from pathlib import Path

    import yaml

    import sp_validation
    from sp_validation.cloe.survey import Survey

    monkeypatch.setattr(Survey, "n_source", 4)
    root = Path(sp_validation.__file__).parents[2]
    path = root / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
    if not path.exists():
        pytest.skip("the papers directory is not installed")
    mock = Survey(yaml.safe_load(path.read_text()))
    data = mock.model("data")
    assert "models" in mock.recipe and "models" not in data.recipe
    assert data["probe"]["rsd"] and "rsd" not in mock["probe"]
    assert data.fixed == {"m_nu": 0.06, "b_TA": 1.0}
    assert {"m_0_u", "m_3_u", "b2_4", "A2_IA"} <= set(data.priors)
    assert "m_0" not in data.priors and "b2_0" not in mock.priors
    m = mock.correlated[0]
    npt.assert_allclose(m.cov, 0.008**2 * (0.7 + 0.3 * np.eye(4)))
    pairs = [("G0", "G0"), ("G0", "L0"), ("L0", "L0")]
    _, allowed = cloe.CloeTheory.parameter_spec(
        DataVector(
            [Block("cl", pairs, np.ones((1, 301)))],
            NZ,
            magnification=True,
            **{
                k: v
                for k, v in data["probe"].items()
                if k not in ("magnification", "point_mass")
            },
        )
    )
    single = {n for n in data.priors if not n[-1].isdigit() and not n.endswith("_u")}
    assert single <= allowed | {"logA"}


def test_white_spectra_leave_the_likelihood_blind_to_constants():
    """Shot noise in a lens bin's own spectrum and a mass at the lens cost no chi2;
    a constant in the shear spectrum still does."""
    ell = np.arange(301.0)
    spin2 = np.sqrt(np.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0, None))
    spin2 /= (ell + 0.5) ** 2
    ops = np.eye(301)[10:300:30]
    model = _likelihood(["Omega_m"], white_spectra=("GG", "GL"))
    theta = jnp.array([TRUTH["Omega_m"]])
    model.fill(theta)
    scale = np.abs(model.data).max()
    vector = model.vector
    assert vector.white_templates.shape == (40, 3)  # two lens bins, one lensed pair
    for pair, shape in enumerate((ops.sum(1), ops.sum(1), ops @ spin2)):
        shift = np.zeros((4, 10))
        shift[pair] = 0.3 * scale * shape
        shift = shift.ravel()
        assert shift @ vector.icov @ shift < 1e-6 * (shift @ vector.icov_raw @ shift)
    shift = np.zeros((4, 10))
    shift[3] = scale
    shift = shift.ravel()
    npt.assert_allclose(shift @ vector.icov @ shift, shift @ vector.icov_raw @ shift)
