"""Known-answer checks of the model options of sp_validation.cloe: projection
without the Limber approximation, neutrinos and dark energy, n(z) modes."""

import contextlib
import urllib.error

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


@contextlib.contextmanager
def _require_emulator_networks():
    """Skip cleanly on offline compute nodes when optional emulator files are absent."""
    try:
        yield
    except (urllib.error.URLError, TimeoutError) as exc:
        pytest.skip(f"emulator network unavailable offline: {exc}")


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
    with _require_emulator_networks():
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
    with _require_emulator_networks():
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
            pert.background.comoving_distance(z),
            r.comoving_radial_distance(z),
            rtol=1e-7,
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
    recipe = yaml.safe_load(path.read_text())
    for name in (
        "data",
        "data_one_loop",
        "data_alignment_per_bin",
        "data_free_bta",
        "data_alignment_per_bin_free_bta",
    ):
        probe = recipe["models"][name]["probe"]
        probe["nz_modes"] = path.parent / probe["nz_modes"]
    mock = Survey(recipe)
    data = mock.model("data")
    assert "models" in mock.recipe and "models" not in data.recipe
    assert data["probe"]["rsd"] and "rsd" not in mock["probe"]
    assert data.fixed == {"m_nu": 0.06, "b_TA": 1.0}
    assert {"m_0_u", "m_3_u", "A2_IA"} <= set(data.priors)
    # The clustering of the data is cut at larger separations, that of the mocks is not.
    cut = [x["real_cuts"]["first"]["lens_r_min"] for x in (mock, data)]
    assert cut == [{"GG": 8.0, "GL": 6.0}, {"GG": 12.0, "GL": 6.0}]
    # The model for comparison adds one-loop bias, and changes nothing else.
    loop = mock.model("data_one_loop")
    added = {f"db2_{i}" for i in range(5)}
    assert set(loop.priors) - set(data.priors) == added
    assert loop.priors["db2_3"]["loc"] == loop.truth["db2_3"] == data.truth["db2_3"]
    assert loop["probe"]["nonlinear_bias"] and "nonlinear_bias" not in data["probe"]
    for key in ("sources", "lenses", "covariance", "measurement", "real_cuts"):
        assert loop[key] == data[key]
    # An alignment amplitude per source bin takes the place of the shared one.
    aligned_sv = mock.model("data_alignment_per_bin")
    aligned = aligned_sv.priors
    assert set(data.priors) - set(aligned) == {"A_IA", "eta_IA"}
    assert set(aligned) - set(data.priors) == {f"A_IA_{i}" for i in range(4)}
    assert aligned["A_IA_3"] == {"dist": "norm", "loc": 0.01, "scale": 0.5}
    assert [aligned_sv.truth[f"A_IA_{i}"] for i in range(4)] == [0.69, 0.73, 0.29, 0.01]
    assert aligned_sv.truth["db2_0"] == data.truth["db2_0"] == 0.45
    # Free-b_TA models drop b_TA from fixed and add a flat [-2, 2] prior.
    for mname, base_p in (
        ("data_free_bta", data.priors),
        ("data_alignment_per_bin_free_bta", aligned),
    ):
        fb = mock.model(mname)
        assert "b_TA" not in fb.fixed
        assert fb.priors["b_TA"] == {"dist": "flat", "min": -2.0, "max": 2.0}
        assert set(fb.priors) - set(base_p) == {"b_TA"}
        assert fb.truth["b_TA"] == 0.0
    # The redshift modes move every bin's n(z), so no bin is shifted as well.
    assert not [n for n in data.priors if n.startswith(("delta_z", "stretch"))]
    # The shear-bias prior follows the release, and the input with it.
    assert mock.shear_bias == mock["releases"]["drawn"]["shear_bias"]
    assert data.shear_bias == data["releases"]["v2.0.1"]["shear_bias"]
    # and so do its n(z), numbers and footprint, unless the sources give their own.
    for key in ("nz", "survey", "footprint"):
        assert "v2.0.0" in mock["sources"][key] and "v2.0.1" in data["sources"][key]
    data.recipe["sources"]["nz"] = "own.txt"
    assert data["sources"]["nz"] == "own.txt"
    assert "v2.0.1" in data["sources"]["survey"]
    assert mock.truth["m_2"] == 0.0
    assert data.truth["m_3"] == data.shear_bias["mean"][3] == data.correlated[0].mean[3]
    assert data.truth["m_3"] != data.truth["m_2"]
    # Every sampled parameter has an input, and the fixed ones are in it.
    assert set(data.priors) <= set(data.point)
    assert data.truth["b_TA"] == 1.0 and "b_TA" not in mock.truth
    assert data.truth["mag_slope_4"] == data.priors["mag_slope_4"]["loc"] == 0.779
    assert "m_0" not in data.priors and "db2_0" not in mock.priors
    m = mock.correlated[0]
    npt.assert_allclose(m.cov, 0.008**2 * (0.7 + 0.3 * np.eye(4)))
    m_data = data.correlated[0]
    npt.assert_allclose(m_data.cov, data.shear_bias["covariance"])
    npt.assert_allclose(m_data.cov, m_data.cov.T)
    npt.assert_allclose(
        data.probe()["correlated_priors"][0]["cov"], data.shear_bias["covariance"]
    )
    pairs = [("G0", "G0"), ("G0", "L0"), ("L0", "L0")]
    _, allowed = cloe.CloeTheory.parameter_spec(
        DataVector(
            [Block("cl", pairs, np.ones((1, 301)))],
            NZ,
            magnification=True,
            **{
                k: v
                for k, v in data["probe"].items()
                if k not in ("magnification", "point_mass", "nz_modes", "scaled_bias")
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
    shear = _likelihood(["Omega_m"], white_spectra=("LL",)).vector
    assert shear.white_templates.shape == (40, 1)
    assert shift @ shear.icov @ shift < 1e-6 * (shift @ shear.icov_raw @ shift)


def test_white_spectra_cover_lens_cross_spectra():
    """When GG cross-bin pairs are kept, white_spectra=('GG', 'GL') marginalizes one
    constant per kept clustering pair (autos and crosses), leaving shear untouched."""
    ell = np.arange(301.0)
    spin2 = np.sqrt(np.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0, None))
    spin2 /= (ell + 0.5) ** 2
    ops = np.eye(301)[10:300:30]
    pairs = [("G0", "G0"), ("G0", "G1"), ("G1", "G1"), ("G1", "L0"), ("L0", "L0")]
    block = Block("cl", pairs, np.broadcast_to(ops, (len(pairs), *ops.shape)).copy())
    cov = np.eye(len(pairs) * ops.shape[0])
    vector = DataVector(
        [block],
        NZ,
        data=np.zeros(len(cov)),
        cov=cov,
        magnification=True,
        white_spectra=("GG", "GL"),
    )
    assert vector.white_templates.shape == (50, 4)  # 2 GG autos, 1 GG cross, 1 GL
    for pair, shape in enumerate((ops.sum(1), ops.sum(1), ops.sum(1), ops @ spin2)):
        shift = np.zeros((5, 10))
        shift[pair] = shape
        shift = shift.ravel()
        assert shift @ vector.icov @ shift < 1e-6 * (shift @ vector.icov_raw @ shift)
    shift = np.zeros((5, 10))
    shift[4] = 1.0
    shift = shift.ravel()
    npt.assert_allclose(shift @ vector.icov @ shift, shift @ vector.icov_raw @ shift)


def test_w_constant_leaves_the_likelihood_blind_to_a_constant_per_lens_bin():
    """In w(theta) of each lens bin as a SACC file holds it; lensing keeps its own."""
    from sp_validation import sacc_io

    theta = np.array([20.0, 40.0, 80.0])
    s = sacc_io.new_sacc([(Z, NZ["L0"][1])], lens_nz=[NZ["G0"], NZ["G1"]])
    sacc_io.add_gammat(s, 0, 0, theta, np.zeros(3), theta_nom=theta)
    for i in range(2):
        sacc_io.add_w(s, (i, i), theta, np.zeros(3), theta_nom=theta)
    s.add_covariance(np.eye(9))
    vector = DataVector.from_sacc(s, statistic="xi", xi_lmax=300, w_constant=True)
    lensing, *lenses = np.repeat(np.eye(3), 3, axis=1)
    npt.assert_allclose(vector.icov @ np.transpose(lenses), 0, atol=1e-12)
    npt.assert_allclose(vector.icov @ lensing, lensing)


def test_labels_name_the_band_whatever_a_cut_drops():
    from sp_validation import sacc_io

    nominal = np.array([10.0, 20.0, 40.0])
    s = sacc_io.new_sacc([(Z, NZ["L0"][1])])
    zero = np.zeros(3)
    sacc_io.add_xi(
        s, (0, 0), 1.02 * nominal, zero, zero, grid="reporting", theta_nom=nominal
    )
    s.add_covariance(np.eye(6))
    kept = cloe.cut(s, statistic="xi", theta=[15.0, 50.0])
    labels = DataVector.from_sacc(kept, statistic="xi", xi_lmax=300).labels
    assert [band for _, band in labels] == [20.0, 40.0] * 2


@pytest.fixture
def small_survey(monkeypatch):
    """Two lens and one source bin, with a model that changes every part."""
    from sp_validation.cloe.survey import Survey

    nz = {k.lower(): v[1] / np.trapezoid(v[1], Z) for k, v in NZ.items()}
    monkeypatch.setattr(Survey, "nz", nz)
    monkeypatch.setattr(Survey, "n_source", 1)
    flat = dict(dist="flat", min=-3.0, max=3.0)
    return Survey(
        dict(
            lmax=300,
            z_grid=[0.005, 1.995, 0.01],
            lenses=dict(bias=[1.3, 1.6], mag_slope=0.4),
            sources=dict(release="drawn"),
            releases=dict(
                drawn=dict(shear_bias=dict(mean=0.0, scale=0.01, correlation=0.5)),
                real=dict(shear_bias=dict(mean=-0.02, scale=0.005, correlation=0.5)),
            ),
            cosmology=dict(
                logA=3.044,
                omch2=0.12,
                ombh2=0.022,
                h=0.67,
                n_s=0.96,
                HMCode_logT_AGN=7.7,
                m_nu=0.06,
                A_IA=0.8,
                eta_IA=0.0,
            ),
            probe=dict(
                engine="cosmopower_mead2020_feedback",
                ia_z_pivot=0.62,
                magnification=True,
            ),
            priors=dict(
                cosmology=dict(
                    logA=dict(dist="flat", min=2.0, max=4.0),
                    A_IA=dict(dist="norm", loc=0.8, scale=0.8),
                ),
                lenses={"bias_{i}": flat, "delta_z_G_{i}": flat},
                sources={"delta_z_L_{i}": flat},
            ),
            models=dict(
                sky=dict(
                    probe=dict(
                        exact=["GG"],
                        rsd=True,
                        ia_model="TATT",
                        nonlinear_bias=True,
                        nlbias_coevolution=True,
                    ),
                    fixed=dict(b_TA=1.0),
                    sources=dict(release="real"),
                    priors=dict(
                        cosmology=dict(A_IA=dict(flat), A2_IA=flat),
                        lenses={"b2_{i}": flat, "delta_z_G_{i}": None},
                    ),
                )
            ),
        )
    )


def test_a_named_model_predicts_what_its_likelihood_holds(small_survey):
    """The spectra at the input point are the likelihood's there, fixed values and
    all; without the density weighting they are not."""
    from sp_validation.cloe.probe import build_model
    from sp_validation.pipeline_3x2pt import spectra

    sky = small_survey.model("sky")
    assert sky.priors["A_IA"] == dict(dist="flat", min=-3.0, max=3.0)
    assert "delta_z_G_0" not in sky.priors and "delta_z_L_0" in sky.priors
    cl, _ = spectra(sky)
    n_pair = len(sky.pairs)
    windows = np.broadcast_to(np.eye(301)[20:300:40], (n_pair, 7, 301))
    sky.recipe["bands"] = dict(ell_min=10, ell_max=300, n=7)
    bands = np.einsum("pbl,pl->pb", windows, cl)
    s = sky.sacc(bands, windows, np.diag((0.01 * bands.ravel()) ** 2))
    cuts = dict(lens_ell_min=0, lens_k_max=dict(GG=9.0, GL=9.0), lens_source_pairs=[])
    held = {k: v for k, v in sky.truth.items() if k not in sky.priors}
    held = {k: v for k, v in held.items() if k != "m_0"}  # its prior produces it
    model = build_model(sky.probe(), cuts, s, list(sky.priors), held)
    theta = model.params({n: sky.point[n] for n in model.names})
    assert float(model.chi2(theta)) < 1e-6 * len(model.data)
    sky.recipe["input"] = {"b_TA": 0.0}
    without = np.einsum("pbl,pl->pb", windows, spectra(sky)[0])
    assert np.abs(without / bands - 1).max() > 1e-3


def test_inputs_outside_the_recipe_and_other_bases(small_survey):
    sky = small_survey.model("sky")
    moved = sky.at({"A2_IA": 0.7, "bias_1": 2.0, "logA": 3.1})
    assert (moved.truth["A2_IA"], moved.truth["bias_1"]) == (0.7, 2.0)
    assert moved.truth["logA"] == 3.1 and sky.truth["A2_IA"] == 0.0
    recipe = small_survey.recipe
    recipe["priors"]["cosmology"]["Omega_m"] = dict(dist="flat", min=0.1, max=0.6)
    truth = small_survey.truth
    npt.assert_allclose(truth["Omega_m"], (0.12 + 0.022 + 0.06 / 93.0) / 0.67**2, 1e-4)
    with pytest.raises(ValueError, match="not input parameters"):
        small_survey.at({"Omega_m": 0.3})


def test_modes_replace_the_shifts_and_the_shear_prior(small_survey, tmp_path):
    d = np.zeros((1, 1, len(Z)))
    d[0, 0] = 0.01 * np.gradient(NZ["L0"][1])
    np.savez(
        tmp_path / "modes.npz",
        param_names=["u_0", "m_0"],
        bins=["l0"],
        z=Z,
        directions=d,
        prior_mean=np.array([0.0, 0.003]),
        prior_cov=np.array([[1.0, 1e-3], [1e-3, 1e-4]]),
    )
    small_survey.recipe["probe"]["nz_modes"] = str(tmp_path / "modes.npz")
    assert "delta_z_L_0" not in small_survey.priors
    assert "delta_z_G_0" in small_survey.priors
    assert [t.parameters for t in small_survey.correlated] == [("u_0", "m_0")]
    assert "correlated_priors" not in small_survey.probe()


def test_misspelled_recipe_keys_are_refused(small_survey):
    from sp_validation.cloe.probe import build_model

    with pytest.raises(ValueError, match="RSD"):
        build_model(small_survey.probe(RSD=True), {}, None, [], {})
    small_survey.recipe["models"]["sky"]["prior"] = {}
    with pytest.raises(ValueError, match="prior"):
        small_survey.model("sky")
    small_survey.recipe["priors"]["lens"] = {}
    with pytest.raises(ValueError, match="lens"):
        small_survey.priors


def test_angular_cuts_read_the_nominal_centers():
    from sp_validation import sacc_io

    nz = [(Z, NZ["L0"][1])]
    nominal = np.array([10.0, 20.0, 40.0])
    kept = []
    for theta in (nominal, 1.02 * nominal):
        s = sacc_io.new_sacc(nz)
        zero = np.zeros(3)
        sacc_io.add_xi(
            s, (0, 0), theta, zero, zero, grid="reporting", theta_nom=nominal
        )
        kept.append(len(cloe.cut(s, statistic="xi", theta=[10.1, 45.0]).mean))
    assert kept == [4, 4]


def test_galaxies_trace_cold_matter():
    """P_cb and its growth against CAMB, and the clustering that follows: heavier
    neutrinos raise it at fixed bias, more so on small scales."""
    import camb

    given = {k: TRUTH[k] for k in ("Omega_m", "Omega_b", "h", "n_s", "A_s_1e9")}
    given["m_nu"] = 0.4
    cosmo = Basis.from_names(given).resolve(
        lambda n, d: jnp.asarray(given.get(n, d), float),
        log_t=jnp.asarray(7.7),
        n_nu=3,
        nonlinear_model="mead2020_feedback",
    )
    z_tab = np.linspace(0, 3, 61)
    with _require_emulator_networks():
        pert = Perturbations(Background.from_cosmo(cosmo), z_tab, cosmo["logT"])
        p = camb.CAMBparams()
        p.set_cosmology(
            H0=67,
            ombh2=0.049 * 0.67**2,
            omch2=float(cosmo["omch2"]),
            mnu=0.4,
            nnu=3.044,
            num_massive_neutrinos=3,
        )
        p.InitPower.set_params(As=2.1e-9, ns=0.96)
        a_step = 0.02
        z = [0.5, 0.5 - 1.5 * a_step, 0.0]
        p.set_matter_power(redshifts=z, kmax=20.0)
        p.NonLinear = camb.model.NonLinear_none
        results = camb.get_results(p)
        cold = results.get_matter_power_interpolator(
            nonlinear=False,
            hubble_units=False,
            k_hunit=False,
            var1="delta_nonu",
            var2="delta_nonu",
        )
        k = np.array([0.01, 0.05, 0.3])
        npt.assert_allclose(pert.linear_today(k, cold=True), cold.P(0, k), rtol=3e-3)
        growth = np.sqrt(cold.P(z[1], 0.05) / cold.P(z[0], 0.05))
        rate = np.log(growth) / np.log((1 + z[0]) / (1 + z[1]))
        middle = np.array([np.sqrt((1 + z[0]) * (1 + z[1])) - 1])
        npt.assert_allclose(pert.growth_rate(middle, cold=True)[0], rate, rtol=5e-3)

        ratio = {}
        for exact in ((), ("GG",)):
            both = [
                _likelihood(
                    ["m_nu"],
                    n_massive_nu=3,
                    exact=exact,
                    rsd=bool(exact),
                    galaxies_trace=t,
                )
                for t in ("cb", "matter")
            ]
            cb, m = (np.asarray(f.model(jnp.array([0.4]))).reshape(4, -1) for f in both)
            ratio[exact] = cb / m - 1
            f_nu = 0.4 / 93.1 / 0.67**2 / 0.31
            npt.assert_allclose(ratio[exact][1, -1], 2 * f_nu, rtol=0.15)
            npt.assert_allclose(ratio[exact][2, -1], f_nu, rtol=0.15)
            npt.assert_allclose(ratio[exact][3], 0.0, atol=1e-12)
        npt.assert_allclose(ratio[()][0], ratio[("GG",)][0], atol=0.005)


def test_out_of_the_emulator_box_is_rejected_in_every_basis():
    model = _likelihood(["Omega_m", "A_s_1e9"])
    model.fill(jnp.array([0.31, 2.1]))
    assert abs(float(model.loglike(jnp.array([0.31, 2.1])))) < 1e-9
    assert float(jax.jit(model.loglike)(jnp.array([0.09, 2.1]))) == -1e300


def test_one_loop_bias_always_frees_the_clustering_constant(small_survey):
    from sp_validation.cloe.probe import build_model

    sky = small_survey.model("sky")
    sky.recipe["bands"] = dict(ell_min=10, ell_max=300, n=7)
    n_pair = len(sky.pairs)
    windows = np.broadcast_to(np.eye(301)[20:300:40], (n_pair, 7, 301))
    s = sky.sacc(np.ones((n_pair, 7)), windows, np.eye(7 * n_pair))
    cuts = dict(lens_ell_min=0, lens_k_max=dict(GG=9.0, GL=9.0), lens_source_pairs=[])
    held = {k: v for k, v in sky.truth.items() if k not in sky.priors and k != "m_0"}
    one_loop = build_model(sky.probe(), cuts, s, list(sky.priors), held)
    assert one_loop.vector.white_templates.shape[1] == sky.n_lens
    linear = small_survey.probe()
    held = {k: v for k, v in small_survey.truth.items() if k != "m_0"}
    held = {k: v for k, v in held.items() if k not in small_survey.priors}
    plain = build_model(linear, cuts, s, list(small_survey.priors), held)
    assert plain.vector.white_templates is None


def test_lens_cuts_can_follow_the_near_side_of_a_bin():
    from sp_validation import sacc_io
    from sp_validation.cloe.data import _lens_chi_bar, camb_background

    wide = np.where((Z > 0.05) & (Z < 0.15), 1.0, 0.0)
    s = sacc_io.new_sacc([(Z, NZ["L0"][1])], lens_nz=[(Z, wide), NZ["G1"]])
    reference = dict(
        Omega_c=0.26, Omega_b=0.05, h=0.67, n_s=0.96, A_s=2.1e-9, m_nu=0.06
    )
    mean = _lens_chi_bar(s, reference)
    near = _lens_chi_bar(s, reference, 0.2)
    chi = camb_background(reference).comoving_distance
    npt.assert_allclose(mean["G0"], float(chi(0.10)), rtol=0.02)
    # A flat n(z) weighted by 1/chi^2 has a fifth of its kernel below
    # 1 / (0.8 / chi_lo + 0.2 / chi_hi).
    lo, hi = float(chi(0.055)), float(chi(0.145))
    npt.assert_allclose(near["G0"], 1 / (0.8 / lo + 0.2 / hi), rtol=0.08)
    assert near["G1"] > 0.85 * mean["G1"]


def test_modes_that_make_n_z_negative_are_refused():
    from sp_validation.cloe.systematics import NzShiftModel

    d = np.gradient(NZ["L0"][1])[None, None]
    modes = NzModes(("u_0",), ("L0",), Z, 5 * d)
    model = NzShiftModel(["L0"], {"L0": NZ["L0"]}, Z, modes=modes)
    for amplitude, kept in ((0.1, True), (12.0, False)):
        _, residual = model.evaluate(
            lambda n, v, a=amplitude: jnp.asarray(a if n == "u_0" else v)
        )
        assert (float(residual) < 1e-9) is kept


def test_nbody_power_spans_its_two_emulators():
    """Shear and clustering rise with the table's power; the ends of the spread are
    the emulators, and the linear scales do not move."""
    from sp_validation.cloe.cosmology import nbody_table

    ln_k, z, mean, half = nbody_table()
    at = np.argmin(abs(ln_k)), np.argmin(abs(z - 0.3))
    npt.assert_allclose((mean + half)[at[1], at[0]], 0.022, atol=0.006)
    plain = _likelihood(["Omega_m"], galaxies_trace="cb")
    model = _likelihood(["nbody_spread"], nbody_power=True, galaxies_trace="cb")
    base = np.asarray(plain.model(jnp.array([TRUTH["Omega_m"]]))).reshape(4, -1)
    ends = [
        np.asarray(model.model(jnp.array([x]))).reshape(4, -1) / base - 1
        for x in (-1.0, 0.0, 1.0)
    ]
    npt.assert_allclose(ends[1], 0.5 * (ends[0] + ends[2]), atol=2e-4)
    # Shear at ell = 1500 sees k near 1 h/Mpc, where the emulators have more power.
    vector = [
        DataVector(
            [Block("cl", [("L0", "L0")], np.eye(1501)[1500:])], NZ, nbody_power=on
        )
        for on in (False, True)
    ]
    lenses = ("bias_", "mag_slope_", "Omega_m")
    held = {k: v for k, v in TRUTH.items() if not k.startswith(lenses)}
    small = [
        float(
            cloe.Likelihood(v, ["Omega_m"], fixed=held | f).model(jnp.array([0.31]))[0]
        )
        for v, f in (
            (vector[0], {}),
            (vector[1], {"nbody_spread": -1.0}),
            (vector[1], {"nbody_spread": 1.0}),
        )
    ]
    assert 1.002 < small[1] / small[0] < small[2] / small[0] < 1.04
    assert np.abs(np.array(ends)[:, 1, 0]).max() < 0.012
    assert np.abs(np.array(ends)).max() < 0.05


@pytest.mark.parametrize("trace", ["matter", "cb"])
def test_a_power_spectrum_given_by_hand_moves_every_probe(trace):
    """P(k) times 0.8 is every nonlinear Limber spectrum times 0.8."""
    theory = _likelihood(["Omega_m"], galaxies_trace=trace).theory

    def get_param(name, default):
        return jnp.asarray(TRUTH.get(name, default), dtype=float)

    pert = theory._make_perturbations(theory.cosmology(get_param))
    before, _ = theory.spectra(get_param)
    after, _ = theory.spectra(get_param, lnp=pert.lnp + np.log(0.8))
    npt.assert_allclose(after / before, 0.8, rtol=1e-6)


def test_tatt_decoupled_density_alignment_matches_bta_and_noncancels():
    """Decoupled A1d_IA / A1d_IA_<i> reproduces b_TA * A_IA_<i> to machine precision
    and produces a non-zero TATT density-weighted signal when A_IA_<i> = 0."""
    vector = DataVector(
        [Block("cl", PAIRS, np.eye(301)[10:300:30])],
        NZ,
        magnification=True,
        ia_model="TATT",
    )
    extra = {"A2_IA": 0.25, "eta2_IA": 0.0, "eta_IA": 0.0}
    fixed_base = {k: v for k, v in TRUTH.items() if k != "A_IA"} | extra
    base_like = cloe.Likelihood(vector, ["A_IA_0", "b_TA"], fixed=fixed_base)
    dec_like = cloe.Likelihood(vector, ["A_IA_0", "A1d_IA_0"], fixed=fixed_base)

    v_std = np.asarray(base_like.model(jnp.array([0.8, -0.35])))
    v_dec = np.asarray(dec_like.model(jnp.array([0.8, 0.8 * -0.35])))
    npt.assert_allclose(v_dec, v_std, rtol=1e-12, atol=1e-18)

    # Non-cancellation: when A_IA_0 = 0, b_TA gives zero density term, whereas A1d_IA_0 != 0 does not
    v_zero = np.asarray(dec_like.model(jnp.array([0.0, 0.0])))
    v_noncancel = np.asarray(dec_like.model(jnp.array([0.0, 0.40])))
    assert np.max(np.abs(v_noncancel - v_zero)) > 1e-12


def test_importing_cosmology_alone_pins_emulator_networks(tmp_path):
    """Importing ``sp_validation.cloe.cosmology`` without ``cloe.theory`` must
    already pin ``cloelib``'s emulator fetches to SHA256-checked downloads."""
    import subprocess
    import sys

    script = """
import sys
from pathlib import Path
import cloelib.cosmology.cosmopower_jax_cosmology as cp
import sp_validation.cloe.cosmology  # noqa: F401
from sp_validation.cloe import networks

assert "sp_validation.cloe.theory" not in sys.modules
assert getattr(cp.emulator_data, "pinned", False) is True

bad_dir = Path(sys.argv[1])
name = "lcdm-1mass-s8-fs8.npz"
(bad_dir / name).write_bytes(b"tampered")
networks.directory = lambda _name: bad_dir
try:
    cp.emulator_data(name)
except RuntimeError as exc:
    assert "pinned sha256" in str(exc)
else:
    raise AssertionError("unverified emulator file was accepted")
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True)


def test_networks_are_read_from_the_named_product(tmp_path, monkeypatch):
    """A machine that holds the product reads a network cloelib lacks from there."""
    from sp_validation import data_roots
    from sp_validation.cloe import networks

    name = "lcdm-1mass-s8-fs8.npz"
    product = tmp_path / networks.PRODUCT.split("}/")[1]
    product.mkdir(parents=True)
    (product / name).write_bytes(b"")
    monkeypatch.setenv("SPV_ROOT_UNIONS_PRODUCTS", str(tmp_path))
    data_roots.roots.cache_clear()
    monkeypatch.setattr(
        "cloelib.cosmology.cosmopower_jax_cosmology.__file__", str(tmp_path / "x.py")
    )
    try:
        assert networks.directory(name) == product
    finally:
        data_roots.roots.cache_clear()
