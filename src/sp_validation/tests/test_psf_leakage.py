"""PSF-leakage helpers of the cosmology validation: alpha, xi_psf_sys, summaries.

Synthetic inputs only. The object-wise smoke test runs the real
shear_psf_leakage regression on a toy catalogue and therefore needs the
scientific stack (the container).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sp_validation.cosmo_val.psf_systematics import PSFSystematicsMixin

mixin = PSFSystematicsMixin()

N_THETA = 5
RHO = np.full(N_THETA, 2.0)
TINY = np.diag(np.full(N_THETA, 1e-16))


def _xi_sys(tau_a, tau_b, sig_a, sig_b, same_bin, seed=0, n_samples=40_000):
    return mixin._compute_scale_dependent_xi_psf_sys(
        RHO,
        tau_a,
        tau_b,
        TINY,
        np.diag(np.full(N_THETA, sig_a**2)),
        np.diag(np.full(N_THETA, sig_b**2)),
        n_samples=n_samples,
        same_bin=same_bin,
        seed=seed,
    )


def test_xi_sys_central_value():
    tau_a = np.linspace(1.0, 2.0, N_THETA)
    tau_b = np.linspace(0.5, 3.0, N_THETA)
    xi, _ = _xi_sys(tau_a, tau_b, 0.01, 0.02, same_bin=False)
    np.testing.assert_allclose(xi, tau_a * tau_b / RHO)


def test_xi_sys_auto_pair_reuses_tau_draw():
    mu, sig = 1.0, 0.01
    tau = np.full(N_THETA, mu)
    _, err = _xi_sys(tau, tau, sig, sig, same_bin=True)
    np.testing.assert_allclose(err, 2 * mu * sig / RHO, rtol=0.03)


def test_xi_sys_cross_pair_uses_both_variances():
    mu_a, mu_b, sig_a, sig_b = 1.0, 3.0, 0.01, 0.03
    _, err = _xi_sys(
        np.full(N_THETA, mu_a), np.full(N_THETA, mu_b), sig_a, sig_b, same_bin=False
    )
    expected = np.sqrt(mu_b**2 * sig_a**2 + mu_a**2 * sig_b**2) / RHO
    np.testing.assert_allclose(err, expected, rtol=0.03)


def test_xi_sys_errors_reproducible():
    tau = np.full(N_THETA, 1.0)
    _, err_1 = _xi_sys(tau, tau, 0.1, 0.1, same_bin=False, seed=7)
    _, err_2 = _xi_sys(tau, tau, 0.1, 0.1, same_bin=False, seed=7)
    _, err_3 = _xi_sys(tau, tau, 0.1, 0.1, same_bin=False, seed=8)
    np.testing.assert_array_equal(err_1, err_2)
    assert not np.array_equal(err_1, err_3)


def _handlers(rho, tau, var_rho, var_tau):
    theta = np.geomspace(1, 100, len(rho))
    rho_h = SimpleNamespace(
        rho_stats={"theta": theta, "rho_0_p": rho, "varrho_0_p": var_rho}
    )
    tau_h = SimpleNamespace(tau_stats={"tau_0_p": tau, "vartau_0_p": var_tau})
    return rho_h, tau_h


def test_alpha_leakage_central_value_and_reproducible():
    rho = np.linspace(1.0, 2.0, N_THETA)
    tau = np.linspace(0.01, 0.03, N_THETA)
    rho_h, tau_h = _handlers(rho, tau, np.full(N_THETA, 1e-4), np.full(N_THETA, 1e-6))
    theta, alpha, err = mixin._get_alpha_leakage(rho_h, tau_h, seed=3)
    np.testing.assert_array_equal(theta, rho_h.rho_stats["theta"])
    np.testing.assert_allclose(alpha, tau / rho)
    _, _, err_again = mixin._get_alpha_leakage(rho_h, tau_h, seed=3)
    np.testing.assert_array_equal(err, err_again)
    assert np.all(err > 0)


def test_alpha_summaries_recover_affine_model():
    c, m = 0.01, 2e-4
    theta = np.geomspace(1, 100, 12)
    alpha_err = np.linspace(1e-3, 3e-3, theta.size)
    alpha = c + m * theta

    out = PSFSystematicsMixin._alpha_summaries(theta, alpha, alpha_err)

    assert out["alpha_0"].nominal_value == pytest.approx(c, rel=1e-8)
    assert 0 < out["alpha_0"].std_dev < alpha_err.max()
    assert out["alpha_1"].nominal_value == pytest.approx(alpha[0])
    assert out["alpha_1"].std_dev == pytest.approx(alpha_err[0])
    w = 1 / alpha_err**2
    mean = np.sum(w * alpha) / np.sum(w)
    assert out["alpha_mean"].nominal_value == pytest.approx(mean)
    std = np.sqrt(np.sum(w * (alpha - mean) ** 2) / np.sum(w))
    assert out["alpha_mean"].std_dev == pytest.approx(std)


def _objectwise_config(tmp_path, n_gal=3000, seed=11):
    """Toy shear catalogue with PSF columns and two tomographic bins."""
    from astropy.table import Table

    rng = np.random.default_rng(seed)
    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    e1_psf = rng.normal(0, 0.03, n_gal)
    e2_psf = rng.normal(0, 0.03, n_gal)
    tomo_bin = rng.integers(1, 3, n_gal)
    leak = np.where(tomo_bin == 1, 0.05, 0.15)
    Table(
        {
            "RA": rng.uniform(10, 12, n_gal),
            "Dec": rng.uniform(10, 12, n_gal),
            "e1": leak * e1_psf + rng.normal(0, 0.02, n_gal),
            "e2": leak * e2_psf + rng.normal(0, 0.02, n_gal),
            "w": np.ones(n_gal),
            "e1_PSF": e1_psf,
            "e2_PSF": e2_psf,
            "fwhm_PSF": rng.uniform(0.6, 0.8, n_gal),
            "tomo_bin": tomo_bin,
        }
    ).write(cat_dir / "shear.fits")

    version = "TestCatalog"
    config = {
        "nz": {"subdir": str(cat_dir), "dndz": {"blind": "A", "path": "dndz"}},
        "paths": {"output": str(output_dir)},
        version: {
            "subdir": str(cat_dir),
            "pipeline": "SP",
            "colour": "C0",
            "marker": "o",
            "shear": {
                "path": "shear.fits",
                "w_col": "w",
                "e1_col": "e1",
                "e2_col": "e2",
                "e1_PSF_col": "e1_PSF",
                "e2_PSF_col": "e2_PSF",
                "tomo_bin_col": "tomo_bin",
                "R": 1.0,
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config, sort_keys=False))
    return version, {
        "catalog_config": str(config_path),
        "output_dir": str(output_dir),
    }


def test_objectwise_leakage_and_plot_smoke(tmp_path, monkeypatch):
    """Object-wise fit per bin and the comparison plot, alpha(theta) stubbed.

    The rho/tau products are replaced by a synthetic alpha(theta), so this
    covers the object-wise regression, the per-bin storage and the plot, not
    the rho/tau loading.
    """
    pytest.importorskip("shear_psf_leakage")
    import matplotlib

    matplotlib.use("Agg")
    # TeX text rendering dominates the run time of the ~20 diagnostic figures
    monkeypatch.setitem(matplotlib.rcParams, "text.usetex", False)
    from sp_validation.cosmo_val import CosmologyValidation

    version, params = _objectwise_config(tmp_path)
    cv = CosmologyValidation(versions=[version], npatch=1, **params)

    theta = np.geomspace(1, 100, 6)
    monkeypatch.setattr(
        cv,
        "_load_alpha_leakage",
        lambda ver, tomo_bin_id, cov_type=None: (
            theta,
            0.01 + 1e-4 * theta,
            np.full(theta.size, 1e-3),
        ),
    )

    cv.plot_objectwise_leakage()
    coeff = cv.leakage_coeff[version]["tomo_bin_all"]
    assert {"a11", "a22", "aii_mean", "alpha_mean", "alpha_1", "alpha_0"} <= set(coeff)
    assert coeff["alpha_0"].nominal_value == pytest.approx(0.01)
    assert (tmp_path / "output" / "leakage_coefficients.png").exists()

    cv.plot_objectwise_leakage(tomography=True)
    for tomo_bin_id, expected in ((1, 0.05), (2, 0.15)):
        bin_coeff = cv.leakage_coeff[version][f"tomo_bin_{tomo_bin_id}"]
        assert bin_coeff["aii_mean"].nominal_value == pytest.approx(expected, abs=0.03)
        assert "alpha_mean" in bin_coeff
    assert (tmp_path / "output" / "leakage_coefficients_tomo.png").exists()


def test_leakage_object_reads_the_selected_rows(tmp_path):
    """The object-wise reader keeps the rows a galaxy mask selects."""
    pytest.importorskip("shear_psf_leakage")
    from sp_validation.cosmo_val import CosmologyValidation
    from sp_validation.cosmo_val.core import _LeakageObject

    version, params = _objectwise_config(tmp_path)
    cv = CosmologyValidation(versions=[version], npatch=1, **params)
    obj = object.__new__(_LeakageObject)
    obj.entries = cv.cc[version]

    mask = cv._get_galaxy_mask(version, 2)
    obj.read_data(selection=mask)
    assert len(obj._dat) == mask.sum()
    assert np.all(obj._dat["tomo_bin"] == 2)

    with pytest.raises(ValueError, match="different length"):
        obj.read_data(selection=mask[1:])


class _ObjectwiseControlFlow(PSFSystematicsMixin):
    """Two versions, one of which lacks a catalogue column."""

    def __init__(self):
        self.versions = ["good", "bad"]
        obj = SimpleNamespace(
            check_params=lambda: None,
            update_params=lambda: None,
            prepare_output=lambda: None,
        )
        self.results_objectwise = {"good": obj, "bad": obj}

    def _get_tomo_bins_for_versions(self, versions, tomography):
        return {v: {"ids": [1, 2] if tomography else ["all"]} for v in versions}

    def _objectwise_leakage_bin(self, obj, ver, *args):
        if ver == "bad":
            raise KeyError("fwhm_PSF")
        return {"aii_mean": 0.1}

    def print_start(self, *args):
        pass

    def print_magenta(self, *args):
        pass


def test_version_missing_a_column_stays_dropped():
    cv = _ObjectwiseControlFlow()
    cv.calculate_objectwise_leakage()
    assert set(cv.results_objectwise) == {"good"}
    assert set(cv.leakage_coeff) == {"good"}
    cv.calculate_objectwise_leakage(tomography=True)
    assert "tomo_bin_1" in cv.leakage_coeff["good"]


@pytest.mark.parametrize(
    "cov_estimate_method, expected",
    [("sim", 500), ("jk", 150), ("th", None)],
)
def test_rho_tau_fit_debiases_estimated_covariances(
    monkeypatch, cov_estimate_method, expected
):
    """Simulation and jackknife covariances get Hartlap-debiased; theory does not.

    The debiasing count is the number of simulations (``n_sim_cov``) or of
    jackknife patches the covariance was estimated from.
    """
    from sp_validation.cosmo_val import psf_systematics

    seen = {}

    def fake_get_samples(*args, apply_debias, **kwargs):
        seen["apply_debias"] = apply_debias
        return None, None, None

    monkeypatch.setattr(psf_systematics, "get_samples", fake_get_samples)
    cv = SimpleNamespace(
        cov_estimate_method=cov_estimate_method,
        n_sim_cov=500,
        rho_tau_method="lsq",
        psf_fitter=None,
        basename=lambda version, tomo_bin_a="all": version,
    )
    cv.get_samples = PSFSystematicsMixin.get_samples.__get__(cv)
    cv.get_samples("v", {"patch_number": 150}, "all")
    assert seen["apply_debias"] == expected


def test_set_params_leakage_scale_uses_version_redshift_path(tmp_path):
    """Per-version shear.redshift_path takes precedence over global nz.dndz.path (#315)."""
    ver_nz = str(tmp_path / "nz_v1.4.6.3.txt")
    tomo_nz = str(tmp_path / "nz_tomo.txt")
    global_nz = str(tmp_path / "v1.0_dndz_{pipeline}_A.txt")

    base_star = {
        "path": str(tmp_path / "star.fits"),
        "ra_col": "RA",
        "dec_col": "Dec",
        "e1_col": "e1",
        "e2_col": "e2",
    }
    base_shear = {
        "path": str(tmp_path / "shear.fits"),
        "e1_col": "e1",
        "e2_col": "e2",
        "w_col": "w",
    }

    class _CV(PSFSystematicsMixin):
        theta_min = 1.0
        theta_max = 250.0
        nbins = 20
        cc = {
            "paths": {"output": str(tmp_path / "out")},
            "nz": {"dndz": {"path": global_nz}},
            "v_single": {
                "pipeline": "SP",
                "shear": {**base_shear, "redshift_path": ver_nz},
                "star": base_star,
            },
            "v_tomo": {
                "pipeline": "SP",
                "shear": {
                    **base_shear,
                    "redshift_path": tomo_nz,
                    "tomo_bin_col": "TOM_BIN_ID",
                },
                "star": base_star,
            },
            "v_legacy": {
                "pipeline": "SP",
                "shear": dict(base_shear),
                "star": base_star,
            },
        }

    cv = _CV()
    assert cv.set_params_leakage_scale("v_single")["dndz_path"] == ver_nz
    assert (
        cv.set_params_leakage_scale("v_tomo")["dndz_path"]
        == f"{tmp_path / 'out'}/leakage_v_tomo/dndz_v_tomo_nontomo.txt"
    )
    assert cv.set_params_leakage_scale("v_legacy")["dndz_path"] == str(
        tmp_path / "v1.0_dndz_SP_A.txt"
    )

    del cv.cc["nz"]
    with pytest.raises(KeyError, match="neither shear.redshift_path nor global nz"):
        cv.set_params_leakage_scale("v_legacy")


def test_calculate_scale_dependent_leakage_materializes_tomo_nontomo_nz(tmp_path):
    """Tomographic versions write their own summed 2-column n(z) before do_xi_sys."""
    from contextlib import nullcontext

    z = np.array([0.1, 0.5, 1.0])
    nz_sum = np.array([0.2, 0.5, 0.3])
    out_dir = tmp_path / "out"
    expected_path = out_dir / "leakage_v_tomo" / "dndz_v_tomo_nontomo.txt"
    seen_during_xi_sys = {}

    class _FakeLeakage:
        def __init__(self):
            self._params = {"dndz_path": str(expected_path)}

        def temporarily_read_data(self, **_):
            return nullcontext()

        def compute_corr_gp_pp_alpha(self, output_base_path):
            pass

        def do_alpha(self, fast=True):
            pass

        def do_xi_sys(self):
            data = np.loadtxt(self._params["dndz_path"])
            seen_during_xi_sys["data"] = data

    class _CV(PSFSystematicsMixin):
        versions = ["v_tomo"]
        cc = {
            "paths": {"output": str(out_dir)},
            "v_tomo": {"shear": {"tomo_bin_col": "TOM_BIN_ID"}},
        }
        results = {"v_tomo": _FakeLeakage()}

        def _output_path(self, *parts):
            return str(out_dir.joinpath(*parts))

        def get_redshift(self, ver):
            return z, nz_sum

        def print_start(self, *args):
            pass

        print_done = print_magenta = print_green = print_start

    _CV().calculate_scale_dependent_leakage()
    assert expected_path.exists()
    np.testing.assert_allclose(seen_during_xi_sys["data"][:, 0], z)
    np.testing.assert_allclose(seen_during_xi_sys["data"][:, 1], nz_sum)


@pytest.mark.parametrize("case", ["dndz_path", "redshift_path", "global_nz", "tomo"])
def test_calculate_scale_dependent_leakage_xi_theo_reuses_dndz_choice(
    tmp_path, monkeypatch, case
):
    """The xi_theo branch honours shear.dndz_path, shear.redshift_path, and global nz.dndz.path."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from sp_validation import theory

    z = np.array([0.1, 0.5, 1.0])
    nz_1 = np.array([0.2, 0.5, 0.3])
    nz_2 = np.array([0.1, 0.3, 0.1])
    theta = np.array([2.0, 10.0, 50.0])

    nz_file = tmp_path / "nz_SP_A.txt"
    if case == "tomo":
        np.savetxt(nz_file, np.column_stack([z, nz_1, nz_2]), header="z bin1 bin2")
        expected_nz = nz_1 + nz_2
    else:
        np.savetxt(nz_file, np.column_stack([z, nz_1]), header="z dn_dz")
        expected_nz = nz_1

    out_dir = tmp_path / "out"
    base_star = {
        "path": str(tmp_path / "star.fits"),
        "ra_col": "RA",
        "dec_col": "Dec",
        "e1_col": "e1",
        "e2_col": "e2",
    }
    base_shear = {
        "path": str(tmp_path / "shear.fits"),
        "e1_col": "e1",
        "e2_col": "e2",
        "w_col": "w",
    }
    if case == "dndz_path":
        shear_cfg = {**base_shear, "dndz_path": str(nz_file)}
        global_nz = {}
    elif case == "redshift_path":
        shear_cfg = {**base_shear, "redshift_path": str(nz_file)}
        global_nz = {}
    elif case == "tomo":
        shear_cfg = {
            **base_shear,
            "redshift_path": str(nz_file),
            "tomo_bin_col": "TOM_BIN_ID",
        }
        global_nz = {}
    else:
        shear_cfg = dict(base_shear)
        global_nz = {"nz": {"dndz": {"path": str(tmp_path / "nz_{pipeline}_A.txt")}}}

    seen = {}

    def fake_xi_pm(cosmo, z_arg, dndz_arg, theta_arg):
        seen["z"] = np.asarray(z_arg)
        seen["dndz"] = np.asarray(dndz_arg)
        seen["theta"] = np.asarray(theta_arg)
        return np.full_like(theta_arg, 1e-5), np.full_like(theta_arg, 5e-6)

    monkeypatch.setattr(theory, "xi_pm", fake_xi_pm)

    class _FakeLeakage:
        def __init__(self, params):
            self._params = params
            self.r_corr_gp = SimpleNamespace(meanr=theta)

        def temporarily_read_data(self, **_):
            return nullcontext()

        def compute_corr_gp_pp_alpha(self, output_base_path):
            pass

        def do_alpha(self, fast=True):
            pass

        def do_xi_sys(self, xi_theo=None):
            seen["xi_theo"] = xi_theo

    class _CV(PSFSystematicsMixin):
        versions = ["ver"]
        theta_min = 1.0
        theta_max = 250.0
        nbins = 20
        cc = {
            "paths": {"output": str(out_dir)},
            **global_nz,
            "ver": {"pipeline": "SP", "shear": shear_cfg, "star": base_star},
        }

        def _output_path(self, *parts):
            return str(out_dir.joinpath(*parts))

        def get_redshift(self, ver):
            data = np.loadtxt(self.cc[ver]["shear"]["redshift_path"])
            return data[:, 0], np.sum(data[:, 1:], axis=1)

        def print_start(self, *args):
            pass

        print_done = print_magenta = print_green = print_start

    cv = _CV()
    cv.results = {"ver": _FakeLeakage(cv.set_params_leakage_scale("ver"))}
    cv.calculate_scale_dependent_leakage()

    np.testing.assert_allclose(seen["z"], z)
    np.testing.assert_allclose(seen["dndz"], expected_nz)
    np.testing.assert_allclose(seen["theta"], theta)
    assert seen["xi_theo"] is not None
    if case == "tomo":
        assert not (out_dir / "leakage_ver" / "dndz_ver_nontomo.txt").exists()
