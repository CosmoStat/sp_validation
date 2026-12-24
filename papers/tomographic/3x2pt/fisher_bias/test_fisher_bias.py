"""Tests for the CLOE-JAX 3x2pt Fisher bias desk calculator.

Uses a lightweight in-memory 2-lens x 2-source synthetic survey (both harmonic
and real space) so the full suite runs offline in CI with zero cluster SACC
dependencies.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import blinding, cloe, sacc_io
from sp_validation.cloe.survey import Survey

from .calculator import (
    FisherBiasCalculator,
    build_real_space_sacc,
    load_survey,
)
from .cli import main as cli_main


def _make_mini_survey(tmp_path: Path) -> tuple[Survey, Path]:
    """Construct a fast 2-lens x 2-source Survey matching unions_v2_lsx structure."""
    z = np.arange(0.005, 2.505, 0.01)

    def _gauss(mu: float, sig: float) -> np.ndarray:
        n = np.exp(-0.5 * ((z - mu) / sig) ** 2) * (z > 0.02)
        return n / np.trapezoid(n, z)

    nz_src_path = tmp_path / "nz_sources.txt"
    nz_lens_path = tmp_path / "nz_lenses.txt"
    np.savetxt(
        nz_src_path,
        np.column_stack([z, _gauss(0.45, 0.14), _gauss(0.85, 0.18)]),
    )
    np.savetxt(
        nz_lens_path,
        np.column_stack([z, _gauss(0.22, 0.05), _gauss(0.38, 0.06)]),
    )
    survey_json = tmp_path / "survey_tomo.json"
    survey_json.write_text(
        json.dumps(
            {
                "area_deg2": 4500.0,
                "samples": {
                    "bin1": {"n_eff": 1.2, "sigma_e_per_component": 0.28},
                    "bin2": {"n_eff": 1.4, "sigma_e_per_component": 0.27},
                },
            }
        )
    )
    recipe = {
        "nside": 256,
        "lmax": 1200,
        "bands": {"ell_min": 30, "ell_max": 1000, "n": 12},
        "theta": {"min_arcmin": 4.0, "max_arcmin": 180.0, "nbins": 10},
        "z_grid": [0.005, 2.495, 0.01],
        "sources": {
            "nz": str(nz_src_path),
            "survey": str(survey_json),
        },
        "lenses": {
            "count": 4_000_000,
            "area_deg2": 4100.0,
            "nz": str(nz_lens_path),
            "bias": [1.2, 1.45],
            "fractions": [0.5, 0.5],
            "mag_slope": 0.4,
        },
        "cosmology": {
            "logA": 3.044,
            "omch2": 0.12057,
            "ombh2": 0.0219961,
            "h": 0.67,
            "n_s": 0.96,
            "HMCode_logT_AGN": 7.7,
            "m_nu": 0.06,
            "A_IA": 0.83,
            "eta_IA": 0.0,
        },
        "probe": {
            "engine": "cosmopower_mead2020_feedback",
            "ia_z_pivot": 0.62,
            "magnification": True,
        },
        "priors": {
            "cosmology": {
                "logA": {"dist": "flat", "min": 1.609, "max": 3.664},
                "omch2": {"dist": "flat", "min": 0.085, "max": 0.20},
                "ombh2": {"dist": "norm", "loc": 0.0219961, "scale": 0.00055},
                "h": {"dist": "flat", "min": 0.4, "max": 0.91},
                "n_s": {"dist": "norm", "loc": 0.96, "scale": 0.042},
                "HMCode_logT_AGN": {"dist": "flat", "min": 7.3, "max": 8.5},
                "A_IA": {"dist": "norm", "loc": 0.83, "scale": 0.78},
                "eta_IA": {"dist": "flat", "min": -5.0, "max": 5.0},
            },
            "lenses": {
                "bias_{i}": {"dist": "flat", "min": 0.5, "max": 3.0},
                "delta_z_G_{i}": {"dist": "norm", "loc": 0.0, "scale": 0.008},
                "mag_slope_{i}": {"dist": "norm", "loc": 0.4, "scale": 0.2},
            },
            "sources": {
                "delta_z_L_{i}": {"dist": "norm", "loc": 0.0, "scale": 0.024},
                "m_{i}": {"dist": "norm", "loc": 0.0, "scale": 0.01},
            },
        },
        "cuts": {
            "first": {
                "shear": [100, 1000],
                "lens_ell_min": 30,
                "lens_k_max": {"GG": 0.20, "GL": 0.15},
                "lens_source_pairs": [[0, 0], [0, 1], [1, 1]],
            }
        },
        "real_cuts": {
            "first": {
                "xi_plus": [10.0, 120.0],
                "xi_minus": [15.0, 120.0],
                "gammat": [5.0, 180.0],
                "w": [5.0, 180.0],
                "lens_r_min": {"GG": 8.0, "GL": 6.0},
                "lens_autos_only": True,
                "lens_source_pairs": [[0, 0], [0, 1], [1, 1]],
            }
        },
    }
    recipe_path = tmp_path / "mini_recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return load_survey(recipe_path, offline=True), recipe_path


def _make_harmonic_sacc(sv: Survey):
    labels = [tuple(map(sv.label, p)) for p in sv.pairs]
    nz = {sv.label(f): (sv.z, n) for f, n in sv.nz.items()}
    cl, _ = cloe.predict_cl(
        sv.truth,
        labels,
        nz,
        sv["lmax"],
        ia_z_pivot=sv["probe"]["ia_z_pivot"],
        magnification=True,
        engine=sv["probe"]["engine"],
    )
    op = np.broadcast_to(
        sv.binning[None, :, :], (len(sv.pairs),) + sv.binning.shape
    ).copy()
    bands = np.einsum("pbl,pl->pb", op, cl)
    # Simple realistic diagonal Gaussian bandpower variance (~3% per band + floor)
    sig = np.maximum(0.03 * np.abs(bands).ravel(), 1e-11)
    cov = np.diag(sig**2)
    return sv.sacc(bands, op, cov, metadata={"origin": "mini harmonic test"})


@pytest.fixture(scope="module")
def mini_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fisher_bias_mini")
    sv, recipe_path = _make_mini_survey(tmp)
    s_harm = _make_harmonic_sacc(sv)
    s_real = build_real_space_sacc(sv, lmax=1200)
    calc_harm = FisherBiasCalculator(sv, s_harm, cut="first", space="harmonic")
    calc_real = FisherBiasCalculator(
        sv, s_real, cut="first", space="real", xi_lmax=1200
    )
    return {
        "tmp": tmp,
        "survey": sv,
        "recipe_path": recipe_path,
        "s_harm": s_harm,
        "s_real": s_real,
        "calc_harm": calc_harm,
        "calc_real": calc_real,
    }


def test_harmonic_zero_linearity_and_warm_speed(mini_env):
    calc: FisherBiasCalculator = mini_env["calc_harm"]
    zero = calc.bias_from_delta_d(np.zeros_like(calc.d0), label="null")
    assert zero.delta_s8 == pytest.approx(0.0, abs=1e-12)
    assert zero.delta_omega_m == pytest.approx(0.0, abs=1e-12)
    assert zero.chi2_at_fid == pytest.approx(0.0, abs=1e-12)
    assert zero.assessment.regime == "valid"
    assert zero.assessment.reliable is True

    # Exact linearity in delta_d and sub-second warm runtime
    dd = 0.005 * calc.d0
    t0 = time.perf_counter()
    r1 = calc.bias_from_delta_d(dd, label="1x")
    r2 = calc.bias_from_delta_d(2.0 * dd, label="2x")
    dt = time.perf_counter() - t0
    assert dt < 1.0
    assert r2.delta_s8 == pytest.approx(2.0 * r1.delta_s8, rel=1e-10)
    assert r2.delta_omega_m == pytest.approx(2.0 * r1.delta_omega_m, rel=1e-10)
    assert r2.chi2_at_fid == pytest.approx(4.0 * r1.chi2_at_fid, rel=1e-10)


def test_nuisance_shifts_and_prior_duality(mini_env):
    calc: FisherBiasCalculator = mini_env["calc_harm"]
    # Exact Bayes duality: shifting sky data by +dm (linearized) equals shifting
    # Gaussian prior mean by -dm on cosmology derived parameters.
    dm = {"m_0": -0.02, "m_1": -0.03}
    r_data = calc.bias_from_nuisance(dm, exact_delta_d=False, label="data_lin")
    r_prior = calc.bias_from_prior_shift(dm, label="prior_shift")
    assert r_data.delta_s8 == pytest.approx(-r_prior.delta_s8, rel=1e-9, abs=1e-12)
    assert r_data.delta_omega_m == pytest.approx(
        -r_prior.delta_omega_m, rel=1e-9, abs=1e-12
    )

    # Exact nonlinear Delta d for small m agrees closely with linearized response
    r_exact = calc.bias_from_nuisance(dm, exact_delta_d=True, label="data_exact")
    assert r_exact.delta_s8 < 0.0
    assert abs(r_exact.delta_s8 - r_data.delta_s8) / abs(r_data.delta_s8) < 0.05

    # Source & lens delta_z, IA, and magnification shifts execute cleanly in < 10s warm
    t0 = time.perf_counter()
    r_dz = calc.bias_from_nuisance({"delta_z_L_0": 0.015, "delta_z_G_1": -0.005})
    r_ia = calc.bias_from_nuisance({"A_IA": 0.3})
    r_mag = calc.bias_from_nuisance({"mag_slope_0": 0.3, "mag_slope_1": 0.3})
    assert (time.perf_counter() - t0) < 10.0
    assert np.isfinite(r_dz.delta_s8_sigma)
    assert np.isfinite(r_ia.delta_s8_sigma)
    assert np.isfinite(r_mag.delta_s8_sigma)


def test_unmodeled_tatt_and_nlbias_perturbations(mini_env):
    calc: FisherBiasCalculator = mini_env["calc_harm"]
    r_tatt = calc.bias_from_nuisance(
        {"A2_IA": -1.0, "b_TA": 1.0}, probe_overrides={"ia_model": "TATT"}, label="tatt"
    )
    assert r_tatt.chi2_at_fid > 0.0
    assert np.isfinite(r_tatt.delta_s8_sigma)

    r_nl = calc.bias_from_nuisance(
        {
            "b2_0": -0.6,
            "b2_1": -0.5,
            "bs2_0": -0.1,
            "bs2_1": -0.25,
            "b3nl_0": 0.2,
            "b3nl_1": 0.45,
        },
        probe_overrides={"nonlinear_bias": True, "nlbias_coevolution": False},
        label="nlbias",
    )
    assert r_nl.chi2_at_fid > 0.0
    assert np.isfinite(r_nl.delta_omega_m_sigma)


def test_nz_swap_and_redshift_dependent_m_of_z(mini_env):
    calc: FisherBiasCalculator = mini_env["calc_harm"]
    sv: Survey = mini_env["survey"]
    # Shift true source bin 1 upward by +0.02 while keeping analysis n_cal fixed
    z = sv.z
    nz_shifted = {"l1": (z, np.interp(z - 0.02, z, sv.nz["l1"], left=0.0, right=0.0))}
    r_nz = calc.bias_from_nz(nz_shifted, label="nz_shift")
    r_dz = calc.bias_from_nuisance(
        {"delta_z_L_1": 0.02}, exact_delta_d=True, label="dz_shift"
    )
    assert np.sign(r_nz.delta_s8) == np.sign(r_dz.delta_s8)
    assert r_nz.delta_s8 == pytest.approx(r_dz.delta_s8, rel=0.15)

    # Negative m(z) reduces shear amplitude => negative Delta S8
    r_mz = calc.bias_from_nz(
        {}, m_of_z=lambda zz: -0.01 - 0.04 * zz, label="blending_mz"
    )
    assert r_mz.delta_s8 < -0.01


def test_real_space_and_psf_leakage(mini_env):
    calc_r: FisherBiasCalculator = mini_env["calc_real"]
    t0 = time.perf_counter()
    r_m = calc_r.bias_from_nuisance({"m": -0.02}, exact_delta_d=True, label="real_m")
    assert (time.perf_counter() - t0) < 10.0
    assert r_m.space == "real"
    assert r_m.delta_s8 < 0.0

    # PSF leakage: 2-param and 3-param, verifying exact quadratic scaling in alpha
    th = np.geomspace(1.0, 250.0, 30)
    rho = {}
    for k in range(6):
        rho[(k, "plus")] = (th, 1e-5 * (k + 1) * (10.0 / th))
        rho[(k, "minus")] = (th, 2e-6 * (k + 1) * (10.0 / th))

    r_a1 = calc_r.bias_from_psf(alpha=0.02, beta=0.0, rho_templates=rho, label="psf_a")
    r_a2 = calc_r.bias_from_psf(alpha=0.04, beta=0.0, rho_templates=rho, label="psf_2a")
    assert r_a2.delta_s8 == pytest.approx(4.0 * r_a1.delta_s8, rel=1e-10)
    assert r_a1.chi2_at_fid > 0.0

    r_3p = calc_r.bias_from_psf(
        alpha=[0.01, 0.02],
        beta=[1.0, 1.2],
        eta=[0.5, 0.5],
        rho_templates=rho,
        label="psf_3p",
    )
    assert np.isfinite(r_3p.delta_s8_sigma)


def test_prior_covariance_impact_and_regime_flags(mini_env):
    calc: FisherBiasCalculator = mini_env["calc_harm"]
    sv: Survey = mini_env["survey"]
    s_harm = mini_env["s_harm"]

    # Correlated m prior widens S8 error bar relative to tight m prior
    m_names = ("m_0", "m_1")
    cov_corr = (0.015**2) * np.array([[1.0, 0.7], [0.7, 1.0]])
    imp = calc.prior_covariance_impact({m_names: cov_corr})
    assert imp.width_ratio["S8"] > 1.0

    # with_priors reuses cached Jacobian (< 5 ms) and matches prior_covariance_impact
    t_p0 = time.perf_counter()
    calc_corr = calc.with_priors(prior_covariance={m_names: cov_corr})
    assert (time.perf_counter() - t_p0) < 0.1
    assert calc_corr.fisher_sigma["S8"] == pytest.approx(
        imp.updated_sigma["S8"], rel=1e-10
    )

    # Extreme perturbation triggers invalid_nonlinear_or_wall & wall_hits
    r_extreme = calc.bias_from_delta_d(5.0 * calc.d0, label="extreme")
    assert r_extreme.assessment.regime == "invalid_nonlinear_or_wall"
    assert r_extreme.assessment.reliable is False
    assert len(r_extreme.assessment.wall_hits) > 0

    # TATT extension at A2=0 flags prior_volume_blind and degenerate eta2_IA
    calc_tatt = FisherBiasCalculator(
        sv,
        s_harm,
        cut="first",
        space="harmonic",
        probe_overrides={"ia_model": "TATT"},
        prior_overrides={
            "A2_IA": {"dist": "flat", "min": -5.0, "max": 5.0},
            "eta2_IA": {"dist": "flat", "min": -5.0, "max": 5.0},
            "b_TA": {"dist": "flat", "min": 0.0, "max": 2.0},
        },
    )
    r_tatt0 = calc_tatt.bias_from_delta_d(
        np.zeros_like(calc_tatt.d0), label="tatt_null"
    )
    assert r_tatt0.assessment.prior_volume_blind is True
    assert "eta2_IA" in r_tatt0.assessment.degenerate_params
    assert r_tatt0.assessment.reliable is False


def test_correlated_shear_bias_prior(mini_env):
    """A recipe that samples latent parameters for m gives the shifts and widths of
    the same prior written as a covariance of m, and rejects unknown names."""
    direct: FisherBiasCalculator = mini_env["calc_harm"]
    cov = 0.01**2 * np.array([[1.0, 0.7], [0.7, 1.0]])
    direct = direct.with_priors(prior_covariance={("m_0", "m_1"): cov})
    recipe = yaml.safe_load(mini_env["recipe_path"].read_text())
    del recipe["priors"]["sources"]["m_{i}"]
    recipe["priors"]["correlated"] = [
        {"parameters": ["m_{i}"], "mean": 0.0, "scale": 0.01, "correlation": 0.7}
    ]
    latent = FisherBiasCalculator(Survey(recipe), mini_env["s_harm"])
    assert "m_0" not in latent.names
    assert latent.fisher_sigma["S8"] == pytest.approx(
        direct.fisher_sigma["S8"], rel=1e-6
    )
    for shift in ({"m": 0.01}, {"m_1": 0.01}):
        want = direct.bias_from_prior_shift(shift).delta_s8
        assert abs(want) > 1e-4
        assert latent.bias_from_prior_shift(shift).delta_s8 == pytest.approx(
            want, rel=1e-5
        )
        assert latent.bias_from_nuisance(shift).delta_s8 == pytest.approx(
            direct.bias_from_nuisance(shift).delta_s8, rel=1e-5
        )
    wide = {("m_0", "m_1"): 4 * cov}
    assert latent.prior_covariance_impact(wide).updated_sigma["S8"] == pytest.approx(
        direct.prior_covariance_impact(wide).updated_sigma["S8"], rel=1e-6
    )
    table = latent.response_table(["m_0"])["m_0"]
    assert table["prior_sd"] == pytest.approx(0.01)
    assert table["dS8"] == pytest.approx(
        direct.response_table(["m_0"])["m_0"]["dS8"], rel=1e-5
    )
    with pytest.raises(KeyError):
        latent.bias_from_prior_shift({"m_7": 0.01})
    with pytest.raises(ValueError):
        latent.prior_covariance_impact({("m_0",): np.array([[1e-4]])})


def test_recipe_fixed_parameters_reach_the_model(mini_env):
    recipe = yaml.safe_load(mini_env["recipe_path"].read_text())
    recipe["probe"]["ia_model"] = "TATT"
    recipe["fixed"] = {"b_TA": 1.0, "A2_IA": 0.0, "eta2_IA": 0.0}
    calc = FisherBiasCalculator(Survey(recipe), mini_env["s_harm"])
    assert calc.fixed["b_TA"] == 1.0 and calc.truth["b_TA"] == 1.0
    assert np.abs(calc.d0 - mini_env["calc_harm"].d0).max() > 0


def test_cli_smoke(mini_env):
    tmp: Path = mini_env["tmp"]
    sacc_path = tmp / "mini_harm.sacc"
    sacc_io.save(mini_env["s_harm"], sacc_path, blind=blinding.NONE)
    out_resp = tmp / "resp.json"
    out_shift = tmp / "shift.json"

    cli_main(
        [
            "response",
            "--recipe",
            str(mini_env["recipe_path"]),
            "--sacc",
            str(sacc_path),
            "--params",
            "m_0,m_1,delta_z_L_0",
            "--out",
            str(out_resp),
        ]
    )
    resp = json.loads(out_resp.read_text())
    assert set(resp["response"].keys()) == {"m_0", "m_1", "delta_z_L_0"}

    cli_main(
        [
            "shift",
            "--recipe",
            str(mini_env["recipe_path"]),
            "--sacc",
            str(sacc_path),
            "--m",
            "-0.02,-0.02",
            "--out",
            str(out_shift),
        ]
    )
    shift = json.loads(out_shift.read_text())
    assert shift["delta_derived"]["S8"] < 0.0
    assert shift["assessment"]["regime"] == "valid"


def test_sc01_bispectrum_and_cgm_dust_perturbations(mini_env):
    from .perturbations import (
        _bispectrum_integral_z,
        _camb_survey_context,
        cgm_dust_delta_cl,
        pei92_smc,
        source_mag_bispectrum_delta_cl,
    )

    assert pei92_smc(0.55) == pytest.approx(1.0, rel=1e-12)
    assert pei92_smc(0.375) > pei92_smc(0.55) > pei92_smc(0.89)

    sv = mini_env["survey"]
    lmax = 600
    ctx = _camb_survey_context(sv, z_max=1.8, n_z=20)
    ell_nodes = np.unique(np.round(np.geomspace(10, lmax, 10)).astype(int))
    b_int = _bispectrum_integral_z(ctx, ell_nodes, n_l1=12, n_phi=10)

    res = source_mag_bispectrum_delta_cl(
        sv,
        lmax,
        {"rs": [1.0, 1.0], "2rs": [2.0, 2.0]},
        include_comag=True,
        _ctx=ctx,
        _b_int=b_int,
        _ell_nodes=ell_nodes,
    )
    assert res["rs"].shape == (len(sv.pairs), lmax + 1)
    np.testing.assert_allclose(res["2rs"], 2.0 * res["rs"], rtol=1e-12)
    # Reduced shear (q = 1) adds positive power to LL autos at high ell
    ll_idx = sv.pairs.index(("l1", "l1"))
    assert res["rs"][ll_idx, 500] > 0.0

    dust1 = cgm_dust_delta_cl(
        sv, lmax, amp_scale=1.0, _ctx=ctx, _b_int=b_int, _ell_nodes=ell_nodes
    )
    dust05 = cgm_dust_delta_cl(
        sv, lmax, amp_scale=0.5, _ctx=ctx, _b_int=b_int, _ell_nodes=ell_nodes
    )
    assert set(dust1) == {
        "dust_lens_2pt",
        "dust_src_3pt_gl",
        "dust_src_3pt_ll",
        "dust_total",
    }
    np.testing.assert_allclose(
        dust05["dust_src_3pt_ll"], 0.5 * dust1["dust_src_3pt_ll"], rtol=1e-12
    )
    # Source dust attenuates/reddens background shear -> negative shift in LL
    assert dust1["dust_src_3pt_ll"][ll_idx, 500] < 0.0
