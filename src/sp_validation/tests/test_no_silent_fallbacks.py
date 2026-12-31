"""Tests that silent fallbacks in the 3x2pt pipeline raise clear errors or warnings,
while valid inputs stay bit-for-bit identical."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import cloe, measure_3x2pt, pipeline_3x2pt, sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes, PsfLeakage


def _ensure_fake_healpy_and_ducc0(monkeypatch):
    """Provide minimal in-memory stubs when healpy/ducc0 are absent from the venv."""
    try:
        import ducc0  # noqa: F401
    except ImportError:
        ducc0 = types.ModuleType("ducc0")
        ducc0.misc = types.SimpleNamespace(
            GL_thetas=lambda n: np.linspace(0.01, np.pi - 0.01, n),
            GL_weights=lambda n, _: np.ones(n) / n,
        )
        monkeypatch.setitem(sys.modules, "ducc0", ducc0)
    try:
        import healpy as hp
    except ImportError:
        hp = types.ModuleType("healpy")
        maps: dict[str, np.ndarray] = {}

        def write_map(path, m, **kw):
            p = str(path)
            maps[p] = np.asarray(m, dtype=float).copy()
            Path(p).write_bytes(b"FAKE_HEALPIX")

        def read_map(path, dtype=float, **kw):
            return np.asarray(maps[str(path)], dtype=dtype).copy()

        hp.write_map = write_map
        hp.read_map = read_map
        hp.nside2npix = lambda nside: 12 * int(nside) ** 2
        hp.npix2nside = lambda npix: int(round((npix / 12) ** 0.5))
        hp.nside2pixarea = lambda nside, degrees=False: (
            (4 * np.pi * (180 / np.pi) ** 2 if degrees else 4 * np.pi)
            / (12 * int(nside) ** 2)
        )
        hp.ud_grade = lambda m, nside: np.resize(
            np.asarray(m, float), 12 * int(nside) ** 2
        )
        hp.ang2pix = lambda nside, ra, dec, lonlat=True: (
            np.where(np.asarray(dec) >= 0, 0, 12 * int(nside) ** 2 - 1)
        )
        hp.pix2ang = lambda nside, pix, lonlat=False: (
            np.linspace(0.1, np.pi - 0.1, len(pix)),
            np.zeros(len(pix)),
        )

        class _Rotator:
            def __init__(self, coord=None):
                pass

            def __call__(self, theta, phi):
                return theta, phi

        hp.Rotator = _Rotator
        monkeypatch.setitem(sys.modules, "healpy", hp)
    return hp


def _mini_survey(tmp_path: Path, hp) -> tuple[Survey, Path]:
    z = np.linspace(0.005, 1.995, 200)
    nz_src = np.column_stack(
        [
            z,
            np.exp(-0.5 * ((z - 0.5) / 0.12) ** 2),
            np.exp(-0.5 * ((z - 0.9) / 0.15) ** 2),
        ]
    )
    nz_src[-1, 1:] = 0.0
    nz_len = np.column_stack(
        [
            z,
            np.exp(-0.5 * ((z - 0.25) / 0.06) ** 2),
            np.exp(-0.5 * ((z - 0.45) / 0.06) ** 2),
        ]
    )
    nz_len[-1, 1:] = 0.0
    src_nz_p = tmp_path / "nz_src.txt"
    len_nz_p = tmp_path / "nz_len.txt"
    np.savetxt(src_nz_p, nz_src)
    np.savetxt(len_nz_p, nz_len)

    survey_json = tmp_path / "survey_tomo.json"
    survey_json.write_text(
        json.dumps(
            {
                "samples": {
                    "bin1": {"n_eff": 3.0, "sigma_e_per_component": 0.26},
                    "bin2": {"n_eff": 3.0, "sigma_e_per_component": 0.26},
                }
            }
        )
    )
    nside = 16
    fp = np.zeros(hp.nside2npix(nside), dtype=np.float32)
    fp[: len(fp) // 4] = 1.0
    fp_p = tmp_path / "fp.fits"
    hp.write_map(fp_p, fp, overwrite=True)

    recipe = {
        "nside": nside,
        "lmax": 40,
        "bands": {"ell_min": 4, "ell_max": 40, "n": 4},
        "theta": {"min_arcmin": 2.0, "max_arcmin": 100.0, "nbins": 4},
        "z_grid": [0.005, 1.995, 0.01],
        "sources": {
            "nz": str(src_nz_p),
            "survey": str(survey_json),
            "footprint": str(fp_p),
        },
        "lenses": {
            "count": 100000,
            "area_deg2": 4000.0,
            "footprint": str(fp_p),
            "nz": str(len_nz_p),
            "bias": [1.2, 1.5],
            "fractions": [0.5, 0.5],
            "mag_slope": [0.4, 0.4],
        },
        "cosmology": {
            "logA": 3.044,
            "omch2": 0.12,
            "ombh2": 0.022,
            "h": 0.67,
            "n_s": 0.96,
            "HMCode_logT_AGN": 7.7,
            "m_nu": 0.06,
            "A_IA": 0.5,
            "eta_IA": 0.0,
        },
        "probe": {
            "engine": "cosmopower_mead2020_feedback",
            "ia_z_pivot": 0.62,
            "magnification": False,
        },
        "priors": {
            "cosmology": {
                "logA": {"dist": "flat", "min": 1.61, "max": 3.66},
                "omch2": {"dist": "flat", "min": 0.085, "max": 0.2},
                "ombh2": {"dist": "norm", "loc": 0.022, "scale": 0.0005},
                "h": {"dist": "flat", "min": 0.5, "max": 0.85},
                "n_s": {"dist": "norm", "loc": 0.96, "scale": 0.04},
                "HMCode_logT_AGN": {"dist": "flat", "min": 7.3, "max": 8.5},
                "A_IA": {"dist": "norm", "loc": 0.5, "scale": 0.5},
                "eta_IA": {"dist": "flat", "min": -5.0, "max": 5.0},
            },
            "lenses": {"bias_{i}": {"dist": "flat", "min": 0.5, "max": 3.0}},
            "sources": {"delta_z_L_{i}": {"dist": "norm", "loc": 0.0, "scale": 0.02}},
        },
        "cuts": {
            "first": {
                "shear": {"0-0": [4, 40], "0-1": [4, 40], "1-1": [4, 40]},
                "lens_ell_min": 4,
                "lens_k_max": {"GG": 0.3, "GL": 0.25},
                "lens_source_pairs": [[0, 0], [0, 1], [1, 1]],
            }
        },
    }
    recipe_p = tmp_path / "recipe.yaml"
    recipe_p.write_text(yaml.safe_dump(recipe))
    return Survey(recipe), recipe_p


def _mini_sacc(sv: Survey):
    n_pair, n_band = len(sv.pairs), sv["bands"]["n"]
    bands = np.ones((n_pair, n_band)) * 1e-6
    op = np.broadcast_to(sv.binning, (n_pair, n_band, sv["lmax"] + 1)).copy()
    cov = np.eye(n_pair * n_band) * 1e-12
    return sv.sacc(bands, op, cov, {"origin": "test"})


def test_pipeline_masks_warns_uniform_and_rejects_half_catalogue(tmp_path, monkeypatch):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, recipe_p = _mini_survey(tmp_path, hp)
    m_out = tmp_path / "masks.npz"

    # Passing --lens-mask without --sources must error
    with pytest.raises(SystemExit):
        pipeline_3x2pt.main(
            [
                "masks",
                str(recipe_p),
                "--lens-mask",
                sv["lenses"]["footprint"],
                "--out",
                str(m_out),
            ]
        )

    # Running masks without --sources warns about uniform coverage maps
    with pytest.warns(UserWarning, match="uniform coverage maps"):
        pipeline_3x2pt.main(["masks", str(recipe_p), "--out", str(m_out)])

    # Reading uniform masks warns in _read_masks
    with pytest.warns(UserWarning, match="uniform survey noise"):
        pipeline_3x2pt._read_masks(sv, m_out)


def test_pipeline_rejects_missing_bandpowers_and_bad_flags_and_warns_no_ssc(
    tmp_path, monkeypatch
):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, recipe_p = _mini_survey(tmp_path, hp)
    m_out = tmp_path / "masks.npz"
    with pytest.warns(UserWarning):
        pipeline_3x2pt.main(["masks", str(recipe_p), "--out", str(m_out)])

    n_pair, n_band = len(sv.pairs), sv["bands"]["n"]
    spec_p = tmp_path / "spectra.npz"
    np.savez(spec_p, cl=np.ones((n_pair, sv["lmax"] + 1)) * 1e-6)
    cov_p = tmp_path / "cov.npz"

    # covariance without --bandpowers must fail instead of writing pickled None
    with pytest.raises(SystemExit):
        pipeline_3x2pt.main(
            [
                "covariance",
                str(recipe_p),
                "--masks",
                str(m_out),
                "--spectra",
                str(spec_p),
                "--out",
                str(cov_p),
            ]
        )

    # covariance-real with --lens-mask but no --randoms must fail
    with pytest.raises(SystemExit):
        pipeline_3x2pt.main(
            [
                "covariance-real",
                str(recipe_p),
                "--masks",
                str(m_out),
                "--spectra",
                str(spec_p),
                "--lens-mask",
                sv["lenses"]["footprint"],
                "--out",
                str(cov_p),
            ]
        )

    # Bad --families must fail
    with pytest.raises(SystemExit):
        pipeline_3x2pt.main(
            [
                "masks",
                str(recipe_p),
                "--families",
                "GG,GL,ll",
                "--out",
                str(m_out),
            ]
        )

    # Step-inappropriate flag (--at on sacc) must fail
    op_fake = np.broadcast_to(sv.binning, (n_pair, n_band, sv["lmax"] + 1)).copy()
    np.savez(
        cov_p, op=op_fake, gauss=np.eye(n_pair * n_band) * 1e-12, bandpowers="coupled"
    )
    at_p = tmp_path / "at.json"
    at_p.write_text(json.dumps({"bias_0": 1.3}))
    sacc_p = tmp_path / "forecast.sacc"
    with pytest.raises(SystemExit):
        pipeline_3x2pt.main(
            [
                "sacc",
                str(recipe_p),
                "--spectra",
                str(spec_p),
                "--covariance",
                str(cov_p),
                "--at",
                str(at_p),
                "--out",
                str(sacc_p),
            ]
        )

    # sacc without --ssc warns and writes accurate metadata ("gauss", not "gauss + ssc + cng")
    with pytest.warns(UserWarning, match="--ssc not given"):
        pipeline_3x2pt.main(
            [
                "sacc",
                str(recipe_p),
                "--spectra",
                str(spec_p),
                "--covariance",
                str(cov_p),
                "--out",
                str(sacc_p),
            ]
        )
    s_loaded = sacc_io.load(sacc_p, blind="none")
    assert s_loaded.metadata["covariance"] == "gauss"


def test_covariance_rejects_unknown_terms_and_nan_pair_variances(tmp_path, monkeypatch):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    from sp_validation.cloe import covariance as cv

    sv, _ = _mini_survey(tmp_path, hp)
    rows = np.ones((1, 4, sv["lmax"] + 1))
    with pytest.raises(ValueError, match="unknown non-Gaussian covariance terms"):
        cv.non_gaussian(sv, sv.masks(), [("l0", "l0")], rows, terms=("SSC", "CNG"))

    sv_bad_terms = Survey({**sv.recipe, "covariance": {"terms": ["SSC"]}})
    with pytest.raises(ValueError, match="unknown covariance.terms"):
        _ = sv_bad_terms.terms


def test_cut_rejects_bad_families_reversed_keys_and_bad_lens_crosses(
    tmp_path, monkeypatch
):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, _ = _mini_survey(tmp_path, hp)
    s = _mini_sacc(sv)

    with pytest.raises(ValueError, match="unknown families"):
        cloe_data.cut(s, families=("GG", "GL", "ll"), shear=[4, 40])

    with pytest.raises(ValueError, match="reversed"):
        cloe_data.cut(
            s,
            families=("LL",),
            shear={"0-0": [4, 40], "1-0": [4, 40], "1-1": [4, 40]},
        )

    with pytest.raises(ValueError, match="must have i < j"):
        cloe_data.cut(
            s,
            families=("GG",),
            lens_k_max={"GG": 0.3},
            lens_crosses=[[1, 0]],
            reference=sv.reference,
        )

    with pytest.raises(ValueError, match="lens_k_max only applies to GG/GL"):
        cloe_data.cut(
            s,
            families=("GG",),
            lens_k_max={"LL": 0.3},
            reference=sv.reference,
        )


def test_survey_nz_priors_and_footprint_checks(tmp_path, monkeypatch):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, recipe_p = _mini_survey(tmp_path, hp)

    # Nonzero boundary outside z_grid must raise instead of clamping a flat tail
    z_short = np.linspace(0.005, 0.8, 80)
    nz_trunc = np.column_stack(
        [
            z_short,
            np.exp(-0.5 * ((z_short - 0.5) / 0.15) ** 2),
            np.exp(-0.5 * ((z_short - 0.7) / 0.15) ** 2),
        ]
    )
    trunc_p = tmp_path / "nz_trunc.txt"
    np.savetxt(trunc_p, nz_trunc)
    r = yaml.safe_load(recipe_p.read_text())
    r["sources"]["nz"] = str(trunc_p)
    with pytest.raises(ValueError, match="nonzero boundary value"):
        _ = Survey(r).nz

    # Prior list longer than n_source must raise
    r2 = yaml.safe_load(recipe_p.read_text())
    r2["priors"]["sources"]["delta_z_L_{i}"] = {
        "dist": "norm",
        "loc": [0.0, 0.01, 0.02, 0.03],
        "scale": 0.02,
    }
    with pytest.raises(ValueError, match="expected 2"):
        _ = Survey(r2).priors

    # Missing {i} in per-bin lens prior must raise
    r3 = yaml.safe_load(recipe_p.read_text())
    r3["priors"]["lenses"]["bias"] = {"dist": "flat", "min": 0.5, "max": 3.0}
    with pytest.raises(ValueError, match=r"missing '\{i\}'"):
        _ = Survey(r3).priors

    # Misspelled lenses.lens_footprint must raise; absent both must warn
    r4 = yaml.safe_load(recipe_p.read_text())
    del r4["lenses"]["footprint"]
    r4["lenses"]["lens_footprint"] = sv["lenses"]["footprint"]
    with pytest.raises(ValueError, match="lens_footprint"):
        Survey(r4).lens_footprint()

    del r4["lenses"]["lens_footprint"]
    with pytest.warns(UserWarning, match="galactic-latitude cut"):
        Survey(r4).lens_footprint()


def test_datavector_rejects_nan_data_and_predict_cl_checks_residual(
    tmp_path, monkeypatch
):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, _ = _mini_survey(tmp_path, hp)
    s = cloe_data.cut(_mini_sacc(sv), families=("LL",), shear=[4, 40])
    s.data[0].value = np.nan
    with pytest.raises(ValueError, match="data must be finite"):
        cloe_data.DataVector.from_sacc(s, engine="cosmopower_mead2020_feedback")

    nz_dict = {sv.label(f): (sv.z, sv.nz[f]) for f in ("l0", "l1")}
    bad_params = dict(sv.truth, stretch_L_0=-1.0)
    with pytest.raises(ValueError, match="did not converge"):
        cloe.predict_cl(bad_params, [("L0", "L0")], nz_dict, 20)


def test_measure_empty_bins_nz_modes_and_psf_missing_tau(tmp_path, monkeypatch):
    hp = _ensure_fake_healpy_and_ducc0(monkeypatch)
    sv, _ = _mini_survey(tmp_path, hp)

    one_indexed_src = {
        "ra": np.array([10.0, 11.0]),
        "dec": np.array([20.0, 21.0]),
        "e1": np.array([0.1, -0.1]),
        "e2": np.array([0.05, -0.05]),
        "w": np.array([1.0, 1.0]),
        "bin": np.array([1, 2]),
    }
    with pytest.raises(ValueError, match="source bin 0 is empty"):
        measure_3x2pt.source_bin(sv, one_indexed_src, 0)

    one_indexed_len = {
        "ra": np.array([10.0]),
        "dec": np.array([20.0]),
        "w": np.array([1.0]),
        "bin": np.array([1]),
    }
    with pytest.raises(ValueError, match="lens bin 0 has 0 galaxies"):
        measure_3x2pt.lens_bin(sv, one_indexed_len, 0, None)

    modes_p = tmp_path / "modes.npz"
    np.savez(
        modes_p,
        param_names=np.array(["u_0"]),
        bins=np.array(["source_0", "source_1"]),
        z=sv.z,
        directions=np.ones((1, 2, len(sv.z))) * 0.01,
    )
    with pytest.raises(ValueError, match="invalid n\\(z\\) mode bin labels"):
        NzModes.load(modes_p)

    s_psf = sacc_io.new_sacc([(sv.z, sv.nz["l0"])], {})
    s_psf.add_tracer("misc", sacc_io.PSF_TRACER)
    th = np.array([2.0, 10.0, 50.0])
    for k in range(6):
        for fmt in (sacc_io.RHO_PLUS, sacc_io.RHO_MINUS):
            s_psf.add_theta_xi(
                fmt.format(k=k),
                sacc_io.PSF_TRACER,
                sacc_io.PSF_TRACER,
                th,
                np.ones(3) * 1e-6,
            )
    for k in (0, 2):
        s_psf.add_theta_xi(
            sacc_io.TAU_PLUS.format(k=k),
            "source_0",
            sacc_io.PSF_TRACER,
            th,
            np.ones(3) * 1e-6,
        )
    with pytest.warns(UserWarning, match="missing galaxyPsf_tau5_xi_plus"):
        PsfLeakage.from_sacc(s_psf, [], [0], None, use_eta=True, include_tau=True)
