"""Tests for blind-safe theory tau-covariance wiring (shear_psf_leakage#60 lockstep)."""

from types import SimpleNamespace
from unittest.mock import patch

import healpy as hp
import numpy as np
import pytest
from astropy.table import Table
from shear_psf_leakage.rho_tau_cov import CovTauTh

from sp_validation import rho_tau, sacc_io
from sp_validation.cosmo_val import psf_systematics as psf


def _write_synthetic_catalogues(tmp_path, n_gal=120, n_star=120, seed=0):
    rng = np.random.default_rng(seed)
    gal_path = tmp_path / "gal.fits"
    psf_path = tmp_path / "psf.fits"
    nz_path = tmp_path / "nz.txt"

    Table(
        {
            "RA": rng.uniform(10.0, 12.0, n_gal),
            "Dec": rng.uniform(10.0, 12.0, n_gal),
            "e1": rng.normal(0.0, 0.25, n_gal),
            "e2": rng.normal(0.0, 0.25, n_gal),
            "w": np.ones(n_gal),
        }
    ).write(gal_path)

    Table(
        {
            "RA": rng.uniform(10.0, 12.0, n_star),
            "DEC": rng.uniform(10.0, 12.0, n_star),
            "HSM_G1_PSF": rng.normal(0.0, 0.02, n_star),
            "HSM_G2_PSF": rng.normal(0.0, 0.02, n_star),
            "HSM_G1_STAR": rng.normal(0.0, 0.02, n_star),
            "HSM_G2_STAR": rng.normal(0.0, 0.02, n_star),
            "HSM_T_PSF": rng.uniform(0.35, 0.45, n_star),
            "HSM_T_STAR": rng.uniform(0.35, 0.45, n_star),
        }
    ).write(psf_path)

    z = np.linspace(0.05, 2.0, 80)
    nz1 = z**2 * np.exp(-((z / 0.4) ** 1.5))
    nz2 = z**2 * np.exp(-((z / 0.7) ** 1.5))
    np.savetxt(nz_path, np.column_stack([z, nz1, nz2]))

    config = {
        "v": {
            "cov_th": {"A": 4.0},
            "shear": {
                "path": str(gal_path),
                "ra_col": "RA",
                "dec_col": "Dec",
                "e1_col": "e1",
                "e2_col": "e2",
                "w_col": "w",
                "redshift_path": str(nz_path),
            },
            "psf": {
                "path": str(psf_path),
                "ra_col": "RA",
                "dec_col": "DEC",
                "e1_PSF_col": "HSM_G1_PSF",
                "e2_PSF_col": "HSM_G2_PSF",
                "e1_star_col": "HSM_G1_STAR",
                "e2_star_col": "HSM_G2_STAR",
                "PSF_size": "HSM_T_PSF",
                "star_size": "HSM_T_STAR",
            },
            "patch_number": 1,
        }
    }
    return config, z, nz1 + nz2


def test_fiducial_xi_pm_returns_finite_grid():
    z = np.linspace(0.05, 2.0, 80)
    nz = z**2 * np.exp(-((z / 0.5) ** 1.5))
    (th_p, xip), (th_m, xim) = rho_tau.fiducial_xi_pm(z, nz)
    np.testing.assert_array_equal(th_p, th_m)
    assert th_p[0] == pytest.approx(0.01)
    assert th_p[-1] == pytest.approx(1000.0)
    assert np.all(np.isfinite(xip))
    assert np.all(np.isfinite(xim))
    assert xip[0] > 0.0
    assert xip[0] > xip[-1]


def test_resolve_tau_cov_footprint_priority(tmp_path):
    full_mask = tmp_path / "full.fits"
    tomo_mask = tmp_path / "tomo.fits"
    full_mask.write_bytes(b"")
    tomo_mask.write_bytes(b"")

    info = {
        "mask": str(full_mask),
        "cov_th": {
            "A": 5000.0,
            "tomo": {"mask": str(tomo_mask), "A": 4500.0},
        },
    }
    assert rho_tau._resolve_tau_cov_footprint(info, tomography=True) == (
        str(tomo_mask),
        None,
    )
    assert rho_tau._resolve_tau_cov_footprint(info, tomography=False) == (
        str(full_mask),
        None,
    )

    # Relative paths resolve against info["subdir"], matching catalog_characterization
    rel_info = {
        "subdir": str(tmp_path),
        "mask": "full.fits",
        "cov_th": {"tomo": {"mask": "tomo.fits"}},
    }
    assert rho_tau._resolve_tau_cov_footprint(rel_info, tomography=True) == (
        str(tomo_mask),
        None,
    )
    assert rho_tau._resolve_tau_cov_footprint(rel_info, tomography=False) == (
        str(full_mask),
        None,
    )

    # Missing tomo mask falls back to tomo area before non-tomographic mask
    info["cov_th"]["tomo"]["mask"] = str(tmp_path / "missing.fits")
    assert rho_tau._resolve_tau_cov_footprint(info, tomography=True) == (None, 4500.0)

    # Missing whole-survey mask falls back to cov_th.A
    info["mask"] = str(tmp_path / "missing_full.fits")
    assert rho_tau._resolve_tau_cov_footprint(info, tomography=False) == (None, 5000.0)
    assert rho_tau._resolve_tau_cov_footprint({}, tomography=False) == (None, None)


def test_get_theory_cov_validation_errors(tmp_path):
    config, _, _ = _write_synthetic_catalogues(tmp_path)
    del config["v"]["shear"]["redshift_path"]
    tc_cfg = {"nbins": 4, "min_sep": 1.0, "max_sep": 60.0, "sep_units": "arcmin"}

    with pytest.raises(ValueError, match="requires fiducial xi_plus/xi_minus"):
        rho_tau.get_theory_cov(config, "v", tc_cfg, tmp_path, "missing_nz")

    with pytest.raises(ValueError, match="both xi_plus and xi_minus"):
        rho_tau.get_theory_cov(
            config,
            "v",
            tc_cfg,
            tmp_path,
            "half_xi",
            xi_plus=lambda x: np.zeros_like(x, dtype=float),
        )


def test_get_theory_cov_passes_fiducial_xi_and_footprint(tmp_path):
    config, _, _ = _write_synthetic_catalogues(tmp_path)
    mask_path = tmp_path / "footprint.fits"
    m = np.zeros(hp.nside2npix(16), dtype=np.float64)
    m[:4] = 1.0
    hp.write_map(str(mask_path), m, overwrite=True)
    config["v"]["mask"] = str(mask_path)

    tc_cfg = {"nbins": 4, "min_sep": 1.0, "max_sep": 60.0, "sep_units": "arcmin"}
    seen_gal_gal = []
    orig_build = CovTauTh.build_interpolator

    def spy_build(self, cat_1, cat_2, type):
        if cat_1 is self.gal and cat_2 is self.gal:
            seen_gal_gal.append(type)
        return orig_build(self, cat_1, cat_2, type)

    with patch.object(CovTauTh, "build_interpolator", spy_build):
        rho_tau.get_theory_cov(
            config,
            "v",
            tc_cfg,
            tmp_path,
            "blind_safe",
            nbin_ang=17,
            nbin_rad=25,
        )

    out_path = tmp_path / "cov_tau_blind_safe_th.npy"
    assert out_path.exists()
    cov = np.load(out_path)
    assert cov.shape == (12, 12)
    assert np.all(np.isfinite(cov))
    # Under shear_psf_leakage#60 (which supports use_data_xi_pm), galaxy-galaxy
    # TreeCorr must never run when fiducial theory xi_pm is supplied.
    if hasattr(CovTauTh, "get_area_from_mask"):
        assert seen_gal_gal == []
        np.testing.assert_allclose(cov, cov.T, rtol=1e-10, atol=1e-15)


def test_calculate_rho_tau_stats_forwards_per_bin_nz_and_footprint(
    tmp_path, monkeypatch
):
    tomo_mask = tmp_path / "tomo_mask.fits"
    tomo_mask.write_bytes(b"")
    theta = np.array([1.0, 2.0])
    rho = {
        "theta": theta,
        **{
            f"{prefix}_{k}_{s}": theta
            for k in (0, 1, 2, 3, 4, 5)
            for s in ("p", "m")
            for prefix in ("rho", "varrho")
        },
    }
    tau = {
        "theta": theta,
        **{
            f"{prefix}_{k}_{s}": theta
            for k in (0, 2, 5)
            for s in ("p", "m")
            for prefix in ("tau", "vartau")
        },
    }
    received = []

    def fake_measure(*args, **kwargs):
        received.append(kwargs)
        return SimpleNamespace(rho_stats=rho), SimpleNamespace(tau_stats=tau)

    monkeypatch.setattr(psf, "get_rho_tau_w_cov", fake_measure)
    monkeypatch.setattr(psf, "open_entry", lambda entry: None)
    monkeypatch.setattr(sacc_io, "save", lambda *args, **kwargs: None)

    sentinel_cosmo = object()

    class CV(psf.PSFSystematicsMixin):
        cc = {
            "paths": {"output": str(tmp_path)},
            "v": {
                "shear": {},
                "cov_th": {"A": 5200.0, "tomo": {"mask": str(tomo_mask), "A": 4500.0}},
            },
        }
        versions = ["v"]
        treecorr_config = {}
        cov_estimate_method = "th"
        compute_cov_rho = False
        npatch = 1
        cosmo = sentinel_cosmo

        def _get_tomo_bins(self, v):
            return [2, 1], [(1, 1), (1, 2), (2, 2)]

        def _get_star_mask(self, v):
            return None

        def _calibrated_g(self, v, catalog, tomography):
            return None

        def _get_galaxy_mask(self, v, i):
            return None

        def basename(self, v, tomo_bin_a="all"):
            return f"bin_{tomo_bin_a}"

        def sacc_nz(self, v, tomography=False):
            if tomography:
                return {
                    0: (np.array([0.1, 0.5]), np.array([1.0, 0.0])),
                    1: (np.array([0.1, 0.5]), np.array([0.0, 1.0])),
                }
            return {0: (np.array([0.1, 0.5]), np.array([0.5, 0.5]))}

        def sacc_metadata(self, v):
            return {}

        def blind(self, v):
            return "none"

        def print_start(self, *args):
            pass

        print_done = print_cyan = print_magenta = print_start

    CV().calculate_rho_tau_stats(tomography=True)
    assert len(received) == 2
    assert received[0]["cosmo"] is sentinel_cosmo
    assert received[0]["footprint_mask"] == str(tomo_mask)
    assert received[0]["area"] is None
    np.testing.assert_array_equal(received[0]["nz"][1], [1.0, 0.0])
    np.testing.assert_array_equal(received[1]["nz"][1], [0.0, 1.0])

    received.clear()
    CV().calculate_rho_tau_stats(tomography=False)
    assert len(received) == 1
    assert received[0]["footprint_mask"] is None
    assert received[0]["area"] == 5200.0
    np.testing.assert_array_equal(received[0]["nz"][1], [0.5, 0.5])
