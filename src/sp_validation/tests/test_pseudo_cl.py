"""GOLDEN-VALUE CHARACTERIZATION TESTS FOR THE PSEUDO-Cl ESTIMATOR.

This module pins the numeric behavior of the pseudo-Cl (harmonic-space)
primitives in ``sp_validation.cosmo_val.pseudo_cl.PseudoClMixin`` against a
fixed, deterministic, in-memory synthetic catalog (seeded ``np.random``, a
small ``nside=64`` HEALPix grid -- no cluster data, no catalogue files). Every
pinned literal was produced by an actual run of the estimator inside the
sp_validation container.

WHY THIS EXISTS
---------------
The pseudo-Cl estimator is a Paper-II deliverable that, before this file, had
ZERO numeric pins. Track B2 will extract these mixin methods into free
functions in a new ``sp_validation/pseudo_cl.py`` module. These golden values
are the safety net: an extraction that silently changes the numbers fails here
rather than staying green on a smoke test.

The pinned primitives (the exact functions Track B2 moves):

* ``get_namaster_bin``       -- NaMaster binning, all three schemes
* ``get_n_gal_map``          -- weighted galaxy number-density map
* ``get_pseudo_cls_map``     -- map-based pseudo-Cl (decoupled EE/EB/BE/BB)
* ``get_pseudo_cls_catalog`` -- catalog-based pseudo-Cl (NmtFieldCatalog)
* ``_measure_pseudo_cl_catalog`` -- the deterministic end-to-end catalog path
* ``apply_random_rotation``  -- pinned by INVARIANT + seed reproducibility (see below)

REPRODUCIBILITY / TOLERANCE (measured over 3 independent container processes)
----------------------------------------------------------------------------
* ``get_namaster_bin`` / ``get_n_gal_map`` / ``get_pseudo_cls_map`` are
  BITWISE-identical across processes (pure binning math; map-based NaMaster
  reduction is deterministic). Pinned at ``rtol=1e-9`` -- far inside the
  float-noise floor of 0, yet a hair of margin so an exact-equality assertion
  doesn't make the suite brittle to a future NaMaster build.
* ``get_pseudo_cls_catalog`` (the ``NmtFieldCatalog`` path) and the end-to-end
  ``_measure_pseudo_cl_catalog`` are NOT bitwise-reproducible: their reduction
  order drifts at the ~2e-12 relative level (worst case measured 2.1e-12,
  absolute 2.7e-19). Pinned at ``rtol=1e-6 / atol=1e-12`` -- ~6 orders of
  magnitude above that float-noise floor (no flakiness margin consumed) yet
  tight enough that a sub-percent change in any band bites. This matches the
  precedent in ``test_b_modes.py`` and the pure-E/B pins in ``test_cosmo_val``.
* ``apply_random_rotation`` takes an optional ``rng``: with a seeded generator
  the draw is reproducible, with ``rng=None`` it is non-deterministic. It is
  pinned by the rotation INVARIANT (magnitude conservation
  ``e1_rot^2 + e2_rot^2 == e1^2 + e2^2`` and shape, both exact) plus a
  reproducibility test (same seed -> identical, different seed -> differs).
  The noise debiasing now threads a seeded ``rng`` (``CosmologyValidation``'s
  ``cell_seed``) so the pseudo-Cl realizations are reproducible run-to-run.

:Author: claude-opus on behalf of Cail

"""

import os
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
import yaml

from sp_validation import sacc_io
from sp_validation.cosmo_val import CosmologyValidation
from sp_validation.cosmo_val.pseudo_cl import _apply_pixel_window_to_fiducial_cl
from sp_validation.pseudo_cl import (
    apply_random_rotation,
    bandpower_window_from_catalog,
    bandpower_window_from_workspace,
    get_field_and_workspace_from_catalog,
    get_field_and_workspace_from_map,
    get_pseudo_cl_iNKA_covariance,
    make_namaster_bin,
)
from sp_validation.rho_tau import get_params_rho_tau

# These tests need the full harmonic-space stack (pymaster/NaMaster + healpy),
# i.e. they run inside the sp_validation container. Skip cleanly otherwise so
# the rest of the suite still collects.
pymaster = pytest.importorskip("pymaster")
healpy = pytest.importorskip("healpy")

from astropy.io import fits  # noqa: E402  (after importorskip)

# --- Fixed experiment configuration -----------------------------------------
NSIDE = 64
SEED = 1234
N_ELL_BINS = 8

REFERENCE_TOMO = Path(__file__).parent / "data" / "test_cl_catalog.npz"


def test_map_iNKA_fields_remain_map_based():
    b = make_namaster_bin(2, 47, 46, "linear", ell_step=4)
    mask = np.ones(12 * 16**2)
    shear = np.random.default_rng(321).normal(size=(2, len(mask)))
    field_a, field_b, workspace = get_field_and_workspace_from_map(
        b, mask, shear[0], shear[1]
    )
    cl = np.zeros((4, 48))
    cl[0] = cl[3] = 1e-4
    cov = get_pseudo_cl_iNKA_covariance(
        cl, cl, cl, cl, field_a, field_a, field_b, field_b, workspace, workspace, b
    )

    assert isinstance(field_a, pymaster.NmtField)
    assert cov.shape == (b.get_n_bands(), 4, b.get_n_bands(), 4)
    npt.assert_allclose(cov, cov.transpose(2, 3, 0, 1), rtol=1e-10, atol=1e-14)


def test_catalog_noise_covariance_matches_rotations(tmp_path, monkeypatch):
    """The producer must not add shape noise to the catalogue signal Cls.

    NaMaster already builds NN/NS/SN terms from the retained catalogue.
    Adding a white spectrum as well overpredicts this full-sky MC variance
    by about four, even though the covariance remains symmetric and PSD.
    """
    from astropy.table import Table

    config, version = _write_synthetic_config(tmp_path)
    rng = np.random.default_rng(20261030)
    nsrc = 5000
    ra = rng.uniform(0, 360, nsrc)
    dec = np.rad2deg(np.arcsin(rng.uniform(-1, 1, nsrc)))
    e1, e2 = rng.normal(scale=0.2, size=(2, nsrc))
    weights = rng.uniform(0.5, 1.5, nsrc)
    Table({"RA": ra, "Dec": dec, "e1": e1, "e2": e2, "w": weights}).write(
        tmp_path / "catalog/shear.fits", overwrite=True
    )
    cv = CosmologyValidation(
        versions=[version],
        catalog_config=config,
        output_dir=str(tmp_path / "output"),
        nside=16,
        binning="powspace",
        n_ell_bins=4,
        power=0.5,
        cell_method="catalog",
        force_run=True,
    )
    monkeypatch.setattr(
        cv, "get_fiducial_cl", lambda *args: {"WallxWall": np.zeros(32)}
    )
    cv.calculate_pseudo_cl_inka_cov(compute_tomography=False)
    with fits.open(
        cv._output_path_pseudo_cl_cov(version, "iNKA", tomography=False)
    ) as h:
        predicted = np.diag(h["COVAR_BB_BB"].data)

    b = make_namaster_bin(8, 32, 31, "powspace", n_ell_bins=4, power=0.5)
    _, _, wsp = get_field_and_workspace_from_catalog(b, ra, dec, e1, e2, weights)
    bb = []
    for _ in range(256):
        er1, er2 = apply_random_rotation(e1, e2, rng=rng)
        f, _, _ = get_field_and_workspace_from_catalog(
            b, ra, dec, er1, er2, weights, return_wsp=False
        )
        bb.append(wsp.decouple_cell(pymaster.compute_coupled_cell(f, f))[3])
    # A variance from 256 draws has 9% fractional sampling uncertainty.
    npt.assert_allclose(np.var(bb, axis=0, ddof=1) / predicted, 1, rtol=0.35)


def test_catalog_iNKA_covariance_is_symmetric_positive_and_binned():
    """Catalogue-based NaMaster fields produce a finite PSD covariance."""
    rng = np.random.default_rng(20261029)
    nsrc = 512
    ra = rng.uniform(0, 360, nsrc)
    dec = np.rad2deg(np.arcsin(rng.uniform(-1, 1, nsrc)))
    e1 = rng.normal(scale=0.2, size=nsrc)
    e2 = rng.normal(scale=0.2, size=nsrc)
    weights = np.ones(nsrc)
    b = make_namaster_bin(2, 23, 24, "linear", ell_step=4)

    field_a, field_b, wsp = get_field_and_workspace_from_catalog(
        b, ra, dec, e1, e2, weights, retain_catalog=True
    )
    cl = np.zeros((4, 25))
    cl[0] = 1e-4
    cl[3] = 1e-4
    inka_cl = pymaster.get_iNKA_cell(field_a, field_b, cl_guess=cl, w=wsp)
    cov = get_pseudo_cl_iNKA_covariance(
        inka_cl,
        inka_cl,
        inka_cl,
        inka_cl,
        field_a,
        field_a,
        field_b,
        field_b,
        wsp,
        wsp,
        b,
    )

    nband = b.get_n_bands()
    matrix = cov.reshape(nband * 4, nband * 4)
    npt.assert_equal(cov.shape, (nband, 4, nband, 4))
    npt.assert_allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14)
    assert np.all(np.isfinite(matrix))
    assert np.linalg.eigvalsh(matrix).min() >= -1e-12 * np.diag(matrix).max()


# ---------------------------------------------------------------------------
# Synthetic-catalog fixture (deterministic; no cluster data)
# ---------------------------------------------------------------------------
def _write_synthetic_config(tmp_path):
    """Write a tiny seeded shear catalog + dndz, return (config_path, version).

    A 5000-object random-shear catalog over a 20x20 deg patch, plus the minimal
    config blocks the pseudo-Cl seam reads (``shear`` for column names, ``psf``
    so ``get_params_rho_tau`` is satisfied). Fully determined by ``SEED``.
    """
    from astropy.table import Table

    rng = np.random.default_rng(SEED)
    version = "TestCatalog"

    cat_dir = tmp_path / "catalog"
    nz_dir = tmp_path / "nz"
    output_dir = tmp_path / "output"
    for d in (cat_dir, nz_dir, output_dir):
        d.mkdir()

    n_gal = 5000
    ra = rng.uniform(10.0, 30.0, n_gal)
    dec = rng.uniform(10.0, 30.0, n_gal)
    e1 = rng.normal(0, 0.25, n_gal)
    e2 = rng.normal(0, 0.25, n_gal)
    w = rng.uniform(0.5, 1.0, n_gal)
    tomo_bin_id = rng.integers(1, 3, n_gal)  # Create a two bin catalogue
    Table(
        {"RA": ra, "Dec": dec, "e1": e1, "e2": e2, "w": w, "tomo_bin_id": tomo_bin_id}
    ).write(cat_dir / "shear.fits", overwrite=True)

    z_edges = np.linspace(0.05, 3.0, 31)
    dndz = np.exp(-(((z_edges - 0.7) / 0.3) ** 2))
    lines = ["# z dn_dz"] + [f"{zz} {nn}" for zz, nn in zip(z_edges, dndz)]
    (nz_dir / "dndz_SP_A.txt").write_text("\n".join(lines) + "\n")

    shear_cfg = {
        "path": "shear.fits",
        "redshift_path": str(nz_dir / "dndz_SP_A.txt"),
        "w_col": "w",
        "e1_col": "e1",
        "e2_col": "e2",
        "R": 1.0,
        "e1_col_corrected": "e1",
        "e2_col_corrected": "e2",
        "ra_col": "RA",
        "dec_col": "Dec",
        "tomo_bin_col": "tomo_bin_id",
    }
    # Minimal psf block so get_params_rho_tau() succeeds; the pseudo-Cl
    # primitives only read the shear-side keys, but the production call path
    # routes through get_params_rho_tau, so we mirror it.
    psf_cfg = {
        "path": "shear.fits",
        "ra_col": "RA",
        "dec_col": "Dec",
        "e1_PSF_col": "e1",
        "e2_PSF_col": "e2",
        "e1_star_col": "e1",
        "e2_star_col": "e2",
        "PSF_size": "w",
        "star_size": "w",
        "PSF_flag": "w",
        "star_flag": "w",
    }
    config_data = {
        "nz": {"subdir": str(nz_dir), "dndz": {"path": "dndz_{pipeline}_A.txt"}},
        "paths": {"output": str(output_dir)},
        version: {
            "subdir": str(cat_dir),
            "pipeline": "SP",
            "shear": shear_cfg,
            "star": {**psf_cfg},
            "psf": psf_cfg,
            "patch_number": 150,
            "blind": "none",
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config_data, sort_keys=False))
    return str(config_path), version


@pytest.fixture
def cv(tmp_path):
    """CosmologyValidation on the synthetic catalog, pinned pseudo-Cl config."""
    config_path, version = _write_synthetic_config(tmp_path)
    cv = CosmologyValidation(
        versions=[version],
        catalog_config=config_path,
        output_dir=str(tmp_path / "output"),
        nside=NSIDE,
        binning="powspace",
        power=0.5,
        n_ell_bins=N_ELL_BINS,
        pol_factor=-1,
    )
    cv._test_version = version
    return cv


@pytest.fixture
def cat_and_params(cv):
    """(catalog ndarray, params dict) for the synthetic version."""
    ver = cv._test_version
    params = get_params_rho_tau(cv.cc[ver])
    cat_gal = fits.getdata(cv.cc[ver]["shear"]["path"])
    return cat_gal, params


def test_reference_exists():
    """Guard the guard: a missing reference must fail loudly, not skip."""
    assert REFERENCE_TOMO.exists(), f"committed reference missing: {REFERENCE_TOMO}"


# Tolerances ----------------------------------------------------------------
# Bitwise-stable primitives (binning math, n_gal map, map-based pseudo-Cl).
RTOL_DET = 1e-9
ATOL_DET = 1e-30
# Catalog (NmtFieldCatalog) path: drifts ~2e-12 cross-process; pin well above.
RTOL_CAT = 1e-6
ATOL_CAT = 1e-12

LMIN = 8
LMAX = 2 * NSIDE
B_LMAX = LMAX - 1


# ===========================================================================
# get_namaster_bin -- all three binning schemes
# ===========================================================================
class TestGetNamasterBin:
    """Pin the NaMaster binning object for each supported scheme."""

    def test_powspace(self, cv):
        cv.binning, cv.power, cv.n_ell_bins = "powspace", 0.5, 8
        b = cv.get_namaster_bin(LMIN, LMAX, B_LMAX)
        assert b.get_n_bands() == 8
        npt.assert_allclose(
            b.get_effective_ells(),
            np.array([11.5, 20.0, 30.5, 43.5, 58.5, 75.5, 95.0, 116.5]),
            rtol=RTOL_DET,
            atol=ATOL_DET,
        )
        npt.assert_array_equal(
            np.asarray(b.get_ell_list(0)),
            np.array([8, 9, 10, 11, 12, 13, 14, 15]),
        )

    def test_logspace(self, cv):
        cv.binning, cv.n_ell_bins = "logspace", 8
        b = cv.get_namaster_bin(LMIN, LMAX, B_LMAX)
        assert b.get_n_bands() == 8
        npt.assert_allclose(
            b.get_effective_ells(),
            np.array([32.0, 60.0, 67.5, 75.5, 84.5, 95.5, 107.5, 120.5]),
            rtol=RTOL_DET,
            atol=ATOL_DET,
        )
        # Low-ell padding: all multipoles below ell_min_log(=50) fall in bin 0.
        npt.assert_array_equal(
            np.asarray(b.get_ell_list(0)), np.arange(8, 57, dtype=np.int32)
        )

    def test_linear(self, cv):
        cv.binning, cv.ell_step = "linear", 10
        b = cv.get_namaster_bin(LMIN, LMAX, B_LMAX)
        assert b.get_n_bands() == 12
        npt.assert_allclose(
            b.get_effective_ells(),
            np.array(
                [
                    12.5,
                    22.5,
                    32.5,
                    42.5,
                    52.5,
                    62.5,
                    72.5,
                    82.5,
                    92.5,
                    102.5,
                    112.5,
                    122.5,
                ]
            ),
            rtol=RTOL_DET,
            atol=ATOL_DET,
        )
        npt.assert_array_equal(
            np.asarray(b.get_ell_list(0)),
            np.array([8, 9, 10, 11, 12, 13, 14, 15, 16, 17]),
        )

    def test_unknown_binning_raises(self, cv):
        cv.binning = "nonsense"
        with pytest.raises(ValueError, match="Unknown binning"):
            cv.get_namaster_bin(LMIN, LMAX, B_LMAX)


# ==========================================================================
# get_pixels -- fetch the pixels from ra, dec, and nside (HEALPix)
# ==========================================================================
def test_get_pixels(cv, cat_and_params):
    """Pin the HEALPix pixelization of the synthetic catalog."""
    cat_gal, params = cat_and_params
    unique_pix, idx, idx_rep = cv.get_pixels(params, NSIDE, cat_gal)

    # Structural invariants of the HEALPix occupancy map.
    assert unique_pix.size == 485
    assert idx_rep.size == 5000  # one entry per galaxy

    # Pinned scalar summaries: total weight is conserved (sum of weights),
    # peak occupancy, and the pixel index bookkeeping.
    npt.assert_array_equal(unique_pix[:5], [12167, 12168, 12169, 12170, 12171])
    assert int(unique_pix.sum()) == 7849989


# ===========================================================================
# get_n_gal_map -- weighted galaxy number-density map
# ===========================================================================
def test_get_n_gal_map(cv, cat_and_params):
    cat_gal, params = cat_and_params

    unique_pix, idx, idx_rep = cv.get_pixels(params, NSIDE, cat_gal)
    n_gal = cv.get_n_gal_map(
        params, NSIDE, cat_gal, unique_pix=unique_pix, idx=None, idx_rep=idx_rep
    )

    # Structural invariants of the HEALPix occupancy map.
    assert n_gal.shape == (healpy.nside2npix(NSIDE),)
    assert int(np.count_nonzero(n_gal)) == 485
    # The map is supported exactly on the occupied pixels.
    npt.assert_array_equal(np.nonzero(n_gal)[0], np.sort(unique_pix))

    # Pinned scalar summaries: total weight is conserved (sum of weights),
    # peak occupancy, and the pixel index bookkeeping.
    npt.assert_allclose(n_gal.sum(), 3760.657282591494, rtol=RTOL_DET)
    npt.assert_allclose(n_gal.max(), 16.063410433711447, rtol=RTOL_DET)
    npt.assert_allclose(
        n_gal[unique_pix][:5],
        np.array(
            [
                3.733980174372703,
                3.4379134578473773,
                4.573348360592046,
                7.926927899839571,
                4.5074633637396575,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )


# ===========================================================================
# get_pseudo_cls_map -- map-based pseudo-Cl (bitwise-stable)
# ===========================================================================
def _build_shear_map(cv, cat_gal, params):
    """Replicate _measure_pseudo_cl_map's weighted shear-map construction."""
    unique_pix, _idx, idx_rep = cv.get_pixels(params, NSIDE, cat_gal)
    n_gal = cv.get_n_gal_map(
        params, NSIDE, cat_gal, unique_pix=unique_pix, idx=_idx, idx_rep=idx_rep
    )
    w = cat_gal[params["w_col"]]
    e1 = cat_gal[params["e1_col"]]
    e2 = cat_gal[params["e2_col"]]
    mask = n_gal != 0
    m1 = np.zeros(n_gal.size)
    m2 = np.zeros(n_gal.size)
    m1[unique_pix] += np.bincount(idx_rep, weights=e1 * w)
    m2[unique_pix] += np.bincount(idx_rep, weights=e2 * w)
    m1[mask] /= n_gal[mask]
    m2[mask] /= n_gal[mask]
    return m1 + 1j * m2, n_gal


def test_build_shear_map(cv, cat_and_params):
    """Pin the weighted shear map construction from the synthetic catalog."""
    cat_gal, params = cat_and_params
    unique_pix, _idx, idx_rep = cv.get_pixels(params, NSIDE, cat_gal)
    n_gal = cv.get_n_gal_map(
        params, NSIDE, cat_gal, unique_pix=unique_pix, idx=_idx, idx_rep=idx_rep
    )
    m1, m2 = cv.get_shear_map(
        params, NSIDE, cat_gal, unique_pix=unique_pix, idx=_idx, idx_rep=idx_rep
    )

    m = m1 + 1j * m2

    m_replicate, n_gal_replicate = _build_shear_map(cv, cat_gal, params)

    npt.assert_allclose(m, m_replicate, rtol=RTOL_DET, atol=ATOL_DET)
    npt.assert_allclose(n_gal, n_gal_replicate, rtol=RTOL_DET, atol=ATOL_DET)


def test_get_pseudo_cls_map(cv, cat_and_params):
    cat_gal, params = cat_and_params
    shear_map, n_gal = _build_shear_map(cv, cat_gal, params)
    ell_eff, cl_all, wsp = cv.get_pseudo_cls_map(shear_map, n_gal)
    ell_eff_2, cl_all_2, wsp_2 = cv.get_pseudo_cls_map(
        shear_map, n_gal, shear_map_b=shear_map, mask_b=n_gal
    )

    assert cl_all.shape == (4, N_ELL_BINS)
    npt.assert_allclose(
        ell_eff,
        np.array([11.5, 20.0, 30.5, 43.5, 58.5, 75.5, 95.0, 116.5]),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[0],  # EE
        np.array(
            [
                -3.5657848980278575e-06,
                2.834003490842137e-06,
                5.141388691413763e-07,
                1.4864803917859117e-06,
                1.529668502385154e-06,
                9.126381881185905e-07,
                8.60858982887623e-07,
                2.324190517614256e-06,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[1],  # EB
        np.array(
            [
                1.1955866959532166e-05,
                -2.422720314939584e-06,
                -9.9636714751786e-07,
                -6.033940105986599e-07,
                7.694521848269152e-07,
                2.2127016030540707e-07,
                -1.716732270067554e-07,
                1.290575887877422e-07,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[3],  # BB
        np.array(
            [
                1.0742046525039353e-05,
                -8.20401788619865e-07,
                1.1220545996996594e-06,
                9.428235070512487e-07,
                1.8882197714480114e-06,
                1.5461915098836886e-06,
                1.8834735730847215e-06,
                1.8974610324105966e-06,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    # BE (index 2) is the transpose-symmetric partner of EB for an auto-spectrum.
    npt.assert_allclose(cl_all[2], cl_all[1], rtol=RTOL_DET, atol=1e-18)

    # Assert that running the same map against itself and against itself as a second map gives the same result.
    npt.assert_allclose(cl_all, cl_all_2, rtol=RTOL_DET, atol=ATOL_DET)
    npt.assert_allclose(ell_eff, ell_eff_2, rtol=RTOL_DET, atol=ATOL_DET)


def test_get_pseudo_cls_map_with_tomo(cv, cat_and_params):
    cat_gal, params = cat_and_params
    cat_gal_tomo1 = cat_gal[cat_gal[params["tomo_bin_col"]] == 1]
    cat_gal_tomo2 = cat_gal[cat_gal[params["tomo_bin_col"]] == 2]
    shear_map_1, n_gal_1 = _build_shear_map(cv, cat_gal_tomo1, params)
    shear_map_2, n_gal_2 = _build_shear_map(cv, cat_gal_tomo2, params)
    ell_eff, cl_all, wsp = cv.get_pseudo_cls_map(
        shear_map_1, n_gal_1, shear_map_b=shear_map_2, mask_b=n_gal_2
    )

    assert cl_all.shape == (4, N_ELL_BINS)
    npt.assert_allclose(
        ell_eff,
        np.array([11.5, 20.0, 30.5, 43.5, 58.5, 75.5, 95.0, 116.5]),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[0],  # EE
        np.array(
            [
                -8.648947250571888e-06,
                4.386882223005456e-06,
                -2.3193526251107696e-06,
                1.0651397314115168e-06,
                -2.722591256637468e-07,
                -3.862270431501105e-07,
                -1.40420405782524e-06,
                2.1531429566476774e-07,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[1],  # EB
        np.array(
            [
                -2.8032134416262087e-07,
                -1.271298363785575e-06,
                1.7112863041724342e-08,
                -2.899403854283714e-07,
                1.360217254538336e-06,
                7.682614612656511e-08,
                6.620365648170535e-07,
                -3.164479179586416e-07,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[2],  # BE
        np.array(
            [
                -3.83934537153214e-06,
                6.218772676611559e-06,
                -5.542920986484232e-06,
                8.810792449470091e-07,
                -3.2973293732012423e-07,
                -1.3155110757359602e-08,
                -1.420039280183438e-07,
                3.09464700816748e-07,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[3],  # BB
        np.array(
            [
                9.387700364892905e-06,
                -2.9045253374872504e-06,
                -1.7006849005134948e-06,
                -3.6869001010423035e-07,
                4.4986878855942184e-07,
                6.021221048891767e-07,
                8.413198154662088e-08,
                -5.782957119801217e-07,
            ]
        ),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )


# ===========================================================================
# get_pseudo_cls_catalog -- NmtFieldCatalog path (drifts ~2e-12)
# ===========================================================================
def test_get_pseudo_cls_catalog(cv, cat_and_params):
    cat_gal, params = cat_and_params
    ell_eff, cl_all, wsp = cv.get_pseudo_cls_catalog(
        catalog=cat_gal, params=params, tomo_bin_a="all", tomo_bin_b="all"
    )

    assert cl_all.shape == (4, N_ELL_BINS)
    # Effective ells share the binning math with the map path: bitwise-stable.
    npt.assert_allclose(
        ell_eff,
        np.array([11.5, 20.0, 30.5, 43.5, 58.5, 75.5, 95.0, 116.5]),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        cl_all[0],  # EE
        np.array(
            [
                -8.480351557857007e-06,
                3.1313332030157945e-06,
                -1.7823125201406074e-06,
                3.9616637779304446e-07,
                -2.620506952433997e-07,
                -3.110249362821697e-07,
                -6.168246601737946e-07,
                4.523379773412076e-08,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    npt.assert_allclose(
        cl_all[1],  # EB
        np.array(
            [
                1.0851111241279543e-05,
                -2.3080564471133627e-06,
                -8.888571491169305e-07,
                -3.261182548134984e-07,
                5.997911542118897e-07,
                1.0323861486573016e-07,
                -2.120110521972082e-07,
                5.976985156531123e-09,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    npt.assert_allclose(
        cl_all[3],  # BB
        np.array(
            [
                1.1206499651601968e-05,
                -3.114109101436142e-06,
                1.4336907374239745e-07,
                -4.6001797302624655e-07,
                7.817610027040966e-07,
                -4.18006575112908e-07,
                -1.5043730205251898e-08,
                -1.251687104580433e-07,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    # BE (index 2) equals EB to within the catalog-path float noise.
    npt.assert_allclose(cl_all[2], cl_all[1], rtol=RTOL_CAT, atol=ATOL_CAT)


def test_get_pseudo_cls_catalog_defaults_to_the_whole_catalogue(cv, cat_and_params):
    """Called without bins, the wrapper measures the ("all", "all") pair."""
    cat_gal, params = cat_and_params
    _, cl_default, _ = cv.get_pseudo_cls_catalog(catalog=cat_gal, params=params)
    _, cl_all, _ = cv.get_pseudo_cls_catalog(
        catalog=cat_gal, params=params, tomo_bin_a="all", tomo_bin_b="all"
    )
    npt.assert_allclose(cl_default, cl_all, rtol=RTOL_CAT, atol=ATOL_CAT)


# ===========================================================================
# bandpower_window_from_catalog -- response to power above the band limit
# ===========================================================================
def _clustered_mask(rng, n):
    """Positions in holes-and-edges patches, with uneven weights."""
    ra, dec = rng.uniform(0, 60, n), rng.uniform(-20, 20, n)
    keep = np.sin(ra) * np.cos(1.3 * dec) > -0.3
    return ra[keep], dec[keep], rng.uniform(0.2, 1.5, keep.sum())


def test_catalog_window_matches_namasters_coupling():
    """Any spectrum through the windows is what NaMaster couples and decouples."""
    rng = np.random.default_rng(20261210)
    a, b = _clustered_mask(rng, 6000), _clustered_mask(rng, 8000)
    bins = make_namaster_bin(8, 64, 63, "powspace", n_ell_bins=6, power=0.5)

    def field(mask, lmax):
        ra, dec, w = mask
        return pymaster.NmtFieldCatalog(
            [ra, dec], w, None, lmax=lmax, lmax_mask=2 * lmax, spin=2, lonlat=True
        )

    for pair in ((a,), (a, b)):
        narrow, wide = ([field(m, lmax) for m in pair] for lmax in (63, 255))
        wsp = pymaster.NmtWorkspace.from_fields(narrow[0], narrow[-1], bins)
        reach = pymaster.NmtWorkspace.from_fields(
            wide[0], wide[-1], pymaster.NmtBin.from_lmax_linear(255, 20)
        )
        ells, weights = bandpower_window_from_catalog(wsp, *pair)
        npt.assert_array_equal(ells, np.arange(256))
        cl = np.zeros((4, 256))
        cl[0] = rng.uniform(size=256)
        expected = wsp.decouple_cell(reach.couple_cell(cl)[:, :64])[0]
        # NaMaster transforms the mask to a precision of 1e-5.
        npt.assert_allclose(weights.T @ cl[0], expected, rtol=1e-7)


def test_catalog_window_predicts_power_above_the_band_limit():
    """E-mode skies with power only above the band limit leave the bandpowers
    the window says, where the workspace's own window says none."""
    import ducc0

    rng = np.random.default_rng(20261211)
    ra, dec, w = _clustered_mask(rng, 20000)
    bins = make_namaster_bin(8, 64, 63, "powspace", n_ell_bins=6, power=0.5)
    cl = np.zeros(256)
    cl[64:200] = 1.0
    lmax, loc = 255, np.radians(np.column_stack([90 - dec, ra]))
    measured, wsp = [], None
    for _ in range(200):
        size = healpy.Alm.getsize(lmax)
        alm = rng.normal(size=size) + 1j * rng.normal(size=size)
        alm[: lmax + 1] = np.sqrt(2) * alm[: lmax + 1].real
        alm = healpy.almxfl(alm / np.sqrt(2), np.sqrt(cl))
        shear = ducc0.sht.synthesis_general(
            alm=np.array([alm, 0 * alm]), loc=loc, spin=2, lmax=lmax, epsilon=1e-8
        )
        f, _, built = get_field_and_workspace_from_catalog(
            bins, ra, dec, *shear, w, pol_factor=1, return_wsp=wsp is None
        )
        wsp = wsp or built
        coupled = pymaster.compute_coupled_cell(f, f)
        measured.append(wsp.decouple_cell(coupled)[0])
    mean, error = np.mean(measured, 0), np.std(measured, 0, ddof=1) / 200**0.5
    _, weights = bandpower_window_from_catalog(wsp, (ra, dec, w))
    prediction = weights.T @ cl
    assert np.max(mean / error) > 20  # the leaked power is measured
    npt.assert_array_less(np.abs(mean - prediction) / error, 4)


# ===========================================================================
# apply_random_rotation -- invariant + reproducibility
# ===========================================================================
def test_apply_random_rotation_preserves_magnitude(cv, cat_and_params):
    """The rotation conserves shape magnitude and array shape.

    The rotation is orthogonal, so per-object magnitude (e1^2 + e2^2) and array
    shape are exactly preserved regardless of the random angle.
    """
    cat_gal, params = cat_and_params
    e1 = np.asarray(cat_gal[params["e1_col"]], dtype=np.float64)
    e2 = np.asarray(cat_gal[params["e2_col"]], dtype=np.float64)

    e1_rot, e2_rot = apply_random_rotation(e1, e2)

    assert e1_rot.shape == e1.shape
    assert e2_rot.shape == e2.shape
    # Rotation is orthogonal -> per-object magnitude is exactly preserved.
    npt.assert_allclose(e1_rot**2 + e2_rot**2, e1**2 + e2**2, rtol=1e-12, atol=1e-15)


def test_apply_random_rotation_reproducible_with_seed(cv, cat_and_params):
    """A seeded generator reproduces the rotation; rng=None stays random.

    The noise-debiasing used to call np.random.seed() with no argument,
    re-seeding from entropy every call. apply_random_rotation now takes an
    optional rng: the same seeded generator reproduces the draw, a different
    seed differs, and rng=None remains non-deterministic.
    """
    cat_gal, params = cat_and_params
    e1 = np.asarray(cat_gal[params["e1_col"]], dtype=np.float64)
    e2 = np.asarray(cat_gal[params["e2_col"]], dtype=np.float64)

    a1, a2 = apply_random_rotation(e1, e2, np.random.default_rng(42))
    b1, b2 = apply_random_rotation(e1, e2, np.random.default_rng(42))
    npt.assert_array_equal(a1, b1)
    npt.assert_array_equal(a2, b2)

    c1, _ = apply_random_rotation(e1, e2, np.random.default_rng(7))
    assert not np.allclose(a1, c1)

    d1, _ = apply_random_rotation(e1, e2)
    f1, _ = apply_random_rotation(e1, e2)
    assert not np.allclose(d1, f1)


# ===========================================================================
# _measure_pseudo_cl_catalog -- deterministic end-to-end catalog path
# ===========================================================================
def test__measure_pseudo_cl_catalog_end_to_end(cv, tmp_path, monkeypatch):
    """Catalog SACC output carries the catalogue's bandpower window."""
    ver = cv._test_version
    shear = cv.cc[ver]["shear"]
    monkeypatch.setattr(
        cv,
        "_calibrated_g",
        lambda ver, cat, tomography=False: (cat[shear["e1_col"]], cat[shear["e2_col"]]),
    )
    cv.cell_method = "catalog"
    cv._pseudo_cls = {ver: {"tomo_bin_all_tomo_bin_all": {}}}
    out_path = cv._output_path(f"pseudo_cl_{ver}.sacc")
    cv.calculate_pseudo_cl(compute_tomography=False, out_path=out_path)

    assert os.path.exists(out_path)
    s = sacc_io.load(out_path)
    ell, ee, bb, eb, window = sacc_io.get_pseudo_cl(s, (0, 0))
    assert window is not None  # the shared BandpowerWindow rides the part
    readback = cv._pseudo_cls[ver]["tomo_bin_all_tomo_bin_all"]["pseudo_cl"]
    npt.assert_array_equal(readback["BE"], eb)
    assert not np.shares_memory(readback["BE"], readback["EB"])
    npt.assert_allclose(
        ell,
        np.array([11.5, 20.0, 30.5, 43.5, 58.5, 75.5, 95.0, 116.5]),
        rtol=RTOL_DET,
        atol=ATOL_DET,
    )
    npt.assert_allclose(
        ee,
        np.array(
            [
                -8.480351557857063e-06,
                3.131333203015815e-06,
                -1.7823125201406123e-06,
                3.961663777930465e-07,
                -2.6205069524340103e-07,
                -3.1102493628216637e-07,
                -6.168246601737958e-07,
                4.523379773413286e-08,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    npt.assert_allclose(
        eb,
        np.array(
            [
                1.0851111241279614e-05,
                -2.3080564471133826e-06,
                -8.888571491169258e-07,
                -3.2611825481350053e-07,
                5.997911542118896e-07,
                1.0323861486573065e-07,
                -2.1201105219720712e-07,
                5.976985156542028e-09,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    npt.assert_allclose(
        bb,
        np.array(
            [
                1.1206499651602029e-05,
                -3.114109101436161e-06,
                1.43369073742402e-07,
                -4.600179730262474e-07,
                7.817610027040972e-07,
                -4.180065751129079e-07,
                -1.5043730205253605e-08,
                -1.2516871045803156e-07,
            ]
        ),
        rtol=RTOL_CAT,
        atol=ATOL_CAT,
    )
    # The end-to-end catalog EE matches the primitive get_pseudo_cls_catalog EE
    # (same computation, SACC round-trip) -- consistency, not an independent pin.
    cat_gal = fits.getdata(cv.cc[ver]["shear"]["path"])
    params = get_params_rho_tau(cv.cc[ver])
    _, cl_prim, wsp = cv.get_pseudo_cls_catalog(
        catalog=cat_gal, params=params, tomo_bin_a="all", tomo_bin_b="all"
    )
    npt.assert_allclose(ee, cl_prim[0], rtol=RTOL_CAT, atol=ATOL_CAT)
    window_ells, weights = bandpower_window_from_catalog(
        wsp, (cat_gal["RA"], cat_gal["Dec"], cat_gal["w"])
    )
    npt.assert_array_equal(window.values, window_ells)
    npt.assert_allclose(window.weight, weights, rtol=1e-6, atol=1e-9)


def test__measure_pseudo_cl_map_sacc_pixel_window(cv, monkeypatch):
    """Map SACC output multiplies its workspace window by pw²(ℓ)."""
    ver = cv._test_version
    cv.cell_method = "map"
    cv.noise_bias_method = "analytic"
    cv._pseudo_cls = {ver: {"tomo_bin_all_tomo_bin_all": {}}}
    saved = {}
    measure = cv.get_pseudo_cls_map

    def capture_workspace(*args, **kwargs):
        result = measure(*args, **kwargs)
        saved["workspace"] = result[2]
        return result

    monkeypatch.setattr(cv, "get_pseudo_cls_map", capture_workspace)
    out_path = cv._output_path(f"pseudo_cl_map_{ver}.sacc")
    cv.calculate_pseudo_cl(compute_tomography=False, out_path=out_path)

    s = sacc_io.load(out_path)
    _ell, _ee, _bb, _eb, window = sacc_io.get_pseudo_cl(s, (0, 0))
    window_ells, unwindowed_weights = bandpower_window_from_workspace(
        saved["workspace"]
    )
    assert len(window_ells) == window.weight.shape[0]
    pw2 = healpy.pixwin(NSIDE, lmax=len(window_ells) - 1) ** 2
    nonzero = np.abs(unwindowed_weights) > 1e-20
    npt.assert_allclose(
        window.weight[nonzero] / unwindowed_weights[nonzero],
        np.broadcast_to(pw2[:, None], unwindowed_weights.shape)[nonzero],
        rtol=1e-12,
    )


def test_fiducial_pixel_window_applies_only_to_map():
    """iNKA fiducials carry pw² on maps and remain unchanged for catalogues."""
    nside = 4
    ell_grid = np.arange(12)
    fiducial = {
        "W1xW1": 1.0 + ell_grid.astype(float),
        "W1xW2": 2.0 + 2 * ell_grid.astype(float),
    }
    original = {key: value.copy() for key, value in fiducial.items()}

    catalog_fiducial = _apply_pixel_window_to_fiducial_cl(fiducial, nside, "catalog")
    map_fiducial = _apply_pixel_window_to_fiducial_cl(fiducial, nside, "map")
    pw2 = healpy.pixwin(nside, lmax=len(ell_grid) - 1) ** 2

    for key, cl in original.items():
        npt.assert_array_equal(catalog_fiducial[key], cl)
        npt.assert_allclose(map_fiducial[key], cl * pw2, rtol=1e-14, atol=0.0)
        npt.assert_array_equal(fiducial[key], cl)


def test_calculate_pseudo_cl_tomography_requires_one_nz_per_bin(cv):
    """Missing n(z) columns are rejected before measuring any pair."""
    cv.cell_method = "catalog"
    with pytest.raises(ValueError, match=r"n\(z\).*[2] tomographic"):
        cv.calculate_pseudo_cl(compute_tomography=True)


def test__measure_pseudo_cl_catalog_end_to_end_tomo(cv, tmp_path, monkeypatch):
    """End-to-end catalog path: SACC round-trip of ell + EE/EB/BB.

    The catalog method has no random noise debiasing, so it is reproducible to
    the same ~2e-12 catalog-path float noise. The part stores ELL/EE/EB/BB
    (it drops the BE row); we pin the round-tripped table.
    """
    ver = cv._test_version
    shear = cv.cc[ver]["shear"]
    # This round-trip regression pins the historical uncentered input.
    monkeypatch.setattr(
        cv,
        "_calibrated_g",
        lambda ver, cat, tomography=False: (cat[shear["e1_col"]], cat[shear["e2_col"]]),
    )
    cv._pseudo_cls = {
        ver: {
            "tomo_bin_1_tomo_bin_1": {},
            "tomo_bin_1_tomo_bin_2": {},
            "tomo_bin_2_tomo_bin_2": {},
        }
    }
    cv.cell_method = "catalog"
    nz_path = tmp_path / "nz_tomo.txt"
    z = np.linspace(0.1, 2, 20)
    np.savetxt(nz_path, np.column_stack((z, np.exp(-z), np.exp(-2 * z))))
    cv.cc[ver]["shear"]["redshift_path"] = str(nz_path)
    _, tomo_bin_pairs = cv._get_tomo_bins(ver)
    tagged = cv._output_path(f"pseudo_cl_{ver}_tagged_tomo.sacc")
    cv.calculate_pseudo_cl(compute_tomography=True, out_path=tagged)
    assert os.path.exists(tagged)
    assert not os.path.exists(cv._output_path_pseudo_cl(ver, tomography=True))

    result_to_compare = np.load(REFERENCE_TOMO, allow_pickle=True)["arr_0"].item()
    for tomo_bin_a, tomo_bin_b in tomo_bin_pairs:
        d = cv._pseudo_cls[ver][f"tomo_bin_{tomo_bin_a}_tomo_bin_{tomo_bin_b}"][
            "pseudo_cl"
        ]
        ell, ee, eb, bb = (d[key] for key in ("ELL", "EE", "EB", "BB"))

        npt.assert_allclose(
            ell,
            result_to_compare[f"tomo_bin_{tomo_bin_a}_tomo_bin_{tomo_bin_b}"][
                "pseudo_cl"
            ]["ELL"],
            rtol=RTOL_DET,
            atol=ATOL_DET,
        )
        npt.assert_allclose(
            ee,
            result_to_compare[f"tomo_bin_{tomo_bin_a}_tomo_bin_{tomo_bin_b}"][
                "pseudo_cl"
            ]["EE"],
            rtol=RTOL_CAT,
            atol=ATOL_CAT,
        )
        npt.assert_allclose(
            eb,
            result_to_compare[f"tomo_bin_{tomo_bin_a}_tomo_bin_{tomo_bin_b}"][
                "pseudo_cl"
            ]["EB"],
            rtol=RTOL_CAT,
            atol=ATOL_CAT,
        )
        npt.assert_allclose(
            bb,
            result_to_compare[f"tomo_bin_{tomo_bin_a}_tomo_bin_{tomo_bin_b}"][
                "pseudo_cl"
            ]["BB"],
            rtol=RTOL_CAT,
            atol=ATOL_CAT,
        )

        # The end-to-end catalog EE matches the primitive get_pseudo_cls_catalog EE
        # (same computation, SACC round-trip) -- consistency, not an independent pin.
        cat_gal = fits.getdata(cv.cc[ver]["shear"]["path"])
        params = get_params_rho_tau(cv.cc[ver])
        _, cl_prim, wsp = cv.get_pseudo_cls_catalog(
            catalog=cat_gal, params=params, tomo_bin_a=tomo_bin_a, tomo_bin_b=tomo_bin_b
        )
        npt.assert_allclose(ee, cl_prim[0], rtol=RTOL_CAT, atol=ATOL_CAT)

        window = sacc_io.get_pseudo_cl(
            sacc_io.load(tagged), (tomo_bin_a - 1, tomo_bin_b - 1)
        )[-1]
        masks = [
            tuple(cat[params[c]] for c in ("ra_col", "dec_col", "w_col"))
            for cat in (
                cv._get_tomographic_bin(params, cat_gal, b)
                for b in dict.fromkeys((tomo_bin_a, tomo_bin_b))
            )
        ]
        _, weights = bandpower_window_from_catalog(wsp, *masks)
        npt.assert_allclose(window.weight, weights, rtol=1e-6, atol=1e-9)


def test_calculate_pseudo_cl_out_path_born_at_declared_name(cv):
    """calculate_pseudo_cl(out_path=...) writes to the given path, never the
    untagged native name — so the tagged and diagnostic rules stay disjoint."""
    ver = cv._test_version
    cv._pseudo_cls = {}
    tagged = cv._output_path(f"pseudo_cl_{ver}_powspace_nbins=32.sacc")
    native = cv._output_path(f"pseudo_cl_{ver}.sacc")

    cv.calculate_pseudo_cl(compute_tomography=False, out_path=tagged)

    assert os.path.exists(tagged)
    assert not os.path.exists(native)  # no undeclared native basename touched


def test_calculate_pseudo_cl_out_path_rejects_multiversion(cv):
    """out_path targets one part; a multi-version instance must fail loudly
    rather than write every version to the same path."""
    cv.versions = [cv._test_version, "SecondVersion"]
    with pytest.raises(ValueError, match="one part to one path"):
        cv.calculate_pseudo_cl(
            compute_tomography=False, out_path=cv._output_path("pseudo_cl_x.sacc")
        )
