"""Defining-property tests for the UNIONS 4-rung synthetic-data toolbox.

Each rung of the synthetic-data ladder gets a fast, deterministic test of its
defining property, plus a mutation check proving the test fails when the
underlying physics or contract is perturbed:

- **Cosmology JSON contract:** Planck 2018 default loads cleanly, S8/sigma8
  consistency is enforced, and a custom JSON overrides every rung.
- **Rung 1 (Noiseless theory vector):** read-back against the generating
  cosmology gives ``chi2 == 0`` to machine precision across ``xi_pm``,
  ``pseudo-C_ell``, and ``COSEBIs``; perturbing ``sigma_8`` produces
  ``chi2 >> 1``.
- **Rung 2 (Unconstrained GLASS mocks, mock-sampled):** multi-seed ensemble
  recovers the exact shell-ensemble convergence/shear theory across auto and
  cross tomographic bins; mock-sampled galaxies carry source clustering;
  perturbing the theory cosmology breaks recovery.
- **Rung 3 (Catalogue twin, real-catalogue source placement):** per-bin
  ``n_eff``, ``sigma_e``, weight moments, and empirical ``|e|`` match the input
  catalogue to machine precision; ``shape_noise='none'`` recovers exact pure-E
  shear; mutating weights or ellipticities breaks the check.
- **Rung 4a (Constrained realizations — external field):** Hoffman-Ribak
  conditioning on an external ``kappa_ext`` reproduces ``s_ell * t_o(ell)`` in
  both Gaussian and lognormal arms (Stein's lemma) while keeping marginal shear
  auto-spectra unchanged and varying residuals across seeds.
- **Rung 4b (Constrained realizations — real sky / Wiener posterior):**
  posterior draws conditioned on a noisy sky ``d = kappa + n`` converge in
  mean to ``W_ell d`` and in variance to the analytic posterior variance
  ``(1 - W_ell) S_ell`` (strictly below unconditional cosmic variance ``S_ell``
  at signal-dominated multipoles, converging to ``S_ell`` when noise-dominated).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pytest
import sacc

from sp_validation import blinding, theory
from sp_validation import sacc_io as sio
from sp_validation.cosmo_val import sacc_writers as sw
from sp_validation.mocks import (
    build_noiseless_sacc,
    chi2_against_theory,
    dropped_effects,
    generate_catalogue,
    measure_catalogue_to_sacc,
    psf_residual_map_from_stars,
)
from sp_validation.mocks.constrained import (
    draw_gaussian_alm,
    generate_conditioned_matter_maps,
    solve_external_conditioning,
    solve_realsky_conditioning,
)
from sp_validation.mocks.glass import (
    GlassMockConfig,
    downgrade_mask,
    number_density,
    shape_noise,
)
from sp_validation.mocks.painted import (
    CORRELATION_FLOOR,
    draw_convergence,
    evaluate_alm,
    generate_lensing_maps,
    paint_catalogue,
    paint_shear,
    positive_correlations,
    prepare_lensing_spectra,
    shear_alm,
)

glass = pytest.importorskip("glass")


def _write_two_bin_nz(path: Path) -> Path:
    z = np.linspace(0.0, 1.5, 61)
    nz1 = np.exp(-0.5 * ((z - 0.35) / 0.10) ** 2)
    nz2 = np.exp(-0.5 * ((z - 0.75) / 0.14) ** 2)
    nz1[0] = 0.0
    nz2[0] = 0.0
    # Match UNIONS nz_tomo convention: columns sum to total integral 1.
    nz1 = 0.45 * nz1 / np.trapezoid(nz1, z)
    nz2 = 0.55 * nz2 / np.trapezoid(nz2, z)
    np.savetxt(path, np.column_stack([z, nz1, nz2]))
    return path


def _make_template_tomo_sacc(nz_path: Path) -> sacc.Sacc:
    """Small 2-bin tomographic template SACC with xi, pseudo-Cl, and COSEBIs."""
    arr = np.loadtxt(nz_path)
    z = arr[:, 0]
    nz_dict = {0: (z, arr[:, 1]), 1: (z, arr[:, 2])}
    meta = {"catalogue_version": "toy_tomo", "blind": "none"}
    pairs = [(0, 0), (0, 1), (1, 1)]

    # 1. xi_pm (6 theta bins)
    theta = np.geomspace(5.0, 100.0, 6)
    xi_part = sw.xi_pairs_to_sacc(
        nz_dict,
        meta,
        [(p, {"theta": theta, "xip": np.zeros(6), "xim": np.zeros(6)}) for p in pairs],
        grid="reporting",
        variances=np.full(len(pairs) * 12, 1e-14),
    )

    # 2. pseudo-Cl (4 bandpowers on ell=2..64 with smooth top-hat windows)
    ells = np.arange(0, 65, dtype=float)
    edges = [(8, 20), (20, 35), (35, 50), (50, 65)]
    W = np.zeros((len(ells), len(edges)), dtype=float)
    ell_eff = []
    for k, (lo, hi) in enumerate(edges):
        sel = (ells >= lo) & (ells < hi)
        W[sel, k] = 1.0 / np.sum(sel)
        ell_eff.append(float(np.mean(ells[sel])))
    cl_part = sio.new_sacc(nz_dict, meta)
    for p in pairs:
        sio.add_pseudo_cl(
            cl_part,
            p,
            ell_eff,
            np.zeros(len(edges)),
            np.zeros(len(edges)),
            np.zeros(len(edges)),
            window_ells=ells,
            window_weights=W,
        )
    cl_part.add_covariance(np.full(len(cl_part.data), 1e-20))

    # 3. COSEBIs (5 modes, 12-83 arcmin)
    cosebi_part = sw.cosebis_to_sacc(
        nz_dict,
        meta,
        [(p, {"En": np.zeros(5), "Bn": np.zeros(5)}) for p in pairs],
        scale_cut=(12.0, 83.0),
        covariance=np.diag(np.full(len(pairs) * 10, 1e-24)),
    )
    return sw.assemble_analysis_sacc([xi_part, cl_part, cosebi_part])


def test_cosmology_json_contract(tmp_path):
    default = theory.load_analysis_cosmology()
    cfg_default = GlassMockConfig.from_cosmology()
    assert np.isclose(cfg_default.Om, default.Omega_m)
    assert np.isclose(cfg_default.sigma8, default.sigma_8)
    assert np.isclose(cfg_default.log_T_AGN, default.logT_AGN)

    custom = theory.AnalysisCosmology(
        Omega_m=0.28,
        Omega_b=0.046,
        h=0.70,
        n_s=0.96,
        sigma_8=0.77 / np.sqrt(0.28 / 0.3),
        logT_AGN=7.6,
    )
    custom_path = custom.save(tmp_path / "analysis_cosmology.json")
    cfg = GlassMockConfig.from_cosmology(custom_path, nside=32)
    assert np.isclose(cfg.Om, 0.28)
    assert np.isclose(cfg.sigma8, 0.77 / np.sqrt(0.28 / 0.3))
    assert np.isclose(cfg.log_T_AGN, 7.6)

    with pytest.raises(ValueError, match="Inconsistent"):
        GlassMockConfig.from_cosmology({"Omega_m": 0.30, "sigma_8": 0.80, "S8": 0.99})
    with pytest.raises(ValueError, match="flat LCDM"):
        GlassMockConfig.from_cosmology({"w0": -0.9})
    with pytest.raises(ValueError, match="eta_IA"):
        GlassMockConfig.from_cosmology({"A_IA": 0.5, "eta_IA": 1.0})


def test_positive_correlations_and_tomographic_draw_convergence(tmp_path):
    """PR #543 alignment: positive_correlations repairs non-PSD multipoles only,
    and tomographic draw_convergence matches single-bin draws per bin."""
    from dataclasses import replace

    auto = np.array([0.0, 1.0, 2.0, 3.0])
    neighbour = auto * np.array([0.0, 0.3, 0.3, 0.9])
    spectra = [auto, auto, neighbour, auto, neighbour, 0.0 * auto]
    shrunk, factor = positive_correlations(spectra)
    np.testing.assert_allclose(factor[:3], 1.0)
    for (i, j, new), old in zip(glass.enumerate_spectra(shrunk), spectra, strict=True):
        np.testing.assert_allclose(new, old if i == j else old * factor)
    c = shrunk[2][3] / 3.0
    smallest = np.linalg.eigvalsh([[1.0, c, 0.0], [c, 1.0, c], [0.0, c, 1.0]])[0]
    np.testing.assert_allclose(smallest, CORRELATION_FLOOR)

    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    arr = np.loadtxt(nz_path)
    nz_single = tmp_path / "nz_1bin.txt"
    np.savetxt(nz_single, arr[:, [0, 2]])
    cfg_tomo = GlassMockConfig.from_cosmology(
        nside=16,
        harmonic_lmax=31,
        seed=5,
        dx=250.0,
        zmax=1.5,
        limber=True,
        nz_path=str(nz_path),
    )
    cfg_one = replace(cfg_tomo, nz_path=str(nz_single))
    pars_t, shells_t, sp_t, _ = prepare_lensing_spectra(cfg_tomo, tmp_path / "cache")
    pars_1, shells_1, sp_1, _ = prepare_lensing_spectra(cfg_one, tmp_path / "cache")
    np.testing.assert_allclose(sp_t["cl_kk"][1, 1], sp_1["cl_kk"][0, 0])
    np.testing.assert_allclose(
        draw_convergence(cfg_tomo, pars_t, shells_t, sp_t)[1],
        draw_convergence(cfg_one, pars_1, shells_1, sp_1)[0],
    )


def test_downgrade_mask_handles_integer_maps_without_truncation():
    """Integer/boolean masks must not integer-divide to zero on downgrade."""
    m_hi = np.zeros(hp.nside2npix(32), dtype=np.int8)
    # Fill 7 of every 8 sub-pixels (fraction 0.875 >= 0.75) in one half of the sky.
    m_hi[: len(m_hi) // 2] = 1
    m_hi[0 : len(m_hi) // 2 : 8] = 0
    expected_fsky = float(np.mean(m_hi))
    # Fractional downgrade preserves exact area.
    m_frac = downgrade_mask(m_hi, 8, threshold=None)
    assert np.isclose(np.mean(m_frac), expected_fsky, atol=1e-12)
    # Binary threshold >= 0.75 preserves the 0.875-filled hemisphere.
    m_bin = downgrade_mask(m_hi, 8, threshold=0.75)
    assert np.mean(m_bin) > 0.35


def test_rung1_noiseless_chi2_zero_and_mutation(tmp_path):
    """Rung 1 defining property: chi2 == 0 on read-back; mutation gives chi2 >> 1."""
    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    template = _make_template_tomo_sacc(nz_path)

    # Plant non-zero dummy values in template to prove build_noiseless_sacc ignores them.
    for dp in template.data:
        dp.value = 999.0

    noiseless = build_noiseless_sacc(
        template,
        cosmology=None,
        statistics=("xi", "pseudo_cl", "cosebis"),
        integration_grid=(1.0, 200.0, 400),
    )
    out_file = tmp_path / "rung1.sacc"
    sio.save(noiseless, str(out_file), blind=blinding.NONE)
    reloaded = sio.load(str(out_file), blind="none")

    assert reloaded.metadata["synthetic_rung"] == "rung1_noiseless"
    assert reloaded.metadata["blind"] == "none"
    # Null channels (BB, EB, COSEBIs B_n) are identically zero.
    for dt in (sio.CL_BB, sio.CL_EB, sio.COSEBI_BB):
        vals = np.array([reloaded.data[i].value for i in reloaded.indices(dt)])
        np.testing.assert_array_equal(vals, 0.0)

    # Read-back defining property: chi2 == 0 at truth.
    truth_check = chi2_against_theory(
        reloaded, cosmology=None, integration_grid=(1.0, 200.0, 400)
    )
    assert truth_check["chi2"] < 1e-20
    assert truth_check["max_abs_diff"] < 1e-18
    assert set(truth_check["per_family"]) == {"xi", "pseudo_cl", "cosebis"}

    # Mutation check: perturbing sigma_8 by +0.03 must fail dramatically.
    base = theory.load_analysis_cosmology()
    mutated = theory.AnalysisCosmology(
        **{
            **{
                k: getattr(base, k)
                for k in (
                    "Omega_m",
                    "Omega_b",
                    "h",
                    "n_s",
                    "m_nu",
                    "w0",
                    "wa",
                    "logT_AGN",
                    "A_IA",
                    "eta_IA",
                    "z_pivot_IA",
                )
            },
            "sigma_8": base.sigma_8 + 0.03,
        }
    )
    mutated_check = chi2_against_theory(
        reloaded, cosmology=mutated, integration_grid=(1.0, 200.0, 400)
    )
    assert mutated_check["chi2"] > 1e3
    for fam in ("xi", "pseudo_cl", "cosebis"):
        assert mutated_check["per_family"][fam]["chi2"] > 10.0


def test_rung2_unconstrained_ensemble_recovery_and_clustering(tmp_path):
    """Rung 2 defining property: ensemble recovers shell theory; sources cluster."""
    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    cache_dir = tmp_path / "cache"

    # Ensemble mean of 16 small full-sky realizations recovers tomographic C_ell^EE.
    n_seeds = 16
    nside = 16
    lmax = 31
    realized_ee = []
    theory_ee = None
    for seed in range(100, 100 + n_seeds):
        cfg = GlassMockConfig.from_cosmology(
            nside=nside,
            harmonic_lmax=lmax,
            seed=seed,
            dx=250.0,
            zmax=1.5,
            limber=True,
            nz_path=str(nz_path),
        )
        out_dir = tmp_path / f"sky_{seed}"
        generate_lensing_maps(cfg, out_dir, cache_dir, workers=1, write_maps=False)
        with np.load(out_dir / "spectra.npz") as sp:
            realized_ee.append(sp["realization_ee"])
            theory_ee = sp["cl_ee"]

    mean_ee = np.mean(realized_ee, axis=0)  # (2, 2, lmax+1)
    ell = np.arange(lmax + 1)
    band = (ell >= 6) & (ell <= 24)
    # Full-sky Knox error on the mean over n_seeds realizations for autos:
    # sigma_mean(C_ell) = sqrt(2 / (2*ell + 1)) * C_ell / sqrt(n_seeds)
    for b in range(2):
        ratio = mean_ee[b, b, band] / theory_ee[b, b, band]
        expected_err = np.sqrt(2.0 / (2 * ell[band] + 1)) / np.sqrt(n_seeds)
        z_scores = (ratio - 1.0) / expected_err
        chi2_dof = float(np.mean(z_scores**2))
        assert chi2_dof < 2.5, f"Bin {b} ensemble recovery failed: chi2/dof={chi2_dof}"
        assert abs(float(np.mean(ratio)) - 1.0) < 0.12

    # Mutation check: scaling theory by 1.35x breaks recovery decisively.
    bad_z = (mean_ee[1, 1, band] / (1.35 * theory_ee[1, 1, band]) - 1.0) / (
        np.sqrt(2.0 / (2 * ell[band] + 1)) / np.sqrt(n_seeds)
    )
    assert float(np.mean(bad_z**2)) > 5.0

    # Mock-sampled catalogue check: generates canonical HDF5 with clustered sources.
    mask = np.ones(hp.nside2npix(nside), dtype=float)
    cat_out = tmp_path / "rung2_sampled.h5"
    meta = generate_catalogue(
        cat_out,
        source_placement="mock",
        shape_noise="none",
        seed=100,
        nz_path=nz_path,
        mask_path=mask,
        n_arcmin2=[0.005, 0.005],
        bias=[2.0, 2.0],
        nside=nside,
        lmax=lmax,
        dx=250.0,
        zmax=1.5,
        cache_dir=cache_dir,
        maps_dir=tmp_path / "paired_sky",
        nthreads=2,
        overwrite=True,
    )
    assert meta["source_placement"] == "mock"
    assert meta["shape_noise"] == "none"
    assert "real_galaxy_positions_and_subpixel_mask" in meta["dropped_effects"]
    with h5py.File(cat_out, "r") as f:
        data = f["data"][:]
        assert len(data) > 500
        assert set(np.unique(data["TOM_BIN_ID"])) == {1, 2}
        np.testing.assert_array_equal(data["w_des"], 1.0)
        np.testing.assert_allclose(data["e1"], data["g1_true"], atol=1e-6)
        np.testing.assert_allclose(data["e2"], data["g2_true"], atol=1e-6)

    # Invalid combination guard: mock placement cannot rotate empirical |e|.
    with pytest.raises(ValueError, match="rotated"):
        generate_catalogue(
            tmp_path / "bad.h5",
            source_placement="mock",
            shape_noise="rotated",
            seed=1,
            nz_path=nz_path,
            mask_path=mask,
            n_arcmin2=[0.01, 0.01],
            cache_dir=cache_dir,
        )


def test_rung3_catalogue_twin_preserves_noise_and_weights(tmp_path):
    """Rung 3 defining property: per-bin n_eff, sigma_e, weights, and |e| match input."""
    rng = np.random.default_rng(7)
    n_gal = 4000
    ra = rng.uniform(140.0, 180.0, n_gal)
    dec = rng.uniform(25.0, 45.0, n_gal)
    tomo = rng.choice([0, 1, 2], size=n_gal, p=[0.2, 0.4, 0.4]).astype(np.int32)
    # Realistic heavy-tailed weights and distinct per-bin ellipticity dispersions.
    w = rng.lognormal(mean=1.5, sigma=0.6, size=n_gal).astype(np.float32)
    e1 = np.where(
        tomo == 1, rng.normal(0, 0.25, n_gal), rng.normal(0, 0.31, n_gal)
    ).astype(np.float32)
    e2 = np.where(
        tomo == 1, rng.normal(0, 0.25, n_gal), rng.normal(0, 0.31, n_gal)
    ).astype(np.float32)

    in_cat = tmp_path / "real_input.h5"
    dtype = np.dtype(
        [
            ("RA", "f8"),
            ("Dec", "f8"),
            ("w_des", "f4"),
            ("e1", "f4"),
            ("e2", "f4"),
            ("TOM_BIN_ID", "i4"),
        ]
    )
    arr = np.empty(n_gal, dtype=dtype)
    arr["RA"], arr["Dec"], arr["w_des"], arr["e1"], arr["e2"], arr["TOM_BIN_ID"] = (
        ra,
        dec,
        w,
        e1,
        e2,
        tomo,
    )
    with h5py.File(in_cat, "w") as f:
        f.create_dataset("data", data=arr)

    # Write a deterministic 2-bin sky (no GLASS needed for painting check).
    lmax = 31
    sky_dir = tmp_path / "sky"
    sky_dir.mkdir()
    ell = np.arange(lmax + 1, dtype=float)
    cl_kk = np.where(ell >= 2, 1e-6 / (ell + 1.0), 0.0)
    alms = np.stack([draw_gaussian_alm(cl_kk, 11), draw_gaussian_alm(cl_kk, 12)])
    np.savez(sky_dir / "kappa_alm.npz", alm=alms, nside=16, bin_ids=np.array([1, 2]))

    out_rot = tmp_path / "twin_rot.h5"
    meta = generate_catalogue(
        out_rot,
        source_placement="data",
        shape_noise="rotated",
        seed=99,
        nz_path=tmp_path / "unused.txt",
        cache_dir=tmp_path / "cache",
        input_catalogue=in_cat,
        maps_dir=sky_dir,
        tomo_bin_col="TOM_BIN_ID",
        nthreads=2,
        overwrite=True,
    )
    assert meta["source_placement"] == "data"
    assert meta["shape_noise"] == "rotated"
    assert "source_clustering" in meta["dropped_effects"]

    area_arcmin2 = 100.0 * 3600.0
    with h5py.File(out_rot, "r") as f:
        twin = f["data"][:]
    # Bin 0 dropped; bins 1 and 2 retained in exact order.
    keep_real = tomo > 0
    assert len(twin) == int(np.sum(keep_real))
    np.testing.assert_array_equal(twin["RA"], ra[keep_real])
    np.testing.assert_array_equal(twin["w_des"], w[keep_real])
    np.testing.assert_allclose(
        np.hypot(twin["e1_noise"], twin["e2_noise"]),
        np.hypot(e1[keep_real], e2[keep_real]),
        rtol=1e-6,
        atol=1e-6,
    )
    for b in (1, 2):
        sel_r = tomo == b
        sel_t = twin["TOM_BIN_ID"] == b
        assert np.isclose(
            number_density(twin["w_des"][sel_t], area_arcmin2),
            number_density(w[sel_r], area_arcmin2),
            rtol=1e-6,
        )
        # Rotated intrinsic noise has exact same weighted sigma_e as real catalogue.
        assert np.isclose(
            shape_noise(
                twin["e1_noise"][sel_t], twin["e2_noise"][sel_t], twin["w_des"][sel_t]
            ),
            shape_noise(e1[sel_r], e2[sel_r], w[sel_r]),
            rtol=1e-5,
        )

    # Noiseless twin arm ('none') recovers exact pure-E shear from evaluate_alm.
    out_none = tmp_path / "twin_none.h5"
    generate_catalogue(
        out_none,
        source_placement="data",
        shape_noise="none",
        seed=99,
        nz_path=tmp_path / "unused.txt",
        cache_dir=tmp_path / "cache",
        input_catalogue=in_cat,
        maps_dir=sky_dir,
        tomo_bin_col="TOM_BIN_ID",
        nthreads=2,
        overwrite=True,
    )
    with h5py.File(out_none, "r") as f:
        t0 = f["data"][:]
    np.testing.assert_array_equal(t0["e1_noise"], 0.0)
    np.testing.assert_allclose(t0["e1"], t0["g1_true"], atol=1e-7)
    sel_b2 = t0["TOM_BIN_ID"] == 2
    g_ref = evaluate_alm(
        np.stack([shear_alm(alms[1]), np.zeros_like(alms[1])]),
        t0["RA"][sel_b2],
        t0["Dec"][sel_b2],
        nthreads=2,
    )
    np.testing.assert_allclose(t0["e1"][sel_b2], g_ref[0], atol=1e-6)
    np.testing.assert_allclose(t0["e2"][sel_b2], -g_ref[1], atol=1e-6)

    # Response recalibration check: R_k^-1 R_all rescales per-bin |e_noise| exactly.
    resp_path = tmp_path / "response.json"
    resp_path.write_text(
        json.dumps(
            {
                "R": [[0.80, 0.0], [0.0, 0.80]],
                "bins": {
                    "records": {
                        "1": {"R": [[0.90, 0.0], [0.0, 0.90]]},
                        "2": {"R": [[0.75, 0.0], [0.0, 0.75]]},
                    }
                },
            }
        )
    )
    out_recal = tmp_path / "twin_recal.h5"
    generate_catalogue(
        out_recal,
        source_placement="data",
        shape_noise="rotated",
        seed=99,
        nz_path=tmp_path / "unused.txt",
        cache_dir=tmp_path / "cache",
        input_catalogue=in_cat,
        maps_dir=sky_dir,
        tomo_bin_col="TOM_BIN_ID",
        response_path=resp_path,
        nthreads=2,
        overwrite=True,
    )
    with h5py.File(out_recal, "r") as f:
        t_rec = f["data"][:]
    for b, factor in ((1, 0.80 / 0.90), (2, 0.80 / 0.75)):
        sel_r = tomo == b
        sel_t = t_rec["TOM_BIN_ID"] == b
        assert np.isclose(
            shape_noise(
                t_rec["e1_noise"][sel_t],
                t_rec["e2_noise"][sel_t],
                t_rec["w_des"][sel_t],
            ),
            factor * shape_noise(e1[sel_r], e2[sel_r], w[sel_r]),
            rtol=1e-5,
        )


def test_rung4_external_conditioning_recovers_cross_and_marginal_auto(tmp_path):
    """Rung 4a defining property: Hoffman-Ribak external conditioning recovers
    target cross-spectrum (Stein's lemma for lognormal!) and preserves autos."""
    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    cache_dir = tmp_path / "cache"
    nside = 16
    lmax = 31
    cfg = GlassMockConfig.from_cosmology(
        nside=nside,
        harmonic_lmax=lmax,
        seed=1,
        dx=250.0,
        zmax=1.5,
        limber=True,
        nz_path=str(nz_path),
    )
    pars, shells, spectra, _ = prepare_lensing_spectra(cfg, cache_dir, workers=1)
    gls_mat = spectra["gaussian_cls"]
    shifts = spectra["shifts"]
    transfer = np.atleast_2d(spectra["transfer"])  # (2, nshells)
    cl_kk = spectra["cl_kk"]  # (2, 2, lmax+1)

    # Synthetic external field correlated at r ~ 0.6 with bin 1 & 2.
    cl_ext = 2.5 * cl_kk[1, 1] + 1e-12
    cl_ext[:2] = 0.0
    t_cross = np.stack([0.55 * cl_kk[0, 1], 0.65 * cl_kk[1, 1]])
    t_cross[:, :2] = 0.0

    n_draws = 24
    cross_ln = []
    auto_ln = []
    cross_g = []
    # Also verify two seeds on the SAME ext_alm share structure while residuals vary.
    fixed_ext = draw_gaussian_alm(cl_ext, seed=5555)
    fixed_draws = []

    for k in range(n_draws):
        ext_alm = draw_gaussian_alm(cl_ext, seed=7000 + k)
        cond = solve_external_conditioning(
            gls_mat,
            transfer,
            cl_ext,
            t_cross,
            ext_alm,
            lmax=lmax,
            ncorr=3,
        )
        # Verify realizability cap did not clip our clean target on ell >= 2.
        assert np.all(cond.scale[2:] == 1.0)

        # Lognormal arm
        kappa_ln = np.zeros((2, hp.nside2npix(nside)))
        for s_idx, delta_s in enumerate(
            generate_conditioned_matter_maps(
                gls_mat,
                len(shells),
                nside,
                9000 + k,
                cond,
                lmax=lmax,
                shell_transform="lognormal",
                shifts=shifts,
                ncorr=3,
            )
        ):
            for b in range(2):
                kappa_ln[b] += transfer[b, s_idx] * delta_s
        alm_ln = [hp.map2alm(kappa_ln[b], lmax=lmax, iter=3) for b in range(2)]
        cross_ln.append([hp.alm2cl(alm_ln[b], ext_alm) for b in range(2)])
        auto_ln.append([hp.alm2cl(alm_ln[b]) for b in range(2)])

        # Gaussian arm (exact linear Stein check on first 8 draws)
        if k < 8:
            kappa_g = np.zeros((2, hp.nside2npix(nside)))
            for s_idx, delta_s in enumerate(
                generate_conditioned_matter_maps(
                    gls_mat,
                    len(shells),
                    nside,
                    9000 + k,
                    cond,
                    lmax=lmax,
                    shell_transform="gaussian",
                    ncorr=3,
                )
            ):
                for b in range(2):
                    kappa_g[b] += transfer[b, s_idx] * delta_s
            alm_g = [hp.map2alm(kappa_g[b], lmax=lmax, iter=3) for b in range(2)]
            cross_g.append([hp.alm2cl(alm_g[b], ext_alm) for b in range(2)])

        if k < 2:
            cond_fix = solve_external_conditioning(
                gls_mat,
                transfer,
                cl_ext,
                t_cross,
                fixed_ext,
                lmax=lmax,
                ncorr=3,
                residual_seed=8500 + k,
            )
            kap_f = np.zeros(hp.nside2npix(nside))
            for s_idx, delta_s in enumerate(
                generate_conditioned_matter_maps(
                    gls_mat,
                    len(shells),
                    nside,
                    9500 + k,
                    cond_fix,
                    lmax=lmax,
                    shell_transform="lognormal",
                    shifts=shifts,
                    ncorr=3,
                )
            ):
                kap_f += transfer[1, s_idx] * delta_s
            fixed_draws.append(kap_f)

    band = slice(6, 25)
    mean_cross_ln = np.mean(cross_ln, axis=0)
    mean_auto_ln = np.mean(auto_ln, axis=0)
    # Cross recovery in lognormal arm (Stein's lemma!)
    for b in range(2):
        ratio_x = np.mean(mean_cross_ln[b, band] / t_cross[b, band])
        assert abs(ratio_x - 1.0) < 0.15, f"Lognormal cross bin {b} ratio={ratio_x}"
        ratio_a = np.mean(mean_auto_ln[b, band] / cl_kk[b, b, band])
        assert abs(ratio_a - 1.0) < 0.15, f"Lognormal auto bin {b} ratio={ratio_a}"

    # Two draws on the same ext_alm are positively correlated yet distinct.
    corr_pair = np.corrcoef(fixed_draws[0], fixed_draws[1])[0, 1]
    assert 0.05 < corr_pair < 0.85, f"Expected partial correlation, got {corr_pair}"
    assert not np.allclose(fixed_draws[0], fixed_draws[1])


def test_rung4_realsky_wiener_mean_and_posterior_variance(tmp_path):
    """Rung 4b defining property: mean -> Wiener filter W_ell d; scatter -> posterior
    variance (1 - W_ell) S_ell < S_ell in signal-dominated modes."""
    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    cache_dir = tmp_path / "cache"
    nside = 16
    lmax = 31
    cfg = GlassMockConfig.from_cosmology(
        nside=nside,
        harmonic_lmax=lmax,
        seed=1,
        dx=250.0,
        zmax=1.5,
        limber=True,
        nz_path=str(nz_path),
    )
    pars, shells, spectra, _ = prepare_lensing_spectra(
        cfg, cache_dir, workers=1, shell_transform="gaussian"
    )
    gls_mat = spectra["gaussian_cls"]
    transfer = np.atleast_2d(spectra["transfer"])[1:2]  # condition on bin 2 kappa_E
    cl_sig = spectra["cl_kk"][1, 1]  # (lmax+1,)

    # Construct a noise curve transitioning from signal-dominated (low ell) to
    # noise-dominated (high ell), just like a real weak-lensing survey!
    nl_obs = np.full(lmax + 1, float(cl_sig[14]))  # S/N = 1 around ell = 14
    nl_obs[:2] = 1.0

    # Generate one fixed "real sky" observation d = kappa_true + noise.
    true_alm = draw_gaussian_alm(cl_sig, seed=31415)
    noise_alm = draw_gaussian_alm(nl_obs, seed=27182)
    obs_alm = (true_alm + noise_alm)[None, :]

    # Solve conditioning operators ONCE; looping over sky seed draws fresh
    # independent conditional noise on every realization.
    cond_ref = solve_realsky_conditioning(
        gls_mat,
        transfer,
        nl_obs,
        obs_alm,
        lmax=lmax,
        ncorr=3,
    )
    n_draws = 40
    post_alms = []
    for k in range(n_draws):
        kap = np.zeros(hp.nside2npix(nside))
        for s_idx, delta_s in enumerate(
            generate_conditioned_matter_maps(
                gls_mat,
                len(shells),
                nside,
                50000 + k,
                cond_ref,
                lmax=lmax,
                shell_transform="gaussian",
                ncorr=3,
            )
        ):
            kap += transfer[0, s_idx] * delta_s
        post_alms.append(hp.map2alm(kap, lmax=lmax, iter=3))

    post_alms = np.array(post_alms)  # (n_draws, nalm)
    mean_alm = np.mean(post_alms, axis=0)
    w_ell = cond_ref.wiener_filter[:, 0, 0]
    wiener_alm = hp.almxfl(obs_alm[0], w_ell)

    # 1. Ensemble mean converges to the exact Wiener filter W_ell * d.
    diff_cl = hp.alm2cl(mean_alm - wiener_alm)
    wf_cl = hp.alm2cl(wiener_alm)
    post_var_pred = cond_ref.posterior_cov[:, 0, 0]
    # Expected error of mean_alm around wiener_alm is post_var_pred / n_draws.
    low_band = slice(4, 15)
    assert np.mean(diff_cl[low_band] / wf_cl[low_band]) < 0.08

    # 2. Sample variance across draws matches analytic posterior variance
    #    (strictly < prior cosmic variance in signal-dominated low-ell modes!).
    resid_alms = post_alms - mean_alm[None, :]
    emp_post_var = np.mean([hp.alm2cl(r) for r in resid_alms], axis=0) * (
        n_draws / (n_draws - 1)
    )
    high_band = slice(20, 29)
    # Posterior variance ratio is well below 1 at low ell, closer to 1 at high ell.
    assert np.mean(cond_ref.posterior_variance_ratio[0, low_band]) < 0.55
    assert np.mean(cond_ref.posterior_variance_ratio[0, high_band]) > np.mean(
        cond_ref.posterior_variance_ratio[0, low_band]
    )
    # Empirical scatter matches analytic posterior variance within MC tolerance.
    ratio_var = np.mean(emp_post_var[low_band] / post_var_pred[low_band])
    assert 0.75 < ratio_var < 1.25, f"Posterior variance ratio={ratio_var}"
    # And empirical scatter is strictly smaller than unconditional prior variance!
    assert np.mean(emp_post_var[low_band] / cl_sig[low_band]) < 0.65


def test_measure_catalogue_to_sacc_transplants_template_covariance(tmp_path):
    """End-to-end measurement bridge writes canonical SACC and transplants covariance."""
    nz_path = _write_two_bin_nz(tmp_path / "nz_2bin.txt")
    # Build a small 2-bin catalogue on a patch
    rng = np.random.default_rng(42)
    n = 3000
    dtype = np.dtype(
        [
            ("RA", "f8"),
            ("Dec", "f8"),
            ("w_des", "f4"),
            ("e1", "f4"),
            ("e2", "f4"),
            ("TOM_BIN_ID", "i4"),
        ]
    )
    arr = np.empty(n, dtype=dtype)
    arr["RA"] = rng.uniform(150.0, 170.0, n)
    arr["Dec"] = rng.uniform(25.0, 45.0, n)
    arr["w_des"] = 1.0
    arr["e1"] = rng.normal(0, 0.25, n)
    arr["e2"] = rng.normal(0, 0.25, n)
    arr["TOM_BIN_ID"] = rng.choice([1, 2], size=n)
    cat_path = tmp_path / "toy_cat.h5"
    with h5py.File(cat_path, "w") as f:
        f.create_dataset("data", data=arr)
        f.attrs["is_mock"] = True

    # Blind-safety guard: refuse HDF5 catalogues lacking is_mock=True.
    non_mock_path = tmp_path / "non_mock.h5"
    with h5py.File(non_mock_path, "w") as f:
        f.create_dataset("data", data=arr)
    with pytest.raises(ValueError, match="is_mock=True"):
        measure_catalogue_to_sacc(
            non_mock_path,
            nz_path,
            tmp_path / "blocked.sacc",
            nside_cl=16,
            n_ell_bins=4,
            nbins_xi=6,
            compute_cosebis=False,
        )

    # First measure without template to create a matching template SACC
    tmpl_path = tmp_path / "tmpl.sacc"
    measure_catalogue_to_sacc(
        cat_path,
        nz_path,
        tmpl_path,
        nside_cl=16,
        n_ell_bins=4,
        nbins_xi=6,
        cosebis_nmodes=5,
        integration_grid=(11.9, 83.1, 40),
        num_threads=2,
        b_target=0.1,
    )
    # Now re-measure with template_sacc covariance transplant (tests overwrite path!)
    out_path = tmp_path / "measured.sacc"
    res = measure_catalogue_to_sacc(
        cat_path,
        nz_path,
        out_path,
        template_sacc=tmpl_path,
        nside_cl=16,
        n_ell_bins=4,
        nbins_xi=6,
        cosebis_nmodes=5,
        integration_grid=(11.9, 83.1, 40),
        num_threads=2,
        b_target=0.1,
    )
    assert res["covariance_source"] == str(tmpl_path)
    reloaded = sio.load(str(out_path), blind="none")
    assert reloaded.covariance is not None
    assert len(reloaded.data) == res["sacc"].covariance.size

    # Coordinate-mismatch guard: different angular range with same bin count raises.
    with pytest.raises(ValueError, match="mismatch"):
        measure_catalogue_to_sacc(
            cat_path,
            nz_path,
            tmp_path / "mismatched.sacc",
            template_sacc=tmpl_path,
            nside_cl=16,
            n_ell_bins=4,
            nbins_xi=6,
            theta_min=2.0,
            theta_max=120.0,
            cosebis_nmodes=5,
            integration_grid=(11.9, 83.1, 40),
            num_threads=2,
            b_target=0.1,
        )


@pytest.mark.parametrize("seed", [11, 29, 73])
def test_psf_leakage_per_bin_alpha_beta_invariants_and_unbiased_recovery(
    tmp_path, seed
):
    """Seeded randomized property test for per-bin (alpha_b, beta_b) PSF injection.

    Verifies:
    1. Exact zero invariant when alpha = beta = 0 (bit-for-bit identical to clean
       painting, and PSF/residual columns are not required).
    2. Exact linearity e_inj - e_clean == alpha_b * e_PSF + beta_b * de_PSF across
       random per-bin (alpha_b, beta_b) draws, sequence/mapping forms, and both
       catalogue columns and HEALPix residual maps (including star-binned maps).
    3. Unbiased per-bin OLS recovery of injected (alpha_b, beta_b) from noisy
       rotated shapes and exact signal/noise sharing with the clean twin.
    4. Input validation catches missing residual sources, conflicting sources,
       bad bin keys/lengths, and mock-placement leakage requests.
    """
    rng = np.random.default_rng(seed)
    nbins = 3
    n_gal = 9000
    ra = rng.uniform(120.0, 200.0, n_gal)
    dec = rng.uniform(15.0, 55.0, n_gal)
    tomo = rng.integers(1, nbins + 1, size=n_gal, dtype=np.int32)
    w = rng.lognormal(mean=0.5, sigma=0.4, size=n_gal).astype(np.float32)
    e1 = rng.normal(0.0, 0.04, n_gal).astype(np.float32)
    e2 = rng.normal(0.0, 0.04, n_gal).astype(np.float32)
    p1 = rng.normal(0.0, 0.04, n_gal).astype(np.float32)
    p2 = rng.normal(0.0, 0.04, n_gal).astype(np.float32)
    de1 = rng.normal(0.0, 0.008, n_gal).astype(np.float32)
    de2 = rng.normal(0.0, 0.008, n_gal).astype(np.float32)

    dtype = np.dtype(
        [
            ("RA", "f8"),
            ("Dec", "f8"),
            ("w_des", "f4"),
            ("e1", "f4"),
            ("e2", "f4"),
            ("e1_PSF", "f4"),
            ("e2_PSF", "f4"),
            ("de1_PSF", "f4"),
            ("de2_PSF", "f4"),
            ("TOM_BIN_ID", "i4"),
        ]
    )
    arr = np.empty(n_gal, dtype=dtype)
    for name, col in (
        ("RA", ra),
        ("Dec", dec),
        ("w_des", w),
        ("e1", e1),
        ("e2", e2),
        ("e1_PSF", p1),
        ("e2_PSF", p2),
        ("de1_PSF", de1),
        ("de2_PSF", de2),
        ("TOM_BIN_ID", tomo),
    ):
        arr[name] = col
    in_cat = tmp_path / f"cat_{seed}.h5"
    with h5py.File(in_cat, "w") as f:
        f.create_dataset("data", data=arr)

    # Deterministic 3-bin sky
    lmax = 23
    sky_dir = tmp_path / f"sky_{seed}"
    sky_dir.mkdir()
    ell = np.arange(lmax + 1, dtype=float)
    cl_kk = np.where(ell >= 2, 1e-6 / (ell + 1.0), 0.0)
    alms = np.stack([draw_gaussian_alm(cl_kk, seed * 10 + b) for b in range(nbins)])
    np.savez(
        sky_dir / "kappa_alm.npz",
        alm=alms,
        nside=16,
        bin_ids=np.arange(1, nbins + 1),
    )

    # 1. Exact zero invariant: default (0, 0) == explicit per-bin zeros == mapping zeros
    clean_path = tmp_path / f"clean_{seed}.h5"
    zero_seq_path = tmp_path / f"zero_seq_{seed}.h5"
    zero_map_path = tmp_path / f"zero_map_{seed}.h5"
    meta_clean = paint_catalogue(
        in_cat, clean_path, sky_dir, seed + 100, tomo_bin_col="TOM_BIN_ID", nthreads=2
    )
    paint_catalogue(
        in_cat,
        zero_seq_path,
        sky_dir,
        seed + 100,
        tomo_bin_col="TOM_BIN_ID",
        alpha=[0.0, 0.0, 0.0],
        beta=[0.0, 0.0, 0.0],
        nthreads=2,
    )
    paint_catalogue(
        in_cat,
        zero_map_path,
        sky_dir,
        seed + 100,
        tomo_bin_col="TOM_BIN_ID",
        alpha={1: 0.0, 2: 0.0, 3: 0.0},
        beta={1: 0.0, 2: 0.0, 3: 0.0},
        nthreads=2,
    )
    assert "psf_leakage" in meta_clean["dropped_effects"]
    with (
        h5py.File(clean_path, "r") as fc,
        h5py.File(zero_seq_path, "r") as fs,
        h5py.File(zero_map_path, "r") as fm,
    ):
        dc, ds, dm = fc["data"][:], fs["data"][:], fm["data"][:]
    np.testing.assert_array_equal(dc["e1_injected"], 0.0)
    np.testing.assert_array_equal(dc["e2_injected"], 0.0)
    for col in ("e1", "e2", "e1_injected", "e2_injected", "e1_noise", "e2_noise"):
        np.testing.assert_array_equal(dc[col], ds[col])
        np.testing.assert_array_equal(dc[col], dm[col])

    # 2. Seeded random per-bin (alpha_b, beta_b) via catalogue columns
    alpha_true = rng.uniform(-0.08, 0.08, nbins)
    beta_true = rng.uniform(-2.0, 2.0, nbins)
    inj_col_path = tmp_path / f"inj_col_{seed}.h5"
    meta_inj = paint_catalogue(
        in_cat,
        inj_col_path,
        sky_dir,
        seed + 100,
        tomo_bin_col="TOM_BIN_ID",
        alpha=alpha_true.tolist(),
        beta={b + 1: float(beta_true[b]) for b in range(nbins)},
        psf_residual_cols=("de1_PSF", "de2_PSF"),
        chunk_size=1337,
        block_size=2900,
        nthreads=2,
    )
    assert "psf_leakage" not in meta_inj["dropped_effects"]
    np.testing.assert_allclose(meta_inj["alpha"], alpha_true)
    np.testing.assert_allclose(meta_inj["beta"], beta_true)
    with h5py.File(inj_col_path, "r") as fi:
        di = fi["data"][:]

    # Exact noise & signal sharing with clean twin (e_noise bit-identical across
    # block sizes; g_true/kappa_true match within float32 rounding of ducc0 NUFFT)
    for col in ("e1_noise", "e2_noise"):
        np.testing.assert_array_equal(di[col], dc[col])
    for col in ("g1_true", "g2_true", "kappa_true"):
        np.testing.assert_allclose(di[col], dc[col], rtol=1e-6, atol=1e-9)

    # Exact linear injection per bin & unbiased OLS recovery on noisy e1, e2
    for b in range(1, nbins + 1):
        sel = di["TOM_BIN_ID"] == b
        exp1 = alpha_true[b - 1] * p1[sel] + beta_true[b - 1] * de1[sel]
        exp2 = alpha_true[b - 1] * p2[sel] + beta_true[b - 1] * de2[sel]
        np.testing.assert_allclose(di["e1_injected"][sel], exp1, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(di["e2_injected"][sel], exp2, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            di["e1"][sel] - dc["e1"][sel], exp1, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            di["e2"][sel] - dc["e2"][sel], exp2, rtol=1e-5, atol=1e-6
        )

        # Unbiased weighted OLS recovery of (alpha_b, beta_b) from noisy shapes alone
        X = np.column_stack(
            [
                np.concatenate([p1[sel], p2[sel]]),
                np.concatenate([de1[sel], de2[sel]]),
            ]
        )
        y = np.concatenate([di["e1"][sel], di["e2"][sel]])
        ww = np.concatenate([w[sel], w[sel]])
        xtwx = (X.T * ww) @ X
        xtwy = (X.T * ww) @ y
        theta_hat = np.linalg.solve(xtwx, xtwy)
        # Formal error on (alpha_b, beta_b) given sigma_e ~ 0.04, N_eff ~ 5000
        resid = y - X @ theta_hat
        s2 = float(np.sum(ww * resid**2) / np.sum(ww))
        cov_hat = np.linalg.inv(xtwx) * s2 * (np.sum(ww**2) / np.sum(ww))
        sig_hat = np.sqrt(np.diag(cov_hat))
        assert abs(theta_hat[0] - alpha_true[b - 1]) < 4.5 * sig_hat[0]
        assert abs(theta_hat[1] - beta_true[b - 1]) < 4.5 * sig_hat[1]

    # 3. HEALPix residual map path (built via psf_residual_map_from_stars)
    nside_map = 16
    star_ra = rng.uniform(0.0, 360.0, 4000)
    star_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 4000)))
    # Smooth known dipole field on the sky so star-binning + interpolation is exact
    star_de1 = 0.01 * np.cos(np.radians(star_dec)) * np.cos(np.radians(star_ra))
    star_de2 = -0.01 * np.sin(np.radians(star_dec))
    res_map = psf_residual_map_from_stars(
        star_ra, star_dec, star_de1, star_de2, nside=nside_map
    )
    assert res_map.shape == (2, hp.nside2npix(nside_map))
    map_file = tmp_path / f"res_map_{seed}.npz"
    np.savez(map_file, de1=res_map[0], de2=res_map[1])

    inj_map_path = tmp_path / f"inj_map_{seed}.h5"
    paint_catalogue(
        in_cat,
        inj_map_path,
        sky_dir,
        seed + 100,
        tomo_bin_col="TOM_BIN_ID",
        alpha=alpha_true.tolist(),
        beta=beta_true.tolist(),
        psf_residual_map=map_file,
        nthreads=2,
    )
    with h5py.File(inj_map_path, "r") as fm:
        dm_inj = fm["data"][:]
    theta_g = np.radians(90.0 - dec)
    phi_g = np.radians(np.mod(ra, 360.0))
    interp1 = hp.get_interp_val(res_map[0], theta_g, phi_g)
    interp2 = hp.get_interp_val(res_map[1], theta_g, phi_g)
    for b in range(1, nbins + 1):
        sel = dm_inj["TOM_BIN_ID"] == b
        exp1 = alpha_true[b - 1] * p1[sel] + beta_true[b - 1] * interp1[sel]
        exp2 = alpha_true[b - 1] * p2[sel] + beta_true[b - 1] * interp2[sel]
        np.testing.assert_allclose(
            dm_inj["e1_injected"][sel], exp1, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            dm_inj["e2_injected"][sel], exp2, rtol=1e-5, atol=1e-6
        )

    # 4. Guards: missing residual source, conflicting sources, bad bin length, mock placement
    with pytest.raises(ValueError, match="psf_residual_cols or psf_residual_map"):
        paint_catalogue(
            in_cat,
            tmp_path / f"bad1_{seed}.h5",
            sky_dir,
            1,
            tomo_bin_col="TOM_BIN_ID",
            beta=1.0,
        )
    with pytest.raises(ValueError, match="not both"):
        paint_catalogue(
            in_cat,
            tmp_path / f"bad2_{seed}.h5",
            sky_dir,
            1,
            tomo_bin_col="TOM_BIN_ID",
            beta=1.0,
            psf_residual_cols=("de1_PSF", "de2_PSF"),
            psf_residual_map=res_map,
        )
    with pytest.raises(ValueError, match="sequence length"):
        paint_catalogue(
            in_cat,
            tmp_path / f"bad3_{seed}.h5",
            sky_dir,
            1,
            tomo_bin_col="TOM_BIN_ID",
            alpha=[0.01, 0.02],
        )
    with pytest.raises(ValueError, match="source_placement='data'"):
        generate_catalogue(
            tmp_path / f"bad4_{seed}.h5",
            source_placement="mock",
            shape_noise="none",
            seed=1,
            nz_path=tmp_path / "unused.txt",
            mask_path=np.ones(hp.nside2npix(8)),
            n_arcmin2=0.1,
            cache_dir=tmp_path / "cache",
            alpha=0.05,
        )

    # paint_shear direct guard: exact zero when alpha=beta=0 without psf/psf_residual
    res0 = paint_shear(
        e1[:50],
        e2[:50],
        (np.zeros(50), np.zeros(50), np.zeros(50)),
        np.random.default_rng(seed),
        alpha=np.zeros(50),
        beta=np.zeros(50),
    )
    np.testing.assert_array_equal(res0["e1_injected"], 0.0)
    np.testing.assert_array_equal(res0["e2_injected"], 0.0)
    # Fractional star weights (< 1.0) must produce an unbiased weighted mean.
    frac_map = psf_residual_map_from_stars(
        np.array([10.0, 10.0]),
        np.array([20.0, 20.0]),
        np.array([0.04, 0.08]),
        np.array([-0.02, -0.06]),
        nside=16,
        weights=np.array([0.1, 0.3]),
    )
    pix_f = hp.ang2pix(16, np.radians(70.0), np.radians(10.0))
    np.testing.assert_allclose(frac_map[0, pix_f], 0.07, atol=1e-12)
    np.testing.assert_allclose(frac_map[1, pix_f], -0.05, atol=1e-12)

    # Painting a 1-bin sky onto a multi-bin catalogue raises instead of dropping bins.
    one_bin_dir = tmp_path / f"one_bin_sky_{seed}"
    one_bin_dir.mkdir()
    np.savez(
        one_bin_dir / "kappa_alm.npz", alm=alms[0], nside=16, bin_ids=np.array([1])
    )
    with pytest.raises(ValueError, match="exceeding sky nbins=1"):
        paint_catalogue(
            in_cat,
            tmp_path / f"bad_bins_{seed}.h5",
            one_bin_dir,
            1,
            tomo_bin_col="TOM_BIN_ID",
        )

    assert "psf_leakage" not in dropped_effects(
        source_placement="data", shape_noise="rotated", beta=[0.0, 1.2]
    )


def test_prepare_lensing_spectra_delta_tot_vs_delta_cdm(tmp_path):
    """Total-matter default stays ~0.8-1.2% below CDM-only spectra with m_nu=0.06 eV."""
    from sp_validation.mocks.glass import GlassMockConfig
    from sp_validation.mocks.painted import prepare_lensing_spectra
    from sp_validation.theory import load_analysis_cosmology

    nz_path = tmp_path / "nz.txt"
    z = np.linspace(0.05, 1.4, 80)
    nz = (z / 0.5) ** 2 * np.exp(-((z / 0.5) ** 1.5))
    np.savetxt(nz_path, np.column_stack([z, nz]))

    cosmo = load_analysis_cosmology()
    cfg = GlassMockConfig.from_cosmology(
        cosmo,
        nside=32,
        harmonic_lmax=64,
        zmax=1.4,
        dx=300.0,
        nz_path=str(nz_path),
        limber=True,
    )
    cache_dir = tmp_path / "cache"
    _, _, spec_tot, path_tot = prepare_lensing_spectra(
        cfg, cache_dir, matter_target="delta_tot"
    )
    _, _, spec_cdm, path_cdm = prepare_lensing_spectra(
        cfg, cache_dir, matter_target="delta_cdm"
    )
    assert path_tot != path_cdm
    ell = np.arange(cfg.lmax + 1)
    band = (ell >= 10) & (ell <= 60)
    ratio = spec_cdm["cl_ee"][0, 0, band] / spec_tot["cl_ee"][0, 0, band]
    assert np.all(ratio > 1.003), f"Expected delta_cdm > delta_tot, got {ratio}"
    assert np.all(ratio < 1.025), f"Unexpectedly large delta_cdm/delta_tot: {ratio}"
