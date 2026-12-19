"""Unit and end-to-end consistency tests for the 3x2pt redshift pipeline forward simulation.

Verifies:
1. Survey geometry, stratified randoms, and zero-point injection invariants.
2. Physical 5-band SED colour-redshift tracks, template photo-z, and outlier confusion.
3. SOM direct calibration unbiasedness on baseline & expected shift under spec-z incompleteness.
4. Joint SOM + clustering-z combination rescuing a biased SOM and flagging tension via chi2/PTE.
5. Clustering-z matter kernel consistency under the lightcone harmonic band limit.
6. End-to-end catalogue -> n(z) -> 3x2pt SACC -> CLOE-JAX likelihood consistency.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

# Allow running pytest directly on this file without installing papers/
_ROOT_3X2PT = Path(__file__).resolve().parent.parent
if str(_ROOT_3X2PT) not in sys.path:
    sys.path.insert(0, str(_ROOT_3X2PT))

from nz_sim.calibration import (  # noqa: E402
    build_wz_slices,
    combine_som_and_wz,
    common_z_grid,
    compute_matter_kernel,
    nz_mean_std,
    slice_matrix,
    som_calibrate_sample,
    true_nz_from_catalogue,
)
from nz_sim.catalogues import (  # noqa: E402
    DEFAULT_SOURCE_ZPHOT_EDGES,
    _generate_spec_calibrator,
)
from nz_sim.config import INJECTIONS, SimConfig  # noqa: E402
from nz_sim.geometry import build_geometry, write_survey_footprint_and_randoms  # noqa: E402
from nz_sim.sed import (  # noqa: E402
    SEDModel,
    apply_outlier_colour_confusion,
    lens_dndz_pdf,
    sample_lens_properties,
    sample_source_properties,
)


def test_geometry_and_randoms_consistency(tmp_path):
    """Footprint hits ~4,150 deg^2, stratified randoms have zero holes, and ZP injection behaves cleanly."""
    from sp_validation.cloe.survey import Survey

    cfg = SimConfig(nside_mask=128, nside_prop=64)
    geom_base = build_geometry(cfg, INJECTIONS["baseline"])
    geom_zp = build_geometry(cfg, INJECTIONS["inj2_depth_zp_gradient"])

    assert 3900.0 < geom_base.area_deg2 < 4400.0
    assert np.allclose(geom_base.zp_offset, 0.0)
    assert np.max(np.abs(geom_zp.zp_offset)) > 0.04

    fp = tmp_path / "footprint.fits"
    ran = tmp_path / "randoms.npz"
    info = write_survey_footprint_and_randoms(geom_base, fp, ran, per_pix_cov=2)
    assert 0.80 < info["dr9n_frac"] < 0.92
    assert 0.08 < info["dr10s_frac"] < 0.20

    # Verify Survey.lens_footprint() matches geom.footprint identically (zero Poisson holes)
    z = common_z_grid(cfg)
    nz_s = tmp_path / "nz_s.txt"
    nz_l = tmp_path / "nz_l.txt"
    dummy_s = np.column_stack(
        [z] + [np.exp(-0.5 * ((z - 0.3 * (i + 1)) / 0.1) ** 2) for i in range(4)]
    )
    dummy_l = np.column_stack(
        [z] + [np.exp(-0.5 * ((z - 0.1 * (i + 1)) / 0.04) ** 2) for i in range(5)]
    )
    np.savetxt(nz_s, dummy_s)
    np.savetxt(nz_l, dummy_l)
    surv_json = tmp_path / "survey.json"
    import json

    surv_json.write_text(
        json.dumps(
            {
                "samples": {
                    f"bin{i + 1}": {"n_eff": 1.0, "sigma_e_per_component": 0.27}
                    for i in range(4)
                }
            }
        )
    )
    rec = cfg.build_survey_recipe(
        source_nz_path=nz_s,
        lens_nz_path=nz_l,
        source_survey_path=surv_json,
        footprint_path=fp,
        lens_randoms_path=ran,
        area_deg2=geom_base.area_deg2,
        lens_counts=[1000] * 5,
    )
    rec_path = tmp_path / "recipe.yaml"
    rec_path.write_text(yaml.safe_dump(rec))
    survey = Survey.load(rec_path)
    lf = survey.lens_footprint()
    assert np.all((lf > 0) == (geom_base.footprint > 0))
    assert np.isclose(np.sum(lf), np.sum(geom_base.footprint), rtol=1e-2)


def test_sed_photometry_photoz_and_outliers():
    """SED colours evolve realistically, template photo-z recovers z, and Inj 5 injects real outliers."""
    sed = SEDModel.build()
    rng = np.random.default_rng(123)

    # Check 4000 A break shifts g-r redward from z=0.1 to z=0.45 for elliptical template
    iz1 = int(np.argmin(np.abs(sed.z_table - 0.10)))
    iz2 = int(np.argmin(np.abs(sed.z_table - 0.45)))
    gr_z01 = float(sed.colors_rel_r[iz1, 0, 0, 1])  # g - r
    gr_z045 = float(sed.colors_rel_r[iz2, 0, 0, 1])
    assert gr_z045 > gr_z01 + 0.5

    # Baseline template photo-z recovery on lenses
    zl_grid = np.linspace(0.05, 0.55, 400)
    pl = lens_dndz_pdf(zl_grid)
    pl /= pl.sum()
    zl = rng.choice(zl_grid, 8000, p=pl).astype(np.float32)
    tl, el, mrl = sample_lens_properties(zl, rng)
    m_true = sed.true_magnitudes(zl, tl, el, mrl, rng, intrinsic_scatter=0.015)
    depth = np.tile([23.8, 24.7, 24.4, 24.0, 23.4], (len(zl), 1)).astype(np.float32)
    m_obs, m_err, _ = sed.observe_photometry(m_true, depth, np.zeros_like(depth), rng)
    zp = sed.estimate_photoz(m_obs, m_err, is_lens=True)
    nmad = float(1.4826 * np.median(np.abs(zp - zl) / (1.0 + zl)))
    assert nmad < 0.05
    assert abs(float(np.median(zp - zl))) < 0.025

    # Injection 5 outlier confusion creates high-z interlopers inside low-z photo-z bins
    z_hi = rng.uniform(0.98, 1.45, 2000).astype(np.float32)
    ts, es, mrs, _ = sample_source_properties(
        z_hi, rng, INJECTIONS["inj5_photoz_outliers"]
    )
    z_sed, mrs_out, flag = apply_outlier_colour_confusion(
        z_hi,
        mrs,
        ts,
        rng,
        INJECTIONS["inj5_photoz_outliers"],
        is_lens=False,
        is_spec_cal=False,
    )
    assert np.mean(flag) > 0.10
    assert np.mean(z_sed[flag]) < 0.45


def test_som_unbiased_on_baseline_and_biased_under_inj1():
    """SOM direct calibration recovers true <z> on baseline and shifts low under spec-z incompleteness."""
    cfg = SimConfig(som_side=25, som_epochs=25)
    z_grid = common_z_grid(cfg)
    sed = SEDModel.build()
    rng = np.random.default_rng(7)

    # Generate clean wide sample and clean vs incomplete deep spec-z calibrators
    wide_base = _generate_spec_calibrator(
        sed,
        cfg,
        INJECTIONS["baseline"],
        rng,
        is_lens=False,
        n_target=30_000,
        z_phot_edges=DEFAULT_SOURCE_ZPHOT_EDGES,
    )
    wide_base["z_true"] = wide_base["z_spec"]
    cal_base = _generate_spec_calibrator(
        sed,
        cfg,
        INJECTIONS["baseline"],
        rng,
        is_lens=False,
        n_target=20_000,
        z_phot_edges=DEFAULT_SOURCE_ZPHOT_EDGES,
    )
    cal_inj1 = _generate_spec_calibrator(
        sed,
        cfg,
        INJECTIONS["inj1_specz_incompleteness"],
        rng,
        is_lens=False,
        n_target=20_000,
        z_phot_edges=DEFAULT_SOURCE_ZPHOT_EDGES,
    )

    nz_true = true_nz_from_catalogue(wide_base, 4, z_grid)
    som_clean = som_calibrate_sample(
        wide_base, cal_base, 4, z_grid, side=25, epochs=25, n_boot=50, seed=11
    )
    som_inc = som_calibrate_sample(
        wide_base, cal_inj1, 4, z_grid, side=25, epochs=25, n_boot=50, seed=11
    )

    # On clean baseline, SOM recovers <z> to < 0.015 in every bin
    for b in range(4):
        mt, _ = nz_mean_std(z_grid, nz_true[b])
        ms_c, _ = nz_mean_std(z_grid, som_clean["nz"][b])
        assert abs(ms_c - mt) < 0.015, f"Baseline SOM bin {b}: {ms_c:.4f} vs {mt:.4f}"

    # Under spec-z incompleteness, high-z bins 3 & 4 shift significantly LOW
    mt3, _ = nz_mean_std(z_grid, nz_true[2])
    mt4, _ = nz_mean_std(z_grid, nz_true[3])
    ms3_i, _ = nz_mean_std(z_grid, som_inc["nz"][2])
    ms4_i, _ = nz_mean_std(z_grid, som_inc["nz"][3])
    assert (ms3_i - mt3) < -0.02 or (ms4_i - mt4) < -0.03


def test_combine_som_and_wz_rescues_biased_som():
    """Known-answer test: clustering-z flags a -0.06 biased SOM (PTE << 0.01) and rescues <z>."""
    cfg = SimConfig()
    z_grid = common_z_grid(cfg)
    z_lo, z_hi = build_wz_slices()
    z_mid = 0.5 * (z_lo + z_hi)
    S = slice_matrix(z_grid, z_lo, z_hi)

    # True n(z): 4 bins; biased SOM shifted by -0.06 in bins 3 & 4
    centers_true = [0.30, 0.48, 0.70, 0.96]
    widths = [0.10, 0.11, 0.12, 0.16]
    biases_som = [0.0, -0.01, -0.055, -0.070]
    nz_true = np.zeros((4, len(z_grid)))
    nz_som = np.zeros((4, len(z_grid)))
    for b in range(4):
        nt = np.exp(-0.5 * ((z_grid - centers_true[b]) / widths[b]) ** 2)
        ns = np.exp(
            -0.5 * ((z_grid - (centers_true[b] + biases_som[b])) / widths[b]) ** 2
        )
        nz_true[b] = nt / np.trapezoid(nt, z_grid)
        nz_som[b] = ns / np.trapezoid(ns, z_grid)

    rng = np.random.default_rng(42)
    n_patch = 64
    sigma_y = 0.03
    nb, nb_jk, cov_nb = {}, {}, {}
    for b in range(4):
        y_true = 1.2 * (S @ nz_true[b])
        y_obs = y_true + rng.normal(0.0, sigma_y, len(z_mid))
        nb[f"l{b}"] = y_obs
        cov_nb[f"l{b}"] = np.eye(len(z_mid)) * (sigma_y**2)
        nb_jk[f"l{b}"] = y_obs[None, :] + rng.normal(
            0.0, sigma_y / np.sqrt(n_patch - 1), (n_patch, len(z_mid))
        )

    som_res = dict(
        nz=nz_som, mean_z=np.array([c + d for c, d in zip(centers_true, biases_som)])
    )
    wz_res = dict(
        z_lo=z_lo,
        z_hi=z_hi,
        z_mid=z_mid,
        valid=np.ones(len(z_mid), dtype=bool),
        n_patch=n_patch,
        nb=nb,
        nb_jk=nb_jk,
        cov_nb=cov_nb,
    )
    comb = combine_som_and_wz(
        z_grid,
        som_res,
        wz_res,
        is_lens=False,
        alpha_prior=(0.0, 0.8),
        n_draws=2000,
        seed=9,
    )

    # Bin 3 & 4 biased SOM should be flagged by som_vs_wz_pte < 0.01 and rescued to within 0.015 of truth!
    assert comb["som_vs_wz_pte"][2] < 0.01
    assert comb["som_vs_wz_pte"][3] < 0.01
    for b in range(4):
        mt, _ = nz_mean_std(z_grid, nz_true[b])
        mc = comb["mean_z_comb"][b]
        assert abs(mc - mt) < 0.015, f"Rescued bin {b}: comb={mc:.4f} vs truth={mt:.4f}"


def test_matter_kernel_bandlimit_agreement():
    """On r_p in [3.0, 24] Mpc/h, lmax=2600 band-limited M(z) tracks full M(z) within < 5%."""
    cfg = SimConfig()
    z_lo = np.array([0.10, 0.30, 0.60, 1.00, 1.50])
    z_hi = z_lo + 0.02
    r_edges = np.geomspace(cfg.wz_rmin_mpch, cfg.wz_rmax_mpch, cfg.wz_n_rbins + 1)
    m_lim = compute_matter_kernel(cfg, z_lo, z_hi, r_edges, lmax_cut=cfg.lmax)
    m_full = compute_matter_kernel(cfg, z_lo, z_hi, r_edges, lmax_cut=None)
    assert np.all(m_lim > 0) and np.all(m_full > 0)
    rel_diff = np.abs(m_lim - m_full) / m_full
    assert np.all(rel_diff < 0.05), f"Band-limit diff exceeded 5%: {rel_diff}"


def test_cloe_theory_as_data_chi2_zero(tmp_path):
    """Verify noiseless SACC built by our survey config yields chi2 == 0 at truth in CLOE-JAX."""
    from nz_sim.pipeline import FAMILIES_3X2PT, compute_fisher, write_nz_table
    from sp_validation import blinding, cloe, sacc_io
    from sp_validation.cloe.survey import Survey

    cfg = SimConfig(nside_mask=64, nside_prop=32, lmax=2000, ell_max=1600, n_bands=20)
    geom = build_geometry(cfg, INJECTIONS["baseline"])
    fp = tmp_path / "fp.fits"
    ran = tmp_path / "ran.npz"
    write_survey_footprint_and_randoms(geom, fp, ran, per_pix_cov=1)

    z = common_z_grid(cfg)
    nz_s = np.stack(
        [np.exp(-0.5 * ((z - m) / 0.12) ** 2) for m in (0.30, 0.46, 0.66, 0.94)]
    )
    nz_l = np.stack(
        [np.exp(-0.5 * ((z - m) / 0.04) ** 2) for m in (0.11, 0.20, 0.30, 0.40, 0.49)]
    )
    nz_s = nz_s / np.trapezoid(nz_s, z, axis=1)[:, None]
    nz_l = nz_l / np.trapezoid(nz_l, z, axis=1)[:, None]
    ps, pl = tmp_path / "nz_s.txt", tmp_path / "nz_l.txt"
    write_nz_table(ps, z, nz_s)
    write_nz_table(pl, z, nz_l)

    import json

    sj = tmp_path / "survey.json"
    sj.write_text(
        json.dumps(
            {
                "samples": {
                    f"bin{i + 1}": {"n_eff": 1.0, "sigma_e_per_component": 0.27}
                    for i in range(4)
                }
            }
        )
    )
    rec = cfg.build_survey_recipe(
        source_nz_path=ps,
        lens_nz_path=pl,
        source_survey_path=sj,
        footprint_path=fp,
        lens_randoms_path=ran,
        area_deg2=geom.area_deg2,
        lens_counts=[1_000_000] * 5,
    )
    rp = tmp_path / "recipe.yaml"
    rp.write_text(yaml.safe_dump(rec))
    survey = Survey.load(rp)

    labels = [tuple(map(survey.label, p)) for p in survey.pairs]
    nz_dict = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
    cl, derived = cloe.predict_cl(
        survey.truth,
        labels,
        nz_dict,
        survey["lmax"],
        ia_z_pivot=survey["probe"]["ia_z_pivot"],
        magnification=survey["probe"]["magnification"],
        engine=survey["probe"]["engine"],
    )
    assert 0.80 < float(derived["S8"]) < 0.87
    assert 0.30 < float(derived["Omega_m"]) < 0.34

    # Identity bandpower binning operator -> noiseless SACC -> chi2 at truth MUST be ~0
    op = np.broadcast_to(
        survey.binning[None, :, :], (len(survey.pairs),) + survey.binning.shape
    ).copy()
    bands = np.einsum("pbl,pl->pb", op, cl)
    n_pts = bands.size
    cov = np.eye(n_pts) * 1e-12
    s = survey.sacc(bands, op, cov, {"origin": "unit test"})
    sacc_p = tmp_path / "test.sacc"
    sacc_io.save(s, sacc_p, blind=blinding.NONE)
    s_loaded = sacc_io.load(sacc_p, blind="none")
    fish = compute_fisher(survey, s_loaded, "first", FAMILIES_3X2PT)
    assert fish["chi2_at_truth"] < 1e-8
    assert fish["bands"] > 50
    assert fish["S8"] > 0 and fish["Omega_m"] > 0


def test_extract_jackknife_counts_matches_treecorr() -> None:
    """Exact delete-one-patch counts from corr.results match TreeCorr's jackknife cov."""
    import treecorr

    from nz_sim.calibration import (
        _combine_dp_xi,
        _combine_ls_xi,
        extract_jackknife_counts,
    )

    rng = np.random.default_rng(7)
    n_p = 12
    ra_r = rng.uniform(120.0, 140.0, 4000)
    dec_r = rng.uniform(25.0, 45.0, 4000)
    ra_d = rng.uniform(120.0, 140.0, 1500)
    dec_d = rng.uniform(25.0, 45.0, 1500)
    ra_u = rng.uniform(120.0, 140.0, 2500)
    dec_u = rng.uniform(25.0, 45.0, 2500)
    centers = treecorr.Catalog(
        ra=ra_r,
        dec=dec_r,
        ra_units="deg",
        dec_units="deg",
        npatch=n_p,
        kmeans_alt=True,
        rng=rng,
    ).patch_centers

    D = treecorr.Catalog(
        ra=ra_d, dec=dec_d, ra_units="deg", dec_units="deg", patch_centers=centers
    )
    R = treecorr.Catalog(
        ra=ra_r, dec=dec_r, ra_units="deg", dec_units="deg", patch_centers=centers
    )
    U = treecorr.Catalog(
        ra=ra_u, dec=dec_u, ra_units="deg", dec_units="deg", patch_centers=centers
    )
    kw = dict(
        min_sep=10.0,
        max_sep=120.0,
        nbins=4,
        sep_units="arcmin",
        bin_slop=0.2,
        var_method="jackknife",
        num_threads=1,
    )
    dd, dr, rr = (treecorr.NNCorrelation(**kw) for _ in range(3))
    dd.process(D)
    dr.process(D, R)
    rr.process(R)
    dd.calculateXi(rr=rr, dr=dr)

    ud, ur = treecorr.NNCorrelation(**kw), treecorr.NNCorrelation(**kw)
    ud.process(U, D)
    ur.process(U, R)
    ud.calculateXi(rr=ur)

    dd_w, dd_t, dd_jk, ddt_jk = extract_jackknife_counts(dd, n_p, 4)
    dr_w, dr_t, dr_jk, drt_jk = extract_jackknife_counts(dr, n_p, 4)
    rr_w, rr_t, rr_jk, rrt_jk = extract_jackknife_counts(rr, n_p, 4)
    xi_ls = _combine_ls_xi(dd_w, dd_t, dr_w, dr_t, rr_w, rr_t)
    xi_ls_jk = _combine_ls_xi(dd_jk, ddt_jk, dr_jk, drt_jk, rr_jk, rrt_jk)
    assert np.allclose(xi_ls, dd.xi, rtol=1e-10, atol=1e-12)
    dy = xi_ls_jk - xi_ls_jk.mean(axis=0, keepdims=True)
    cov_ls = ((n_p - 1.0) / n_p) * (dy.T @ dy)
    assert np.allclose(cov_ls, dd.cov, rtol=1e-6, atol=1e-12)

    ud_w, ud_t, ud_jk, udt_jk = extract_jackknife_counts(ud, n_p, 4)
    ur_w, ur_t, ur_jk, urt_jk = extract_jackknife_counts(ur, n_p, 4)
    xi_dp = _combine_dp_xi(ud_w, ud_t, ur_w, ur_t)
    xi_dp_jk = _combine_dp_xi(ud_jk, udt_jk, ur_jk, urt_jk)
    assert np.allclose(xi_dp, ud.xi, rtol=1e-10, atol=1e-12)
    dy2 = xi_dp_jk - xi_dp_jk.mean(axis=0, keepdims=True)
    cov_dp = ((n_p - 1.0) / n_p) * (dy2.T @ dy2)
    assert np.allclose(cov_dp, ud.cov, rtol=1e-6, atol=1e-12)


def test_clustering_calibrate_all_runs() -> None:
    """End-to-end smoke test of clustering_calibrate_all verifying shapes and finite JK cov."""
    from nz_sim.calibration import clustering_calibrate_all

    rng = np.random.default_rng(19)
    cfg = SimConfig(wz_npatch=12, wz_n_rbins=4)
    n_u = 3000
    sources = dict(
        ra=rng.uniform(130.0, 160.0, n_u),
        dec=rng.uniform(30.0, 50.0, n_u),
        w=np.ones(n_u, dtype=np.float32),
        bin=rng.integers(0, cfg.n_source_bins, n_u, dtype=np.int8),
    )
    lenses = dict(
        ra=rng.uniform(130.0, 160.0, n_u),
        dec=rng.uniform(30.0, 50.0, n_u),
        w=np.ones(n_u, dtype=np.float32),
        bin=rng.integers(0, len(cfg.lens_bias), n_u, dtype=np.int8),
    )
    # Place DESI points in 5 narrow slices (z in 0.2..0.3) so 5 slices are valid != 9 samples
    desi_ref = dict(
        ra=rng.uniform(130.0, 160.0, 2000),
        dec=rng.uniform(30.0, 50.0, 2000),
        z=rng.uniform(0.20, 0.30, 2000).astype(np.float32),
        w=np.ones(2000, dtype=np.float32),
    )
    desi_ran = dict(
        ra=rng.uniform(130.0, 160.0, 6000),
        dec=rng.uniform(30.0, 50.0, 6000),
        z=rng.uniform(0.20, 0.30, 6000).astype(np.float32),
        w=np.ones(6000, dtype=np.float32),
    )
    res = clustering_calibrate_all(
        cfg, sources, lenses, desi_ref, desi_ran, threads=1, seed=42
    )
    assert len(res["sample_names"]) == len(cfg.lens_bias) + cfg.n_source_bins
    for name in res["sample_names"]:
        assert np.all(np.isfinite(res["nb"][name]))
        assert np.all(np.isfinite(res["cov_nb"][name]))
        assert res["cov_nb"][name].shape == (len(res["z_mid"]), len(res["z_mid"]))


def test_tophat_shell_weights_non_uniform_and_zero_shell0() -> None:
    """Top-hat shell integration of parent dndz must put zero mass in z<0.02 and peak near z~0.3-0.5."""
    from nz_sim.config import ZNODES
    from nz_sim.sed import lens_dndz_pdf, source_dndz_pdf

    z_arr = np.asarray(ZNODES, dtype=np.float64)
    z_fine = np.linspace(0.0, float(z_arr[-1]), 8000)
    sp = source_dndz_pdf(z_fine)
    lp = lens_dndz_pdf(z_fine)
    sw = np.array(
        [
            float(
                np.sum(
                    np.interp(
                        0.5 * (np.linspace(a, b, 33)[:-1] + np.linspace(a, b, 33)[1:]),
                        z_fine,
                        sp,
                    )
                )
                * (b - a)
                / 32.0
            )
            for a, b in zip(z_arr[:-1], z_arr[1:])
        ]
    )
    lw = np.array(
        [
            float(
                np.sum(
                    np.interp(
                        0.5 * (np.linspace(a, b, 33)[:-1] + np.linspace(a, b, 33)[1:]),
                        z_fine,
                        lp,
                    )
                )
                * (b - a)
                / 32.0
            )
            for a, b in zip(z_arr[:-1], z_arr[1:])
        ]
    )
    assert sw[0] == 0.0 and lw[0] == 0.0
    dz = np.diff(z_arr)
    sw_dens = sw / dz
    assert sw_dens.max() / sw_dens[65] > 50.0
    assert (
        0.30 < 0.5 * (z_arr[np.argmax(sw_dens)] + z_arr[np.argmax(sw_dens) + 1]) < 0.65
    )
    lw_dens = lw / dz
    assert (
        0.20 < 0.5 * (z_arr[np.argmax(lw_dens)] + z_arr[np.argmax(lw_dens) + 1]) < 0.40
    )


def test_narcissus_lightcone_cache_and_streaming_shells(tmp_path) -> None:
    """nz_sim lightcone builds top-hat narcissus delta_tot cache and streams shells."""
    import pytest

    pytest.importorskip("camb")

    from nz_sim import lightcone

    cfg = SimConfig(nside_sim=16, lmax=24)
    tiny_znodes = (0.0, 0.2, 0.4, 0.7, 1.0)
    old_znodes = lightcone.ZNODES
    lightcone.ZNODES = tiny_znodes
    try:
        cache_path = tmp_path / "lc_cache.npz"
        # Cache file without a matching schema key is regenerated cleanly.
        np.savez(cache_path, cls=np.zeros((1,)))
        cache = lightcone.prepare_lightcone_cache(cfg, cache_path, processes=2)
        assert int(cache["schema"]) == lightcone.LIGHTCONE_CACHE_SCHEMA
        assert cache["cls"].shape == (4, 4, 25)
        assert cache["gls"].shape == (4, 4, 25)
        assert cache["lensing_matrix"].shape == (4, 4)

        shells = list(lightcone.iter_lightcone_shells(cfg, cache, seed=5, nthreads=1))
        assert len(shells) == 4
        s_idx, z_eff, delta_s, delta_alm, kappa_alm, sh_l, sh_ia = shells[-1]
        assert s_idx == 3
        assert 0.80 < z_eff < 0.90
        assert delta_s.shape == (12 * 16 * 16,)
        assert delta_alm.shape == kappa_alm.shape == sh_l.shape == sh_ia.shape
        assert np.all(np.isfinite(delta_s))
        assert np.all(np.isfinite(kappa_alm))
    finally:
        lightcone.ZNODES = old_znodes
