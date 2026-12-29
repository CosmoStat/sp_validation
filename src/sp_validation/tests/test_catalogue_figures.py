"""Unit tests for catalogue-paper diagnostic products and figure renderers."""

import json
from pathlib import Path

import healpy as hp
import numpy as np
import numpy.testing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sacc
import yaml

from sp_validation import response, sacc_io
from sp_validation.dashboard import catalogue_diagnostics as diag
from sp_validation.dashboard import catalogue_figures as figs
from sp_validation.dashboard import mean_shear as ms


def _write_hats(root: Path, table: pa.Table, order: int = 5, pix: int = 100):
    part = root / "dataset" / f"Norder={order}" / "Dir=0" / f"Npix={pix}.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, part)
    return root


def _make_synthetic_dataset(tmp_path: Path, per_image=False):
    """Create tiny synthetic HATS catalogues, footprint, snapshot, and weight table.

    With ``per_image`` as from detection on each metacal image: every ``NUMBER`` has
    a second row, which no cut keeps, ``NGMIX_SNR`` is the S/N, and the weight is
    ``w_score``."""
    rng = np.random.default_rng(7)
    n = 600
    ra = rng.uniform(160.0, 200.0, n)
    dec = rng.uniform(35.0, 55.0, n)
    tile_id = np.full(n, 200.250, dtype=np.float64)
    number = np.arange(1, n + 1, dtype=np.int32)
    flags = np.zeros(n, dtype=np.int16)
    flags[:30] = 4  # fail FLAGS <= 2
    m_star = np.zeros(n, dtype=bool)
    m_star[30:50] = True
    n_epoch = np.full(n, 3, dtype=np.int16)
    n_epoch[50:65] = 1
    mag = rng.uniform(19.0, 24.5, n)

    g1_ns = rng.normal(0.0, 0.2, n)
    g2_ns = rng.normal(0.0, 0.2, n)
    snr_ns = np.exp(rng.uniform(np.log(12.0), np.log(200.0), n))
    flux_err = np.ones(n, dtype=np.float64)
    flux_ns = snr_ns * flux_err
    t_psf = rng.uniform(0.12, 0.18, n)
    size_ratio = np.exp(rng.uniform(np.log(0.9), np.log(5.0), n))
    t_ns = size_ratio * t_psf
    mcal_flags = np.zeros(n, dtype=np.int32)
    mcal_flags[65:90] = 1

    cols = {
        "XWIN_WORLD": ra,
        "YWIN_WORLD": dec,
        "TILE_ID": tile_id,
        "NUMBER": number,
        "PRIMARY": np.ones(n, dtype=bool),
        "FLAGS": flags,
        "MASK_4_Stars": m_star,
        "MASK_8_Manual": np.zeros(n, dtype=bool),
        "MASK_1024_Maximask": np.zeros(n, dtype=bool),
        "MASK_64_r": np.zeros(n, dtype=bool),
        "N_EPOCH": n_epoch,
        "MAG_AUTO": mag,
        "NGMIX_MCAL_TYPES_FAIL": np.zeros(n, dtype=np.int32),
        "NGMIX_N_EPOCH": n_epoch,
        "NGMIX_G1_PSF_ORIG_NOSHEAR": rng.normal(0.0, 0.02, n),
        "NGMIX_G2_PSF_ORIG_NOSHEAR": rng.normal(0.0, 0.02, n),
        "NGMIX_T_PSF_ORIG_NOSHEAR": t_psf,
        "NGMIX_G1_ERR_NOSHEAR": np.full(n, 0.08, dtype=np.float64),
        "NGMIX_G2_ERR_NOSHEAR": np.full(n, 0.08, dtype=np.float64),
        "EXTINCTION": rng.uniform(0.01, 0.05, n),
        "MAG_GAAP_r": mag,
        "MAG_GAAP_i": mag - rng.uniform(0.1, 1.2, n),
    }
    for k in range(1, 13):
        cols[f"EXP_ID_{k}"] = np.full(n, 1000 + k, dtype=np.int64)
        cols[f"CCD_{k}"] = np.zeros(n, dtype=np.int64)
        cols[f"HSM_FLAG_PSF_{k}"] = np.zeros(n, dtype=np.int64)
    for b in diag.MAGLIM_BANDS:
        cols[f"MAG_LIM_{b}"] = rng.normal(26.5, 0.25, n)

    step = 0.01
    for br, sfx in response.SUFFIX.items():
        dg1 = step if br == "p1" else (-step if br == "m1" else 0.0)
        dg2 = step if br == "p2" else (-step if br == "m2" else 0.0)
        cols[f"NGMIX_FLAGS_{sfx}"] = mcal_flags
        cols[f"NGMIX_G1_{sfx}"] = g1_ns + 0.8 * dg1
        cols[f"NGMIX_G2_{sfx}"] = g2_ns + 0.8 * dg2
        cols[f"NGMIX_FLUX_{sfx}"] = flux_ns
        cols[f"NGMIX_FLUX_ERR_{sfx}"] = flux_err
        cols[f"NGMIX_T_{sfx}"] = t_ns
        cols[f"NGMIX_T_PSF_RECONV_{sfx}"] = t_psf

    if per_image:
        for sfx in response.SUFFIX.values():
            del cols[f"NGMIX_FLUX_{sfx}"], cols[f"NGMIX_FLUX_ERR_{sfx}"]
            cols[f"NGMIX_SNR_{sfx}"] = snr_ns
        cols["NGMIX_SLOT"] = np.zeros(n, dtype=np.int16)
        second = cols | dict(NGMIX_SLOT=cols["NGMIX_SLOT"] + 1, FLAGS=flags * 0 + 4)
        cols = {k: np.concatenate([v, second[k]]) for k, v in cols.items()}
    comp_dir = _write_hats(tmp_path / "comp", pa.table(cols))

    # Calibrated / tomographic subset (rows 90..n pass all cuts)
    keep = np.arange(90, n)
    cal_cols = {
        "RA": ra[keep],
        "Dec": dec[keep],
        "e1": g1_ns[keep] / 0.8,
        "e2": g2_ns[keep] / 0.8,
        "w_des": np.full(len(keep), 8.0, dtype=np.float64),
        "e1_PSF": cols["NGMIX_G1_PSF_ORIG_NOSHEAR"][keep],
        "e2_PSF": cols["NGMIX_G2_PSF_ORIG_NOSHEAR"][keep],
        "N_EPOCH": n_epoch[keep],
        "TOM_BIN_ID": ((np.arange(len(keep)) % 4) + 1).astype(np.int16),
        "TILE_ID": tile_id[keep],
        "NUMBER": number[keep],
    }
    if per_image:
        cal_cols["w_score"] = cal_cols.pop("w_des")
        cal_cols["NGMIX_SLOT"] = np.zeros(len(keep), dtype=np.int16)
    cal_dir = _write_hats(tmp_path / "cal", pa.table(cal_cols))

    # Stars (match some positions of comp + cover multiple CCDs & exposures)
    ns = 400
    s_idx = rng.choice(n, size=ns, replace=True)
    ccd = (np.arange(ns) % 40).astype(np.int32)
    x_pix = rng.uniform(50.0, 2000.0, ns)
    y_pix = rng.uniform(50.0, 4500.0, ns)
    x_fp, y_fp = diag.megacam_ccd_to_fp(ccd, x_pix, y_pix)
    exp_id = np.repeat(np.arange(1000, 1005, dtype=np.int64), ns // 5)
    # Give stars realistic RA/Dec around exposure centers AND match comp for color test
    star_ra = ra[s_idx]
    star_dec = dec[s_idx]
    t_s = rng.uniform(0.13, 0.16, ns)
    star_cols = {
        "RA": star_ra,
        "DEC": star_dec,
        "X": x_pix,
        "Y": y_pix,
        "CCD_NB": ccd,
        "EXPOSURE": exp_id,
        "MAG": rng.uniform(18.0, 21.8, ns),
        "HSM_G1_STAR": rng.normal(0.0, 0.02, ns),
        "HSM_G2_STAR": rng.normal(0.0, 0.02, ns),
        "HSM_T_STAR": t_s,
        "HSM_G1_PSF": rng.normal(0.0, 0.02, ns),
        "HSM_G2_PSF": rng.normal(0.0, 0.02, ns),
        "HSM_T_PSF": t_s * (1.0 + rng.normal(0.0, 0.004, ns)),
        "HSM_FLAG_STAR": np.zeros(ns, dtype=np.int16),
        "HSM_FLAG_PSF": np.zeros(ns, dtype=np.int16),
    }
    stars_dir = _write_hats(tmp_path / "stars", pa.table(star_cols))

    # Snapshot manifest
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    (snap_dir / "MANIFEST.json").write_text(
        json.dumps({"status": "complete", "tiles": {"200.250": {"objects": n}}})
    )

    # Footprint map (nside 64 for fast unit tests)
    nside = 64
    fp = np.zeros(hp.nside2npix(nside), dtype=np.uint8)
    fp[hp.ang2pix(nside, ra, dec, lonlat=True)] = 1
    fp_path = tmp_path / "footprint.fits"
    hp.write_map(str(fp_path), fp, overwrite=True)

    # Weight table
    cuts = response.Cuts(10.0, 500.0, 0.707, 9.0, False)
    edges = response.table_edges(cuts, 6)
    wt = response.unit_table(edges)
    wt_path = tmp_path / "des_weights.fits"
    response.write_table(wt_path, wt)

    # Config path in repo
    cfg_path = (
        Path(__file__).resolve().parents[3]
        / "config"
        / "calibration"
        / "mask_v2.0.yaml"
    )
    if per_image:
        selection = yaml.safe_load(cfg_path.read_text())
        selection["metacal"]["gal_snr"] = "NGMIX_SNR"
        selection["dat"] = [
            cut
            for cut in selection["dat"]
            if cut["col_name"] != "NGMIX_MCAL_TYPES_FAIL"
        ]
        cfg_path = tmp_path / "selection.yaml"
        cfg_path.write_text(yaml.safe_dump(selection))
        (cal_dir / "hats.properties").write_text('calibration={"weights":"score"}\n')
    return {
        "comp": comp_dir,
        "cal": cal_dir,
        "stars": stars_dir,
        "snap": snap_dir,
        "fp": fp_path,
        "wt": wt_path,
        "cfg": cfg_path,
        "n_selected": len(keep),
    }


def _make_synthetic_leakage_and_dv(tmp_path: Path):
    """A two-bin leakage fit with its inputs, and a tomographic data vector."""
    rng = np.random.default_rng(5)
    theta = np.geomspace(1.5, 200.0, 8)
    inputs, fits = {}, {}
    names = ["alpha", "beta", "eta", "c1", "c2"]
    for b, par in enumerate([(0.02, 1.0, 0.5, 1e-5, 0), (-0.01, 0.9, -0.4, 0, 1e-5)]):
        design = rng.normal(scale=1e-5, size=(24, 5))
        root = rng.normal(size=(3, 3, 8))
        record = {
            "tau": design @ par,
            "design": design,
            "v0": np.eye(24) * 1e-12,
            "w": np.zeros((3, 3, 24, 24)),
            "m_cen": 1e-5 * (root + root.transpose(1, 0, 2)),
        }
        inputs |= {f"bin{b + 1}__{key}": value for key, value in record.items()}
        fits[f"bin{b + 1}"] = {
            **dict(zip(names, par)),
            **{f"sigma_{name}": 0.01 for name in names},
            "params": names,
            "cov": (1e-4 * np.eye(5)).tolist(),
            "pte": 0.4,
            "theta": theta.tolist(),
            "xi_sys_plus": rng.normal(scale=1e-7, size=8).tolist(),
            "sigma_xi_sys_plus": [1e-8] * 8,
        }
    inputs_path, fit_path = tmp_path / "inputs.npz", tmp_path / "leakage_fit.json"
    np.savez(inputs_path, **inputs)
    fit_path.write_text(json.dumps({"method": "lsq", "samples": fits}))

    s_dv = sacc.Sacc()
    for b in range(2):
        name = sacc_io.source_name(b)
        s_dv.add_tracer("NZ", name, z=np.array([0.2, 0.6]), nz=np.array([0.5, 0.5]))
        s_dv.add_theta_xi(
            sacc_io.XI_PLUS, name, name, theta, 5e-5 * (theta / 10.0) ** -0.7
        )
    s_dv.add_covariance(np.diag(np.tile(1e-5 * (theta / 10.0) ** -0.5, 2) ** 2))
    s_dv.metadata["blind"] = "test_blind"
    dv_path = tmp_path / "dv.sacc"
    s_dv.save_fits(str(dv_path), overwrite=True)
    return fit_path, inputs_path, dv_path


def _make_synthetic_mocks(tmp_path: Path, sky_npz):
    """Pure-noise mocks on the sky maps' pixels, and the response record."""
    rng = np.random.default_rng(9)
    with np.load(sky_npz) as d:
        pixels = np.flatnonzero(d["sample_w"].sum(axis=0))
    mocks = tmp_path / "mocks.npz"
    np.savez(
        mocks,
        pixels=pixels,
        pixel_shear=rng.normal(scale=1e-3, size=(40, 6, 2, len(pixels))),
        property_shear=rng.normal(scale=1e-3, size=(40, 2, 6, 20, 2)),
        property_weight=np.full((6, 20), 200.0),
        property_w2e2=np.full((6, 20), 50.0),
    )
    record = {"R": np.diag([0.8, 0.8]).tolist(), "branch_weight_sums": {"ns": 10.0}}
    part = {"R": np.diag([0.7, 0.7]).tolist(), "branch_weight_sums": {"ns": 2.0}}
    path = tmp_path / "bin_responses.json"
    path.write_text(
        json.dumps(record | {"bins": {"records": {str(b): part for b in range(1, 5)}}})
    )
    return mocks, path


def test_megacam_layout_covers_all_40_ccds():
    coords = {diag.megacam_ccd_rc(c) for c in range(40)}
    assert len(coords) == 40
    # Ears are in columns 0 and 10, rows 1 and 2
    assert diag.megacam_ccd_rc(36) == (1, 0)
    assert diag.megacam_ccd_rc(39) == (2, 10)


@pytest.mark.parametrize("per_image", [False, True])
def test_end_to_end_diagnostics_and_figures(tmp_path, per_image):
    ds = _make_synthetic_dataset(tmp_path, per_image)

    # 1. Selection & Fig 1
    sel_json = tmp_path / "selection.json"
    sel = diag.run_selection(
        ds["comp"],
        ds["snap"],
        ds["cfg"],
        sel_json,
        expected=ds["n_selected"],
        workers=1,
    )
    assert sel["selected_rows"] == ds["n_selected"]
    fig1 = tmp_path / "fig1.png"
    figs.plot_selection_mag(sel_json, fig1)
    assert fig1.stat().st_size > 1000

    # 2. Weight grid & Fig 4
    wg_npz = tmp_path / "weight_grid.npz"
    diag.run_weight_grid(ds["comp"], ds["snap"], ds["wt"], ds["cfg"], wg_npz, workers=1)
    fig4 = tmp_path / "fig4.png"
    figs.plot_weight_grid(wg_npz, fig4)
    assert fig4.stat().st_size > 1000

    # 3. Sky maps & Figs 2, 3, 12, 13
    sky_npz = tmp_path / "sky_maps.npz"
    diag.run_sky_maps(
        ds["comp"],
        ds["cal"],
        ds["stars"],
        ds["fp"],
        ds["fp"],
        sky_npz,
        nside=256,
        workers=1,
    )
    for fn, name in (
        (figs.plot_footprint_density, "fig2.png"),
        (figs.plot_maglim, "fig3.png"),
        (figs.plot_survey_property_maps, "fig12.png"),
    ):
        p = tmp_path / name
        fn(sky_npz, p)
        assert p.stat().st_size > 1000

    # 4. PSF focal plane & Fig 5
    fp_npz = tmp_path / "focalplane.npz"
    diag.run_psf_focalplane(ds["stars"], fp_npz, nx_bins=4, ny_bins=8, workers=1)
    fig5 = tmp_path / "fig5.png"
    figs.plot_psf_focalplane(fp_npz, fig5)
    assert fig5.stat().st_size > 1000

    # 5. Brighter-fatter & Fig 6
    bf_json = tmp_path / "bf.json"
    diag.run_brighter_fatter(ds["stars"], ds["fp"], bf_json, npatch=10, workers=1)
    # Lower count threshold for tiny synthetic fixture by setting counts high in plot check
    bf_data = json.loads(bf_json.read_text())
    bf_data["counts"] = [1000 if c > 0 else 0 for c in bf_data["counts"]]
    bf_json.write_text(json.dumps(bf_data))
    fig6 = tmp_path / "fig6.png"
    figs.plot_brighter_fatter(bf_json, fig6)
    assert fig6.stat().st_size > 1000

    # 6. PSF color & Fig 7
    pc_json = tmp_path / "psf_color.json"
    diag.run_psf_color(
        ds["stars"], ds["comp"], ds["cal"], ds["fp"], pc_json, npatch=10, workers=1
    )
    pc_data = json.loads(pc_json.read_text())
    assert pc_data["galaxy_ri_count"] <= ds["n_selected"]
    assert pc_data["match_fraction"] > 0.9
    pc_data["counts"] = [1000 if c > 0 else 0 for c in pc_data["counts"]]
    pc_json.write_text(json.dumps(pc_data))
    fig7 = tmp_path / "fig7.png"
    figs.plot_psf_color(pc_json, fig7)
    assert fig7.stat().st_size > 1000

    weight = "w_score" if per_image else "w_des"
    parts = [diag._parquet_files(ds[name])[0] for name in ("cal", "comp")]
    r_by_bin = dict.fromkeys(("bin1", "bin2", "bin3", "bin4", "tomo", "all"), 0.8)
    sums = diag._c13_worker((*parts, r_by_bin, weight))["all"]
    assert sums[0] == ds["n_selected"]
    neff = diag._c13_neff_worker((*parts, r_by_bin, weight, dict.fromkeys(r_by_bin, 0)))
    npt.assert_allclose(neff["all"], sums[4])

    # 7. Shear vs mcal & Fig 8
    mcal_json = tmp_path / "mcal.json"
    diag.run_shear_vs_mcal(
        ds["comp"],
        ds["snap"],
        ds["wt"],
        ds["cfg"],
        ds["fp"],
        mcal_json,
        npatch=10,
        workers=1,
    )
    # The same slopes against mocks, Figs 8 and 13
    mocks_npz, responses = _make_synthetic_mocks(tmp_path, sky_npz)
    mcal_mocks = tmp_path / "mcal_mocks.json"
    ms.run_shear_vs_mcal(mcal_json, mocks_npz, responses, mcal_mocks)
    fig8 = tmp_path / "fig8.png"
    figs.plot_shear_vs_mcal(mcal_json, mcal_mocks, fig8)
    assert fig8.stat().st_size > 1000
    sys_json = tmp_path / "sys.json"
    sys = ms.run_shear_vs_sys(sky_npz, mocks_npz, responses, sys_json, npatch=10)
    fwhm = next(c for c in sys["observing_conditions"] if c["key"] == "fwhm")
    assert 0 < fwhm["samples"]["bin2"]["gamma1"]["mock_pte"] <= 1
    fig13 = tmp_path / "fig13.png"
    figs.plot_shear_vs_sys(sys_json, fig13)
    assert fig13.stat().st_size > 1000

    # 8. PSF systematic & tau fit (Figs 9 & 10)
    fit, inputs, dv = _make_synthetic_leakage_and_dv(tmp_path)
    fig9 = tmp_path / "fig9.png"
    figs.plot_xi_sys_tomo(fit, inputs, dv, fig9)
    assert fig9.stat().st_size > 1000
    fig10 = tmp_path / "fig10.png"
    figs.plot_tau_fit_tomo(fit, inputs, fig10)
    assert fig10.stat().st_size > 1000


def test_exposure_center_reconstruction():
    rng = np.random.default_rng(11)
    n = 120
    ccd = (np.arange(n) % 40).astype(np.int32)
    x = rng.uniform(100.0, 1900.0, n)
    y = rng.uniform(100.0, 4500.0, n)
    x_fp, y_fp = diag.megacam_ccd_to_fp(ccd, x, y)
    ra0, dec0 = 210.5, 45.0
    cosd = np.cos(np.deg2rad(dec0))
    # East is -x_fp (higher RA), North is +y_fp (higher Dec)
    ra = ra0 - x_fp / (3600.0 * cosd) + rng.normal(0.0, 0.1 / 3600.0, n)
    dec = dec0 + y_fp / 3600.0 + rng.normal(0.0, 0.1 / 3600.0, n)
    exp = np.full(n, 999999, dtype=np.int64)
    c_ra, c_dec, resid = diag._reconstruct_exposure_centers(ra, dec, exp, ccd, x, y)
    assert len(c_ra) == 1
    assert abs(c_ra[0] - ra0) * cosd * 3600.0 < 0.2
    assert abs(c_dec[0] - dec0) * 3600.0 < 0.2
    assert resid[0] < 0.2
