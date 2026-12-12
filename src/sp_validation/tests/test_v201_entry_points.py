"""Tests for v2.0.1 package entry points, ASTRA option wiring, and 2D/catalog plots."""

import argparse
import json
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from astropy.io import fits

from sp_validation import (
    blinding,
    bundle,
    fetch,
    onecovariance,
    pair_counts,
    sacc_io,
    survey_record,
)
from sp_validation.b_modes import (
    calculate_eb_statistics,
    calculate_pure_eb_correlation,
    cosebis_scan_from_xi,
    find_conservative_scale_cut_key,
    log_bin_edges,
    save_cosebis_results,
    save_pure_eb_results,
)
from sp_validation.cosmo_val import diagnostics, leakage, plots, recipe
from sp_validation.cosmo_val.sacc_writers import (
    pseudo_cl_to_sacc,
    rho_tau_to_sacc,
    xi_to_sacc,
)
from sp_validation.response import calibrated_shear, sample_response
from sp_validation.sample import survey as sample_survey
from sp_validation.survey import effective_survey_stats

REPO = Path(__file__).resolve().parents[3]
CAT_OPTIONS = REPO / "papers/tomographic/catalog/analyses/catalogue/options.yaml"
PSF_OPTIONS = REPO / "papers/tomographic/catalog/analyses/psf_systematics/options.yaml"
PAPER_OPTIONS = REPO / "papers/tomographic/catalog/options.yaml"
DV_OPTIONS = REPO / "papers/tomographic/catalog/analyses/data_vectors/options.yaml"


def _make_synthetic_release(root, *, n_per_bin=60, nside=64):
    """Create a tiny release tree with calibrated HATS parquet, footprints, and blind."""
    rng = np.random.default_rng(42)
    n_total = n_per_bin * 3  # bin 0, 1, 2
    tom_bin = np.array([0] * n_per_bin + [1] * n_per_bin + [2] * n_per_bin, dtype=np.int16)
    ra = rng.uniform(150.0, 170.0, size=n_total)
    dec = rng.uniform(30.0, 45.0, size=n_total)
    # Give bin 0 an extra tile so full != tomo footprint
    tile_id = np.where(tom_bin == 0, 100.001, np.where(tom_bin == 1, 101.001, 102.001))
    ra[:20] = rng.uniform(200.0, 205.0, size=20)
    dec[:20] = rng.uniform(50.0, 55.0, size=20)
    tile_id[:20] = 200.001

    e1_psf = rng.normal(0.0, 0.02, size=n_total)
    e2_psf = rng.normal(0.0, 0.02, size=n_total)
    e1 = 0.03 * e1_psf + rng.normal(0.0, 0.25, size=n_total)
    e2 = 0.03 * e2_psf + rng.normal(0.0, 0.25, size=n_total)
    w = rng.uniform(1.0, 5.0, size=n_total)

    r_all = [[0.80, 0.0], [0.0, 0.80]]
    r_bin1 = [[0.85, 0.0], [0.0, 0.85]]
    r_bin2 = [[0.75, 0.0], [0.0, 0.75]]
    record = {
        "weights": "des",
        "R": r_all,
        "c_g": [1.2e-4, -0.5e-4],
        "covariance_order": ["c_g"],
        "covariance": [[1e-10, 0.0], [0.0, 2e-10]],
        "bins": {
            "column": "TOM_BIN_ID",
            "records": {
                "1": {
                    "R": r_bin1,
                    "c_g": [0.8e-4, -0.3e-4],
                    "covariance_order": ["c_g"],
                    "covariance": [[3e-10, 0.0], [0.0, 4e-10]],
                },
                "2": {
                    "R": r_bin2,
                    "c_g": [1.5e-4, -0.7e-4],
                    "covariance_order": ["c_g"],
                    "covariance": [[5e-10, 0.0], [0.0, 6e-10]],
                },
            },
        },
    }

    cal_dir = root / "catalogs" / "calibrated"
    ds_dir = cal_dir / "dataset" / "Norder=0" / "Dir=0"
    ds_dir.mkdir(parents=True)
    table = pa.table(
        {
            "RA": ra,
            "Dec": dec,
            "e1": e1,
            "e2": e2,
            "w_des": w,
            "e1_PSF": e1_psf,
            "e2_PSF": e2_psf,
            "TOM_BIN_ID": tom_bin,
            "TILE_ID": tile_id,
        }
    )
    pq.write_table(table, ds_dir / "Npix=0.parquet")
    (cal_dir / "hats.properties").write_text(
        "obs_collection=calibrated\n"
        "ra_column=RA\n"
        "dec_column=Dec\n"
        "snapshot_name=run1-snap3\n"
        "snapshot_tiles=22901\n"
        "snapshot_manifest_sha256=44884ea3e8ecff0786ab5b911c911d685efb55932b84f9540bc9c443283f90c7\n"
        f"calibration={json.dumps(record, separators=(',', ':'))}\n"
    )
    (cal_dir / "partition_info.csv").write_text("Norder,Npix\n0,0\n")

    masks_dir = root / "masks"
    masks_dir.mkdir(parents=True)
    npix = hp.nside2npix(nside)
    m_full = np.zeros(npix, dtype=np.uint8)
    m_full[hp.ang2pix(nside, ra, dec, lonlat=True)] = 1
    fp_full = masks_dir / "footprint-full.fits"
    hp.write_map(str(fp_full), m_full, dtype=np.uint8, overwrite=True, nest=False)

    binned_tiles = np.isin(tile_id, np.unique(tile_id[tom_bin > 0]))
    m_tomo = np.zeros(npix, dtype=np.uint8)
    m_tomo[hp.ang2pix(nside, ra[binned_tiles], dec[binned_tiles], lonlat=True)] = 1
    fp_tomo = masks_dir / "footprint-tomo.fits"
    hp.write_map(str(fp_tomo), m_tomo, dtype=np.uint8, overwrite=True, nest=False)

    return {
        "release": root,
        "cal_dir": cal_dir,
        "fp_full": fp_full,
        "fp_tomo": fp_tomo,
        "record": record,
        "arrays": dict(
            ra=ra, dec=dec, e1=e1, e2=e2, w=w, tom_bin=tom_bin, tile_id=tile_id
        ),
    }


def _make_blind(tmp_path):
    """Create a throwaway blind record for synthetic test data."""
    blind_path = tmp_path / "test.blind.json"
    blind_path.write_text(
        json.dumps(
            {
                "seed": "s",
                "envelope": {"S8": [0.05, 0.06]},
                "fiducial": blinding.fiducial(),
            }
        )
    )
    return blind_path, blinding.Blind("test", path=blind_path)


def _make_synthetic_xi_and_scans(tmp_path, blind_obj):
    """Build synthetic reporting & integration xi SACCs and COSEBIs / pure-E/B NPZs."""
    z = np.linspace(0.05, 1.5, 30)
    nz = {0: (z, np.exp(-0.5 * ((z - 0.6) / 0.2) ** 2))}

    # Reporting grid: 20 bins 1..250 arcmin
    edges_rep = log_bin_edges(1.0, 250.0, 20)
    theta_rep = np.sqrt(edges_rep[0] * edges_rep[1])
    xip_rep = 1e-4 / theta_rep
    xim_rep = 2e-5 / theta_rep
    var_rep = np.full(20, 1e-12)
    cov_rep = np.diag(np.concatenate([var_rep, var_rep]))
    s_rep = xi_to_sacc(
        nz,
        {"catalogue_version": "SP_v2.0.1", "npatch": 100},
        theta_rep,
        xip_rep,
        xim_rep,
        grid="reporting",
        weight=np.ones(20),
        covariance=cov_rep,
    )
    xi_rep_path = tmp_path / "xi_rep.sacc"
    sacc_io.save(s_rep, xi_rep_path, blind=blind_obj, theory=blinding.no_signal)

    # Integration grid: 300 bins 0.05..400 arcmin (well outside 1..250 reporting)
    edges_int = log_bin_edges(0.05, 400.0, 300)
    theta_int = np.sqrt(edges_int[0] * edges_int[1])
    xip_int = 1e-4 / theta_int
    xim_int = 2e-5 / theta_int
    cov_int = np.diag(np.full(600, 1e-11))
    s_int = xi_to_sacc(
        nz,
        {"catalogue_version": "SP_v2.0.1", "npatch": 1},
        theta_int,
        xip_int,
        xim_int,
        grid="integration",
        weight=np.ones(300),
        covariance=cov_int,
    )
    xi_int_path = tmp_path / "xi_int.sacc"
    part_int = sacc_io.save(
        s_int, xi_int_path, blind=blind_obj, theory=blinding.no_signal
    )

    cosebis_res = cosebis_scan_from_xi(
        theta_int,
        xip_int,
        xim_int,
        cov_int,
        *edges_int,
        nmodes=6,
        scale_cuts=[(12, 83), (5, 250)],
        npatch=None,
    )
    cosebis_npz = tmp_path / "cosebis_scan.npz"
    save_cosebis_results(
        cosebis_res, cosebis_npz, (12, 83), edges_int, derived_from=[part_int]
    )
    fid_key = find_conservative_scale_cut_key(cosebis_res, (12, 83))
    assert fid_key in cosebis_res

    rep_bin_edges = np.geomspace(1.0, 250.0, 21)
    int_bin_edges = np.geomspace(0.05, 400.0, 301)
    peb_res = calculate_pure_eb_correlation(
        theta_int,
        xip_int,
        xim_int,
        np.ones(300),
        int_bin_edges,
        cov_int,
        rep_bin_edges,
        npatch=None,
    )
    peb_res = calculate_eb_statistics(peb_res)
    pure_eb_npz = tmp_path / "pure_eb_scan.npz"
    save_pure_eb_results(peb_res, pure_eb_npz, derived_from=[part_int])

    # Pseudo-Cl SACC + NaMaster covariance FITS
    ell = np.linspace(50.0, 1500.0, 10)
    ee = 1e-9 * (ell / 100.0) ** (-1.0)
    bb = np.zeros_like(ell)
    eb = np.zeros_like(ell)
    cl_all = np.vstack([ee, eb, eb, bb])
    win_ells = np.arange(10, 1600, 10, dtype=float)
    win_weights = np.full((len(win_ells), len(ell)), 1.0 / len(win_ells))
    s_cl = pseudo_cl_to_sacc(
        nz,
        {"catalogue_version": "SP_v2.0.1"},
        [((0, 0), {"ell_eff": ell, "cl_all": cl_all, "window": (win_ells, win_weights)})],
    )
    cl_sacc = tmp_path / "pseudo_cl.sacc"
    sacc_io.save(s_cl, cl_sacc, blind=blind_obj, theory=blinding.no_signal)

    cl_cov = tmp_path / "pseudo_cl_cov.fits"
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(np.diag(np.full(10, 1e-20)), name="COVAR_EE_EE"),
            fits.ImageHDU(np.diag(np.full(10, 1e-20)), name="COVAR_BB_BB"),
            fits.ImageHDU(np.diag(np.full(10, 1e-20)), name="COVAR_EB_EB"),
        ]
    )
    hdul.writeto(cl_cov, overwrite=True)

    # Rho/Tau SACC (1-bin and 2-bin)
    def _make_rt_sacc(nbin, path):
        rho_table = {"theta": theta_rep}
        for k in range(6):
            rho_table[f"rho_{k}_p"] = (1e-6 if k == 0 else 1e-8) / theta_rep
            rho_table[f"rho_{k}_m"] = np.zeros_like(theta_rep)
            rho_table[f"varrho_{k}_p"] = np.full(20, 1e-16)
            rho_table[f"varrho_{k}_m"] = np.full(20, 1e-16)
        tau_tables = []
        for idx in range(nbin):
            t = {"theta": theta_rep}
            for k in (0, 2, 5):
                t[f"tau_{k}_p"] = (0.03 * 1e-6 if k == 0 else 1e-9) / theta_rep
                t[f"tau_{k}_m"] = np.zeros_like(theta_rep)
                t[f"vartau_{k}_p"] = np.full(20, 1e-16)
                t[f"vartau_{k}_m"] = np.full(20, 1e-16)
            tau_tables.append((idx, t))
        nz_rt = {i: nz[0] for i in range(nbin)}
        s_rt = rho_tau_to_sacc(
            nz_rt, {"catalogue_version": "SP_v2.0.1"}, rho_table, tau_tables
        )
        sacc_io.save(s_rt, path, blind=blind_obj, theory=blinding.no_signal)
        return path

    rt_full = _make_rt_sacc(1, tmp_path / "rho_tau_full.sacc")
    rt_tomo = _make_rt_sacc(2, tmp_path / "rho_tau_tomo.sacc")

    return {
        "xi_rep": xi_rep_path,
        "xi_int": xi_int_path,
        "cosebis_npz": cosebis_npz,
        "pure_eb_npz": pure_eb_npz,
        "cl_sacc": cl_sacc,
        "cl_cov": cl_cov,
        "rt_full": rt_full,
        "rt_tomo": rt_tomo,
        "theta_rep": theta_rep,
    }


def test_sample_survey_matches_direct_recalibration_and_tar_bundle(tmp_path):
    synth = _make_synthetic_release(tmp_path / "rel")
    out_s = tmp_path / "survey.json"
    out_t = tmp_path / "survey_tomo.json"
    sample_survey.main(
        [
            str(synth["release"]),
            "--footprint",
            str(synth["fp_full"]),
            "--footprint-tomo",
            str(synth["fp_tomo"]),
            "--out",
            str(out_s),
            "--out-tomo",
            str(out_t),
            "--workers",
            "2",
        ]
    )
    survey = json.loads(out_s.read_text())
    survey_tomo = json.loads(out_t.read_text())

    arr = synth["arrays"]
    rec = synth["record"]
    r_all = np.asarray(rec["R"])
    assert survey["rows"] == len(arr["ra"])
    assert survey["bin_counts"] == {"0": 60, "1": 60, "2": 60}
    assert survey_tomo["tiles"] == {"all": 4, "tomographic": 2}
    assert survey_tomo["binned_weight_in_footprint"] == pytest.approx(1.0)

    # Check direct recalibration math for all and bin1
    g_all = calibrated_shear([arr["e1"], arr["e2"]], arr["w"], r_all, r_all)
    ref_all = effective_survey_stats(g_all[0], g_all[1], arr["w"], survey["area_deg2"])
    assert survey["samples"]["all"]["n_eff"] == pytest.approx(ref_all["n_eff"])
    assert survey["samples"]["all"]["sigma_e"] == pytest.approx(ref_all["sigma_e"])

    sel1 = arr["tom_bin"] == 1
    r_b1 = sample_response(rec, "TOM_BIN_ID", 1)
    g1 = calibrated_shear(
        [arr["e1"][sel1], arr["e2"][sel1]], arr["w"][sel1], r_b1, r_all
    )
    ref_b1 = effective_survey_stats(
        g1[0], g1[1], arr["w"][sel1], survey_tomo["area_deg2"]
    )
    assert survey_tomo["samples"]["bin1"]["n_eff"] == pytest.approx(ref_b1["n_eff"])
    assert survey_tomo["samples"]["bin1"]["sigma_e"] == pytest.approx(ref_b1["sigma_e"])
    # Check noise_ratio_nside256 scales exactly with area ratio
    nr = survey_tomo["samples"]["bin1"]["noise_ratio_nside256"]
    assert nr["full_area"] / nr["tomographic_area"] == pytest.approx(
        survey["area_deg2"] / survey_tomo["area_deg2"]
    )

    # Verify survey_record reads both full, tomo, and union_of_bins cleanly
    s_full = survey_record.read_survey({"cov_th": {"survey": str(out_s)}}, tomo=False)
    assert s_full["n_e"] == pytest.approx(ref_all["n_eff"])
    s_union = survey_record.read_survey(
        {
            "shear": {"tomo_bin_col": "TOM_BIN_ID", "full_sample": "union_of_bins"},
            "cov_th": {"tomo": {"survey": str(out_t), "mask": str(synth["fp_tomo"])}},
        },
        tomo=False,
    )
    assert s_union["A"] == pytest.approx(survey_tomo["area_deg2"])
    assert s_union["n_e"] > 0

    # Verify .tar bundle input produces identical output
    tar_path = tmp_path / "release.tar"
    with bundle.writing(tar_path) as staged:
        import shutil

        shutil.copytree(synth["release"] / "catalogs", staged / "catalogs")
    out_s2 = tmp_path / "survey_tar.json"
    sample_survey.main(
        [
            str(tar_path),
            "--footprint",
            str(synth["fp_full"]),
            "--footprint-tomo",
            str(synth["fp_tomo"]),
            "--out",
            str(out_s2),
            "--workers",
            "1",
        ]
    )
    assert json.loads(out_s2.read_text()) == survey


def test_fetch_options_expansion_and_optional_md5sums(tmp_path):
    v201 = tmp_path / "v2.0.1" / "catalogs" / "stars"
    v201.mkdir(parents=True)
    (v201 / "part.txt").write_text("hello")
    out = tmp_path / "stars.json"
    fetch.main(
        [
            f"{tmp_path}/{{release}}/catalogs/stars",
            "--options",
            str(CAT_OPTIONS),
            "--select",
            "psf_ccd_cut=any_used_epoch",
            "--md5sums",
            f"{tmp_path}/{{release}}/MD5SUMS",
            "--optional-md5sums",
            "--out",
            str(out),
        ]
    )
    manifest = json.loads(out.read_text())
    assert manifest["version"] == "v2.0.1"
    assert "part.txt" in manifest["files"]

    # When MD5SUMS exists with a wrong hash, --optional-md5sums still fails!
    (tmp_path / "v2.0.1" / "MD5SUMS").write_text(
        "00000000000000000000000000000000  catalogs/stars/part.txt\n"
    )
    with pytest.raises(SystemExit):
        fetch.main(
            [
                f"{tmp_path}/{{release}}/catalogs/stars",
                "--options",
                str(CAT_OPTIONS),
                "--select",
                "psf_ccd_cut=any_used_epoch",
                "--md5sums",
                f"{tmp_path}/{{release}}/MD5SUMS",
                "--optional-md5sums",
                "--out",
                str(out),
            ]
        )


def test_recipe_auto_version_and_psf_option_overrides(tmp_path):
    synth = _make_synthetic_release(tmp_path / "rel")
    blind_path, _ = _make_blind(tmp_path)
    nz_path = tmp_path / "nz.txt"
    np.savetxt(nz_path, np.column_stack([[0.1, 0.5, 1.0], [0.5, 1.0, 0.5]]))

    parser = argparse.ArgumentParser()
    recipe.add_catalogue_arguments(parser)
    recipe.add_settings_arguments(parser)
    args = parser.parse_args(
        [
            "auto",
            "--catalogue",
            str(synth["release"]),
            "--nz",
            str(nz_path),
            "--blind",
            str(blind_path),
            "--options",
            str(CAT_OPTIONS),
            "--options",
            str(PAPER_OPTIONS),
            "--options",
            str(PSF_OPTIONS),
            "--options",
            str(DV_OPTIONS),
            "--select",
            "psf_ccd_cut=any_used_epoch",
            "--select",
            "reporting_grid=log_20_bins_1_250",
            "--select",
            "star_size_residual_cut=abs_lt_0p3",
            "--select",
            "rho_sky_weighting=galaxy_matched",
            "--select",
            "full_sample=union_of_bins",
        ]
    )
    assert recipe.version(args) == "SP_v2.0.1"
    suite = recipe.suite(args)
    assert suite["full_sample"] == "union_of_bins"
    assert suite["theta_min"] == 1.0
    assert suite["npatch"] == 100

    with recipe.catalogue_entry(
        args, footprint=synth["fp_tomo"], footprint_full=synth["fp_full"]
    ) as (cfg_path, _):
        cfg = yaml.safe_load(cfg_path.read_text())
        assert cfg["SP_v2.0.1"]["psf"]["max_size_residual"] == 0.3
        assert cfg["SP_v2.0.1"]["psf"]["match_rho_sky"] is True
        assert cfg["SP_v2.0.1"]["mask"] == str(synth["fp_full"].resolve())

    # Flipping star_size_residual_cut=none removes max_size_residual cleanly
    args_v200 = parser.parse_args(
        [
            "auto",
            "--catalogue",
            str(synth["release"]),
            "--nz",
            str(nz_path),
            "--blind",
            str(blind_path),
            "--options",
            str(CAT_OPTIONS),
            "--options",
            str(PSF_OPTIONS),
            "--select",
            "psf_ccd_cut=none",
            "--select",
            "star_size_residual_cut=none",
            "--select",
            "rho_sky_weighting=unweighted",
        ]
    )
    assert recipe.version(args_v200) == "SP_v2.0.0"
    with recipe.catalogue_entry(args_v200) as (cfg_path, _):
        cfg = yaml.safe_load(cfg_path.read_text())
        assert "max_size_residual" not in cfg["SP_v2.0.0"]["psf"]
        assert cfg["SP_v2.0.0"]["psf"]["match_rho_sky"] is False


def test_pair_counts_full_sample_modes(tmp_path):
    synth = _make_synthetic_release(tmp_path / "rel")
    out_all = tmp_path / "pc_all.json"
    out_union = tmp_path / "pc_union.json"
    out_tomo = tmp_path / "pc_tomo.json"

    pair_counts.main(
        [
            "--catalogue",
            str(synth["release"]),
            "--options",
            str(PAPER_OPTIONS),
            "--select",
            "reporting_grid=log_20_bins_1_250",
            "--grid",
            "reporting",
            "--full-sample",
            "every_calibrated_galaxy",
            "--out",
            str(out_all),
        ]
    )
    pair_counts.main(
        [
            "--catalogue",
            str(synth["release"]),
            "--options",
            str(PAPER_OPTIONS),
            "--select",
            "reporting_grid=log_20_bins_1_250",
            "--grid",
            "reporting",
            "--full-sample",
            "union_of_bins",
            "--out",
            str(out_union),
        ]
    )
    pair_counts.main(
        [
            "--catalogue",
            str(synth["release"]),
            "--options",
            str(PAPER_OPTIONS),
            "--select",
            "reporting_grid=log_20_bins_1_250",
            "--grid",
            "reporting",
            "--out",
            str(out_tomo),
        ]
    )
    pc_all = json.loads(out_all.read_text())
    pc_union = json.loads(out_union.read_text())
    pc_tomo = json.loads(out_tomo.read_text())

    assert len(pc_all["pairs"]) == 1
    assert len(pc_union["pairs"]) == 1
    assert len(pc_tomo["pairs"]) == 3  # 2 bins -> (1,1), (1,2), (2,2)
    assert sum(pc_all["pairs"][0]["npairs"]) > sum(pc_union["pairs"][0]["npairs"])


def test_onecovariance_full_sample_cli(tmp_path, monkeypatch):
    synth = _make_synthetic_release(tmp_path / "rel")
    out_s = tmp_path / "survey.json"
    out_t = tmp_path / "survey_tomo.json"
    sample_survey.main(
        [
            str(synth["release"]),
            "--footprint",
            str(synth["fp_full"]),
            "--footprint-tomo",
            str(synth["fp_tomo"]),
            "--out",
            str(out_s),
            "--out-tomo",
            str(out_t),
        ]
    )
    nz_nontomo = tmp_path / "nz_nontomo.txt"
    np.savetxt(nz_nontomo, np.column_stack([[0.1, 0.5, 1.0], [0.2, 0.6, 0.2]]))
    pc_path = tmp_path / "pc.json"
    pc_path.write_text(
        json.dumps(
            {
                "theta": [1.0, 10.0],
                "pairs": [{"bins": [1, 1], "effective": [1000.0, 2000.0]}],
            }
        )
    )
    recorded = {}

    def fake_run(code, ini):
        recorded["ini"] = Path(ini).read_text()
        (Path(ini).parent / "covariance.dat").write_text("1.0 0.0\n0.0 1.0\n")

    monkeypatch.setattr(onecovariance, "run", fake_run)
    out_cov = tmp_path / "cov.dat"
    onecovariance.main(
        [
            "--code",
            str(tmp_path),
            "--nz",
            str(nz_nontomo),
            "--survey",
            str(out_t),
            "--footprint",
            str(synth["fp_tomo"]),
            "--survey-full",
            str(out_s),
            "--footprint-full",
            str(synth["fp_full"]),
            "--full-sample",
            "union_of_bins",
            "--pair-counts",
            str(pc_path),
            "--options",
            str(PAPER_OPTIONS),
            "--select",
            "reporting_grid=log_20_bins_1_250",
            "--grid",
            "reporting",
            "--out",
            str(out_cov),
        ]
    )
    assert out_cov.exists()
    assert f"mask_file_lensing = {synth['fp_tomo'].name}" in recorded["ini"]


def test_diagnostics_and_all_20_plot_entry_points(tmp_path):
    synth = _make_synthetic_release(tmp_path / "rel")
    blind_path, blind_obj = _make_blind(tmp_path)
    prods = _make_synthetic_xi_and_scans(tmp_path, blind_obj)

    # 1. diagnostics: additive_bias, weights, footprint, bmode_summary
    ab_out = tmp_path / "additive_bias.json"
    diagnostics.main(
        [
            "additive_bias",
            "SP_v2.0.1",
            "--catalogue",
            str(synth["release"]),
            "--out",
            str(ab_out),
        ]
    )
    ab = json.loads(ab_out.read_text())
    assert ab["SP_v2.0.1"]["source"] == "record"
    assert "1" in ab["SP_v2.0.1"]["bins"]

    w_png = tmp_path / "weights.png"
    diagnostics.main(
        [
            "weights",
            "SP_v2.0.1",
            "--catalogue",
            str(synth["release"]),
            "--out",
            str(w_png),
        ]
    )
    assert w_png.stat().st_size > 1000

    fp_png = tmp_path / "footprint_fullsky.png"
    diagnostics.main(
        [
            "footprint",
            "SP_v2.0.1",
            "--catalogue",
            str(synth["release"]),
            "--nside-sparse",
            "64",
            "--out",
            str(fp_png),
        ]
    )
    assert fp_png.stat().st_size > 1000

    bm_json = tmp_path / "bmode_summary.json"
    diagnostics.main(
        [
            "bmode_summary",
            "auto",
            "--pure-eb",
            str(prods["pure_eb_npz"]),
            "--cosebis",
            str(prods["cosebis_npz"]),
            "--pseudo-cl",
            str(prods["cl_sacc"]),
            "--pseudo-cl-cov",
            str(prods["cl_cov"]),
            "--blind",
            str(blind_path),
            "--options",
            str(CAT_OPTIONS),
            "--options",
            str(DV_OPTIONS),
            "--select",
            "psf_ccd_cut=any_used_epoch",
            "--select",
            "cosebis_modes=modes_20_cut_12_83",
            "--out",
            str(bm_json),
        ]
    )
    bm = json.loads(bm_json.read_text())
    assert set(bm["SP_v2.0.1"]) >= {"xip_B", "xim_B", "combined", "COSEBIS", "C_l_BB"}

    # 2. leakage objectwise + alpha summaries on both 1-bin and 2-bin rho_tau SACC
    nz_path = tmp_path / "nz.txt"
    np.savetxt(nz_path, np.column_stack([[0.1, 0.5, 1.0], [0.5, 1.0, 0.5]]))
    obj_json = tmp_path / "objectwise.json"
    leakage.main(
        [
            "objectwise",
            "auto",
            "--catalogue",
            str(synth["release"]),
            "--nz",
            str(nz_path),
            "--blind",
            str(blind_path),
            "--rho-tau",
            str(prods["rt_tomo"]),
            "--options",
            str(CAT_OPTIONS),
            "--select",
            "psf_ccd_cut=any_used_epoch",
            "--out",
            str(obj_json),
        ]
    )
    obj = json.loads(obj_json.read_text())
    assert set(obj["SP_v2.0.1"]["tomo_bin_all"]) >= {
        "a11",
        "a22",
        "aii_mean",
        "alpha_mean",
        "alpha_1",
        "alpha_0",
    }

    # Verify chunked closed-form WLS matches shear_psf_leakage.leakage.corr_2d
    from shear_psf_leakage import leakage as spl_leakage

    rng = np.random.default_rng(7)
    n_pts = 500
    p1 = rng.normal(0.0, 0.03, n_pts)
    p2 = rng.normal(0.0, 0.03, n_pts)
    w_pts = rng.uniform(0.5, 2.0, n_pts)
    g1 = 0.02 * p1 - 0.01 * p2 + 0.001 + rng.normal(0.0, 0.25, n_pts)
    g2 = 0.005 * p1 + 0.03 * p2 - 0.002 + rng.normal(0.0, 0.25, n_pts)
    cf = leakage._regress_2d_linear(p1, p2, g1, g2, w_pts, chunk_size=123)
    lm = spl_leakage.corr_2d([p1, p2], [g1, g2], weights=w_pts, order="lin", mix=True)
    assert np.isclose(cf["a11"].nominal_value, lm["a11"].value, rtol=1e-6, atol=1e-8)
    assert np.isclose(cf["a22"].nominal_value, lm["a22"].value, rtol=1e-6, atol=1e-8)
    assert np.isclose(cf["a11"].std_dev, lm["a11"].stderr, rtol=1e-4, atol=1e-8)
    assert np.isclose(cf["a22"].std_dev, lm["a22"].stderr, rtol=1e-4, atol=1e-8)

    # 3. Synthetic leakage_fit JSON, covariance matrix, n(z), survey JSONs
    leak_fit_json = tmp_path / "leakage_fit.json"
    leak_fit_json.write_text(
        json.dumps(
            {
                "method": "lsq",
                "samples": {
                    "all": {
                        "alpha": 0.02,
                        "sigma_alpha": 0.01,
                        "beta": 1.0,
                        "sigma_beta": 0.1,
                        "eta": 1.0,
                        "sigma_eta": 0.2,
                        "cov": np.diag([1e-4, 1e-2, 4e-2, 1e-8, 1e-8]).tolist(),
                        "theta": prods["theta_rep"].tolist(),
                        "xi_sys_plus": (1e-6 / prods["theta_rep"]).tolist(),
                        "sigma_xi_sys_plus": (2e-7 / prods["theta_rep"]).tolist(),
                    }
                },
            }
        )
    )
    cov_dat = tmp_path / "cov.dat"
    np.savetxt(cov_dat, np.eye(6))

    z_grid = np.linspace(0.0, 2.0, 41)
    nz_cols = np.column_stack(
        [
            z_grid,
            0.25 * np.exp(-0.5 * ((z_grid - 0.3) / 0.1) ** 2),
            0.25 * np.exp(-0.5 * ((z_grid - 0.5) / 0.12) ** 2),
            0.25 * np.exp(-0.5 * ((z_grid - 0.7) / 0.15) ** 2),
            0.25 * np.exp(-0.5 * ((z_grid - 1.0) / 0.2) ** 2),
        ]
    )
    nz_tomo_txt = tmp_path / "nz_tomo.txt"
    np.savetxt(nz_tomo_txt, nz_cols)
    reals_npz = tmp_path / "realisations.npz"
    rng = np.random.default_rng(1)
    draws = np.stack([nz_cols[:, 1:].T * rng.uniform(0.9, 1.1, (4, 41)) for _ in range(20)])
    np.savez(reals_npz, realisations=draws)

    survey_json = tmp_path / "survey.json"
    survey_tomo_json = tmp_path / "survey_tomo.json"
    sample_survey.main(
        [
            str(synth["release"]),
            "--footprint",
            str(synth["fp_full"]),
            "--footprint-tomo",
            str(synth["fp_tomo"]),
            "--out",
            str(survey_json),
            "--out-tomo",
            str(survey_tomo_json),
        ]
    )

    # 4. Run EVERY plot subcommand of sp_validation.cosmo_val.plots
    ver_opts = [
        "--options",
        str(CAT_OPTIONS),
        "--select",
        "psf_ccd_cut=any_used_epoch",
    ]
    cosebis_opts = ver_opts + [
        "--options",
        str(DV_OPTIONS),
        "--select",
        "cosebis_modes=modes_20_cut_12_83",
    ]
    cases = [
        ("xi.png", ["xi", str(prods["xi_rep"]), "--blind", str(blind_path), *ver_opts]),
        ("xi_theta.png", ["xi_theta", str(prods["xi_rep"]), "--blind", str(blind_path), *ver_opts]),
        (
            "xi_sys_ratio.png",
            [
                "xi_sys_ratio",
                "--xi",
                str(prods["xi_rep"]),
                "--leakage-fit",
                str(leak_fit_json),
                "--blind",
                str(blind_path),
                *ver_opts,
            ],
        ),
        ("cov.pdf", ["covariance", str(cov_dat)]),
        ("cosebis_modes.png", ["cosebis_modes", str(prods["cosebis_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("cosebis_cov.png", ["cosebis_cov", str(prods["cosebis_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("cosebis_ptes.png", ["cosebis_ptes", str(prods["cosebis_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("pure_eb_xis.png", ["pure_eb_xis", str(prods["pure_eb_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("pure_eb_ptes.png", ["pure_eb_ptes", str(prods["pure_eb_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("pure_eb_cov.png", ["pure_eb_cov", str(prods["pure_eb_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("pure_eb_grid.png", ["pure_eb_grid_check", str(prods["pure_eb_npz"]), "--blind", str(blind_path), *cosebis_opts]),
        ("cl_ee.png", ["cl_ee", str(prods["cl_sacc"]), "--cov", str(prods["cl_cov"]), "--blind", str(blind_path), *ver_opts]),
        ("cl_bb.png", ["cl_bb", str(prods["cl_sacc"]), "--cov", str(prods["cl_cov"]), "--blind", str(blind_path), *ver_opts]),
        ("cl_eb.png", ["cl_eb", str(prods["cl_sacc"]), "--cov", str(prods["cl_cov"]), "--blind", str(blind_path), *ver_opts]),
        ("tau.png", ["tau", str(prods["rt_full"]), "--blind", str(blind_path), *ver_opts]),
        ("contours.png", ["leakage_contours", str(leak_fit_json)]),
        ("xi_sys.png", ["xi_sys", str(leak_fit_json), *ver_opts]),
        ("obj_leak.png", ["objectwise_leakage", str(obj_json), *ver_opts]),
        (
            "nz_tomo.png",
            ["nz_tomo", "--nz", str(nz_tomo_txt), "--realisations", str(reals_npz)],
        ),
        (
            "fp_tomo.png",
            [
                "footprint_tomo",
                "--footprint",
                str(synth["fp_full"]),
                "--footprint-tomo",
                str(synth["fp_tomo"]),
                "--survey",
                str(survey_json),
                "--survey-tomo",
                str(survey_tomo_json),
            ],
        ),
    ]
    for filename, argv in cases:
        out = tmp_path / filename
        plots.main([*argv, "--out", str(out)])
        assert out.exists() and out.stat().st_size > 500, f"failed to render {filename}"


def test_catalog_astra_specs_have_no_cosmo_val_sh_or_hardcoded_v200_recipes():
    catalog_dir = REPO / "papers/tomographic/catalog"
    assert not (catalog_dir / "cosmo_val.sh").exists()
    for spec_path in sorted((catalog_dir / "analyses").rglob("astra.yaml")):
        spec = yaml.safe_load(spec_path.read_text())
        for name, out in (spec.get("outputs") or {}).items():
            cmd = (out.get("recipe") or {}).get("command", "")
            assert "cosmo_val.sh" not in cmd, f"{spec_path}:{name} still uses cosmo_val.sh"
            assert "SP_v2.0.0" not in cmd, f"{spec_path}:{name} hardcodes SP_v2.0.0"
            assert "v2.0.0.yaml" not in cmd, f"{spec_path}:{name} hardcodes v2.0.0.yaml"

    index_md = (catalog_dir / "index.md").read_text()
    assert "astra_universe: universes.v2_0_1" in index_md
    for fig in (
        "catalog.redshifts.outputs.nz_tomo_figure",
        "catalog.footprint.outputs.footprint_tomo_figure",
        "catalog.data_vectors.outputs.xi_tomo_figure",
        "catalog.data_vectors.outputs.cl_ee_tomo_figure",
        "catalog.data_vectors.outputs.cl_b_tomo_figure",
        "catalog.data_vectors.outputs.xi_b_tomo_figure",
        "catalog.data_vectors.outputs.cosebis_b_tomo_figure",
        "catalog.data_vectors.outputs.bmode_pte_figure",
        "catalog.data_vectors.outputs.tau_tomo_figure",
    ):
        assert fig in index_md, f"index.md missing {fig}"

    nz_cfg = (REPO / "config/calibration/nz/v2.yaml").read_text()
    assert "v2.0.0" not in nz_cfg
