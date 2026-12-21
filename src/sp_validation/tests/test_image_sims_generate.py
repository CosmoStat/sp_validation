"""Tests for narcissus-backed UNIONS image-simulation generation."""

from __future__ import annotations

import pickle
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
import pytest
from astropy.io import fits
from astropy.table import Table

narcissus = pytest.importorskip("narcissus")
galsim = pytest.importorskip("galsim")

from sp_validation.image_sims import generate as gen  # noqa: E402
from sp_validation.image_sims import load_stars, load_truth  # noqa: E402


def _tan_header(ra0: float, dec0: float, nx: int, ny: int, scale_arcsec: float = 0.187):
    cd = scale_arcsec / 3600.0
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx
    hdr["NAXIS2"] = ny
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CRVAL1"] = ra0
    hdr["CRVAL2"] = dec0
    hdr["CRPIX1"] = (nx + 1) / 2.0
    hdr["CRPIX2"] = (ny + 1) / 2.0
    hdr["CD1_1"] = -cd
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = cd
    hdr["EQUINOX"] = 2000.0
    hdr["RADESYS"] = "ICRS"
    hdr["PHOTZP"] = 30.0
    hdr["FSCALE"] = 1.0
    hdr["GAIN"] = 1.6
    hdr["EXPTIME"] = 200.0
    hdr["AIRMASS"] = 1.3
    hdr["HA"] = "-1:12:30.00"
    hdr["DEC_DEG"] = dec0
    return hdr


def _write_psfex_file(path, nx: int = 21, ny: int = 21, sigma: float = 2.0):
    yy, xx = np.mgrid[:ny, :nx] - (ny // 2)
    b0 = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    b0 /= b0.sum()
    col = fits.Column(
        name="PSF_MASK",
        format=f"{ny * nx}E",
        dim=f"({nx},{ny},1)",
        array=b0[None, None, :, :].astype(np.float32),
    )
    hdu = fits.BinTableHDU.from_columns([col], name="PSF_DATA")
    hdu.header["POLDEG1"] = 0
    hdu.header["POLZERO1"] = 64.0
    hdu.header["POLSCAL1"] = 64.0
    hdu.header["POLZERO2"] = 64.0
    hdu.header["POLSCAL2"] = 64.0
    hdu.header["PSF_SAMP"] = 1.0
    hdu.header["ACCEPTED"] = 60
    hdu.header["CHI2"] = 1.05
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def test_parse_branches_constant_and_zslices():
    cfg = {
        "shear": 0.025,
        "branches": ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"],
        "z_slices": [[0.1, 0.5], [0.5, 1.2]],
        "slice_background": "minus",
    }
    br = gen.parse_branches(cfg)
    assert br["1z2z"].g == (0.0, 0.0)
    assert br["1p2z"].g == (0.025, 0.0)
    assert br["1m2z"].g == (-0.025, 0.0)
    assert br["1z2p"].g == (0.0, 0.025)
    assert br["1z2m"].g == (0.0, -0.025)
    assert br["1p2z_z0"].g == (0.025, 0.0)
    assert br["1p2z_z0"].g_bg == (-0.025, 0.0)
    assert br["1p2z_z0"].z_range == (0.1, 0.5)
    assert "1z2p_z1" in br

    br_zero = gen.parse_branches({**cfg, "slice_background": "zero"})
    assert br_zero["1m2z_z0"].g == (-0.025, 0.0)
    assert br_zero["1m2z_z0"].g_bg == (0.0, 0.0)

    with pytest.raises(ValueError, match="slice_background"):
        gen.parse_branches({**cfg, "slice_background": "bogus"})
    with pytest.raises(ValueError, match="z_lo < z_hi"):
        gen.parse_branches({**cfg, "z_slices": [[0.6, 0.4]]})
    with pytest.raises(ValueError, match="Invalid branch name"):
        gen.branch_shear("bad", 0.025)


def test_resolve_inject_kwargs_modes():
    matched = gen.resolve_inject_kwargs({})
    assert matched["bg"].value == "synthetic"
    assert matched["trunc_hlr"] == 5.0
    assert matched["flux_untruncated"] is True
    assert matched["include_shot_noise"] is False
    assert matched["update_variance_plane"] is False

    native = gen.resolve_inject_kwargs({"bg": "synthetic", "physics": "native"})
    assert native["trunc_hlr"] is None
    assert native["include_shot_noise"] is True
    assert native["update_variance_plane"] is True
    assert native["apply_lensing_mu"] is True

    balrog = gen.resolve_inject_kwargs({"bg": "real"})
    assert balrog["bg"].value == "real"
    assert balrog["include_shot_noise"] is True

    with pytest.raises(ValueError, match="bg"):
        gen.resolve_inject_kwargs({"bg": "invalid"})
    with pytest.raises(ValueError, match="physics"):
        gen.resolve_inject_kwargs({"physics": "invalid"})


def test_near_bbox_handles_ra_wrap():
    ra = np.array([0.02, 359.98, 180.0])
    dec = np.array([10.0, 10.0, 10.0])
    # Wrapping box crossing RA=0/360 (ra_min > ra_max)
    m = gen._near_bbox(ra, dec, ra_min=359.95, ra_max=0.05, dec_min=9.95, dec_max=10.05)
    assert list(m) == [True, True, False]
    # Standard box near RA=0 whose pad crosses 0
    m2 = gen._near_bbox(ra, dec, ra_min=0.01, ra_max=0.04, dec_min=9.95, dec_max=10.05)
    assert list(m2) == [True, True, False]
    # Circular mean RA across 0/360 stays near 0, not 180
    mean_ra = gen._circular_mean_ra_deg(np.array([359.5, 0.5]))
    assert min(mean_ra, 360.0 - mean_ra) < 1e-6


def test_build_branch_truths_shared_ids_and_zslice_shears():
    truth = Table(
        {
            "ID": [0, 1],
            "RA": [253.0, 253.01],
            "DEC": [33.0, 33.01],
            "Z_TRUE": [0.3, 0.8],
            "MAG_R": [22.5, 23.0],
            "HLR_ARCSEC": [0.4, 0.5],
            "SERSIC_N": [1.0, 2.0],
            "G1_INT": [0.1, -0.1],
            "G2_INT": [0.05, 0.02],
        }
    )
    stars = Table({"ID": [0], "RA": [253.005], "DEC": [33.005], "MAG_R": [19.0]})
    branches = gen.parse_branches(
        {
            "shear": 0.025,
            "branches": ["1z2z", "1p2z"],
            "z_slices": [[0.1, 0.5]],
            "slice_background": "minus",
        }
    )
    arms, ra, dec = gen.build_branch_truths(truth, stars, branches, seed=7)
    assert len(ra) == 3 and len(dec) == 3
    ids_ref = arms["1z2z"]["object_id"]
    for cat in arms.values():
        np.testing.assert_array_equal(cat["object_id"], ids_ref)
    # Mag 22.5 == 1.0 nanomaggy
    assert float(arms["1z2z"]["flux_cfis_megacam_r"][0]) == pytest.approx(1.0, rel=1e-5)
    # Stars receive zero shear in every branch
    for cat in arms.values():
        assert float(cat["gamma1"][2]) == 0.0
        assert float(cat["gamma2"][2]) == 0.0
    # z-slice branch shears galaxy 0 (+0.025) and anti-shears galaxy 1 (-0.025)
    np.testing.assert_allclose(arms["1p2z_z0"]["gamma1"][:2], [0.025, -0.025])


def _mini_campaign(tmp_path):
    """A one-exposure, one-tile staged CFIS campaign with SKiLLS and TRILEGAL inputs."""
    camp = tmp_path / "campaign"
    (camp / "tiles").mkdir(parents=True)
    (camp / "exposures").mkdir(parents=True)
    psf_dir = tmp_path / "exp_psf"
    psf_dir.mkdir()

    ra0, dec0 = 253.0, 33.0
    nx, ny = 128, 128
    exp_id = "9000001"
    hdr = _tan_header(ra0, dec0, nx, ny)
    rng = np.random.default_rng(11)
    sci = rng.normal(100.0, 4.0, size=(ny, nx)).astype(np.float32)
    wht = np.ones((ny, nx), dtype=np.float32)
    flg = np.zeros((ny, nx), dtype=np.int16)

    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci, header=hdr)]).writeto(
        camp / "exposures" / f"{exp_id}p.fits.fz"
    )
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(wht, header=hdr)]).writeto(
        camp / "exposures" / f"{exp_id}p.weight.fits.fz"
    )
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flg, header=hdr)]).writeto(
        camp / "exposures" / f"{exp_id}p.flag.fits.fz"
    )

    tile_hdr = _tan_header(ra0, dec0, nx, ny)
    tile_hdr.add_history(f"SWarp input: {exp_id}p.fits")
    fits.PrimaryHDU(data=sci, header=tile_hdr).writeto(
        camp / "tiles" / "CFIS.253.246.r.fits"
    )
    _write_psfex_file(psf_dir / f"star_split_ratio_80-{exp_id}-0.psf")

    # Miniature SKiLLS + TRILEGAL feather inputs
    n_g = 40
    skills_path = tmp_path / "skills_part0.feather"
    g_ra = ra0 + rng.uniform(-0.002, 0.002, n_g)
    g_dec = dec0 + rng.uniform(-0.002, 0.002, n_g)
    feather.write_feather(
        pa.table(
            {
                "index": np.arange(n_g, dtype=np.int64),
                "ra": g_ra,
                "dec": g_dec,
                "Re_arcsec": np.full(n_g, 0.45),
                "BA": np.full(n_g, 0.7),
                "shape/sersic_n": np.ones(n_g),
                "PA_random": rng.uniform(0.0, 180.0, n_g),
                **{
                    f"{b}_SDSS_apparent_corr": np.full(n_g, 21.5) + dm
                    for b, dm in zip("ugriz", (1.2, 0.6, 0.0, -0.3, -0.5))
                },
                "zobs": np.linspace(0.2, 1.0, n_g),
            }
        ),
        skills_path,
    )
    stars_in = tmp_path / "trilegal_9band_45.0_-31.0_10deg2_default.feather"
    feather.write_feather(
        pa.table(
            {
                "index": np.arange(200, dtype=np.int64),
                "u": np.full(200, 23.0),
                "g": np.full(200, 21.0),
                "r": rng.uniform(18.0, 22.0, 200),
                "i": np.full(200, 19.0),
            }
        ),
        stars_in,
    )

    out_root = tmp_path / "sims"
    psf_dict_path = out_root / "psf_dict_grid_1.pickle"
    cfg = {
        "campaign_dir": str(camp),
        "output_root": str(out_root),
        "layout": "grid",
        "sim_num": 1,
        "branches": ["1z2z", "1p2z", "1m2z"],
        "shear": 0.025,
        "seed": 42,
        "grid_spacing_arcsec": 12.0,
        "skills": str(skills_path),
        "mag_column": "r_SDSS_apparent_corr",
        "mag_range": [15.0, 27.0],
        "psf": {"model": "psfex", "psfex_models": str(psf_dir), "vary": False},
        "psf_dict": str(psf_dict_path),
        "star_population": {
            "catalogues": [str(stars_in)],
            "mag_range": [17.5, 26.0],
            "tile_density_per_deg2": 50000.0,
        },
    }

    return cfg, out_root, exp_id, (ny, nx)


def test_end_to_end_narcissus_campaign_crn_and_roundtrip(tmp_path):
    """Run narcissus generation on a miniature staged CFIS campaign.

    Verifies:
    - multi-branch exposure MEFs, shared CRN noise (exact zero sky residual
      between 1p2z and 1m2z away from objects),
    - truth.fits / stars.fits compatibility with load_truth / load_stars,
    - psf_dict and ccds.parquet output,
    - SWarp coaddition when swarp is on PATH (full container CI checks this).
    """
    cfg, out_root, exp_id, (ny, nx) = _mini_campaign(tmp_path)
    psf_dict_path = out_root / "psf_dict_grid_1.pickle"
    psf_dir = tmp_path / "exp_psf"

    has_swarp = bool(shutil.which("swarp") or shutil.which("SWarp"))
    run = gen.run_campaign(cfg, jobs=1, shard=(0, 1) if not has_swarp else None)
    if not has_swarp:
        gen.finish(run)

    # Check exposures and exact CRN sky noise sharing across sheared arms
    img_p = fits.getdata(
        out_root / "1p2z_grid_1/images/SP_exp" / f"simu_image-{exp_id}.fits", 1
    )
    img_m = fits.getdata(
        out_root / "1m2z_grid_1/images/SP_exp" / f"simu_image-{exp_id}.fits", 1
    )
    assert img_p.shape == (ny, nx)
    # Border pixels away from injected galaxies have identical CRN sky noise
    diff = img_p - img_m
    assert np.any(np.abs(diff) > 0.0)  # sheared galaxies genuinely differ
    assert float(np.median(np.abs(diff))) < 1e-4  # sky noise cancels identically

    # Check truth.fits, stars.fits, basic_info.txt, psf_dict
    ra_t, dec_t, z_t, flux_t = load_truth(
        out_root / "1p2z_grid_1/catalogues/input/truth.fits"
    )
    assert len(ra_t) > 0
    assert np.all(np.isfinite(z_t)) and np.all(flux_t > 0)
    s_ra, s_dec, s_mag = load_stars(
        out_root / "1p2z_grid_1/catalogues/input/stars.fits"
    )
    assert len(s_ra) >= 0 and len(s_ra) == len(s_dec) == len(s_mag)

    info = (out_root / "1p2z_grid_1/basic_info.txt").read_text()
    assert "g_cosmic = 0.025 0.0" in info
    assert "generator = narcissus" in info

    with open(psf_dict_path, "rb") as fh:
        pdict = pickle.load(fh)
    assert f"{exp_id}-0" in pdict
    assert "VIGNET" in pdict[f"{exp_id}-0"]
    assert "HSM_T_PSF" in pdict[f"{exp_id}-0"]["SHAPES"]

    if has_swarp:
        coadd_img = (
            out_root / "1p2z_grid_1/images/SP_tiles/CFIS_simu_image-253-246.fits"
        )
        assert coadd_img.exists()
        hist = "\n".join(str(x) for x in fits.getheader(coadd_img)["HISTORY"])
        assert f"simu_image-{exp_id}.fits" in hist

    # Resume idempotence: second run skips completed exposure and leaves data unchanged
    gen.run_campaign(cfg, jobs=1, shard=(0, 1) if not has_swarp else None)
    img_p_again = fits.getdata(
        out_root / "1p2z_grid_1/images/SP_exp" / f"simu_image-{exp_id}.fits", 1
    )
    np.testing.assert_array_equal(img_p, img_p_again)

    # Skills layout + vary=True + real-sky Balrog (bg='real', dynamic weights)
    out_balrog = tmp_path / "sims_balrog"
    cfg_balrog = {
        **cfg,
        "output_root": str(out_balrog),
        "layout": "skills",
        "branches": ["1z2z", "1p2z"],
        "bg": "real",
        "physics": "native",
        "psf": {"model": "psfex", "psfex_models": str(psf_dir), "vary": True},
        "psf_dict": str(out_balrog / "psf_dict_skills_1.pickle"),
    }
    cfg_balrog.pop("grid_spacing_arcsec")
    run_b = gen.run_campaign(
        cfg_balrog, jobs=1, shard=(0, 1) if not has_swarp else None
    )
    if not has_swarp:
        gen.finish(run_b)
    wht_z = fits.getdata(
        out_balrog / "1z2z_skills_1/images/SP_exp" / f"simu_weight-{exp_id}.fits", 1
    )
    wht_p = fits.getdata(
        out_balrog / "1p2z_skills_1/images/SP_exp" / f"simu_weight-{exp_id}.fits", 1
    )
    assert wht_z.shape == (ny, nx) and wht_p.shape == (ny, nx)
    assert float(wht_z.min()) < 1.0  # shot-noise variance updated dynamic weights


def test_chromatic_switch_off_is_identical_and_on_changes_images(tmp_path):
    """``chromatic.enabled: false`` reproduces the colour-blind images exactly;
    ``enabled: true`` writes one spectrum per galaxy plus the star templates and
    draws different images from the same truth."""
    cfg, out_root, exp_id, _ = _mini_campaign(tmp_path)
    cfg["branches"] = ["1z2z"]
    image = f"1z2z_grid_1/images/SP_exp/simu_image-{exp_id}.fits"

    def draw(name, chromatic):
        run_cfg = {**cfg, "output_root": str(tmp_path / name)}
        run_cfg.pop("psf_dict")
        if chromatic is not None:
            run_cfg["chromatic"] = chromatic
        gen.run_campaign(run_cfg, jobs=1, shard=(0, 1))
        return fits.getdata(tmp_path / name / image, 1), tmp_path / name

    plain, _ = draw("plain", None)
    off, _ = draw("off", {"enabled": False})
    on, on_root = draw("on", {"enabled": True, "n_render": 3})
    np.testing.assert_array_equal(off, plain)
    assert not np.array_equal(on, plain)

    truth = Table.read(on_root / "grid_1_shared/truth.fits")
    stars = Table.read(on_root / "grid_1_shared/stars.fits")
    with np.load(on_root / "grid_1_shared/seds.npz") as seds:
        weights, sed_id = seds["weights"], seds["sed_id"]
    assert weights.shape == (len(truth) + 28, 32)
    np.testing.assert_allclose(weights.sum(1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(sed_id[: len(truth)], np.arange(len(truth)))
    assert len(sed_id) == len(truth) + len(stars)
    assert np.all(sed_id[len(truth) :] >= len(truth))
    # Same sky with and without colour: truth positions and fluxes match.
    off_truth = Table.read(tmp_path / "off/grid_1_shared/truth.fits")
    np.testing.assert_array_equal(truth["RA"], off_truth["RA"])
    np.testing.assert_array_equal(truth["MAG_R"], off_truth["MAG_R"])
    # Chromatic PSFs keep each object's flux: totals agree to well under a percent.
    assert abs(on.sum() / plain.sum() - 1.0) < 2e-3


def test_sky_bbox_index_matches_near_bbox_exactly():
    """Dec-sorted _SkyBBoxIndex reproduces _near_bbox indices bit-for-bit."""
    rng = np.random.default_rng(7)
    n = 50_000
    ra = rng.uniform(0.0, 360.0, n)
    dec = rng.uniform(-10.0, 85.0, n)
    # Include exact boundary points
    dec[0], ra[0] = 35.0 - 0.06, 150.0
    dec[1], ra[1] = 35.5 + 0.06, 150.2
    idx = gen._SkyBBoxIndex(ra, dec)
    boxes = [
        (150.0, 150.4, 35.0, 35.5),  # interior
        (0.02, 0.4, 20.0, 20.5),  # lo < 0 wrap
        (359.7, 359.99, 20.0, 20.5),  # hi > 360 wrap
        (359.8, 0.2, 45.0, 45.5),  # ra_min > ra_max wrap
        (120.0, 121.0, 80.0, 81.0),  # high dec (large cos_d pad)
        (10.0, 10.2, -25.0, -24.5),  # empty box
    ]
    for ra_min, ra_max, dec_min, dec_max in boxes:
        expected = np.flatnonzero(
            gen._near_bbox(ra, dec, ra_min, ra_max, dec_min, dec_max)
        )
        got = idx.query(ra_min, ra_max, dec_min, dec_max)
        np.testing.assert_array_equal(got, expected)
