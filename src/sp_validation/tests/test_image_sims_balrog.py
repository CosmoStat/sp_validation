"""Tests for real-sky Balrog injection (:mod:`sp_validation.image_sims.balrog`)
and matched-only Balrog scoring in :mod:`sp_validation.image_sims.score`.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.io import fits

from sp_validation.image_sims import balrog
from sp_validation.image_sims import generate as gen
from sp_validation.image_sims import score as im_score
from sp_validation.tests.test_image_sims_generate import _write_synthetic_set_and_run


def test_inject_ccd_arrays_strict_noise_ordering():
    rng = np.random.default_rng(1)
    # Real MegaCam int16 exposure with overscan (x < 4), dead (<= 0), and saturated (32760).
    real_img = rng.integers(450, 550, size=(32, 32), dtype=np.int16)
    real_img[14, 14] = 0      # dead pixel
    real_img[16, 16] = 32760  # already saturated
    real_wgt = np.full((32, 32), 0.01, dtype=np.float32)
    light = np.zeros((32, 32), dtype=np.float32)
    light[12:20, 2:20] = 200.0
    light[15, 15] = 1e6  # saturates
    unit = rng.standard_normal((32, 32)).astype(np.float32)

    out_img, out_wgt = balrog.inject_ccd_arrays(
        real_img, real_wgt, light, unit, datasec=(4, 30, 0, 30)
    )
    assert out_img.dtype == np.int16
    assert balrog.CEILING == 32760.0
    # Uninjected pixels, overscan (x < 4), dead (0), and already saturated (32760) stay bit-identical.
    bg_mask = light <= 0
    np.testing.assert_array_equal(out_img[bg_mask], real_img[bg_mask])
    np.testing.assert_array_equal(out_img[:, :4], real_img[:, :4])
    assert out_img[14, 14] == 0
    assert out_img[16, 16] == 32760
    np.testing.assert_array_equal(out_wgt[bg_mask], real_wgt[bg_mask])
    # Newly saturated pixel clips at 32760 (MegaCam int16 saturation ceiling).
    assert out_img[15, 15] == 32760
    # Inverse-variance weight decreased by injected source shot variance.
    expected_w = 1.0 / (1.0 / 0.01 + 200.0 / balrog.GAIN)
    assert out_wgt[13, 13] == pytest.approx(expected_w, rel=1e-5)


def test_faint_light_survives_the_rounding_to_counts():
    """Light far below one count per pixel keeps its mean in int16 images."""
    rng = np.random.default_rng(3)
    shape = (1000, 1000)
    real_img = rng.integers(300, 340, size=shape, dtype=np.int16)
    light = np.full(shape, 0.05, dtype=np.float32)
    out, _ = balrog.inject_ccd_arrays(
        real_img, np.ones(shape, np.float32), light,
        rng.standard_normal(shape, dtype=np.float32), dither=rng.random(shape, dtype=np.float32),
    )
    added = out.astype(float) - real_img
    assert added.mean() == pytest.approx(0.05, abs=4 * added.std() / 1000)


def test_injected_light_comes_back_from_the_serial_cti_correction():
    """ShapePipe's correction of an injected chip gives the corrected chip plus the light."""
    cti = pytest.importorskip("shapepipe.modules.split_exp_package.serial_cti")
    rng = np.random.default_rng(5)
    sky = np.rint(rng.normal(400.0, 16.0, cti.MEGACAM_SHAPE)).astype(np.int16)
    ccd = 14  # one of the strongest pairs of traps
    yy, xx = np.mgrid[-10:11, -10:11]
    star = 2000.0 * np.exp(-(xx**2 + yy**2) / 2 / 2.0**2)
    light = np.zeros(cti.MEGACAM_SHAPE, dtype=np.float32)
    # Far from either amplifier, in both halves, on many rows to beat the sky noise down.
    at = [(y, x) for y in range(60, 4500, 40) for x in (900, 1200)]
    for y, x in at:
        light[y - 10 : y + 11, x - 10 : x + 11] += star
    nothing = np.zeros_like(light)

    def corrected(trap_density):
        chip, _ = balrog.inject_ccd_arrays(
            sky, np.ones_like(light), light, nothing, trap_density=trap_density,
            dither=rng.random(light.shape, dtype=np.float32), datasec=balrog.DEFAULT_DATASEC,
        )
        chips = [np.zeros(cti.MEGACAM_SHAPE, np.int16)] * 40
        chips[ccd] = chip
        before = [np.zeros(cti.MEGACAM_SHAPE, np.int16)] * 40
        before[ccd] = sky.copy()
        cti.correct_serial_cti(chips)
        cti.correct_serial_cti(before)
        got = chips[ccd].astype(float) - before[ccd]
        # Mean stamp, the right half mirrored so that both amplifiers lie to the left.
        return np.mean(
            [got[y - 10 : y + 11, x - 10 : x + 11][:, :: 1 if x < 1056 else -1] for y, x in at], axis=0
        )

    def trail(stamp):
        """Light right of the centre minus left of it, as a share of the whole."""
        return (stamp[:, 11:].sum() - stamp[:, :10].sum()) / stamp.sum()

    through = corrected(cti.RHO_BY_AMP[ccd])
    assert through.sum() == pytest.approx(star.sum(), rel=2e-3)
    assert abs(trail(through)) < 0.2 * abs(trail(corrected(None)))


def test_stable_tile_seed_and_wing_fft_sizing():
    # Deterministic across calls and independent of PYTHONHASHSEED.
    s1 = balrog._stable_seed("207.257")
    s2 = balrog._stable_seed("207.257")
    s3 = balrog._stable_seed("182.277")
    assert s1 == s2 and s1 != s3
    assert 0 <= s1 < 2**31
    # Full 101-px PSF wing forces stamp >= 101 and FFT >= 256 (no wraparound).
    side, fft = balrog._stamp_and_fft_for_psf(65, 128, balrog.WING_SIZE)
    assert side >= 101 and side % 2 == 1
    assert fft >= side + balrog.WING_SIZE
    assert fft >= 256


def test_inject_coadd_arrays_hsc_and_weight_modes():
    rng = np.random.default_rng(7)
    base_img = rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)
    base_var = np.full((32, 32), 0.04, dtype=np.float32)
    base_mask = np.zeros((32, 32), dtype=np.int32)
    base_mask[0, 0] = 1  # BAD bit
    base_img[11, 11] = 2500.0  # already above HSC g/z saturation -> must stay untouched!
    light = np.zeros((32, 32), dtype=np.float32)
    light[10:18, 10:18] = 50.0
    light[14, 14] = 5000.0  # saturates HSC g/z (1500.0)
    unit = rng.standard_normal((32, 32)).astype(np.float32)

    out_i, out_v, out_m = balrog.inject_coadd_arrays(
        base_img,
        base_var,
        light,
        unit,
        per_count=0.02,
        saturation=balrog.SATURATION["g"],
        is_variance=True,
        base_mask=base_mask,
        sat_bit=1,
    )
    bg = light <= 0
    np.testing.assert_array_equal(out_i[bg], base_img[bg])
    np.testing.assert_array_equal(out_v[bg], base_var[bg])
    np.testing.assert_array_equal(out_m[bg], base_mask[bg])
    assert out_i[11, 11] == pytest.approx(2500.0)
    assert out_v[11, 11] == pytest.approx(0.04)
    assert out_i[14, 14] == pytest.approx(balrog.SATURATION["g"])
    assert (out_m[14, 14] & (1 << 1)) != 0
    assert (out_m[12, 12] & (1 << 1)) == 0
    assert out_v[12, 12] == pytest.approx(0.04 + 50.0 * 0.02, rel=1e-5)

    # Inverse-variance weight mode (u / i coadds).
    base_wgt = np.full((32, 32), 25.0, dtype=np.float32)
    out_iu, out_wu, out_mu = balrog.inject_coadd_arrays(
        base_img,
        base_wgt,
        light,
        unit,
        per_count=0.5,
        saturation=balrog.SATURATION["u"],
        is_variance=False,
    )
    assert out_mu is None
    np.testing.assert_array_equal(out_iu[bg], base_img[bg])
    np.testing.assert_array_equal(out_wu[bg], base_wgt[bg])
    assert out_wu[12, 12] == pytest.approx(1.0 / (1.0 / 25.0 + 50.0 * 0.5), rel=1e-5)


def test_correlated_coadd_noise_and_per_count():
    rng = np.random.default_rng(11)
    corr = balrog._correlated_coadd_unit_noise((128, 128), "g", rng)
    assert corr.std() == pytest.approx(1.0, abs=0.03)
    lag1 = float(np.mean(corr[:, :-1] * corr[:, 1:]))
    assert lag1 < -0.02  # negative Subaru Lanczos lag-1 correlation

    # Verify _measure_coadd_per_count recovers variance slope.
    img = rng.normal(0.0, 1.0, size=(200, 200)).astype(np.float32)
    img[:60, :60] = 40.0
    var = (1.0 + 0.05 * np.maximum(img, 0.0)).astype(np.float32)
    bad = np.zeros_like(img, dtype=bool)
    pc = balrog._measure_coadd_per_count(img, var, bad, "g", {})
    assert pc == pytest.approx(0.05, rel=0.05)


def test_zero_points_undo_what_shapepipe_multiplies_its_fluxes_by(tmp_path):
    """Drawn light of magnitude m is m again after ``gaia_zp`` and ``psf_wing_corr``."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    record = {
        "gaia_zp": {"u": {"d_mag": 0.026}, "i": {"d_mag": 0.025}, "g": {"d_mag": -0.02}, "r": {"d_mag": 0.0}},
        "band_info": {b: {"psf_wing_corr": w} for b, w in {"u": 1.011, "i": 1.028, "g": 1.012, "r": 1.0}.items()},
    }
    path = tmp_path / "products/tiles/20/207.257/tractor_phot-207.257.parquet"
    path.parent.mkdir(parents=True)
    schema = pa.schema([("a", pa.int8())], metadata={"shapepipe_tractor": json.dumps(record)})
    pq.write_table(schema.empty_table(), path)
    zp = balrog.Uninjected(tmp_path).zero_points("207.257")
    for band, nominal in {"u": 30.0, "i": 30.0}.items():
        counts = 10 ** (-0.4 * (22.0 - zp[band]))
        flux = counts * record["band_info"][band]["psf_wing_corr"] * 10 ** (0.4 * record["gaia_zp"][band]["d_mag"])
        assert nominal - 2.5 * np.log10(flux) == pytest.approx(22.0)
    assert zp["g"] == pytest.approx(27.02)  # the Subaru PSF is drawn with its wings
    assert zp["r"] == 30.0


def test_generate_run_pair_dispatches_bg_real(tmp_path, monkeypatch):
    set_dir = tmp_path / "set"
    (set_dir / "blocks").mkdir(parents=True)
    (set_dir / "blocks" / "00.json").write_text(json.dumps({"tiles": ["182.277"]}))

    captured = {}

    def fake_balrog(block_path, s_dir, pair, **kwargs):
        captured["block_path"] = Path(block_path)
        captured["set_dir"] = Path(s_dir)
        captured["pair"] = pair
        captured["kwargs"] = kwargs
        return {"pair": pair, "bg": "real", "arms": ["1p2z", "1m2z", "1z2p", "1z2m"]}

    monkeypatch.setattr(balrog, "draw_real_sky_block", fake_balrog)
    res = gen.run_pair(
        {
            "set_dir": str(set_dir),
            "real_dir": "/real/exps",
            "kit_dir": "/kit",
            "gaia_cat": "/aux/gaia.h5",
            "dust_map": "/aux/sfd_ebv.fits",
            "bands": ["g", "z"],
            "uninjected": "/uninjected",
        },
        "00",
        bg="real",
        workers=4,
    )
    assert res["bg"] == "real"
    assert captured["pair"] == "00"
    assert captured["kwargs"]["real_dir"] == "/real/exps"
    assert captured["kwargs"]["dust_map"] == "/aux/sfd_ebv.fits"
    assert captured["kwargs"]["bands"] == ["g", "z"]
    assert captured["kwargs"]["uninjected"] == "/uninjected"
    assert captured["kwargs"]["workers"] == 4


def test_generate_run_pair_dispatches_bg_twin(tmp_path, monkeypatch):
    set_dir = tmp_path / "set"
    (set_dir / "blocks").mkdir(parents=True)
    (set_dir / "blocks" / "00.json").write_text(json.dumps({"tiles": ["182.277"]}))

    captured = {}

    def fake_twin(block_path, s_dir, pair, **kwargs):
        captured["pair"] = pair
        captured["kwargs"] = kwargs
        return {"pair": pair, "bg": "twin", "arms": ["1p2z", "1m2z", "1z2p", "1z2m"]}

    monkeypatch.setattr(balrog, "draw_twin_sky_block", fake_twin)
    res = gen.run_pair(
        {
            "set_dir": str(set_dir),
            "real_dir": "/real",
            "dust_map": "/aux/sfd_ebv.fits",
            "donor_catalogue": "/real/cat.fits",
            "truth_source": "/real/truth/00.npz",
            "psf_dir": "/psfs",
            "bands": ["g", "z"],
        },
        "00",
        bg="twin",
        workers=4,
    )
    assert res["bg"] == "twin"
    assert captured["pair"] == "00"
    assert captured["kwargs"]["dust_map"] == "/aux/sfd_ebv.fits"
    assert captured["kwargs"]["donor_catalogue"] == "/real/cat.fits"
    assert captured["kwargs"]["truth_source"] == "/real/truth/00.npz"
    assert captured["kwargs"]["psf_dir"] == "/psfs"
    assert captured["kwargs"]["bands"] == ["g", "z"]


def test_inject_one_coadd_band_preserves_hsc_psf_hdus_and_writes_u_weight(tmp_path, monkeypatch):
    """Verify _inject_one_coadd_band keeps HSC HDUs 4+ verbatim, updates IMAGE/MASK/VARIANCE
    only on injected pixels, and writes both image and weight FITS for u/i coadds."""
    import sys
    import types

    # Build a realistic minimal WCS header for a 64x64 cutout.
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 182.277
    hdr["CRVAL2"] = 48.85
    hdr["CRPIX1"] = 32.5
    hdr["CRPIX2"] = 32.5
    hdr["CD1_1"] = -5.16e-5
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = 5.16e-5

    # 1. Mock real HSC g coadd with HDU 0 + IMAGE/MASK/VARIANCE + 2 PSF archive HDUs (HDUs 4, 5).
    base_img = np.full((64, 64), 0.1, dtype=np.float32)
    base_mask = np.zeros((64, 64), dtype=np.int32)
    base_mask[2, 2] = 1
    mask_hdr = hdr.copy()
    mask_hdr["MP_BAD"] = 0
    mask_hdr["MP_SAT"] = 1
    mask_hdr["MP_NO_DATA"] = 8
    base_var = np.full((64, 64), 0.04, dtype=np.float32)
    prim_hdr = fits.Header([("AR_HDU", 5), ("PSF_ID", 42), ("FILTER", "HSC-G")])
    ar_col = fits.Column(name="DATA", format="J", array=np.array([10, 20, 30], dtype=np.int32))
    vla_rows = np.empty(2, dtype=object)
    vla_rows[0] = np.frombuffer(b"SkyWcs-row-0", dtype=np.uint8)
    vla_rows[1] = np.frombuffer(b"SkyWcs-row-1-longer", dtype=np.uint8)
    vla_col = fits.Column(name="wcs", format="QB()", array=vla_rows)
    ar_hdu1 = fits.BinTableHDU.from_columns([ar_col], header=fits.Header([("AR_NAME", "CoaddPsf")]))
    ar_hdu2 = fits.BinTableHDU.from_columns([vla_col], header=fits.Header([("AR_NAME", "SkyWcs")]))

    g_path = tmp_path / "calexp-CFIS_182_277.fits"
    fits.HDUList([
        fits.PrimaryHDU(header=prim_hdr),
        fits.ImageHDU(base_img, header=hdr),
        fits.ImageHDU(base_mask, header=mask_hdr),
        fits.ImageHDU(base_var, header=hdr),
        ar_hdu1,
        ar_hdu2,
    ]).writeto(g_path, overwrite=True)

    truth_path = tmp_path / "truth.npz"
    np.savez(
        truth_path,
        centre=np.array([182.277, 48.85]),
        gal_X0=np.array([0.0], dtype=np.float32),
        gal_Y0=np.array([0.0], dtype=np.float32),
        gal_MAG=np.array([22.0], dtype=np.float32),
        gal_MAG_g=np.array([22.5], dtype=np.float32),
        gal_MAG_u=np.array([23.0], dtype=np.float32),
        gal_HLR=np.array([0.3], dtype=np.float32),
        gal_N=np.array([1.0], dtype=np.float32),
        gal_G1_1p2z=np.array([0.05], dtype=np.float32),
        gal_G2_1p2z=np.array([0.0], dtype=np.float32),
    )

    # Stub narcissus helpers cleanly so the test runs without JAX/galsim overhead.
    fake_chip = types.ModuleType("narcissus.images.chip")
    fake_chip.pin_worker = lambda: None
    fake_chip.stamp_index = lambda m, h: np.zeros(len(m), dtype=int)

    class _FakeHscPsf:
        def __init__(self, _p):
            pass

        def evaluate_batch(self, qx, qy, sz=51):
            p = np.zeros((len(qx), sz, sz), dtype=np.float32)
            p[:, sz // 2, sz // 2] = 1.0
            return p, np.ones(len(qx), dtype=bool)

    class _FakeStackedPsf:
        def __init__(self, *a, **kw):
            pass

        def evaluate(self, _x, _y):
            p = np.zeros((51, 51), dtype=np.float32)
            p[25, 25] = 1.0
            return p

    fake_coadd = types.ModuleType("narcissus.images.five_band.draw_coadd")
    fake_coadd.HscPsf = _FakeHscPsf
    fake_coadd.StackedPsf = _FakeStackedPsf

    fake_chrom = types.ModuleType("narcissus.images.psf.chromatic")
    fake_chrom.chip_psf_moments = lambda p, pixel_scale=0.187: (0.0, 0.0, 0.5)
    fake_chrom.subaru_growth = lambda b, bln, area: np.zeros_like(bln)

    cal_called = {}

    def _fake_calibrate_band(img, ivar, good, cell=200, inplace=False):
        cal_called["shape"] = img.shape
        cal_called["cell"] = cell
        med = float(np.median(img[good])) if np.any(good) else 0.0
        return (img - med).astype(np.float32), ivar, {"bkg_med": med}

    fake_tile = types.ModuleType("shapepipe.modules.tractor_package.tile")
    fake_tile.calibrate_band = _fake_calibrate_band

    for name, mod in [
        ("narcissus", types.ModuleType("narcissus")),
        ("narcissus.images", types.ModuleType("narcissus.images")),
        ("narcissus.images.five_band", types.ModuleType("narcissus.images.five_band")),
        ("narcissus.images.psf", types.ModuleType("narcissus.images.psf")),
        ("narcissus.images.chip", fake_chip),
        ("narcissus.images.five_band.draw_coadd", fake_coadd),
        ("narcissus.images.psf.chromatic", fake_chrom),
        ("shapepipe", types.ModuleType("shapepipe")),
        ("shapepipe.modules", types.ModuleType("shapepipe.modules")),
        ("shapepipe.modules.tractor_package", types.ModuleType("shapepipe.modules.tractor_package")),
        ("shapepipe.modules.tractor_package.tile", fake_tile),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(
        balrog,
        "_wcs_jacobians",
        lambda _h, x1, y1: np.broadcast_to(
            np.array([[-0.186, 0.0], [0.0, 0.186]], dtype=np.float32), (len(x1), 2, 2)
        ).copy(),
    )

    def _fake_render(canvas, x, y, flux, *_a, **_kw):
        for a, b, f in zip(x, y, flux):
            canvas[int(round(b)) - 2 : int(round(b)) + 3, int(round(a)) - 2 : int(round(a)) + 3] += f / 25.0

    monkeypatch.setattr(balrog, "_render_stamps_on_canvas", _fake_render)

    monkeypatch.setattr(
        balrog,
        "_evaluate_hsc_coadd_psfs",
        lambda _p, ra, dec, **_kw: (
            np.eye(51, dtype=np.float32)[None].repeat(len(ra), axis=0) / 51.0,
            np.ones(len(ra), dtype=bool),
        ),
    )

    out_dir = tmp_path / "out"
    gaia_p = tmp_path / "gaia.npz"
    np.savez(
        gaia_p,
        ra=np.array([182.277]),
        dec=np.array([48.85]),
        phot_g_mean_mag=np.array([19.0]),
    )
    tile, band, n_act = balrog._inject_one_coadd_band((
        "182.277", "g", {"seed": 42}, str(truth_path),
        str(g_path), "", str(out_dir), ["1p2z"], str(gaia_p), True, True,
        None, None, 27.0, False,
    ))
    assert (tile, band, n_act) == ("182.277", "g", 1)
    out_g = out_dir / "1p2z" / "bands" / "calexp-CFIS_182_277.fits"
    assert out_g.is_file()
    with fits.open(out_g) as h:
        assert len(h) == 6
        assert h[0].header["PSF_ID"] == 42
        assert h[4].header["AR_NAME"] == "CoaddPsf"
        assert h[5].header["AR_NAME"] == "SkyWcs"
        np.testing.assert_array_equal(h[4].data["DATA"], np.array([10, 20, 30], dtype=np.int32))
        assert bytes(h[5].data["wcs"][0]) == b"SkyWcs-row-0"
        assert bytes(h[5].data["wcs"][1]) == b"SkyWcs-row-1-longer"
        # Corner pixel untouched, centre pixels increased.
        assert h[1].data[0, 0] == pytest.approx(0.1)
        assert h[3].data[0, 0] == pytest.approx(0.04)
        assert h[2].data[2, 2] == 1
        assert h[1].data[32, 32] > 1.0
        assert h[3].data[32, 32] > 0.04

    # 2. u-band coadd writes both image and .weight.fits with untouched background (as_data -> tiles/).
    u_path = tmp_path / "CFIS.182.277.u.fits"
    uw_path = tmp_path / "CFIS.182.277.u.weight.fits"
    fits.PrimaryHDU(base_img, header=hdr).writeto(u_path, overwrite=True)
    fits.PrimaryHDU(np.full((64, 64), 25.0, dtype=np.float32), header=hdr).writeto(uw_path, overwrite=True)
    tile_u, band_u, n_act_u = balrog._inject_one_coadd_band((
        "182.277", "u", {"seed": 42}, str(truth_path),
        str(u_path), str(uw_path), str(out_dir), ["1p2z"], str(gaia_p), True, True,
        None, None, 30.0, True,
    ))
    assert (tile_u, band_u, n_act_u) == ("182.277", "u", 1)
    out_u = out_dir / "1p2z" / "tiles" / "CFIS.182.277.u.fits"
    out_uw = out_dir / "1p2z" / "tiles" / "CFIS.182.277.u.weight.fits"
    assert out_u.is_file() and out_uw.is_file()
    assert cal_called == {"shape": (64, 64), "cell": 64}
    with fits.open(out_u) as hu, fits.open(out_uw) as huw:
        assert hu[0].data[0, 0] == pytest.approx(0.1)
        assert huw[0].data[0, 0] == pytest.approx(25.0)
        assert hu[0].data[32, 32] > 1.0
        assert huw[0].data[32, 32] < 25.0


def test_score_matched_only_rejects_unsheared_real_sky_galaxies(tmp_path):
    """Real-sky Balrog scoring (matched_only=True) recovers injected m even when
    unsheared real-sky galaxies dominate the catalogue."""
    set_dir, run_dir = _write_synthetic_set_and_run(
        tmp_path, m_inject=(0.015, -0.010), with_z=False, run_name="balrog_run"
    )
    # Mix 400 unsheared real-sky galaxies far from truth positions into every tile.
    rng = np.random.default_rng(99)
    for cat_path in sorted(run_dir.rglob("final_cat-*.hdf5")):
        with h5py.File(cat_path, "r") as f:
            cols = {k: f[k][:] for k in f.keys()}
        n_old = len(cols["RA"])
        n_bg = 400
        # Place background galaxies offset by ~25 arcsec so they don't match truth.
        ra_bg = cols["RA"][0] + rng.uniform(-0.18, 0.18, n_bg)
        dec_bg = cols["DEC"][0] + rng.uniform(-0.18, 0.18, n_bg)
        # Ensure at least 3" separation from every injected truth position in this file.
        for j in range(n_bg):
            while np.min(np.hypot((ra_bg[j] - cols["RA"]) * np.cos(np.radians(dec_bg[j])), dec_bg[j] - cols["DEC"])) < 3.0 / 3600.0:
                ra_bg[j] = cols["RA"][0] + rng.uniform(-0.18, 0.18)
                dec_bg[j] = cols["DEC"][0] + rng.uniform(-0.18, 0.18)
        new_cols = {}
        for k, arr in cols.items():
            if k in ("RA", "XWIN_WORLD") or k.startswith("NGMIX_RA_"):
                new_cols[k] = np.concatenate([arr, ra_bg])
            elif k in ("DEC", "YWIN_WORLD") or k.startswith("NGMIX_DEC_"):
                new_cols[k] = np.concatenate([arr, dec_bg])
            elif k.startswith("NGMIX_G1_") or k.startswith("NGMIX_G2_"):
                # Unsheared real galaxies: pure zero-mean shape noise, no g_in!
                if "PSF" in k:
                    new_cols[k] = np.concatenate([arr, np.full(n_bg, 0.01)])
                else:
                    step_g = 0.0
                    if k.endswith("_1P") and "G1" in k:
                        step_g = 0.85 * 0.01
                    elif k.endswith("_1M") and "G1" in k:
                        step_g = -0.85 * 0.01
                    elif k.endswith("_2P") and "G2" in k:
                        step_g = 0.85 * 0.01
                    elif k.endswith("_2M") and "G2" in k:
                        step_g = -0.85 * 0.01
                    new_cols[k] = np.concatenate(
                        [arr, rng.normal(0.0, 0.005, n_bg) + step_g]
                    )
            elif k == "NUMBER":
                new_cols[k] = np.concatenate([arr, np.arange(n_old + 1, n_old + n_bg + 1, dtype=arr.dtype)])
            else:
                new_cols[k] = np.concatenate([arr, np.repeat(arr[0:1], n_bg)])
        with h5py.File(cat_path, "w") as f:
            for k, v in new_cols.items():
                f.create_dataset(k, data=v)

    # Without matched_only, unsheared real galaxies heavily dilute m toward -0.7.
    rec_unmatched, _ = im_score.score_runs(
        set_dir, [run_dir], by="magnitude", star_mask="none", matched_only=False, workers=1
    )
    m_diluted = rec_unmatched[im_score.PLAIN_LABEL]["all"]["m"][0][0]
    assert m_diluted < -0.5

    # With matched_only=True, exact injected m = +0.0025 (mean of +0.015 and -0.010) is recovered!
    rec_matched, _ = im_score.score_runs(
        set_dir, [run_dir], by="magnitude", star_mask="none", matched_only=True, workers=1
    )
    plain = rec_matched[im_score.PLAIN_LABEL]["all"]
    assert plain["m1"][0][0] == pytest.approx(0.015, abs=0.006)
    assert plain["m2"][0][0] == pytest.approx(-0.010, abs=0.006)
    assert plain["galaxies"][0][0] == pytest.approx(720.0)

    # Now place unsheared real galaxies WITHIN 0.4" of the first 25% of truth positions
    # (replacing those injected galaxies with unsheared real detections) and write an
    # uninjected catalog recording those real galaxies. Without uninjected exclusion,
    # m drops ~-0.25; with uninjected_dir, those positions are excluded and m recovers!
    uninj_dir = tmp_path / "uninjected"
    for cat_path in sorted(run_dir.rglob("final_cat-*.hdf5")):
        tile = cat_path.stem.replace("final_cat-", "")
        block = cat_path.parents[4].name.split("_")[0]
        with h5py.File(cat_path, "r") as f:
            cols = {k: f[k][:] for k in f.keys()}
        n_inj = len(cols["RA"]) - 400
        n_contam = n_inj // 4
        # Make the first n_contam injected rows unsheared real detections.
        for k in list(cols):
            if k.startswith("NGMIX_G1_") or k.startswith("NGMIX_G2_"):
                if "PSF" not in k:
                    step_g = 0.0
                    if k.endswith("_1P") and "G1" in k:
                        step_g = 0.85 * 0.01
                    elif k.endswith("_1M") and "G1" in k:
                        step_g = -0.85 * 0.01
                    elif k.endswith("_2P") and "G2" in k:
                        step_g = 0.85 * 0.01
                    elif k.endswith("_2M") and "G2" in k:
                        step_g = -0.85 * 0.01
                    arr = cols[k].copy()
                    arr[:n_contam] = step_g
                    cols[k] = arr
        with h5py.File(cat_path, "w") as f:
            for k, v in cols.items():
                f.create_dataset(k, data=v)
        # Write the uninjected catalog holding those n_contam real positions (+0.3" offset).
        u_out = uninj_dir / block / "products" / "tiles" / tile[:2] / tile / f"final_cat-{tile}.hdf5"
        u_out.parent.mkdir(parents=True, exist_ok=True)
        if not u_out.exists():
            with h5py.File(u_out, "w") as uf:
                uf.create_dataset("RA", data=cols["RA"][:n_contam] + 0.3 / 3600.0)
                uf.create_dataset("DEC", data=cols["DEC"][:n_contam])

    rec_contam, _ = im_score.score_runs(
        set_dir, [run_dir], by="magnitude", star_mask="none", matched_only=True, workers=1
    )
    assert rec_contam[im_score.PLAIN_LABEL]["all"]["m"][0][0] < -0.20

    rec_clean, _ = im_score.score_runs(
        set_dir, [run_dir], by="magnitude", star_mask="none", matched_only=True,
        uninjected_dir=uninj_dir, exclude_radius_arcsec=1.5, workers=1,
    )
    clean_plain = rec_clean[im_score.PLAIN_LABEL]["all"]
    assert clean_plain["m1"][0][0] == pytest.approx(0.015, abs=0.008)
    assert clean_plain["m2"][0][0] == pytest.approx(-0.010, abs=0.008)
    assert clean_plain["galaxies"][0][0] == pytest.approx(540.0)


def test_draw_twin_unsheared_r_exposure_unmocked(tmp_path):
    """End-to-end unmocked test of ``_draw_twin_unsheared_r_exposure`` with real Narcissus."""
    pytest.importorskip("narcissus.images.bright_stars")
    pytest.importorskip("narcissus.images.chip")
    from narcissus.images.delivered import CEILING as DELIV_CEIL
    from narcissus.images.delivered import sky_level
    from narcissus.images.five_band.draw_r import DEAD_PIXEL, FAINT_LIGHT

    exp = "9999999"
    ra0, dec0 = 207.257, 50.0
    kit_dir = tmp_path / "kit_root"
    (kit_dir / "kit" / "exp").mkdir(parents=True)

    # Minimal 1-chip MegaCam header + PSFEx FITS model (single Gaussian basis).
    prim_hdr = fits.Header([("SIMPLE", True), ("BITPIX", 16), ("NAXIS", 0)])
    chip_hdr = fits.Header()
    chip_hdr["NAXIS"] = 2
    chip_hdr["NAXIS1"] = balrog.CCD_NX + 2 * balrog.OVERSCAN_X
    chip_hdr["NAXIS2"] = balrog.CCD_NY + 32
    chip_hdr["CTYPE1"] = "RA---TAN"
    chip_hdr["CTYPE2"] = "DEC--TAN"
    chip_hdr["CRVAL1"] = ra0
    chip_hdr["CRVAL2"] = dec0
    chip_hdr["CRPIX1"] = balrog.CCD_NX / 2.0 + balrog.OVERSCAN_X
    chip_hdr["CRPIX2"] = balrog.CCD_NY / 2.0
    chip_hdr["CD1_1"] = -0.187 / 3600.0
    chip_hdr["CD1_2"] = 0.0
    chip_hdr["CD2_1"] = 0.0
    chip_hdr["CD2_2"] = 0.187 / 3600.0
    chip_hdr["PHOTZP"] = 30.0
    chip_hdr["GAIN"] = 1.585

    yy, xx = np.mgrid[-25:26, -25:26]
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * 2.0**2)).astype(np.float32)
    psf /= psf.sum()
    psf_hdr = fits.Header([
        ("POLDEG1", 0), ("POLZERO1", 1056.5), ("POLSCAL1", 1024.0),
        ("POLZERO2", 2306.5), ("POLSCAL2", 2306.0), ("PSF_SAMP", 1.0),
    ])
    psf_col = fits.Column(
        name="PSF_MASK", format=f"{psf.size}E", dim="(51,51,1)", array=psf.reshape(1, 1, 51, 51)
    )
    psf_hdul = fits.HDUList([
        fits.PrimaryHDU(),
        fits.BinTableHDU.from_columns([psf_col], header=psf_hdr),
    ])
    import io
    buf = io.BytesIO()
    psf_hdul.writeto(buf)
    psf_bytes = np.frombuffer(buf.getvalue(), dtype=np.uint8)

    flag = np.zeros((1, balrog.CCD_NY, balrog.CCD_NX), dtype=np.int16)
    flag[0, 100, 100] = DEAD_PIXEL
    np.savez(
        kit_dir / "kit" / "exp" / f"{exp}.npz",
        heads=np.array([prim_hdr.tostring(), chip_hdr.tostring()]),
        flag=flag,
        psf0=psf_bytes,
    )

    bg_truth_path = tmp_path / "bg_truth.npz"
    np.savez(
        bg_truth_path,
        centre=np.array([ra0, dec0], dtype=np.float64),
        star_X=np.array([0.0], dtype=np.float32),
        star_Y=np.array([0.0], dtype=np.float32),
        star_MAG=np.array([19.5], dtype=np.float32),
        gal_X0=np.array([20.0], dtype=np.float32),
        gal_Y0=np.array([20.0], dtype=np.float32),
        gal_MAG=np.array([20.0], dtype=np.float32),
        gal_HLR=np.array([0.4], dtype=np.float32),
        gal_N=np.array([1.0], dtype=np.float32),
        gal_G1=np.array([0.1], dtype=np.float32),
        gal_G2=np.array([-0.05], dtype=np.float32),
    )

    bright_path = tmp_path / "bright.npz"
    np.savez(
        bright_path,
        ra=np.array([ra0 + 0.01]),
        dec=np.array([dec0 + 0.01]),
        star_r=np.array([13.0]),
        exposure=np.array([exp]),
        light=np.array([[20.0, 15.0]]),
    )

    rms_raw = 16.0
    cfg = {"seed": 2000, "rms": {exp: [rms_raw]}}
    bg_out = tmp_path / "bg_out"

    got = balrog._draw_twin_unsheared_r_exposure((
        exp, cfg, str(bg_truth_path), str(bright_path), str(kit_dir),
        str(bg_out), "", "", True, True, 0.0,
    ))
    assert got == exp

    img_p = bg_out / "exposures" / f"simu_image-{exp}.fits"
    wgt_p = bg_out / "exposures" / f"simu_weight-{exp}.fits"
    flg_p = bg_out / "exposures" / f"simu_flag-{exp}.fits"
    assert img_p.is_file() and wgt_p.is_file() and flg_p.is_file()
    with fits.open(img_p) as fi, fits.open(wgt_p) as fw:
        data = fi[1].data
        wgt = fw[1].data
        assert fi[1].header["BITPIX"] == 16
        assert data.dtype.kind == "i" and data.dtype.itemsize == 2
        assert data.shape == (balrog.CCD_NY, balrog.CCD_NX)
        # Dead pixel is zeroed in both image and weight.
        assert data[100, 100] == 0
        assert wgt[100, 100] == 0.0
        # Physical sky pedestal is present even without cosmic rays (no zero-clipping).
        expected_sky = sky_level(rms_raw / FAINT_LIGHT)
        assert float(np.median(data)) == pytest.approx(expected_sky, abs=3.0)
        # Bright star (r=13) saturates at CEILING; background star/galaxy rise above sky.
        assert int(data.max()) == int(DELIV_CEIL)
        assert float(data[balrog.CCD_NY // 2 - 5 : balrog.CCD_NY // 2 + 6, balrog.CCD_NX // 2 - 5 : balrog.CCD_NX // 2 + 6].max()) > expected_sky + 500.0

