"""Tests for real-sky Balrog injection (:mod:`sp_validation.image_sims.balrog`)
and matched-only Balrog scoring in :mod:`sp_validation.image_sims.score`.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sp_validation.image_sims import balrog
from sp_validation.image_sims import generate as gen
from sp_validation.image_sims import score as im_score
from sp_validation.tests.test_image_sims_generate import _write_synthetic_set_and_run


def test_inject_ccd_arrays_strict_noise_ordering():
    rng = np.random.default_rng(1)
    real_img = rng.normal(500.0, 10.0, size=(32, 32)).astype(np.float32)
    real_wgt = np.full((32, 32), 0.01, dtype=np.float32)
    light = np.zeros((32, 32), dtype=np.float32)
    light[12:20, 12:20] = 200.0
    light[15, 15] = 1e6  # saturates
    unit = rng.standard_normal((32, 32)).astype(np.float32)

    out_img, out_wgt = balrog.inject_ccd_arrays(real_img, real_wgt, light, unit)
    # Uninjected pixels are bit-identical to the real exposure.
    bg_mask = light <= 0
    np.testing.assert_array_equal(out_img[bg_mask], real_img[bg_mask])
    np.testing.assert_array_equal(out_wgt[bg_mask], real_wgt[bg_mask])
    # Saturation clipped on bright injected pixel.
    assert out_img[15, 15] == pytest.approx(balrog.CEILING)
    # Inverse-variance weight decreased by injected source shot variance.
    expected_w = 1.0 / (1.0 / 0.01 + 200.0 / balrog.GAIN)
    assert out_wgt[13, 13] == pytest.approx(expected_w, rel=1e-5)


def test_inject_coadd_arrays_hsc_and_weight_modes():
    rng = np.random.default_rng(7)
    base_img = rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)
    base_var = np.full((32, 32), 0.04, dtype=np.float32)
    base_mask = np.zeros((32, 32), dtype=np.int32)
    base_mask[0, 0] = 1  # BAD bit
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
            "bands": ["g", "z"],
            "psf_dir": "/psfs",
        },
        "00",
        bg="real",
        workers=4,
    )
    assert res["bg"] == "real"
    assert captured["pair"] == "00"
    assert captured["kwargs"]["real_dir"] == "/real/exps"
    assert captured["kwargs"]["bands"] == ["g", "z"]
    assert captured["kwargs"]["psf_dir"] == "/psfs"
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
    assert captured["kwargs"]["donor_catalogue"] == "/real/cat.fits"
    assert captured["kwargs"]["truth_source"] == "/real/truth/00.npz"
    assert captured["kwargs"]["psf_dir"] == "/psfs"
    assert captured["kwargs"]["bands"] == ["g", "z"]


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
