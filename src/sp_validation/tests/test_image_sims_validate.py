"""Self-contained unit tests for image-simulation validation and figure modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sp_validation.image_sims import figures, validate


def test_jackknife_mean_and_ratio_exact():
    rng = np.random.default_rng(7)
    n_pairs = 20
    real = rng.normal(10.0, 1.0, size=(n_pairs, 4))
    sim = 1.1 * real + rng.normal(0.0, 0.05, size=(n_pairs, 4))
    res = validate.jackknife_mean_and_ratio(sim, real, mode="ratio", normalize=False)
    assert res["n_pairs"] == n_pairs
    # Paired jackknife cancels tile-to-tile variance so ratio error is tiny.
    assert np.allclose(res["cmp"], 1.1, atol=0.02)
    assert np.all(np.asarray(res["cmp_err"]) < 0.01)


def test_jackknife_handles_partial_band_nans():
    real = np.array([[10.0, 20.0], [np.nan, np.nan], [12.0, 24.0], [8.0, 16.0]])
    sim = 1.05 * real
    res = validate.jackknife_mean_and_ratio(sim, real, mode="ratio", normalize=True)
    assert np.allclose(res["cmp"], [1.0, 1.0], atol=1e-12)
    assert np.all(np.isfinite(res["sim"]))


def test_blank_sky_stats_and_cr_detection():
    rng = np.random.default_rng(42)
    rms = 12.0
    img = rng.normal(1000.0, rms, size=(256, 256))
    # Inject a dead column and a few sharp cosmic-ray spikes.
    img[:, 40] = 0.0
    for y, x in ((60, 100), (120, 150), (180, 200)):
        img[y, x] += 3000.0
        img[y, x + 1] += 1200.0
    st = validate._blank_sky_stats(img)
    assert st["ok"]
    assert abs(st["white_rms"] - rms) / rms < 0.05
    assert abs(st["acorr"]["dx1"]) < 0.05
    assert st["dead_frac"] == pytest.approx(1.0 / 256.0, rel=1e-3)
    cr = validate._detect_cr_and_trails_ccd(img, st["white_rms"], exptime=150.0)
    assert cr["n_cr_150s"] >= 3.0
    assert cr["has_trail"] == 0.0


def _dummy_entry(n: int, scale: float = 1.0, ratio: float = 1.05, mode: str = "ratio") -> dict:
    r = np.linspace(scale, 2.0 * scale, n)
    s = r * ratio if mode == "ratio" else r + ratio
    c = (s / r) if mode == "ratio" else (s - r)
    return {
        "sim": s.tolist(),
        "sim_err": (0.03 * np.abs(s) + 1e-4).tolist(),
        "real": r.tolist(),
        "real_err": (0.03 * np.abs(r) + 1e-4).tolist(),
        "cmp": c.tolist(),
        "cmp_err": (0.01 * np.ones(n)).tolist(),
        "n_pairs": 10,
    }


def test_all_figures_and_mismatch_ranking(tmp_path: Path):
    gal_hists = {
        k: {"edges": e.tolist(), "normalized": True, **_dummy_entry(len(e) - 1, 0.5)}
        for k, e in validate.GALAXY_HISTS.items()
    }
    resp = {
        k: {
            "edges": e.tolist(),
            "R_score": _dummy_entry(len(e) - 1, 0.95, 1.03),
            "R_cell_raw": _dummy_entry(len(e) - 1, 0.80, 1.02),
            "R_raw": _dummy_entry(len(e) - 1, 0.78, 1.01),
        }
        for k, e in (list(validate.RESPONSE_BINS.items()) + [("ellip_matched", validate.MATCHED_G_EDGES)])
    }
    gal_data = {
        "n_pairs": 10,
        "histograms": gal_hists,
        "response": resp,
        "color_vs_r": {
            "r_edges": validate.COLOR_MAG_EDGES.tolist(),
            **{
                f"{b}-r": _dummy_entry(len(validate.COLOR_MAG_EDGES) - 1, 0.3, 0.02, mode="diff")
                for b in validate.BAND_MINUS_R
            },
            "photoz": _dummy_entry(len(validate.COLOR_MAG_EDGES) - 1, 0.6, 0.01, mode="diff"),
        },
        "scalars": {
            "rms_g_weighted": {"sim": 0.31, "sim_err": 0.001, "real": 0.325, "real_err": 0.001, "cmp": 0.954, "cmp_err": 0.002},
        },
    }
    star_hists = {
        k: {"edges": e.tolist(), "normalized": True, **_dummy_entry(len(e) - 1, 0.4)}
        for k, e in validate.STAR_HISTS.items()
    }
    n_fp = len(validate.FP_RAD_EDGES) - 1
    n_mr = len(validate.STAR_RESID_MAG_EDGES) - 1
    star_data = {
        "n_pairs": 10,
        "histograms": star_hists,
        "focal_plane_radial": {
            "edges_deg": validate.FP_RAD_EDGES.tolist(),
            "fwhm": _dummy_entry(n_fp, 0.75, 1.01),
            "e_abs": _dummy_entry(n_fp, 0.04, 1.01),
            "de1_rms": _dummy_entry(n_fp, 0.007, 0.91),
        },
        "residuals_by_mag": {
            "mag_edges": validate.STAR_RESID_MAG_EDGES.tolist(),
            "dt_over_t_rms": _dummy_entry(n_mr, 0.015, 0.92),
            "de1_rms": _dummy_entry(n_mr, 0.005, 0.95),
        },
        "star_size_by_color": {
            "gr_edges": validate.STAR_COLOR_EDGES.tolist(),
            **_dummy_entry(len(validate.STAR_COLOR_EDGES) - 1, 0.002, -0.003, mode="diff"),
        },
        "red_dwarf_dust": {
            "egr_edges": validate.DUST_EGR_EDGES.tolist(),
            **_dummy_entry(len(validate.DUST_EGR_EDGES) - 1, 1.4, -0.02, mode="diff"),
            "slope": {"sim": 1.20, "sim_err": 0.05, "real": 0.96, "real_err": 0.05, "diff": 0.24, "diff_err": 0.06, "n_tiles": 10},
        },
    }
    img_hists = {
        k: {"edges": e.tolist(), "normalized": True, **_dummy_entry(len(e) - 1, 0.4)}
        for k, e in validate.IMAGE_HISTS.items()
    }
    scalar_one = {"sim": 0.1, "sim_err": 0.005, "real": 0.1, "real_err": 0.005, "cmp": 1.02, "cmp_err": 0.01}
    img_data = {
        "n_pairs": 10,
        "noise_uJy_by_band": {b: scalar_one for b in validate.ALL_BANDS},
        "depth_5sig_by_band": {b: {"sim": 24.0, "sim_err": 0.02, "real": 24.02, "real_err": 0.02, "cmp": -0.02, "cmp_err": 0.01} for b in validate.ALL_BANDS},
        "histograms": img_hists,
        "pixels": {
            "n_pairs": 6,
            "scalars": {k: scalar_one for k in ("white_rms", "cr_per_ccd_150s", "trail_ccd_rate", "dead_frac", "sat_frac", "spike_excess", "sky_slope_pct")},
            "acorr": {k: {"sim": 0.005, "sim_err": 0.001, "real": 0.006, "real_err": 0.001, "cmp": -0.001, "cmp_err": 0.001} for k in ("dx1", "dx2", "dy1", "dy2", "diag")},
            "cti_trail": {"lag_px": list(range(2, 9)), **_dummy_entry(7, 2.0, 0.1, mode="diff")},
            "bright_star_profile": {"radius_arcsec_edges": np.geomspace(2.0, 70.0, 15).tolist(), **_dummy_entry(14, 1e-6, 1.05)},
            "bad_col_adj_sigma": {"dist_px": list(range(1, 9)), **_dummy_entry(8, 0.0, 0.005, mode="diff")},
            "histograms": {
                "cr_count": {"edges": np.linspace(0, 1200, 25).tolist(), **_dummy_entry(24, 0.01)},
                "cr_length": {"edges": np.geomspace(1, 60, 19).tolist(), **_dummy_entry(18, 0.1)},
                "cr_flux": {"edges": np.geomspace(200, 2e5, 21).tolist(), **_dummy_entry(20, 0.01)},
                "sky_slope": {"edges": np.linspace(0, 20, 21).tolist(), **_dummy_entry(20, 0.1)},
            },
            "opt_in_effects": {},
        },
    }

    for fn, dat, name in (
        (figures.plot_galaxy_magnitudes, gal_data, "mag.png"),
        (figures.plot_galaxy_colors_photoz, gal_data, "col.png"),
        (figures.plot_galaxy_morphology, gal_data, "morph.png"),
        (figures.plot_galaxy_snr_weights, gal_data, "snr.png"),
        (figures.plot_galaxy_blending, gal_data, "blend.png"),
        (figures.plot_response_by_property, gal_data, "resp.png"),
        (figures.plot_stars_psf_field, star_data, "stars.png"),
        (figures.plot_psf_residuals, star_data, "psf_res.png"),
        (figures.plot_image_noise_coverage, img_data, "img_noise.png"),
        (figures.plot_image_artifacts, img_data, "img_art.png"),
    ):
        out = tmp_path / name
        fn(dat, out)
        assert out.is_file() and out.stat().st_size > 10_000

    ranked = figures.rank_mismatches(
        gal_data, star_data, img_data,
        out_json=tmp_path / "m.json",
        out_md=tmp_path / "m.md",
    )
    assert len(ranked) > 10
    assert ranked[0]["impact_score"] >= ranked[-1]["impact_score"]
    assert json.loads((tmp_path / "m.json").read_text())[0]["quantity"] == ranked[0]["quantity"]
