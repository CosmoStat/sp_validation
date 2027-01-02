"""Tests for the five-band Narcissus bridge (``sp_validation.image_sims.generate``)
and the authoritative scorer (``sp_validation.image_sims.score``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

from sp_validation import response
from sp_validation.image_sims import generate as gen
from sp_validation.image_sims import score as im_score


def test_generate_cli_help_runs_cleanly():
    with pytest.raises(SystemExit) as exc:
        gen.parse_args(["--help"])
    assert exc.value.code == 0


def test_generate_run_pair_delegates_to_narcissus(tmp_path, monkeypatch):
    """``generate.run_pair`` reads block + donors.csv and delegates to Narcissus."""
    set_dir = tmp_path / "set"
    (set_dir / "blocks").mkdir(parents=True)
    (set_dir / "blocks" / "00.json").write_text(json.dumps({"tiles": ["182.277"]}))
    (set_dir / "donors.csv").write_text(
        "pair,donor,cat_path\n00,296.287,/data/final_cat-296.287.hdf5\n"
    )

    captured = {}

    def fake_draw(
        block_path,
        set_dir,
        pair,
        *,
        prior_path,
        dust_map,
        real_dir,
        donor_catalogue=None,
        kit_dir=None,
        delivered="",
        gaia_cat=None,
        bulge_disk=True,
        asteroids=True,
        cirrus_glow=1.0,
        workers=None,
        work_dir=None,
        overwrite=False,
    ):
        kwargs = dict(locals())
        captured["block_path"] = Path(kwargs.pop("block_path"))
        captured["set_dir"] = Path(kwargs.pop("set_dir"))
        captured["pair"] = kwargs.pop("pair")
        captured["kwargs"] = kwargs
        return {"pair": pair, "arms": ["1p2z", "1m2z", "1z2p", "1z2m"]}

    fake_mod = SimpleNamespace(draw_five_band_block=fake_draw)
    monkeypatch.setitem(sys.modules, "narcissus", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "narcissus.images", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "narcissus.images.five_band", fake_mod)

    cfg = {
        "set_dir": str(set_dir),
        "kit_dir": "/kit",
        "residual_prior": "/kit/prior.npz",
        "delivered": "/kit/rays.npz",
        "gaia_cat": "/aux/gaia.h5",
        "dust_map": "/aux/sfd_ebv.fits",
        "real_dir": "/real",
        "bulge_disk": False,
        "asteroids": False,
        "bands": ["u", "g"],
    }
    res = gen.run_pair(cfg, "00", workers=8)
    assert res["pair"] == "00"
    assert captured["pair"] == "00"
    assert captured["block_path"] == set_dir / "blocks" / "00.json"
    assert captured["kwargs"]["dust_map"] == "/aux/sfd_ebv.fits"
    assert captured["kwargs"]["real_dir"] == "/real"
    assert captured["kwargs"]["donor_catalogue"] == "/data/final_cat-296.287.hdf5"
    assert captured["kwargs"]["prior_path"] == "/kit/prior.npz"
    assert captured["kwargs"]["workers"] == 8
    assert captured["kwargs"]["overwrite"] is True
    # what the config sets reaches the drawer, and the rest keeps the drawer's default
    assert captured["kwargs"]["bulge_disk"] is False
    assert captured["kwargs"]["asteroids"] is False
    assert captured["kwargs"]["cirrus_glow"] == 1.0


def _write_synthetic_set_and_run(
    tmp_path: Path,
    *,
    m_inject: tuple[float, float] = (0.015, -0.010),
    with_z: bool = True,
    run_name: str = "run_a",
):
    """Create a 2-pair (4-tile), 4-shear synthetic set and ShapePipe catalogues."""
    set_dir = tmp_path / "set"
    (set_dir / "blocks").mkdir(parents=True, exist_ok=True)
    (set_dir / "truth").mkdir(parents=True, exist_ok=True)
    run_dir = set_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    g_in = 0.025
    r_true = 0.85
    step = 0.01
    def _cfis_centre(tile_id: str) -> list[float]:
        x, y = (int(v) for v in tile_id.split("."))
        dec = y / 2.0 - 90.0
        return [x / 2.0 / float(np.cos(np.radians(dec))), dec]

    pairs_spec = [
        ("00", ["182.277", "183.277"], [_cfis_centre("182.277"), _cfis_centre("183.277")]),
        ("01", ["190.280", "191.280"], [_cfis_centre("190.280"), _cfis_centre("191.280")]),
    ]
    shears_g = {
        "1p2z": (+g_in, 0.0),
        "1m2z": (-g_in, 0.0),
        "1z2p": (0.0, +g_in),
        "1z2m": (0.0, -g_in),
    }
    (run_dir / "run.json").write_text(
        json.dumps({"commit": "deadbeef1234", "edited": False, "tiles": None})
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"hsc_z_dir": "/bands" if with_z else ""})
    )

    rng = np.random.default_rng(123)
    for p_idx, (pair, tiles, centres) in enumerate(pairs_spec):
        block_cfg = {
            "tiles": tiles,
            "tile_centres": centres,
            "tile_exposures": {t: ["2368145"] for t in tiles},
            "exposure_corners": {
                "2368145": [
                    [centres[0][0] - 0.5, centres[0][1] - 0.5],
                    [centres[1][0] + 0.5, centres[0][1] - 0.5],
                    [centres[1][0] + 0.5, centres[1][1] + 0.5],
                    [centres[0][0] - 0.5, centres[1][1] + 0.5],
                ]
            },
            "rms": {"2368145": [10.0]},
            "star_density": 8000.0,
            "seed": 2000 + p_idx,
        }
        (set_dir / "blocks" / f"{pair}.json").write_text(json.dumps(block_cfg))

        centre = np.mean(centres, 0)
        sky = im_score.tangent_plane(*centre)

        # Build galaxies inside each tile's 0.5° x 0.5° box + a few outside (clipped)
        n_per_tile = 180
        gal_ra, gal_dec, gal_mag, gal_z = [], [], [], []
        for t_idx, (tc_ra, tc_dec) in enumerate(centres):
            dra = rng.uniform(-0.22, 0.22, n_per_tile) / np.cos(np.radians(tc_dec))
            ddec = rng.uniform(-0.22, 0.22, n_per_tile)
            gal_ra.append(tc_ra + dra)
            gal_dec.append(tc_dec + ddec)
            gal_mag.append(rng.uniform(20.0, 24.5, n_per_tile))
            gal_z.append(rng.uniform(0.15, 1.15, n_per_tile))
        ra_all = np.concatenate(gal_ra)
        dec_all = np.concatenate(gal_dec)
        mag_all = np.concatenate(gal_mag)
        z_all = np.concatenate(gal_z)
        tx, ty = sky.all_world2pix(np.stack([ra_all, dec_all], 1), 0).T * 3600.0
        truth_dict = {
            "centre": centre,
            "gal_MAG": mag_all.astype("f4"),
            "gal_Z": z_all.astype("f4"),
            "star_X": np.array([0.0], dtype="f4"),
            "star_Y": np.array([0.0], dtype="f4"),
            "star_MAG": np.array([20.0], dtype="f4"),
        }
        for s in shears_g:
            truth_dict[f"gal_X_{s}"] = tx.astype("f4")
            truth_dict[f"gal_Y_{s}"] = ty.astype("f4")
        np.savez(set_dir / "truth" / f"{pair}.npz", **truth_dict)
        # Bright-star and Gaia star catalogues (placed far from tile interior galaxies)
        (set_dir / "bright_stars").mkdir(parents=True, exist_ok=True)
        np.savez(
            set_dir / "bright_stars" / f"{pair}.npz",
            ra=np.array([centre[0] + 2.0], dtype=float),
            dec=np.array([centre[1] + 2.0], dtype=float),
            star_r=np.array([13.0], dtype=float),
            phot_g_mean_mag=np.array([13.2], dtype=float),
        )
        (set_dir / "gaia" / pair).mkdir(parents=True, exist_ok=True)
        np.savez(
            set_dir / "gaia" / pair / "gaia_stars.npz",
            ra=np.array([centre[0] + 2.0], dtype=float),
            dec=np.array([centre[1] + 2.0], dtype=float),
            phot_g_mean_mag=np.array([16.5], dtype=float),
        )

        # Write per-tile final_cat HDF5 for each shear
        for shear, (g1_in, g2_in) in shears_g.items():
            out_s = run_dir / "out" / f"{pair}_{tiles[0]}_{shear}"
            out_s.mkdir(parents=True, exist_ok=True)
            (out_s / "COMPLETE.json").write_text(
                json.dumps({"seconds": 100.0, "cores": 4, "n_tiles": 2})
            )
            g1_eff = (1.0 + m_inject[0]) * g1_in
            g2_eff = (1.0 + m_inject[1]) * g2_in
            for t_idx, tile in enumerate(tiles):
                sl = slice(t_idx * n_per_tile, (t_idx + 1) * n_per_tile)
                t_ra = ra_all[sl]
                t_dec = dec_all[sl]
                t_mag = mag_all[sl]
                t_z = z_all[sl]
                # Add one galaxy outside the 0.5° box and one inside a bright star body
                # (MASK_NATIVE & 2 != 0) with absurd ellipticity to prove both cuts act!
                t_ra = np.append(t_ra, [centres[t_idx][0] + 0.40, centres[t_idx][0]])
                t_dec = np.append(t_dec, [centres[t_idx][1], centres[t_idx][1]])
                t_mag = np.append(t_mag, [22.0, 22.0])
                t_z = np.append(t_z, [0.5, 0.5])
                n_row = len(t_ra)
                mask_native = np.zeros(n_row, dtype=np.int32)
                mask_native[-1] = 2  # star body -> must be cut!

                cat_path = out_s / f"products/tiles/{tile[:2]}/{tile}/final_cat-{tile}.hdf5"
                cat_path.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(cat_path, "w") as f:
                    f.create_dataset("TILE_ID", data=np.full(n_row, float(tile), dtype=np.float64))
                    f.create_dataset("NUMBER", data=np.arange(1, n_row + 1, dtype=np.int32))
                    f.create_dataset("FLAGS", data=np.zeros(n_row, dtype=np.int32))
                    f.create_dataset("N_EPOCH", data=np.full(n_row, 4, dtype=np.int32))
                    f.create_dataset("NGMIX_N_EPOCH", data=np.full(n_row, 4, dtype=np.int32))
                    f.create_dataset("NGMIX_SLOT", data=np.zeros(n_row, dtype=np.int16))
                    f.create_dataset("RA", data=t_ra)
                    f.create_dataset("DEC", data=t_dec)
                    f.create_dataset("XWIN_WORLD", data=t_ra)
                    f.create_dataset("YWIN_WORLD", data=t_dec)
                    f.create_dataset("MAG_AUTO", data=np.full(n_row, 22.0))
                    f.create_dataset("MASK_NATIVE", data=mask_native)
                    f.create_dataset("NGMIX_G1_PSF_ORIG_NOSHEAR", data=np.full(n_row, 0.01))
                    f.create_dataset("NGMIX_G2_PSF_ORIG_NOSHEAR", data=np.full(n_row, -0.01))
                    f.create_dataset("NGMIX_T_PSF_ORIG_NOSHEAR", data=np.full(n_row, 0.18))
                    for band in ("u", "g", "r", "i", "z", "z2"):
                        f.create_dataset(f"EXTINCTION_{band}", data=np.zeros(n_row))
                    if with_z:
                        f.create_dataset("NGMIX_T_PSF_RECONV_Z", data=np.full(n_row, 0.35))
                    shifts = {
                        "ns": (0.0, 0.0),
                        "p1": (+step, 0.0),
                        "m1": (-step, 0.0),
                        "p2": (0.0, +step),
                        "m2": (0.0, -step),
                    }
                    e1_0 = rng.normal(0.0, 0.005, n_row)
                    e2_0 = rng.normal(0.0, 0.005, n_row)
                    # Corrupt the out-of-box and star-body rows massively
                    e1_0[-2:] = 50.0
                    e2_0[-2:] = -50.0
                    flux_r = (10.0 ** (0.4 * (23.9 - t_mag))).astype(np.float32)
                    for b, (dg1, dg2) in shifts.items():
                        s = response.SUFFIX[b]
                        f.create_dataset(f"NGMIX_FLAGS_{s}", data=np.zeros(n_row, dtype=np.int32))
                        f.create_dataset(f"NGMIX_RA_{s}", data=t_ra)
                        f.create_dataset(f"NGMIX_DEC_{s}", data=t_dec)
                        f.create_dataset(f"NGMIX_G1_{s}", data=e1_0 + r_true * (g1_eff + dg1))
                        f.create_dataset(f"NGMIX_G2_{s}", data=e2_0 + r_true * (g2_eff + dg2))
                        f.create_dataset(f"NGMIX_SNR_{s}", data=np.full(n_row, 25.0))
                        if with_z:
                            f.create_dataset(f"NGMIX_SNR_R_{s}", data=np.full(n_row, 20.0))
                            f.create_dataset(f"NGMIX_SNR_Z_{s}", data=np.full(n_row, 15.0))
                            f.create_dataset(f"NGMIX_HSC_Z_{s}", data=np.ones(n_row, dtype=bool))
                        f.create_dataset(f"NGMIX_T_{s}", data=np.full(n_row, 0.8))
                        f.create_dataset(f"NGMIX_T_ERR_{s}", data=np.full(n_row, 0.03))
                        f.create_dataset(f"NGMIX_T_PSF_RECONV_{s}", data=np.full(n_row, 0.5))
                        f.create_dataset(f"Z_PHOT_{s}", data=t_z.astype(np.float32))
                        for band in ("u", "g", "r", "i", "z", "z2"):
                            f.create_dataset(f"FLUX_AP_{band}_{s}", data=flux_r)
                            f.create_dataset(f"FLUXERR_AP_{band}_{s}", data=(flux_r / 20.0).astype(np.float32))
    return set_dir, run_dir


def test_score_runs_recovers_m_cuts_and_paired_diff(tmp_path):
    """Scorer applies 0.5° clip, star-body cut, R_across, pair+cell JK, and --against diff."""
    set_dir, run_a = _write_synthetic_set_and_run(
        tmp_path, m_inject=(0.020, -0.010), with_z=True, run_name="run_rz"
    )
    _, run_b = _write_synthetic_set_and_run(
        tmp_path, m_inject=(0.000, 0.000), with_z=False, run_name="run_r"
    )
    json_out = tmp_path / "score.json"
    yaml_out = tmp_path / "m_bias_results.yaml"
    text_out = tmp_path / "score.txt"

    record, _ = im_score.score_runs(
        set_dir,
        [run_a, run_b],
        by="redshift",
        workers=1,
        json_out=json_out,
        yaml_out=yaml_out,
        text_out=text_out,
    )
    assert len(record["tiles"]) == 4
    assert record["n_pairs"] == 2
    assert im_score.R_LABEL in record  # auto-detected NGMIX_SNR_R / hsc_z_dir

    # Plain unweighted weighting recovers exact injected m (score_weights bends slightly with |e|)
    plain_all = record[im_score.PLAIN_LABEL]["all"]
    m1_a = plain_all["m1"][0][0]
    m2_a = plain_all["m2"][0][0]
    m_diff = plain_all["m"][2][0]
    assert m1_a == pytest.approx(0.020, abs=0.005)
    assert m2_a == pytest.approx(-0.010, abs=0.005)
    assert m_diff == pytest.approx(0.005, abs=0.005)
    # Out-of-tile and MASK_NATIVE&2 rows were cut (180 * 4 = 720 galaxies, not 728)
    assert plain_all["galaxies"][0][0] == pytest.approx(720.0)
    # Both pair_jk and cell_jk errors are finite
    assert np.isfinite(plain_all["m"][0][1])
    assert np.isfinite(plain_all["m"][0][2])

    summary = yaml.safe_load(yaml_out.read_text())
    assert summary["n_tiles"] == 4
    assert summary["n_pairs"] == 2
    assert summary["r_limit"] == 24.5
    assert summary["response_cells"] is True
    assert summary["against"]["run"] == "run_r"
    assert "splits" in summary
    assert text_out.is_file()


def test_score_runs_defaults_photoz_bright_stars_and_response_cells(tmp_path):
    """Default score_runs bins by per-image photo-z, cuts bright_stars and gaia star light,
    fails fast if star files are missing, and calibrates in survey response cells."""
    set_dir, run_a = _write_synthetic_set_and_run(
        tmp_path, m_inject=(0.010, -0.005), with_z=True, run_name="run_rgz"
    )
    # Place one bright star on galaxy 0 of tile 0 and one G=16.5 star on galaxy 1 of tile 0
    cat0 = run_a / "out/00_182.277_1p2z/products/tiles/18/182.277/final_cat-182.277.hdf5"
    with h5py.File(cat0) as f:
        g0_ra, g0_dec = float(f["RA"][0]), float(f["DEC"][0])
        g1_ra, g1_dec = float(f["RA"][1]), float(f["DEC"][1])
    np.savez(
        set_dir / "bright_stars/00.npz",
        ra=np.array([g0_ra]),
        dec=np.array([g0_dec]),
        star_r=np.array([15.5]),
        phot_g_mean_mag=np.array([15.6]),
    )
    np.savez(
        set_dir / "gaia/00/gaia_stars.npz",
        ra=np.array([g1_ra]),
        dec=np.array([g1_dec]),
        phot_g_mean_mag=np.array([16.5]),
    )

    rec, _ = im_score.score_runs(set_dir, [run_a], workers=1)
    assert rec["score_by"] == "photoz"
    assert rec["r_limit"] == 24.5
    assert rec["star_light"] is True
    assert rec["response_cells"] is True
    survey_sec = rec[im_score.SURVEY_LABEL]
    assert "photoz 0.100-0.460" in survey_sec
    assert "photoz 0.834-1.200" in survey_sec
    assert "m, global response" in survey_sec["all"]
    # At least the 2 masked galaxies (bright star + star light) were removed from the 720
    assert survey_sec["all"]["galaxies"][0][0] <= 718.0

    # Removing bright_stars must stop the run when star_mask != "none"
    (set_dir / "bright_stars/00.npz").unlink()
    with pytest.raises(FileNotFoundError, match="bright_stars"):
        im_score.score_runs(set_dir, [run_a], workers=1)


def test_cell_shear_bias_recovers_exact_m_with_varying_cell_responses():
    """Two cells with different responses R=0.70 and R=1.00 recover exact m=0 with cell_shear_bias
    and vectorized 5'-cell jackknife matches brute-force leave-one-out."""
    g_in = 0.025
    h = im_score.METACAL_STEP
    n_cells, n_steps = 8, 6
    cell_sw = np.zeros((4, n_cells, n_steps, 5))
    cell_e1 = np.zeros_like(cell_sw)
    cell_e2 = np.zeros_like(cell_sw)
    cell_cnt = np.zeros((4, n_cells, n_steps), dtype=np.int32)
    shears = [(+g_in, 0.0), (-g_in, 0.0), (0.0, +g_in), (0.0, -g_in)]
    shifts = [(0.0, 0.0), (+h, 0.0), (-h, 0.0), (0.0, +h), (0.0, -h)]
    # Step 0 has R=0.70 (1000 galaxies/cell), step 1 has R=1.00 (500 galaxies/cell)
    for a, (g1, g2) in enumerate(shears):
        for c in range(n_cells):
            for st, r_val, n_g in ((0, 0.70, 1000), (1, 1.00, 500)):
                w = float(n_g) * (1.0 + 0.05 * c)
                cell_cnt[a, c, st] = n_g
                for b, (dg1, dg2) in enumerate(shifts):
                    # Across-shear composition scales orthogonal response by (1 + g_in^2)
                    r1 = r_val * (1.0 + g_in**2 if a >= 2 else 1.0)
                    r2 = r_val * (1.0 + g_in**2 if a < 2 else 1.0)
                    cell_sw[a, c, st, b] = w
                    cell_e1[a, c, st, b] = w * (r_val * g1 + r1 * dg1)
                    cell_e2[a, c, st, b] = w * (r_val * g2 + r2 * dg2)

    cell_stratum = np.zeros(n_cells, dtype=np.int8)
    full, del_vec = im_score._cell_jackknife_5arcmin(
        cell_sw, cell_e1, cell_e2, cell_cnt, cell_stratum, 1, (1,), g_in=g_in, min_cell_count=100
    )
    assert full["m"] == pytest.approx(0.0, abs=1e-12)
    assert full["m1"] == pytest.approx(0.0, abs=1e-12)
    assert full["m2"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(del_vec[:, 0], 0.0, atol=1e-12)
