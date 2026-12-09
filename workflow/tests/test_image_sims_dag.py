"""Host-side Snakemake DAG dry-run tests for workflow/image_sims/Snakefile.

Exercises all three entry points (end-to-end generation, pre-built images with
ShapePipe ``sp run``, and pre-merged HDF5/HATS catalogues) plus per-true-z-bin
wiring and fail-fast config validation.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml
from conftest import REPO, parse_jobs

SNAKEFILE = REPO / "workflow" / "image_sims" / "Snakefile"
BRANCHES = ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]


def _dry_run(tmp_path, cfg, target="im_mbias", extra=()):
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({"image_sims": cfg}, sort_keys=False))
    workdir = tmp_path / "smk"
    workdir.mkdir(exist_ok=True)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "-s",
            str(SNAKEFILE),
            "--directory",
            str(workdir),
            "-n",
            "-p",
            "-j",
            "1",
            *extra,
            target,
            "--configfile",
            str(cfg_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def _touch_prebuilt_sims(base, suffix, with_truth=True):
    for b in BRANCHES:
        d = base / f"{b}{suffix}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "basic_info.txt").write_text("g_cosmic = 0.0 0.0\n")
        (d / "tiles.txt").write_text("253.246\n")
        if with_truth:
            cat_dir = d / "catalogues" / "input"
            cat_dir.mkdir(parents=True, exist_ok=True)
            (cat_dir / "truth.fits").write_bytes(b"")


def test_dag_end_to_end_generate_with_zbins(tmp_path):
    """End-to-end mode schedules generate -> manifest -> shapepipe -> calibrate -> mbias."""
    sims = tmp_path / "sims"
    grids = tmp_path / "grids"
    cfg = {
        "grids_base": str(grids),
        "input_sims_base": str(sims),
        "layout": "skills",
        "num": "2-blended",
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "sp_profile": "fir",
        "psf_model": "psfex",
        "generate": {
            "campaign_dir": str(tmp_path / "field"),
            "stars": str(tmp_path / "stars"),
            "skills": str(tmp_path / "skills/*.feather"),
            "mag_column": "r_SDSS_apparent_corr",
            "mag_range": [15.0, 27.0],
            "shear": 0.025,
            "seed": 2,
            "psf": {
                "model": "psfex",
                "psfex_models": str(tmp_path / "psf"),
                "vary": True,
            },
        },
        "mask_config": "config/calibration/mask_v2.0_im_sim.yaml",
        "weight_table": "unit",
        "des_min_count": 3,
        "z_bin_edges": [0.10, 0.38, 0.55, 0.75, 1.20],
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    jobs = parse_jobs(proc.stdout)
    rules = [j.rule for j in jobs]
    assert "im_generate_config" in rules
    assert "im_generate" in rules
    assert "im_manifest" in rules
    assert rules.count("im_shapepipe_config") == 5
    assert rules.count("im_shapepipe") == 5
    assert rules.count("im_calibrate") == 5
    assert "im_mbias" in rules
    cal_job = next(j for j in jobs if j.rule == "im_calibrate")
    assert any("response_sums_ngmix_zbin1.npz" in o for o in cal_job.output)
    assert any("response_sums_ngmix_zbin4.npz" in o for o in cal_job.output)
    assert any("truth_match_ngmix.yaml" in o for o in cal_job.output)


def test_dag_prebuilt_images_without_zbins(tmp_path):
    """Pre-built images skip im_generate and run sp run -> calibrate -> mbias."""
    sims = tmp_path / "sims"
    _touch_prebuilt_sims(sims, "_grid_1", with_truth=False)
    psf_dict = sims / "psf_dict_grid_1.pickle"
    psf_dict.write_bytes(b"")

    cfg = {
        "grids_base": str(tmp_path / "grids"),
        "input_sims_base": str(sims),
        "layout": "grid",
        "num": 1,
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "psf_model": "fake",
        "psf_dict": str(psf_dict),
        "mask_config": "config/calibration/mask_v2.0_im_sim.yaml",
        "weight_table": "self",
        "des_min_count": 3,
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    jobs = parse_jobs(proc.stdout)
    rules = [j.rule for j in jobs]
    assert "im_generate" not in rules
    assert rules.count("im_shapepipe") == 5
    assert rules.count("im_calibrate") == 5
    assert "im_mbias" in rules
    cal_job = next(j for j in jobs if j.rule == "im_calibrate")
    assert not any("_zbin" in o for o in cal_job.output)
    # Default sif (registry URI) must not export SP_CONTAINER=docker://...
    assert "SP_CONTAINER=docker://" not in proc.stdout


@pytest.mark.parametrize("kind", ["hdf5", "hats"])
def test_dag_premerged_catalogues_hdf5_and_hats(tmp_path, kind):
    """Pre-merged HDF5 or HATS catalogues skip both generation and ShapePipe."""
    sims = tmp_path / "sims"
    _touch_prebuilt_sims(sims, "_skills_2-blended", with_truth=True)
    prods = tmp_path / "products"
    for b in BRANCHES:
        sim = f"{b}_skills_2-blended"
        if kind == "hdf5":
            p = prods / sim / f"final_cat_{sim}.hdf5"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        else:
            d = prods / sim / "shapes"
            d.mkdir(parents=True, exist_ok=True)
            (d / "hats.properties").write_text("catalog_name=sim\n")

    cat_tpl = (
        str(prods / "{sim}" / "final_cat_{sim}.hdf5")
        if kind == "hdf5"
        else str(prods / "{sim}" / "shapes")
    )
    cfg = {
        "grids_base": str(tmp_path / "grids"),
        "input_sims_base": str(sims),
        "layout": "skills",
        "num": "2-blended",
        "catalogues": cat_tpl,
        "mask_config": "config/calibration/mask_v2.0_im_sim.yaml",
        "weight_table": "unit",
        "des_min_count": 3,
        "z_bin_edges": [0.10, 0.50, 1.20],
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    jobs = parse_jobs(proc.stdout)
    rules = [j.rule for j in jobs]
    assert "im_generate" not in rules
    assert "im_shapepipe" not in rules
    assert "im_manifest" in rules
    assert rules.count("im_calibrate") == 5
    assert "im_mbias" in rules
    if kind == "hats":
        cal_job = next(j for j in jobs if j.rule == "im_calibrate")
        assert any(i.endswith("hats.properties") for i in cal_job.input)


def test_dag_schema_rejects_unknown_and_missing_keys(tmp_path):
    base = {
        "grids_base": str(tmp_path / "grids"),
        "input_sims_base": str(tmp_path / "sims"),
        "num": 1,
        "mask_config": "config/calibration/mask_v2.0_im_sim.yaml",
        "weight_table": "unit",
        "des_min_count": 3,
    }
    # Missing both shapepipe_repo and catalogues
    proc = _dry_run(tmp_path, base)
    assert proc.returncode != 0
    assert "shapepipe_repo" in (proc.stdout + proc.stderr)

    # Unknown typo key
    bad = {**base, "catalogues": "/x/{sim}.hdf5", "bogus_key": 123}
    proc = _dry_run(tmp_path, bad)
    assert proc.returncode != 0
    assert "bogus_key" in (proc.stdout + proc.stderr)
