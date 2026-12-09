"""Host-side Snakemake DAG dry-run tests for workflow/image_sims/Snakefile.

Exercises all three entry points (end-to-end generation, pre-built images with
ShapePipe ``sp run``, and pre-merged HDF5/HATS catalogues), data-root expansion,
``SHAPEPIPE_REPO`` auto-discovery, starter example configs, per-true-z-bin
wiring, and fail-fast config validation.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import yaml
from conftest import REPO, parse_jobs

SNAKEFILE = REPO / "workflow" / "image_sims" / "Snakefile"
EXAMPLES_DIR = REPO / "workflow" / "image_sims" / "examples"
BRANCHES = ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]


def _dry_run(tmp_path, cfg, target="im_mbias", extra=(), env_overrides=None):
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({"image_sims": cfg}, sort_keys=False))
    workdir = tmp_path / "smk"
    workdir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.pop("SHAPEPIPE_REPO", None)
    if env_overrides:
        env.update(env_overrides)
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
        env=env,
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
    out = tmp_path / "out"
    cfg = {
        "output_dir": str(out),
        "sims_dir": str(sims),
        "layout": "skills",
        "num": "2-blended",
        "sp_profile": "fir",
        "psf_model": "psfex",
        "generate": {
            "campaign_dir": "${unions_data}/image-sims/fields/fir_b0269",
            # Unresolved ${candide_n17} on non-Candide hosts must not trip
            # Snakemake's wildcard parser in params strings.
            "skills": "${candide_n17}/skills/*.feather",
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
        "weight_table": "unit",
        "z_bin_edges": [0.10, 0.38, 0.55, 0.75, 1.20],
    }
    # Exercises SHAPEPIPE_REPO auto-discovery and SPV_ROOT_UNIONS_DATA expansion
    proc = _dry_run(
        tmp_path,
        cfg,
        env_overrides={
            "SHAPEPIPE_REPO": str(tmp_path / "shapepipe"),
            "SPV_ROOT_UNIONS_DATA": str(tmp_path / "unions_data"),
        },
    )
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
        "output_dir": str(tmp_path / "out"),
        "sims_dir": str(sims),
        "layout": "grid",
        "num": 1,
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "psf_model": "fake",
        "psf_dict": str(psf_dict),
        "weight_table": "self",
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
        "output_dir": str(tmp_path / "out"),
        "sims_dir": str(sims),
        "layout": "skills",
        "num": "2-blended",
        "catalogues": cat_tpl,
        "weight_table": "unit",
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


@pytest.mark.parametrize(
    "example_name",
    ["blended_psfex.yaml", "grid_psfex.yaml", "existing_blended_zbins.yaml"],
)
def test_example_configs_parse_cleanly(tmp_path, example_name):
    """Every committed starter config parses and builds a valid DAG."""
    raw = yaml.safe_load((EXAMPLES_DIR / example_name).read_text())
    cfg = dict(raw["image_sims"])
    sims = tmp_path / "sims"
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["sims_dir"] = str(sims)
    cfg["weight_table"] = "unit"
    if cfg.get("catalogues"):
        _touch_prebuilt_sims(sims, f"_{cfg['layout']}_{cfg['num']}", with_truth=True)
        prods = tmp_path / "products"
        for b in BRANCHES:
            sim = f"{b}_{cfg['layout']}_{cfg['num']}"
            p = prods / sim / f"final_cat_{sim}.hdf5"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        cfg["catalogues"] = str(prods / "{sim}" / "final_cat_{sim}.hdf5")

    proc = _dry_run(
        tmp_path,
        cfg,
        env_overrides={"SHAPEPIPE_REPO": str(tmp_path / "shapepipe")},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_dag_schema_rejects_unknown_and_missing_keys(tmp_path):
    base = {
        "output_dir": str(tmp_path / "out"),
        "sims_dir": str(tmp_path / "sims"),
        "num": 1,
        "weight_table": "unit",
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

    # psf.model='psfex' requires psfex_models (and does not require stars)
    gen_base = {
        "campaign_dir": str(tmp_path / "field"),
        "skills": str(tmp_path / "skills/*.feather"),
        "mag_column": "r_SDSS_apparent_corr",
        "mag_range": [15.0, 27.0],
        "shear": 0.025,
        "seed": 1,
    }
    bad_psfex = {
        **base,
        "shapepipe_repo": str(tmp_path / "sp"),
        "generate": {**gen_base, "psf": {"model": "psfex"}},
    }
    proc = _dry_run(tmp_path, bad_psfex)
    assert proc.returncode != 0
    assert "psfex_models" in (proc.stdout + proc.stderr)

    # psf.model='moffat' requires stars
    bad_moffat = {
        **base,
        "shapepipe_repo": str(tmp_path / "sp"),
        "generate": {**gen_base, "psf": {"model": "moffat"}},
    }
    proc = _dry_run(tmp_path, bad_moffat)
    assert proc.returncode != 0
    assert "stars" in (proc.stdout + proc.stderr)
