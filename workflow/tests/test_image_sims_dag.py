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


def _dry_run(tmp_path, cfg, target="im_mbias", cores=1, extra=(), env_overrides=None):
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
            "--cores",
            str(cores),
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
            "campaign_dir": "${unions_imsim}/fields/fir_b0269",
            # Unresolved ${candide_n17} on non-Candide hosts must not trip
            # Snakemake's wildcard parser in params strings.
            "skills": "${candide_n17}/skills/*.feather",
            "mag_column": "r_SDSS_apparent_corr",
            "mag_range": [15.0, 27.0],
            "shear": 0.025,
            "seed": 2,
            "psf": {
                "model": "psfex",
                "psfex_models": "${unions_imsim}/exp_psf",
                "vary": True,
            },
        },
        # VOSpace weight_table URI must not be treated as a missing local input
        "weight_table": "vos:cfis/weak_lensing/ShapePipe/v2.x/v2.0.0/catalogs/des_weights.fits",
        "z_bin_edges": [0.10, 0.38, 0.55, 0.75, 1.20],
    }
    # Exercises SHAPEPIPE_REPO auto-discovery and SPV_ROOT_UNIONS_IMSIM expansion
    proc = _dry_run(
        tmp_path,
        cfg,
        env_overrides={
            "SHAPEPIPE_REPO": str(tmp_path / "shapepipe"),
            "SPV_ROOT_UNIONS_IMSIM": str(tmp_path / "unions_imsim"),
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
    mbias_job = next(j for j in jobs if j.rule == "im_mbias")
    assert any("selection_ngmix.yaml" in i for i in mbias_job.input)
    for name in ("mask_v2.0_im_sim.yaml", "mask_per_image_detection_im_sim.yaml"):
        assert any(name in i for i in cal_job.input)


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
    if cfg.get("catalogues"):
        _touch_prebuilt_sims(sims, f"_{cfg['layout']}_{cfg['num']}", with_truth=True)
        prods = tmp_path / "products"
        for b in BRANCHES:
            sim = f"{b}_{cfg['layout']}_{cfg['num']}"
            p = prods / sim / f"final_cat_{sim}.hdf5"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        cfg["catalogues"] = str(prods / "{sim}" / "final_cat_{sim}.hdf5")

    # Test with the real default weight_table (${unions_v2}/v2.0.0/catalogs/des_weights.fits),
    # which resolves locally on Fir/Nibi and to a vos: URI elsewhere (e.g. GitHub CI).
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


def test_dag_self_staging_local_vs_vos_and_custom_field(tmp_path):
    """Local roots skip staging rules; vos: and generate.stage wire login-node rules."""
    local_root = tmp_path / "local_imsim"
    (local_root / "fields" / "fir_b0269").mkdir(parents=True)
    wt_file = tmp_path / "des_weights.fits"
    wt_file.write_bytes(b"")

    base_gen = {
        "campaign_dir": "${unions_imsim}/fields/fir_b0269",
        "skills": "${unions_imsim}/skills/skills_v07Ds_input_part*.feather",
        "mag_column": "r_SDSS_apparent_corr",
        "mag_range": [15.0, 27.0],
        "shear": 0.025,
        "seed": 2,
        "psf": {
            "model": "psfex",
            "psfex_models": "${unions_imsim}/exp_psf",
            "vary": True,
        },
        "star_population": {
            "catalogue": "${unions_imsim}/skills/stars/trilegal.feather",
            "mag_range": [17.5, 26.0],
        },
    }
    cfg = {
        "output_dir": str(tmp_path / "out_local"),
        "sims_dir": str(tmp_path / "sims_local"),
        "layout": "skills",
        "num": "1-blended",
        "psf_model": "psfex",
        "generate": base_gen,
        "weight_table": str(wt_file),
        "z_bin_edges": [0.10, 0.50, 1.20],
    }

    # (a) Shared local root: zero staging rules enter the DAG
    proc_local = _dry_run(
        tmp_path,
        cfg,
        env_overrides={
            "SHAPEPIPE_REPO": str(tmp_path / "shapepipe"),
            "SPV_ROOT_UNIONS_IMSIM": str(local_root),
        },
    )
    assert proc_local.returncode == 0, proc_local.stderr + proc_local.stdout
    local_rules = [j.rule for j in parse_jobs(proc_local.stdout)]
    assert not any(r.startswith("im_stage_") for r in local_rules)

    # (b) VOSpace fallback: login-node localrules stage every vos: resource + field
    vos_cfg = {
        **cfg,
        "output_dir": str(tmp_path / "out_vos"),
        "sims_dir": str(tmp_path / "sims_vos"),
        "weight_table": "vos:cfis/weak_lensing/ShapePipe/v2.x/v2.0.0/catalogs/des_weights.fits",
    }
    proc_vos = _dry_run(
        tmp_path,
        vos_cfg,
        env_overrides={
            "SHAPEPIPE_REPO": str(tmp_path / "shapepipe"),
            "SPV_ROOT_UNIONS_IMSIM": "vos:cfis/weak_lensing/ShapePipe/image-sims",
        },
    )
    assert proc_vos.returncode == 0, proc_vos.stderr + proc_vos.stdout
    vos_rules = [j.rule for j in parse_jobs(proc_vos.stdout)]
    assert "im_stage_field" in vos_rules
    assert "im_stage_vos_skills" in vos_rules
    assert "im_stage_vos_psfex_models" in vos_rules
    assert "im_stage_vos_weight_table" in vos_rules
    # skills/stars/trilegal.feather lies under skills/ and must reuse
    # im_stage_vos_skills rather than spawning a concurrent overlapping rule.
    assert "im_stage_vos_star_population" not in vos_rules
    assert "im_stage_vos_catalogue" not in vos_rules

    # (c) Custom local field with generate.stage: wires im_stage_field only
    custom_cfg = {
        **cfg,
        "output_dir": str(tmp_path / "out_custom"),
        "sims_dir": str(tmp_path / "sims_custom"),
        "generate": {
            **base_gen,
            "campaign_dir": str(tmp_path / "new_field"),
            "stage": {"tiles": ["253.246", "253.247"]},
        },
    }
    proc_custom = _dry_run(
        tmp_path,
        custom_cfg,
        env_overrides={
            "SHAPEPIPE_REPO": str(tmp_path / "shapepipe"),
            "SPV_ROOT_UNIONS_IMSIM": str(local_root),
        },
    )
    assert proc_custom.returncode == 0, proc_custom.stderr + proc_custom.stdout
    custom_rules = [j.rule for j in parse_jobs(proc_custom.stdout)]
    assert "im_stage_field" in custom_rules
    assert not any(r.startswith("im_stage_vos_") for r in custom_rules)


def test_dag_im_shapepipe_threads_parallel_on_slurm_serial_in_allocation(tmp_path):
    """im_shapepipe uses threads=1 for Slurm submission and workflow.cores for --in-allocation."""
    sims = tmp_path / "sims"
    _touch_prebuilt_sims(sims, "_skills_1", with_truth=False)
    base = {
        "output_dir": str(tmp_path / "out_slurm"),
        "sims_dir": str(sims),
        "layout": "skills",
        "num": 1,
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "sp_profile": "nibi",
        "psf_model": "psfex",
        "weight_table": "unit",
    }
    proc_slurm = _dry_run(tmp_path, base, cores=8)
    assert proc_slurm.returncode == 0, proc_slurm.stderr + proc_slurm.stdout
    assert "    threads: 8" not in proc_slurm.stdout

    alloc_cfg = {
        **base,
        "output_dir": str(tmp_path / "out_alloc"),
        "sp_profile": "fir",
        "sp_args": "--in-allocation",
    }
    proc_alloc = _dry_run(tmp_path, alloc_cfg, cores=8)
    assert proc_alloc.returncode == 0, proc_alloc.stderr + proc_alloc.stdout
    assert "    threads: 8" in proc_alloc.stdout


def test_dag_astra_cli_decisions_match_lc_recipe(tmp_path):
    """lc-style --config decisions=... generate=true resolves through options.yaml."""
    workdir = tmp_path / "smk"
    workdir.mkdir()
    env = os.environ.copy()
    env["SHAPEPIPE_REPO"] = str(tmp_path / "shapepipe")
    env["SPV_ROOT_UNIONS_IMSIM"] = str(tmp_path / "imsim")
    env["SPV_ROOT_UNIONS_V2"] = str(tmp_path / "v2")
    wt = tmp_path / "v2" / "v2.0.0" / "catalogs" / "des_weights.fits"
    wt.parent.mkdir(parents=True)
    wt.write_bytes(b"")

    proc = subprocess.run(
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
            "im_mbias",
            "--config",
            f"output_dir={tmp_path / 'out'}",
            f"sims_dir={tmp_path / 'sims'}",
            "num=1",
            "generate=true",
            "decisions=field=fir_b0269,galaxy_layout=skills_positions,"
            "magnitude_range=r15p0_27p0,psf_model=psfex_stamps,"
            "simulation_weight_table=data_table",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    jobs = parse_jobs(proc.stdout)
    rules = [j.rule for j in jobs]
    assert "im_generate" in rules
    assert rules.count("im_shapepipe") == 5
    assert "im_mbias" in rules
    gen_job = next(j for j in jobs if j.rule == "im_generate")
    assert any("_skills_1/basic_info.txt" in o for o in gen_job.output)
    assert "sp_validation.image_sims.generate" in proc.stdout
    assert "unions-twin" not in proc.stdout


@pytest.mark.parametrize("layout_opt", ["lattice_10arcsec", "skills_positions"])
def test_dag_grid_and_blended_share_realistic_psf_and_stars(tmp_path, layout_opt):
    """Both grid and skills layouts emit identical stars and spatially varying PSFEx."""
    out = tmp_path / f"out_{layout_opt}"
    cfg = {
        "output_dir": str(out),
        "sims_dir": str(tmp_path / "sims"),
        "num": "1-check",
        "decisions": {
            "field": "fir_b0269",
            "galaxy_layout": layout_opt,
            "psf_model": "psfex_stamps",
        },
        "generate": True,
        "weight_table": "unit",
    }
    cfg_path = tmp_path / f"run_{layout_opt}.yaml"
    cfg_path.write_text(yaml.safe_dump({"image_sims": cfg}, sort_keys=False))
    workdir = tmp_path / f"smk_{layout_opt}"
    workdir.mkdir()
    env = os.environ.copy()
    env["SHAPEPIPE_REPO"] = str(tmp_path / "shapepipe")
    env["SPV_ROOT_UNIONS_IMSIM"] = str(tmp_path / "imsim")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "-s",
            str(SNAKEFILE),
            "--directory",
            str(workdir),
            "--cores",
            "1",
            "im_generate_config",
            "--configfile",
            str(cfg_path),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    twin_cfg = yaml.safe_load((out / "twin_config.yaml").read_text())
    assert "star_population" in twin_cfg
    assert twin_cfg["psf"]["vary"] is True
    if layout_opt == "lattice_10arcsec":
        assert twin_cfg["layout"] == "grid"
        assert twin_cfg["grid_spacing_arcsec"] == 10.0
    else:
        assert twin_cfg["layout"] == "skills"
        assert "grid_spacing_arcsec" not in twin_cfg
