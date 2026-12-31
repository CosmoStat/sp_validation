"""Host-side Snakemake DAG dry-run tests for workflow/image_sims/Snakefile.

Exercises all three entry points of the unified five-band workflow:
1. End-to-end (``generate:`` + ``measure: true``): Narcissus -> ShapePipe edge -> im_mbias.
2. Pre-built five-band set (``generate: null`` + ``measure: true``): ShapePipe edge -> im_mbias.
3. Already-measured runs (``measure: false`` + optional ``against_run_dir``): im_mbias only.

Also checks ShapePipe edge config key compliance (``photometry:``, ``psf_model: fitted``,
``hsc_z_dir``, optional ``hsc_g_dir``, and rejection of dropped pre-edge keys),
``SHAPEPIPE_REPO`` auto-discovery, starter example configs, and fail-fast schema checks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import yaml
from conftest import REPO, parse_jobs

SNAKEFILE = REPO / "workflow" / "image_sims" / "Snakefile"
EXAMPLES_DIR = REPO / "workflow" / "image_sims" / "examples"
SHEARS = ["1p2z", "1m2z", "1z2p", "1z2m"]


def _make_set_blocks(set_dir, pairs=("00",)):
    blocks = set_dir / "blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    for idx, pair in enumerate(pairs):
        t0 = f"{182 + 2 * idx}.277"
        t1 = f"{183 + 2 * idx}.277"
        (blocks / f"{pair}.json").write_text(
            json.dumps(
                {
                    "tiles": [t0, t1],
                    "tile_centres": [[137.3 + idx, 48.5], [138.1 + idx, 48.5]],
                    "tile_exposures": {t0: ["2368145"], t1: ["2368145"]},
                    "exposure_corners": {"2368145": [[137.0, 48.0]] * 4},
                    "rms": {"2368145": [10.0] * 40},
                    "star_density": 8000.0,
                    "seed": 2000 + idx,
                    "patch_centre": [215.3, -2.95],
                    "skills": "/tmp/skills*.feather",
                    "star_magnitudes": "/tmp/stars_r.npz",
                    "ebv": 0.02,
                }
            )
        )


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


def test_dag_end_to_end_generate_measure_score(tmp_path):
    """End-to-end mode schedules im_generate -> im_shapepipe -> im_mbias."""
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00", "01"))
    out = tmp_path / "out"
    cfg = {
        "set_dir": str(set_dir),
        "output_dir": str(out),
        "pairs": ["00", "01"],
        "generate": {
            "kit_dir": "/tmp/kit",
            "residual_prior": "/tmp/prior.npz",
            "delivered": "/tmp/rays.npz",
            "real_dir": "/tmp/real",
            "bands": ["u", "g", "i", "z"],
        },
        "measure": True,
        "photoz_weights": "/tmp/frostz.npz",
        "fit_z": True,
        "fit_g": True,
        "score_by": "redshift",
    }
    proc = _dry_run(
        tmp_path,
        cfg,
        env_overrides={"SHAPEPIPE_REPO": str(tmp_path / "shapepipe")},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    jobs = parse_jobs(proc.stdout)
    rules = [j.rule for j in jobs]
    assert "im_generate_config" in rules
    assert rules.count("im_generate") == 2
    assert "im_run_metadata" in rules
    assert rules.count("im_shapepipe_config") == 8
    assert rules.count("im_shapepipe") == 8
    assert "im_mbias" in rules
    assert "sp_validation.image_sims.generate" in proc.stdout
    assert f"{set_dir}/bright_stars/00.npz" in proc.stdout
    assert "--by redshift" in proc.stdout


def test_dag_prebuilt_set_skips_generate(tmp_path):
    """Pre-built five-band set skips im_generate and runs ShapePipe edge -> im_mbias."""
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00",))
    cfg = {
        "set_dir": str(set_dir),
        "output_dir": str(tmp_path / "out"),
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "measure": True,
        "photoz_weights": "/tmp/frostz_bundle-v4-own.npz",
        "fit_z": True,
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rules = [j.rule for j in parse_jobs(proc.stdout)]
    assert "im_generate" not in rules
    assert rules.count("im_shapepipe_config") == 4
    assert rules.count("im_shapepipe") == 4
    assert "im_mbias" in rules
    assert "--by photoz" in proc.stdout
    assert "--r-limit 24.5" in proc.stdout


def test_dag_score_only_with_against(tmp_path):
    """Score-only mode skips both generation and ShapePipe and passes --against."""
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00", "01"))
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    cfg = {
        "set_dir": str(set_dir),
        "output_dir": str(tmp_path / "out"),
        "measure": False,
        "run_dir": str(run_a),
        "against_run_dir": str(run_b),
        "score_by": "magnitude",
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rules = [j.rule for j in parse_jobs(proc.stdout)]
    assert rules == ["im_mbias"]
    assert f"--run {run_a}" in proc.stdout
    assert f"--against {run_b}" in proc.stdout


def test_im_shapepipe_config_emits_edge_keys_only(tmp_path):
    """Materialised ShapePipe config uses edge keys and zero dropped pre-edge keys."""
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00",))
    out = tmp_path / "out"
    cfg = {
        "set_dir": str(set_dir),
        "output_dir": str(out),
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "measure": True,
        "psf_model": "fitted",
        "exposure_masking": "weightmask",
        "bands": "u,g,r,i,z",
        "photoz_weights": "/tmp/frostz_bundle.npz",
        "fit_z": True,
        "fit_g": True,
    }
    cfg_path = tmp_path / "run.yaml"
    cfg_path.write_text(yaml.safe_dump({"image_sims": cfg}, sort_keys=False))
    workdir = tmp_path / "smk"
    workdir.mkdir()
    target = str(out / "out" / "00_182.277_1p2z" / "run.yaml")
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
            target,
            "--configfile",
            str(cfg_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    sp_cfg = yaml.safe_load((out / "out" / "00_182.277_1p2z" / "run.yaml").read_text())
    assert sp_cfg["psf_model"] == "fitted"
    assert sp_cfg["exposure_masking"] == "weightmask"
    assert sp_cfg["inputs"]["tiles"].endswith("/images/00/1p2z-rays/images/SP_tiles")
    assert sp_cfg["photometry"] == {
        "bands": "u,g,r,i,z",
        "band_dirs": [f"{set_dir}/images/00/1p2z/bands"],
        "dust_map": f"{set_dir}/dust/00.fits",
        "photoz_weights": "/tmp/frostz_bundle.npz",
    }
    assert sp_cfg["hsc_z_dir"] == f"{set_dir}/images/00/1p2z/bands"
    assert sp_cfg["hsc_g_dir"] == f"{set_dir}/images/00/1p2z/bands"
    assert sp_cfg["hsc_g_colour"] is True
    for dropped in ("tractor", "frostz", "aperture_photometry", "hsc_z_fit"):
        assert dropped not in sp_cfg

    # Changing fit_z in the same output_dir retriggers im_shapepipe_config (tracked in params:).
    cfg["fit_z"] = False
    cfg_path.write_text(yaml.safe_dump({"image_sims": cfg}, sort_keys=False))
    proc2 = subprocess.run(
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
            target,
            "--configfile",
            str(cfg_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    sp_cfg2 = yaml.safe_load((out / "out" / "00_182.277_1p2z" / "run.yaml").read_text())
    assert sp_cfg2["hsc_z_dir"] == ""


def test_dag_splits_four_tile_block_into_two_tile_chunks(tmp_path):
    """Blocks with >2 tiles split into 2-tile ShapePipe runs matching score.py."""
    set_dir = tmp_path / "set"
    blocks = set_dir / "blocks"
    blocks.mkdir(parents=True)
    tiles = ["182.277", "183.277", "184.277", "185.277"]
    (blocks / "00.json").write_text(
        json.dumps(
            {
                "tiles": tiles,
                "tile_centres": [[137.3 + i, 48.5] for i in range(4)],
                "tile_exposures": {t: ["2368145"] for t in tiles},
                "exposure_corners": {"2368145": [[137.0, 48.0]] * 4},
                "rms": {"2368145": [10.0] * 40},
                "star_density": 8000.0,
                "seed": 2000,
                "patch_centre": [215.3, -2.95],
                "skills": "/tmp/skills*.feather",
                "star_magnitudes": "/tmp/stars_r.npz",
                "ebv": 0.02,
            }
        )
    )
    out = tmp_path / "out"
    cfg = {
        "set_dir": str(set_dir),
        "output_dir": str(out),
        "shapepipe_repo": str(tmp_path / "shapepipe"),
        "photoz_weights": "/tmp/frostz_bundle-v4-own.npz",
        "measure": True,
    }
    proc = _dry_run(tmp_path, cfg)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rules = [j.rule for j in parse_jobs(proc.stdout)]
    assert rules.count("im_shapepipe_config") == 8
    assert rules.count("im_shapepipe") == 8
    assert "00_182.277_1p2z" in proc.stdout
    assert "00_184.277_1p2z" in proc.stdout


@pytest.mark.parametrize(
    "example_name",
    [
        "five_band_candide.yaml",
        "real_sky_balrog.yaml",
        "real_sky_balrog_twin.yaml",
        "score_existing_runs.yaml",
        "self_staging.yaml",
    ],
)
def test_example_configs_parse_cleanly(tmp_path, example_name):
    """Every committed starter config parses and builds a valid DAG."""
    raw = yaml.safe_load((EXAMPLES_DIR / example_name).read_text())
    cfg = dict(raw["image_sims"])
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00",))
    cfg["set_dir"] = str(set_dir)
    cfg["output_dir"] = str(tmp_path / "out")
    if cfg.get("run_dir"):
        run_dir = tmp_path / "run_a"
        run_dir.mkdir()
        cfg["run_dir"] = str(run_dir)
    if cfg.get("against_run_dir"):
        against = tmp_path / "run_b"
        against.mkdir()
        cfg["against_run_dir"] = str(against)
    proc = _dry_run(
        tmp_path,
        cfg,
        env_overrides={"SHAPEPIPE_REPO": str(tmp_path / "shapepipe")},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_dag_schema_rejects_unknown_missing_and_dropped_keys(tmp_path):
    set_dir = tmp_path / "set"
    _make_set_blocks(set_dir, pairs=("00",))
    base = {
        "set_dir": str(set_dir),
        "output_dir": str(tmp_path / "out"),
        "measure": True,
    }
    # Missing shapepipe_repo when measure=true
    proc = _dry_run(tmp_path, base)
    assert proc.returncode != 0
    assert "shapepipe_repo" in (proc.stdout + proc.stderr)

    # Unknown typo key
    bad = {**base, "measure": False, "bogus_key": 123}
    proc = _dry_run(tmp_path, bad)
    assert proc.returncode != 0
    assert "bogus_key" in (proc.stdout + proc.stderr)

    # Dropped pre-edge psf_model: psfex
    bad_psf = {**base, "measure": False, "psf_model": "psfex"}
    proc = _dry_run(tmp_path, bad_psf)
    assert proc.returncode != 0
    assert "fitted" in (proc.stdout + proc.stderr)

    # Dropped pre-edge sp_extra key
    bad_sp = {**base, "measure": False, "sp_extra": {"tractor": {"bands": "r"}}}
    proc = _dry_run(tmp_path, bad_sp)
    assert proc.returncode != 0
    assert "tractor" in (proc.stdout + proc.stderr)

    # Dropped pre-edge psf_model: psfex inside sp_extra
    bad_sp_psf = {**base, "measure": False, "sp_extra": {"psf_model": "psfex"}}
    proc = _dry_run(tmp_path, bad_sp_psf)
    assert proc.returncode != 0
    assert "fitted" in (proc.stdout + proc.stderr)

    # Unquoted float tile ID rejected with clear message
    bad_tiles = {**base, "measure": False, "tiles": [182.277]}
    proc = _dry_run(tmp_path, bad_tiles)
    assert proc.returncode != 0
    assert "quoted strings" in (proc.stdout + proc.stderr)

    # Missing photoz_weights with multi-band measure fails fast instead of downgrading PSF
    bad_pz = {**base, "shapepipe_repo": str(tmp_path / "shapepipe"), "measure": True}
    proc = _dry_run(tmp_path, bad_pz)
    assert proc.returncode != 0
    assert "photoz_weights" in (proc.stdout + proc.stderr)
