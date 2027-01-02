"""Unit tests for the unified ``spv-check`` validation CLI and primitives."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pytest
import yaml

from sp_validation import blinding, response
from sp_validation.validate_catalog import (
    ALL_TESTS,
    BMODE_TESTS,
    DEFAULT_TESTS,
    PRESETS,
    ValidationConfig,
    accumulate_slice_branch,
    cell_calibration_lookup,
    contract_fixed_weight_sums,
    iter_metacal_branches,
    load_selection_config,
    main,
    measure_joint_slices,
    measure_mcal_fft,
    measure_slices,
    resolve_data_file,
    resolve_tests,
    rounded_size_snr,
    run_tiles,
    run_validation,
    selection_fingerprint,
)
from sp_validation.validate_catalog.cli import (
    _build_config,
    _normalize_argv,
    build_parser,
)
from sp_validation.validate_catalog.io_loader import resolve_blinding
from sp_validation.validate_catalog.reporting import compare_with_reference
from sp_validation.validate_catalog.runner import (
    FORBIDDEN_BLIND_KEYS,
    assert_blind_safe_payload,
)
from sp_validation.validate_catalog.slurm import (
    SlurmSpec,
    render_sbatch_script,
    strip_slurm_args,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_npz(
    path: Path,
    *,
    n: int = 2400,
    seed: int = 123,
    blind: str | None = None,
    with_bins: bool = True,
) -> Path:
    rng = np.random.default_rng(seed)
    ra = rng.uniform(160.0, 166.0, size=n)
    dec = rng.uniform(36.0, 42.0, size=n)
    e1_psf = rng.normal(0.0, 0.03, size=n)
    e2_psf = rng.normal(0.0, 0.03, size=n)
    e1 = rng.normal(0.0, 0.25, size=n) + 0.005 * e1_psf
    e2 = rng.normal(0.0, 0.25, size=n) + 0.005 * e2_psf
    w = rng.uniform(0.5, 2.0, size=n)
    payload: dict[str, np.ndarray] = dict(
        ra=ra,
        dec=dec,
        e1=e1,
        e2=e2,
        w=w,
        e1_PSF=e1_psf,
        e2_PSF=e2_psf,
        T_PSF=rng.uniform(0.18, 0.35, size=n),
        SIZE_RATIO=rng.uniform(0.4, 3.5, size=n),
        SNR=rng.uniform(12.0, 80.0, size=n),
        MAG_r=rng.uniform(20.5, 24.4, size=n),
        G_SHARE=rng.uniform(0.0, 0.6, size=n),
        Z_FITTED=rng.random(size=n) > 0.4,
    )
    if with_bins:
        bins = rng.integers(0, 4, size=n, dtype=np.int8)
        bins[: max(1, n // 10)] = -1  # exercise unbinned (-1) + tomographic mix
        payload["bin"] = bins
    if blind is not None:
        payload["blind"] = np.array(blind)
    np.savez(path, **payload)
    return path


def _make_synthetic_stars_npz(path: Path, *, n: int = 400, seed: int = 456) -> Path:
    rng = np.random.default_rng(seed)
    ra = rng.uniform(160.0, 166.0, size=n)
    dec = rng.uniform(36.0, 42.0, size=n)
    p1 = rng.normal(0.0, 0.03, size=n)
    p2 = rng.normal(0.0, 0.03, size=n)
    de1 = rng.normal(0.0, 0.003, size=n)
    de2 = rng.normal(0.0, 0.003, size=n)
    tp = rng.uniform(0.20, 0.30, size=n)
    ts = tp * (1.0 + rng.normal(0.0, 0.002, size=n))
    np.savez(
        path,
        RA=ra,
        DEC=dec,
        HSM_G1_PSF=p1,
        HSM_G2_PSF=p2,
        HSM_G1_STAR=p1 + de1,
        HSM_G2_STAR=p2 + de2,
        HSM_T_PSF=tp,
        HSM_T_STAR=ts,
        HSM_FLAG_PSF=np.zeros(n, dtype=np.int32),
        HSM_FLAG_STAR=np.zeros(n, dtype=np.int32),
        MAG=rng.uniform(18.5, 21.5, size=n),
        EXPOSURE=rng.integers(1, 20, size=n, dtype=np.int64),
    )
    return path


def _make_synthetic_metacal_hdf5(
    path: Path,
    sel_yaml: Path,
    *,
    n: int = 400,
    seed: int = 789,
    r_true: tuple[float, float] = (0.85, 0.90),
    c_true: tuple[float, float] = (0.002, -0.001),
) -> Path:
    """Create a synthetic 5-image metacal HDF5 tile + minimal selection YAML."""
    rng = np.random.default_rng(seed)
    step = 0.01
    ra = rng.uniform(160.05, 160.45, size=n)
    dec = rng.uniform(36.05, 36.45, size=n)
    g1_0 = rng.normal(r_true[0] * c_true[0], 0.05, size=n)
    g2_0 = rng.normal(r_true[1] * c_true[1], 0.05, size=n)
    snr = rng.uniform(15.0, 40.0, size=n)
    t_psf = rng.uniform(0.22, 0.30, size=n)
    t_gal = t_psf * rng.uniform(0.8, 2.5, size=n)

    cols: dict[str, np.ndarray] = {
        "RA": ra,
        "DEC": dec,
        "OBJECT_ID": np.arange(1, n + 1, dtype=np.int64),
        "NGMIX_SLOT": np.zeros(n, dtype=np.int16),
        "PRIMARY": np.ones(n, dtype=bool),
        "MAG_AUTO": rng.uniform(20.0, 24.0, size=n),
        "N_EPOCH": np.full(n, 4, dtype=np.int16),
        "GAIA_STAR": np.zeros(n, dtype=bool),
        "NGMIX_G1_PSF_ORIG_NOSHEAR": rng.normal(0.0, 0.02, size=n),
        "NGMIX_G2_PSF_ORIG_NOSHEAR": rng.normal(0.0, 0.02, size=n),
        "NGMIX_T_PSF_ORIG_NOSHEAR": t_psf,
    }
    shifts = {
        "NOSHEAR": (0.0, 0.0),
        "1P": (+step * r_true[0], 0.0),
        "1M": (-step * r_true[0], 0.0),
        "2P": (0.0, +step * r_true[1]),
        "2M": (0.0, -step * r_true[1]),
    }
    for suf, (dg1, dg2) in shifts.items():
        cols[f"NGMIX_G1_{suf}"] = g1_0 + dg1
        cols[f"NGMIX_G2_{suf}"] = g2_0 + dg2
        cols[f"NGMIX_G1_ERR_{suf}"] = np.full(n, 0.05)
        cols[f"NGMIX_G2_ERR_{suf}"] = np.full(n, 0.05)
        cols[f"NGMIX_SNR_{suf}"] = snr
        cols[f"NGMIX_T_{suf}"] = t_gal
        cols[f"NGMIX_T_PSF_RECONV_{suf}"] = t_psf
        cols[f"NGMIX_FLAGS_{suf}"] = np.zeros(n, dtype=np.int32)

    with h5py.File(path, "w") as f:
        for k, v in cols.items():
            f.create_dataset(k, data=v)

    sel_cfg = {
        "dat": [
            {
                "col_name": "N_EPOCH",
                "label": "epochs",
                "kind": "greater_equal",
                "value": 1,
            },
            {"col_name": "overlap", "label": "overlap", "kind": "equal", "value": True},
        ],
        "metacal": {
            "weight_scheme": "iv",
            "sigma_eps_prior": 0.26,
            "response_estimator": "joint",
            "gal_snr": "NGMIX_SNR",
            "gal_snr_min": 10.0,
            "gal_snr_max": 500.0,
            "gal_rel_size_min": 0.2,
            "gal_rel_size_max": 9.0,
            "gal_size_corr_ell": False,
            "psf_size_edges": [0.80, 0.88],
            "step": step,
        },
    }
    sel_yaml.write_text(yaml.safe_dump(sel_cfg))
    return path


# ---------------------------------------------------------------------------
# 1. CLI parsing, stdlib-only login-node import, and Candide Slurm generation
# ---------------------------------------------------------------------------


def test_top_level_import_is_stdlib_only():
    code = (
        "import sys, sp_validation.validate_catalog, "
        "sp_validation.validate_catalog.cli, sp_validation.validate_catalog.slurm; "
        "bad = [m for m in ('numpy', 'scipy', 'healpy', 'treecorr', 'h5py') if m in sys.modules]; "
        "assert not bad, f'heavy imports loaded on login node: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_subcommands_and_shorthand(tmp_path):
    p = build_parser()

    # Shorthand routes to `run`.
    norm = _normalize_argv(["cat.fits", "-o", str(tmp_path), "--preset", "shapes"])
    assert norm[0] == "run"
    args = p.parse_args(norm)
    cfg = _build_config(args)
    assert cfg.catalog == "cat.fits"
    assert cfg.preset == "shapes"
    assert "bmodes_config" not in cfg.enabled_tests()

    # Explicit `tiles` and `page` subcommands parse cleanly.
    t_args = p.parse_args(
        [
            "tiles",
            "/run/dir",
            str(tmp_path / "cache"),
            "--part",
            "0/4",
            "--r-limit",
            "24.5",
        ]
    )
    assert t_args.command == "tiles"
    assert t_args.part == "0/4"

    pg_args = p.parse_args(
        [
            "page",
            str(tmp_path / "cache"),
            "-o",
            str(tmp_path / "out"),
            "--reference",
            "ref.json",
        ]
    )
    assert pg_args.command == "page"
    pg_cfg = _build_config(pg_args)
    assert pg_cfg.reference == "ref.json"
    assert "bmodes_config" not in pg_cfg.enabled_tests()

    # --list-tests exits 0 cleanly.
    assert main(["--list-tests"]) == 0


def test_slurm_script_candide_guardrails(tmp_path):
    raw = [
        "run",
        "cat.fits",
        "-o",
        str(tmp_path),
        "--preset",
        "shapes",
        "--slurm-dry-run",
        "--cpus",
        "16",
        "--nice",
        "300",
        "--container",
        "/img/test.sif",
    ]
    cleaned = strip_slurm_args(raw)
    assert "--slurm-dry-run" not in cleaned
    assert "--cpus" not in cleaned
    assert "--container" not in cleaned
    assert cleaned[:2] == ["run", "cat.fits"]

    spec = SlurmSpec(
        out_dir=tmp_path, job_name="spv-test", container_image="/img/test.sif"
    )
    script = render_sbatch_script(spec, cleaned)
    for token in (
        "#SBATCH --exclude=n08,n17",
        "#SBATCH --nice=300",
        "ulimit -Su hard",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "HDF5_USE_FILE_LOCKING=FALSE",
        'WORK_TMP="/scratch/${USER}/${SLURM_JOB_ID:-$$}"',
        "apptainer exec --cleanenv",
        "/img/test.sif",
    ):
        assert token in script

    with pytest.raises(ValueError, match="exceeds polite limit"):
        render_sbatch_script(
            SlurmSpec(
                out_dir=tmp_path,
                job_name="big",
                cpus=32,
                container_image="/img/test.sif",
            ),
            cleaned,
        )


# ---------------------------------------------------------------------------
# 2. Strict blinding guard (default off B-modes & zero E-mode leakage)
# ---------------------------------------------------------------------------


def test_bmodes_off_by_default_and_opt_in():
    for preset in ("default", "shapes", "quick"):
        tests = resolve_tests(preset)
        assert not (set(tests) & set(BMODE_TESTS)), (
            f"{preset} unexpectedly enabled B-modes"
        )
    assert set(BMODE_TESTS) <= set(resolve_tests("default", include_bmodes=True))
    assert set(BMODE_TESTS) <= set(resolve_tests("bmodes"))
    assert set(BMODE_TESTS) <= set(resolve_tests("3x2pt"))
    assert set(BMODE_TESTS) <= set(resolve_tests("all"))
    assert DEFAULT_TESTS == resolve_tests("default")
    assert ALL_TESTS == PRESETS["all"]


def test_blinding_resolution_and_forbidden_key_guard():
    # Blinded by default even for blind='none' or None.
    assert resolve_blinding(None, allow_unblinded=False) is True
    assert resolve_blinding("none", allow_unblinded=False) is True
    assert resolve_blinding("unions", allow_unblinded=False) is True
    # Explicit opt-in only works on blind=none/None.
    assert resolve_blinding(None, allow_unblinded=True) is False
    assert resolve_blinding("none", allow_unblinded=True) is False
    # Refuses unblinding active blind.
    with pytest.raises(blinding.BlindingError):
        resolve_blinding("unions", allow_unblinded=True)

    # Recursive payload guard catches every forbidden key.
    assert_blind_safe_payload(
        {"tests": {"bmodes": {"xip_B": [0.0], "Bn": [0.0], "cl_bb": [0.0]}}}
    )
    for bad_key in sorted(FORBIDDEN_BLIND_KEYS):
        with pytest.raises(blinding.BlindingError):
            assert_blind_safe_payload({"nested": [{bad_key: [1.0, 2.0]}]})


def test_end_to_end_blinding_drops_emodes_and_blocks_active_blind_unblinding(
    tmp_path, capsys
):
    cat_blind = _make_synthetic_npz(tmp_path / "blind_cat.npz", n=1500, blind="unions")
    cat_pub = _make_synthetic_npz(tmp_path / "pub_cat.npz", n=1500, blind="none")

    # Active-blind catalog refuses --unblinded-published and --mock.
    for kw in (dict(unblinded_published=True), dict(is_mock=True)):
        cfg_bad = ValidationConfig(
            catalog=str(cat_blind),
            out_dir=tmp_path / "bad_out",
            only=("catalog_summary",),
            no_figure=True,
            **kw,
        )
        with pytest.raises(blinding.BlindingError):
            run_validation(cfg_bad, print_summary=False)

    # Blinded run with explicit --bmodes succeeds and leaks ZERO E-modes anywhere on disk.
    out_bl = tmp_path / "out_blinded"
    cfg_bl = ValidationConfig(
        catalog=str(cat_blind),
        out_dir=out_bl,
        preset="bmodes",
        npatch=8,
        nbins=6,
        nbins_int=120,
        theta_min=2.0,
        theta_max=40.0,
        theta_min_int=0.1,
        theta_max_int=100.0,
        lmax=128,
        nrot=6,
        cl_mode="map",
        nside=64,
        threads=2,
        no_figure=False,
    )
    rec_bl = run_validation(cfg_bl, print_summary=False)
    captured = capsys.readouterr()
    assert "chi2(E)" not in captured.out and "chi2(E)" not in captured.err
    assert rec_bl["blinding"]["is_blinded"] is True
    for jpath in [
        out_bl / "summary.json",
        out_bl / "null_tests.json",
        out_bl / "bmodes_compare.json",
        *(out_bl / "stages").glob("*.json"),
    ]:
        assert jpath.is_file()
        assert_blind_safe_payload(json.loads(jpath.read_text()), path=jpath.name)

    # --save-sacc on blinded catalog without --blind raises BlindingError.
    cfg_sacc_bad = ValidationConfig(
        catalog=str(cat_blind),
        out_dir=tmp_path / "sacc_bad",
        only=("bmodes_harmonic",),
        lmax=128,
        nrot=6,
        cl_mode="map",
        nside=64,
        save_sacc=tmp_path / "bad.sacc",
        no_figure=True,
    )
    with pytest.raises(blinding.BlindingError):
        run_validation(cfg_sacc_bad, print_summary=False)

    # Published blind=none catalog with --unblinded-published DOES keep E-modes.
    out_pub = tmp_path / "out_pub"
    cfg_pub = ValidationConfig(
        catalog=str(cat_pub),
        out_dir=out_pub,
        only=("catalog_summary", "bmodes_harmonic"),
        unblinded_published=True,
        lmax=128,
        nrot=6,
        cl_mode="map",
        nside=64,
        no_figure=True,
    )
    rec_pub = run_validation(cfg_pub, print_summary=False)
    assert rec_pub["blinding"]["is_blinded"] is False
    assert "cl_ee" in rec_pub["tests"]["bmodes_harmonic"]["metrics"]


# ---------------------------------------------------------------------------
# 3. Selection-keyed cache invalidation (NOT git SHA)
# ---------------------------------------------------------------------------


def test_selection_fingerprint_and_stage_cache_ignore_git_sha(tmp_path):
    sel1 = tmp_path / "sel1.yaml"
    sel2 = tmp_path / "sel2.yaml"
    base = {
        "dat": [],
        "metacal": {
            "weight_scheme": "iv",
            "gal_snr_min": 10.0,
            "gal_snr_max": 500.0,
            "gal_rel_size_min": 0.2,
            "gal_rel_size_max": 9.0,
            "gal_size_corr_ell": False,
            "psf_size_edges": [0.80],
        },
    }
    sel1.write_text(yaml.safe_dump(base))
    sel2.write_text(yaml.safe_dump(base))

    h1 = selection_fingerprint(sel1, r_limit=24.5)
    assert len(h1) == 12
    assert h1 == selection_fingerprint(sel1, r_limit=24.5)
    assert h1 != selection_fingerprint(sel1, r_limit=24.0)

    # Editing selection YAML invalidates fingerprint.
    mod = {**base, "metacal": {**base["metacal"], "gal_snr_min": 12.0}}
    sel2.write_text(yaml.safe_dump(mod))
    assert h1 != selection_fingerprint(sel2, r_limit=24.5)

    # Stage cache signature never includes spv_sha; skips unchanged stages.
    cat_path = _make_synthetic_npz(tmp_path / "c.npz", n=600)
    out = tmp_path / "stage_out"
    cfg = ValidationConfig(
        catalog=str(cat_path),
        out_dir=out,
        only=("catalog_summary",),
        skip_existing=True,
        no_figure=True,
    )
    run_validation(cfg, print_summary=False)
    stage_raw = json.loads((out / "stages" / "catalog_summary.json").read_text())
    assert "spv_sha" not in stage_raw["_signature"]
    assert "selection_key" in stage_raw["_signature"]

    # Mutating summary text inside cached stage proves --skip-existing reuses it.
    stage_raw["summary"] = "CACHED_MARKER"
    (out / "stages" / "catalog_summary.json").write_text(json.dumps(stage_raw))
    rec2 = run_validation(cfg, print_summary=False)
    assert rec2["tests"]["catalog_summary"]["summary"] == "CACHED_MARKER"

    # Changing an estimator parameter invalidates the stage cache.
    cfg_new = ValidationConfig(
        catalog=str(cat_path),
        out_dir=out,
        only=("catalog_summary",),
        nbins=15,
        skip_existing=True,
        no_figure=True,
    )
    rec3 = run_validation(cfg_new, print_summary=False)
    assert rec3["tests"]["catalog_summary"]["summary"] != "CACHED_MARKER"


# ---------------------------------------------------------------------------
# 4. Exact-recovery tests for all 5 Shapes primitives
# ---------------------------------------------------------------------------


def test_primitive_1_config_resolution():
    p = resolve_data_file("config/calibration/mask_per_image_detection.yaml")
    assert p.is_file()
    sel = load_selection_config(star_light="/custom/star_light.hsp")
    assert sel["maps"]["MASK_STAR_LIGHT"] == "/custom/star_light.hsp"
    assert Path(sel["_resolved_path"]).is_file()


def test_primitive_2_and_3_metacal_iterator_sums_and_cell_lookup(tmp_path):
    h5_p = tmp_path / "final_cat-160.252.hdf5"
    sel_p = tmp_path / "sel.yaml"
    _make_synthetic_metacal_hdf5(
        h5_p, sel_p, n=600, r_true=(0.82, 0.94), c_true=(0.003, -0.002)
    )

    sel = load_selection_config(sel_p)
    n_cells = 3  # psf_size_edges = [0.24, 0.27] -> 3 cells
    n_slots = 6
    sc = np.zeros((5, n_slots, n_cells), dtype=np.int64)
    sw = np.zeros((5, n_slots, n_cells), dtype=np.float64)
    sn = np.zeros((5, 2, n_slots, n_cells), dtype=np.float64)
    so = np.zeros((5, 2, n_slots, n_cells), dtype=np.float64)

    seen_branches = []
    for br in iter_metacal_branches(h5_p, sel):
        seen_branches.append(br["branch"])
        ib, sl, ce, w = br["branch_index"], br["slot"], br["cell"], br["w"]
        assert br["e1_psf"] is not None and br["e2_psf"] is not None
        for s_i, c_i, wi, g1i, g2i, g1n, g2n in zip(
            sl, ce, w, br["g1"], br["g2"], br["g1_ns"], br["g2_ns"]
        ):
            sc[ib, s_i, c_i] += 1
            sw[ib, s_i, c_i] += wi
            so[ib, 0, s_i, c_i] += wi * g1i
            so[ib, 1, s_i, c_i] += wi * g2i
            sn[ib, 0, s_i, c_i] += wi * g1n
            sn[ib, 1, s_i, c_i] += wi * g2n

    assert seen_branches == list(response.BRANCHES)
    sums = contract_fixed_weight_sums(
        sc, sw, sn, so, step=0.01, outer_slice=slice(0, n_slots)
    )
    est = response.estimate(
        sums,
        response.unit_table((np.array([0.0, 1.0]), np.array([0.0, 1.0]))),
        estimator="joint",
    )
    # Constant-shift synthetic metacal recovers exact R11 and R22 to machine precision.
    assert np.isclose(est["R"][0, 0], 0.82, atol=1e-10)
    assert np.isclose(est["R"][1, 1], 0.94, atol=1e-10)

    # cell_calibration_lookup handles global and per-cell + band-group records.
    rec_cells = {
        "cells": {
            "R": [np.diag([0.8, 0.9]).tolist(), np.diag([1.0, 1.0]).tolist()],
            "c_g": [0.001, -0.002],
        }
    }
    r_inv, c_cells, r_sc = cell_calibration_lookup(rec_cells, 2)
    assert np.allclose(r_inv[0], np.diag([1.0 / 0.8, 1.0 / 0.9]))
    assert np.allclose(r_sc, [0.85, 1.0])
    assert np.allclose(c_cells[0], [0.001, -0.002])


def test_primitive_4_rounded_size_and_joint_slices():
    sz = np.array([1.0, 2.0, 3.0])
    sn = np.array([20.0, 30.0, 40.0])
    sr0, snr0 = rounded_size_snr(sz, sn, np.zeros(3), np.zeros(3))
    assert np.allclose(sr0, sz)
    assert np.allclose(snr0, sn)
    sr1, _ = rounded_size_snr(
        np.array([2.0]), np.array([25.0]), np.array([0.3]), np.array([0.4])
    )
    assert np.isclose(sr1[0], 2.0 * (1.0 - 0.25) / (1.0 + 0.25))

    # Exact joint-response slice recovery across 10 sky blocks.
    n_blk, n_bins, step = 10, 3, 0.01
    r1_true = np.array([0.80, 0.90, 1.00])
    r2_true = np.array([0.85, 0.95, 1.05])
    c1_true = np.array([0.001, -0.002, 0.003])
    c2_true = np.array([-0.001, 0.002, -0.0005])
    arr_blk = np.zeros((n_blk, n_bins, 12))
    rng = np.random.default_rng(7)
    for b in range(n_blk):
        w = rng.uniform(0.5, 1.5, size=300)
        bidx = np.repeat(np.arange(n_bins), 100)
        mask = np.ones(300, dtype=bool)
        g1_0 = r1_true[bidx] * c1_true[bidx]
        g2_0 = r2_true[bidx] * c2_true[bidx]
        accumulate_slice_branch(arr_blk[b], 0, bidx, mask, w, g1_0, g2_0)
        accumulate_slice_branch(
            arr_blk[b], 1, bidx, mask, w, g1_0 + step * r1_true[bidx], g2_0
        )
        accumulate_slice_branch(
            arr_blk[b], 2, bidx, mask, w, g1_0 - step * r1_true[bidx], g2_0
        )
        accumulate_slice_branch(
            arr_blk[b], 3, bidx, mask, w, g1_0, g2_0 + step * r2_true[bidx]
        )
        accumulate_slice_branch(
            arr_blk[b], 4, bidx, mask, w, g1_0, g2_0 - step * r2_true[bidx]
        )

    rows = measure_joint_slices(
        arr_blk, np.arange(n_blk), ["lo", "mid", "hi"], step=step
    )
    for i, row in enumerate(rows):
        assert row["valid"] is True
        assert np.isclose(row["R1"], r1_true[i], atol=1e-10)
        assert np.isclose(row["R2"], r2_true[i], atol=1e-10)
        assert np.isclose(row["c1_1e3"], 1e3 * c1_true[i], atol=1e-10)
        assert np.isclose(row["c2_1e3"], 1e3 * c2_true[i], atol=1e-10)

    # Calibrated slice primitive recovers constant offset cleanly.
    vals = np.linspace(0.1, 2.9, 600)
    blks = np.arange(600) % 6
    srows = measure_slices(
        vals,
        np.array([0.0, 1.0, 2.0, 3.0]),
        ["a", "b", "c"],
        np.full(600, 0.002),
        np.full(600, -0.003),
        np.ones(600),
        blks,
    )
    assert all(
        r["valid"] and np.isclose(r["c1_1e3"], 2.0) and np.isclose(r["c2_1e3"], -3.0)
        for r in srows
    )


def test_primitive_5_mcal_fft_exact_zero_and_modulation():
    # Uniform response sky: C_32 == R_0 * W -> m_cal(theta) must be identically 0.
    rng = np.random.default_rng(42)
    nside = 1024
    ra = rng.uniform(160.0, 165.0, size=6000)
    dec = rng.uniform(36.0, 41.0, size=6000)
    upix = np.unique(hp.ang2pix(nside, ra, dec, nest=True, lonlat=True))
    w0 = rng.uniform(0.5, 2.0, size=len(upix))
    w1 = rng.uniform(0.5, 2.0, size=len(upix))
    r0 = 0.92
    mcal = np.zeros((len(upix), 2, 3), dtype=np.float64)
    mcal[:, 0, 0], mcal[:, 1, 0] = w0, w1
    mcal[:, 0, 1], mcal[:, 1, 1] = r0 * w0, r0 * w1
    mcal[:, 0, 2], mcal[:, 1, 2] = r0 * w0, r0 * w1

    edges = np.array([5.0, 12.0, 30.0, 80.0])
    out = measure_mcal_fft(upix, mcal, nside=nside, edges=edges, parts=4)
    assert np.allclose(out["m_32cell_1e3"], 0.0, atol=1e-9)
    assert np.allclose(out["m_1cell_1e3"], 0.0, atol=1e-9)

    # Spatially varying response (exact 50/50 split with R = 0.80 vs 1.00, unit weights)
    # gives analytical small-scale m_cal ~ (0.1/0.9)^2 / 2e-3 = +6.17 [1e-3].
    ra_u, _ = hp.pix2ang(nside, upix, nest=True, lonlat=True)
    r_var = np.where(ra_u < float(np.median(ra_u)), 0.80, 1.00)
    ones = np.ones(len(upix), dtype=np.float64)
    mcal_v = np.zeros_like(mcal)
    mcal_v[:, 0, 0], mcal_v[:, 1, 0] = ones, ones
    mcal_v[:, 0, 1], mcal_v[:, 1, 1] = r_var, r_var
    mcal_v[:, 0, 2], mcal_v[:, 1, 2] = 0.90 * ones, 0.90 * ones
    out_v = measure_mcal_fft(upix, mcal_v, nside=nside, edges=edges, parts=4)
    assert out_v["m_32cell_1e3"][0] > 4.0
    assert np.allclose(out_v["m_1cell_1e3"], 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. Outputs, null_tests.json schema, --reference diff, and tiles/page round-trip
# ---------------------------------------------------------------------------


def test_outputs_null_tests_schema_and_reference_diff(tmp_path):
    cat_p = _make_synthetic_npz(tmp_path / "cat.npz", n=1600, blind="none")
    star_p = _make_synthetic_stars_npz(tmp_path / "stars.npz", n=300)

    out1 = tmp_path / "run1"
    cfg1 = ValidationConfig(
        catalog=str(cat_p),
        out_dir=out1,
        stars=str(star_p),
        only=("catalog_summary", "psf_object", "preferred_axis", "systematic_splits"),
        threads=2,
        npatch=8,
        no_figure=False,
    )
    rec1 = run_validation(cfg1, print_summary=False)

    # Verify all required outputs exist.
    assert (out1 / "summary.json").is_file()
    assert (out1 / "summary.txt").is_file()
    assert (out1 / "null_tests.json").is_file()
    png_bytes = (out1 / "overview.png").read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(png_bytes) > 5000

    # Verify exact page/null_tests.json schema.
    nt = json.loads((out1 / "null_tests.json").read_text())
    assert set(nt.keys()) == {"what", "rows"}
    assert isinstance(nt["what"], str) and len(nt["rows"]) >= 3
    required_row_keys = {"group", "label", "value", "error", "limit", "unit", "from"}
    allowed_row_keys = required_row_keys | {"tiles", "undecided"}
    for row in nt["rows"]:
        assert required_row_keys <= set(row.keys())
        assert set(row.keys()) <= allowed_row_keys
        assert isinstance(row["value"], (int, float))
        assert isinstance(row["limit"], (int, float))

    # --reference works against both spv-check summary.json and Shapes summary.json.
    diff_self = compare_with_reference(rec1, out1 / "summary.json")
    assert diff_self["metrics"]["n_gal"]["delta"] == 0.0
    assert abs(diff_self["metrics"]["n_eff"]["delta"]) < 1e-12

    shapes_ref = tmp_path / "shapes_summary.json"
    shapes_ref.write_text(
        json.dumps(
            {
                "label": "shapes_ref",
                "subsets": {
                    "all": {
                        "survey_stats": {
                            "three_by_two_all": {
                                "count": 1600,
                                "area_deg2": 36.0,
                                "n_eff": 10.0,
                                "sigma_e": 0.25,
                            }
                        },
                        "calibration": {
                            "three_by_two": {
                                "all": {
                                    "R": [[0.95, 0.0], [0.0, 0.96]],
                                    "c_g": [-0.001, 0.0005],
                                }
                            }
                        },
                        "leakage": {"r": {"3x2pt_all": {"alpha": 0.005}}},
                    }
                },
            }
        )
    )
    out2 = tmp_path / "run2"
    cfg2 = ValidationConfig(
        catalog=str(cat_p),
        out_dir=out2,
        reference=str(shapes_ref),
        only=("catalog_summary", "psf_object"),
        no_figure=True,
    )
    rec2 = run_validation(cfg2, print_summary=False)
    assert "reference_diff" in rec2
    assert rec2["reference_diff"]["reference_label"] == "shapes_ref"
    assert "Comparison vs reference (shapes_ref):" in (out2 / "summary.txt").read_text()


def test_tiles_and_page_roundtrip(tmp_path):
    raw_dir = tmp_path / "raw_run"
    raw_dir.mkdir()
    sel_p = tmp_path / "sel.yaml"
    _make_synthetic_metacal_hdf5(
        raw_dir / "final_cat-160.252.hdf5", sel_p, n=300, seed=11
    )
    _make_synthetic_metacal_hdf5(
        raw_dir / "final_cat-161.252.hdf5", sel_p, n=300, seed=22
    )

    cache_dir = tmp_path / "cache"
    st1 = run_tiles(
        raw_dir, cache_dir, selection_config=str(sel_p), r_limit=24.5, threads=1
    )
    assert st1["n_tiles"] == 2 and st1["n_extracted"] == 1 and st1["n_cached"] == 0
    # Second run hits cache without re-extracting.
    st2 = run_tiles(
        raw_dir, cache_dir, selection_config=str(sel_p), r_limit=24.5, threads=1
    )
    assert st2["n_cached"] == 1 and st2["n_extracted"] == 0

    out_page = tmp_path / "page_out"
    rc = main(
        [
            "page",
            str(cache_dir),
            "-o",
            str(out_page),
            "--selection-config",
            str(sel_p),
            "--only",
            "catalog_summary,psf_object,systematic_splits",
            "--no-figure",
            "--no-mcal-2pt",
        ]
    )
    assert rc == 0
    rec = json.loads((out_page / "summary.json").read_text())
    assert rec["blinding"]["is_blinded"] is True
    assert rec["catalog"]["n_gal"] == 600
    assert rec["tests"]["catalog_summary"]["metrics"]["calibration"]["n_tiles"] == 2
    assert "size_round" in rec["tests"]["catalog_summary"]["metrics"]["slices"]
    valid_sz = [
        r
        for r in rec["tests"]["catalog_summary"]["metrics"]["slices"]["size_catalog"]
        if r.get("valid")
    ]
    assert valid_sz and all(
        "R1" in r and np.isclose(r["R1"], 0.85, atol=1e-6) for r in valid_sz
    )

    # A second selection config coexists inside the same cache_dir under its own key.
    sel_p2 = tmp_path / "sel2.yaml"
    sel_raw = yaml.safe_load(sel_p.read_text())
    sel_raw["metacal"]["gal_snr_min"] = 18.0
    sel_p2.write_text(yaml.safe_dump(sel_raw))
    st3 = run_tiles(
        raw_dir, cache_dir, selection_config=str(sel_p2), r_limit=24.5, threads=1
    )
    assert st3["selection_fingerprint"] != st1["selection_fingerprint"]
    out_page2 = tmp_path / "page_out2"
    rc2 = main(
        [
            "page",
            str(cache_dir),
            "-o",
            str(out_page2),
            "--selection-config",
            str(sel_p2),
            "--only",
            "catalog_summary",
            "--no-figure",
            "--no-mcal-2pt",
        ]
    )
    assert rc2 == 0
    rec2 = json.loads((out_page2 / "summary.json").read_text())
    assert rec2["selection_key"] == st3["selection_fingerprint"]
    assert rec2["catalog"]["n_gal"] < rec["catalog"]["n_gal"]


def test_bmodes_harmonic_catalog_analytic_inka_covariance(tmp_path):
    """Catalog-mode bmodes_harmonic uses analytic NaMaster catalog iNKA cov_bb/cov_eb."""
    cat_path = _make_synthetic_npz(tmp_path / "blind_cat.npz", n=2500, seed=41)
    out_dir = tmp_path / "out_inka"
    cfg = ValidationConfig(
        catalog=str(cat_path),
        out_dir=out_dir,
        only=("bmodes_harmonic",),
        cl_mode="catalog",
        lmax=64,
        no_figure=True,
    )
    rec = run_validation(cfg, print_summary=False)
    assert rec["blinding"]["is_blinded"] is True
    bh = rec["tests"]["bmodes_harmonic"]["metrics"]
    assert bh["cov_method"] == "analytic_inka_catalog"
    assert bh["cov_skies"] is None
    assert bh["nrot"] == 0
    assert "cl_ee" not in bh
    cov_bb = np.asarray(bh["cov_bb"], float)
    cov_eb = np.asarray(bh["cov_eb"], float)
    n_b = len(bh["ell"])
    assert cov_bb.shape == (n_b, n_b)
    assert cov_eb.shape == (n_b, n_b)
    assert np.all(np.diag(cov_bb) > 0)
    assert np.all(np.diag(cov_eb) > 0)
    assert np.allclose(cov_bb, cov_bb.T, rtol=1e-10)
    assert np.allclose(cov_eb, cov_eb.T, rtol=1e-10)
    assert_blind_safe_payload(rec, path="summary.json")
