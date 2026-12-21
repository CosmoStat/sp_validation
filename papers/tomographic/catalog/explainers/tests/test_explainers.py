"""Verification tests for the UNIONS interactive visual science explainers."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

EXPLAINERS_DIR = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = EXPLAINERS_DIR / "build_explainers.py"
DATA_DIR = EXPLAINERS_DIR / "data"
SLUGS = ["chromatic_megacam", "jax_pixel_psf", "star_split_bmodes", "pixels_to_3x2pt"]


def test_verified_data_jsons_exist_and_blinded() -> None:
    total_bytes = 0
    for slug in SLUGS:
        path = DATA_DIR / f"{slug}.json"
        assert path.exists(), f"Missing verified data JSON: {path}"
        total_bytes += path.stat().st_size
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["provenance"]["slug"] == slug
        assert data["provenance"]["blinded"] is True
        raw_text = path.read_text(encoding="utf-8")
        assert "unions.blind.json" not in raw_text
    # Keep repository footprint compact (< 512 KiB across all four summaries)
    assert total_bytes < 512 * 1024


def test_deterministic_self_contained_build(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    for out in (out1, out2):
        res = subprocess.run(
            [sys.executable, str(BUILD_SCRIPT), "--out-dir", str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0

    expected_files = [f"{s}.html" for s in SLUGS] + ["index.html"]
    for fname in expected_files:
        p1 = out1 / fname
        p2 = out2 / fname
        assert p1.exists(), f"Missing built HTML: {fname}"
        html1 = p1.read_text(encoding="utf-8")
        html2 = p2.read_text(encoding="utf-8")
        # Byte-for-byte deterministic build
        assert html1 == html2, f"Non-deterministic output in {fname}"
        # Noindex robots header required for unlisted UNIONS GitHub Pages
        assert '<meta name="robots" content="noindex, nofollow">' in html1
        # Zero external CDN fetches (self-contained offline HTML)
        assert not re.search(r'<script[^>]+src=["\']https?://', html1)
        assert not re.search(r'<link[^>]+href=["\']https?://', html1)
        assert not re.search(r'<img[^>]+src=["\']https?://', html1)
        # Embedded data and init hook present
        assert "window.__DATA__ =" in html1
        assert "window.__INIT_EXPLAINER__" in html1
        # Each page stays comfortably compact (< 300 KiB)
        assert p1.stat().st_size < 300 * 1024


def test_single_target_and_emit_data_cli(tmp_path: Path) -> None:
    data_out = tmp_path / "chromatic.json"
    html_out = tmp_path / "chromatic.html"
    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--emit-data",
            "chromatic_megacam",
            "--data-dir",
            str(DATA_DIR),
            "--out",
            str(data_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--only",
            "chromatic_megacam",
            "--data-file",
            str(data_out),
            "--out",
            str(html_out),
        ],
        check=True,
    )
    assert data_out.exists() and html_out.exists()
    assert "Blue Stars, Red Stars, and the MegaCam Telescope" in html_out.read_text(encoding="utf-8")


def test_key_verified_metrics_preserved() -> None:
    c = json.loads((DATA_DIR / "chromatic_megacam.json").read_text(encoding="utf-8"))
    assert c["fp_fits"]["dg1"]["chi2_dof_const"] == 2.62
    assert c["fp_fits"]["dg1"]["chi2_dof_lin"] == 1.03
    assert c["fp_fits"]["dT"]["chi2_dof_const"] == 4.10
    assert c["fp_fits"]["dT"]["chi2_dof_lin"] == 1.18

    j = json.loads((DATA_DIR / "jax_pixel_psf.json").read_text(encoding="utf-8"))
    assert j["speed_profile"]["h100_prod_median_s"] == 0.87
    assert j["strata_716"]["lt060"]["diff_vs_rc2"]["var_e"][0] == -1.225
    assert "fp_p113_scorecard" not in j
    assert j["stack5_validation"]["n_tiles"] == 423
    assert j["stack5_validation"]["mz_gate"]["delta_m_matched_1e3"] == [2.7, 0.4]

    s = json.loads((DATA_DIR / "star_split_bmodes.json").read_text(encoding="utf-8"))
    assert s["fourth_moment_lockstep"]["overall_m4_r2_gain_pct"] == 44.1
    assert s["calibration_and_cost"]["variance_penalty_pct"] == 0.0843

    p = json.loads((DATA_DIR / "pixels_to_3x2pt.json").read_text(encoding="utf-8"))
    assert p["chains_3x2pt"]["sbc_n_params"] == 34
    assert p["chains_3x2pt"]["sbc_max_abs_zdiff"] == 1.79
    assert p["score_shear"]["bins1_4_gain"] == 1.36


def test_no_withdrawn_claims_in_built_explainers(tmp_path: Path) -> None:
    out_dir = tmp_path / "audit"
    subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--out-dir", str(out_dir)],
        check=True,
    )
    forbidden = [
        "2.88M",
        "5.6× smaller",
        "+0.49%",
        "−93.2%",
        "−98.7%",
        "93–99%",
        "93% Cancellation",
        "fixnoise",
        "removes the 10.7",
    ]
    for path in sorted(out_dir.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        for phrase in forbidden:
            assert phrase not in text, f"Withdrawn claim {phrase!r} found in {path.name}"
