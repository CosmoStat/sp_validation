"""Single-pass orchestrator for ``spv-check``."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import blinding
from .checks import (
    CHECK_REGISTRY,
    SharedState,
    TestResult,
    peak_rss_mb,
    save_concealed_sacc,
)
from .config import ValidationConfig
from .io_loader import current_spv_sha, load_catalog, load_positions, load_stars
from .reporting import (
    atomic_write_json,
    build_bmodes_compare_json,
    build_null_tests_json,
    compare_with_reference,
    format_summary_text,
    make_overview_figure,
    overall_status,
)

FORBIDDEN_BLIND_KEYS = frozenset(
    {
        "xip",
        "xim",
        "xip_int",
        "xim_int",
        "xip_E",
        "xim_E",
        "xip_amb",
        "xim_amb",
        "En",
        "cov_En",
        "chi2_E",
        "cl_ee",
    }
)


def assert_blind_safe_payload(payload: Any, path: str = "$") -> None:
    """Recursively verify that no forbidden unblinded E-mode key appears in ``payload``."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k in FORBIDDEN_BLIND_KEYS:
                raise blinding.BlindingError(
                    f"Blinding invariant violated: forbidden key {k!r} at {path}.{k}"
                )
            assert_blind_safe_payload(v, f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, item in enumerate(payload):
            if isinstance(item, (dict, list, tuple)):
                assert_blind_safe_payload(item, f"{path}[{i}]")


def _stage_signature(cat, cfg: ValidationConfig) -> dict[str, Any]:
    """Content/selection-keyed stage cache signature (never keyed by git SHA)."""
    return dict(
        selection_key=cat.selection_key,
        source_path=cat.source_path,
        n_gal=cat.n_gal,
        is_blinded=cat.is_blinded,
        stars=cfg.stars or cat.resolved_stars_path,
        npatch=cfg.npatch,
        theta_min=cfg.theta_min,
        theta_max=cfg.theta_max,
        nbins=cfg.nbins,
        lmax=cfg.lmax,
        nrot=cfg.nrot,
    )


def _try_load_cached_stage(
    stage_path: Path, expected_sig: dict[str, Any]
) -> TestResult | None:
    if not stage_path.is_file():
        return None
    try:
        raw = json.loads(stage_path.read_text())
        if raw.get("_signature") != expected_sig:
            return None
        return TestResult(
            raw["name"],
            raw["status"],
            raw["summary"],
            raw.get("metrics", {}),
            float(raw.get("runtime_s", 0.0)),
            float(raw.get("peak_rss_mb", 0.0)),
            list(raw.get("warnings", [])),
        )
    except Exception:
        return None


def run_validation(
    cfg: ValidationConfig, *, print_summary: bool = True
) -> dict[str, Any]:
    """Execute all enabled validation checks in one pass and write all outputs."""
    t_total = time.perf_counter()
    stages_dir = cfg.out_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    spv_sha, cat, enabled, shared = (
        current_spv_sha(),
        load_catalog(cfg),
        cfg.enabled_tests(),
        SharedState(),
    )
    stars_path = cfg.stars or cat.resolved_stars_path
    if stars_path and bool(set(enabled) & {"psf_scale", "tangential_nulls"}):
        shared.stars = load_stars(stars_path, region=cfg.region)
    if cfg.randoms and "tangential_nulls" in enabled:
        shared.randoms = load_positions(cfg.randoms, region=cfg.region)

    sig, results = _stage_signature(cat, cfg), []
    for name in enabled:
        stage_path = stages_dir / f"{name}.json"
        res = _try_load_cached_stage(stage_path, sig) if cfg.skip_existing else None
        if res is None:
            res = CHECK_REGISTRY[name](cat, cfg, shared)
            if cat.is_blinded:
                assert_blind_safe_payload(res.to_dict(), path=f"$.tests.{name}")
            atomic_write_json(stage_path, {**res.to_dict(), "_signature": sig})
        results.append(res)

    sacc_written = save_concealed_sacc(cat, cfg, shared)
    record: dict[str, Any] = dict(
        schema_version=1,
        spv_sha=spv_sha,
        selection_key=cat.selection_key,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        label=cfg.resolved_label(),
        preset=cfg.preset,
        enabled_tests=list(enabled),
        overall_status=overall_status(results),
        total_runtime_s=round(time.perf_counter() - t_total, 3),
        peak_rss_mb=round(peak_rss_mb(), 1),
        blinding=dict(
            is_blinded=cat.is_blinded,
            declared_blind=cat.declared_blind,
            unblinded_published_flag=cfg.unblinded_published,
            is_mock_flag=cfg.is_mock,
        ),
        catalog=dict(
            source_path=cat.source_path,
            source_format=cat.source_format,
            selection_key=cat.selection_key,
            n_gal=cat.n_gal,
            n_raw=cat.n_raw,
            n_nonfinite_dropped=cat.n_nonfinite_dropped,
            weight_column=cat.weight_column,
            has_tomography=cat.has_tomography(),
            bins=cat.bin_values(),
            columns_loaded=cat.columns_loaded,
            load_seconds=round(cat.load_seconds, 3),
            stars_path=stars_path,
            n_stars=shared.stars.n_stars if shared.stars is not None else 0,
        ),
        sacc_path=sacc_written,
        tests={r.name: r.to_dict() for r in results},
    )
    if cfg.reference:
        record["reference_diff"] = compare_with_reference(record, cfg.reference)
    if cat.is_blinded:
        assert_blind_safe_payload(record)

    sj_p, st_p, nt_p = (
        cfg.out_dir / "summary.json",
        cfg.out_dir / "summary.txt",
        cfg.out_dir / "null_tests.json",
    )
    summary_txt = format_summary_text(record)
    st_p.write_text(summary_txt)

    null_tests = build_null_tests_json(record, cfg)
    if cat.is_blinded:
        assert_blind_safe_payload(null_tests, path="null_tests")
    atomic_write_json(nt_p, null_tests)

    bmodes_cmp = build_bmodes_compare_json(record)
    bmodes_cmp_p = None
    if bmodes_cmp is not None:
        if cat.is_blinded:
            assert_blind_safe_payload(bmodes_cmp, path="bmodes_compare")
        bmodes_cmp_p = cfg.out_dir / "bmodes_compare.json"
        atomic_write_json(bmodes_cmp_p, bmodes_cmp)

    overview_p = (
        None
        if cfg.no_figure
        else make_overview_figure(record, cfg.out_dir / "overview.png")
    )
    record["outputs"] = dict(
        summary_json=str(sj_p),
        summary_txt=str(st_p),
        null_tests_json=str(nt_p),
        bmodes_compare_json=str(bmodes_cmp_p) if bmodes_cmp_p else None,
        overview_png=str(overview_p) if overview_p else None,
        sacc=sacc_written,
    )
    atomic_write_json(sj_p, record)
    if print_summary:
        print(summary_txt, end="", flush=True)
    return record
