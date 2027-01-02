"""Outputs for ``spv-check``: scorecard text, JSON, reference diff, UNIONS
``page/null_tests.json``, ``compare_b_modes.py`` JSON, and ``overview.png``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .checks import TestResult
from .config import ValidationConfig


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    return sanitize_json(obj.tolist()) if isinstance(obj, np.ndarray) else obj


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def overall_status(results: list[TestResult]) -> str:
    st = {r.status for r in results}
    return "fail" if "fail" in st else ("warn" if "warn" in st else "pass")


def _headline_metrics(data: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    if "tests" in data:
        cs = data["tests"].get("catalog_summary", {}).get("metrics") or {}
        out.update(
            {
                k: float(cs[k])
                for k in (
                    "n_gal",
                    "area_deg2",
                    "n_eff",
                    "sigma_e",
                    "mean_e1",
                    "mean_e2",
                )
                if cs.get(k) is not None
            }
        )
        out.update(
            {
                k: float(cs["calibration"][k])
                for k in ("R11", "R22")
                if (cs.get("calibration") or {}).get(k) is not None
            }
        )
        if cg := (cs.get("calibration") or {}).get("c_g"):
            out["c_g1"], out["c_g2"] = float(cg[0]), float(cg[1])
        if (
            a := (
                (data["tests"].get("psf_object", {}).get("metrics") or {}).get(
                    "one_point"
                )
                or {}
            ).get("alpha")
        ) is not None:
            out["alpha_psf_r"] = float(a)
        if (
            d8 := (
                (
                    (data["tests"].get("preferred_axis", {}).get("metrics") or {}).get(
                        "all"
                    )
                    or {}
                ).get("bands")
                or {}
            )
            .get("8_20", {})
            .get("D_1e6")
        ) is not None:
            out["chip_axis_D_8_20_1e6"] = float(d8)
    elif "subsets" in data:
        sub = data["subsets"].get("all") or next(iter(data["subsets"].values()))
        sv = sub.get("survey_stats") or {}
        s3 = (
            sv.get("three_by_two_all")
            or (sv.get("three_by_two") or {}).get("all")
            or {}
        )
        if s3.get("count") is not None:
            out["n_gal"] = float(s3["count"])
        out.update(
            {
                k: float(s3[k])
                for k in ("area_deg2", "n_eff", "sigma_e")
                if s3.get(k) is not None
            }
        )
        cal3 = (sub.get("calibration") or {}).get("three_by_two", {}).get("all") or {}
        if rmat := cal3.get("R"):
            out["R11"], out["R22"] = float(rmat[0][0]), float(rmat[1][1])
        if cg := cal3.get("c_g"):
            out["c_g1"], out["c_g2"] = float(cg[0]), float(cg[1])
        lk = sub.get("leakage") or {}
        a = ((lk.get("r") or {}).get("3x2pt_all") or {}).get("alpha")
        if a is None:
            a = (
                (sub.get("psf_leakage") or {}).get("three_by_two", {}).get("r") or {}
            ).get("alpha")
        if a is not None:
            out["alpha_psf_r"] = float(a)
        pa = (sub.get("chip_axes") or {}).get("preferred_axis_3x2pt") or {}
        if pa.get("edges") and pa.get("pairs"):
            ed = np.asarray(pa["edges"], float)
            w_p, d_p = (
                np.asarray(pa["pairs"][0]["weight"], float),
                np.asarray(pa["pairs"][0]["D"], float),
            )
            sel = (
                (ed[:-1] >= 8.0 - 1e-6)
                & (ed[1:] <= 20.0 + 1e-6)
                & np.isfinite(d_p)
                & (w_p > 0)
            )
            if np.any(sel) and float(w_p[sel].sum()) > 0:
                out["chip_axis_D_8_20_1e6"] = float(
                    1e6 * (w_p[sel] @ d_p[sel]) / float(w_p[sel].sum())
                )
        elif (
            d8 := (
                (sub.get("preferred_axis") or {})
                .get("3x2pt_all", {})
                .get("bands", {})
                .get("8_20")
                or {}
            ).get("D_1e6")
        ) is not None:
            out["chip_axis_D_8_20_1e6"] = float(d8)
    return out


def compare_with_reference(
    record: dict[str, Any], ref_path: str | Path
) -> dict[str, Any]:
    p = Path(ref_path)
    ref_raw = json.loads(p.read_text())
    cur, ref = _headline_metrics(record), _headline_metrics(ref_raw)
    return dict(
        reference_path=str(p),
        reference_label=ref_raw.get("label", p.parent.name),
        metrics={
            k: dict(
                current=cur[k],
                reference=ref[k],
                delta=cur[k] - ref[k],
                rel_diff=(cur[k] - ref[k]) / ref[k] if abs(ref[k]) > 1e-15 else None,
            )
            for k in sorted(set(cur) & set(ref))
        },
    )


def format_summary_text(record: dict[str, Any]) -> str:
    cat, bl, sep, thin = record["catalog"], record["blinding"], "=" * 78, "-" * 78
    btag = (
        f"BLINDED (strict; declared={bl['declared_blind']})"
        if bl["is_blinded"]
        else "UNBLINDED (published/mock)"
    )
    lines = [
        sep,
        f"UNIONS CATALOG VALIDATION SCORECARD: {record['label']} (sp_validation {record['spv_sha']})",
        sep,
        f"Input:    {cat['source_path']} [{cat['source_format']}]  key={cat.get('selection_key') or 'n/a'}",
        f"Blinding: {btag}",
        f"Catalog:  N={cat['n_gal']:,}  load={cat['load_seconds']:.2f}s  total={record['total_runtime_s']:.2f}s  peak_RSS={record['peak_rss_mb']:.0f} MiB",
        f"Overall:  {record['overall_status'].upper()}",
        thin,
        f"{'Test':<20s} {'Status':<8s} {'Time':>7s} {'RSS':>8s}  Summary",
        thin,
        *(
            f"{n:<20s} {('[' + t['status'].upper() + ']'):<8s} {t['runtime_s']:6.1f}s {t['peak_rss_mb']:6.0f}MB  {t['summary']}"
            for n, t in record["tests"].items()
        ),
        thin,
    ]
    cs = record["tests"].get("catalog_summary", {}).get("metrics") or {}
    if cal := cs.get("calibration"):
        rt = (
            f"R11={cal['R11']:.4f} R22={cal['R22']:.4f}"
            if ("R11" in cal and "R22" in cal)
            else (
                f"R_g11={cal['R_g'][0][0]:.4f} R_g22={cal['R_g'][1][1]:.4f}"
                if "R_g" in cal
                else ""
            )
        )
        if rt:
            lines.append(
                f"  Calibration: {rt}  cells={cal.get('n_response_cells', 'n/a')}  tiles={cal.get('n_tiles', 'n/a')}"
            )
        if mr := cal.get("moments_released"):
            lines.append(
                f"  Released (all mag): N={mr['count']:,}  n_eff={mr['n_eff']:.2f}  sigma_e={mr['sigma_e']:.4f}"
            )
    if tomo := cs.get("tomography"):
        lines.extend(
            [
                "  Tomographic bins:",
                *(
                    f"    {bn:<6s}: N={bd['n_gal']:10,d}  n_eff={bd['n_eff']:5.2f}  sigma_e={bd['sigma_e']:.4f}  <e1>={1e4 * bd['mean_e1']:+5.2f}+/-{1e4 * (bd['sigma_e1'] or 0):4.2f}  <e2>={1e4 * bd['mean_e2']:+5.2f}+/-{1e4 * (bd['sigma_e2'] or 0):4.2f} [1e-4]"
                    for bn, bd in tomo.items()
                ),
            ]
        )
    if wtb := cs.get("within_tile_B"):
        lines.append(
            f"  Within-tile slope B on T_PSF/T ({wtb.get('size_definition', '')}) [1e-4]: B_g1={wtb['B_g1_1e4']:+.2f}+/-{wtb['sigma_B_g1_1e4'] or 0:.2f}  B_g2={wtb['B_g2_1e4']:+.2f}+/-{wtb['sigma_B_g2_1e4'] or 0:.2f}"
        )
    if bands := (record["tests"].get("psf_object", {}).get("metrics") or {}).get(
        "bands"
    ):
        if parts := [
            f"{b}: alpha={d['alpha']:+.4f}+/-{d['sigma_alpha'] or 0:.4f}"
            for b, d in bands.items()
            if d.get("alpha") is not None
        ]:
            lines.append("  Object-wise PSF alpha: " + " | ".join(parts))
    if peb := (record["tests"].get("bmodes_config", {}).get("metrics") or {}).get(
        "pure_eb"
    ):
        lines.extend(
            f"  Pure-EB {tag:<8s}: xi+B PTE={blk['xip_B']['pte']:.3f}  xi-B PTE={blk['xim_B']['pte']:.3f}  comb PTE={blk['combined']['pte']:.3f}"
            for tag, blk in (("full", peb["full_range"]), ("fiducial", peb["fiducial"]))
        )
    if ref := record.get("reference_diff"):
        lines.append(f"  Comparison vs reference ({ref['reference_label']}):")
        for k, d in ref["metrics"].items():
            pct = (
                f" ({100.0 * d['rel_diff']:+.3f}%)"
                if d.get("rel_diff") is not None
                else ""
            )
            lines.append(
                f"    {k:<22s}: cur={d['current']:.6g}  ref={d['reference']:.6g}  delta={d['delta']:+.4g}{pct}"
            )
    if warns := [
        (n, w) for n, t in record["tests"].items() for w in t.get("warnings", [])
    ]:
        lines.extend(["\nWarnings / Flags:", *(f"  [{n}] {w}" for n, w in warns)])
    return "\n".join([*lines, sep]) + "\n"


def build_null_tests_json(
    record: dict[str, Any], cfg: ValidationConfig
) -> dict[str, Any]:
    """Build a UNIONS ``page/null_tests.json``-compatible payload."""
    from scipy import stats

    rows, src = [], str(cfg.out_dir / "summary.json")
    cs = record["tests"].get("catalog_summary", {}).get("metrics") or {}
    nt = (cs.get("outliers") or {}).get("tiles", {}).get("n_tiles")
    sub = f"{nt:,} tiles" if nt else f"{record['catalog']['n_gal']:,} gal"

    def _row(group, label, value, error, limit, unit, *, tiles=None, undecided=False):
        r: dict[str, Any] = {
            "group": group,
            "label": label,
            "value": value,
            "error": error,
            "limit": limit,
            "unit": unit,
            "from": src,
        }
        if tiles is not None:
            r["tiles"] = tiles
        if undecided:
            r["undecided"] = True
        return r

    psf_rows: list[dict[str, Any]] = []
    ps = record["tests"].get("psf_scale", {}).get("metrics") or {}
    sr = ps.get("star_residuals") or {}
    if sr.get("mean_dT_over_T_pct") is not None:
        psf_rows.append(
            _row(
                "PSF",
                "size",
                sr["mean_dT_over_T_pct"],
                sr.get("sigma_dT_over_T_pct") or 0.0,
                0.25,
                "% of area",
            )
        )
    if ps.get("xisys_over_xip_83_250_pct") is not None:
        psf_rows.append(
            _row(
                "PSF",
                "share of \u03be\u208a at 83\u2013250\u2032",
                ps["xisys_over_xip_83_250_pct"],
                ps.get("sigma_xisys_over_xip_83_250_pct") or 0.0,
                10.0,
                "% of xi+",
            )
        )
    if ps.get("rho1_1_5") is not None:
        psf_rows.append(
            _row(
                "PSF",
                "shape errors at 1\u20135\u2032",
                1e6 * ps["rho1_1_5"],
                0.0,
                3.0,
                "1e-6",
            )
        )
    for b, lab in (
        ("r", "leakage from r"),
        ("g", "leakage from Subaru g"),
        ("z", "leakage from Subaru z"),
    ):
        if (
            bd := (
                (record["tests"].get("psf_object", {}).get("metrics") or {}).get(
                    "bands"
                )
                or {}
            ).get(b)
        ) and bd.get("alpha") is not None:
            err = bd.get("sigma_alpha") or 0.0
            psf_rows.append(
                _row(
                    "PSF", lab, bd["alpha"], err, 0.015, "alpha", undecided=err > 0.015
                )
            )
    if psf_rows:
        psf_rows[0]["tiles"] = sub
        rows.extend(psf_rows)

    if cs.get("mean_e1") is not None:
        cg = (cs.get("calibration") or {}).get("c_g")
        use_cg = (
            bool(cg)
            and abs(float(cs["mean_e1"])) < 1e-8
            and abs(float(cs["mean_e2"])) < 1e-8
        )
        g1_v = float(cg[0]) if use_cg else float(cs["mean_e1"])
        g2_v = float(cg[1]) if use_cg else float(cs["mean_e2"])
        rows.append(
            _row(
                "Shear",
                "mean g\u2081",
                1e4 * g1_v,
                1e4 * (cs.get("sigma_e1") or 0.0),
                5.0,
                "1e-4",
                tiles=sub,
            )
        )
        rows.append(
            _row(
                "Shear",
                "mean g\u2082",
                1e4 * g2_v,
                1e4 * (cs.get("sigma_e2") or 0.0),
                5.0,
                "1e-4",
            )
        )
    if (
        b8 := (
            (record["tests"].get("preferred_axis", {}).get("metrics") or {}).get("all")
            or {}
        )
        .get("bands", {})
        .get("8_20")
    ):
        rows.append(
            _row(
                "Shear",
                "chip-axis D at 8\u201320\u2032",
                b8["D_1e6"],
                b8.get("sigma_D_1e6") or 0.0,
                3.0,
                "1e-6",
            )
        )

    b_rows: list[dict[str, Any]] = []
    if cos := (record["tests"].get("bmodes_config", {}).get("metrics") or {}).get(
        "cosebis"
    ):
        fk = "1_250" if "1_250" in cos else next(iter(cos))
        if (c6 := cos[fk]["modes"].get(f"n{cfg.nmodes}")) and c6.get(
            "chi2"
        ) is not None:
            rng_lbl = fk.replace("_", "\u2013")
            b_rows.append(
                _row(
                    "B-modes",
                    f"COSEBIs at {rng_lbl}\u2032",
                    c6["chi2"],
                    0.0,
                    float(stats.chi2.isf(0.01, c6["dof"])),
                    "chi2 (1% limit)",
                )
            )
    if (
        bf := (record["tests"].get("bmodes_harmonic", {}).get("metrics") or {}).get(
            "bb_full"
        )
    ) and bf.get("chi2") is not None:
        b_rows.append(
            _row(
                "B-modes",
                "harmonic C_l^BB",
                bf["chi2"],
                0.0,
                float(stats.chi2.isf(0.01, bf["dof"])),
                "chi2 (1% limit)",
            )
        )
    if b_rows:
        b_rows[0]["tiles"] = sub
        rows.extend(b_rows)
    return dict(
        what=f"Null tests of {record['label']} produced by spv-check (sp_validation {record['spv_sha']}).",
        rows=rows,
    )


def build_bmodes_compare_json(record: dict[str, Any]) -> dict[str, Any] | None:
    bc, bh = (
        record["tests"].get(k, {}).get("metrics") or {}
        for k in ("bmodes_config", "bmodes_harmonic")
    )
    if not bc and not bh:
        return None
    entry: dict[str, Any] = {"skies": bh.get("cov_skies")}
    if bh:
        entry.update(
            ell=bh["ell"],
            ell_edges=bh["ell_edges"],
            bb=dict(
                value=bh["cl_bb"],
                skies_mean=bh["rotation_mean_bb"],
                error=bh["sigma_bb"],
                cov=bh["cov_bb"],
                skies=bh.get("cov_skies"),
            ),
            eb=dict(
                value=bh["cl_eb"],
                skies_mean=bh["rotation_mean_eb"],
                error=bh["sigma_eb"],
                cov=bh["cov_eb"],
                skies=bh.get("cov_skies"),
            ),
        )
    if peb := bc.get("pure_eb"):
        npatch = bc.get("npatch")
        entry.update(
            theta=peb["theta"],
            xip_B=dict(
                value=peb["xip_B"],
                skies_mean=[0.0] * len(peb["xip_B"]),
                error=peb["sigma_xip_B"],
                cov=peb["cov_xip_B"],
                skies=npatch,
            ),
            xim_B=dict(
                value=peb["xim_B"],
                skies_mean=[0.0] * len(peb["xim_B"]),
                error=peb["sigma_xim_B"],
                cov=peb["cov_xim_B"],
                skies=npatch,
            ),
        )
        if cos := {
            k: dict(
                value=bc["cosebis"][k]["Bn"],
                skies_mean=[0.0] * len(bc["cosebis"][k]["Bn"]),
                error=bc["cosebis"][k]["sigma_Bn"],
                cov=bc["cosebis"][k]["cov_Bn"],
                skies=npatch,
            )
            for k in ("1_250", "1_12", "12_83", "83_250")
            if k in (bc.get("cosebis") or {})
        }:
            entry["cosebis"] = cos
    return entry


def make_overview_figure(record: dict[str, Any], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), constrained_layout=True)
    cat, bl = record["catalog"], record["blinding"]
    colors = {
        "pass": "#1b7f5a",
        "warn": "#c97a16",
        "fail": "#c0392b",
        "skip": "#7f8c8d",
    }

    def _empty(ax, title, msg):
        ax.text(0.5, 0.5, msg, ha="center", va="center", color="0.5")
        ax.set_title(title)

    ax = axes[0, 0]
    ax.axis("off")
    cs = record["tests"].get("catalog_summary", {}).get("metrics") or {}
    hdr = [
        f"Label: {record['label']}",
        f"Overall: {record['overall_status'].upper()} | {'BLINDED' if bl['is_blinded'] else 'UNBLINDED'}",
        f"N = {cat['n_gal']:,}"
        + (f" | Area = {cs.get('area_deg2', float('nan')):.1f} deg²" if cs else ""),
    ]
    if cs:
        hdr.append(
            f"n_eff = {cs.get('n_eff', float('nan')):.2f}/arcmin² | sigma_e = {cs.get('sigma_e', float('nan')):.4f}"
        )
        if cs.get("mean_e1") is not None:
            hdr.append(
                f"<e1>={1e4 * cs['mean_e1']:+.2f}±{1e4 * (cs.get('sigma_e1') or 0):.2f}  <e2>={1e4 * cs['mean_e2']:+.2f}±{1e4 * (cs.get('sigma_e2') or 0):.2f} [1e-4]"
            )
    ax.text(
        0.02,
        0.96,
        "\n".join(hdr),
        transform=ax.transAxes,
        va="top",
        fontsize=9.2,
        family="monospace",
        fontweight="bold",
    )
    for idx, (name, t) in enumerate(record["tests"].items()):
        y = 0.60 - 0.068 * idx
        ax.text(
            0.02,
            y,
            f"[{t['status'].upper():4s}]",
            transform=ax.transAxes,
            color=colors.get(t["status"], "#333"),
            fontsize=8.5,
            family="monospace",
            fontweight="bold",
            va="top",
        )
        ax.text(
            0.22,
            y,
            f"{name:<18s} ({t['runtime_s']:.1f}s)",
            transform=ax.transAxes,
            fontsize=8.5,
            family="monospace",
            va="top",
        )
    ax.set_title("Validation Scorecard", fontsize=11, fontweight="bold")

    ax, ps, po = (
        axes[0, 1],
        record["tests"].get("psf_scale", {}).get("metrics") or {},
        record["tests"].get("psf_object", {}).get("metrics") or {},
    )
    if ps.get("theta"):
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axhspan(-10, 10, color="#1b7f5a", alpha=0.08)
        ax.errorbar(
            ps["theta"],
            np.asarray(ps["xi_sys_over_xi_plus"], float) * 100,
            yerr=np.asarray(ps["sigma_xi_sys_over_xi_plus"], float) * 100,
            fmt="o-",
            ms=4,
            color="#2a78d6",
        )
        ax.set(
            xscale="log",
            xlabel=r"$\theta$ [arcmin]",
            ylabel=r"$\xi_{\mathrm{sys}}^+ / \xi_+^{\mathrm{th}}$ [%]",
            title="PSF Systematics",
        )
    elif po.get("bands"):
        bns = list(po["bands"])
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axhspan(-0.015, 0.015, color="#1b7f5a", alpha=0.08)
        ax.errorbar(
            np.arange(len(bns)),
            [po["bands"][b]["alpha"] for b in bns],
            yerr=[po["bands"][b].get("sigma_alpha") or 0 for b in bns],
            fmt="o",
            ms=6,
            color="#2a78d6",
        )
        ax.set(
            xticks=np.arange(len(bns)),
            xticklabels=[f"PSF {b}" for b in bns],
            ylabel=r"$\alpha$",
            title="Object-wise PSF Leakage",
        )
    else:
        _empty(ax, "PSF Systematics", "PSF checks skipped")

    for ax, data, keys, labels, xlab, ylab, title in (
        (
            axes[0, 2],
            (record["tests"].get("bmodes_config", {}).get("metrics") or {}).get(
                "pure_eb"
            )
            or {},
            ("theta", "xip_B", "sigma_xip_B", "xim_B", "sigma_xim_B"),
            (r"$\xi_+^B/\sigma$", r"$\xi_-^B/\sigma$"),
            r"$\theta$ [arcmin]",
            r"Pure B / $\sigma$",
            "Config-Space B-Modes",
        ),
        (
            axes[1, 0],
            record["tests"].get("bmodes_harmonic", {}).get("metrics") or {},
            ("ell", "cl_bb", "sigma_bb", "cl_eb", "sigma_eb"),
            (r"$C_\ell^{BB}/\sigma$", r"$C_\ell^{EB}/\sigma$"),
            r"$\ell$",
            r"$C_\ell / \sigma$",
            "Harmonic B-Modes",
        ),
    ):
        if data.get(keys[0]):
            x, y1, s1, y2, s2 = (np.asarray(data[k], float) for k in keys)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.axhspan(-2, 2, color="0.92", zorder=0)
            ax.plot(x, y1 / np.where(s1 > 0, s1, np.nan), "o-", ms=4, label=labels[0])
            ax.plot(
                x * 1.04,
                y2 / np.where(s2 > 0, s2, np.nan),
                "s--",
                ms=4,
                label=labels[1],
            )
            ax.set(xscale="log", xlabel=xlab, ylabel=ylab, ylim=(-5, 5), title=title)
            ax.legend(frameon=False, fontsize=8)
        else:
            _empty(ax, title, f"{title} skipped")

    ax = axes[1, 1]
    if (pa := record["tests"].get("preferred_axis", {}).get("metrics") or {}).get(
        "edges"
    ):
        ed, ap = np.asarray(pa["edges"], float), pa["all"]
        th = np.sqrt(ed[:-1] * ed[1:])
        ax.axhline(0, color="0.5", lw=0.8)
        ax.errorbar(
            th,
            1e6 * th * np.asarray(ap["D"], float),
            yerr=1e6 * th * np.asarray(ap["sigma_D"], float),
            fmt="o",
            ms=4,
            label="D",
        )
        ax.errorbar(
            th * 1.06,
            1e6 * th * np.asarray(ap["X"], float),
            yerr=1e6 * th * np.asarray(ap["sigma_X"], float),
            fmt="s",
            ms=4,
            mfc="w",
            label="X",
        )
        ax.set(
            xscale="log",
            xlabel=r"$\theta$ [arcmin]",
            ylabel=r"$\theta \times$ corr [$10^{-6}$ arcmin]",
            title="Chip-Axis Null Test",
        )
        ax.legend(frameon=False, fontsize=8)
    else:
        _empty(ax, "Chip-Axis Null Test", "Preferred-axis skipped")

    ax = axes[1, 2]
    tn, sp = (
        record["tests"].get("tangential_nulls", {}).get("metrics") or {},
        record["tests"].get("systematic_splits", {}).get("metrics") or {},
    )
    if tn.get("centers"):
        ax.axhline(0, color="0.5", lw=0.8)
        for lab, cd in tn["centers"].items():
            ax.errorbar(
                cd["theta"],
                np.asarray(cd["xi_t"], float) * 1e4,
                yerr=np.asarray(cd["error_t"], float) * 1e4,
                fmt="o-",
                ms=4,
                label=f"{lab} (PTE={cd.get('pte_t', float('nan')):.2f})",
            )
        ax.set(
            xscale="log",
            xlabel=r"$\theta$ [arcmin]",
            ylabel=r"$\gamma_t\ [10^{-4}]$",
            title="Tangential-Shear Nulls",
        )
        ax.legend(frameon=False, fontsize=8)
    elif sp.get("splits"):
        names, yp = list(sp["splits"]), np.arange(len(sp["splits"]))
        ax.axvline(0, color="0.5", lw=0.8)
        ax.errorbar(
            [sp["splits"][k]["dc1_1e3"] for k in names],
            yp - 0.12,
            xerr=[sp["splits"][k].get("sigma_dc1_1e3") or 0 for k in names],
            fmt="o",
            ms=4,
            label=r"$\Delta c_1$",
        )
        ax.errorbar(
            [sp["splits"][k]["dc2_1e3"] for k in names],
            yp + 0.12,
            xerr=[sp["splits"][k].get("sigma_dc2_1e3") or 0 for k in names],
            fmt="s",
            ms=4,
            label=r"$\Delta c_2$",
        )
        ax.set(
            yticks=yp,
            yticklabels=names,
            xlabel=r"$\Delta c\ [10^{-3}]$",
            title="Systematic Splits",
        )
        ax.legend(frameon=False, fontsize=8)
    else:
        _empty(ax, "Spatial & Split Nulls", "No spatial/split nulls run")

    fig.suptitle(
        f"spv-check overview: {record['label']} ({record['overall_status'].upper()})",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
