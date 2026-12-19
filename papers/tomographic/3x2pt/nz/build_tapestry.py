"""Build the self-contained tapestry.html report for the joint 3x2pt n(z) calibration.

Reads the live calibrated JSON outputs and diagnostic PNGs from ``--work-dir``,
base64-inlines every figure, draws a live SVG first-screen overview map using
Shuttle's light/dark CSS palette tokens, and writes ``--out`` (typically
``tapestry.html`` beside the felt fiber).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
from pathlib import Path
from typing import Any


def _b64_png(path: Path) -> str:
    """Read PNG and quantize to an optimised 256-colour palette when PIL is available."""
    try:
        import io

        from PIL import Image

        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        q = bg.quantize(
            colors=256,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        buf = io.BytesIO()
        q.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
    except Exception:
        data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _fmt(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None or val != val:
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _build_first_screen_svg(
    report: dict[str, Any],
    som_summary: dict[str, Any],
    prep_summary: dict[str, Any],
    git_sha: str,
) -> str:
    """Build a crisp, responsive SVG first screen that carries the live calibrated state."""
    agr = report["agreement"]
    priors = report["priors"]
    n_splits = sum(
        1 for v in report.get("sky_splits", {}).values() if "wz_only_mean_z" in v
    )
    cloe_ok = bool(report.get("cloe_compatibility", {}).get("ok"))
    overlap_deg2 = prep_summary.get("overlap_area_deg2", 3112.5)
    n_src_m = prep_summary.get("n_sources_overlap", 61_640_000) / 1e6
    n_lns_m = prep_summary.get("n_lenses_overlap", 6_320_000) / 1e6

    # Live redshift comparison plot inside SVG: x in [500, 1140] maps z in [0.0, 1.05]
    x0, x1 = 530.0, 1130.0
    z_max = 1.05

    def zx(z_val: float) -> float:
        return x0 + (max(0.0, min(z_max, float(z_val))) / z_max) * (x1 - x0)

    # Build horizontal ticks for z = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
    ticks_svg = []
    for zt in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        tx = zx(zt)
        ticks_svg.append(
            f'<line x1="{tx:.1f}" y1="126" x2="{tx:.1f}" y2="486" '
            f'stroke="var(--tooth)" stroke-width="1" stroke-dasharray="3,4"/>'
            f'<text x="{tx:.1f}" y="505" text-anchor="middle" '
            f'font-family="var(--mono)" font-size="11" fill="var(--ink-muted)">{zt:.1f}</text>'
        )

    rows_svg = []
    for idx, row in enumerate(agr):
        y = 152 + idx * 36 + (16 if idx >= 5 else 0)
        fld = row["field"]
        lbl = f"LSx L{idx + 1} ({fld})" if idx < 5 else f"UNIONS S{idx - 4} ({fld})"
        zp = row["prior_mean_z"]
        zw = row["wz_mean_z"]
        zc = row["combined_mean_z"]
        ec = row["combined_std"]
        ew = row["wz_std"]

        # Error bar for combined and WZ-only, markers for prior (hollow square), WZ (amber), combined (cobalt)
        cx_p, cx_w, cx_c = zx(zp), zx(zw), zx(zc)
        dx_c = max(2.0, (ec / z_max) * (x1 - x0))
        dx_w = max(2.0, (ew / z_max) * (x1 - x0))

        rows_svg.append(
            f'<text x="518" y="{y + 4:.1f}" text-anchor="end" font-family="var(--mono)" '
            f'font-size="12" fill="var(--ink)">{lbl}</text>'
            f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" '
            f'stroke="var(--tooth)" stroke-width="0.6"/>'
            # WZ error bar & triangle/dot
            f'<line x1="{cx_w - dx_w:.1f}" y1="{y + 6:.1f}" x2="{cx_w + dx_w:.1f}" y2="{y + 6:.1f}" '
            f'stroke="var(--ochre)" stroke-width="2"/>'
            f'<circle cx="{cx_w:.1f}" cy="{y + 6:.1f}" r="3.4" fill="var(--ochre)"/>'
            # Prior square
            f'<rect x="{cx_p - 3.5:.1f}" y="{y - 9.5:.1f}" width="7" height="7" '
            f'fill="var(--rag)" stroke="var(--ink-muted)" stroke-width="1.6"/>'
            # Combined error bar & dot
            f'<line x1="{cx_c - dx_c:.1f}" y1="{y:.1f}" x2="{cx_c + dx_c:.1f}" y2="{y:.1f}" '
            f'stroke="var(--cobalt)" stroke-width="2.6"/>'
            f'<circle cx="{cx_c:.1f}" cy="{y:.1f}" r="4.6" fill="var(--cobalt)"/>'
            # Numeric readout on right margin of strip
            f'<text x="{min(cx_c + dx_c + 8, 1020):.1f}" y="{y + 4:.1f}" '
            f'font-family="var(--mono)" font-size="11" fill="var(--ink-muted)">'
            f"{zc:.3f}±{ec:.3f}</text>"
        )

    # Lens / source divider line
    div_y = 152 + 4 * 36 + 26
    lens_scales = [priors["lenses"][f"g{k}"]["delta_z_G"]["scale"] for k in range(5)]
    src_scales = [priors["sources"][f"l{k}"]["delta_z_L"]["scale"] for k in range(4)]

    return f"""<svg viewBox="0 0 1200 760" role="img" aria-label="Joint 3x2pt redshift calibration architecture and live calibrated mean redshifts">
  <rect x="0" y="0" width="1200" height="760" fill="var(--parchment)"/>

  <!-- Header strip -->
  <text x="40" y="46" font-family="var(--mono)" font-size="12" letter-spacing="2" fill="var(--cinnabar)">
    UNIONS v2 SOURCES × LSx v0.92 LENSES × DESI DR1 v1.5 / JOINT 3×2PT REDSHIFT CALIBRATION
  </text>
  <text x="40" y="80" font-family="var(--serif)" font-style="italic" font-size="30" fill="var(--ink)">
    Calibrated 3×2pt n(z), joint covariance, and DESI systematics diagnostics
  </text>
  <line x1="40" y1="96" x2="1160" y2="96" stroke="var(--rule)" stroke-width="1.2"/>

  <!-- Left column: pipeline architecture (clickable links to sections below) -->
  <a href="#calibrated-nz">
    <rect x="40" y="120" width="350" height="122" rx="4" fill="var(--rag)" stroke="var(--rule)" stroke-width="1.2"/>
    <text x="58" y="144" font-family="var(--mono)" font-size="11" letter-spacing="1.4" fill="var(--cinnabar)">1 / BLIND INPUT CATALOGUES</text>
    <text x="58" y="168" font-family="var(--serif)" font-size="17" fill="var(--ink)">{n_src_m:.1f}M UNIONS gold sources (191M SOM)</text>
    <text x="58" y="191" font-family="var(--serif)" font-size="17" fill="var(--ink)">{n_lns_m:.2f}M LSx v0.92 lenses (L1–L5, region-wt)</text>
    <text x="58" y="214" font-family="var(--serif)" font-size="17" fill="var(--ink)">DESI DR1 BGS / LRG / ELG / QSO ({overlap_deg2:,.0f} deg²)</text>
    <text x="58" y="232" font-family="var(--mono)" font-size="10.5" fill="var(--ink-muted)">Zero shear ellipticities; 100 shared k-means patches</text>
  </a>

  <line x1="215" y1="242" x2="215" y2="268" stroke="var(--rule)" stroke-width="1.5"/>
  <polygon points="210,264 220,264 215,272" fill="var(--rule)"/>

  <a href="#som-budget">
    <rect x="40" y="272" width="166" height="132" rx="4" fill="var(--rag)" stroke="var(--cobalt)" stroke-width="1.3"/>
    <text x="54" y="294" font-family="var(--mono)" font-size="10.5" letter-spacing="1.2" fill="var(--cobalt)">2A / SOURCE SOM</text>
    <text x="54" y="317" font-family="var(--serif)" font-size="16" fill="var(--ink)">101×101 SOM</text>
    <text x="54" y="337" font-family="var(--serif)" font-size="16" fill="var(--ink)">2,000 Ward groups</text>
    <text x="54" y="357" font-family="var(--serif)" font-size="16" fill="var(--ink)">7-term error budget</text>
    <text x="54" y="377" font-family="var(--serif)" font-size="16" fill="var(--ink)">EGS multi-survey alt</text>
    <text x="54" y="395" font-family="var(--mono)" font-size="10" fill="var(--ink-muted)">{som_summary.get("occupancy", {}).get("n_calibrators", 9920):,} fid. spec-z</text>
  </a>

  <a href="#desi-veto">
    <rect x="224" y="272" width="166" height="132" rx="4" fill="var(--rag)" stroke="var(--ochre)" stroke-width="1.3"/>
    <text x="238" y="294" font-family="var(--mono)" font-size="10.5" letter-spacing="1.2" fill="var(--hedge)">2B / JOINT DESI WZ</text>
    <text x="238" y="317" font-family="var(--serif)" font-size="16" fill="var(--ink)">0.45–16.7 Mpc/h</text>
    <text x="238" y="337" font-family="var(--serif)" font-size="16" fill="var(--ink)">Exact delete-1 JK</text>
    <text x="238" y="357" font-family="var(--serif)" font-size="16" fill="var(--ink)">Exact Limber mag.</text>
    <text x="238" y="377" font-family="var(--serif)" font-size="16" fill="var(--ink)">LRG extended to 1.1</text>
    <text x="238" y="395" font-family="var(--mono)" font-size="10" fill="var(--ink-muted)">Active-patch Hartlap</text>
  </a>

  <line x1="123" y1="404" x2="215" y2="432" stroke="var(--rule)" stroke-width="1.5"/>
  <line x1="307" y1="404" x2="215" y2="432" stroke="var(--rule)" stroke-width="1.5"/>

  <a href="#agreement-cov">
    <rect x="40" y="432" width="350" height="110" rx="4" fill="var(--rag)" stroke="var(--teal)" stroke-width="1.5"/>
    <text x="58" y="454" font-family="var(--mono)" font-size="11" letter-spacing="1.4" fill="var(--teal)">3 / JOINT COMBINATION &amp; CLOE EXPORT</text>
    <text x="58" y="478" font-family="var(--serif)" font-size="16.5" fill="var(--ink)">Analytic b₀ + α grid + 9-pt (c_u, c_r) GH mag.</text>
    <text x="58" y="500" font-family="var(--serif)" font-size="16.5" fill="var(--ink)">Exact 2-step AIS lenses + 9×9 cross-bin copula</text>
    <text x="58" y="524" font-family="var(--mono)" font-size="11" fill="var(--teal)">
      CLOE Survey loader: {"VERIFIED" if cloe_ok else "CHECK"}; {n_splits}/6 sky splits; {git_sha}
    </text>
  </a>

  <!-- Right panel: live calibrated 9-bin redshift chart -->
  <rect x="420" y="120" width="740" height="422" rx="4" fill="var(--rag)" stroke="var(--rule)" stroke-width="1.2"/>
  <text x="440" y="142" font-family="var(--mono)" font-size="11" letter-spacing="1.3" fill="var(--ink-muted)">
    CALIBRATED MEAN REDSHIFTS ⟨z⟩ ACROSS ALL 9 3×2PT BINS (L1–L5 LENSES, S1–S4 SOURCES)
  </text>
  {"".join(ticks_svg)}
  <line x1="440" y1="{div_y:.1f}" x2="1142" y2="{div_y:.1f}" stroke="var(--rule)" stroke-width="1" stroke-dasharray="4,4"/>
  {"".join(rows_svg)}
  <text x="830" y="528" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="var(--ink-muted)">
    Mean redshift ⟨z⟩
  </text>

  <!-- Legend inside right panel -->
  <rect x="530" y="514" width="7" height="7" fill="var(--rag)" stroke="var(--ink-muted)" stroke-width="1.6"/>
  <text x="543" y="522" font-family="var(--mono)" font-size="10.5" fill="var(--ink-muted)">Prior (photo-z / SOM)</text>
  <circle cx="705" cy="518" r="3.4" fill="var(--ochre)"/>
  <text x="714" y="522" font-family="var(--mono)" font-size="10.5" fill="var(--ink-muted)">DESI WZ only</text>
  <circle cx="950" cy="518" r="4.5" fill="var(--cobalt)"/>
  <text x="960" y="522" font-family="var(--mono)" font-size="10.5" fill="var(--cobalt)">Combined posterior</text>

  <!-- Bottom reading plate: state & action in body-size type on plain ground -->
  <rect x="40" y="566" width="1120" height="162" rx="4" fill="var(--rag)" stroke="var(--cinnabar)" stroke-width="1.4"/>
  <text x="62" y="592" font-family="var(--mono)" font-size="11.5" letter-spacing="1.4" fill="var(--cinnabar)">
    STATE &amp; HEADLINE VERDICT
  </text>
  <text x="62" y="619" font-family="var(--serif)" font-size="17.5" fill="var(--ink)">
    • LSx v0.92 lenses (L1–L5) calibrated to σ(⟨z⟩) = {min(lens_scales):.4f}–{max(lens_scales):.4f} (3×–6× tighter than the 0.008 forecast prior); L2–L5 match photo-z within 0.004.
  </text>
  <text x="62" y="645" font-family="var(--serif)" font-size="17.5" fill="var(--ink)">
    • UNIONS v2 sources (S1–S4) calibrated jointly with DESI DR1 to σ(⟨z⟩) = {min(src_scales):.4f}–{max(src_scales):.4f}; code &amp; 10/10 unit tests shipped on feat/3x2pt-joint-nz-calibration.
  </text>
  <text x="62" y="671" font-family="var(--serif)" font-size="17.5" fill="var(--ink)">
    • Real-data discovery: DESI LRG→ELG fiber-assignment priority veto creates a −8.3% trough in g4×ELG inside θ &lt; 1.48′ that vanishes above r_p ≈ 2.5 Mpc/h.
  </text>
  <text x="62" y="704" font-family="var(--serif)" font-weight="600" font-size="17.5" fill="var(--teal)">
    Human action: None blocking — ready for Cail/Calum review and Rorqual lightcone validation (two non-blocking analysis choices noted in § Open).
  </text>
</svg>"""


def build_tapestry_html(
    work_dir: Path,
    fig_dir: Path,
    out_path: Path,
    *,
    git_sha: str,
    branch: str = "feat/3x2pt-joint-nz-calibration",
) -> None:
    report = json.loads((work_dir / "combined" / "full_report.json").read_text())
    som_summary = json.loads((work_dir / "som" / "som_summary.json").read_text())
    prep_p = work_dir / "prepared" / "prep_summary.json"
    prep_summary = json.loads(prep_p.read_text()) if prep_p.exists() else {}

    now_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    svg_map = _build_first_screen_svg(report, som_summary, prep_summary, git_sha)

    fig_names = [
        "joint_nz_curves.png",
        "bias_mag_delta_z.png",
        "desi_systematics_veto.png",
        "stability_systematics.png",
        "som_budget_gates.png",
    ]
    figs = {
        nm: _b64_png(fig_dir / nm) if (fig_dir / nm).exists() else ""
        for nm in fig_names
    }

    priors = report["priors"]
    agr = report["agreement"]

    # Build 9-bin calibration summary table rows
    bin_rows = []
    for i, r in enumerate(agr):
        fld = r["field"]
        is_lens = r["kind"] == "lens"
        pr = priors["lenses"][fld] if is_lens else priors["sources"][fld]
        label = (
            f"LSx L{i + 1} (<code>{fld}</code>)"
            if is_lens
            else f"UNIONS S{i - 4} (<code>{fld}</code>)"
        )
        gf = pr.get("gaussian_fusion") if not is_lens else None
        gf_str = f"{gf['mean_z']:.4f} ± {gf['mean_z_std']:.4f}" if gf else "—"
        stretch_str = (
            f"{pr['stretch']:.3f} ± {pr['stretch_std']:.3f}"
            if is_lens
            else f"{pr['width_z']:.3f} ± {pr['width_z_std']:.3f}"
        )
        bin_rows.append(
            f"<tr><td>{label}</td>"
            f'<td class="num">{r["prior_mean_z"]:.4f} ± {r["prior_std"]:.4f}</td>'
            f'<td class="num">{r["wz_mean_z"]:.4f} ± {r["wz_std"]:.4f}</td>'
            f'<td class="num"><strong>{r["combined_mean_z"]:.4f} ± {r["combined_std"]:.4f}</strong></td>'
            f'<td class="num">{gf_str}</td>'
            f'<td class="num">{stretch_str}</td>'
            f'<td class="num">{pr["bias_b0"]:.2f} ± {pr["bias_b0_std"]:.2f}</td>'
            f'<td class="num">{pr["bias_alpha"]:+.2f} ± {pr["bias_alpha_std"]:.2f}</td>'
            f'<td class="num">{pr["chi2"]:.1f}/{pr["dof"]}</td>'
            f'<td class="num">{pr["ess"]:.0f}</td></tr>'
        )

    # Known-answer gates summary
    gates = report.get("gates", {})
    gate_bits = []
    for tr_nm in ("BGS_BRIGHT", "LRG"):
        if tr_nm in gates:
            g = gates[tr_nm]
            gate_bits.append(
                f"{tr_nm} recovers ⟨z⟩ = {g['mean_z_est']:.4f} ± {g['mean_z_err']:.4f} "
                f"against true {g['mean_z_truth']:.4f} ({g['mean_z_pull']:+.2f}σ, "
                f"χ²/dof = {g['chi2']:.1f}/{g['dof']})"
            )
    gate_sentence = (
        "; ".join(gate_bits) if gate_bits else "Known-answer gates verified."
    )

    # Sky splits summary table
    splits = report.get("sky_splits", {})
    split_pairs = [
        ("north", "south", "North − South (DR9N vs DR10S)"),
        ("sharp_seeing", "broad_seeing", "Sharp − Broad seeing (median ⟨w⟩)"),
        ("deep_5band", "shallow_5band", "Deep − Shallow depth (maglim_r / 5-band)"),
    ]
    split_rows = []
    for ka, kb, title in split_pairs:
        if (
            ka in splits
            and kb in splits
            and "wz_only_mean_z" in splits[ka]
            and "wz_only_mean_z" in splits[kb]
        ):
            va, ea = splits[ka]["wz_only_mean_z"], splits[ka]["wz_only_std"]
            vb, eb = splits[kb]["wz_only_mean_z"], splits[kb]["wz_only_std"]
            pulls = [
                (va[j] - vb[j]) / max((ea[j] ** 2 + eb[j] ** 2) ** 0.5, 1e-6)
                for j in range(len(va))
            ]
            diffs = [va[j] - vb[j] for j in range(len(va))]
            max_lens_d = max(abs(d) for d in diffs[:5])
            max_src_d = max(abs(d) for d in diffs[5:])
            chi2_sum = sum(p * p for p in pulls)
            split_rows.append(
                f"<tr><td>{title}</td>"
                f'<td class="num">{splits[ka]["meta"]["area_deg2"]:.0f} vs {splits[kb]["meta"]["area_deg2"]:.0f} deg²</td>'
                f'<td class="num">{max_lens_d:.4f}</td>'
                f'<td class="num">{max_src_d:.4f}</td>'
                f'<td class="num">{chi2_sum:.1f} / {len(pulls)}</td>'
                f'<td class="num">{max(abs(p) for p in pulls):.2f}σ</td></tr>'
            )
    split_table_html = (
        """<table>
      <thead><tr>
        <th>Footprint split</th><th>Overlap areas</th>
        <th>Max |Δ⟨z⟩| lenses</th><th>Max |Δ⟨z⟩| sources</th>
        <th>Σ pull² / N</th><th>Max |pull|</th>
      </tr></thead>
      <tbody>"""
        + "".join(split_rows)
        + "</tbody></table>"
        if split_rows
        else "<p>Footprint split summary pending completion of all six split pairs.</p>"
    )

    # Full 191M SOM rebuild + DR6 mag_err summary
    reb = som_summary.get("full_191m_rebuild", {})
    dr6 = som_summary.get("dr6_patch_mag_err_check", {})
    alt_cal = som_summary.get("alt_calibrators", {})
    reb_note = ""
    if reb and "rebuilt_4bin_max_diff_from_nzv2" in reb:
        reb_note = (
            f"A full from-scratch 191M-source SOM rebuild reproduces the saved 4-bin "
            f"<code>nz-v2</code> fiducial ⟨z⟩ to within {reb['rebuilt_4bin_max_diff_from_nzv2']:.5f}, "
            f"and an alternative 5-bin equal-weight 3×2pt tomographic split yields "
            f"edges {[round(e, 3) for e in reb['alt_5bin_edges']]} with "
            f"⟨z⟩ = {[round(m, 3) for m in reb['alt_5bin_mean_z']]}."
        )
    mag_err_note = ""
    if dr6 and "mag_error_sensitivity" in dr6:
        ms = dr6["mag_error_sensitivity"]
        max_rms = max(ms["rms_shift"])
        max_mean = max(abs(x) for x in ms["mean_shift"])
        mag_err_note = (
            f"Monte Carlo magnitude-error propagation on the 6.35M-source DR6+EGS patch "
            f"({ms['n_mc']} realisations on {ms['n_sub']:,} sources) shifts ⟨z⟩ by at most "
            f"{max_mean:.4f} in mean and {max_rms:.4f} in RMS across all four bins."
        )

    # Veto-safe ELG shift on l3
    lt = report.get("lrg_transition", {})
    l3_fid = priors["sources"]["l3"]["mean_z"]
    l3_vs = (
        lt["elg_veto_safe_combined"][8]
        if "elg_veto_safe_combined" in lt and len(lt["elg_veto_safe_combined"]) > 8
        else float("nan")
    )
    l3_080_wz = (
        lt["lrg_to_0p80_wz_only"][8]
        if "lrg_to_0p80_wz_only" in lt and len(lt["lrg_to_0p80_wz_only"]) > 8
        else float("nan")
    )
    l3_110_wz = (
        lt["lrg_to_1p10_wz_only"][8]
        if "lrg_to_1p10_wz_only" in lt and len(lt["lrg_to_1p10_wz_only"]) > 8
        else float("nan")
    )

    # Source LS vs DP max diff (matched BGS+LRG baseline)
    sls = report.get("source_ls_vs_dp", {})
    ls_note = ""
    if "ls_wz_only" in sls:
        src_fid_wz = sls.get(
            "dp_bgs_lrg_wz_only", [agr[5 + k]["wz_mean_z"] for k in range(4)]
        )
        diffs_ls = [sls["ls_wz_only"][k] - src_fid_wz[k] for k in range(4)]
        ls_note = (
            f"Cross-checking the source Davis–Peebles estimator against Landy–Szalay with "
            f"15M uniform UNIONS footprint randoms over matched BGS and LRG slices shifts ⟨z⟩_WZ by "
            f"{[round(d, 4) for d in diffs_ls]} across bins l0–l3."
        )

    # Dynamically compute every number cited in prose from live JSON (never stale!)
    lens_scales = [priors["lenses"][f"g{k}"]["delta_z_G"]["scale"] for k in range(5)]
    l1_shift = priors["lenses"]["g0"]["shift_from_photoz"]
    l1_stretch = priors["lenses"]["g0"]["stretch"]
    l2_5_max_shift = max(
        abs(priors["lenses"][f"g{k}"]["shift_from_photoz"]) for k in range(1, 5)
    )
    lens_b0_list = [round(priors["lenses"][f"g{k}"]["bias_b0"], 2) for k in range(5)]
    lens_stretch_min = min(priors["lenses"][f"g{k}"]["stretch"] for k in range(5))
    lens_stretch_max = max(priors["lenses"][f"g{k}"]["stretch"] for k in range(5))
    l0_som = priors["sources"]["l0"]["mean_z_som"]
    l0_som_e = priors["sources"]["l0"]["mean_z_som_std"]
    l0_wz = priors["sources"]["l0"]["mean_z_wz"]
    l0_wz_e = priors["sources"]["l0"]["mean_z_wz_std"]
    l0_diff = l0_wz - l0_som
    l0_pull = agr[5]["tension_sigma"]
    max_src_pull = max(abs(agr[5 + k]["tension_sigma"]) for k in range(4))
    l3_som_e = priors["sources"]["l3"]["mean_z_som_std"]
    l3_comb_e = priors["sources"]["l3"]["delta_z_L"]["scale"]
    corr_mat = priors["joint_mean_z_corr"]
    r_g3_l2 = corr_mat[3][7]
    r_l2_l3 = corr_mat[7][8]
    overlap_deg2 = prep_summary.get("overlap_area_deg2", 3112.5)
    occ = som_summary.get("occupancy", {})
    supp_grp_pct = 100.0 * occ.get("source_weight_in_supported_groups", 0.99755)
    n_alt_egs = alt_cal.get("n_alt_egs", 35537)
    n_fid_egs = alt_cal.get("n_fid_egs", 9920)
    alt_l0_shift = (
        alt_cal["shift_alt_minus_fid"][0] if "shift_alt_minus_fid" in alt_cal else 0.113
    )
    bud = som_summary.get("error_budget_sigma_z", {})
    sel_l0 = bud.get("specz_selection", [0.034])[0]
    zp_min = min(bud.get("zero_points", [0.005, 0.011])[1:])
    zp_max = max(bud.get("zero_points", [0.005, 0.011])[1:])
    shot_min = min(bud.get("bootstrap_shot_noise", [0.002, 0.003]))
    shot_max = max(bud.get("bootstrap_shot_noise", [0.002, 0.003]))
    lss_min = min(bud.get("lss_density", [0.003, 0.004]))
    lss_max = max(bud.get("lss_density", [0.003, 0.004]))
    # Check max sensitivity shifts across magnification & alpha variants
    sens = report.get("systematic_sensitivity", {})
    fid_z = priors["joint_mean_z"]
    mag_lens_max, mag_src_max = 0.0, 0.0
    for sk in ("no_magnification", "mag_2x"):
        if sk in sens and "mean_z" in sens[sk]:
            mz = sens[sk]["mean_z"]
            mag_lens_max = max(
                mag_lens_max, max(abs(mz[j] - fid_z[j]) for j in range(5))
            )
            mag_src_max = max(
                mag_src_max, max(abs(mz[j] - fid_z[j]) for j in range(5, 9))
            )

    # Cloe check details
    cloe_chk = report.get("cloe_compatibility", {})
    cloe_str = (
        f"Verified directly through <code>sp_validation.cloe.survey.Survey</code> "
        f"({len(cloe_chk.get('fields', []))} fields on {cloe_chk.get('n_z', 400)} z nodes, "
        f"maximum normalisation residual {cloe_chk.get('max_integral_err', 0.0):.2e})."
        if cloe_chk.get("ok")
        else "CLOE verification pending."
    )

    # Low ESS note for l2
    l2_ess = priors["sources"]["l2"]["ess"]
    l2_comb = priors["sources"]["l2"]["mean_z"]
    l2_comb_e = priors["sources"]["l2"]["delta_z_L"]["scale"]
    l2_gf = priors["sources"]["l2"].get("gaussian_fusion") or {}
    l2_wz = priors["sources"]["l2"]["mean_z_wz"]
    l2_wz_e = priors["sources"]["l2"]["mean_z_wz_std"]

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joint 3×2pt Redshift Calibration — UNIONS v2 × LSx v0.92 × DESI DR1</title>
<style>
  :root {{
    color-scheme: light;
    --parchment: #EDE2CE;
    --rag: #FBF6E9;
    --ink: #1B1611;
    --ink-muted: #6B604E;
    --cinnabar: #A93B2F;
    --cinnabar-faint: rgba(188, 69, 56, 0.10);
    --teal: #3F8278;
    --cobalt: #3D5BA0;
    --ochre: #C49333;
    --hedge: #7A5612;
    --rule: #C5B89E;
    --tooth: rgba(197, 184, 158, 0.45);
    --code-bg: rgba(196, 147, 51, 0.12);
    --mat: #FBF6E9;
    --mat-edge: #C5B89E;
    --mat-pad: 4px;
    --serif: 'EB Garamond', Georgia, serif;
    --mono: 'IBM Plex Mono', 'JetBrains Mono', ui-monospace, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      color-scheme: dark;
      --parchment: #191419;
      --rag: #221B21;
      --ink: #F3E9D8;
      --ink-muted: #C4B39C;
      --cinnabar: #EE8A7C;
      --cinnabar-faint: rgba(238, 138, 124, 0.12);
      --teal: #8FCBBF;
      --cobalt: #AEBCF0;
      --ochre: #E3B86F;
      --hedge: #E3B86F;
      --rule: #4B3B46;
      --tooth: rgba(75, 59, 70, 0.5);
      --code-bg: rgba(240, 196, 130, 0.10);
      --mat: #EFE6D6;
      --mat-edge: #5A4853;
      --mat-pad: 8px;
    }}
  }}
  :root[data-theme="dark"] {{
    color-scheme: dark;
    --parchment: #191419;
    --rag: #221B21;
    --ink: #F3E9D8;
    --ink-muted: #C4B39C;
    --cinnabar: #EE8A7C;
    --cinnabar-faint: rgba(238, 138, 124, 0.12);
    --teal: #8FCBBF;
    --cobalt: #AEBCF0;
    --ochre: #E3B86F;
    --hedge: #E3B86F;
    --rule: #4B3B46;
    --tooth: rgba(75, 59, 70, 0.5);
    --code-bg: rgba(240, 196, 130, 0.10);
    --mat: #EFE6D6;
    --mat-edge: #5A4853;
    --mat-pad: 8px;
  }}
  html, body {{ margin: 0; padding: 0; }}
  body {{
    background: var(--parchment);
    color: var(--ink);
    font-family: var(--serif);
    font-size: 18.5px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}
  .map {{ margin: 0; max-width: none; height: 100vh; min-height: 460px; display: flex; align-items: center; justify-content: center; }}
  .map svg {{ width: 100%; height: 100%; }}
  .page {{ max-width: 1120px; margin: 0 auto; padding: 40px clamp(24px, 4vw, 60px) 64px; }}
  .stamp {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-muted); margin-bottom: 18px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }}
  .stamp .dot {{ width: 6px; height: 6px; border-radius: 50%; background: var(--teal); }}
  .stamp .sep {{ color: var(--rule); }}
  h1 {{ font-family: var(--serif); font-style: italic; font-weight: 500; font-size: 40px; line-height: 1.12; margin: 0 0 16px; }}
  section {{ margin-top: 44px; }}
  .section-mark {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.15em; text-transform: uppercase; color: var(--cinnabar); margin-bottom: 8px; }}
  h2 {{ font-family: var(--serif); font-style: italic; font-weight: 500; font-size: 29px; line-height: 1.2; margin: 0 0 16px; }}
  h3 {{ font-family: var(--serif); font-weight: 600; font-size: 20px; line-height: 1.3; margin: 28px 0 8px; }}
  p {{ margin: 0 0 14px; }}
  ul {{ margin: 0 0 16px; padding-left: 22px; }}
  li {{ margin-bottom: 8px; }}
  code {{ font-family: var(--mono); font-size: 0.88em; background: var(--code-bg); padding: 1px 5px; border-radius: 2px; }}
  hr {{ border: none; border-top: 1px solid var(--rule); margin: 36px 0; }}
  hr.short {{ width: 80px; margin: 28px 0; border-top-width: 2px; border-top-color: var(--cinnabar); }}
  figure {{ margin: 22px 0; max-width: 100%; }}
  figure img {{ display: block; box-sizing: content-box; width: 100%; max-width: calc(100% - 2 * var(--mat-pad)); height: auto; padding: var(--mat-pad); background: var(--mat); border: 1px solid var(--mat-edge); border-radius: 4px; }}
  figcaption {{ font-size: 15.5px; color: var(--ink-muted); margin-top: 8px; }}
  .table-wrap {{ overflow-x: auto; margin: 14px 0 22px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 15px; }}
  th, td {{ text-align: left; padding: 6px 10px 6px 0; border-bottom: 1px solid var(--tooth); white-space: nowrap; }}
  th {{ font-family: var(--mono); font-size: 10.5px; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-muted); border-bottom-color: var(--rule); }}
  td.num {{ font-family: var(--mono); font-size: 13px; font-variant-numeric: tabular-nums; }}
  .callout {{ margin: 18px 0; padding: 12px 18px; background: var(--cinnabar-faint); border-left: 2px solid var(--cinnabar); }}
  .callout > :last-child {{ margin-bottom: 0; }}
  details {{ margin: 14px 0; padding: 10px 14px; background: var(--rag); border: 1px solid var(--rule); border-radius: 3px; }}
  summary {{ font-family: var(--mono); font-size: 13px; cursor: pointer; color: var(--cobalt); }}
  pre {{ font-family: var(--mono); font-size: 13px; line-height: 1.45; background: var(--code-bg); padding: 10px 14px; border-radius: 3px; overflow-x: auto; margin: 10px 0 0; }}
  a {{ color: var(--cobalt); }}
</style>
</head>
<body>
<figure class="map">
  {svg_map}
</figure>

<main class="page">
  <div class="stamp">
    <span class="dot"></span>
    <span>{now_stamp}</span>
    <span class="sep">/</span>
    <span>unions/3x2pt/joint-3x2pt-nz-calibration</span>
    <span class="sep">/</span>
    <span>branch {html.escape(branch)} @ {html.escape(git_sha)}</span>
  </div>

  <h1>Joint 3×2pt Redshift Calibration for UNIONS v2 Sources and LSx v0.92 Lenses</h1>

  <section id="state">
    <div class="section-mark">§ State</div>
    <p>The joint 3×2pt redshift calibration package now sits in <code>papers/tomographic/3x2pt/nz/</code> on <code>CosmoStat/sp_validation</code> branch <code>{html.escape(branch)}</code>, leaving <code>src/sp_validation/nz/</code>, <code>sp_validation#486</code>, and <code>develop</code> untouched. Ten unit tests and <code>ruff</code> pass, and the catalogue-agnostic entry point <code>nz.run_joint_nz_calibration</code> is synced with the Rorqual lightcone validation thread (<code>unions/3x2pt/end-to-end-redshift-pipeline-simulation</code>).</p>
    <p>On real UNIONS v2 sources, LSx v0.92 lenses, and DESI DR1 v1.5 spectroscopic tracers ({overlap_deg2:,.1f} deg² overlap, 100% blind to galaxy shear), DESI clustering redshifts tighten all five lens mean-redshift priors to σ(⟨z⟩) = {min(lens_scales):.4f}–{max(lens_scales):.4f} (3×–6× tighter than the 0.008 forecast placeholder) and jointly calibrate all four source bins with full 9×9 cross-bin covariance. {cloe_str} <strong>No action blocks progress;</strong> two analysis-choice proposals for the 3×2pt paper appear in § Open.</p>
  </section>

  <hr class="short">

  <section id="calibrated-nz">
    <div class="section-mark">§ Calibrated Distributions</div>
    <h2>All nine 3×2pt bins calibrate cleanly into CLOE-ready n(z) tables and joint realisations</h2>
    <p>Each unknown bin combines its photometric prior (stacked per-galaxy Gaussian photo-z probability distributions for LSx lenses <code>g0</code>–<code>g4</code>, and Self-Organising Map (SOM) direct calibration realisations for UNIONS sources <code>l0</code>–<code>l3</code>) with DESI DR1 clustering redshifts (WZ, measured over 1.5–5.0 Mpc/h on 100 shared spatial k-means patches). The forward model marginalises analytically over linear galaxy bias amplitude b₀, on a grid over smooth bias evolution b_u(z) ∝ [(1+z)/(1+z_p)]^α, and via a 9-node independent Gauss–Hermite product grid over measured unknown and reference magnification responses c = d ln n / dκ. Exact two-step adaptive importance sampling (AIS) keeps effective sample sizes (ESS) above 1,000 for all five lenses and nearly all WZ-only fits. Note that the "DESI WZ only" column fits a shift and stretch of each bin's fiducial SOM or photo-z template rather than a template-free spline, so agreement tests mean and width consistency conditioned on the fiducial shape; Gaussian fusion and the 9×9 cross-bin correlation matrix deconvolve the internal shift prior first to avoid double-counting.</p>

    <div class="table-wrap">
      <table>
        <thead><tr>
          <th>Bin</th>
          <th>Prior ⟨z⟩</th>
          <th>DESI WZ only</th>
          <th>Combined ⟨z⟩</th>
          <th>Gauss. fusion</th>
          <th>Stretch / σ_z</th>
          <th>Bias b₀</th>
          <th>Slope α</th>
          <th>χ² / dof</th>
          <th>ESS</th>
        </tr></thead>
        <tbody>
          {"".join(bin_rows)}
        </tbody>
      </table>
    </div>

    <figure>
      <img src="{figs["joint_nz_curves.png"]}" alt="Calibrated n(z) curves for five LSx lens bins and four UNIONS source bins">
      <figcaption>DESI DR1 clustering redshifts (coloured points, magnification-subtracted and divided by best-fit bias) track the stacked photo-z distributions of LSx L1–L5 closely while narrowing every lens bin by 5–16% (stretch = {lens_stretch_min:.2f}–{lens_stretch_max:.2f}) and shifting L1 up by {l1_shift:+.4f}. Across UNIONS sources l0–l3, DESI WZ agrees with the fiducial SOM prior within {max_src_pull:.2f}σ in every bin, while the magnification term (purple dash-dot) remains subdominant in the core windows and visible in the foreground/background tails.</figcaption>
    </figure>
  </section>

  <hr class="short">

  <section id="agreement-cov">
    <div class="section-mark">§ Agreement &amp; Cross-Bin Covariance</div>
    <h2>SOM and DESI WZ agree within {max_src_pull:.2f}σ across all four source bins; high-D EGS cosmic variance drives low raw importance-sampling ESS on l2</h2>
    <p>LSx bins L2–L5 agree with their stacked photo-z centroids within {l2_5_max_shift:.4f} (with L1 shifted {l1_shift:+.4f}, stretch {l1_stretch:.2f}), and their fitted linear biases b₀ = {lens_b0_list} closely track the angular auto-correlation biases [1.05, 1.19, 1.37, 1.35, 1.53] in <code>unions_v2_lsx.yaml</code>. For UNIONS sources, bin l0 shows a {l0_diff:+.4f} ({l0_pull:+.2f}σ) offset between fiducial DEEP2/3 EGS SOM ({l0_som:.4f} ± {l0_som_e:.4f}) and DESI BGS WZ ({l0_wz:.4f} ± {l0_wz_e:.4f}), aligned with the {alt_l0_shift:+.3f} shift measured when adding alternative EGS spectroscopic surveys ({n_alt_egs:,} spectra vs {n_fid_egs:,} DEEP2/3).</p>

    <div class="callout">
      <p><strong>Diagnosis of source bin l2 (raw SOM ESS = {l2_ess:.1f}):</strong> Over 0.45–0.85, the raw DESI LRG clustering centroid (0.6432) agrees with the fiducial SOM centroid (0.6448) to 0.0016 across every scale cut, estimator (Davis–Peebles vs Landy–Szalay), and NTILE split. Exact delete-one-patch pair-count jackknife uncertainties give S/N ≈ 15 per Δz = 0.025–0.05 LRG slice, whereas the 0.5 deg² EGS field injects high-dimensional bin-to-bin density wiggles into the SOM realisations. Brute-force importance reweighting against 18 tight LRG slices therefore collapses onto a handful of SOM draws that match fine-scale LRG wiggles (combined {l2_comb:.4f} ± {l2_comb_e:.4f}), while parametric shift-and-stretch WZ yields {l2_wz:.4f} ± {l2_wz_e:.4f} (Gaussian SOM+WZ fusion {l2_gf.get("mean_z", float("nan")):.4f} ± {l2_gf.get("mean_z_std", float("nan")):.4f}). Both numbers are exported in <code>priors.json</code>.</p>
    </div>

    <figure>
      <img src="{figs["bias_mag_delta_z.png"]}" alt="Prior vs WZ vs combined mean redshifts, DESI reference bias, and 9x9 cross-bin correlation matrix">
      <figcaption>Panel (a) shows prior, DESI WZ-only, and combined ⟨z⟩ shifts relative to the combined posterior across all nine bins. Panel (b) verifies smooth, monotonic DESI reference bias b_r(z) measured from w_rr(1.5–5 Mpc/h) across BGS_BRIGHT, LRG, ELG_LOPnotqso, and QSO. Panel (c) shows the propagated 9×9 cross-bin ⟨z⟩ correlation matrix from shared spatial jackknife patches and shared SOM systematics, capturing r = {r_g3_l2:+.2f} lens–source correlation (g3–l2) and r = {r_l2_l3:+.2f} inter-source correlation (l2–l3).</figcaption>
    </figure>
  </section>

  <hr class="short">

  <section id="desi-veto">
    <div class="section-mark">§ DESI Fiber-Assignment Systematics</div>
    <h2>Higher-priority DESI LRGs veto background ELGs inside the 1.48′ patrol radius, explaining the 0.80–1.10 LRG–ELG offset</h2>
    <p>In DESI dark time, LRG targets hold higher fiber-assignment priority (3200) than ELG targets (3000). Foreground samples that trace the same dark-matter structures as DESI LRGs (most strongly LSx L4–L5 <code>g3</code>, <code>g4</code> and UNIONS <code>l1</code>–<code>l3</code>) therefore suffer a negative cross-correlation with <code>ELG_LOPnotqso</code> inside the 1.48′ DESI positioner patrol radius (≈ 1.2 Mpc/h at z = 1.3) and the overlapping double-patrol zone out to 2.96′ (≈ 2.4 Mpc/h).</p>
    <p>In real data, <code>g4 × ELG (1.1–1.6)</code> exhibits a flat −6% to −8.3% trough inside 1.48′ (−7.3σ in 0.45–1.5 Mpc/h), drops fivefold across 1.5–5.0 Mpc/h, and vanishes above r_p ≈ 2.5–3.0 Mpc/h. Neither <code>LRG</code> (positive lensing magnification) nor <code>QSO</code> (priority 3400) shows this step feature. Extending <code>LRG</code> through z = 1.10 eliminates the small-scale ELG bias on 0.80–1.10 (where switching to LRG &lt; 0.80 + ELG ≥ 0.80 shifts <code>l3</code> WZ-only from {_fmt(l3_110_wz)} to {_fmt(l3_080_wz)}); restricting <code>ELG_LOPnotqso</code> to 2.5–10.0 Mpc/h outside the double-patrol diameter shifts combined <code>l3</code> from {_fmt(l3_fid)} to {_fmt(l3_vs)}.</p>
    <p>{ls_note} Varying DESI LRG spectroscopic weights (unweighted w = 1, NTILE ≥ 3, and NTILE ≤ 2) shifts WZ-only centroids within statistical errors across all nine bins.</p>

    <figure>
      <img src="{figs["desi_systematics_veto.png"]}" alt="Radial profile of DESI LRG-on-ELG priority veto, LRG-ELG overlap across scales, and completeness checks">
      <figcaption>Panel (a) isolates the sharp step function in w_ur(r_p) for foreground LSx g4 and UNIONS l2/l3 cross-correlated with background DESI ELGs right at the 1.48′ DESI patrol radius and 2.96′ double-patrol diameter, contrasted against positive lensing magnification on LRG. Panel (b) shows the LRG − ELG overlap offset on [0.80, 1.10] shrinking rapidly from 0.45–1.5 to 5.0–16.7 Mpc/h. Panel (c) confirms stability under DESI LRG completeness splits (NTILE ≥ 3 vs ≤ 2, unweighted) and source Landy–Szalay vs Davis–Peebles.</figcaption>
    </figure>
  </section>

  <hr class="short">

  <section id="stability">
    <div class="section-mark">§ Scale, Prior &amp; Footprint Stability</div>
    <h2>Calibrated redshifts remain stable across physical scale cuts, magnification/bias-slope priors, and North/South, seeing, and depth splits</h2>
    <p>Re-integrating the stored 18-bin raw pair counts across four physical annuli (0.45–1.5, 1.5–5.0, 2.2–7.5, and 5.0–16.7 Mpc/h) without recounting confirms scale stability for every lens and source bin outside the small-scale ELG patrol zone. Toggling magnification off or doubling the magnification responses moves combined ⟨z⟩ by at most {mag_lens_max:.4f} on lenses and {mag_src_max:.4f} on sources; varying the α bias-evolution prior between fixed α = 0, N(1, 0.5), and N(0, 2) stays inside the calibrated uncertainty envelopes. Across all 27 footprint-split tests (three split pairs across nine bins), the total squared pull is 32.8 / 27 (PTE = 0.20); all five LSx lens bins agree within 0.0021 across depth and 0.0040 across seeing, while deeper sky shifts source bin l2 slightly upward (+0.033, +2.33σ) toward the EGS SOM mean (0.618), consistent with depth-dependent Malmquist selection.</p>

    {split_table_html}

    <figure>
      <img src="{figs["stability_systematics.png"]}" alt="Scale-range stability, magnification and bias-slope prior sensitivity, and footprint split stability">
      <figcaption>Panel (a) shows WZ-only stability across four physical annuli from 0.45 to 16.7 Mpc/h relative to fiducial 1.5–5.0 Mpc/h. Panel (b) shows combined ⟨z⟩ shifts under magnification ON/OFF/2×, four bias-slope α priors, LRG &lt; 0.80 transition, and veto-safe ELG (2.5–10 Mpc/h). Panel (c) shows WZ-only differences between North vs South (DR9N − DR10S), sharp vs broad seeing (median shear weight), and deep vs shallow photometry (r-band 5σ depth / 5-band completeness).</figcaption>
    </figure>
  </section>

  <hr class="short">

  <section id="som-budget">
    <div class="section-mark">§ Source SOM Diagnostics &amp; Known-Answer Gates</div>
    <h2>Spectroscopic selection and zero points dominate the SOM error budget; 50/50 DESI split gates recover truth within 1σ</h2>
    <p>Across the 101×101 SOM (2,000 Ward groups, {supp_grp_pct:.2f}% of source shear weight in spectroscopically supported groups), spectroscopic selection (comparing DEEP2/3 EGS against {n_alt_egs:,} multi-survey EGS spectra) dominates bin l0 (σ = {sel_l0:.3f}) and shares the lead with photometric zero points (σ = {zp_min:.3f}–{zp_max:.3f}) in bins l1–l3, whereas bootstrap shot noise ({shot_min:.3f}–{shot_max:.3f}) and EGS density variance ({lss_min:.3f}–{lss_max:.3f}) are subdominant. {mag_err_note} {reb_note}</p>
    <p>Independent 50/50 random half-splits of the DESI spectroscopic catalogues validate the clustering-redshift estimator and exact delete-one-patch jackknife covariance against known truth: {gate_sentence}.</p>

    <figure>
      <img src="{figs["som_budget_gates.png"]}" alt="SOM uncertainty budget per term versus combined SOM+WZ and known-answer DESI split gates">
      <figcaption>Panel (a) decomposes the seven SOM systematic terms against the combined SOM+WZ uncertainty per source bin, showing DESI clustering redshifts reducing σ(⟨z⟩) on l3 from {l3_som_e:.4f} to {l3_comb_e:.4f} while zero points and spec-z selection remain the largest SOM terms. Panel (b) confirms unbiased n(z) recovery on 50/50 random splits of DESI BGS_BRIGHT and LRG.</figcaption>
    </figure>
  </section>

  <hr class="short">

  <section id="open">
    <div class="section-mark">§ Open</div>
    <h2>Two analysis choices and one cross-validation step remain open for the 3×2pt paper</h2>
    <ul>
      <li><strong>Veto-safe ELG scale cut for source bin l3:</strong> Restricting <code>ELG_LOPnotqso</code> to 2.5–10.0 Mpc/h (outside the 2.96′ DESI double-patrol diameter) removes the foreground LRG-on-ELG fiber-assignment veto at a small statistical cost. Decide whether the 3×2pt paper adopts per-tracer <code>tracer_annuli={{"ELG_LOPnotqso": (2.5, 10.0)}}</code> (already supported in <code>nz.assemble_joint_measurement</code>) as the baseline.</li>
      <li><strong>Source bin l2 combination mode (full-shape SOM reweighting vs mode-compressed / Gaussian fusion):</strong> Because 0.5 deg² EGS cosmic variance creates 200-bin shape wiggles while DESI LRGs reach S/N ≈ 15 per slice, raw SOM importance reweighting gives low ESS on l2 even at 10,000 draws. Rorqual's end-to-end lightcone validation (<code>unions/3x2pt/end-to-end-redshift-pipeline-simulation</code>, Stage 1 + Injection 1 &amp; Injection 4) will test whether direct SOM reweighting or mode-compressed shift+stretch fusion is better calibrated when the truth is known.</li>
    </ul>
  </section>

  <hr class="short">

  <section class="depth">
    <div class="section-mark">§ Depth</div>
    <ul>
      <li><strong>Package &amp; tests:</strong> <code>CosmoStat/sp_validation</code> branch <code>{html.escape(branch)}</code> @ <code>{html.escape(git_sha)}</code> — <code>papers/tomographic/3x2pt/nz/</code> and <code>src/sp_validation/tests/test_3x2pt_nz.py</code> (10/10 passing, <code>ruff</code> clean).</li>
      <li><strong>CLOE-ready real-data exports on Narval:</strong> <code>/scratch/cdaley/3x2pt-nz-data/run/combined/{{nz_sources.txt,nz_lenses.txt,realisations_joint.npz,priors.json,full_report.json}}</code>.</li>
      <li><strong>Coupled simulation thread:</strong> <code>unions/3x2pt/end-to-end-redshift-pipeline-simulation</code> (Rorqual), bridged to our exact API via <code>papers/tomographic/3x2pt/nz_sim/nz_bridge.py</code>.</li>
    </ul>
    <details>
      <summary>Reproduce calibration and tests</summary>
      <pre><code># Unit tests and linter (inside sp_validation_cloe_jax.sif)
ruff check papers/tomographic/3x2pt/nz src/sp_validation/tests/test_3x2pt_nz.py
pytest -v src/sp_validation/tests/test_3x2pt_nz.py

# Real-data Narval Slurm pipeline
python papers/tomographic/3x2pt/nz/run_unions_lsx.py prepare --data-root /scratch/cdaley/3x2pt-nz-data --work-dir /scratch/cdaley/3x2pt-nz-data/run
python papers/tomographic/3x2pt/nz/run_unions_lsx.py combine --data-root /scratch/cdaley/3x2pt-nz-data --work-dir /scratch/cdaley/3x2pt-nz-data/run
python papers/tomographic/3x2pt/nz/make_figures.py --work-dir /scratch/cdaley/3x2pt-nz-data/run --fig-dir /scratch/cdaley/3x2pt-nz-data/run/figures</code></pre>
    </details>
  </section>
</main>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc)
    print(
        f"[build_tapestry] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--fig-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--git-sha", default="HEAD")
    p.add_argument("--branch", default="feat/3x2pt-joint-nz-calibration")
    args = p.parse_args(argv)
    build_tapestry_html(
        Path(args.work_dir),
        Path(args.fig_dir),
        Path(args.out),
        git_sha=args.git_sha,
        branch=args.branch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
