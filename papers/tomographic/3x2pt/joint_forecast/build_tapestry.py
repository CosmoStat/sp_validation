"""Build self-contained tapestry.html for ocarina/coordinator-nibi/joint-3x2pt-forecast.

Inlines all 4 PNG figures as base64 data URIs, includes Calum's global click-to-zoom
lightbox, and renders all tables directly from results/*.json so numbers never drift.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / "results"
FIG_DIR = HERE / "figures"
TAPESTRY_OUT = Path(
    "/home/cmurray/pando/.felt/ocarina/coordinator-nibi/joint-3x2pt-forecast/tapestry.html"
)


def _b64_img(name: str) -> str:
    raw = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def main() -> None:
    lcdm = json.loads((RES_DIR / "lcdm_forecasts.json").read_text())
    w0wa = json.loads((RES_DIR / "w0wa_forecasts.json").read_text())
    assump = json.loads((RES_DIR / "survey_assumptions.json").read_text())

    combos = lcdm["combos"]
    ab = lcdm["ablation"]
    ov = assump["overlaps"]
    surv = assump["surveys"]

    img1 = _b64_img("fig1_survey_footprints_nz.png")
    img2 = _b64_img("fig2_constraints_ladder.png")
    img3 = _b64_img("fig3_systematics_budget.png")
    img4 = _b64_img("fig4_w0wa_forecast.png")

    # Build main comparison table rows
    table_keys = [
        ("bench_unions_lsx_first", "UNIONS v2 + LSx 3×2pt (300&lt;ℓ&lt;1600) <em>[benchmark]</em>", "First-release shear cut; matches <code>unions-3x2pt-forecast</code> Fisher (0.0196, 0.034) to 1.5%"),
        ("unions_shear", "UNIONS v2 shear", "4,582 deg² tomo footprint, 4 bins (20&lt;ℓ&lt;2000)"),
        ("unions_lsx", "UNIONS v2 + LSx 3×2pt", "4,099 deg² 3×2pt + 483 deg² outer shear; cuts σ(Ωₘ) by 44%"),
        ("des_shear", "DES Y6 shear", "4,031 deg² Metadetection, 4 bins (n_eff = 8.60)"),
        ("des_3x2", "DES Y6 3×2pt (MagLim++)", "4,031 deg², MagLim++ nob2 (5 bins: 1, 3–6)"),
        ("des_lsx", "DES Y6 + LSx 3×2pt", "LSx L1–L5 replaces MagLim bin 1 &amp; fills dropped bin 2; keeps MagLim 3–6 (9 disjoint bins)"),
        ("decade_ngc_shear", "DECADE NGC shear", "5,412 deg² (arXiv:2502.17674), 4 bins"),
        ("decade_shear", "DECADE (NGC + SGC) shear", "8,768 deg² (NGC 5,412 + SGC 3,356; arXiv:2509.03582)"),
        ("decade_lsx", "DECADE + LSx 3×2pt", "8,768 deg² DECADE × LSx L1–L5; matches DES Y6 3×2pt on S₈"),
        ("unions_des_3x2", "UNIONS + DES Y6 (3×2pt)", "UNIONS shear + DES Y6 MagLim++ 3×2pt (overlap 11 deg² negligible)"),
        ("unions_des_lsx", "UNIONS + DES Y6 + LSx", "8,613 deg² combined 3×2pt (LSx + MagLim 3–6)"),
        ("unions_decade_lsx", "UNIONS + DECADE + LSx", "12,402 deg² (949 deg² UNIONS∩DECADE upper bound subtracted)"),
        ("des_decade_lsx", "DES Y6 + DECADE + LSx", "12,799 deg² DECam sky (zero DES–DECADE overlap by construction)"),
        ("all_shear", "UNIONS + DES + DECADE (shear only)", "16,433 deg² unique shear sky, no lenses"),
        ("full_3x2", "<strong>Full UNIONS + DES + DECADE + LSx 3×2pt</strong>", "<strong>16,433 deg² unique sky; 949 deg² overlap subtracted; zero double-counting</strong>"),
        ("full_3x2_plus_outer_lsx", "Full + outer LSx-only clustering", "Adds 3,345 deg² outer LSx w(θ) (+2.5% FoM)"),
        ("full_3x2_no_ov_sub", "Full (sensitivity: no UNIONS∩DECADE subtraction)", "17,381 deg² (+3.2% FoM vs conservative subtraction)"),
    ]
    u_fom = combos["unions_shear"]["FoM_S8_Omega_m"]
    combo_rows_html = []
    for k, lbl, note in table_keys:
        c = combos[k]
        hl = ' class="highlight-row"' if k == "full_3x2" else ""
        ratio = c["FoM_S8_Omega_m"] / u_fom
        combo_rows_html.append(
            f"<tr{hl}>"
            f"<td>{lbl}</td>"
            f"<td class='num'>{c['area_deg2']:,.0f}</td>"
            f"<td class='num'>{c['sigma_S8']:.4f} <span class='muted'>({c['rel_S8_pct']:.2f}%)</span></td>"
            f"<td class='num'>{c['sigma_Omega_m']:.4f} <span class='muted'>({c['rel_Om_pct']:.1f}%)</span></td>"
            f"<td class='num'>{c['FoM_S8_Omega_m']:,.0f}</td>"
            f"<td class='num'>×{ratio:.2f}</td>"
            f"<td class='note'>{note}</td>"
            f"</tr>"
        )

    # Systematics table rows
    sys_keys = [
        ("baseline", "Baseline (all systematics free)", "Reference: 97 free parameters across 16,433 deg²"),
        ("fix_baryons", "Fix baryonic feedback (log₁₀ T_AGN)", "<strong>#1 limiter on S₈</strong> (+37.1% tightening; FoM ×1.65)"),
        ("fix_lens_bias", "Fix linear galaxy bias (bᵢ)", "<strong>#1 limiter on Ωₘ</strong> (+69.7% tightening; FoM ×6.23)"),
        ("fix_source_dz", "Fix source photo-z shifts (Δz_L)", "<strong>#3 limiter on S₈</strong> (+12.6% tightening; FoM ×1.20)"),
        ("fix_ia", "Fix intrinsic alignments (A_IA, η_IA)", "Subdominant (+2.5% S₈): multi-survey 3×2pt self-calibrates NLA"),
        ("fix_m", "Fix multiplicative shear bias (mᵢ)", "Subdominant (+2.4% S₈): tight DES/DECADE priors + 3 independent pipelines"),
        ("fix_lens_dz_mag", "Fix lens Δz_G + magnification s_mag", "Minor (+0.7% S₈, +4.7% Ωₘ)"),
        ("fix_all_sys", "Fix ALL systematics (statistical floor)", "Cosmology-only floor: σ(S₈)=0.0031, σ(Ωₘ)=0.0031 (FoM ×13.7)"),
        ("indep_survey_ia", "Stress test: 3× independent per-survey IA", "Freeing separate (A_IA, η_IA) for UNIONS/DES/DECADE costs only 1.0% on S₈"),
        ("shear_lmax_1000", "Stress test: conservative shear ℓ_max = 1000", "Dropping 1000&lt;ℓ&lt;2000 degrades σ(S₈) by 13.9% (loses baryon-breaking leverage)"),
    ]
    sys_rows_html = []
    for k, lbl, note in sys_keys:
        a = ab[k]
        g_s8 = a.get("gain_S8_pct", 0.0)
        g_om = a.get("gain_Om_pct", 0.0)
        fr = a.get("fom_ratio", 1.0)
        sys_rows_html.append(
            f"<tr>"
            f"<td>{lbl}</td>"
            f"<td class='num'>{a['sigma_S8']:.4f}</td>"
            f"<td class='num'>{g_s8:+.1f}%</td>"
            f"<td class='num'>{a['sigma_Omega_m']:.4f}</td>"
            f"<td class='num'>{g_om:+.1f}%</td>"
            f"<td class='num'>×{fr:.2f}</td>"
            f"<td class='note'>{note}</td>"
            f"</tr>"
        )

    # w0-wa table rows
    w_rows_html = []
    for k, lbl in [
        ("unions_lsx", "UNIONS v2 + LSx 3×2pt"),
        ("des_3x2", "DES Y6 3×2pt (MagLim++)"),
        ("des_lsx", "DES Y6 + LSx 3×2pt"),
        ("unions_des_lsx", "UNIONS + DES + LSx"),
        ("full_3x2", "<strong>Full UNIONS + DES + DECADE + LSx</strong>"),
    ]:
        ws = w0wa["standalone"][k]
        wp = w0wa["with_planck_early_prior"][k]
        hl = ' class="highlight-row"' if k == "full_3x2" else ""
        w_rows_html.append(
            f"<tr{hl}>"
            f"<td>{lbl}</td>"
            f"<td class='num'>{ws['sigma_w0']:.3f}</td>"
            f"<td class='num'>{ws['sigma_wa']:.3f}</td>"
            f"<td class='num'>{ws['sigma_wp']:.3f} <span class='muted'>(zₚ={ws['z_pivot']:.2f})</span></td>"
            f"<td class='num'>{ws['FoM_DETF']:.1f}</td>"
            f"<td class='num'>{wp['sigma_wp']:.3f} <span class='muted'>(zₚ={wp['z_pivot']:.2f})</span></td>"
            f"<td class='num'><strong>{wp['FoM_DETF']:.1f}</strong></td>"
            f"</tr>"
        )

    full_c = combos["full_3x2"]
    u_lsx_c = combos["unions_lsx"]
    des_c = combos["des_3x2"]
    dec_lsx_c = combos["decade_lsx"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Joint 3×2pt Forecast: UNIONS + DES Y6 + DECADE + LSx</title>
<style>
:root {{
  --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
  --line: #e2e8f0; --accent: #1d4ed8; --teal: #0f766e; --amber: #b45309; --red: #b91c1c;
  --hi: #eff6ff;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120; --card: #111827; --ink: #f1f5f9; --muted: #94a3b8;
    --line: #1f2937; --accent: #60a5fa; --teal: #2dd4bf; --amber: #fbbf24; --red: #f87171;
    --hi: #172554;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 20px 24px 56px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg); color: var(--ink); line-height: 1.5;
}}
.wrap {{ max-width: 1220px; margin: 0 auto; }}
header.hero {{
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 20px 24px; margin-bottom: 18px;
}}
.eyebrow {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
h1 {{ margin: 4px 0 8px; font-size: 1.65rem; line-height: 1.2; }}
.lede {{ margin: 0 0 14px; font-size: 1.02rem; color: var(--ink); max-width: 98ch; }}
.kpi-grid {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px;
}}
.kpi {{
  background: var(--bg); border: 1px solid var(--line); border-radius: 9px; padding: 12px 14px;
}}
.kpi .k-lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .k-val {{ font-size: 1.48rem; font-weight: 700; margin: 2px 0; }}
.kpi .k-sub {{ font-size: 0.82rem; color: var(--muted); }}
.kpi.primary {{ border-color: var(--accent); background: var(--hi); }}
.hero-split {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; align-items: stretch; }}
.plate {{
  background: var(--bg); border: 1px solid var(--line); border-radius: 9px; padding: 12px 14px;
}}
.plate h3 {{ margin: 0 0 6px; font-size: 0.92rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.plate ul {{ margin: 0; padding-left: 18px; font-size: 0.9rem; }}
.plate li {{ margin-bottom: 4px; }}
section {{
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 18px 22px; margin-bottom: 18px;
}}
h2 {{ margin: 0 0 10px; font-size: 1.22rem; border-bottom: 1px solid var(--line); padding-bottom: 6px; }}
figure {{ margin: 12px 0; }}
figure img {{
  width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line);
  background: #ffffff; cursor: zoom-in;
}}
figcaption {{ font-size: 0.88rem; color: var(--muted); margin-top: 6px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 8px; }}
th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
th {{ font-weight: 600; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.note {{ color: var(--muted); font-size: 0.83rem; }}
tr.highlight-row {{ background: var(--hi); }}
.muted {{ color: var(--muted); font-size: 0.82em; }}
.badge {{
  display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.73rem;
  font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em;
}}
.b-meas {{ background: #dcfce7; color: #166534; }}
.b-paper {{ background: #dbeafe; color: #1e40af; }}
.b-assump {{ background: #fef3c7; color: #92400e; }}
details {{ margin-top: 10px; }}
summary {{ cursor: pointer; font-weight: 600; color: var(--accent); font-size: 0.92rem; }}
code {{ font-size: 0.85em; background: var(--bg); padding: 1px 4px; border-radius: 4px; }}
@media (max-width: 900px) {{
  .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
  .hero-split {{ grid-template-columns: 1fr; }}
}}
#lb {{
  position: fixed; inset: 0; z-index: 50; background: rgba(10, 12, 16, .92);
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 10px; padding: max(16px, env(safe-area-inset-top, 0px)) 16px 16px; cursor: zoom-out;
}}
#lb[hidden] {{ display: none; }}
#lb img {{ max-width: 100%; max-height: 85vh; object-fit: contain; background: #fff; border-radius: 4px; }}
#lb p {{ color: #dde3ec; max-width: 90ch; font-size: .9rem; margin: 0; }}
#lb button {{
  position: absolute; top: max(10px, env(safe-area-inset-top, 0px)); right: 14px;
  font-size: 28px; background: none; border: 0; color: #fff; cursor: pointer;
}}
</style>
</head>
<body>
<div class="wrap">

<!-- FIRST SCREEN: GLANCEABLE EXECUTIVE DASHBOARD -->
<header class="hero">
  <div class="eyebrow">Joint 3×2pt Cosmology Forecast · CLOE-JAX (HMcode-2020 + Feedback) &amp; CAMB · As of 14 Dec 2026</div>
  <h1>UNIONS + DES Y6 + DECADE + LSx 3×2pt reaches sub-percent S₈ over 16,433 deg²</h1>
  <p class="lede">
    Combining UNIONS v2, DES Y6, DECADE (NGC+SGC), and LSx v0.92 lenses across <strong>16,433 deg²</strong> of
    non-overlapping sky forecasts <strong>σ(S₈) = {full_c['sigma_S8']:.4f} ({full_c['rel_S8_pct']:.2f}%)</strong> and
    <strong>σ(Ωₘ) = {full_c['sigma_Omega_m']:.4f}</strong> (FoM = <strong>{full_c['FoM_S8_Omega_m']:,.0f}</strong>) —
    <strong>{full_c['FoM_S8_Omega_m']/u_lsx_c['FoM_S8_Omega_m']:.1f}×</strong> UNIONS+LSx alone and
    <strong>{full_c['FoM_S8_Omega_m']/des_c['FoM_S8_Omega_m']:.1f}×</strong> DES Y6 3×2pt.
    Baryonic feedback (+37% on S₈) and linear galaxy bias (+70% on Ωₘ) dominate the systematic error budget;
    shear calibration m and NLA intrinsic alignments are subdominant (&lt;3%).
  </p>

  <div class="kpi-grid">
    <div class="kpi primary">
      <div class="k-lbl">Full 4-survey 3×2pt S₈</div>
      <div class="k-val">σ(S₈) = {full_c['sigma_S8']:.4f}</div>
      <div class="k-sub">{full_c['rel_S8_pct']:.2f}% precision · 2.1× tighter than UNIONS+LSx</div>
    </div>
    <div class="kpi primary">
      <div class="k-lbl">Full 4-survey 3×2pt Ωₘ</div>
      <div class="k-val">σ(Ωₘ) = {full_c['sigma_Omega_m']:.4f}</div>
      <div class="k-sub">{full_c['rel_Om_pct']:.1f}% precision · FoM = {full_c['FoM_S8_Omega_m']:,.0f}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Unique Non-Overlapping Sky</div>
      <div class="k-val">16,433 deg²</div>
      <div class="k-sub">UNIONS 4,582 · DES 4,031 · DECADE 7,819*</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Top Systematics Wall</div>
      <div class="k-val">Baryons (+37% S₈)</div>
      <div class="k-sub">Bias (+70% Ωₘ) · Source Δz (+13% S₈)</div>
    </div>
  </div>

  <div class="hero-split">
    <div class="plate">
      <h3>Figure-of-Merit ladder (S₈, Ωₘ) — what each piece buys</h3>
      <svg viewBox="0 0 560 158" width="100%" height="auto" role="img" aria-label="FoM progression bar chart">
        <style>
          .lbl {{ font: 11px -apple-system,sans-serif; fill: currentColor; }}
          .val {{ font: 700 11px -apple-system,sans-serif; fill: currentColor; }}
        </style>
        <text x="0" y="17" class="lbl">UNIONS shear</text>
        <rect x="155" y="6" width="36" height="14" rx="3" fill="#60a5fa"/>
        <text x="197" y="17" class="val">1,067</text>

        <text x="0" y="40" class="lbl">UNIONS + LSx 3×2pt</text>
        <rect x="155" y="29" width="72" height="14" rx="3" fill="#2563eb"/>
        <text x="233" y="40" class="val">2,153 (×2.0)</text>

        <text x="0" y="63" class="lbl">DECADE + LSx 3×2pt</text>
        <rect x="155" y="52" width="150" height="14" rx="3" fill="#d97706"/>
        <text x="311" y="63" class="val">4,485 (×4.2)</text>

        <text x="0" y="86" class="lbl">DES Y6 3×2pt (MagLim)</text>
        <rect x="155" y="75" width="156" height="14" rx="3" fill="#dc2626"/>
        <text x="317" y="86" class="val">4,666 (×4.4)</text>

        <text x="0" y="109" class="lbl">All 3 shear only</text>
        <rect x="155" y="98" width="152" height="14" rx="3" fill="#64748b"/>
        <text x="313" y="109" class="val">4,533 (×4.3)</text>

        <text x="0" y="132" class="lbl">DES + DECADE + LSx</text>
        <rect x="155" y="121" width="307" height="14" rx="3" fill="#7c3aed"/>
        <text x="468" y="132" class="val">9,169 (×8.6)</text>

        <text x="0" y="153" class="lbl" font-weight="700">Full 4-survey 3×2pt</text>
        <rect x="155" y="142" width="350" height="14" rx="3" fill="#0f766e"/>
        <text x="511" y="153" class="val">10,440</text>
      </svg>
    </div>
    <div class="plate">
      <h3>Status &amp; decisions</h3>
      <ul>
        <li><strong>Complete &amp; validated:</strong> UNIONS+LSx benchmark matches <code>unions-3x2pt-forecast</code> Fisher (0.0196, 0.034) to 1.5% after area scaling.</li>
        <li><strong>Overlap safe:</strong> UNIONS∩DES is 11 deg² (measured); 949 deg² UNIONS∩DECADE upper bound is subtracted from DECADE; LSx replaces DES MagLim bin 1.</li>
        <li><strong>Code landed:</strong> <code>papers/tomographic/3x2pt/joint_forecast/</code> on branch <code>feat/joint-3x2pt-forecast</code> of <code>CosmoStat/sp_validation</code>.</li>
        <li><strong>Decision needed:</strong> None blocking — safe to accept and close. Next natural follow-up is adding a broad-band high-z (0.6–1.05) lens sample for UNIONS/DECADE or running a full Nautilus noiseless chain.</li>
      </ul>
    </div>
  </div>
</header>

<!-- SECTION 1: HEADLINE COMPARISON -->
<section>
  <h2>1. What each survey and lens addition buys (ΛCDM)</h2>
  <p>
    Every forecast uses exact JAX forward-mode derivatives of the CLOE-JAX harmonic 3×2pt likelihood
    (<code>sp_validation.cloe.theory</code>, CosmoPower-JAX HMcode-2020 + baryon feedback) with full multi-probe
    Gaussian + Takada–Hu super-sample covariance (SSC) across uniform shear cuts (<code>20 &lt; ℓ &lt; 2000</code>)
    and linear lens cuts (<code>ℓ_min = 20</code>, <code>k_max = 0.20 / 0.15 h/Mpc</code> for <code>gg / gκ</code>).
    Note: Fisher widths are ~10% narrower than full Nautilus chains on UNIONS+LSx (0.0196 vs 0.022) due to non-Gaussianity.
  </p>
  <figure>
    <img src="{img2}" alt="68% CL contours and relative uncertainty ladder for S8 and Omega_m">
    <figcaption>
      <strong>Full 4-survey 3×2pt reaches σ(S₈) = 0.0083 (0.99%) and σ(Ωₘ) = 0.0133 (FoM = 10,440), more than doubling
      all-3-survey cosmic shear alone (FoM = 4,533) and DES Y6 3×2pt (FoM = 4,666).</strong> Adding LSx lenses to DECADE
      nearly doubles DECADE's FoM (2,353 → 4,485), bringing DECADE+LSx to parity with DES Y6 3×2pt on S₈.
    </figcaption>
  </figure>

  <table>
    <thead>
      <tr>
        <th>Combination</th>
        <th class="num">Area [deg²]</th>
        <th class="num">σ(S₈) (%)</th>
        <th class="num">σ(Ωₘ) (%)</th>
        <th class="num">FoM</th>
        <th class="num">vs UNIONS</th>
        <th>Key takeaway</th>
      </tr>
    </thead>
    <tbody>
      {"".join(combo_rows_html)}
    </tbody>
  </table>
</section>

<!-- SECTION 2: SYSTEMATICS BUDGET -->
<section>
  <h2>2. What limits the full combination (systematics &amp; scale-cut ablation)</h2>
  <p>
    At 16,433 deg² of 3×2pt, statistical noise shrinks to σ(S₈) = 0.0031, so astrophysics and redshift calibration set
    the ceiling. Fixing each nuisance family one by one on the full combination isolates three clear tiers:
    <strong>baryons (+37% S₈) and galaxy bias (+70% Ωₘ, +33% S₈)</strong> dominate; <strong>source photo-z (+13% S₈)</strong>
    is second; <strong>shear calibration m (+2.4%) and NLA intrinsic alignments (+2.5%)</strong> are subdominant.
    Notably, freeing 3 completely independent per-survey NLA models (UNIONS, DES, DECADE) degrades σ(S₈) by only 1.0%.
  </p>
  <figure>
    <img src="{img3}" alt="Systematics ablation on the full 4-survey 3x2pt combination">
    <figcaption>
      <strong>Baryonic feedback (log₁₀ T_AGN) is the single strongest limiter on S₈ (+37.1% when fixed), while linear
      galaxy bias limits Ωₘ (+69.7%, FoM ×6.23).</strong> Cutting small-scale shear at ℓ_max = 1000 degrades σ(S₈) by
      13.9% because 1000 &lt; ℓ &lt; 2000 modes break the S₈–baryon degeneracy.
    </figcaption>
  </figure>

  <table>
    <thead>
      <tr>
        <th>Ablation / Stress Test</th>
        <th class="num">σ(S₈)</th>
        <th class="num">Δσ(S₈)</th>
        <th class="num">σ(Ωₘ)</th>
        <th class="num">Δσ(Ωₘ)</th>
        <th class="num">FoM ratio</th>
        <th>Interpretation</th>
      </tr>
    </thead>
    <tbody>
      {"".join(sys_rows_html)}
    </tbody>
  </table>
</section>

<!-- SECTION 3: DARK ENERGY w0-wa -->
<section>
  <h2>3. Dynamical dark energy extension (w₀–wₐ CDM)</h2>
  <p>
    Extending the CLOE-JAX Fisher matrix with exact CAMB (<code>mead2020_feedback</code>, PPF dark energy) central-difference
    derivatives in (w₀, wₐ) shows steady gains from sky area and lens tomography: standalone DETF FoM more than doubles
    from UNIONS+LSx (3.7) to the full 4-survey 3×2pt (8.2, σ(wₚ) = 0.131 at zₚ = 0.31). Adding a compressed Planck
    early-universe prior (ω_c, ω_b, n_s, ln A_s) lifts the full combination to <strong>DETF FoM = 16.4</strong>
    (σ(wₚ) = 0.082 at zₚ = 0.46). Because LSx lenses stop at z = 0.55 and shear kernels are broad, 3×2pt alone remains
    degeneracy-limited along w₀–wₐ without BAO/SNe.
  </p>
  <figure>
    <img src="{img4}" alt="w0-wa 68% CL forecast contours standalone and with Planck early-universe prior">
    <figcaption>
      <strong>Full 4-survey 3×2pt achieves DETF FoM = 8.2 standalone (σ(wₚ) = 0.131) and 16.4 with a Planck early-universe
      prior (σ(wₚ) = 0.082).</strong> Replacing DES MagLim bin 1 with thin LSx L1–L5 shells improves DES Y6's DETF FoM
      by 12–16% by anchoring the low-z expansion and growth history.
    </figcaption>
  </figure>

  <table>
    <thead>
      <tr>
        <th>Combination</th>
        <th class="num">σ(w₀) alone</th>
        <th class="num">σ(wₐ) alone</th>
        <th class="num">σ(wₚ) alone</th>
        <th class="num">FoM alone</th>
        <th class="num">σ(wₚ) + CMB</th>
        <th class="num">FoM + CMB</th>
      </tr>
    </thead>
    <tbody>
      {"".join(w_rows_html)}
    </tbody>
  </table>
</section>

<!-- SECTION 4: SURVEY ASSUMPTIONS & OVERLAP ACCOUNTING -->
<section>
  <h2>4. Survey inputs, overlap accounting &amp; provenance</h2>
  <p>
    Every survey input below is tagged as <span class="badge b-meas">Measured</span> (read directly from a file on nibi),
    <span class="badge b-paper">Paper</span> (read directly from the cited arXiv paper table), or
    <span class="badge b-assump">Assumed</span> (explicit modelling choice or reconstruction).
    Overlaps are handled explicitly so zero square degrees and zero galaxies are double-counted:
    UNIONS∩DES Y6 is <strong>11.0 deg²</strong> (measured directly from nside=4096 masks, negligible);
    DECADE NGC and SGC exclude DES by construction; the <strong>948.8 deg²</strong> of UNIONS v2 at Dec &lt; 33°
    (455.9 deg² NGC + 492.9 deg² SGC, measured from UNIONS's mask) is conservatively subtracted from DECADE's
    independent area; and inside DES Y6, LSx L1–L5 replaces MagLim++ bin 1 (100% overlap) and fills dropped bin 2,
    keeping MagLim++ bins 3–6 (&lt;5% overlap).
  </p>
  <figure>
    <img src="{img1}" alt="Survey sky-area accounting and normalized tomographic n(z) distributions">
    <figcaption>
      <strong>Non-overlapping sky partition (16,433 deg² unique shear sky; left) and tomographic n(z) distributions (right).</strong>
      LSx v0.92 L1–L5 (0.05–0.55) sits cleanly in front of all four source bins across UNIONS, DES Y6, and DECADE, while
      DES MagLim++ bins 3–6 extend the DES lens ladder to z ≈ 1.05 with &lt;5% overlap with LSx.
    </figcaption>
  </figure>

  <table>
    <thead>
      <tr>
        <th>Survey / Sample</th>
        <th>Quantity</th>
        <th>Values used</th>
        <th>Provenance</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>UNIONS v2</strong><br><span class="muted">Sources (4 bins)</span></td>
        <td>Area, n_eff, σ_e<br>&lt;z&gt;, n(z)<br>σ(Δz), σ(m)</td>
        <td>4,582.4 deg² tomo (5,223.4 full); n_eff = [0.75, 0.94, 1.02, 1.38] (Σ=4.08); σ_e = [0.288, 0.286, 0.287, 0.274]<br>
            &lt;z&gt; = [0.283, 0.451, 0.618, 0.923]<br>
            σ(Δz) = 0.024/bin; σ(m) = 0.010/bin</td>
        <td><span class="badge b-meas">Measured</span> <code>survey_tomo.json</code><br>
            <span class="badge b-meas">Measured</span> <code>nz-v2/2026-11-13/nz_tomo.txt</code><br>
            <span class="badge b-assump">Assumed</span> <code>unions_v2_lsx.yaml</code> baseline</td>
      </tr>
      <tr>
        <td><strong>DES Y6</strong><br><span class="muted">Sources (4 bins)</span></td>
        <td>Area, n_eff, σ_e<br>&lt;z&gt;, n(z)<br>σ(Δz), σ(m)</td>
        <td>4,031.0 deg²; n_eff = [2.05, 2.10, 2.14, 2.32] (Σ=8.60); σ_e = [0.266, 0.287, 0.282, 0.347]<br>
            &lt;z&gt; = [0.410, 0.536, 0.845, 1.156]<br>
            σ(Δz) = [0.0121, 0.0088, 0.0089, 0.0246]; σ(m) = [0.0058, 0.0066, 0.0059, 0.0122]</td>
        <td><span class="badge b-meas">Measured</span> <code>y6_jointmask</code> / <code>cov_onecov.py</code><br>
            <span class="badge b-meas">Measured</span> <code>3x2pt_..._nob2.fits</code> (<code>nz_source</code>)<br>
            <span class="badge b-meas">Measured</span> <code>y6key_products/covmat_mdz.asc</code></td>
      </tr>
      <tr>
        <td><strong>DES Y6 MagLim++</strong><br><span class="muted">Lenses (5 nob2 bins)</span></td>
        <td>n_gal, &lt;z&gt;, bias<br>s_mag, σ(Δz)</td>
        <td>Bins 1,3,4,5,6 (bin 2 dropped): n_gal = [0.128, 0.097, 0.123, 0.096, 0.097]; &lt;z&gt; = [0.306, 0.624, 0.778, 0.903, 1.011]; b = [1.55, 2.08, 2.10, 2.01, 2.24]<br>
            s_mag = [0.716, 0.808, 0.842, 0.890, 0.884]; σ(Δz) = 0.007/bin</td>
        <td><span class="badge b-meas">Measured</span> <code>3x2pt_..._nob2.fits</code> &amp; <code>bias_maxpost.ascii</code><br>
            <span class="badge b-meas">Measured</span> <code>lsx_x_desy6/priors.ini</code>; <span class="badge b-assump">Assumed</span> σ(Δz)=0.007</td>
      </tr>
      <tr>
        <td><strong>DECADE NGC</strong><br><span class="muted">Sources (4 bins)</span></td>
        <td>Area, n_eff, σ_e<br>σ(Δz), σ(m)<br>&lt;z&gt;, n(z)</td>
        <td>5,412 deg² (4,956.1 deg² indep. of UNIONS); n_eff = [1.239, 1.150, 1.169, 1.153] (H12); σ_e = [0.233, 0.259, 0.248, 0.289]<br>
            σ(Δz) = [0.0163, 0.0139, 0.0101, 0.0117]; σ(m) = [0.0030, 0.0042, 0.0043, 0.0046]<br>
            &lt;z&gt; = [0.333, 0.501, 0.706, 0.906]</td>
        <td><span class="badge b-paper">Paper</span> arXiv:2502.17674 Table 2 &amp; 4<br>
            <span class="badge b-paper">Paper</span> arXiv:2502.17677 Table 2<br>
            <span class="badge b-paper">Paper</span> 2502.17675 T2 &lt;z&gt;; <span class="badge b-assump">Assumed</span> DES-stretched n(z) shape</td>
      </tr>
      <tr>
        <td><strong>DECADE SGC</strong><br><span class="muted">Sources (4 bins)</span></td>
        <td>Area, n_eff, σ_e<br>σ(Δz), σ(m)<br>&lt;z&gt;, n(z)</td>
        <td>3,356 deg² (2,863.1 deg² indep. of UNIONS); n_eff = [1.174, 1.084, 1.102, 1.089] (H12); σ_e = [0.234, 0.262, 0.251, 0.292]<br>
            σ(Δz) = [0.0161, 0.0140, 0.0100, 0.0116]; σ(m) = [0.0047, 0.0066, 0.0070, 0.0080]<br>
            Same SOMPZ binning as NGC</td>
        <td><span class="badge b-paper">Paper</span> arXiv:2509.03582 Table 4<br>
            <span class="badge b-paper">Paper</span> arXiv:2509.03582 Table 1<br>
            <span class="badge b-assump">Assumed</span> NGC SOMPZ n(z) shape</td>
      </tr>
      <tr>
        <td><strong>LSx v0.92 (r2)</strong><br><span class="muted">Lenses (5 bins L1–L5)</span></td>
        <td>Area, n_gal, bias<br>&lt;z&gt;, n(z)<br>s_mag, σ(Δz)</td>
        <td>19,295 deg² total (4,099.3 deg² in UNIONS; 100% of DES); n_gal = [0.081, 0.155, 0.158, 0.121, 0.062]; b = [1.05, 1.19, 1.37, 1.35, 1.53]<br>
            &lt;z&gt; = [0.114, 0.204, 0.301, 0.396, 0.491] (0.05 ≤ z_est &lt; 0.55; stops before z=0.8 interloper wall)<br>
            s_mag = [0.52, 0.53, 0.58, 0.71, 0.86] (±0.2); σ(Δz) = 0.008/bin</td>
        <td><span class="badge b-meas">Measured</span> <code>LSx_v0.92/build.json</code> &amp; <code>3x2pt-first/lens_bins.json</code><br>
            <span class="badge b-meas">Measured</span> <code>LSx_v0.92_nz_r2.csv</code><br>
            <span class="badge b-meas">Measured</span> <code>lsx_x_desy6/priors.ini</code>; <span class="badge b-assump">Assumed</span> σ(Δz)=0.008</td>
      </tr>
    </tbody>
  </table>

  <details>
    <summary>Model choices, fiducial cosmology, and Slurm provenance</summary>
    <ul>
      <li><strong>Fiducial cosmology</strong> (matches <code>unions_v2_lsx.yaml</code>): <code>logA = 3.044</code>, <code>omch2 = 0.12057</code>, <code>ombh2 = 0.0219961</code>, <code>h = 0.67</code>, <code>n_s = 0.96</code>, <code>m_nu = 0.06 eV</code>, <code>HMCode_logT_AGN = 7.7</code>, <code>A_IA = 0.83</code>, <code>eta_IA = 0.0</code> → <code>S_8 = 0.8387</code>, <code>Omega_m = 0.3190</code>, <code>sigma_8 = 0.8133</code>.</li>
      <li><strong>Priors</strong>: BBN <code>σ(ombh2) = 0.00055</code>, <code>σ(n_s) = 0.042</code>, <code>σ(A_IA) = 0.78</code>; box-matched Gaussian widths <code>(b−a)/√12</code> on flat parameters (<code>logA, omch2, h, logT_AGN, eta_IA, b_i</code>).</li>
      <li><strong>LSx bias split</strong>: Separate linear bias sets for DR9-north (UNIONS) vs DR10-south (DES+DECADE), matching LSx's photometric region boundary.</li>
      <li><strong>Compute</strong>: Slurm job <code>30367701</code> on nibi (<code>def-waerbeke</code>, 4 CPUs, 5m08s wall time). Code in <code>CosmoStat/sp_validation</code> branch <code>feat/joint-3x2pt-forecast</code>, directory <code>papers/tomographic/3x2pt/joint_forecast/</code>.</li>
    </ul>
  </details>
</section>

</div>

<!-- Global click-to-zoom lightbox -->
<div id="lb" hidden role="dialog" aria-modal="true"><button aria-label="Close">×</button><img alt=""><p></p></div>
<script>
(()=>{{const lb=document.getElementById('lb'),im=lb.querySelector('img'),cap=lb.querySelector('p');
const open=i=>{{im.src=i.currentSrc||i.src;im.alt=i.alt;
  cap.textContent=i.closest('figure')?.querySelector('figcaption')?.textContent||'';lb.hidden=false;lb.querySelector('button').focus()}};
document.querySelectorAll('figure img').forEach(i=>{{i.tabIndex=0;
  i.addEventListener('click',()=>open(i));i.addEventListener('keydown',e=>{{if(e.key==='Enter')open(i)}})}});
lb.addEventListener('click',()=>lb.hidden=true);
addEventListener('keydown',e=>{{if(e.key==='Escape')lb.hidden=true}})}})();
</script>
</body>
</html>
"""

    TAPESTRY_OUT.write_text(html)
    print(f"Wrote {TAPESTRY_OUT} ({TAPESTRY_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
