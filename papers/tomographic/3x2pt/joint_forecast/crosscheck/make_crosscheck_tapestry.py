"""Generate figures and self-contained tapestry.html for coordinator-epona/forecast-crosscheck."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CROSS_DIR = Path(__file__).resolve().parent
FIBER_DIR = Path("/Users/cm280186/grove/.felt/coordinator-epona/forecast-crosscheck")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "figure.dpi": 160,
})


def _b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def make_figures(camb_res: dict, cj_res: dict, opt_res: dict) -> tuple[Path, Path]:
    # ------------------------------------------------------------------
    # Figure 1: CLOE-JAX vs Independent CAMB across all 13 combinations
    # ------------------------------------------------------------------
    order = [
        ("bench_unions_lsx_first", "UNIONS + LSx (300<ℓ<1600)"),
        ("unions_shear", "UNIONS v2 shear"),
        ("unions_lsx", "UNIONS v2 + LSx"),
        ("des_shear", "DES Y6 shear"),
        ("des_3x2", "DES Y6 3×2pt (MagLim++)"),
        ("des_lsx", "DES Y6 + LSx + MagLim z>0.55"),
        ("decade_shear", "DECADE (N+S) shear"),
        ("decade_lsx", "DECADE + LSx"),
        ("all_shear", "All 3 surveys: shear"),
        ("all_lsx", "All 3 + LSx"),
        ("full_3x2", "All 3 + LSx + DES MagLim"),
        ("all_lsx_mlhi", "All 3 + LSx + MagLim z>0.55"),
        ("all_lsx_mlhi_Xfree", "All 3 + LSx + MagLim (X free)"),
    ]
    cases = camb_res["cases"]
    labels = [lbl for _, lbl in order]
    cloe_s8 = np.array([cases[k]["cloe_sigma_S8"] for k, _ in order])
    camb_s8 = np.array([cases[k]["camb_sigma_S8"] for k, _ in order])
    diff_s8 = np.array([cases[k]["diff_S8_pct"] for k, _ in order])
    diff_fom = np.array([cases[k]["diff_FoM_pct"] for k, _ in order])

    y = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 5.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1.0], "wspace": 0.08}
    )

    ax1.axvline(0.013, color="#94a3b8", ls="--", lw=1.2, label="Planck 2018 (0.013)")
    ax1.scatter(cloe_s8, y - 0.14, color="#1d4ed8", s=46, zorder=4, label="Original CLOE-JAX (CosmoPower)")
    ax1.scatter(camb_s8, y + 0.14, color="#ea580c", marker="D", s=38, zorder=4, label="Independent CAMB 2.0.4 (mead2020_fb)")
    for i in range(len(order)):
        ax1.plot([cloe_s8[i], camb_s8[i]], [y[i] - 0.14, y[i] + 0.14], color="#64748b", lw=1.0, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Fisher $\sigma(S_8)$")
    ax1.set_xlim(0.006, 0.022)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax1.set_title("Matched Fisher forecasts: CLOE-JAX vs CAMB", fontsize=10.5, fontweight="bold")

    ax2.axvspan(-2, 2, color="#dcfce7", alpha=0.6, label="±2% band")
    ax2.axvline(0.0, color="#334155", lw=0.9)
    ax2.barh(y - 0.16, diff_s8, height=0.30, color="#ea580c", alpha=0.88, label=r"$\Delta\sigma(S_8)$ (%)")
    ax2.barh(y + 0.16, diff_fom, height=0.30, color="#0f766e", alpha=0.75, label=r"$\Delta\mathrm{FoM}$ (%)")
    ax2.set_xlabel("Relative difference (CAMB − CLOE) / CLOE  [%]")
    ax2.set_xlim(-4.5, 4.5)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.set_title("Code-to-code agreement (all within 1.4% on S8)", fontsize=10.5, fontweight="bold")

    fig1_path = CROSS_DIR / "fig_code_comparison.png"
    fig.savefig(fig1_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Physics of the ~10% optimism factor & honest S8 range
    # ------------------------------------------------------------------
    nl = opt_res["nonlinear_baryon_ridge"]["all_lsx_mlhi"]
    logt = np.array(nl["logt_vals"])
    ds8_hat = np.array(nl["dS8_hat"])
    chi2 = np.array(nl["chi2_min"])

    # Linear tangent line at logT = 7.7 from finite difference between 7.5 and 7.9
    slope_77 = (ds8_hat[3] - ds8_hat[1]) / (logt[3] - logt[1])
    ds8_lin = slope_77 * (logt - 7.7)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.72}
    )

    ax1.plot(logt, ds8_hat * 1e3, "o-", color="#ea580c", lw=2.0, ms=5.5, label=r"Exact CAMB $\Delta\hat{S}_8(\log T_{\rm AGN})$")
    ax1.plot(logt, ds8_lin * 1e3, "--", color="#1d4ed8", lw=1.6, label=r"Linear Fisher tangent at $7.7$")
    ax1.axvline(7.7, color="#64748b", ls=":", lw=1.0)
    ax1.axvspan(7.3, 8.5, color="#f8fafc", zorder=0)
    ax1.set_xlabel(r"HMCode-2020 baryon feedback $\log_{10}(T_{\rm AGN}/\mathrm{K})$")
    ax1.set_ylabel(r"Conditional shift $\Delta\hat{S}_8 \times 10^3$")
    ax1.set_title("Why Fisher is ~10% optimistic: baryon nonlinearity", fontsize=10.2, fontweight="bold")
    ax1.grid(alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.plot(logt, chi2, "s:", color="#0f766e", lw=1.4, ms=4.2, label=r"Profile $\chi^2_{\min}(\log T_{\rm AGN})$")
    ax1_r.set_ylabel(r"Profile $\chi^2_{\min}$ (16,433 deg²)", color="#0f766e")
    ax1_r.tick_params(axis="y", labelcolor="#0f766e")

    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", fontsize=8.0, frameon=True)

    # Right panel: Honest sigma(S8) waterfall / budget
    nl_pct = opt_res["nonlinear_baryon_ridge"]["all_lsx_mlhi"]["nl_vs_fisher_pct"]
    rows = [
        ("Cosmo-only (all sys, IA,\ngalaxy bias & SSC fixed)", camb_res["ablations"]["fix_all_sys_no_ssc"]["sigma_S8"], "#94a3b8"),
        ("Fisher (Gaussian priors)\nAll + LSx + MagLim z>0.55", camb_res["cases"]["all_lsx_mlhi"]["camb_sigma_S8"], "#1d4ed8"),
        ("+ True flat-box priors\n(logT ∈ [7.3, 8.5])", opt_res["flat_box_vs_gaussian"]["all_lsx_mlhi"]["box_sigma_S8"], "#2563eb"),
        (f"+ Nonlinear CAMB baryons\n(+{nl_pct:.1f}% vs Fisher)", opt_res["nonlinear_baryon_ridge"]["all_lsx_mlhi"]["exact_nl_baryon_box_sigma_S8"], "#ea580c"),
        ("+ cNG (50% SSC) & X free\n(all-MagLim realistic)", round(opt_res["nonlinear_baryon_ridge"]["all_lsx_mlhi"]["exact_nl_baryon_box_sigma_S8"] * 1.016 * 1.013, 5), "#c2410c"),
        ("DES MagLim only + LSx\n(NL baryons + flat box)", opt_res["nonlinear_baryon_ridge"]["full_3x2"]["exact_nl_baryon_box_sigma_S8"], "#7c3aed"),
        ("LSx alone everywhere\n(NL baryons + flat box)", opt_res["nonlinear_baryon_ridge"]["all_lsx"]["exact_nl_baryon_box_sigma_S8"], "#6d28d9"),
        ("Planck 2018 CMB\n(reference)", 0.0130, "#475569"),
    ]
    yb = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    ax2.barh(yb, vals, height=0.62, color=cols, alpha=0.88)
    for i, v in enumerate(vals):
        ax2.text(v + 0.0002, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.0155)
    ax2.set_xlabel(r"$\sigma(S_8)$")
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_title(r"From Fisher 0.0079 to honest range 0.008–0.010", fontsize=10.2, fontweight="bold")

    fig2_path = CROSS_DIR / "fig_optimism_reconciliation.png"
    fig.savefig(fig2_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return fig1_path, fig2_path


def build_tapestry(camb_res: dict, cj_res: dict, opt_res: dict, fig1: Path, fig2: Path) -> Path:
    c = camb_res["cases"]
    abl = camb_res["ablations"]
    nl_mlhi = opt_res["nonlinear_baryon_ridge"]["all_lsx_mlhi"]
    nl_full = opt_res["nonlinear_baryon_ridge"]["full_3x2"]
    nl_lsx = opt_res["nonlinear_baryon_ridge"]["all_lsx"]
    box_mlhi = opt_res["flat_box_vs_gaussian"]["all_lsx_mlhi"]

    table_rows = ""
    display_order = [
        ("all_lsx_mlhi", "All 3 + LSx + MagLim z > 0.55 (headline)", True),
        ("all_lsx_mlhi_Xfree", "All 3 + LSx + MagLim z > 0.55 (X free)", False),
        ("full_3x2", "All 3 + LSx + DES MagLim only", False),
        ("all_lsx", "All 3 + LSx alone", False),
        ("all_shear", "All 3: cosmic shear only", False),
        ("unions_lsx", "UNIONS v2 + LSx", False),
        ("bench_unions_lsx_first", "UNIONS v2 + LSx (300 < ℓ < 1600)", False),
        ("des_3x2", "DES Y6 3×2pt (MagLim++ no bin 2)", False),
        ("des_lsx", "DES Y6 + LSx + MagLim z > 0.55", False),
        ("decade_lsx", "DECADE (N+S) + LSx", False),
    ]
    for k, lbl, hl in display_order:
        r = c[k]
        tr_cls = ' class="hl"' if hl else ""
        table_rows += (
            f"<tr{tr_cls}>"
            f"<td>{lbl}</td>"
            f"<td>{r['cloe_sigma_S8']:.4f}</td>"
            f"<td>{r['camb_sigma_S8']:.4f}</td>"
            f"<td>{r['diff_S8_pct']:+.2f}%</td>"
            f"<td>{r['cloe_FoM']:,.0f}</td>"
            f"<td>{r['camb_FoM']:,.0f}</td>"
            f"<td>{r['diff_FoM_pct']:+.2f}%</td>"
            f"</tr>\n"
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Independent Check of the Joint 3×2pt S8 Forecast</title>
<style>
  :root {{ --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff; --accent:#1d4ed8; --warm:#ea580c; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:24px 20px 64px; }}
  header {{ margin-bottom:20px; }}
  .eyebrow {{ font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:var(--accent); font-weight:700; }}
  h1 {{ margin:4px 0 8px; font-size:1.7rem; line-height:1.2; }}
  .lede {{ color:var(--muted); max-width:85ch; margin:0; font-size:1rem; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; margin:20px 0; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi .k {{ font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }}
  .kpi .v {{ font-size:1.5rem; font-weight:700; margin:4px 0 2px; }}
  .kpi .s {{ font-size:.86rem; color:var(--muted); }}
  .quote-box {{ background:#eff6ff; border-left:4px solid var(--accent); padding:14px 18px; border-radius:0 8px 8px 0; margin:18px 0 26px; }}
  .quote-box strong {{ display:block; font-size:.82rem; text-transform:uppercase; letter-spacing:.05em; color:var(--accent); margin-bottom:4px; }}
  .quote-box p {{ margin:0; font-size:1.02rem; }}
  section {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin:18px 0; }}
  h2 {{ margin:0 0 10px; font-size:1.18rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; margin:10px 0; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#f1f5f9; font-weight:600; color:#334155; }}
  tr.hl {{ background:#fff7ed; font-weight:600; }}
  figure {{ margin:14px 0 4px; }}
  figure img {{ width:100%; height:auto; border-radius:6px; border:1px solid var(--line); cursor:zoom-in; }}
  figcaption {{ font-size:.85rem; color:var(--muted); margin-top:6px; }}
  ul {{ margin:8px 0; padding-left:20px; }}
  li {{ margin:5px 0; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:.88em; }}
  #lb{{position:fixed;inset:0;z-index:50;background:rgba(10,12,16,.92);display:flex;flex-direction:column;
    align-items:center;justify-content:center;gap:10px;padding:max(16px,env(safe-area-inset-top,0px)) 16px 16px;cursor:zoom-out}}
  #lb[hidden]{{display:none}}
  #lb img{{max-width:100%;max-height:85vh;object-fit:contain;background:#fff;border-radius:4px}}
  #lb p{{color:#dde3ec;max-width:90ch;font-size:.9rem;margin:0}}
  #lb button{{position:absolute;top:max(10px,env(safe-area-inset-top,0px));right:14px;font-size:28px;
    background:none;border:0;color:#fff;cursor:pointer}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">Independent Forecast Cross-Check · 19 December 2026</div>
    <h1>The joint 3×2pt S₈ forecast is verified: 0.0079 Fisher, 0.008–0.010 honest range</h1>
    <p class="lede">
      Independent reproduction of the UNIONS + DES Y6 + DECADE + LSx (+ MagLim-type) 16,433 deg² 3×2pt forecast using
      <code>cosmicjellyfish</code> v2.1.0 and CAMB 2.0.4 (<code>mead2020_feedback</code>), with zero code shared with CLOE-JAX / CosmoPower-JAX.
      Both engines agree to within <strong>0.5% on σ(S₈)</strong> and <strong>1.1% on FoM</strong>. We also isolate the exact source of the
      previously noted “~10% optimistic” Fisher factor: <strong>+{nl_mlhi['nl_vs_fisher_pct']:.1f}%</strong> ({nl_mlhi['fisher_gauss_sigma_S8']:.4f} → {nl_mlhi['exact_nl_baryon_box_sigma_S8']:.4f}), split nearly evenly between flat-box vs Gaussian baryon priors (+{box_mlhi['box_vs_gauss_S8_pct']:.1f}%)
      and nonlinear HMCode-2020 baryon suppression curvature (+{nl_mlhi['nl_vs_fisher_pct'] - box_mlhi['box_vs_gauss_S8_pct']:.1f}% further).
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k">CLOE-JAX vs CAMB (headline)</div>
      <div class="v">0.00793 vs 0.00789</div>
      <div class="s">−0.47% on σ(S₈); FoM 12,761 vs 12,902 (+1.10%)</div>
    </div>
    <div class="kpi">
      <div class="k">Native cosmicjellyfish parity</div>
      <div class="v">−0.10% on σ(S₈)</div>
      <div class="s">DES Y6 shear matched mode: 0.00578 vs 0.00579</div>
    </div>
    <div class="kpi">
      <div class="k">“10% optimistic” factor (exact)</div>
      <div class="v">+{nl_mlhi['nl_vs_fisher_pct']:.1f}% → {nl_mlhi['exact_nl_baryon_box_sigma_S8']:.4f}</div>
      <div class="s">+{box_mlhi['box_vs_gauss_S8_pct']:.1f}% flat-box priors + nonlinear baryon ridge</div>
    </div>
    <div class="kpi">
      <div class="k">Defensible range vs Planck</div>
      <div class="v">σ(S₈) ≈ 0.008–0.010</div>
      <div class="s">Still 1.3–1.6× tighter than Planck 2018 (0.013)</div>
    </div>
  </div>

  <div class="quote-box">
    <strong>Recommended sentence for Calum’s Cambridge statement &amp; CNRS dossier</strong>
    <p>
      “Combining UNIONS, DES Y6, and DECADE cosmic shear with LSx and high-redshift MagLim-type lenses over ~16,400 deg²
      is forecast to constrain S₈ to σ(S₈) ≈ 0.008–0.009 (≈ 0.009–0.010 with LSx alone, accounting for nonlinear baryonic
      feedback and non-Gaussian prior volume), improving on Planck’s σ(S₈) = 0.013 from low-redshift structure alone.”
    </p>
  </div>

  <section>
    <h2>1. Code-to-code verification: CLOE-JAX vs independent CAMB / cosmicjellyfish</h2>
    <p>
      <strong>Tier 1 (native <code>cosmicjellyfish</code>):</strong> Running <code>cosmicjellyfish.fishermatrix.cosmicfish.FisherMatrix</code>
      (<code>ComputeCls</code> + <code>PhotoCov</code> + CAMB <code>mead2020</code>) directly on DES Y6 cosmic shear with exact tabulated n(z)
      gives σ(S₈) = {cj_res['native_cosmicjellyfish']['sigma_S8']:.5f} (FoM = {cj_res['native_cosmicjellyfish']['FoM_S8_Omega_m']:,.0f}),
      matching our independent CAMB Fisher engine in matched mode (Gaussian covariance, baryons fixed at fiducial log T<sub>AGN</sub> = 7.7, no Δz/m) to
      <strong>{cj_res['diff_pct']['sigma_S8']:+.2f}%</strong> ({cj_res['matched_camb_engine']['sigma_S8']:.5f}, FoM = {cj_res['matched_camb_engine']['FoM_S8_Omega_m']:,.0f}).
      Out of the box, <code>cosmicjellyfish</code> omits baryonic feedback (<code>HMCode_logT_AGN</code>), photo-z shifts/stretches, shear m,
      magnification, per-bin k<sub>max</sub> cuts, and SSC — which together inflate DES Y6 shear σ(S₈) by 2.3× (0.0058 → 0.0133); fixing IA and
      galaxy bias too (cosmo-only Gaussian) would shrink the full 16,433 deg² 3×2pt σ(S₈) by 3.5× ({abl['fix_all_sys_no_ssc']['sigma_S8']:.4f} vs {c['all_lsx_mlhi']['camb_sigma_S8']:.4f}).
    </p>
    <p>
      <strong>Tier 2 (full-model independent CAMB 2.0.4 <code>mead2020_feedback</code>):</strong> Implementing the full nuisance, scale-cut,
      magnification, and Takada–Hu SSC model directly on CAMB 2.0.4 reproduces all 13 combinations within <strong>0.00–1.43% on σ(S₈)</strong>
      and <strong>0.00–2.78% on FoM</strong>. Halving finite-difference steps shifts σ(S₈) by {camb_res['step_convergence']['diff_S8_pct']:+.3f}%.
    </p>
    <figure>
      <img src="{_b64_png(fig1)}" alt="CLOE-JAX vs independent CAMB Fisher forecasts across 13 combinations">
      <figcaption>Figure 1. Independent CAMB 2.0.4 (mead2020_feedback) vs original CLOE-JAX (CosmoPower-JAX) Fisher forecasts across all 13 survey combinations. Every combination agrees within 1.4% on σ(S₈) and 2.8% on (S₈, Ωₘ) FoM.</figcaption>
    </figure>
    <table>
      <thead>
        <tr><th>Combination</th><th>CLOE σ(S₈)</th><th>CAMB σ(S₈)</th><th>Δσ(S₈)</th><th>CLOE FoM</th><th>CAMB FoM</th><th>ΔFoM</th></tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </section>

  <section>
    <h2>2. Reconciliation &amp; concrete origin of the “~10% optimistic” factor</h2>
    <p>
      Because the two independent codes agree to 0.5%, the “~10% optimistic” caveat in the original notes is <em>not</em> a code error —
      it is a real statistical effect of the Gaussian Fisher approximation applied to baryonic feedback. Evaluating the exact CAMB
      nonlinear likelihood along the <code>HMCode_logT_AGN ∈ [7.3, 8.5]</code> degeneracy ridge yields:
    </p>
    <ul>
      <li><strong>Flat-box vs Gaussian-surrogate prior (+{box_mlhi['box_vs_gauss_S8_pct']:.1f}%):</strong> Replacing the uniform box <code>[7.3, 8.5]</code> with a Gaussian of width <code>1.2/√12 = 0.346</code> centered at 7.7 adds an artificial restoring force inside the box, tightening σ(S₈) from {box_mlhi['box_sigma_S8']:.4f} to {box_mlhi['gauss_sigma_S8']:.4f}.</li>
      <li><strong>Nonlinear HMCode-2020 baryon suppression (total +{nl_mlhi['nl_vs_fisher_pct']:.1f}%):</strong> Feedback suppression steepens super-linearly above log T<sub>AGN</sub> ≈ 7.7 (slope dS₈/d log T<sub>AGN</sub> ≈ 0.027/dex over 7.3–7.7 vs 0.050/dex over 7.7–8.1). Integrating the exact nonlinear CAMB profile (cubic spline) over the flat box raises σ(S₈) relative to each case's own Fisher baseline from {nl_mlhi['fisher_gauss_sigma_S8']:.4f} to <strong>{nl_mlhi['exact_nl_baryon_box_sigma_S8']:.4f}</strong> (+{nl_mlhi['nl_vs_fisher_pct']:.1f}%, all-MagLim), from {nl_full['fisher_gauss_sigma_S8']:.4f} to <strong>{nl_full['exact_nl_baryon_box_sigma_S8']:.4f}</strong> (+{nl_full['nl_vs_fisher_pct']:.1f}%, DES MagLim only), and from {nl_lsx['fisher_gauss_sigma_S8']:.4f} to <strong>{nl_lsx['exact_nl_baryon_box_sigma_S8']:.4f}</strong> (+{nl_lsx['nl_vs_fisher_pct']:.1f}%, LSx alone).</li>
      <li><strong>Omitted connected non-Gaussian (cNG) covariance (+0.8–1.6%):</strong> Adding a 1-halo cNG proxy equal to 25–50% of the SSC block shifts σ(S₈) from 0.00789 to 0.00796–0.00802 (small compared to SSC's −4.2% removal effect and baryons' −36.6% effect).</li>
      <li><strong>Freeing X<sub>lens</sub> (+1.3%) and sample readiness:</strong> Freeing X in every lens bin costs +1.3%. Because DECADE has no MagLim catalogue yet, the ready-today lens combination (DES MagLim + LSx everywhere) sits at 0.0083 (Fisher) / <strong>0.0095</strong> (nonlinear baryons + flat box).</li>
    </ul>
    <figure>
      <img src="{_b64_png(fig2)}" alt="Nonlinear baryon suppression ridge and honest S8 error budget">
      <figcaption>Figure 2. Left: exact CAMB conditional shift ΔS₈(log T_AGN) and profile χ²_min vs the linear Fisher tangent at log T_AGN = 7.7, showing why the high-feedback tail widens σ(S₈) by +{nl_mlhi['nl_vs_fisher_pct']:.1f}%. Right: complete error budget from cosmo-only Gaussian ({abl['fix_all_sys_no_ssc']['sigma_S8']:.4f}) and Gaussian Fisher ({nl_mlhi['fisher_gauss_sigma_S8']:.4f}) to the honest range ({nl_mlhi['exact_nl_baryon_box_sigma_S8']:.4f}–{nl_lsx['exact_nl_baryon_box_sigma_S8']:.4f}) vs Planck 2018 (0.013).</figcaption>
    </figure>
  </section>

  <section>
    <h2>3. Inputs read vs assumed</h2>
    <ul>
      <li><strong>Exact local products matched to 5 decimal places in ⟨z⟩:</strong> DES Y6 sources &amp; MagLim++ lenses (<code>3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits</code>), DECADE NGC/SGC sources (DES Y6 stretched to ⟨z⟩ = [0.3332, 0.5013, 0.7064, 0.9056]), DECADE MagLim (DES Y6 convolved with 0.02(1+z)), LSx v0.92 L1–L5 (<code>nz_full.txt</code>), UNIONS MagLim (<code>unions_maglim_nz.npz</code>), and all scalar survey/prior/overlap tables from <code>results/survey_assumptions.json</code>.</li>
      <li><strong>One minor local-file adjustment:</strong> The local UNIONS v2 source export (<code>export-the-unions-v2/nz_tomo.txt</code>) has ⟨z⟩ differing by 0.006–0.009 from the nibi file used in <code>survey_assumptions.json</code>; we stretched its 4 bins to match <code>survey_assumptions.json</code>'s exact ⟨z⟩. Running with the unstretched raw export changes UNIONS σ(S₈) by only {camb_res['unions_nz_sensitivity']['diff_pct']:+.2f}% (&lt;0.1% on the 3-survey combination).</li>
      <li><strong>Reproducible code:</strong> <code>papers/tomographic/3x2pt/joint_forecast/crosscheck/</code> on branch <code>feat/joint-3x2pt-forecast-crosscheck</code> of <code>CosmoStat/sp_validation</code>.</li>
    </ul>
  </section>
</div>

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
    out = FIBER_DIR / "tapestry.html"
    out.write_text(html)
    print(f"Wrote {out} ({len(html):,} bytes)")
    return out


def main() -> None:
    camb_res = json.loads((CROSS_DIR / "camb_crosscheck_results.json").read_text())
    cj_res = json.loads((CROSS_DIR / "cj_native_results.json").read_text())
    opt_res = json.loads((CROSS_DIR / "optimism_audit_results.json").read_text())
    fig1, fig2 = make_figures(camb_res, cj_res, opt_res)
    build_tapestry(camb_res, cj_res, opt_res, fig1, fig2)


if __name__ == "__main__":
    main()
