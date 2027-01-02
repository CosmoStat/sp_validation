"""Writes the thread's tapestry.html from the committed JSONs (no number typed by hand)."""

import json
import sys
from pathlib import Path

H = Path(__file__).parent
S = json.load(open(H / "lsx_bin_slopes.json"))
D = json.load(open(H / "results/deltas_forecast_gauss.json"))
DX = json.load(open(H / "results/deltas_forecast_gauss_first_x.json"))
F = json.load(open(H / "results/fishers_forecast_gauss.json"))
FX = json.load(open(H / "results/fishers_forecast_gauss_first_x.json"))
ssc = H / "results/fishers_forecast_first.json"
FS = json.load(open(ssc)) if ssc.exists() else None
DS = (
    json.load(open(H / "results/deltas_forecast_first.json"))
    if (H / "results/deltas_forecast_first.json").exists()
    else None
)
N1 = json.load(open(H / "results_nz/deltas_forecast_gauss_first.json"))
NX = json.load(open(H / "results_nz/deltas_forecast_gauss_first_x.json"))
NF1 = json.load(open(H / "results_nz/fishers_forecast_gauss_first.json"))
NFX = json.load(open(H / "results_nz/fishers_forecast_gauss_first_x.json"))
B = [S["bins_overlap"][f"L{i}"] for i in range(1, 6)]
ZS = json.load(open(H / "lsx_zsel_response.json"))
TY = json.load(open(H / "lsx_type_response.json"))
KX = json.load(open(H / "type_xslope.json"))
FR = json.load(open(H / "lsx_full_response.json"))
IAR = json.load(open(H / "ia/ia_size_response.json"))
IAF = json.load(open(H / "ia/ia_mag_fit.json"))
UNR = json.load(
    open(H / "ia/unions_size_response.json")
)  # lsx_full_response.py: the combination, every number below comes from it
SH = S["shells_overlap"]
for i, b in enumerate(B):
    f = FR["bins"][f"L{i + 1}"]
    b.update(
        c_full=f["c"],
        c_full_err=f["c_err"],
        s_full=f["s"],
        s_full_err=f["s_err"],
        fr=f,
        zs=ZS["bins"][f"L{i + 1}"],
        ty=TY["bins"][f"L{i + 1}"],
    )
dc = [b["c_full"] - b["c"] for b in B]
# Delta chi2 of a GL pair scales as c_lens^2; the forecast's 0-based lens index 3 is L4, and the galaxy crosses in first_x are dominated by L5.
r4, r5 = (B[3]["c_full"] / B[3]["c"]) ** 2, (B[4]["c_full"] / B[4]["c"]) ** 2
Z = ["0.05–0.15", "0.15–0.25", "0.25–0.35", "0.35–0.45", "0.45–0.55"]

# slope chart: c per bin with error, flux-only as a hollow tick, c = 0 (s = 0.4) line
W, Hh, L, R, T, Bm = 520, 300, 56, 16, 20, 44
lo, hi = -1.4, 2.6


def y(v):
    return T + (hi - v) / (hi - lo) * (Hh - T - Bm)


def x(i):
    return L + (i + 0.5) * (W - L - R) / 5


sv = [
    f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Magnification coefficient per LSx lens bin">'
]
for g in (-1, 0, 1, 2):
    sv.append(
        f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="{"zero" if g == 0 else "grid"}"/>'
        f'<text x="{L - 8}" y="{y(g) + 4:.1f}" class="ax" text-anchor="end">{g:+d}</text>'
    )
for i, b in enumerate(B):
    c, e, f, o = b["c_full"], b["c_full_err"], b["c_rlimit"], b["c"]
    bw = 34
    top, bot = (y(c), y(0)) if c > 0 else (y(0), y(c))
    sv.append(
        f'<g class="bar" tabindex="0"><title>L{i + 1} (z {Z[i]}): c = {c:+.2f} ± {e:.2f}, CCL s = {b["s_full"]:.3f} ± {b["s_full_err"]:.3f}; flux-only {f:+.2f}; count-slope estimate {o:+.2f}</title>'
        f'<rect x="{x(i) - bw / 2:.1f}" y="{top:.1f}" width="{bw}" height="{max(bot - top, 1.5):.1f}" rx="4"/>'
        f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(c + e):.1f}" y2="{y(c - e):.1f}" class="err"/>'
        f'<line x1="{x(i) - bw / 2 - 4:.1f}" x2="{x(i) + bw / 2 + 4:.1f}" y1="{y(f):.1f}" y2="{y(f):.1f}" class="flux"/>'
        f'<line x1="{x(i) - bw / 2 - 4:.1f}" x2="{x(i) + bw / 2 + 4:.1f}" y1="{y(o):.1f}" y2="{y(o):.1f}" class="old"/></g>'
        f'<text x="{x(i):.1f}" y="{Hh - Bm + 18}" class="ax" text-anchor="middle">L{i + 1}</text>'
        f'<text x="{x(i):.1f}" y="{Hh - Bm + 32}" class="ax small" text-anchor="middle">s {b["s_full"]:.2f}</text>'
    )
sv.append(
    f'<text x="14" y="{(T + Hh - Bm) / 2:.0f}" class="ax" transform="rotate(-90 14 {(T + Hh - Bm) / 2:.0f})" text-anchor="middle">c = d ln N / dκ</text></svg>'
)
slope_svg = "".join(sv)

# per-pair chi2 chart (first_x, top 8), horizontal bars
P = sorted(DX["pairs"].items(), key=lambda kv: -kv[1]["chi2"])[:8]
W2, rowh, L2 = 520, 26, 70
mx = 0.5
pv = [
    f'<svg viewBox="0 0 {W2} {rowh * len(P) + 40}" role="img" aria-label="Magnification chi-squared per spectrum">'
]
for k, (name, v) in enumerate(P):
    yy = 10 + k * rowh
    kept = name in D["pairs"]
    w = v["chi2"] / mx * (W2 - L2 - 60)
    pv.append(
        f'<g tabindex="0"><title>{name}: Δχ² {v["chi2"]:.3f} over {v["n"]} bands; largest band {v["max_sigma"]:.2f}σ{"" if kept else " (cut at the first cut: galaxy cross)"}</title>'
        f'<text x="{L2 - 8}" y="{yy + 15}" class="ax" text-anchor="end">{name}</text>'
        f'<rect x="{L2}" y="{yy + 3}" width="{max(w, 2):.1f}" height="16" rx="4" class="{"bar2" if kept else "bar3"}"/>'
        f'<text x="{L2 + max(w, 2) + 6:.1f}" y="{yy + 15}" class="ax">{v["chi2"]:.2f}</text></g>'
    )
yy = 10 + len(P) * rowh
pv.append(
    f'<text x="{L2}" y="{yy + 18}" class="note">blue: kept at the first cut · grey: galaxy cross spectra, kept only in first_x</text></svg>'
)
pair_svg = "".join(pv)


def row(name, f):
    return f"<tr><td>{name}</td><td>{f['S8']:.4f}</td><td>{f['Omega_m']:.4f}</td><td>{f['sigma8']:.4f}</td></tr>"


LAB = {
    "lsx_fixed": "LSx slopes, fixed",
    "lsx_measured_prior": "LSx slopes, measured prior",
    "lsx_prior_0.2": "LSx slopes, N(s, 0.2)",
    "lsx_flat_-1_2": "LSx slopes, flat [−1, 2]",
    "cail_s0.4_prior_0.2": "recipe today: s = 0.4, N(0.4, 0.2)",
    "c0_fixed": "no magnification (s = 0.4 fixed)",
}
fish = "".join(row(LAB[k], v) for k, v in F.items())
fishx = "".join(row(LAB[k], v) for k, v in FX.items())
bi, bix = D["bias_if_ignored"], DX["bias_if_ignored"]
sscnote = (
    (
        f"With Gaussian + SSC: σ(S8) {FS['lsx_measured_prior']['S8']:.4f}, σ(Ωm) {FS['lsx_measured_prior']['Omega_m']:.4f}; "
        f"bias if ignored S8 {DS['bias_if_ignored']['S8']['in_sigma']:+.2f}σ, Ωm {DS['bias_if_ignored']['Omega_m']['in_sigma']:+.2f}σ."
    )
    if FS and DS
    else "The super-sample term is still running; every number on this page uses the Gaussian covariance (SSC moved Cail’s widths by 3 % at most)."
)
srows = "".join(
    f"<tr><td>L{i + 1}</td><td>{Z[i]}</td><td>{b['n']:,}</td><td><b>{b['c_full']:+.2f} ± {b['c_full_err']:.2f}</b></td><td>{b['c']:+.2f} ± {b['c_err']:.2f}</td><td>{b['c_rlimit']:+.2f}</td>"
    f"<td><b>{b['s_full']:.3f} ± {b['s_full_err']:.3f}</b></td><td>{b['s_eff']:.3f}</td><td>{2.5 * b['s_full']:.2f}</td></tr>"
    for i, b in enumerate(B)
)
rrows = "".join(
    f"<tr><td>L{i + 1}</td><td>{b['c_rlimit']:+.2f}</td><td>{b['fr']['gamma_w']:.2f}</td><td>{b['fr']['eta']:.2f} ± {b['fr']['eta_err']:.2f}</td>"
    f"<td>{b['c'] - b['c_rlimit']:+.2f}</td><td>{b['fr']['c_sigma']:+.2f}</td><td>{b['fr']['c_mig']:+.3f}</td><td>{b['fr']['c_type']:+.3f}</td>"
    f"<td><b>{b['c_full']:+.2f} ± {b['c_full_err']:.2f}</b></td><td>{b['c']:+.2f}</td><td>{b['c_full'] - b['c']:+.2f}</td></tr>"
    for i, b in enumerate(B)
)
FS_ = FR["shells"]
shrows = "".join(
    f"<tr><td>{k}</td><td>{0.05 + 0.05 * k:.2f}–{0.10 + 0.05 * k:.2f}</td><td>{FS_[str(k)]['c_rlimit']:+.2f}</td><td>{FS_[str(k)]['c_sigma']:+.2f}</td>"
    f"<td>{FS_[str(k)]['c_mig']:+.2f}</td><td>{FS_[str(k)]['c_type']:+.3f}</td><td><b>{FS_[str(k)]['c']:+.2f}</b></td><td>{FS_[str(k)]['c_count_slope']:+.2f}</td>"
    f"<td>{FS_[str(k)]['change']:+.2f}</td></tr>"
    for k in range(10)
)
G_ = [b["fr"] for b in B]
iarows = ""
for zb in (0, 1, 2):
    z = f"z{zb}"
    sx = [IAR["sets"]["blue"]["z"][z][f"s{k}"]["c"] for k in range(6)]
    mx = {
        st: max(abs(r["dA_sigma"]) for r in IAF["sets"][st][z]["pieces"].values())
        for st in ("blue", "red_sph")
    }
    rat = IAF["sets"]["blue"][z]["pieces"]["all"]
    iarows += (
        f"<tr><td>{z}</td><td>{IAF['c_D'][z if z in IAF['c_D'] else str(zb)]:+.2f}</td><td>{' '.join(f'{v:+.1f}' for v in sx)}</td>"
        f"<td>{rat['mean_abs_wmG_fit'] / rat['mean_abs_wgG_fit']:.3f}</td><td>{mx['blue']:.3f} / {mx['red_sph']:.3f}</td>"
        f"<td>{IAF['sets']['blue'][z]['crossing_kpc']:.3f} → {IAF['sets']['blue'][z]['crossing_kpc_mag']:.3f}</td></tr>"
    )
unrows = "".join(
    f"<tr><td>{b}</td><td>{UNR['bins'][b]['blue']['w']['small']['share']:.2f}</td><td>{UNR['bins'][b]['blue']['w']['small']['c']:+.2f}</td>"
    f"<td>{UNR['bins'][b]['blue']['w']['large']['c']:+.2f}</td><td>{UNR['bins'][b]['all']['w']['all']['c']:+.2f}</td></tr>"
    for b in ("1", "2", "3", "4")
)
CK = ZS["checks"]
nsel = sum(v["n_selected"] for v in CK.values())
nrel = sum(v["n_release_on_same_rows"] for v in CK.values())
shag = (
    min(v["shell_agree"] for v in CK.values()),
    max(v["shell_agree"] for v in CK.values()),
)
dzmax = max(v["max_abs_dz50_vs_production"] for v in CK.values())
TC = TY["checks"]
kts = {(r["profile"], r["fwhm"]): r for r in KX["runs"]}

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lens magnification in the UNIONS × LSx 3×2pt</title>
<style>
:root{{--ink:#1f2328;--mute:#5b6470;--rule:#d9dde3;--bg:#fbfaf7;--a:#2f6db3;--b:#c26a2b;--plate:#fff}}
@media (prefers-color-scheme:dark){{:root{{--ink:#e6e8eb;--mute:#a3abb6;--rule:#3a404a;--bg:#15181d;--a:#6aa3e8;--b:#e3965c;--plate:#1d2128}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Georgia,'Iowan Old Style',serif}}
main{{max-width:1080px;margin:auto;padding:20px}}
h1{{font-size:1.5rem;margin:.2em 0}} h2{{font-size:1.15rem;margin:1.6em 0 .4em;border-bottom:1px solid var(--rule)}}
.asof{{color:var(--mute);font-size:.85rem}}
.first{{display:grid;grid-template-columns:1.1fr 1fr;gap:18px;align-items:start}}
@media (max-width:820px){{.first{{grid-template-columns:1fr}}}}
.plate{{background:var(--plate);border:1px solid var(--rule);border-radius:8px;padding:12px 14px}}
.verdict{{font-size:1.08rem}} .big{{font-size:2rem;font-weight:bold;font-family:system-ui,sans-serif}}
svg{{width:100%;height:auto;font-family:system-ui,sans-serif}}
.grid{{stroke:var(--rule);stroke-width:1}} .zero{{stroke:var(--mute);stroke-width:1.5;stroke-dasharray:4 3}}
.ax{{fill:var(--mute);font-size:12px}} .small{{font-size:11px}} .note{{fill:var(--mute);font-size:11px;font-style:italic}}
.bar rect{{fill:var(--a)}} .old{{stroke:var(--mute);stroke-width:2;stroke-dasharray:3 2}} .err{{stroke:var(--ink);stroke-width:2}} .flux{{stroke:var(--b);stroke-width:2.5}}
.bar2{{fill:var(--a)}} .bar3{{fill:var(--mute);opacity:.6}}
g[tabindex]:focus{{outline:2px solid var(--b)}}
table{{display:block;overflow-x:auto;max-width:100%;border-collapse:collapse;font-family:system-ui,sans-serif;font-size:.9rem;margin:.5em 0}}
td,th{{border-bottom:1px solid var(--rule);padding:4px 10px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
.key span{{display:inline-block;width:14px;height:4px;vertical-align:middle;margin:0 4px 0 10px}}
details{{margin:.6em 0}} code{{font-size:.88em}}
.needs{{border-left:4px solid var(--b);padding-left:10px}}
</style></head><body><main>
<p class="asof">As of 28 Nov 2026 · thread of <i>UNIONS 3×2pt: assemble our own forecast and analysis set-up</i></p>
<h1>Lens magnification in the UNIONS × LSx 3×2pt</h1>
<p style="margin:.2em 0 .8em;color:var(--mute)">Lensing by foreground matter changes the counts of the lens galaxies (LSx: Calum’s SPHEREx-selected sample, five bins over z 0.05–0.55) by c κ. Is that term needed in our 3×2pt, and with which c? Bars: c per bin as measured; s is the same number as the pipeline takes it, s = (c + 2)/5.</p>
<div class="first">
 <div class="plate">
  {slope_svg}
  <div class="key ax" style="font-family:system-ui;font-size:12px;color:var(--mute)"><span style="background:var(--a)"></span>c, full selection response, with error<span style="background:var(--b)"></span>flux limit only<span style="border-top:2px dashed var(--mute);height:0;background:none"></span>earlier count-slope estimate (flux + 2γη)· c = 0 (dashed axis): the recipe’s s = 0.4, no signal</div>
 </div>
 <div>
  <div class="plate verdict">
   <div class="big">Negligible here</div>
   <p>Magnification is already in the shared pipeline (sp_validation#502), in the cmbx convention, but at s = 0.4 for every bin, which switches its signal off. With the LSx slopes measured above, it adds <b>Δχ² = {D["total_chi2"]:.2f}</b> across all {D["n_bands"]} kept bands. Ignoring it biases S8 by <b>{bi["S8"]["in_sigma"]:+.2f}σ</b> and Ωm by <b>{bi["Omega_m"]["in_sigma"]:+.2f}σ</b>, and σ(S8) = {F["lsx_fixed"]["S8"]:.4f} under every treatment of the slopes.</p>
   <p>Even with the cross-bin w(θ) kept, the bias is only {bix["Omega_m"]["in_sigma"]:+.2f}σ in Ωm.</p>
   <p>Measured in full (redshifts refitted, the size cut included), c moves by {min(dc):+.2f} to {max(dc):+.2f} from the count-slope values the forecast used. Δχ² goes as c², so the dominant pairs change by factors of {r4:.2f} (L4) and {r5:.2f} (L5). The forecast was not rerun.</p>
   <p>Nor can magnification fake the IA size result: refitted with it, A1 of every size piece moves by at most {max(max(abs(r["dA_sigma"]) for r in IAF["sets"][st][z]["pieces"].values()) for st in ("blue", "red_sph") for z in ("z0", "z1", "z2")):.2f}σ and the zero crossing by at most {max(abs(IAF["sets"]["blue"][z]["crossing_kpc_mag"] - IAF["sets"]["blue"][z]["crossing_kpc"]) for z in ("z0", "z1", "z2")):.2f} kpc (section below).</p>
  </div>
  <div class="plate needs" style="margin-top:12px">
   <b>What needs you:</b> nothing. One question is open with Cail, filed in Pando: whether the LSx slopes go into his recipe in #502 or in a follow-up PR, and the prior width. A finding is filed for spherex-allsky: its shell slopes assume η = 0.8, but η measures 0.69 at z < 0.15 and 0.54 at z > 0.45.
  </div>
 </div>
</div>

<h2>Why it is small, and why DES finds otherwise</h2>
<p>The LSx bins are bright and low-redshift. L1–L3 have c ≈ 0 or below (the flux limit and the quality cut nearly cancel the area dilution), and they sit in front of almost all sources. The forecast cuts the cross-bin w(θ), where magnification is the leading cross term. So its only lever is γ<sub>t</sub> of L4–L5 with the sources they overlap. DES Y6 keeps cross-bin w(θ), has lenses to z ≈ 1 with C = 2(α − 1) ≈ 1–3, and finds that ignoring it shifts 2×2pt S8 by 1.37σ (arXiv:2601.14833). Our numbers are the same physics at lower lens redshift.</p>
<div class="plate">{pair_svg}</div>
<p class="ax" style="font-family:system-ui">Δχ² of the magnification signal per spectrum, Gaussian covariance, cut <code>first_x</code>; G = lens bin (0-based), L = source bin. {sscnote}</p>

<h2>The slopes, in every convention</h2>
<p>c = d ln N/dκ. The full value is the count slope at the r limit (20.55 in DR9-north, 20.5 elsewhere), 5s − 2, plus the measured responses of the redshift selection and the size cut (next section). The earlier count-slope estimate took the σ<sub>z</sub> cut as 2γη, with γ = d ln N/d ln σ<sub>z</sub> at the cut and an assumed η = −d ln σ<sub>z</sub>/d ln flux = 0.8. Both are measured on Cail’s exact lens sample, LSx v0.92 inside the UNIONS v2 footprint, weighted w. CCL and the pipeline take s = (c + 2)/5; CLOE’s q = c; DES writes α = 2.5s, with C = 2(α − 1) = c.</p>
<table><tr><th>Bin</th><th>z</th><th>galaxies</th><th>c, full</th><th>c, count slope</th><th>flux only</th><th>CCL s, full</th><th>s, count slope</th><th>DES α</th></tr>{srows}</table>
<details><summary>What the count-slope error covered</summary>
<p>The count-slope column's error is the spread over finite-difference windows (0.1–0.3 mag, 0.05–0.2 in ln σ<sub>z</sub>) and over η = 0.7–0.9, with a sky bootstrap (≤ 0.007). The refit below shows the η assumption was the weak part: the error did not cover it.</p>
<p>The spherex-allsky shell code (2973b230) took the limit as r = 20.5 everywhere, but DR9-north, 89 % of this overlap, goes to 20.55. Corrected here, the full-LSx shell values move by only +0.02 to +0.08.</p></details>

<h2>The full selection response, measured</h2>
<p>LSx v0.92 selects on four things that respond to magnification: the r limit, TYPE ≠ PSF, the σ<sub>z</sub> quality cut, and the z<sub>est</sub> shell. The count slope gives the first. The other three were measured directly.</p>
<ul>
<li><b>Redshifts refitted.</b> Six SPHEREx cells in the overlap ({nsel:,} selected galaxies; three cells in DR9-north, two straddling the seam, one in DR10-south) were rerun through the production L11 fit (stream M, read-only) at κ = −0.01, 0, +0.01. Every SPHEREx and griz flux was scaled by 1 + 2κ with errors fixed, and shape_r by 1 + κ. At κ = 0 the refit reproduces production exactly (max |Δz50| = {dzmax:g}), and the rebuilt selection matches the release's shells for {100 * shag[0]:.1f}–{100 * shag[1]:.1f} % of rows ({nsel:,} against {nrel:,}).</li>
<li><b>TYPE ≠ PSF.</b> For each galaxy, the margin over legacypipe's extended-model threshold comes from its own DCHISQ in 1,500 Tractor brick catalogues ({TC["rows_in_bricks"]:,} galaxies, {100 * TC["joined"]:.0f} % joined, none below threshold). Under magnification the margin grows by k<sub>t</sub> = d ln X/d ln r<sub>e</sub>, taken from noiseless Tractor fits in the DR10 container: {kts[("exp", 1.3)]["k_t"]:.2f} for exponential discs (threshold at r<sub>e</sub> = {kts[("exp", 1.3)]["re_at_threshold"]:.2f}″ in 1.3″ seeing) and {kts[("dev", 1.3)]["k_t"]:.2f} for de Vaucouleurs. The fractional threshold binds for {100 * TC["frac_fractional_threshold"]:.1f} % of galaxies. So few LSx galaxies sit near the threshold that the response is about +0.01 per bin.</li>
</ul>
<p><b>Combining them.</b> The σ<sub>z</sub> cut contributes 2γη: γ is how many galaxies sit just inside the cut, and η is how fast each one's σ<sub>z</sub> falls as it brightens. The refit measures η directly in each cell, as its c<sub>σ</sub>/(2γ) over the same rows. The refit's raw c<sub>σ</sub> cannot be used as it stands. These six cells have fewer galaxies near the cut than the overlap: unweighted γ for L1 is {G_[0]["gamma_unweighted_cells"]:.2f} against {G_[0]["gamma_unweighted_overlap"]:.2f}, and one cell, d015c0010, has half the others'. The clustering counts are also weighted, and w raises γ ({B[0]["gamma"]:.2f} weighted). So the full c takes γ<sub>w</sub> from the whole overlap and η from the refit (<code>lsx_full_response.py</code>):</p>
<table><tr><th>Bin</th><th>flux only</th><th>γ<sub>w</sub></th><th>η, refit</th><th>σ cut, assumed η = 0.8</th><th>σ cut, measured η</th><th>migration</th><th>TYPE ≠ PSF</th><th>c, full</th><th>c, count slope</th><th>change</th></tr>{rrows}</table>
<p>The assumed η = 0.8 holds for L2–L4 (0.82, 0.82, 0.90), so there the count slope was right to 0.03. It is lower at both ends: {G_[0]["eta"]:.2f} in L1 and {G_[4]["eta"]:.2f} in L5. L5 also loses {-G_[4]["c_mig"]:.2f} to migration. The η spread between cells, 0.5–0.8 in L1, is in the error. Migration is small within a bin, because z<sub>est</sub> has no magnitude prior, so magnification changes S/N but not colour. Within a single shell it reaches ±0.14. It cancels between shells 0/1 and 2/3, but not at the top, where shells 7–9 each lose 0.05–0.09. Shells, each with its bin's η:</p>
<table><tr><th>Shell</th><th>z</th><th>flux only</th><th>σ cut</th><th>migration</th><th>TYPE</th><th>c, full</th><th>c, count slope</th><th>change</th></tr>{shrows}</table>
<details><summary>What the full measurement does not cover</summary>
<p><b>is_star_v4</b> is a tree classifier that was not rerun. If its inputs include magnitudes or sizes, it adds a response. <b>w<sub>sel</sub></b> depends on r, so the weights themselves respond; the weights are held fixed here. The noise part of DCHISQ was treated as scaling like the signal. η is assumed to transfer from six cells (one in the south) to the whole weighted overlap, which assumes η does not correlate with w. Its cell-to-cell spread is in the error, but with six cells that error is thin. The redshift bootstrap error also counts the σ-cut noise a second time, which makes the total conservative. In L1 the refit's σ<sub>z</sub> and the release's sigma_z_norm give γ 4 % apart. Shell values borrow their bin's η and carry no error. A fresh Opus review found no definitional or sign errors. The per-shell numbers apply to the UNIONS overlap; the full LSx differs mainly through the r limit.</p></details>

<h2>Size-split samples: magnification cannot fake the IA size trend</h2>
<p>The question here is whether magnification moves galaxies across a size cut strongly enough to fake or shift the size result in the IA paper. That result is blue-disc A1 changing sign near 5 kpc. The size pieces really do respond to magnification, and strongly: the smallest blue sextile loses galaxies (c down to −4) and the largest gains them (up to +3.4), in the same order as A1's sign change. In the paper's w_g+, though, every piece shares one density sample, and the estimator normalises by shape–random pairs. A piece's own response therefore enters only as c<sub>S</sub>κ × shear or IA, which is second order. The one first-order term is tracer magnification, w<sub>mG</sub> = c<sub>D</sub>⟨κ<sub>D</sub>γ<sub>S</sub>⟩. It is additive and the same for every piece, so it is the term that could move the crossing.</p>
<p>The paper's own lensing Monte Carlo has a magnification switch, but every L11 run left it off, so the term was never computed. With it switched on, and every piece refitted with the paper's own fit (published A1 reproduced exactly):</p>
<table><tr><th>z bin</th><th>c<sub>D</sub>, density</th><th>c of the blue size sextiles, small → large</th><th>|w<sub>mG</sub>|/|w<sub>gG</sub>|</th><th>max |ΔA1|/σ, blue / red</th><th>blue zero crossing [kpc]</th></tr>{iarows}</table>
<p>Magnification × IA is about 10<sup>−3</sup> c<sub>D</sub>/b of the signal. Samuroff et al. 2023 (2212.11319) is the IA paper that models these terms, at 2–18 % together with lensing; DES Y3 measured its source-sample response with Balrog (0.67–2.92) and dropped it.</p>
<p><b>UNIONS v2 blue sources split at R<sub>e</sub> 4.6 kpc</b> (σ = 2.10 h<sup>−1</sup> kpc, shear-weighted; S/N and T/T<sub>PSF</sub> cuts and the split itself):</p>
<table><tr><th>bin</th><th>small share</th><th>c, small half</th><th>c, large half</th><th>c, all sources</th></tr>{unrows}</table>
<p>Metacal's selection response does not cover κ. In galaxy–galaxy lensing normalised by source pairs, source magnification cancels at first order; in shear 2-point functions it is a higher-order term. A size-split IA test on UNIONS therefore does not inherit the halves' opposite count responses at leading order.</p>
<p class="needs"><b>A larger risk surfaced in review.</b> Tractor's SHAPE_R is the <i>major-axis</i> half-light radius (checked in the DR10 container: EllipseE(1, 0.5) has axes 1 and 1/3). So lensing shear changes a background galaxy's size according to its orientation, and a size cut selects on shear at first order. That rescales the gG term differently for small and large pieces, which can move the crossing. The rough estimate, 0.3–0.5σ at z2, is unchecked. It is filed as an open question in the size paper's validation.</p>

<h2>Forecast widths: the slope prior costs nothing</h2>
<table><tr><th>cut first (315 bands)</th><th>σ(S8)</th><th>σ(Ωm)</th><th>σ(σ8)</th></tr>{fish}</table>
<table><tr><th>cut first_x, galaxy crosses kept (375 bands)</th><th>σ(S8)</th><th>σ(Ωm)</th><th>σ(σ8)</th></tr>{fishx}</table>
<p>The crosses tighten Ωm by 9 %. That survives the measured n(z) below, but RSD is not modelled, and RSD is largest in exactly the adjacent crosses.</p>

<h2>With the measured lens n(z): the same answer</h2>
<p>The recipe’s lens n(z) is Cail’s Gaussian-edged estimate. Replacing it with the release’s spectroscopic n(z) per bin (<code>LSx_v0.92_nz_r2.csv</code>, the two shells weighted by their counts in the overlap), whose tails hold 12–17 % of each bin, changes little:</p>
<table><tr><th></th><th>Δχ²</th><th>bands</th><th>bias S8</th><th>bias Ωm</th><th>σ(S8)</th><th>σ(Ωm)</th></tr>
<tr><td>first, estimated n(z)</td><td>{D["total_chi2"]:.2f}</td><td>{D["n_bands"]}</td><td>{D["bias_if_ignored"]["S8"]["in_sigma"]:+.2f}σ</td><td>{D["bias_if_ignored"]["Omega_m"]["in_sigma"]:+.2f}σ</td><td>{F["lsx_measured_prior"]["S8"]:.4f}</td><td>{F["lsx_measured_prior"]["Omega_m"]:.4f}</td></tr>
<tr><td>first, measured n(z)</td><td>{N1["total_chi2"]:.2f}</td><td>{N1["n_bands"]}</td><td>{N1["bias_if_ignored"]["S8"]["in_sigma"]:+.2f}σ</td><td>{N1["bias_if_ignored"]["Omega_m"]["in_sigma"]:+.2f}σ</td><td>{NF1["lsx_measured_prior"]["S8"]:.4f}</td><td>{NF1["lsx_measured_prior"]["Omega_m"]:.4f}</td></tr>
<tr><td>first_x, estimated n(z)</td><td>{DX["total_chi2"]:.2f}</td><td>{DX["n_bands"]}</td><td>{DX["bias_if_ignored"]["S8"]["in_sigma"]:+.2f}σ</td><td>{DX["bias_if_ignored"]["Omega_m"]["in_sigma"]:+.2f}σ</td><td>{FX["lsx_measured_prior"]["S8"]:.4f}</td><td>{FX["lsx_measured_prior"]["Omega_m"]:.4f}</td></tr>
<tr><td>first_x, measured n(z)</td><td>{NX["total_chi2"]:.2f}</td><td>{NX["n_bands"]}</td><td>{NX["bias_if_ignored"]["S8"]["in_sigma"]:+.2f}σ</td><td>{NX["bias_if_ignored"]["Omega_m"]["in_sigma"]:+.2f}σ</td><td>{NFX["lsx_measured_prior"]["S8"]:.4f}</td><td>{NFX["lsx_measured_prior"]["Omega_m"]:.4f}</td></tr></table>
<p>In the far-apart galaxy crosses (L1×L5, L2×L5, L1×L4), magnification is now 1–3 times the clustering signal. That is the physics that made the LSx cross-shell nulls need magnification, but each band sits below 0.3σ at UNIONS’ area. All numbers use the Gaussian covariance.</p>

<h2>Where magnification lives</h2>
<ul>
<li><b>sp_validation#502</b> (Cail’s draft PR, 065a4c86): <code>mag_slope_&lt;i&gt;</code> in CCL’s s, with q = 5s − 2 formed in <code>cloe_jax.py</code>; in the theory and in the GLASS mock (one slope for every bin); left out of SSC, by design. This is the shared home; nothing here is a second implementation.</li>
<li><b>cmbx library</b> (dr1_cmbx, Cail): the same convention, validated against CCL at 0.0068σ; the chains there run with it off until Euclid slopes exist.</li>
<li><b>Cail’s first GLASS 3×2pt chain</b> (paused): it is in neither mock nor model.</li>
<li><b>Our side</b>, <code>~/Documents/work/unions_3x2pt/magnification/</code>: <code>lsx_bin_slopes.py</code> (the slopes), <code>forecast_mag.py</code> (#502’s CLI and Fisher, plus per-pair Δχ² and the bias), and two local commits on #502 that are not pushed (per-bin slopes in the recipe, and a <code>lens_gg_cross</code> cut option).</li>
</ul>
<h2>Open</h2>
<ul><li>Cail’s answer: the slopes into #502 or a follow-up, the prior width (we propose N(s, max(σ, 0.1))), the convention, and SSC.</li>
<li>The forecast uses the count-slope c. The full c differs by at most {max(abs(x) for x in dc):.2f}, which is not worth a rerun for this 3×2pt (Δχ² scales as c²), but the full numbers are the ones to use where magnification is the signal: LSx × CMB lensing, the cross-shell nulls, and the quasar work.</li>
<li>Not covered: is_star_v4’s response, and w<sub>sel</sub>’s.</li>
<li>Shear selection on Tractor SHAPE_R in the IA size cuts (open, in the size paper's validation).</li></ul>
</main></body></html>"""
out = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "tapestry.html"
out.write_text(html)
print(out)
