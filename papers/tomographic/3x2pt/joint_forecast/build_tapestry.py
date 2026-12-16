"""Build the self-contained tapestry.html of the joint 3x2pt forecast.

Figures are inlined and every forecast number on the page is read from results/*.json.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = Path("/home/cmurray/pando/.felt/ocarina/coordinator-nibi/joint-3x2pt-forecast/tapestry.html")
X1, XM, XA = "X=1", "X free on MagLim", "X free on all lenses"

D = json.loads((RES / "lcdm_forecasts.json").read_text())
W = json.loads((RES / "w0wa_forecasts.json").read_text())
A = json.loads((RES / "survey_assumptions.json").read_text())
U = json.loads((RES / "unions_maglim.json").read_text())
C, L, T2, XD, AB, SE = (D[k] for k in ("combos", "lens_samples", "lens_samples_2x2", "x_deficit", "ablation", "sensitivity"))


def fom(s, o, x=X1):
    return L[s][o][x]["FoM_S8_Omega_m"]


def s8(s, o, x=X1):
    return L[s][o][x]["sigma_S8"]


def om(s, o, x=X1):
    return L[s][o][x]["sigma_Omega_m"]


def figure(name, caption, alt):
    src = base64.b64encode((HERE / "figures" / name).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{src}" alt="{alt}"><figcaption>{caption}</figcaption></figure>'


def table(head, rows, num_from=1):
    th = "".join(f'<th{" class=n" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def row(cells, cls="", num_from=1):
    return f'<tr class="{cls}">' + "".join(f'<td{" class=n" if i >= num_from else ""}>{c}</td>' for i, c in enumerate(cells)) + "</tr>"


def hero_bars():
    """FoM per survey: shear, what LSx adds, what MagLim at z > 0.55 adds; tick where X is free on every lens."""
    out, w, top = [], 520.0, fom("all", "lsx_mlhi") * 1.02
    for i, (k, name) in enumerate((("unions", "UNIONS"), ("decade", "DECADE"), ("des", "DES Y6"), ("all", "All three"))):
        y = 26 + 44 * i
        x = [fom(k, o) / top * w for o in ("shear", "lsx", "lsx_mlhi")]
        t = fom(k, "lsx_mlhi", XA) / top * w
        out.append(f'<text x="92" y="{y + 17}" text-anchor="end" class="b">{name}</text>')
        for a, b, c in ((0, x[0], "s1"), (x[0] + 2, x[1], "s2"), (x[1] + 2, x[2], "s3")):
            out.append(f'<rect x="{104 + a:.1f}" y="{y}" width="{b - a:.1f}" height="24" class="{c}"/>')
        out.append(f'<line x1="{104 + t:.1f}" x2="{104 + t:.1f}" y1="{y - 5}" y2="{y + 29}" class="tick"/>')
        out.append(f'<text x="{112 + x[2]:.1f}" y="{y + 17}">{fom(k, "lsx_mlhi"):,.0f}</text>')
    return (
        '<svg viewBox="0 0 690 212" role="img" aria-label="Figure of merit per survey, split by lens sample">'
        '<rect x="104" y="2" width="12" height="12" class="s1"/><text x="121" y="12">shear</text>'
        '<rect x="176" y="2" width="12" height="12" class="s2"/><text x="193" y="12">+ LSx</text>'
        '<rect x="250" y="2" width="12" height="12" class="s3"/><text x="267" y="12">+ MagLim, z &gt; 0.55</text>'
        '<line x1="408" x2="408" y1="0" y2="16" class="tick"/><text x="415" y="12">total if X is free in every lens bin</text>'
        + "".join(out) + "</svg>")


def main_table():
    head = ["Combination", "deg²", "σ(S₈)", "σ(Ωₘ)", "FoM", "FoM over LSx alone",
            "σ(S₈), X free on MagLim", "FoM, X free on MagLim", "FoM, X free on all"]
    rows = []

    def lens_row(s, o, name, cls=""):
        c = L[s][o]
        base = "unions" if s.startswith("unions") else "all" if s.startswith("all") else s
        has_ml, has_lsx = "ml" in o, "lsx" in o
        rows.append(row([
            name, f'{c[X1]["area_deg2"]:,.0f}', f'{s8(s, o):.4f}', f'{om(s, o):.4f}', f'{fom(s, o):,.0f}',
            "reference" if o == "lsx" else "–" if o == "shear" else f'×{fom(s, o) / fom(base, "lsx"):.2f}',
            f'{s8(s, o, XM):.4f}' if has_ml else "–", f'{fom(s, o, XM):,.0f}' if has_ml else "–",
            f'{fom(s, o, XA):,.0f}' if has_lsx or has_ml else "–"], cls))

    def combo_row(k, name):
        c = C[k]
        rows.append(row([name, f'{c["area_deg2"]:,.0f}', f'{c["sigma_S8"]:.4f}', f'{c["sigma_Omega_m"]:.4f}',
                         f'{c["FoM_S8_Omega_m"]:,.0f}', "–", "–", "–", "–"]))

    def group(name):
        rows.append(f'<tr class="g"><td colspan="{len(head)}">{name}</td></tr>')

    group("UNIONS v2")
    lens_row("unions", "shear", "shear")
    lens_row("unions", "lsx", "LSx")
    lens_row("unions", "ml6", "MagLim-type, 6 bins")
    lens_row("unions", "lsx_mlhi", "LSx + MagLim-type z &gt; 0.55", "hi")
    lens_row("unions", "lsx_ml6", "LSx + MagLim-type, 6 bins")
    lens_row("unions_full", "lsx_mlhi", "LSx + MagLim-type z &gt; 0.55, at DES density")
    group("DES Y6")
    lens_row("des", "shear", "shear")
    lens_row("des", "lsx", "LSx")
    lens_row("des", "ml", "MagLim++ without bin 2 (DES’s own choice)")
    lens_row("des", "ml6", "MagLim++, 6 bins")
    lens_row("des", "lsx_mlhi", "LSx + MagLim++ z &gt; 0.55", "hi")
    lens_row("des", "lsx_ml6", "LSx + MagLim++, 6 bins")
    group("DECADE (north + south)")
    lens_row("decade", "shear", "shear")
    lens_row("decade", "lsx", "LSx")
    lens_row("decade", "ml6", "DES-like MagLim, 6 bins")
    lens_row("decade", "lsx_mlhi", "LSx + DES-like MagLim z &gt; 0.55", "hi")
    lens_row("decade", "lsx_ml6", "LSx + DES-like MagLim, 6 bins")
    group("Pairs (LSx everywhere; MagLim z &gt; 0.55 in DES only)")
    combo_row("unions_des_lsx", "UNIONS + DES")
    combo_row("unions_decade_lsx", "UNIONS + DECADE")
    combo_row("des_decade_lsx", "DES + DECADE")
    group("All three shear surveys")
    lens_row("all", "shear", "shear")
    lens_row("all", "lsx", "LSx")
    combo_row("full_3x2", "LSx, MagLim z &gt; 0.55 in DES only")
    lens_row("all", "ml6", "MagLim-type, 6 bins")
    lens_row("all", "lsx_mlhi", "LSx + MagLim-type z &gt; 0.55 everywhere", "hi")
    lens_row("all", "lsx_ml6", "LSx + MagLim-type, 6 bins")
    return table(head, rows)


def two_by_two_table():
    rows = []
    for s, name in (("unions", "UNIONS"), ("des", "DES Y6"), ("decade", "DECADE")):
        for o, lab in (("lsx", "LSx"), ("ml6", "MagLim, 6 bins"), ("lsx_mlhi", "LSx + MagLim z &gt; 0.55")):
            a, b = T2[s][o], L[s][o]
            rows.append(row([f"{name}, {lab}", f'{a[X1]["sigma_S8"]:.3f}', f'{a[XA]["sigma_S8"]:.3f}',
                             f'{b[X1]["sigma_S8"]:.4f}', f'{b[XA]["sigma_S8"]:.4f}']))
    return table(["σ(S₈)", "no shear, X = 1", "no shear, X free", "with shear, X = 1", "with shear, X free"], rows)


def deficit_table():
    rows = []
    for s, name in (("unions", "UNIONS"), ("des", "DES Y6"), ("decade", "DECADE"), ("all", "All three")):
        for key, lab in (("lsx: LSx L1-L5", "LSx lenses, all five bins low"), ("ml6: MagLim M1-M6", "MagLim, all six bins low"),
                         ("ml6: MagLim M2 alone", "MagLim, bin 2 alone low"), ("lsx_mlhi: MagLim M3-M6", "LSx + MagLim z &gt; 0.55, MagLim low")):
            q = XD[s][key]
            rows.append(row([f"{name}: {lab}", f'{q["shift_S8"]:+.4f}', f'{q["shift_S8_sigma"]:+.2f}σ', f'{q["shift_Omega_m"]:+.4f}',
                             f'{q["shift_Omega_m_sigma"]:+.2f}σ', f'{q["chi2"]:.0f}']))
    return table(["True X = 0.9, fitted as 1", "ΔS₈", "", "ΔΩₘ", "", "Δχ² left in the fit"], rows)


def sample_table():
    s = A["surveys"]
    rows = []
    tags = {"lsx": ("LSx on UNIONS", "measured", "measured", "0.008, 3%"), "des_maglim": ("DES Y6 MagLim++", "measured", "measured", "0.006–0.013, 3–10% (paper)"),
            "unions_maglim": ("MagLim-type on UNIONS", "measured", "measured", "0.015, 10% (assumed)"),
            "decade_maglim": ("MagLim on DECADE", "assumed = DES", "DES, 0.02(1+z) broader", "0.010–0.020, 7–15% (assumed)")}
    for k, (name, dn, nz, pr) in tags.items():
        v = s[k]
        rows.append(row([name, " ".join(f"{x:.3f}" for x in v["n_gal"]), f'{v["n_gal_total"]:.2f}', dn, nz, pr], num_from=9))
    return table(["Lens sample", "density per bin, arcmin⁻²", "total", "density is", "n(z) is", "prior on mean z, width"], rows, 9)


def spec_table():
    rows = []
    for b in U["total"]["bins"]:
        d, e = b["spec"]["deep"], b["spec"]["desi"]
        rows.append(row([f'M{b["bin"]}', f'{b["density_arcmin2"]:.3f}', f'{A["surveys"]["des_maglim"]["n_gal"][b["bin"] - 1]:.3f}',
                         f'{b["mean_z"]:.3f}', f'{d["sigma_nmad"]:.3f} / {d["outliers"]:.0%} ({d["n"]})',
                         f'{e["sigma_nmad"]:.3f} / {e["outliers"]:.0%} ({e["n"]:,})', f'{b["shared_share"]:.1%}']))
    return table(["Bin", "UNIONS density", "DES density", "⟨z⟩", "deep spectra: scatter / outliers (N)",
                  "DESI spectra: scatter / outliers (N)", "also in LSx"], rows)


def systematics_table():
    rows = []
    for k, n in (("fix_baryons", "baryonic feedback"), ("fix_lens_bias", "linear lens bias"), ("fix_source_dz", "source mean redshifts"),
                 ("fix_m", "shear calibration"), ("fix_ia", "intrinsic alignments"), ("fix_lens_dz_mag", "lens n(z) and magnification"),
                 ("fix_all_sys", "all of them")):
        a = AB["ml__" + k]
        rows.append(row([n, f'{a["gain_S8_pct"]:.0f}%', f'{a["gain_Om_pct"]:.0f}%', f'×{a["fom_ratio"]:.2f}']))
    return table(["Known perfectly", "σ(S₈) shrinks by", "σ(Ωₘ) shrinks by", "FoM"], rows)


def w_table():
    rows = []
    for k, n in (("unions_lsx", "UNIONS + LSx"), ("des_3x2", "DES Y6 3×2pt"), ("des_lsx", "DES Y6 + LSx + MagLim z &gt; 0.55"),
                 ("full_3x2", "All three, LSx, MagLim in DES only"), ("full_3x2_ml", "All three, LSx + MagLim z &gt; 0.55")):
        a, b = W["standalone"][k], W["with_planck_early_prior"][k]
        rows.append(row([n, f'{a["sigma_wp"]:.3f}', f'{a["FoM_DETF"]:.1f}', f'{b["sigma_wp"]:.3f}', f'{b["FoM_DETF"]:.1f}']))
    return table(["", "σ(w_p)", "DETF FoM", "σ(w_p), CMB prior", "DETF FoM, CMB prior"], rows)


def provenance_table():
    names = dict(unions="UNIONS v2 sources", des_sources="DES Y6 sources", decade_ngc="DECADE north sources", decade_sgc="DECADE south sources",
                 lsx="LSx v0.92 lenses", des_maglim="DES Y6 MagLim++", unions_maglim="MagLim-type on UNIONS", decade_maglim="MagLim on DECADE")
    what = dict(area_deg2="area", n_eff_sigma_e="n_eff, σ_e", nz="n(z)", sigma_dz="prior on mean z", sigma_m="prior on m", n_gal="density",
                bias="bias", s_mag="magnification slope", sigma_width="prior on n(z) width")
    rows = []
    for k, n in names.items():
        v = A["surveys"][k]
        rows.append(f'<tr class="g"><td colspan="3">{n}: {v["area_deg2"]:,.0f} deg², {v.get("n_eff_total", v.get("n_gal_total")):.2f} arcmin⁻²</td></tr>')
        for q, p in v["provenance"].items():
            tag, _, rest = p.partition(" ")
            rows.append(row([what[q], f'<span class="t {tag.split("/")[0]}">{tag}</span>', html.escape(rest[1:-1] if rest.startswith("(") else rest)], num_from=9))
    return table(["Input", "Origin", "Where from"], rows, 9)


CSS = """
:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--mut:#666;--line:#e7e7e7;--hi:#eaf2fd;--s1:#84b9f3;--s2:#338ced;--s3:#1757ac}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--mut:#9c9c9c;--line:#303030;--hi:#14263b;--s1:#9dc8f7;--s2:#338ced;--s3:#1757ac}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:22px 24px 60px}h1{font-size:1.7rem;line-height:1.2;margin:.1em 0 .4em}h2{font-size:1.25rem;margin:2.2em 0 .5em}
p,li{max-width:88ch}.mut,figcaption{color:var(--mut)}figcaption{font-size:.92rem;max-width:100ch}figure{margin:16px 0}
figure img{width:100%;background:#fff;border:1px solid var(--line);border-radius:6px;cursor:zoom-in}
.first{display:grid;grid-template-columns:1.5fr 1fr;gap:22px;align-items:start}.plate{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 18px}
.plate h3{margin:.1em 0 .4em;font-size:1rem}.plate ul{margin:0;padding-left:18px}.plate li{margin:.35em 0}
svg{width:100%;height:auto}svg text{font:13px system-ui,sans-serif;fill:var(--ink)}svg .b{font-weight:600}.s1{fill:var(--s1)}.s2{fill:var(--s2)}.s3{fill:var(--s3)}
.tick{stroke:var(--ink);stroke-width:2}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:10px 0}
th,td{padding:5px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--mut);font-weight:600}
.n{text-align:right;font-variant-numeric:tabular-nums}.g td{font-weight:600;padding-top:14px}.hi{background:var(--hi)}
.t{padding:1px 7px;border-radius:9px;border:1px solid var(--line);font-size:.8rem}.assumed{border-style:dashed}
@media(max-width:820px){.first{grid-template-columns:1fr}}
#lb{position:fixed;inset:0;z-index:50;background:rgba(10,12,16,.92);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:16px;cursor:zoom-out}
#lb[hidden]{display:none}#lb img{max-width:100%;max-height:85vh;object-fit:contain;background:#fff;border-radius:4px}#lb p{color:#dde3ec;max-width:90ch;font-size:.9rem;margin:0}
#lb button{position:absolute;top:10px;right:14px;font-size:28px;background:none;border:0;color:#fff;cursor:pointer}
"""

JS = """
(()=>{const lb=document.getElementById('lb'),im=lb.querySelector('img'),cap=lb.querySelector('p');
const open=i=>{im.src=i.src;im.alt=i.alt;cap.textContent=i.closest('figure')?.querySelector('figcaption')?.textContent||'';lb.hidden=false;lb.querySelector('button').focus()};
document.querySelectorAll('figure img').forEach(i=>{i.tabIndex=0;i.addEventListener('click',()=>open(i));i.addEventListener('keydown',e=>{if(e.key==='Enter')open(i)})});
lb.addEventListener('click',()=>lb.hidden=true);addEventListener('keydown',e=>{if(e.key==='Escape')lb.hidden=true})})();
"""


def page(body):
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>What a MagLim-type sample adds to UNIONS + DES + DECADE + LSx</title><style>{CSS}</style></head><body><main>{body}</main>"
            f'<div id="lb" hidden role="dialog" aria-modal="true"><button aria-label="Close">×</button><img alt=""><p></p></div><script>{JS}</script></body></html>')


def body():
    g = {k: fom(k, "lsx_mlhi") / fom(k, "lsx") for k in ("unions", "des", "decade", "all")}
    d_om = {k: 100 * (1 - om(k, "lsx_mlhi") / om(k, "lsx")) for k in g}
    d_s8 = {k: 100 * (1 - s8(k, "lsx_mlhi") / s8(k, "lsx")) for k in g}
    loss = {k: 100 * (1 - fom(k, "lsx_mlhi", XA) / fom(k, "lsx_mlhi")) for k in g}
    ml = {k: fom(k, "ml6") / fom(k, "lsx") for k in g}
    lsx_on_ml = {k: fom(k, "lsx_ml6") / fom(k, "ml6") for k in g}
    six = {k: 100 * (fom(k, "lsx_ml6") / fom(k, "lsx_mlhi") - 1) for k in g}
    t = U["total"]["bins"]
    dens = sum(b["density_arcmin2"] for b in t)
    des_n = A["surveys"]["des_maglim"]["n_gal"]
    sh = [sum(r) / n for r, n in zip(A["shared_galaxies_arcmin2"]["des"], des_n)]
    share = U["lsx_in_shape_catalogue"]["share_by_r"]
    full = fom("unions_full", "lsx_mlhi") / fom("unions", "lsx")
    now = 100 * (fom("all", "lsx_mlhi") / C["full_3x2"]["FoM_S8_Omega_m"] - 1)
    ratio = [T2[k][o][XA]["sigma_S8"] / T2[k][o][X1]["sigma_S8"] for k in T2 for o in T2[k]]
    worst = XD["all"]["lsx: LSx L1-L5"]
    m2 = XD["des"]["ml6: MagLim M2 alone"]
    return f"""
<div class="mut">Forecast, 16 December 2026</div>
<h1>MagLim-type lenses above z = 0.55 on UNIONS and DECADE would add {now:.0f}% to the joint 3×2pt figure of merit</h1>
<div class="first"><div>{hero_bars()}
<p class="mut">Figure of merit in (S₈, Ωₘ) of a 3×2pt analysis, per shear survey, split by what each lens sample adds.</p></div>
<div class="plate"><h3>Where it stands</h3><ul>
<li><b>Best case, 16,433 deg²:</b> σ(S₈) = {s8("all", "lsx_mlhi"):.4f}, σ(Ωₘ) = {om("all", "lsx_mlhi"):.4f}. With LSx alone: {s8("all", "lsx"):.4f} and {om("all", "lsx"):.4f}.</li>
<li><b>MagLim at z &gt; 0.55 adds {100 * (g["all"] - 1):.0f}% over LSx alone.</b> DES’s existing sample brings {100 * (C["full_3x2"]["FoM_S8_Omega_m"] / fom("all", "lsx") - 1):.0f}%; the other {now:.0f}% on top of that needs the same on UNIONS and DECADE.</li>
<li><b>The gain is mostly Ωₘ</b> ({d_om["all"]:.0f}% tighter); S₈ gains {d_s8["all"]:.0f}%.</li>
<li><b>Freeing the lensing amplitude X in every lens bin costs {min(loss.values()):.0f}–{max(loss.values()):.0f}%</b> of the figure of merit. Assuming X = 1 when it is 0.9 can move S₈ by {abs(worst["shift_S8_sigma"]):.1f}σ. So free it.</li>
<li><b>Neither sample is ready.</b> DECADE has no lens sample. On UNIONS the cut gives {100 * dens / sum(des_n):.0f}% of the DES density, because the shape catalogue misses 35–60% of bright galaxies.</li>
</ul><h3 style="margin-top:.9em">What it needs from you</h3><ul><li>Nothing is blocking. The next step for UNIONS is to check the campaign’s existing frostz lens bins above z = 0.55 against a complete photometric catalogue.</li></ul></div></div>

<h2>What each lens sample is worth</h2>
<p>LSx covers 0.05 &lt; z &lt; 0.55 in five bins. The MagLim-type sample is 17.5 &lt; i &lt; 18 + 4z in the six DES Y6 bins, 0.20 &lt; z &lt; 1.05.
The last three columns drop the assumption that lensing and clustering see the same galaxies in the same way: a free amplitude X multiplies a bin’s galaxy–shear signal, with no prior.</p>
{main_table()}
<ul>
<li><b>Adding MagLim above z = 0.55 to LSx</b> multiplies the figure of merit by {g["unions"]:.2f} (UNIONS), {g["des"]:.2f} (DES) and {g["decade"]:.2f} (DECADE).</li>
<li><b>Six MagLim bins alone beat LSx alone</b> in every survey, by ×{ml["unions"]:.2f}, ×{ml["des"]:.2f} and ×{ml["decade"]:.2f}: on linear scales the extra volume at z &gt; 0.55 counts for more than LSx’s density and narrow n(z). Adding LSx to them is worth a further ×{lsx_on_ml["unions"]:.2f}, ×{lsx_on_ml["des"]:.2f} and ×{lsx_on_ml["decade"]:.2f}.</li>
<li><b>MagLim bins 1 and 2 add little once LSx is there</b> ({six["all"]:.0f}% over all three surveys): they trace the same volume. That small gain leans on linear bias and on a perfect cross-covariance, so the highlighted rows leave them out.</li>
</ul>
{figure("fig_lens_samples.png", "In every survey most of the gain in Ωₘ (lower row) survives with X free. In UNIONS about half of what MagLim adds to S₈ beyond LSx relies on X = 1. Dashed line: shear + LSx.", "sigma S8 and sigma Omega_m per survey and lens sample, for three treatments of X")}

<h2>What it costs not to trust the lens samples</h2>
<p>DES found galaxy–galaxy lensing too weak for the clustering in redMaGiC (Y3, X ≈ 0.87–0.9, arXiv:2105.13545) and in MagLim bin 2 (Y6, dropped from the fiducial analysis, arXiv:2601.14559). LSx has its own spectroscopic n(z), but its X has not been shown to be 1 either, so the table frees it too.</p>
<p><b>With cosmic shear in the fit, the price is small.</b> Shear fixes the amplitude, and the data then measure X for each bin. Without shear the price is severe: σ(S₈) grows {min(ratio):.1f} to {max(ratio):.1f} times, because X and the galaxy bias together absorb the amplitude.</p>
{two_by_two_table()}
<p><b>Assuming X = 1 wrongly is the larger risk.</b> If every LSx bin had X = 0.9, the joint fit would shift S₈ by {worst["shift_S8"]:+.4f} ({worst["shift_S8_sigma"]:+.1f}σ).
The misfit would usually show: the last column is the χ² left over. For comparison, a 10% deficit in DES bin 2 alone gives ΔS₈ = {m2["shift_S8"]:+.4f}, ΔΩₘ = {m2["shift_Omega_m"]:+.4f} and Δχ² = {m2["chi2"]:.0f}; DES found −0.002, +0.011 and an excess of about 26 when it restored that bin.</p>
{deficit_table()}
<p class="mut">In UNIONS and DECADE, MagLim bins 5 and 6 sit too close to the sources to have a galaxy–shear signal under our rule (mean lens redshift at least 0.05 below the source’s), so they contribute clustering only and have no X.</p>

<h2>The MagLim-type samples</h2>
{sample_table()}
<h3>UNIONS: measured on the shape catalogue</h3>
<p>We applied the DES cut to the v2 shape catalogue with frostz redshifts. It yields {dens:.2f} galaxies arcmin⁻², against {sum(des_n):.2f} for DES: {100 * t[0]["density_arcmin2"] / des_n[0]:.0f}% of the DES density in bin 1 and {100 * t[5]["density_arcmin2"] / des_n[5]:.0f}% in bin 6.
The main reason is the parent. The shape catalogue holds only {100 * min(share):.0f}–{100 * max(share):.0f}% of LSx galaxies, depending on magnitude, so a sample cut from a complete photometric catalogue should come close to the DES density. Precision hardly depends on it: the gain over LSx alone rises from ×{g["unions"]:.2f} to ×{full:.2f}. The reason to fix the parent is the clustering itself, which inherits whatever the shape cuts imprint on the sky.</p>
<p>The watershed campaign already has a UNIONS frostz lens sample with fainter, quality-based cuts, denser than this one and drawn from the same shape catalogue. Its clustering passes internal tests after imaging weights. It is not a MagLim cut and is not forecast here, but since density adds little, the UNIONS rows above are a fair guide to what its bins above z = 0.55 would bring.</p>
{figure("fig_unions_maglim.png", "Left: the frostz n(z) of the UNIONS sample (blue) follows the true redshifts of held-out deep spectra under the same cut (orange); bins 1 and 2 lie entirely under LSx (grey). Right: its density is a half to a third of DES’s.", "UNIONS MagLim-type n(z) and density against DES")}
{spec_table()}
<p class="mut">Scatter is σ_NMAD of Δz/(1+z); outliers have |Δz|/(1+z) &gt; 0.15. The DES cut uses total magnitudes and UNIONS has GAaP ones, which are fainter by {U["total"]["i_offset"]:.2f} mag at r ≈ 20.3; we apply that shift everywhere, though it shrinks with magnitude and is untested beyond r = 20.5. With no shift at all, σ(Ωₘ) of UNIONS + LSx + MagLim is {abs(SE["unions_gaap_density"]["gain_Om_pct"]):.0f}% larger.</p>
<h3>DECADE: what a MagLim would look like</h3>
<p>No lens sample exists for DECADE. Its S/N = 10 depth is i = 23.2 (arXiv:2502.17674), and the cut reaches only i = 22.2 at z = 1.05, so counts should match DES. We therefore assume the DES Y6 densities, bias and magnification, broaden n(z) by 0.02(1+z) for the shallower griz photometry, and loosen the redshift priors. Every DECADE + MagLim number rests on that assumption. The sample would also need its own correction for observing conditions over 8,768 deg².</p>

<h2>How overlaps are handled</h2>
<ul>
<li><b>Same sky, same redshift.</b> In DES, LSx contains {100 * sh[0]:.0f}% of MagLim++ bin 1, {100 * sh[1]:.0f}% of bin 2 and {100 * sh[2]:.0f}% of bin 3 (measured by matching), and essentially none of bins 4–6. The highlighted combinations therefore use LSx below z = 0.55 and MagLim above it.</li>
<li><b>When all six bins are used with LSx,</b> the covariance includes every cross-spectrum between the two samples, so shared cosmic variance is counted once. On real data this is fragile: the campaign’s blinded LSx + frostz fit had a 3.1σ pull in Ωₘ from the one LSx bin that shares its volume with a frostz bin, and dropping that bin’s clustering removed it. In the same covariance the shared galaxies add a common shot noise n_shared/(n_i n_j). This term changes the errors by less than 0.1%; the shared volume is what matters.</li>
<li><b>Shear surveys.</b> UNIONS and DES share 11 deg². DECADE excludes DES by construction. Up to 949 deg² of UNIONS could lie inside DECADE, and we remove all of it from DECADE in joint fits; keeping it would raise the figure of merit by {100 * (C["full_3x2_no_ov_sub"]["FoM_S8_Omega_m"] / C["full_3x2"]["FoM_S8_Omega_m"] - 1):.0f}%.</li>
</ul>
{figure("fig1_survey_footprints_nz.png", "Left: the 16,433 deg² of unique shear sky, with the possible UNIONS–DECADE overlap (hatched) removed. Right: source n(z) per survey, and the lenses, LSx below z = 0.55 and MagLim above.", "Survey areas and redshift distributions")}

<h2>All combinations, and what limits them</h2>
{figure("fig2_constraints_ladder.png", "Combining the three shear surveys shrinks S₈; adding lenses shrinks Ωₘ. The MagLim-type sample tightens the full combination further (green against black).", "Contours and error ladder for the survey combinations")}
<p>Baryonic feedback limits S₈ and lens bias limits Ωₘ, with or without MagLim. Source redshifts come next. Shear calibration and intrinsic alignments matter little under the priors used here.</p>
{systematics_table()}
{figure("fig3_systematics_budget.png", "All three surveys with LSx + MagLim z &gt; 0.55. The two lower bars are stress tests: separate alignment amplitudes per survey cost almost nothing, and cutting shear at ℓ = 1000 widens S₈ by " + f"{abs(AB['ml__shear_lmax_1000']['gain_S8_pct']):.0f}%.", "Systematics budget")}
<h3>Dark energy</h3>
<p>3×2pt alone constrains w₀–wₐ weakly. MagLim on UNIONS and DECADE raises the DETF figure of merit from {W["standalone"]["full_3x2"]["FoM_DETF"]:.1f} to {W["standalone"]["full_3x2_ml"]["FoM_DETF"]:.1f}, or from {W["with_planck_early_prior"]["full_3x2"]["FoM_DETF"]:.1f} to {W["with_planck_early_prior"]["full_3x2_ml"]["FoM_DETF"]:.1f} with a CMB prior on the early-universe parameters.</p>
{w_table()}
{figure("fig4_w0wa_forecast.png", "The degeneracy direction is the same for every combination, so more lenses shrink the contour without turning it.", "w0-wa contours")}

<h2>Method, and what could change the numbers</h2>
<p>Fisher matrices from the CLOE-JAX likelihood in <code>sp_validation</code>: HMcode-2020 with feedback, linear bias, NLA alignments, magnification, Gaussian plus super-sample covariance. Shear uses 20 &lt; ℓ &lt; 2000; lenses stop at k = 0.20 h/Mpc (clustering) and 0.15 h/Mpc (galaxy–shear), where we take linear bias to hold. A Fisher matrix takes minutes and lets each choice be varied; with UNIONS + LSx and 300 &lt; ℓ &lt; 1600 it gives σ(S₈) = {C["bench_unions_lsx_first"]["sigma_S8"]:.4f}, against 0.0196 from the earlier UNIONS forecast’s Fisher and 0.022 from its full chain, so read every error here as about 10% optimistic.</p>
<ul>
<li><b>Looser MagLim redshift priors</b> (0.03 on the mean, 20% on the width) widen σ(Ωₘ) by {abs(SE["unions_ml_loose_nz"]["gain_Om_pct"]):.0f}% in UNIONS, {abs(SE["des_ml_loose_nz"]["gain_Om_pct"]):.0f}% in DES and {abs(SE["decade_ml_loose_nz"]["gain_Om_pct"]):.0f}% in DECADE.</li>
<li><b>Tighter LSx redshifts</b> (0.0015 on the mean, as its spectra could allow) narrow σ(Ωₘ) with LSx alone by {SE["unions_lsx_spec_prior"]["gain_Om_pct"]:.0f}–{SE["decade_lsx_spec_prior"]["gain_Om_pct"]:.0f}%. On linear scales the narrow n(z) buys little precision; its value is in not being wrong.</li>
<li><b>Not included:</b> clustering systematics from observing conditions, nonlinear bias, bias evolution inside a bin, cross-correlations between lens bins as data, and one LSx calibration shared across surveys (each survey has its own lens nuisances).</li>
<li><b>X-deficit shifts are linear estimates.</b></li>
</ul>
<details><summary>Where every survey number comes from</summary>{provenance_table()}</details>
<p class="mut">Code: <code>papers/tomographic/3x2pt/joint_forecast/</code> on branch <code>feat/joint-3x2pt-forecast</code> of CosmoStat/sp_validation.</p>
"""


if __name__ == "__main__":
    OUT.write_text(page(body()))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
