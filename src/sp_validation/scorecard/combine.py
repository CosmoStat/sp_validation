"""B modes of independent patches combined: the running all-scale read.

    python -m sp_validation.scorecard.combine --out combined.json --md combined.md \\
        patches/*/stack-1-scorecard.json

Each input is a scorecard (sides ``old``, ``new`` and ``paired``) or one
catalogue's ``bmodes.json`` (side ``cat``). Patches are independent sky, so
per side and sample: COSEBIs combine by inverse covariance (Hartlap-corrected
jackknife), with the χ² of the combined B_n; pure ξ_B signal bins,
pseudo-Cℓ bands and the paired shear ratio by inverse variance. Errors are each patch's own (jackknife
for configuration space; for Cℓ noise-only rotations, and for a paired
C(new) − C(old) the removal error of :func:`measure.paired_pseudo_cl`).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _sides(doc):
    if "bmodes" in doc and "old" not in doc:
        return {"cat": doc["bmodes"]}
    out = {k: doc[k].get("bmodes") for k in ("old", "new")}
    out["paired"] = {
        s: v["bmodes"]
        for s, v in doc.get("paired", {}).get("samples", {}).items()
        if v.get("bmodes")
    }
    return out


def _area(doc):
    return (doc.get("old") or doc).get("meta", {}).get("area_deg2", 0.0)


def _ivar(vals):
    v = np.array([x["value"] for x in vals])
    w = 1.0 / np.array([x["sigma"] for x in vals]) ** 2
    m, s = float(np.sum(v * w) / w.sum()), float(1.0 / np.sqrt(w.sum()))
    return dict(value=m, sigma=s, snr=m / s, n=len(vals))


def _cosebis(cs, npatches):
    F = b = 0.0
    for c, n in zip(cs, npatches):
        B, C = np.array(c["Bn"]), np.array(c["cov_Bn"])
        Ci = (n - len(B) - 2) / (n - 1) * np.linalg.inv(C)
        F, b = F + Ci, b + Ci @ B
    C = np.linalg.inv(F)
    B = C @ b
    # The per-mode S/N of the union is calibrated against mock twins; its χ² is not
    # χ²(6) (twin mean 12–13 at 1–250′), so no analytic PTE is formed from it.
    return dict(
        Bn=B.tolist(),
        snr=(B / np.sqrt(np.diag(C))).tolist(),
        chi2=float(B @ F @ B),
        n=len(cs),
    )


def _get_cp(b):
    return (b.get("close_pairs") or {}).get("radii")


def combine(docs):
    """``{side: {sample: {...}}}`` of the B modes of ``docs`` (loaded JSON)."""
    out = {}
    per = [(_sides(d), _area(d)) for d in docs]
    for side in sorted({k for s, _ in per for k in s}):
        out[side] = {}
        samples = sorted({x for s, _ in per for x in (s.get(side) or {})})
        for smp in samples:
            bs = [(s[side][smp], a) for s, a in per if (s.get(side) or {}).get(smp)]
            r = dict(n_patches=len(bs), area_deg2=sum(a for _, a in bs), cosebis={})
            for cut in bs[0][0]["cosebis"]:
                have = [b for b, _ in bs if cut in b["cosebis"]]
                r["cosebis"][cut] = _cosebis(
                    [b["cosebis"][cut] for b in have], [b["npatch"] for b in have]
                )
            sig = [b["pure_eb"].get("signal_bins") for b, _ in bs]
            if all(sig):
                r["xi_B"] = {k: _ivar([x[k] for x in sig]) for k in sig[0]}
            cl = [b.get("pseudo_cl") for b, _ in bs]
            if all(cl):
                if "delta" in cl[0]:
                    r["cl"] = {
                        key: {
                            band: _ivar([c[key]["bands"][band] for c in cl])
                            for band in cl[0][key]["bands"]
                        }
                        for key in ("delta", "diff_field")
                    }
                elif "bands" in cl[0]:
                    r["cl"] = {
                        "bb": {
                            band: _ivar([c["bands"][band] for c in cl])
                            for band in cl[0]["bands"]
                        }
                    }
            sx = [b.get("star_cross") for b, _ in bs]
            if all(sx):

                def four(ys):
                    return {
                        k: {
                            band: _ivar([y[k]["bands"][band] for y in ys])
                            for band in ys[0][k]["bands"]
                        }
                        for k in ("cross_BB", "cross_EE", "auto_BB", "auto_EE")
                    }

                r["star_cross"] = {}
                for st in sx[0]:
                    if all(st in x for x in sx):
                        r["star_cross"][st] = four([x[st] for x in sx])
                        if all("bright" in x[st] for x in sx):
                            r["star_cross"][st]["bright"] = four(
                                [x[st]["bright"] for x in sx]
                            )
            sr = [b.get("shear_ratio") for b, _ in bs]
            if all(sr):
                r["shear_ratio"] = _ivar(sr)
            cp = [_get_cp(b) for b, _ in bs]
            if all(cp):
                r["close_pairs"] = {
                    rad: {
                        band: _ivar([c[rad]["removal"]["bands"][band] for c in cp])
                        for band in cp[0][rad]["removal"]["bands"]
                    }
                    for rad in cp[0]
                    if all(rad in c for c in cp)
                }
            out[side][smp] = r
    return out


PAIR_GROUPS = {
    "all ten pairs": lambda a, b: True,
    "bins 1, 2": lambda a, b: b <= 2,
    "a low bin with a high bin": lambda a, b: a <= 2 < b,
    "bins 3, 4": lambda a, b: a >= 3,
}


def bin_pairs(docs):
    """The union's B and EB per tomographic bin pair and group of pairs
    (:func:`score.bin_pairs`): means over runs and over the pairs of a group,
    weighted by the inverse variance of v2.0.1's shape noise in every column.
    Between runs that variance follows the number of galaxies in the two bins,
    so a run counts by the galaxies that have a tomographic bin and not by its
    area; between pairs it is the median over runs of the rotation errors,
    which are too noisy to weight single runs. Errors are jackknifed over runs.
    ``{row: {column: [value, sigma]}}``."""
    from .measure import BIN_PAIRS

    d = [x["bin_pairs"] for x in docs]
    v = {
        f"{k} {c}": np.array([get(x)[k]["value"] for x in d])
        for k in ("bb", "eb")
        for c, get in (
            ("old", lambda x: x["old"]),
            ("new", lambda x: x["new"]),
            ("matched new - old", lambda x: x["matched"]["delta"]),
        )
    }
    v["bb new - old"] = v["bb new"] - v["bb old"]
    n_gal = np.array(
        [
            [x["old"]["catalogue"]["bin_counts"][str(b)] for b in range(1, 5)]
            for x in docs
        ],
        float,
    )
    # N_a N_b over the area with bins, which goes as the number of binned galaxies
    iv = np.array(
        [n_gal[:, a - 1] * n_gal[:, b - 1] / n_gal.sum(axis=1) for a, b in BIN_PAIRS]
    ).T
    iv /= np.median(iv * np.array([x["old"]["bb"]["sigma"] for x in d]) ** 2, axis=0)
    rows = {
        f"{a}{b}": np.array([p == (a, b) for p in BIN_PAIRS], float)
        for a, b in BIN_PAIRS
    }
    rows |= {
        name: np.array([has(*p) for p in BIN_PAIRS], float)
        for name, has in PAIR_GROUPS.items()
    }
    n = len(d)
    out = {}
    for name, g in rows.items():
        out[name] = {}
        w = iv @ g
        for c, x in v.items():
            y = (iv * x) @ g
            loo = (y.sum() - y) / (w.sum() - w)
            out[name][c] = [float(y.sum() / w.sum()), math.sqrt((n - 1) * loo.var())]
    return out


def bright(docs):
    """The union's B and EB of galaxies above ``measure.BRIGHT_SNR``
    (:func:`score.bright`), the columns of :func:`bin_pairs`: a run counts by
    its bright pairs per area, the inverse of its shape-noise variance."""
    d = [x["bright"] for x in docs]
    one = lambda x: x["value"][0]  # noqa: E731
    v = {
        f"{k} {c}": np.array([one(get(x)[k]) for x in d])
        for k in ("bb", "eb")
        for c, get in (
            ("old", lambda x: x["old"]),
            ("new", lambda x: x["new"]),
            ("matched new - old", lambda x: x["matched"]["delta"]),
        )
    }
    v["bb new - old"] = v["bb new"] - v["bb old"]
    w = np.array([x["bright"]["n_old"] ** 2 / _area(x) for x in docs], float)
    n, out = len(d), {}
    for c, x in v.items():
        y = w * x
        loo = (y.sum() - y) / (w.sum() - w)
        out[c] = [float(y.sum() / w.sum()), math.sqrt((n - 1) * loo.var())]
    return out


def table(comb, sample="all"):
    """Markdown: one row per statistic, one column per side."""
    sides = [s for s in ("cat", "old", "new", "paired") if sample in comb.get(s, {})]
    if not sides:
        return ""
    head = {s: comb[s][sample] for s in sides}
    rows = [
        f"| {sample} galaxies | "
        + " | ".join(
            f"{s} ({h['n_patches']} patches, {h['area_deg2']:.0f} deg²)"
            for s, h in head.items()
        )
        + " |",
        "|---" * (len(sides) + 1) + "|",
    ]
    for cut in head[sides[0]]["cosebis"]:
        rows.append(
            f"| COSEBIs B_1–6 {cut.replace('_', '–')}′ S/N per mode (χ²) | "
            + " | ".join(
                " ".join(f"{x:+.1f}" for x in h["cosebis"][cut]["snr"])
                + f" ({h['cosebis'][cut]['chi2']:.1f})"
                if cut in h["cosebis"]
                else "–"
                for h in head.values()
            )
            + " |"
        )
    for k in head[sides[0]].get("xi_B", {}):
        rows.append(
            f"| pure {k} ×10⁷ | "
            + " | ".join(
                f"{h['xi_B'][k]['value'] * 1e7:+.2f} ± {h['xi_B'][k]['sigma'] * 1e7:.2f} ({h['xi_B'][k]['snr']:+.1f}σ)"
                if k in h.get("xi_B", {})
                else "–"
                for h in head.values()
            )
            + " |"
        )
    if any("shear_ratio" in h for h in head.values()):
        rows.append(
            "| shear ratio ξ₊(new × old) / ξ₊(old × old), matched | "
            + " | ".join(
                f"{h['shear_ratio']['value']:.4f} ± {h['shear_ratio']['sigma']:.4f}"
                if "shear_ratio" in h
                else "–"
                for h in head.values()
            )
            + " |"
        )
    bands = next((h["cl"][k] for h in head.values() for k in h.get("cl", {})), {})
    for band in bands:
        cells = []
        for s, h in head.items():
            c = h.get("cl", {})
            parts = [
                f"{c[k][band]['value'] * 1e11:+.3f} ± {c[k][band]['sigma'] * 1e11:.3f}"
                + (" (field Δ)" if k == "diff_field" else "")
                for k in ("bb", "delta", "diff_field")
                if k in c and band in c[k]
            ]
            cells.append("; ".join(parts) or "–")
        rows.append(
            f"| Cℓ^BB ℓ {band.replace('_', '–')} ×10¹¹ | " + " | ".join(cells) + " |"
        )
    for s, h in head.items():
        for rad, bands_ in h.get("close_pairs", {}).items():
            for band in ("2048_2700", "2700_4096"):
                v = bands_.get(band)
                if v:
                    rows.append(
                        f"| {s}: close pairs < {rad}″, C(all) − C(cut) ℓ {band.replace('_', '–')} ×10¹¹ | "
                        + " | ".join(
                            f"{v['value'] * 1e11:+.3f} ± {v['sigma'] * 1e11:.3f}"
                            if x == s
                            else ""
                            for x in head
                        )
                        + " |"
                    )
    return "\n".join(rows) + "\n"


DIFF_BANDS = ("1000_1500", "1000_2048")


def diff_rows(names, docs, comb):
    """Markdown: per patch and for the union, the difference field's Cℓ^BB
    and its B and E crosses with each side's star residuals (×10¹¹, noise-only
    errors), beside the patch's exposures, seeing and star density."""

    def cell(v, scale=1e11, nd=2):
        return (
            f"{v['value'] * scale:+.{nd}f} ± {v['sigma'] * scale:.{nd}f}" if v else "–"
        )

    blabel = " / ".join(b.replace("_", "–") for b in DIFF_BANDS)
    rows = [
        f"Difference field d = new − old on matched galaxies, all galaxies, ℓ {blabel}; ×10¹¹ (BB of d) and ×10¹² (crosses); "
        "errors noise-only from rotations.",
        "",
        "| patch | deg² | exposures | seeing ″ | stars/deg² (old, new) | BB of d | d × δe_old BB | d × δe_new BB | d × δe_old EE | d × δe_new EE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def bands(x):
        """A per-patch summary's bands, or a combined {band: value} as is."""
        return x.get("bands", x) if x else None

    def three(x, scale, nd):
        x = bands(x)
        return " / ".join(cell(x.get(b), scale, nd) for b in DIFF_BANDS) if x else "–"

    def row(name, area, pc, sx, ctx):
        def cr(st, k):
            return three((sx or {}).get(st, {}).get(k), 1e12, 1)

        return (
            f"| {name} | {area:.1f} | {ctx[0]} | {ctx[1]} | {ctx[2]} | {three(pc, 1e11, 2)} | "
            f"{cr('old', 'cross_BB')} | {cr('new', 'cross_BB')} | {cr('old', 'cross_EE')} | {cr('new', 'cross_EE')} |"
        )

    for name, d in zip(names, docs):
        b = ((d.get("paired") or {}).get("samples", {}).get("all") or {}).get(
            "bmodes"
        ) or {}
        pc = (b.get("pseudo_cl") or {}).get("diff_field")
        sx = b.get("star_cross") or {}
        ctx = (
            sx.get("new", {}).get("n_exposures", "–"),
            f"{sx['new']['seeing_median']:.2f}" if "new" in sx else "–",
            ", ".join(
                f"{sx[s]['stars_per_deg2']:.0f}" for s in ("old", "new") if s in sx
            )
            or "–",
        )
        rows.append(row(name, _area(d), pc, sx, ctx))
    u = comb.get("paired", {}).get("all")
    if u:
        rows.append(
            row(
                f"**union ({u['n_patches']})**",
                u["area_deg2"],
                u.get("cl", {}).get("diff_field"),
                u.get("star_cross"),
                ("", "", ""),
            )
        )
    return "\n".join(rows) + "\n"


def _ratio(x, y):
    """x / y with first-order errors, x and y independent."""
    v = x["value"] / y["value"]
    return dict(
        value=v, sigma=float(np.hypot(x["sigma"], v * y["sigma"]) / abs(y["value"]))
    )


def star_traced(sx, sign, band):
    """One side's star-traced share of the difference field's BB in ``band``,
    for d = a·δe_new − b·δe_old + untraced with the two star fields
    uncorrelated: X = (d × δe) = sign·k·S in both E and B, S = the star
    field's own spectrum, k = a (new, sign +1) or b (old, sign −1). k is the
    inverse-variance mean of sign·X/S over E and B, each where S is detected
    at 2σ; the share is k·sign·X^BB. Returns (k, sources, share) or None."""
    ks, src = [], ""
    for m in ("BB", "EE"):
        X, S = sx["cross_" + m][band], sx["auto_" + m][band]
        if S["value"] > 2 * S["sigma"]:
            k = _ratio(X, S)
            ks.append(dict(value=sign * k["value"], sigma=k["sigma"]))
            src += m[0]
    if not ks:
        return None
    k = _ivar(ks)
    X = sx["cross_BB"][band]
    v = k["value"] * sign * X["value"]
    return (
        k,
        src,
        dict(
            value=v,
            sigma=float(np.hypot(k["value"] * X["sigma"], X["value"] * k["sigma"])),
        ),
    )


def traced_rows(names, docs, comb):
    """Markdown: the difference field's BB split into star-traced new
    (a·X_new), star-traced old (−b·X_old) and the untraced rest, per patch and
    for the union, from all reserve stars and from the bright half, with the
    star fields S and crosses X they come from (noise-only errors)."""

    def c(v, scale, nd):
        return (
            f"{v['value'] * scale:+.{nd}f} ± {v['sigma'] * scale:.{nd}f}" if v else "–"
        )

    def per_band(f):
        return " / ".join(f(b) for b in DIFF_BANDS)

    blabel = " / ".join(b.replace("_", "–") for b in DIFF_BANDS)
    srows = [
        f"Star fields behind the split, ℓ {blabel}, ×10¹²: S = each side's star residual field δe's own spectrum, "
        "X = its cross with d; bright = the brighter half of each side's reserve stars.",
        "",
        "| patch | stars | S_new BB | S_old BB | X_new BB | X_old BB | S_new EE | S_old EE | X_new EE | X_old EE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [
        f"Difference-field B: star-traced new / star-traced old / untraced, ℓ {blabel}, ×10¹¹. "
        "d = a·δe_new − b·δe_old + untraced; a and b are the inverse-variance mean of X/S over B and E (letters: the modes "
        "whose star field S is detected at 2σ), the shares a·X_new^BB and −b·X_old^BB; noise-only errors.",
        "",
        "| patch | stars | a | b | BB of d | star-traced new | star-traced old | untraced |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def emit(name, sx, dbb):
        for lab, get in (
            ("all", lambda s: sx.get(s)),
            ("bright", lambda s: (sx.get(s) or {}).get("bright")),
        ):
            new, old = get("new"), get("old")
            if not (new and old):
                continue
            srows.append(
                f"| {name} | {lab} | "
                + " | ".join(
                    per_band(
                        lambda b, x=x, k=k: c(
                            x[k][b] if "bands" not in x[k] else x[k]["bands"][b],
                            1e12,
                            1,
                        )
                    )
                    for k in ("auto_BB", "cross_BB", "auto_EE", "cross_EE")
                    for x in (new, old)
                )
                + " |"
            )

            def nb(x):
                return {
                    k: (x[k]["bands"] if "bands" in x[k] else x[k])
                    for k in ("cross_BB", "cross_EE", "auto_BB", "auto_EE")
                }

            tn = {b: star_traced(nb(new), 1, b) for b in DIFF_BANDS}
            to = {b: star_traced(nb(old), -1, b) for b in DIFF_BANDS}

            def k_cell(t):
                return " / ".join(
                    f"{t[b][0]['value']:+.2f} ± {t[b][0]['sigma']:.2f} ({t[b][1]})"
                    if t[b]
                    else "–"
                    for b in DIFF_BANDS
                )

            def un(b):
                if not (dbb and tn[b] and to[b]):
                    return "–"
                v = dbb[b]["value"] - tn[b][2]["value"] - to[b][2]["value"]
                return c(
                    dict(
                        value=v,
                        sigma=float(
                            np.sqrt(
                                dbb[b]["sigma"] ** 2
                                + tn[b][2]["sigma"] ** 2
                                + to[b][2]["sigma"] ** 2
                            )
                        ),
                    ),
                    1e11,
                    2,
                )

            rows.append(
                f"| {name} | {lab} | {k_cell(tn)} | {k_cell(to)} | {per_band(lambda b: c(dbb[b], 1e11, 2) if dbb else '–')} | "
                f"{per_band(lambda b: c(tn[b][2], 1e11, 2) if tn[b] else '–')} | {per_band(lambda b: c(to[b][2], 1e11, 2) if to[b] else '–')} | {per_band(un)} |"
            )

    for name, d in zip(names, docs):
        b = ((d.get("paired") or {}).get("samples", {}).get("all") or {}).get(
            "bmodes"
        ) or {}
        pc = (b.get("pseudo_cl") or {}).get("diff_field")
        emit(name, b.get("star_cross") or {}, pc["bands"] if pc else None)
    u = comb.get("paired", {}).get("all")
    if u and u.get("star_cross"):
        emit(
            f"**union ({u['n_patches']})**",
            u["star_cross"],
            u.get("cl", {}).get("diff_field"),
        )
    return "\n".join(rows) + "\n\n" + "\n".join(srows) + "\n"


LEAK = (
    ("delta_alpha_new_psf", "on the new PSF model"),
    ("delta_alpha_corr", "corrected"),
    ("delta_alpha", "on v2.0.1's PSF model"),
)


def leak_rows(names, docs):
    """Markdown: per patch and for the union (inverse variance), the paired
    leakage change Δα of matched galaxies, all and per bin: the slope of
    d = e_new − e_old on the new catalogue's PSF model, corrected for each
    side's β, η, and the raw slope on v2.0.1's PSF model (which also carries
    v2.0.1's own PSF model error leaving its galaxies)."""
    samples = [
        s
        for s in ("all", "bin1", "bin2", "bin3", "bin4")
        if any(s in ((d.get("paired") or {}).get("samples") or {}) for d in docs)
    ]
    rows = [
        "Paired leakage Δα = α(new) − α(old) on matched galaxies, per cell: "
        + " / ".join(lab for _, lab in LEAK)
        + " (jackknife errors).",
        "",
        "| patch | deg² | " + " | ".join(samples) + " |",
        "|---" * (len(samples) + 2) + "|",
    ]

    def get(d, smp, k):
        x = ((d.get("paired") or {}).get("samples") or {}).get(smp) or {}
        return (
            dict(value=x[k], sigma=x["sigma_" + k])
            if k in x and x.get("sigma_" + k)
            else None
        )

    def cell(vals):
        return " / ".join(
            f"{v['value']:+.4f} ± {v['sigma']:.4f}" if v else "–" for v in vals
        )

    for name, d in zip(names, docs):
        rows.append(
            f"| {name} | {_area(d):.1f} | "
            + " | ".join(cell([get(d, s, k) for k, _ in LEAK]) for s in samples)
            + " |"
        )
    union = []
    for s in samples:
        u = []
        for k, _ in LEAK:
            v = [x for x in (get(d, s, k) for d in docs) if x]
            u.append(_ivar(v) if v else None)
        union.append(cell(u))
    rows.append(
        f"| **union ({len(docs)})** | {sum(_area(d) for d in docs):.1f} | "
        + " | ".join(union)
        + " |"
    )
    return "\n".join(rows) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="+", help="scorecard.json or bmodes.json files")
    p.add_argument("--out", required=True)
    p.add_argument("--md", help="markdown table of all galaxies")
    a = p.parse_args(argv)
    docs = [json.loads(Path(f).read_text()) for f in a.inputs]
    comb = dict(inputs=a.inputs, combined=combine(docs))
    Path(a.out).write_text(json.dumps(comb, indent=1) + "\n")
    if a.md:
        names = [
            Path(f).parent.name + "/" + Path(f).name.replace("-scorecard.json", "")
            for f in a.inputs
        ]
        Path(a.md).write_text(
            table(comb["combined"])
            + "\n"
            + diff_rows(names, docs, comb["combined"])
            + "\n"
            + traced_rows(names, docs, comb["combined"])
            + "\n"
            + leak_rows(names, docs)
        )


if __name__ == "__main__":
    main()
