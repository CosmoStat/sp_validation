"""Figures and a headline table of one scorecard: the release against a stack.

    python -m sp_validation.scorecard.figures scorecard.json --stem DIR/stack-1 --label stack-1

Writes ``<stem>-{leakage,bmodes,rho-tau,stars,info}.png`` and ``<stem>-headline.md``.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OLD, NEW = "#7f7f7f", "#1f5fa8"
SAMPLES = ("all", "bin1", "bin2", "bin3", "bin4")


def _get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def leakage(sc, path, labels):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(SAMPLES))
    for off, side, c in ((-0.12, "old", OLD), (0.12, "new", NEW)):
        lk = sc[side].get("leakage", {})
        for i, (key, sig, axis, scale) in enumerate(
            (("alpha", "sigma_alpha", ax[0], 1), ("beta", "sigma_beta", ax[1], 1))
        ):
            v = [_get(lk, s, key) for s in SAMPLES]
            e = [_get(lk, s, sig) for s in SAMPLES]
            ok = [j for j in range(len(v)) if v[j] is not None]
            axis.errorbar(
                x[ok] + off,
                [v[j] for j in ok],
                [e[j] for j in ok],
                fmt="o",
                color=c,
                label=labels[side],
            )
        r = [_get(lk, s, "bands", "1_250", "mean_ratio") for s in SAMPLES]
        e = [_get(lk, s, "bands", "1_250", "sigma") for s in SAMPLES]
        ok = [j for j in range(len(r)) if r[j] is not None]
        ax[2].errorbar(
            x[ok] + off,
            [100 * r[j] for j in ok],
            [100 * e[j] for j in ok],
            fmt="o",
            color=c,
        )
    for a, t in zip(
        ax, ("α (PSF leakage)", "β (PSF model error)", "ξ_sys/ξ₊ over 1–250′ (%)")
    ):
        a.set_xticks(x, SAMPLES)
        a.axhline(0, color="k", lw=0.5)
        a.set_title(t)
    ax[1].axhline(1, color="k", lw=0.5, ls=":")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bmodes(sc, path, labels, s="all"):
    """All-scale B modes of one sample: COSEBIs on 1–250′ and 1–20′, pure ξ_B±
    in fine θ bins, pseudo-Cℓ BB, and the paired view (Δ = new − old)."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    pb = _get(sc, "paired", "samples", s, "bmodes")
    sides = [(-0.1, "old", OLD), (0.1, "new", NEW)]
    for off, side, c in sides + [(0.0, "paired", "#c03a2b")]:
        b = pb if side == "paired" else _get(sc[side], "bmodes", s)
        if b is None:
            continue
        lab = "paired Δ" if side == "paired" else labels[side]
        for a_, cut in zip(ax[0, :2], ("1_250", "1_20")):
            cb = _get(b, "cosebis", cut)
            if cb is None:
                continue
            n = np.arange(1, len(cb["Bn"]) + 1)
            a_.errorbar(
                n + 2 * off, np.array(cb["Bn"]) * 1e10, np.array(cb["sigma_Bn"]) * 1e10,
                fmt="o", color=c, label=f"{lab}: PTE {cb['pte_B']:.2f}",
            )
            a_.set_title(f"COSEBIs B_n, {cut.replace('_', '–')}′")
            a_.set_xlabel("n")
            a_.set_ylabel("B_n × 10¹⁰")
        pe = b.get("pure_eb_fine")
        if pe:
            t = np.array(pe["theta"])
            sd = np.sqrt(np.diag(np.array(pe["cov_B"])))
            nr = len(t)
            for a_, k, sl in ((ax[0, 2], "xip_B", slice(0, nr)), (ax[1, 0], "xim_B", slice(nr, 2 * nr))):
                a_.errorbar(
                    t * (1 + off / 2), t * np.array(pe[k]) * 1e4, t * sd[sl] * 1e4,
                    fmt="o", color=c, label=lab,
                )
                a_.set_xscale("log")
                a_.set_xlabel("θ (arcmin)")
                a_.set_ylabel(f"θ {'ξ₊' if k == 'xip_B' else 'ξ₋'}^B × 10⁴ (arcmin)")
        cl = b.get("pseudo_cl")
        if cl and side != "paired":
            ell = np.array(cl["ell"])
            ax[1, 1].errorbar(
                ell * (1 + off / 3), np.array(cl["cl_bb"]) * 1e11,
                np.array(cl["sigma_noise_only"]) * 1e11, fmt="o", color=c,
                label=f"{lab}: PTE {cl['pte_noise_only']:.2f}",
            )
        elif cl:
            ell = np.array(cl["ell"])
            for key, mk, cc, name in (("delta", "o", c, "C(new) − C(old)"), ("diff_field", "s", "#e69f00", "C of (new − old)")):
                d = cl[key]
                ax[1, 2].errorbar(
                    ell * (1 + (0.03 if key == "diff_field" else 0)), np.array(d["cl"]) * 1e11,
                    np.array(d.get("sigma", d["sigma_noise_only"])) * 1e11, fmt=mk, color=cc, label=name,
                )
    for a_, t in ((ax[1, 1], "pseudo-Cℓ^BB"), (ax[1, 2], "paired pseudo-Cℓ^BB")):
        a_.set_xscale("log")
        a_.set_xlabel("ℓ")
        a_.set_ylabel("Cℓ × 10¹¹")
        a_.set_title(t)
    for a_ in ax.flat:
        a_.axhline(0, color="k", lw=0.5)
        a_.legend(fontsize=7)
    fig.suptitle(f"B modes, {s} galaxies")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def rho_tau(sc, path, labels):
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    names = ["rho0", "rho1", "rho2", "rho3", "rho4", "rho5"]
    for side, c in (("old", OLD), ("new", NEW)):
        rho = _get(sc[side], "stars", "rho")
        if rho is not None:
            t = np.array(rho["theta"])
            for i, nm in enumerate(names):
                a = ax.flat[i]
                a.errorbar(
                    t,
                    t * np.array(rho[nm]["xip"]),
                    t * np.array(rho[nm]["sigma"]),
                    fmt="o-",
                    ms=3,
                    color=c,
                    label=labels[side],
                )
                a.set_title(nm)
        lk = _get(sc[side], "leakage", "all")
        if lk is not None:
            t = np.array(lk["theta"])
            for j, nm in enumerate(("tau0", "tau2")):
                a = ax.flat[6 + j]
                a.errorbar(
                    t,
                    t * np.array(lk["tau"][nm]["xip"]),
                    t * np.array(lk["tau"][nm]["sigma"]),
                    fmt="o-",
                    ms=3,
                    color=c,
                )
                a.set_title(f"{nm} (all)")
    for a in ax.flat:
        a.set_xscale("log")
        a.axhline(0, color="k", lw=0.5)
        a.set_xlabel("θ (arcmin)")
    ax.flat[0].set_ylabel("θ × statistic")
    ax.flat[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def stars(sc, path, labels):
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    panels = (
        ("dT_vs_mag", "δT/T vs magnitude"),
        ("de_vs_mag", "|δe| vs magnitude"),
        ("dT_vs_edge_px", "δT/T vs CCD-edge distance (px)"),
        ("dT_vs_fwhm", "δT/T vs seeing (arcsec)"),
    )
    for side, c in (("old", OLD), ("new", NEW)):
        st = _get(sc[side], "stars")
        if st is None:
            continue
        for a, (k, t) in zip(ax, panels):
            b = st.get(k) or []
            mid = [0.5 * (r["lo"] + r["hi"]) for r in b]
            a.errorbar(
                mid,
                [r["mean"] for r in b],
                [r["se"] for r in b],
                fmt="o-",
                color=c,
                label=labels[side],
            )
            a.set_title(t)
    for a in ax:
        a.axhline(0, color="k", lw=0.5)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def info(sc, path, labels):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(SAMPLES))
    for off, side, c in ((-0.2, "old", OLD), (0.2, "new", NEW)):
        sh = sc[side].get("shear", {})
        for a, k in zip(ax, ("n_eff", "sigma_e", "information")):
            a.bar(
                x + off,
                [_get(sh, s, k) or 0 for s in SAMPLES],
                0.4,
                color=c,
                label=labels[side],
            )
            a.set_title(
                {
                    "n_eff": "n_eff (arcmin⁻²)",
                    "sigma_e": "σ_e",
                    "information": "n_eff/σ_e² (arcmin⁻²)",
                }[k]
            )
    for a in ax:
        a.set_xticks(x, SAMPLES)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fmt(v, e=None, scale=1, nd=3):
    if v is None:
        return "–"
    s = f"{v * scale:+.{nd}f}"
    return s + (f" ± {e * scale:.{nd}f}" if e is not None else "")


TWIN_PTES = (
    ("alpha_1pt", "empirical_pte_two_sided", "α 1-pt"),
    ("tau_fit_chi2", "empirical_pte", "τ χ²"),
    ("cosebis_1_250", None, "COSEBIs 1–250′"),
    ("cosebis_1_12", None, "1–12′"),
    ("pure_eb", None, "pure ξ_B"),
    ("pseudo_cl_bb", None, "Cℓ^BB"),
)


def twin_rows(twins, row):
    """Empirical PTEs of each side's data among its mock twins
    (``<label>-twins.json`` beside the scorecard, from the mock-twins
    thread), per sample."""
    head = " / ".join(t for *_, t in TWIN_PTES)
    for s in SAMPLES:
        cells = []
        for side in ("old", "new"):
            d = _get(twins.get(side), s, "data")
            if d is None:
                cells.append("–")
                continue
            vals = []
            for key, field, _ in TWIN_PTES:
                v = _get(d, key, field) if field else _get(d, "empirical_pte", key)
                vals.append("–" if v is None else f"{v:.2f}")
            cells.append(" / ".join(vals))
        if any(c != "–" for c in cells):
            n = _get(twins.get("old") or twins.get("new"), "n", "clean")
            row(f"{s}: twin PTE {head} ({n} twins)", *cells)


PAIRED_TWIN_LEAVES = (
    ("Δα", "delta_alpha"),
    ("ΔCOSEBIs 1–250′ χ²", "bmodes/cosebis/1_250/chi2_B"),
    ("1–12′ χ²", "bmodes/cosebis/1_12/chi2_B"),
    ("pure ξ_B χ²", "bmodes/pure_eb/chi2_B"),
    ("shear ratio", "bmodes/shear_ratio/value"),
)


def paired_twin_rows(pt):
    """The paired view against paired mock twins (``<new><@n>-paired-twins.json``):
    per sample, each leaf's data and empirical PTE; for all galaxies also the
    ξ_B signal bins and the paired Cℓ^BB bands."""
    st = pt["stats"]

    def cell(path, scale=1.0):
        v = st.get(path)
        if not v or v.get("empirical_pte") is None:
            return "–"
        return f"{v['data'] * scale:+.3g} (PTE {v['empirical_pte']:.2f})"

    rows = [
        "",
        f"Paired view against {pt['n']} paired twins (data, empirical PTE; χ² one-sided):",
        "",
        "| sample | " + " | ".join(n for n, _ in PAIRED_TWIN_LEAVES) + " |",
        "|---" * (len(PAIRED_TWIN_LEAVES) + 1) + "|",
    ]
    for s in (*SAMPLES, "listed"):
        cells = [cell(f"samples/{s}/{leaf}") for _, leaf in PAIRED_TWIN_LEAVES]
        if any(c != "–" for c in cells):
            rows.append(f"| {s} | " + " | ".join(cells) + " |")
    extra = sorted(
        k for k in st
        if k.startswith("samples/all/bmodes/pure_eb/signal_bins/")
        or (k.startswith("samples/all/bmodes/pseudo_cl/delta/bands/") and k.endswith("/value"))
    )
    if extra:
        rows.append("")
        rows.append(
            "All galaxies, paired: "
            + "; ".join(
                f"{k.split('/')[-2]} {cell(k, 1e7 if 'signal_bins' in k else 1e11)}"
                for k in extra
            )
            + " (ξ_B ×10⁷, Cℓ ×10¹¹)."
        )
    return rows


def headline(sc, labels, twins=None):
    o, n = sc["old"], sc["new"]
    rows = [f"| statistic | {labels['old']} | {labels['new']} |", "|---|---|---|"]

    def row(name, a, b):
        rows.append(f"| {name} | {a} | {b} |")

    row("area (deg²)", f"{o['meta']['area_deg2']:.2f}", f"{n['meta']['area_deg2']:.2f}")
    for s in SAMPLES:
        so, sn = _get(o, "shear", s), _get(n, "shear", s)
        if so and sn:
            row(
                f"{s}: N, n_eff, σ_e, info",
                f"{so['n_gal']:,}, {so['n_eff']:.2f}, {so['sigma_e']:.3f}, {so['information']:.1f}",
                f"{sn['n_gal']:,}, {sn['n_eff']:.2f}, {sn['sigma_e']:.3f}, {sn['information']:.1f}",
            )
    for s in SAMPLES:
        po_, pn_ = (
            _get(o, "leakage", s, "one_point"),
            _get(n, "leakage", s, "one_point"),
        )
        if po_ and pn_:
            row(
                f"{s}: α one-point (e on PSF e)",
                fmt(po_["alpha_1pt"], po_["sigma_alpha_1pt"], 1, 4),
                fmt(pn_["alpha_1pt"], pn_["sigma_alpha_1pt"], 1, 4),
            )
            def by_size(op):
                b = op.get("by_size") or {}
                return " / ".join(
                    fmt(b[k]["alpha"], b[k]["sigma_alpha"], 1, 3) if k in b else "–"
                    for k in ("le3", "3_9")
                ) + (f" ({100 * (1 - b['le3']['weight_fraction']):.0f}% weight > 3)" if "le3" in b else "")

            row(f"{s}: α one-point, T/T_PSF ≤ 3 / 3–9", by_size(po_), by_size(pn_))
            row(
                f"{s}: s_de|p, s_q|p (stars ×10³)",
                f"{po_['s_de_p'] * 1e3:+.2f}, {po_['s_q_p'] * 1e3:+.2f}",
                f"{pn_['s_de_p'] * 1e3:+.2f}, {pn_['s_q_p'] * 1e3:+.2f}",
            )
            row(
                f"{s}: α one-point corrected (v2.0.1 β, η)",
                fmt(po_.get("alpha_corr_v201"), po_.get("sigma_alpha_corr_v201"), 1, 4),
                fmt(pn_.get("alpha_corr_v201"), pn_.get("sigma_alpha_corr_v201"), 1, 4),
            )
            row(
                f"{s}: α one-point corrected (own β, η)",
                fmt(po_["alpha_corr"], po_["sigma_alpha_corr"], 1, 4),
                fmt(pn_["alpha_corr"], pn_["sigma_alpha_corr"], 1, 4),
            )
            row(
                f"{s}: stars ⟨δT/T⟩ ×10³ (galaxy-weighted)",
                f"{po_['mean_dT_over_T'] * 1e3:+.2f}",
                f"{pn_['mean_dT_over_T'] * 1e3:+.2f}",
            )
        lo, ln = _get(o, "leakage", s), _get(n, "leakage", s)
        if lo and ln:
            fo, fn = lo.get("fit"), ln.get("fit")
            setting = (
                f"gls θ ≤ {fo['theta_max']:g}′"
                if fo and fo == fn
                else "gls; FIT SETTINGS DIFFER"
            )
            row(
                f"{s}: α τ-fit ({setting}); χ²/dof",
                f"{fmt(lo['alpha'], lo['sigma_alpha'])}; {lo['chi2']:.0f}/{lo['dof']}",
                f"{fmt(ln['alpha'], ln['sigma_alpha'])}; {ln['chi2']:.0f}/{ln['dof']}",
            )
            row(
                f"{s}: β, η (gls)",
                f"{lo['beta']:+.2f} ± {lo['sigma_beta']:.2f}, {lo['eta']:+.1f} ± {lo['sigma_eta']:.1f}",
                f"{ln['beta']:+.2f} ± {ln['sigma_beta']:.2f}, {ln['eta']:+.1f} ± {ln['sigma_eta']:.1f}",
            )
            row(
                f"{s}: ξ_sys/ξ₊ 1–250′ (%)",
                fmt(
                    lo["bands"]["1_250"]["mean_ratio"],
                    lo["bands"]["1_250"]["sigma"],
                    100,
                    2,
                ),
                fmt(
                    ln["bands"]["1_250"]["mean_ratio"],
                    ln["bands"]["1_250"]["sigma"],
                    100,
                    2,
                ),
            )
    for s in SAMPLES:
        bo, bn = _get(o, "bmodes", s), _get(n, "bmodes", s)
        if bo and bn:
            cuts = list(bo["cosebis"])
            row(
                f"{s}: analytic PTE COSEBIs B {' / '.join(c.replace('_', '–') + '′' for c in cuts)}",
                " / ".join(f"{bo['cosebis'][c]['pte_B']:.2f}" for c in cuts),
                " / ".join(f"{_get(bn, 'cosebis', c, 'pte_B') or np.nan:.2f}" for c in cuts),
            )
    so, sn = _get(o, "stars"), _get(n, "stars")
    if so and sn:
        def outl(x):
            o_ = x.get("outliers")
            return f" ({100 * o_['fraction']:.2f}% outliers)" if o_ else ""

        row(
            "reserve stars, per CCD (median)",
            f"{so['n_stars']:,}, {so['stars_per_ccd_median']:.0f}{outl(so)}",
            f"{sn['n_stars']:,}, {sn['stars_per_ccd_median']:.0f}{outl(sn)}",
        )

        def res(x):
            a = x["all"]
            med = a.get("median_dT_over_T")
            return (
                f"{a['rms_de'] * 1e3:.2f}; {a['mean_dT_over_T'] * 1e3:+.2f}"
                + (f" / {med * 1e3:+.2f}" if med is not None else "")
            )

        rng_ = so.get("mag_range")
        row(
            "star rms δe ×10³; δT/T ×10³ mean / median"
            + (f" (mag {rng_[0]:g}–{rng_[1]:g})" if rng_ else ""),
            res(so),
            res(sn),
        )

        def clean(x):
            c = x.get("clean")
            if not c or "median_dT_over_T" not in c:
                return "–"
            return (
                f"{c['rms_de'] * 1e3:.2f}; {c['mean_dT_over_T'] * 1e3:+.2f} ± {c['se_mean_dT_over_T'] * 1e3:.2f}"
                f" / {c['median_dT_over_T'] * 1e3:+.2f}"
            )

        if so.get("clean"):
            row(
                f"star rms δe ×10³; δT/T ×10³ mean / median (clean, mag {so['clean']['mag'][0]:g}–{so['clean']['mag'][1]:g})",
                clean(so),
                clean(sn),
            )

        def faint(x):
            f = x.get("faint")
            if not f or not f["all"].get("n"):
                return "none"
            a = f["all"]
            if "outlier_fraction" not in a:
                return f"{a['n']}"
            by = ", ".join(
                f"{100 * b['outlier_fraction']:.0f}%"
                for b in f["by_fwhm"]
                if "outlier_fraction" in b
            )
            return (
                f"{100 * f['fraction_of_selected']:.0f}% of stars; {100 * a['outlier_fraction']:.1f}% outliers "
                f"(by seeing: {by}); median δT/T {a['median_dT_over_T'] * 1e3:+.1f} ×10⁻³"
            )

        if so.get("faint"):
            fm = so["faint"]["mag"]
            row(f"faint stars, mag {fm[0]:g}–{fm[1]:g} (not scored)", faint(so), faint(sn))
        def pde(s):
            return " / ".join(
                fmt(s[k].get("neg_P_dot_de"), s[k].get("se_neg_P_dot_de"), 1e6, 1)
                for k in ("edge_0_50px", "interior_ge200px")
            )

        row("−⟨P·δe⟩ ×10⁶ edge 0–50 px / interior", pde(so), pde(sn))
    if twins:
        twin_rows(twins, row)
    po, pn = _get(o, "catalogue", "psf_ccds"), _get(n, "catalogue", "psf_ccds")
    if po and pn:
        row(
            "CCDs rejected",
            f"{po['n_rejected']}/{po['n_ccds']}",
            f"{pn['n_rejected']}/{pn['n_ccds']}",
        )
    lc = sc.get("listed_ccds")
    if lc:
        why = ", ".join(f"{v} {k}" for k, v in lc["by_reason"].items())
        rows.append(
            f"| listed broken-PSF CCD-exposures on these tiles ({lc['n_exposures']} exposures; {why}) "
            f"| {lc['n']} | {lc['declined_by_new']} declined |"
        )
    so_l, sn_l = _get(o, "stars", "listed_ccds"), _get(n, "stars", "listed_ccds")
    if so_l or sn_l:

        def lst(v):
            if not v or "rms_de" not in v:
                return "none"
            return (
                f"{v['n_stars']:,} stars on {v['n_ccds']} CCDs, {100 * v['outlier_fraction']:.1f}% outliers; "
                f"rms δe {v['rms_de'] * 1e3:.2f}, δT/T {v['mean_dT_over_T'] * 1e3:+.2f} ± {v['se_mean_dT_over_T'] * 1e3:.2f} ×10⁻³"
            )

        row("stars on listed CCDs", lst(so_l), lst(sn_l))
    go_l, gn_l = _get(o, "listed_galaxies"), _get(n, "listed_galaxies")
    if go_l or gn_l:

        def lg(v):
            if not v:
                return "none"
            return f"{v['n']:,} ({100 * v['fraction']:.1f}%); α one-point {fmt(v['alpha'], v['sigma_alpha'], 1, 3)}"

        row("galaxies with an epoch on a listed CCD", lg(go_l), lg(gn_l))
    for s in [*SAMPLES, "listed"]:
        mo, mn = _get(o, "mean_shear_uncorrected", s), _get(n, "mean_shear_uncorrected", s)
        if mo and mn:
            row(
                f"{s}: mean shear before additive correction ×10⁴",
                f"{mo['mean'][0] * 1e4:+.1f} ± {mo['sigma'][0] * 1e4:.1f}, {mo['mean'][1] * 1e4:+.1f} ± {mo['sigma'][1] * 1e4:.1f}",
                f"{mn['mean'][0] * 1e4:+.1f} ± {mn['sigma'][0] * 1e4:.1f}, {mn['mean'][1] * 1e4:+.1f} ± {mn['sigma'][1] * 1e4:.1f}",
            )
    hz = sc.get("hscz")
    if hz:
        for s in SAMPLES:
            zo, zn = _get(hz, "old", "samples", s), _get(hz, "new", "samples", s)
            if zo and zn:
                row(
                    f"{s}: α_r; α_z from g_r − g_z (HSC z, n {zo['n']:,} / {zn['n']:,})",
                    f"{fmt(zo['alpha_r'], zo['sigma_alpha_r'], 1, 4)}; {fmt(zo['alpha_z'], zo['sigma_alpha_z'], 1, 4)}",
                    f"{fmt(zn['alpha_r'], zn['sigma_alpha_r'], 1, 4)}; {fmt(zn['alpha_z'], zn['sigma_alpha_z'], 1, 4)}",
                )
    so, sn = _get(o, "single_epoch", "stars", "modes"), _get(n, "single_epoch", "stars", "modes")
    if so or sn:
        for sub in (sn or so):
            for mode in (sn or so)[sub]:
                vo, vn = _get(so, sub, mode) or {}, _get(sn, sub, mode) or {}
                row(
                    f"PSF-star δe intra-CCD A ({sub}, {mode}; ×SIG_CONST²)",
                    fmt(vo.get("A"), vo.get("se_jk"), 1, 3),
                    fmt(vn.get("A"), vn.get("se_jk"), 1, 3),
                )
    se = _get(n, "single_epoch", "r_loo")
    if se:
        for sub, modes in se.items():
            for mode, v in modes.items():
                if v.get("A") is not None:
                    rot = f" (rotation null σ {v['se_rot']:.3f})" if v.get("se_rot") is not None else ""
                    row(
                        f"single-epoch intra-CCD A ({sub}, {mode}; ×SIG_CONST²)",
                        "–",
                        f"{fmt(v['A'], v.get('se_jk'), 1, 3)}{rot}",
                    )
    pr = sc.get("paired")
    if pr:
        rows.append("")
        rows.append(
            f"Paired: {pr['n_matched']:,} galaxies in both ({pr['new_only']:,} new only, {pr['old_only']:,} old only); "
            f"same tomographic bin {100 * pr['bin_agreement']:.1f}%."
        )
        rr = pr.get("response")
        if rr:
            rows.append(
                f"Per-object response (R₁₁+R₂₂)/2 on matched galaxies: mean {rr['mean_R_old']:.4f} → {rr['mean_R_new']:.4f}, "
                f"paired ΔR {rr['delta_R']:+.4f} ± {rr['sigma_delta_R']:.4f}; |ΔR| > 1 for {100 * rr['fraction_abs_delta_R_gt_1']:.2f}%."
            )
        rows.append("")
        rows.append(
            "| sample | n matched | Δα (on old PSF) | Δα corrected | shape slope new on old | shear ratio ξ₊(n×o)/ξ₊(o×o) 5–100′ | R ratio | rms Δe | Δc₁, Δc₂ ×10⁴ | ΔB analytic PTE: COSEBIs 1–250′ / 1–12′ |"
        )
        rows.append("|---|---|---|---|---|---|---|---|---|---|")
        for s_, v in pr["samples"].items():
            dc, sdc = v.get("delta_c"), v.get("sigma_delta_c")
            dcs = (
                f"{dc[0] * 1e4:+.1f} ± {sdc[0] * 1e4:.1f}, {dc[1] * 1e4:+.1f} ± {sdc[1] * 1e4:.1f}"
                if dc
                else "–"
            )
            db = v.get("bmodes")
            sr = _get(v, "bmodes", "shear_ratio")
            dbs = (
                " / ".join(
                    f"{x:.2f}" if x is not None else "–"
                    for x in (
                        _get(db, "cosebis", "1_250", "pte_B"),
                        _get(db, "cosebis", "1_12", "pte_B"),
                    )
                )
                if db
                else "–"
            )
            rows.append(
                f"| {s_} | {v['n']:,} | {fmt(v['delta_alpha'], v['sigma_delta_alpha'], 1, 4)} | "
                f"{fmt(v.get('delta_alpha_corr'), v.get('sigma_delta_alpha_corr'), 1, 4)} | "
                f"{v['shape_slope']:.4f} ± {v['sigma_shape_slope']:.4f} | "
                f"{fmt(sr['value'], sr['sigma'], 1, 4) if sr else '–'} | "
                f"{v.get('response_ratio', float('nan')):.4f} | "
                f"{v['rms_d']:.3f} | {dcs} | {dbs} |"
            )
        rows += [
            "",
            "Paired Δα = slope of e_new − e_old on one PSF ellipticity: the old model's (the table's Δα), "
            "the new model's, and the difference of each side's slope on its own model; "
            "then Δα (old PSF) per T/T_PSF class of the old catalogue, with that class's weight share:",
            "",
            "| sample | on old PSF | on new PSF | own − own | T/T_PSF ≤ 3 | 3–9 | > 9 |",
            "|---|---|---|---|---|---|---|",
        ]
        for s_, v in pr["samples"].items():
            bs = v.get("delta_alpha_by_size") or {}
            sz = [
                f"{fmt(bs[k]['alpha'], bs[k]['sigma_alpha'], 1, 4)} ({100 * bs[k]['weight_fraction']:.0f}%)"
                if k in bs else "–"
                for k in ("le3", "3_9", "gt9")
            ]
            rows.append(
                f"| {s_} | {fmt(v['delta_alpha'], v['sigma_delta_alpha'], 1, 4)} | "
                f"{fmt(v.get('delta_alpha_new_psf'), v.get('sigma_delta_alpha_new_psf'), 1, 4)} | "
                f"{fmt(v.get('delta_alpha_own_psf'), v.get('sigma_delta_alpha_own_psf'), 1, 4)} | "
                + " | ".join(sz) + " |"
            )
    if twins and twins.get("paired"):
        rows += paired_twin_rows(twins["paired"])
    rows += bmode_rows(sc, labels)
    return "\n".join(rows) + "\n"


def bmode_rows(sc, labels, s="all"):
    """All-scale B modes of one sample, old, new and paired: COSEBIs PTEs per
    scale cut, pure ξ_B in v2.0.1's two signal bins, pseudo-Cℓ BB per band
    (and the BB of the field new − old), Cℓ EB."""
    bo, bn = _get(sc, "old", "bmodes", s), _get(sc, "new", "bmodes", s)
    pb = _get(sc, "paired", "samples", s, "bmodes")
    if not (bo and bn):
        return []
    rows = [
        "",
        f"B modes at all scales, {s} galaxies (paired: new − old on matched galaxies; "
        "ξ_B ×10⁷, Cℓ ×10¹¹; Cℓ errors noise-only from rotations; a difference of two Cℓ^BB also carries the chance overlap of "
        "the new − old field with the shape noise, and in brackets the error without it, which tests for no change at all):",
        "",
        f"| statistic | {labels['old']} | {labels['new']} | paired Δ | Cℓ^BB of (new − old) | Cℓ^BB(new) − s²Cℓ^BB(old) | Cℓ^BB of (new − s·old) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in bo["cosebis"]:
        rows.append(
            f"| COSEBIs B_1–6 analytic PTE {c.replace('_', '–')}′ | {bo['cosebis'][c]['pte_B']:.3f} | "
            f"{_get(bn, 'cosebis', c, 'pte_B') or np.nan:.3f} | "
            f"{_get(pb, 'cosebis', c, 'pte_B') or np.nan:.3f} | | | |"
        )
    for k, v in bo["pure_eb"].get("signal_bins", {}).items():
        vn = _get(bn, "pure_eb", "signal_bins", k) or {}
        vp = _get(pb, "pure_eb", "signal_bins", k) or {}
        rows.append(
            f"| pure {k.replace('_B_', '_B ').replace('_', '–')}′ | {fmt(v['value'], v['sigma'], 1e7, 2)} | "
            f"{fmt(vn.get('value'), vn.get('sigma'), 1e7, 2)} | {fmt(vp.get('value'), vp.get('sigma'), 1e7, 2)} | | | |"
        )
    po, pn = bo.get("pseudo_cl"), bn.get("pseudo_cl")
    pc = _get(pb, "pseudo_cl")

    def null(key, band):
        v = _get(pc, key, "bands_noise_only", band)
        return f" ({v['sigma'] * 1e11:.2f})" if v else ""

    if po and pn:
        for band, v in po.get("bands", {}).items():
            vn = _get(pn, "bands", band) or {}
            vd = _get(pc, "delta", "bands", band) or {}
            vf = _get(pc, "diff_field", "bands", band) or {}
            vds = _get(pc, "delta_scaled", "bands", band) or {}
            vfs = _get(pc, "diff_field_scaled", "bands", band) or {}
            rows.append(
                f"| Cℓ^BB ℓ {band.replace('_', '–')} | {fmt(v['value'], v['sigma'], 1e11, 2)} | "
                f"{fmt(vn.get('value'), vn.get('sigma'), 1e11, 2)} | {fmt(vd.get('value'), vd.get('sigma'), 1e11, 2)}{null('delta', band)} | "
                f"{fmt(vf.get('value'), vf.get('sigma'), 1e11, 3)} | {fmt(vds.get('value'), vds.get('sigma'), 1e11, 2)}{null('delta_scaled', band)} | "
                f"{fmt(vfs.get('value'), vfs.get('sigma'), 1e11, 3)} |"
            )
        if "eb" in po and "eb" in pn:
            rows.append(
                f"| Cℓ^EB PTE (noise-only) | {po['eb']['pte_noise_only']:.3f} | {pn['eb']['pte_noise_only']:.3f} | | | | |"
            )
    sx = _get(pb, "star_cross")
    if sx:
        for st in ("old", "new"):
            v = sx.get(st)
            if not v:
                continue
            for k in ("cross_BB", "cross_EE", "auto_BB"):
                for band in ("1000_1500", "1000_2048"):
                    x = v[k]["bands"][band]
                    what = f"d × δe_{st} {k[-2:]}" if k.startswith("cross") else f"δe_{st} auto BB"
                    rows.append(
                        f"| {what} ×10¹² ℓ {band.replace('_', '–')} ({labels[st]} stars: {v['n_stars']:,}, "
                        f"{v['stars_per_deg2']:.0f}/deg², {v['n_exposures']} exposures, seeing {v['seeing_median']:.2f}″) | | | | "
                        f"{fmt(x['value'], x['sigma'], 1e12, 2)} | | |"
                    )
    co, cn = _get(bo, "close_pairs", "radii"), _get(bn, "close_pairs", "radii")
    if co and cn:
        for r in co:
            for band in ("2048_2700", "2700_4096"):
                vo = co[r]["removal"]["bands"].get(band)
                vn = _get(cn, r, "removal", "bands", band)
                if not (vo and vn):
                    continue
                d = vo["value"] - vn["value"]
                sd = (vo["sigma"] ** 2 + vn["sigma"] ** 2) ** 0.5
                rows.append(
                    f"| close pairs < {r}″ ({100 * co[r]['fraction_removed']:.1f}% / {100 * cn[r]['fraction_removed']:.1f}% of galaxies): "
                    f"C^BB(all) − C^BB(cut), ℓ {band.replace('_', '–')} | {fmt(vo['value'], vo['sigma'], 1e11, 3)} | "
                    f"{fmt(vn['value'], vn['sigma'], 1e11, 3)} | old − new {fmt(d, sd, 1e11, 3)} (errors in quadrature) | | | |"
                )
    rm = _get(sc, "paired", "removal_bb", "radii", "old_only")
    if rm and s == "all":
        for band, v in rm["removal"]["bands"].items():
            rows.append(
                f"| galaxies only in {labels['old']} ({100 * rm['fraction_removed']:.2f}%): "
                f"C^BB({labels['old']}) − C^BB({labels['new']}), ℓ {band.replace('_', '–')} | "
                f"{fmt(v['value'], v['sigma'], 1e11, 3)} | | | | | |"
            )
    rz = _get(sc, "hscz", "rz_bmodes")
    if rz and s == "all":
        for band, v in rz["old"]["bands"].items():
            vn, vd, vf = (rz[k]["bands"][band] for k in ("new", "delta", "diff_field"))
            rows.append(
                f"| Cℓ^BB(g_r − g_z) ℓ {band.replace('_', '–')} (HSC z, n {rz['n']:,}) | "
                f"{fmt(v['value'], v['sigma'], 1e11, 2)} | {fmt(vn['value'], vn['sigma'], 1e11, 2)} | "
                f"{fmt(vd['value'], vd['sigma'], 1e11, 2)} | {fmt(vf['value'], vf['sigma'], 1e11, 3)} | | |"
            )
    ri = _get(sc, "hscz", "rz_intra_ccd")
    if ri and s == "all":
        for mode, r in ri["modes"].items():
            o_, n_, f_ = r["old"], r["new"], r["diff_field"]
            if o_.get("A") is None or n_.get("A") is None:
                continue
            rows.append(
                f"| intra-CCD A(g_r − g_z), {mode} (×SIG_CONST²; paired = old − new) | "
                f"{fmt(o_['A'], o_['se_jk'])} | {fmt(n_['A'], n_['se_jk'])} | "
                f"{fmt(o_['delta_A'], o_['se_delta'])} | {fmt(f_.get('A'), f_.get('se_jk'))} | | |"
            )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("scorecard", help="scorecard JSON")
    p.add_argument(
        "--stem",
        required=True,
        help="output path stem: writes <stem>-leakage.png ... and <stem>-headline.md",
    )
    p.add_argument("--label", required=True, help="the new catalogue's name in legends")
    p.add_argument("--old-label", default="v2.0.1", help="the old catalogue's name")
    a = p.parse_args(argv)
    sc = json.loads(Path(a.scorecard).read_text())
    labels = {"old": a.old_label, "new": a.label}
    for name, draw in (
        ("leakage", leakage),
        ("bmodes", bmodes),
        ("rho-tau", rho_tau),
        ("stars", stars),
        ("info", info),
    ):
        draw(sc, f"{a.stem}-{name}.png", labels)
    # Mock twins of each side: <label><@n>-twins.json beside the scorecard.
    stem = Path(a.stem)
    part = stem.name[len(a.label):] if stem.name.startswith(a.label) else ""
    twins = {
        side: json.loads(f.read_text())
        for side, lab in labels.items()
        if (f := stem.parent / f"{lab}{part}-twins.json").exists()
    }
    if (f := stem.parent / f"{a.label}{part}-paired-twins.json").exists():
        twins["paired"] = json.loads(f.read_text())
    Path(f"{a.stem}-headline.md").write_text(headline(sc, labels, twins))


if __name__ == "__main__":
    main()
