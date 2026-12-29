"""Catalogue-version comparisons (Paper II Figs. 7-9).

Each figure overlays the versions with jittered markers in the version
palette and, per bin, a box spanning the versions' values with a bar at the
reference (first) version. Non-tomographic functions take ``datasets`` as a
list of ``(label, products)`` dicts (:mod:`sp_validation.dashboard.products`);
tomographic functions take ``(label, sacc.Sacc)`` pairs and draw the same
version boxes and jittered markers inside the lower-triangle bin-pair grid.

Every figure can also be drawn from assembled SACC files on the command line:

    python -m sp_validation.dashboard.versions cosebis \\
        --version v2.0.0=v2_0_0.sacc --version v2.0.1=v2_0_1.sacc \\
        --out cosebis_versions.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from sp_validation import sacc_io
from sp_validation.b_modes import bins_from_scale_cut

from . import style as S
from . import tomography as T
from .data_vectors import XI_SCALE, _cl_cut_mask

_ELL_CANDIDATE_TICKS = (100, 400, 900, 1600, 2500, 3600)

_LABEL_ALIASES = {
    "edge_995": "edge (995 tiles)",
    "candidate_995": "candidate (995 tiles)",
}


def version_colors(n):
    """Paper II version palette: ``seaborn.husl_palette(n, l=0.4)``."""
    import seaborn as sns

    return sns.husl_palette(n, l=0.4)


def _boxes(ax, x_left, x_right, values, ref, lw=0.8, ref_lw=1.3):
    """Box spanning ``values`` (versions x bins) per bin, bar at ``ref``."""
    lo, hi = values.min(0), values.max(0)
    for xl, xr, a, b, r in zip(x_left, x_right, lo, hi, ref):
        ax.add_patch(
            Rectangle(
                (xl, a),
                xr - xl,
                b - a,
                fill=False,
                edgecolor=S.INK,
                lw=lw,
                alpha=0.75,
                zorder=1,
            )
        )
        ax.hlines(r, xl, xr, color=S.INK, lw=ref_lw, zorder=1)


def _series(ax, x, y, yerr, i, color, label=None, mark=None):
    style = S.DATA_VECTOR_MARK if mark is None else mark
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        marker=S.VERSION_MARKERS[i % len(S.VERSION_MARKERS)],
        color=color,
        markerfacecolor="none",
        markeredgecolor=color,
        label=label,
        zorder=2,
        **style,
    )


def _log_offsets(n, spread=0.05):
    return np.exp(spread * (np.arange(n) - (n - 1) / 2))


def _ell_ticks(ax, lo, hi):
    ticks = [t for t in _ELL_CANDIDATE_TICKS if lo <= t <= hi]
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"${t}$" for t in ticks])
    minor = [
        t for t in range(100, int(hi) + 1, 100) if lo <= t <= hi and t not in ticks
    ]
    if minor:
        ax.set_xticks(minor, minor=True)


def pure_eb(datasets, out, scale_cut, *, b_only=False):
    """Total θξ± (top) and ξ±^B/σ (bottom) across versions.

    With ``b_only=True``, draw only the B-mode row (ξ_+^B/σ and ξ_-^B/σ).
    """
    n = len(datasets)
    colors = version_colors(n)
    off = _log_offsets(n)
    pad = np.exp(0.05 * (n - 1) / 2 + 0.04)
    ref = datasets[0][1]
    theta = ref["theta"]
    start, stop = bins_from_scale_cut(ref["left_edges"], ref["right_edges"], scale_cut)
    shade = (ref["left_edges"][start], ref["right_edges"][stop - 1])
    with S.figure_style():
        if b_only:
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
            bot_axes = axes
        else:
            fig, axes = plt.subplots(
                2, 2, figsize=(7.2, 4.0), sharex=True, height_ratios=(3, 2)
            )
            bot_axes = axes[1]
        for col, xi in enumerate(("xip", "xim")):
            bot = np.array([d[f"{xi}_B"] / d[f"sigma_{xi}_B"] for _, d in datasets])
            if not b_only:
                top = np.array([theta * d[xi] / XI_SCALE for _, d in datasets])
                _boxes(axes[0, col], theta / pad, theta * pad, top, top[0])
            _boxes(bot_axes[col], theta / pad, theta * pad, bot, bot[0])
            for i, (label, d) in enumerate(datasets):
                if not b_only:
                    _series(
                        axes[0, col],
                        theta * off[i],
                        top[i],
                        theta * d[f"sigma_{xi}"] / XI_SCALE,
                        i,
                        colors[i],
                        label if col == 0 else None,
                    )
                _series(
                    bot_axes[col],
                    theta * off[i],
                    bot[i],
                    np.ones_like(theta),
                    i,
                    colors[i],
                    label if (b_only and col == 0) else None,
                )
            sign = "+" if xi == "xip" else "-"
            S.label_box(
                bot_axes[col] if b_only else axes[0, col],
                rf"$\xi_{sign}^B$" if b_only else rf"$\xi_{sign}$",
            )
            S.zero_line(bot_axes[col])
            col_axes = [bot_axes[col]] if b_only else list(axes[:, col])
            for ax in col_axes:
                S.theta_axis(ax)
                S.shade_outside(ax, *shade)
            bot_axes[col].set_xticks([1, 10, 100])
            bot_axes[col].set_xticklabels(["$1$", "$10$", "$100$"])
            bot_axes[col].set_xlabel(r"$\theta$ [arcmin]")
        if not b_only:
            axes[0, 0].set_ylabel(r"$\theta\,\xi \times 10^{4}$")
            for row in range(2):
                axes[row, 1].sharey(axes[row, 0])
                axes[row, 1].tick_params(labelleft=False)
        bot_axes[0].set_ylabel(r"$\xi^B / \sigma$")
        fig.legend(loc="outside upper center", ncol=min(n, 4))
        return S.save(fig, out, "full")


def cosebis(datasets, out, full_cut=(1.0, 250.0)):
    """B_n/σ_n across versions, all scales (top) and fiducial cut (bottom)."""
    n = len(datasets)
    colors = version_colors(n)
    offsets = 0.13 * (np.arange(n) - (n - 1) / 2)
    half = 0.13 * (n - 1) / 2 + 0.12
    fid = datasets[0][1]["fiducial"]
    nmodes = datasets[0][1]["nmodes"]
    modes = np.arange(1, nmodes + 1)
    cuts = [c for c in (full_cut, fid) if all(c in d["cuts"] for _, d in datasets)]
    if not cuts:
        cuts = [fid]
    elif len(cuts) == 2 and cuts[0] == cuts[1]:
        cuts = [cuts[0]]
    height = 3.6 if len(cuts) == 2 else 2.4
    with S.figure_style():
        fig, axes = plt.subplots(
            len(cuts), 1, figsize=(7.2, height), sharex=True, sharey=True
        )
        axes = np.atleast_1d(axes)
        for idx, (ax, cut) in enumerate(zip(axes, cuts)):
            vals = np.array(
                [d["cuts"][cut]["Bn"] / d["cuts"][cut]["sigma_B"] for _, d in datasets]
            )
            _boxes(ax, modes - half, modes + half, vals, vals[0])
            for i, (label, _) in enumerate(datasets):
                _series(
                    ax,
                    modes + offsets[i],
                    vals[i],
                    np.ones(nmodes),
                    i,
                    colors[i],
                    label if idx == 0 else None,
                )
            S.zero_line(ax)
            ax.set_ylabel(r"$B_n / \sigma_n$")
            S.header(ax, rf"${cut[0]:g}' < \theta < {cut[1]:g}'$", side="right")
        axes[-1].set_xlim(0.4, nmodes + 0.6)
        axes[-1].set_xticks(modes)
        axes[-1].set_xlabel(r"COSEBI mode $n$")
        fig.legend(loc="outside upper center", ncol=min(n, 4))
        return S.save(fig, out, "full")


def cl(datasets, out, ell_cut):
    """C_ℓ^BB/σ and C_ℓ^EB/σ across versions."""
    n = len(datasets)
    colors = version_colors(n)
    ref = datasets[0][1]
    ell = ref["ell"]
    width = ref["ell_hi"] - ref["ell_lo"] + 1
    offsets = 0.16 * (np.arange(n) - (n - 1) / 2)
    half = (0.16 * (n - 1) / 2 + 0.1) * width
    mask = _cl_cut_mask(ref, ell_cut)
    xlo, xhi = ell.min() * 0.85, ell.max() * 1.04
    with S.figure_style():
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, sharey=True)
        for ax, key in zip(axes, ("BB", "EB")):
            vals = np.array([d[key] / d[f"sigma_{key}"] for _, d in datasets])
            _boxes(ax, ell - half, ell + half, vals, vals[0])
            for i, (label, _) in enumerate(datasets):
                _series(
                    ax,
                    ell + offsets[i] * width,
                    vals[i],
                    np.ones_like(ell),
                    i,
                    colors[i],
                    label if key == "BB" else None,
                )
            S.zero_line(ax)
            ax.set_xscale("function", functions=(np.sqrt, np.square))
            ax.set_xlim(xlo, xhi)
            if mask.any():
                S.shade_outside(ax, ref["ell_lo"][mask][0], ref["ell_hi"][mask][-1])
            ax.set_ylabel(rf"$C_\ell^{{{key}}} / \sigma$")
            S.label_box(ax, rf"$C_\ell^{{{key}}}$")
        _ell_ticks(axes[-1], xlo, xhi)
        axes[-1].set_xlabel(r"$\ell$")
        fig.legend(loc="outside upper center", ncol=min(n, 4))
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Tomographic version comparisons (lower-triangle grid of Paper II panels)
# --------------------------------------------------------------------------- #

_TOMO_MARK = {
    "ls": "none",
    "markersize": 2.4,
    "markeredgewidth": 0.65,
    "elinewidth": 0.55,
    "capsize": 0.0,
}


def _tomo_legend_handles(labels, colors):
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=S.VERSION_MARKERS[i % len(S.VERSION_MARKERS)],
            color=colors[i],
            markerfacecolor="none",
            markeredgecolor=colors[i],
            markersize=4.5,
            markeredgewidth=0.9,
            label=label,
        )
        for i, label in enumerate(labels)
    ]
    handles.append(
        Patch(
            facecolor="none",
            edgecolor=S.INK,
            lw=0.8,
            label=f"span (bar: {labels[0]})",
        )
    )
    return handles


def _tomo_sigma_ylim(ax, extent):
    lim = max(4.0, np.ceil(extent + 0.5))
    ax.set_ylim(-lim, lim)
    step = 2 if lim <= 6 else 4
    ax.yaxis.set_major_locator(plt.MultipleLocator(step))


def _band_widths(ell):
    """Approximate band widths in ℓ from effective centres when edges are absent."""
    ell = np.asarray(ell, float)
    if len(ell) == 1:
        return np.array([max(ell[0] * 0.2, 1.0)])
    mid = 0.5 * (ell[:-1] + ell[1:])
    lo = np.concatenate(([max(1.0, ell[0] - (mid[0] - ell[0]))], mid))
    hi = np.concatenate((mid, [ell[-1] + (ell[-1] - mid[-1])]))
    return hi - lo


def cosebis_tomo(datasets, out):
    """Tomographic COSEBIs B_n/σ_n version comparison in the Paper II format."""
    n = len(datasets)
    labels = [lab for lab, _ in datasets]
    colors = version_colors(n)
    errs = [T.sigma(s) for _, s in datasets]
    nbin = T._nbin(datasets[0][1])
    offsets = 0.14 * (np.arange(n) - (n - 1) / 2)
    half = 0.14 * (n - 1) / 2 + 0.12
    ref_s = datasets[0][1]
    ref_idx = ref_s.indices(
        sacc_io.COSEBI_BB, (sacc_io.source_name(0), sacc_io.source_name(0))
    )
    tags = ref_s.data[ref_idx[0]].tags
    cut_label = (
        rf"COSEBIs, ${tags['theta_min']:g}'\!-\!{tags['theta_max']:g}'$"
        if "theta_min" in tags and "theta_max" in tags
        else "COSEBIs"
    )
    with S.figure_style():
        fig, ax_of, key = T.triangle(nbin, sharey=True)
        extent = 0.0
        for p, ax in ax_of.items():
            modes_list, vals = [], []
            for (_, s), err in zip(datasets, errs):
                m, b, e = T.series(s, sacc_io.COSEBI_BB, p, "n", err)
                modes_list.append(m)
                vals.append(b / e)
            modes = modes_list[0]
            vals = np.asarray(vals)
            extent = max(extent, float(np.max(np.abs(vals))) + 1.0)
            S.sigma_bands(ax)
            S.zero_line(ax)
            _boxes(ax, modes - half, modes + half, vals, vals[0], lw=0.6, ref_lw=1.0)
            for i in range(n):
                _series(
                    ax,
                    modes + offsets[i],
                    vals[i],
                    np.ones_like(modes),
                    i,
                    colors[i],
                    mark=_TOMO_MARK,
                )
            ax.set_xlim(0.3, modes[-1] + 0.7)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_xticks(np.arange(1, int(modes[-1]) + 1), minor=True)
            T.pair_header(ax, p)
        _tomo_sigma_ylim(ax, extent)
        T._label_edges(ax_of, nbin, r"COSEBI mode $n$", r"$B_n / \sigma_n$")
        key.set_visible(True)
        T._key(key, _tomo_legend_handles(labels, colors), title=cut_label)
        return S.save(fig, out, "full")


def pure_eb_tomo(
    datasets, out, scale_cut=(1.0, 250.0), *, component="xip_B", theta_range=(0.9, 280)
):
    """Tomographic pure-mode ξ+^B/σ or ξ−^B/σ version comparison."""
    dtype = sacc_io.PURE_TYPES[component]
    sign = "+" if component == "xip_B" else "-"
    n = len(datasets)
    labels = [lab for lab, _ in datasets]
    colors = version_colors(n)
    errs = [T.sigma(s) for _, s in datasets]
    nbin = T._nbin(datasets[0][1])
    off = _log_offsets(n, spread=0.045)
    pad = np.exp(0.045 * (n - 1) / 2 + 0.035)
    with S.figure_style():
        fig, ax_of, key = T.triangle(nbin, sharey=True)
        extent = 0.0
        for p, ax in ax_of.items():
            thetas, vals = [], []
            for (_, s), err in zip(datasets, errs):
                th, v, e = T.series(s, dtype, p, "theta", err)
                thetas.append(th)
                vals.append(v / e)
            theta = thetas[0]
            vals = np.asarray(vals)
            extent = max(extent, float(np.max(np.abs(vals))) + 1.0)
            S.sigma_bands(ax)
            S.zero_line(ax)
            _boxes(ax, theta / pad, theta * pad, vals, vals[0], lw=0.6, ref_lw=1.0)
            for i in range(n):
                _series(
                    ax,
                    theta * off[i],
                    vals[i],
                    np.ones_like(theta),
                    i,
                    colors[i],
                    mark=_TOMO_MARK,
                )
            S.theta_axis(ax, *theta_range)
            S.theta_ticks(ax)
            S.shade_outside(ax, *scale_cut)
            T.pair_header(ax, p)
        _tomo_sigma_ylim(ax, extent)
        T._label_edges(ax_of, nbin, r"$\theta$ [arcmin]", rf"$\xi_{sign}^B / \sigma$")
        key.set_visible(True)
        T._key(
            key,
            _tomo_legend_handles(labels, colors),
            title=rf"Pure $\xi_{sign}^B$, cut ${scale_cut[0]:g}'\!-\!{scale_cut[1]:g}'$",
        )
        return S.save(fig, out, "full")


def cl_tomo(datasets, out, ell_cut=(300, 1600), *, key="BB"):
    """Tomographic C_ℓ^BB/σ or C_ℓ^EB/σ version comparison on the √ℓ axis."""
    dtype = sacc_io.CL_BB if key == "BB" else sacc_io.CL_EB
    n = len(datasets)
    labels = [lab for lab, _ in datasets]
    colors = version_colors(n)
    errs = [T.sigma(s) for _, s in datasets]
    nbin = T._nbin(datasets[0][1])
    offsets = 0.14 * (np.arange(n) - (n - 1) / 2)
    with S.figure_style():
        fig, ax_of, legend_ax = T.triangle(nbin, sharey=True)
        extent = 0.0
        for p, ax in ax_of.items():
            ells, vals = [], []
            for (_, s), err in zip(datasets, errs):
                el, v, e = T.series(s, dtype, p, "ell", err)
                ells.append(el)
                vals.append(v / e)
            ell = ells[0]
            width = _band_widths(ell)
            half = (0.14 * (n - 1) / 2 + 0.08) * width
            vals = np.asarray(vals)
            extent = max(extent, float(np.max(np.abs(vals))) + 1.0)
            S.sigma_bands(ax)
            S.zero_line(ax)
            _boxes(ax, ell - half, ell + half, vals, vals[0], lw=0.6, ref_lw=1.0)
            for i in range(n):
                _series(
                    ax,
                    ell + offsets[i] * width,
                    vals[i],
                    np.ones_like(ell),
                    i,
                    colors[i],
                    mark=_TOMO_MARK,
                )
            xlo, xhi = max(6.0, float(ell.min()) * 0.85), float(ell.max()) * 1.04
            ax.set_xscale("function", functions=(np.sqrt, np.square))
            ax.set_xlim(xlo, xhi)
            _ell_ticks(ax, xlo, xhi)
            S.shade_outside(ax, *ell_cut)
            T.pair_header(ax, p)
        _tomo_sigma_ylim(ax, extent)
        T._label_edges(ax_of, nbin, r"$\ell$", rf"$C_\ell^{{{key}}} / \sigma$")
        legend_ax.set_visible(True)
        T._key(
            legend_ax,
            _tomo_legend_handles(labels, colors),
            title=rf"$C_\ell^{{{key}}}$, ${ell_cut[0]} \leq \ell \leq {ell_cut[1]}$",
        )
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# SACC -> 1-bin product adapters & CLI
# --------------------------------------------------------------------------- #


def _sacc_cosebis_1bin(s):
    err = T.sigma(s)
    p = (0, 0)
    modes, bn, sb = T.series(s, sacc_io.COSEBI_BB, p, "n", err)
    idx = s.indices(sacc_io.COSEBI_BB, (sacc_io.source_name(0), sacc_io.source_name(0)))
    tags = s.data[idx[0]].tags
    cut = (float(tags.get("theta_min", 1.0)), float(tags.get("theta_max", 250.0)))
    return {
        "cuts": {cut: {"Bn": bn, "sigma_B": sb}},
        "fiducial": cut,
        "nmodes": len(modes),
    }


def _sacc_pure_eb_1bin(s):
    err = T.sigma(s)
    p = (0, 0)
    theta, xip_b, sxip_b = T.series(s, sacc_io.PURE_TYPES["xip_B"], p, "theta", err)
    _, xim_b, sxim_b = T.series(s, sacc_io.PURE_TYPES["xim_B"], p, "theta", err)
    edges = np.geomspace(
        theta[0] / np.sqrt(theta[1] / theta[0]),
        theta[-1] * np.sqrt(theta[-1] / theta[-2]),
        len(theta) + 1,
    )
    out = {
        "theta": theta,
        "left_edges": edges[:-1],
        "right_edges": edges[1:],
        "xip_B": xip_b,
        "xim_B": xim_b,
        "sigma_xip_B": sxip_b,
        "sigma_xim_B": sxim_b,
    }
    if sacc_io.XI_PLUS in s.get_data_types():
        _, xip, sxip = T.series(s, sacc_io.XI_PLUS, p, "theta", err)
        _, xim, sxim = T.series(s, sacc_io.XI_MINUS, p, "theta", err)
        out.update(xip=xip, xim=xim, sigma_xip=sxip, sigma_xim=sxim)
    return out


def _sacc_cl_1bin(s):
    err = T.sigma(s)
    p = (0, 0)
    ell, bb, sbb = T.series(s, sacc_io.CL_BB, p, "ell", err)
    _, eb, seb = T.series(s, sacc_io.CL_EB, p, "ell", err)
    w = _band_widths(ell)
    return {
        "ell": ell,
        "ell_lo": ell - 0.5 * w,
        "ell_hi": ell + 0.5 * w,
        "BB": bb,
        "EB": eb,
        "sigma_BB": sbb,
        "sigma_EB": seb,
    }


def _parse_versions(specs):
    """Parse ``LABEL=PATH`` items, deduplicating identical resolved files."""
    seen = set()
    loaded = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--version expects LABEL=PATH, got {spec!r}")
        raw_label, raw_path = spec.split("=", 1)
        resolved = Path(raw_path).resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        label = _LABEL_ALIASES.get(raw_label, raw_label)
        loaded.append((label, sacc_io.load(resolved)))
    if not loaded:
        raise ValueError("at least one --version input is required")
    return loaded


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figure", choices=("cosebis", "pure_eb", "cl"))
    parser.add_argument(
        "--version",
        action="append",
        required=True,
        help="LABEL=PATH to an assembled SACC file; repeat per version (reference first)",
    )
    parser.add_argument(
        "--component",
        help="component for tomographic pure_eb (xip_B, xim_B) or cl (BB, EB)",
    )
    parser.add_argument(
        "--b-only",
        action="store_true",
        help="1-bin pure_eb: draw only ξ±^B/σ (no total ξ±)",
    )
    parser.add_argument(
        "--scale-cut",
        type=float,
        nargs=2,
        default=(1.0, 250.0),
        metavar=("THETA_MIN", "THETA_MAX"),
    )
    parser.add_argument(
        "--ell-cut",
        type=int,
        nargs=2,
        default=(300, 1600),
        metavar=("ELL_MIN", "ELL_MAX"),
    )
    parser.add_argument("--out", required=True, help="output PNG path")
    args = parser.parse_args(argv)

    datasets = _parse_versions(args.version)
    nbin = T._nbin(datasets[0][1])

    if args.figure == "cosebis":
        if nbin == 1:
            cosebis([(lab, _sacc_cosebis_1bin(s)) for lab, s in datasets], args.out)
        else:
            cosebis_tomo(datasets, args.out)
    elif args.figure == "pure_eb":
        if nbin == 1:
            pure_eb(
                [(lab, _sacc_pure_eb_1bin(s)) for lab, s in datasets],
                args.out,
                tuple(args.scale_cut),
                b_only=args.b_only,
            )
        else:
            pure_eb_tomo(
                datasets,
                args.out,
                tuple(args.scale_cut),
                component=args.component or "xip_B",
            )
    else:
        if nbin == 1:
            cl(
                [(lab, _sacc_cl_1bin(s)) for lab, s in datasets],
                args.out,
                tuple(args.ell_cut),
            )
        else:
            cl_tomo(
                datasets,
                args.out,
                tuple(args.ell_cut),
                key=args.component or "BB",
            )


if __name__ == "__main__":
    main()
