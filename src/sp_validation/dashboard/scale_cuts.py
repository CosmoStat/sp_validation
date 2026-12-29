"""B-mode PTEs as a function of the scale cut (Paper II Figs. 8-9).

Each heatmap cell is the PTE of the B-mode null test over the bins between a
lower cut (x) and an upper cut (y); the reference cut is outlined. The colour
map is anchored at the PTE threshold: solid blue below it, solid red above
one minus it, a smooth gradient between.

Every Paper II PTE-matrix figure can also be drawn directly from an assembled
SACC file on the command line:

    python -m sp_validation.dashboard.scale_cuts config_space data_vector.sacc --out ptes.png
    python -m sp_validation.dashboard.scale_cuts harmonic data_vector.sacc --out ptes.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import stats

from sp_validation import sacc_io
from sp_validation.b_modes import bins_from_scale_cut
from sp_validation.statistics import chi2_and_pte

from . import style as S


def cl_pte_matrix(cl, key="BB"):
    """PTE of ``key`` against zero for every contiguous band range [i, j]."""
    data = cl[key]
    cov = cl["cov"][f"{key}_{key}"]
    n = len(data)
    pte = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            d = data[i : j + 1]
            c = cov[i : j + 1, i : j + 1]
            pte[i, j] = stats.chi2.sf(d @ np.linalg.solve(c, d), j - i + 1)
    return pte


def _tick_subset(n, k=6):
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def _heatmap(ax, pte, lo_labels, hi_labels, fid, label, cmap, norm):
    """Triangular PTE heatmap on bin indices; ``fid`` is ``(i, j)`` inclusive."""
    n = pte.shape[0]
    grid = np.arange(n + 1) - 0.5
    mesh = ax.pcolormesh(
        grid,
        grid,
        pte.T,
        cmap=cmap,
        norm=norm,
        edgecolors="face",
        linewidth=0,
        rasterized=True,
    )
    ax.set_facecolor("#e4dccb")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ticks = _tick_subset(n)
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [f"${lo_labels[t]}$" for t in ticks],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"${hi_labels[t]}$" for t in ticks])
    ax.tick_params(which="both", top=False, right=False, length=2.5)
    if fid is not None:
        i, j = fid
        ax.add_patch(
            Rectangle(
                (i - 0.5, j - 0.5), 1, 1, fill=False, edgecolor=S.INK, lw=1.6, zorder=5
            )
        )
    S.label_box(ax, label, loc="lower right")
    return mesh


def _fmt_angle(v):
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}".rstrip("0").rstrip(".")


def config_space(pe, cg, out, scale_cut, layout="wide"):
    """ξ+^B, ξ−^B and COSEBIs B_n (n ≤ 6) PTEs over all reporting-bin scale cuts.

    ``cg`` is the COSEBIs grid product (:mod:`.cosebis_grid`); without it the
    COSEBIs panel is left out.
    """
    lo = [_fmt_angle(v) for v in pe["left_edges"]]
    hi = [_fmt_angle(v) for v in pe["right_edges"]]
    start, stop = bins_from_scale_cut(pe["left_edges"], pe["right_edges"], scale_cut)
    panels = [
        (pe["pte_matrices"]["xip_B"], (start, stop - 1), r"$\xi_+^B$"),
        (pe["pte_matrices"]["xim_B"], (start, stop - 1), r"$\xi_-^B$"),
    ]
    if cg is not None:
        c0, c1 = bins_from_scale_cut(cg["left_edges"], cg["right_edges"], scale_cut)
        panels.append((cg["pte_B_n6"], (c0, c1 - 1), r"COSEBIs $B_n$"))
    cmap, norm = S.pte_cmap(), S.pte_norm()
    n = len(panels)
    with S.figure_style():
        if layout == "wide":
            fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.75), sharey=True)
        else:
            fig, axes = plt.subplots(n, 1, figsize=(3.6, 3.2 * n), sharex=True)
        for ax, (pte, fid, label) in zip(axes, panels):
            mesh = _heatmap(ax, pte, lo, hi, fid, label, cmap, norm)
        for ax in axes if layout == "wide" else axes[-1:]:
            ax.set_xlabel(r"$\theta_{\min}$ [arcmin]")
        for ax in axes[:1] if layout == "wide" else axes:
            ax.set_ylabel(r"$\theta_{\max}$ [arcmin]")
        S.pte_colorbar(
            fig,
            mesh,
            axes,
            shrink=0.9 if layout == "wide" else 0.5,
            aspect=25,
            pad=0.02,
            location="right" if layout == "wide" else "bottom",
        )
        return S.save(fig, out, "full" if layout == "wide" else "half")


def harmonic(cl, out, ell_cut):
    """C_ℓ^BB PTEs over every contiguous band range (Paper II Fig. 9)."""
    pte = cl_pte_matrix(cl, "BB")
    inside = np.flatnonzero((cl["ell_lo"] >= ell_cut[0]) & (cl["ell_hi"] <= ell_cut[1]))
    fid = (inside[0], inside[-1])
    lo = [f"{v:.0f}" for v in cl["ell_lo"]]
    hi = [f"{v:.0f}" for v in cl["ell_hi"]]
    cmap, norm = S.pte_cmap(), S.pte_norm()
    with S.figure_style():
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        mesh = _heatmap(ax, pte, lo, hi, fid, r"$C_\ell^{BB}$", cmap, norm)
        ax.set_xlabel(r"$\ell_{\min}$")
        ax.set_ylabel(r"$\ell_{\max}$")
        S.pte_colorbar(fig, mesh, [ax], aspect=25, pad=0.02, shrink=0.9)
        return S.save(fig, out, "half")


def joint_pte_matrix(s, dtype):
    """``(PTE matrix, x)`` of one B-mode data type of the SACC ``s``: element
    ``[i, j]`` tests points ``i`` to ``j`` of every bin pair against zero
    together, with their covariance across pairs. ``x`` is their ``theta`` or
    ``ell``."""
    pairs = s.get_tracer_combinations(dtype)
    rows = np.array([s.indices(dtype, pair) for pair in pairs])
    tags = [s.data[k].tags for k in rows[0]]
    x = np.array([t["theta"] if "theta" in t else t["ell"] for t in tags], float)
    cov = s.covariance.dense
    n = len(x)
    pte = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            r = rows[:, i : j + 1].ravel()
            pte[i, j] = chi2_and_pte(s.mean[r], cov[np.ix_(r, r)])[2]
    return pte, x


def joint(s, out, scale_cut, ell_range):
    """PTEs of the pure-mode ξ+^B and ξ−^B and of C_ℓ^BB over every range of
    bins, all bin pairs tested together. The outlined range holds the bins
    centred inside ``scale_cut`` (arcmin) or ``ell_range``."""
    panels = (
        (sacc_io.PURE_TYPES["xip_B"], r"$\xi_+^B$", scale_cut, r"\theta", " [arcmin]"),
        (sacc_io.PURE_TYPES["xim_B"], r"$\xi_-^B$", scale_cut, r"\theta", " [arcmin]"),
        (sacc_io.CL_BB, r"$C_\ell^{BB}$", ell_range, r"\ell", ""),
    )
    with S.figure_style():
        fig, axes = plt.subplots(1, len(panels), figsize=(7.4, 2.9))
        for ax, (dtype, label, cut, symbol, unit) in zip(axes, panels):
            pte, x = joint_pte_matrix(s, dtype)
            inside = np.flatnonzero((x > cut[0]) & (x < cut[1]))
            names = [_fmt_angle(v) for v in x]
            fid = (inside[0], inside[-1])
            mesh = _heatmap(
                ax, pte, names, names, fid, label, S.pte_cmap(), S.pte_norm()
            )
            ax.set_xlabel(rf"first bin, ${symbol}${unit}")
            ax.set_ylabel(rf"last bin, ${symbol}${unit}")
        S.pte_colorbar(fig, mesh, axes, aspect=25, pad=0.02, shrink=0.9)
        return S.save(fig, out, "full")


def _outline_index(x, cut):
    inside = np.flatnonzero((x >= cut[0]) & (x <= cut[1]))
    if len(inside) == 0:
        return None
    return (int(inside[0]), int(inside[-1]))


def config_space_sacc(s, out, scale_cut=(1.0, 250.0)):
    """Paper II config-space PTE matrices (ξ+^B and ξ−^B) from a SACC file."""
    panels = (
        (sacc_io.PURE_TYPES["xip_B"], r"$\xi_+^B$"),
        (sacc_io.PURE_TYPES["xim_B"], r"$\xi_-^B$"),
    )
    cmap, norm = S.pte_cmap(), S.pte_norm()
    with S.figure_style():
        fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.85), sharey=True)
        for ax, (dtype, label) in zip(axes, panels):
            pte, x = joint_pte_matrix(s, dtype)
            names = [_fmt_angle(v) for v in x]
            fid = _outline_index(x, scale_cut)
            mesh = _heatmap(ax, pte, names, names, fid, label, cmap, norm)
            ax.set_xlabel(r"$\theta_{\min}$ [arcmin]")
        axes[0].set_ylabel(r"$\theta_{\max}$ [arcmin]")
        S.pte_colorbar(fig, mesh, list(axes), aspect=25, pad=0.02, shrink=0.9)
        return S.save(fig, out, "full")


def harmonic_sacc(s, out, ell_cut=(300, 1600)):
    """Paper II harmonic-space PTE matrix (C_ℓ^BB) from a SACC file."""
    pte, ell = joint_pte_matrix(s, sacc_io.CL_BB)
    names = [f"{v:.0f}" for v in ell]
    fid = _outline_index(ell, ell_cut)
    cmap, norm = S.pte_cmap(), S.pte_norm()
    with S.figure_style():
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        mesh = _heatmap(ax, pte, names, names, fid, r"$C_\ell^{BB}$", cmap, norm)
        ax.set_xlabel(r"$\ell_{\min}$")
        ax.set_ylabel(r"$\ell_{\max}$")
        S.pte_colorbar(fig, mesh, [ax], aspect=25, pad=0.02, shrink=0.9)
        return S.save(fig, out, "half")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figure", choices=("config_space", "harmonic"))
    parser.add_argument("sacc", help="assembled data-vector SACC file")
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
    s = sacc_io.load(args.sacc)
    if args.figure == "config_space":
        config_space_sacc(s, args.out, tuple(args.scale_cut))
    else:
        harmonic_sacc(s, args.out, tuple(args.ell_cut))


if __name__ == "__main__":
    main()
