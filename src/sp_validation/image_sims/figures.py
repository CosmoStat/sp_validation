"""Publication-grade real-versus-simulated validation figures for UNIONS image simulations.

Every figure shows real and simulated distributions on the exact same tiles
with the exact same cuts and weights, delete-one-pair jackknife uncertainties,
and the paired ratio (or difference for signed quantities) directly beneath
each panel so mismatches are as visible as matches and every figure reads
cleanly without its caption.

Subcommands
-----------
galaxy-magnitudes
    Counts by magnitude in u, g, r, i, z, z2 (shear-weighted + detected).
galaxy-colors-photoz
    Five-band colors (u-g, g-r, r-i, i-z, i-z2) and like-with-like v4 photo-z
    with tomographic bin boundaries.
galaxy-morphology
    Sizes (T/T_PSF, galaxy T), full ellipticity distributions p(|g|) overall
    and split by resolved/compact, and Sérsic index (overall & bright/faint).
galaxy-snr-weights
    Combined S/N, r-band S/N, multiband S/N ratios (g/r, z/r), band share in
    shape fit (G_SHARE, band combos), and shear/score weights.
galaxy-blending
    Nearest-neighbor distance, blend multiplicity (N_BLEND), and FRACFLUX_r.
response-by-property
    Weighted shear response R_score (and R_raw) in bins of r magnitude,
    T/T_PSF, S/N, |g| (matched R_shear), Sérsic n, photo-z bin, nearest
    neighbor distance, and G_SHARE / band combination.
stars-psf-field
    Star counts by magnitude (r, g, i, z), star colors, per-band PSF FWHM and
    |e_PSF|, and MegaCam focal-plane radial PSF profile.
psf-residuals
    Held-out star PSF model residuals (dT/T, de1, de2 distributions, residuals
    vs star magnitude and focal-plane radius, and chromatic star T/T_PSF vs g-r).
image-noise-coverage
    Per-band sky noise & 5-sigma depth, pixel-to-pixel noise correlation (single
    exposure & coadds), exposures/visits per tile, and masked area fraction.
image-artifacts
    Cosmic rays (count, length, brightness, serial CTI trail), satellite trails,
    bad columns & adjacent sky, bright saturated star halo profiles, leftover
    sky (SKYSIG & 2D CCD slopes), and opt-in effects (ghosts, asteroids, cirrus).
mismatches
    Rank all measured real-vs-simulated mismatches by impact on the weighted
    shear population and write a machine-readable JSON + Markdown summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from ..dashboard import style

SIM_COLOR = style.CINNABAR  # #BC4538
REAL_COLOR = style.INK  # #1B1611
AUX_COLOR = "#2A6F97"  # muted slate blue for secondary series (e.g. raw R / detected)
BAND_5_ALPHA = 0.09
BAND_10_ALPHA = 0.045


def _centers(edges: list[float] | np.ndarray) -> np.ndarray:
    e = np.asarray(edges, dtype=float)
    return 0.5 * (e[:-1] + e[1:])


def _geom_centers(edges: list[float] | np.ndarray) -> np.ndarray:
    e = np.asarray(edges, dtype=float)
    return np.sqrt(e[:-1] * e[1:])


def _step_edges_xy(
    edges: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Repeat bin heights to draw exact step bands with fill_between."""
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(y, 2)
    return xs, ys


def _headline_mismatch(
    cmp_val: np.ndarray,
    cmp_err: np.ndarray,
    weight_proxy: np.ndarray,
    *,
    mode: str = "ratio",
) -> str:
    """Short in-panel summary of the largest statistically significant mismatch."""
    c = np.asarray(cmp_val, dtype=float)
    e = np.asarray(cmp_err, dtype=float)
    w = np.asarray(weight_proxy, dtype=float)
    ok = np.isfinite(c) & np.isfinite(e) & (e > 0) & np.isfinite(w) & (w > 0)
    if not np.any(ok):
        return ""
    # Only consider bins with at least 2% of the peak density so empty tails don't dominate.
    wmax = float(np.nanmax(w[ok]))
    ok &= w >= 0.02 * wmax
    if not np.any(ok):
        return ""
    dev = (c - 1.0) if mode == "ratio" else c
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(ok, np.abs(dev) / e, -1.0)
    idx = int(np.nanargmax(z))
    if not ok[idx]:
        return ""
    if mode == "ratio":
        pct = 100.0 * (c[idx] - 1.0)
        return f"max {pct:+.1f}% ({z[idx]:.1f}$\\sigma$)"
    return f"max {c[idx]:+.3f} ({z[idx]:.1f}$\\sigma$)"


def _draw_panel_pair(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    edges: list[float] | np.ndarray,
    entry: dict[str, Any],
    *,
    xlabel: str,
    ylabel: str = "PDF",
    title: str = "",
    mode: str = "ratio",
    logy: bool = False,
    logx: bool = False,
    ratio_ylim: tuple[float, float] | None = None,
    show_legend: bool = False,
    extra_series: tuple[dict[str, Any], str] | None = None,
    vlines: list[float] | None = None,
) -> None:
    """Draw a matched real-vs-simulated distribution on ax_top and its ratio/diff on ax_bot."""
    e = np.asarray(edges, dtype=float)
    sim = np.asarray(entry["sim"], dtype=float)
    sim_e = np.asarray(entry["sim_err"], dtype=float)
    real = np.asarray(entry["real"], dtype=float)
    real_e = np.asarray(entry["real_err"], dtype=float)
    cmp_v = np.asarray(entry["cmp"], dtype=float)
    cmp_e = np.asarray(entry["cmp_err"], dtype=float)

    xs, rs = _step_edges_xy(e, real)
    _, re_ = _step_edges_xy(e, real_e)
    _, ss = _step_edges_xy(e, sim)
    _, se_ = _step_edges_xy(e, sim_e)

    # Top panel: real (charcoal) and simulated (cinnabar) step curves + 1-sigma JK bands.
    ax_top.fill_between(xs, rs - re_, rs + re_, color=REAL_COLOR, alpha=0.16, lw=0)
    ax_top.plot(xs, rs, color=REAL_COLOR, lw=1.25, label="Real tiles")
    ax_top.fill_between(xs, ss - se_, ss + se_, color=SIM_COLOR, alpha=0.22, lw=0)
    ax_top.plot(xs, ss, color=SIM_COLOR, lw=1.25, label="Simulated (Narcissus)")

    if extra_series is not None:
        ext, ext_label = extra_series
        ee = np.asarray(ext.get("edges", e), dtype=float)
        esim = np.asarray(ext["sim"], dtype=float)
        ereal = np.asarray(ext["real"], dtype=float)
        exs, ers = _step_edges_xy(ee, ereal)
        _, ess = _step_edges_xy(ee, esim)
        ax_top.plot(exs, ers, color=REAL_COLOR, lw=0.85, ls="--", alpha=0.75, label=f"Real ({ext_label})")
        ax_top.plot(exs, ess, color=AUX_COLOR, lw=0.95, ls="--", alpha=0.85, label=f"Sim ({ext_label})")

    if vlines:
        for v in vlines:
            ax_top.axvline(v, color=style.INK_MUTED, lw=0.7, ls=":")
            ax_bot.axvline(v, color=style.INK_MUTED, lw=0.7, ls=":")

    if logy:
        ax_top.set_yscale("log")
        pos_vals = np.concatenate([real[np.isfinite(real) & (real > 0)], sim[np.isfinite(sim) & (sim > 0)]])
        if len(pos_vals):
            ax_top.set_ylim(max(1e-3, 0.35 * float(np.min(pos_vals))), 4.5 * float(np.max(pos_vals)))
    else:
        ymax = np.nanmax(np.concatenate([real + real_e, sim + sim_e]))
        if np.isfinite(ymax) and ymax > 0:
            ax_top.set_ylim(0.0, 1.24 * float(ymax))
    if logx:
        ax_top.set_xscale("log")
        ax_bot.set_xscale("log")
        ax_bot.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax_bot.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_top.set_xlim(e[0], e[-1])
    ax_bot.set_xlim(e[0], e[-1])
    ax_top.set_ylabel(ylabel)
    ax_top.tick_params(labelbottom=False)
    if title:
        ax_top.set_title(title, fontsize=9, pad=3)

    badge = _headline_mismatch(cmp_v, cmp_e, real, mode=mode)
    if badge:
        ax_top.text(
            0.97,
            0.94,
            badge,
            transform=ax_top.transAxes,
            ha="right",
            va="top",
            fontsize=7.2,
            color=SIM_COLOR if "max" in badge else style.INK_MUTED,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=style.RAG, edgecolor=style.RULE, lw=0.5, alpha=0.92),
        )
    if show_legend:
        ax_top.legend(
            loc="lower right" if logy else "upper left",
            fontsize=6.7,
            handlelength=1.4,
            frameon=True,
            facecolor=style.RAG,
            edgecolor=style.RULE,
            framealpha=0.88,
        )

    # Bottom panel: ratio (sim/real) or difference (sim - real) with paired JK band.
    cx = _geom_centers(e) if logx else _centers(e)
    ref = 1.0 if mode == "ratio" else 0.0
    ax_bot.axhline(ref, color=style.INK_MUTED, lw=0.8, ls="--")
    if mode == "ratio":
        ax_bot.axhspan(0.95, 1.05, color=style.INK, alpha=BAND_5_ALPHA, lw=0)
        ax_bot.axhspan(0.90, 1.10, color=style.INK, alpha=BAND_10_ALPHA, lw=0)
    ok = np.isfinite(cmp_v) & np.isfinite(cmp_e) & (cmp_e < (2.0 if mode == "ratio" else 1e6))
    if np.any(ok):
        ax_bot.errorbar(
            cx[ok],
            cmp_v[ok],
            yerr=cmp_e[ok],
            fmt="o",
            color=SIM_COLOR,
            ms=2.6,
            lw=0.85,
            elinewidth=0.75,
            capsize=1.3,
        )
        if ratio_ylim is not None:
            ax_bot.set_ylim(*ratio_ylim)
        elif mode == "ratio":
            # Auto-span cleanly while keeping at least [0.85, 1.15] so small mismatches don't look tiny.
            lo = min(0.86, float(np.nanpercentile(cmp_v[ok] - cmp_e[ok], 5)) - 0.03)
            hi = max(1.14, float(np.nanpercentile(cmp_v[ok] + cmp_e[ok], 95)) + 0.03)
            ax_bot.set_ylim(max(0.4, lo), min(1.8, hi))
    ax_bot.set_xlabel(xlabel)
    ax_bot.set_ylabel("sim/real" if mode == "ratio" else "sim$-$real", fontsize=8)
    ax_bot.tick_params(labelsize=8)


def _draw_binned_points_with_ratio(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    x_pos: np.ndarray,
    entry: dict[str, Any],
    *,
    xlabel: str,
    ylabel: str,
    title: str = "",
    mode: str = "ratio",
    xticklabels: list[str] | None = None,
    logx: bool = False,
    ratio_ylim: tuple[float, float] | None = None,
    show_legend: bool = False,
    secondary: tuple[dict[str, Any], str] | None = None,
) -> None:
    """Draw binned points (e.g. R(x), color vs r, focal-plane profile) with ratio/diff beneath."""
    x = np.asarray(x_pos, dtype=float)
    sim = np.asarray(entry["sim"], dtype=float)
    sim_e = np.asarray(entry["sim_err"], dtype=float)
    real = np.asarray(entry["real"], dtype=float)
    real_e = np.asarray(entry["real_err"], dtype=float)
    cmp_v = np.asarray(entry["cmp"], dtype=float)
    cmp_e = np.asarray(entry["cmp_err"], dtype=float)

    dx = 0.0 if logx else (0.04 * (x[-1] - x[0]) / max(len(x), 1) if len(x) > 1 else 0.0)
    ok_r = np.isfinite(real)
    ok_s = np.isfinite(sim)
    ax_top.errorbar(
        x[ok_r] - dx, real[ok_r], yerr=real_e[ok_r],
        fmt="s-", color=REAL_COLOR, ms=3.4, lw=1.0, elinewidth=0.75, capsize=1.5,
        label="Real (weighted)" if secondary else "Real tiles",
    )
    ax_top.errorbar(
        x[ok_s] + dx, sim[ok_s], yerr=sim_e[ok_s],
        fmt="o-", color=SIM_COLOR, ms=3.4, lw=1.0, elinewidth=0.75, capsize=1.5,
        label="Sim (weighted)" if secondary else "Simulated",
    )
    if secondary is not None:
        sec, sec_lbl = secondary
        sr = np.asarray(sec["real"], dtype=float)
        ss = np.asarray(sec["sim"], dtype=float)
        ax_top.plot(x[np.isfinite(sr)], sr[np.isfinite(sr)], ":", color=REAL_COLOR, lw=0.9, alpha=0.7, label=f"Real ({sec_lbl})")
        ax_top.plot(x[np.isfinite(ss)], ss[np.isfinite(ss)], "--", color=AUX_COLOR, lw=0.95, alpha=0.85, label=f"Sim ({sec_lbl})")

    if logx:
        ax_top.set_xscale("log")
        ax_bot.set_xscale("log")
        ax_bot.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax_bot.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_top.set_ylabel(ylabel)
    ax_top.tick_params(labelbottom=False)
    if title:
        ax_top.set_title(title, fontsize=9, pad=3)

    badge = _headline_mismatch(cmp_v, cmp_e, np.ones_like(cmp_v), mode=mode)
    if badge:
        ax_top.text(
            0.97, 0.94, badge, transform=ax_top.transAxes, ha="right", va="top",
            fontsize=7.0, color=SIM_COLOR,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=style.RAG, edgecolor=style.RULE, lw=0.5, alpha=0.92),
        )
    if show_legend:
        ax_top.legend(
            loc="lower left",
            fontsize=6.5,
            handlelength=1.4,
            frameon=True,
            facecolor=style.RAG,
            edgecolor=style.RULE,
            framealpha=0.88,
        )

    ref = 1.0 if mode == "ratio" else 0.0
    ax_bot.axhline(ref, color=style.INK_MUTED, lw=0.8, ls="--")
    if mode == "ratio":
        ax_bot.axhspan(0.98, 1.02, color=style.INK, alpha=BAND_5_ALPHA, lw=0)
        ax_bot.axhspan(0.95, 1.05, color=style.INK, alpha=BAND_10_ALPHA, lw=0)
    ok = np.isfinite(cmp_v) & np.isfinite(cmp_e)
    if np.any(ok):
        ax_bot.errorbar(
            x[ok], cmp_v[ok], yerr=cmp_e[ok],
            fmt="o", color=SIM_COLOR, ms=3.0, lw=0.85, elinewidth=0.75, capsize=1.5,
        )
        if ratio_ylim is not None:
            ax_bot.set_ylim(*ratio_ylim)
        elif mode == "ratio":
            lo = min(0.93, float(np.nanmin(cmp_v[ok] - cmp_e[ok])) - 0.02)
            hi = max(1.07, float(np.nanmax(cmp_v[ok] + cmp_e[ok])) + 0.02)
            ax_bot.set_ylim(max(0.70, lo), min(1.30, hi))
    if xticklabels is not None:
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(xticklabels, fontsize=7.5)
    ax_bot.set_xlabel(xlabel)
    ax_bot.set_ylabel("sim/real" if mode == "ratio" else "sim$-$real", fontsize=8)
    ax_bot.tick_params(labelsize=8)


def _make_grid(
    nrows: int,
    ncols: int,
    figsize: tuple[float, float],
    suptitle: str,
) -> tuple[plt.Figure, list[tuple[plt.Axes, plt.Axes]]]:
    """Create a grid of (top distribution, bottom ratio) panel pairs."""
    fig = plt.figure(figsize=figsize, constrained_layout=False)
    top_pad = 0.82 if nrows == 1 else 0.90
    bot_pad = 0.16 if nrows == 1 else 0.085
    outer = gridspec.GridSpec(
        nrows, ncols, figure=fig, hspace=0.42, wspace=0.28,
        left=0.075, right=0.985, top=top_pad, bottom=bot_pad,
    )
    pairs = []
    for r in range(nrows):
        for c in range(ncols):
            inner = gridspec.GridSpecFromSubplotSpec(
                2, 1, subplot_spec=outer[r, c], height_ratios=[2.3, 1.0], hspace=0.05
            )
            ax_t = fig.add_subplot(inner[0])
            ax_b = fig.add_subplot(inner[1], sharex=ax_t)
            pairs.append((ax_t, ax_b))
    fig.suptitle(suptitle, fontsize=10.5, y=0.955 if nrows == 1 else 0.965)
    return fig, pairs


def _save_fig(fig: plt.Figure, out_path: str | Path, dpi: int = 210) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, facecolor=style.RAG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def plot_galaxy_magnitudes(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 1: Galaxy counts by magnitude in u, g, r, i, z, z2."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"Galaxy counts by magnitude ({n_p} matched tile pairs; solid: shear-weighted $r<24.5$, dashed: all detected)",
        )
        labels = [
            ("u", "CFHT $u$ [mag]"),
            ("g", "Subaru $g$ [mag]"),
            ("r", "CFHT $r$ [mag]"),
            ("i", "Pan-STARRS $i$ [mag]"),
            ("z", "Subaru $z$ [mag]"),
            ("z2", "Pan-STARRS $z_2$ [mag]"),
        ]
        for idx, ((b, xl), (ax_t, ax_b)) in enumerate(zip(labels, panels, strict=True)):
            _draw_panel_pair(
                ax_t, ax_b, h[f"mag_{b}"]["edges"], h[f"mag_{b}"],
                xlabel=xl,
                ylabel="weight / deg$^2$ / 0.5 mag" if idx % 3 == 0 else "",
                title=f"${b}$ band",
                logy=True,
                ratio_ylim=(0.65, 1.35),
                show_legend=(idx == 0),
                extra_series=(h[f"mag_det_{b}"], "all det."),
            )
        _save_fig(fig, out_path)


def plot_galaxy_colors_photoz(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 2: Dust-corrected galaxy colors (u-g, g-r, r-i, i-z, i-z2) and v4 photo-z."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"Galaxy colors & like-with-like v4 photo-$z$ (shear-weighted, $r<24.5$, {n_p} pairs, dust-corrected)",
        )
        specs = [
            ("color_u-g", "$u - g$ [mag]", "$u - g$ color", None),
            ("color_g-r", "$g - r$ [mag]", "$g - r$ color", None),
            ("color_r-i", "$r - i$ [mag]", "$r - i$ color", None),
            ("color_i-z", "$i - z$ [mag]", "$i - z$ (Subaru)", None),
            ("color_i-z2", "$i - z_2$ [mag]", "$i - z_2$ (Pan-STARRS)", None),
            ("photoz", "$z_{\\rm phot}$ (frostz v4)", "Photo-$z$ & tomo bins", list(h["tomo_bin"]["edges"])),
        ]
        for idx, ((k, xl, ttl, vl), (ax_t, ax_b)) in enumerate(zip(specs, panels, strict=True)):
            _draw_panel_pair(
                ax_t, ax_b, h[k]["edges"], h[k],
                xlabel=xl,
                ylabel="Weighted PDF" if idx % 3 == 0 else "",
                title=ttl,
                ratio_ylim=(0.65, 1.35),
                show_legend=(idx == 0),
                vlines=vl,
            )
        _save_fig(fig, out_path)


def plot_galaxy_morphology(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 3: Galaxy sizes, full ellipticity distributions p(|g|), and Sérsic index."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"Galaxy sizes, full ellipticity $p(|g|)$, and Sersic index (shear-weighted, $r<24.5$, {n_p} pairs)",
        )
        specs = [
            ("size_ratio", "$T / T_{\\rm PSF}$", "Relative size $T/T_{\\rm PSF}$", True, None),
            ("t_gal", "Galaxy $T$ [arcsec$^2$]", "Galaxy area $T$", True, None),
            ("ellip_abs", "$|g|$", "Full $|g|$ (all shear galaxies)", False, (h["ellip_abs_unweighted"], "unweighted")),
            ("ellip_abs_resolved", "$|g|$ ($T/T_{\\rm PSF} \\geq 1.5$)", "Resolved $|g|$ ($T/T_{\\rm PSF}\\geq 1.5$)", False, None),
            ("ellip_abs_compact", "$|g|$ ($T/T_{\\rm PSF} < 1.5$)", "Compact $|g|$ ($T/T_{\\rm PSF}<1.5$)", False, None),
            ("sersic_n", "Tractor Sersic $n$", "Sersic $n$ (isolated; dashed: $r<21$)", False, (h["sersic_n_bright"], "$r<21$")),
        ]
        for idx, ((k, xl, ttl, lx, ext), (ax_t, ax_b)) in enumerate(zip(specs, panels, strict=True)):
            _draw_panel_pair(
                ax_t, ax_b, h[k]["edges"], h[k],
                xlabel=xl,
                ylabel="Weighted PDF" if idx % 3 == 0 else "",
                title=ttl,
                logx=lx,
                ratio_ylim=(0.55, 1.45),
                show_legend=(idx in (0, 2, 5)),
                extra_series=ext,
            )
        _save_fig(fig, out_path)


def plot_galaxy_snr_weights(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 4: S/N, multiband S/N ratios, band share in shape fit, and shear weights."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"S/N, band share in shape fit, and shear/score weights ($r<24.5$, {n_p} matched pairs)",
        )
        specs = [
            ("snr", "Combined fit S/N", "Combined S/N (shear-weighted)", True),
            ("snr_g_over_r", "$\\mathrm{S/N}_g / \\mathrm{S/N}_r$", "Subaru $g$ vs $r$ S/N ratio", False),
            ("snr_z_over_r", "$\\mathrm{S/N}_z / \\mathrm{S/N}_r$", "Subaru $z$ vs $r$ S/N ratio", False),
            ("g_share", "$g$-band share of $\\mathrm{S/N}^2$", "Share of $g$ in shape fit", False),
            ("weight", "Cell shear weight $w$", "Survey weight $W(\\mathrm{S/N}, T/T_{\\rm PSF})$ (unweighted dist.)", False),
            ("score_factor", "Radial score factor $W(|g|)$", "Radial score factor $|e_{\\rm score}|/|g|$", False),
        ]
        for idx, ((k, xl, ttl, lx), (ax_t, ax_b)) in enumerate(zip(specs, panels, strict=True)):
            _draw_panel_pair(
                ax_t, ax_b, h[k]["edges"], h[k],
                xlabel=xl,
                ylabel="PDF" if idx % 3 == 0 else "",
                title=ttl,
                logx=lx,
                ratio_ylim=(0.65, 1.35),
                show_legend=(idx == 0),
            )
        _save_fig(fig, out_path)


def plot_galaxy_blending(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 5: Nearest-neighbor distance, blend multiplicity, and blended flux fraction."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            1, 3, (10.5, 4.0),
            f"Blending and neighbors (shear-weighted, $r<24.5$, {n_p} matched pairs)",
        )
        specs = [
            ("nearest_neighbor", "Nearest detection $d_{\\rm nn}$ [arcsec]", "Distance to nearest neighbor", False, False),
            ("n_blend", "Blend group size $N_{\\rm blend}$", "Blend multiplicity", False, True),
            ("fracflux_r", "Neighbor flux ratio $\\mathrm{FRACFLUX}_r$", "Blended light fraction ($r$)", False, True),
        ]
        for idx, ((k, xl, ttl, lx, ly), (ax_t, ax_b)) in enumerate(zip(specs, panels, strict=True)):
            _draw_panel_pair(
                ax_t, ax_b, h[k]["edges"], h[k],
                xlabel=xl,
                ylabel="Weighted PDF" if idx == 0 else "",
                title=ttl,
                logx=lx,
                logy=ly,
                ratio_ylim=(0.60, 1.30),
                show_legend=(idx == 0),
            )
        _save_fig(fig, out_path)


def plot_response_by_property(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 6: Weighted shear response R_score (and R_raw) across 8 key galaxy properties."""
    resp = data["response"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 4, (12.2, 6.4),
            f"Weighted shear response $R_{{\\rm score}}$ (solid) and raw $R_{{\\rm raw}}$ (dashed) vs galaxy properties ({n_p} pairs, $r<24.5$)",
        )
        specs = [
            ("r", "$r$ [mag]", "Magnitude $r$", False, None),
            ("T/T_PSF", "$T / T_{\\rm PSF}$", "Size ratio $T/T_{\\rm PSF}$", True, None),
            ("S/N", "Combined S/N", "Signal-to-noise", True, None),
            ("ellip_matched", "$|g|_{\\rm NOSHEAR}$", "Ellipticity $|g|$ (matched $R_{\\rm shear}$)", False, None),
            ("sersic_n", "Tractor Sersic $n$", "Sersic index $n$", False, None),
            ("photoz", "Tomographic $z_{\\rm phot}$ bin", "Photo-$z$ bin (v4)", False, ["B1", "B2", "B3", "B4"]),
            ("d_nn", "Nearest neighbor $d_{\\rm nn}$ [arcsec]", "Nearest-neighbor distance", False, ["$<1.5$", "1.5-2.5", "2.5-4", "4-6", "$>6$"]),
            ("g_share", "$g$-band $\\mathrm{S/N}^2$ share", "Band share $g_{\\rm share}$", False, None),
        ]
        for idx, ((k, xl, ttl, lx, xtl), (ax_t, ax_b)) in enumerate(zip(specs, panels, strict=True)):
            edges = np.asarray(resp[k]["edges"], dtype=float)
            if xtl is not None:
                x = np.arange(len(xtl), dtype=float)
            else:
                x = _geom_centers(edges) if lx else _centers(edges)
            _draw_binned_points_with_ratio(
                ax_t, ax_b, x, resp[k]["R_score"],
                xlabel=xl,
                ylabel="Shear response $R$" if idx % 4 == 0 else "",
                title=ttl,
                mode="ratio",
                xticklabels=xtl,
                logx=lx and (xtl is None),
                ratio_ylim=(0.88, 1.12),
                show_legend=(idx == 0),
                secondary=(resp[k]["R_raw"], "raw $R$"),
            )
        _save_fig(fig, out_path)


def plot_stars_psf_field(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 7: Star counts, colors, red-dwarf dust slope, per-band PSF, and focal-plane PSF."""
    h = data["histograms"]
    fp = data["focal_plane_radial"]
    rd = data.get("red_dwarf_dust")
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            3, 3, (10.8, 9.0),
            f"Stars, red-dwarf dust reddening, per-band PSF (shear-weighted), and MegaCam focal plane ({n_p} pairs)",
        )
        # Row 1: star counts (r), star g-r color, red-dwarf observed g-r vs SFD E(g-r).
        _draw_panel_pair(
            *panels[0], h["star_mag_r"]["edges"], h["star_mag_r"],
            xlabel="Star $r$ [mag]", ylabel="stars / deg$^2$ / 0.5 mag",
            title="Star counts ($r$)", logy=True, ratio_ylim=(0.65, 1.35), show_legend=True,
        )
        _draw_panel_pair(
            *panels[1], h["star_g-r"]["edges"], h["star_g-r"],
            xlabel="Star $g - r$ [mag]", ylabel="PDF",
            title="Star $g - r$ color ($18<r<21.5$)", ratio_ylim=(0.65, 1.35),
        )
        if rd and rd.get("egr_edges"):
            sl = rd.get("slope", {})
            sl_lbl = (
                f"Red dwarfs: slope {sl['sim']:.2f} vs {sl['real']:.2f}"
                if "sim" in sl
                else "Red-dwarf $g-r$ vs dust $E(g-r)$"
            )
            _draw_binned_points_with_ratio(
                *panels[2], _centers(rd["egr_edges"]), rd,
                xlabel="SFD reddening $E(g - r)$ [mag]", ylabel="Observed $g - r$ [mag]",
                title=sl_lbl, mode="diff", ratio_ylim=(-0.06, 0.06),
            )
        else:
            _draw_panel_pair(
                *panels[2], h["star_r-i"]["edges"], h["star_r-i"],
                xlabel="Star $r - i$ [mag]", ylabel="PDF",
                title="Star $r - i$ color ($18<r<21.5$)", ratio_ylim=(0.65, 1.35),
            )
        # Row 2: Per-band PSF FWHM (r, g, z).
        _draw_panel_pair(
            *panels[3], h["psf_fwhm_r"]["edges"], h["psf_fwhm_r"],
            xlabel="PSF FWHM$_r$ [arcsec]", ylabel="Weighted PDF",
            title="MegaCam $r$ PSF FWHM", ratio_ylim=(0.75, 1.25),
        )
        _draw_panel_pair(
            *panels[4], h["psf_fwhm_g"]["edges"], h["psf_fwhm_g"],
            xlabel="PSF FWHM$_g$ [arcsec]", ylabel="",
            title="Subaru $g$ PSF FWHM", ratio_ylim=(0.75, 1.25),
        )
        _draw_panel_pair(
            *panels[5], h["psf_fwhm_z"]["edges"], h["psf_fwhm_z"],
            xlabel="PSF FWHM$_z$ [arcsec]", ylabel="",
            title="Subaru $z$ PSF FWHM", ratio_ylim=(0.75, 1.25),
        )
        # Row 3: r PSF |e|, focal-plane radial FWHM, focal-plane radial |e|.
        _draw_panel_pair(
            *panels[6], h["psf_e_r"]["edges"], h["psf_e_r"],
            xlabel="$|e_{\\rm PSF}|$ ($r$ band)", ylabel="Weighted PDF",
            title="MegaCam $r$ PSF $|e|$", ratio_ylim=(0.70, 1.30),
        )
        r_mid = _centers(fp["edges_deg"])
        _draw_binned_points_with_ratio(
            *panels[7], r_mid, fp["fwhm"],
            xlabel="Focal-plane radius [deg]", ylabel="FWHM [arcsec]",
            title="PSF FWHM over focal plane", mode="ratio", ratio_ylim=(0.95, 1.05),
        )
        _draw_binned_points_with_ratio(
            *panels[8], r_mid, fp["e_abs"],
            xlabel="Focal-plane radius [deg]", ylabel="$\\langle |e_{\\rm PSF}| \\rangle$",
            title="PSF $|e|$ over focal plane", mode="ratio", ratio_ylim=(0.90, 1.10),
        )
        _save_fig(fig, out_path)


def plot_psf_residuals(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 8: PSF model error at held-out stars (dT/T, de1, de2, vs mag, vs radius, vs color)."""
    h = data["histograms"]
    fp = data["focal_plane_radial"]
    mr = data["residuals_by_mag"]
    sc = data["star_size_by_color"]
    n_p = data["n_pairs"]
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"PSF model errors at held-out stars and chromatic star size residual ({n_p} pairs, matched exposures)",
        )
        _draw_panel_pair(
            *panels[0], h["psf_dt_over_t"]["edges"], h["psf_dt_over_t"],
            xlabel="$(T_{\\star} - T_{\\rm PSF})/T_{\\rm PSF}$", ylabel="PDF",
            title="Held-out star size error $\\delta T / T$", ratio_ylim=(0.65, 1.35), show_legend=True,
        )
        _draw_panel_pair(
            *panels[1], h["psf_de1"]["edges"], h["psf_de1"],
            xlabel="$e_{1,\\star} - e_{1,{\\rm PSF}}$", ylabel="",
            title="Held-out star $\\delta e_1$", ratio_ylim=(0.65, 1.35),
        )
        _draw_panel_pair(
            *panels[2], h["psf_de2"]["edges"], h["psf_de2"],
            xlabel="$e_{2,\\star} - e_{2,{\\rm PSF}}$", ylabel="",
            title="Held-out star $\\delta e_2$", ratio_ylim=(0.65, 1.35),
        )
        _draw_binned_points_with_ratio(
            *panels[3], _centers(mr["mag_edges"]), mr["dt_over_t_rms"],
            xlabel="Star magnitude $r$", ylabel="$\\mathrm{rms}(\\delta T / T)$",
            title="Size error RMS vs magnitude", mode="ratio", ratio_ylim=(0.75, 1.25),
        )
        _draw_binned_points_with_ratio(
            *panels[4], _centers(fp["edges_deg"]), fp["de1_rms"],
            xlabel="Focal-plane radius [deg]", ylabel="$\\mathrm{rms}(\\delta e_1)$",
            title="Ellipticity error RMS vs radius", mode="ratio", ratio_ylim=(0.75, 1.25),
        )
        _draw_binned_points_with_ratio(
            *panels[5], _centers(sc["gr_edges"]), sc,
            xlabel="Star $g - r$ [mag]", ylabel="Median $T/T_{\\rm PSF}$ (stars)",
            title="Chromatic PSF: star $T/T_{\\rm PSF}$ vs $g-r$", mode="diff", ratio_ylim=(-0.015, 0.015),
        )
        _save_fig(fig, out_path)


def plot_image_noise_coverage(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 9: Per-band sky noise & depth, pixel noise correlation, exposures/tile, masked area."""
    h = data["histograms"]
    n_p = data["n_pairs"]
    bands = ("u", "g", "r", "i", "z", "z2")
    with style.figure_style():
        fig, panels = _make_grid(
            2, 3, (10.5, 6.2),
            f"Sky noise, 5$\\sigma$ depth, pixel noise correlation, exposures, and masked area ({n_p} pairs)",
        )
        # 1. Per-band sky noise (FLUXERR uJy at r=24-25).
        x_b = np.arange(len(bands), dtype=float)
        noise_entry = {
            k: [data["noise_uJy_by_band"][b][k] for b in bands]
            for k in ("sim", "sim_err", "real", "real_err", "cmp", "cmp_err")
        }
        _draw_binned_points_with_ratio(
            *panels[0], x_b, noise_entry,
            xlabel="Band", ylabel="Faint flux error [$\\mu$Jy]",
            title="Sky noise per band ($r=24$--$25$)", mode="ratio",
            xticklabels=list(bands), ratio_ylim=(0.88, 1.12), show_legend=True,
        )
        # 2. Per-band 5-sigma depth.
        depth_entry = {
            k: [data["depth_5sig_by_band"][b][k] for b in bands]
            for k in ("sim", "sim_err", "real", "real_err", "cmp", "cmp_err")
        }
        _draw_binned_points_with_ratio(
            *panels[1], x_b, depth_entry,
            xlabel="Band", ylabel="$5\\sigma$ depth [mag]",
            title="5$\\sigma$ depth per band", mode="diff",
            xticklabels=list(bands), ratio_ylim=(-0.15, 0.15),
        )
        # 3. Pixel-to-pixel noise correlation (plane-subtracted r exposures + coadd bands if present).
        pix = data.get("pixels")
        if pix and "acorr" in pix:
            coadd_ac = pix.get("coadd_acorr", {})
            items_ac = [
                ("$r$ exp\n(1,0)", pix["acorr"]["dx1"]),
                ("$r$ exp\n(0,1)", pix["acorr"]["dy1"]),
                ("$r$ exp\n(1,1)", pix["acorr"]["diag"]),
            ]
            for b in ("u", "g", "r", "i", "z"):
                if b in coadd_ac and "dx1" in coadd_ac[b]:
                    items_ac.append((f"${b}$ coadd\n(1,0)", coadd_ac[b]["dx1"]))
            lbls = [it[0] for it in items_ac]
            ac_entry = {
                k: [100.0 * it[1][k] for it in items_ac]
                for k in ("sim", "sim_err", "real", "real_err", "cmp", "cmp_err")
            }
            _draw_binned_points_with_ratio(
                *panels[2], np.arange(len(lbls), dtype=float), ac_entry,
                xlabel="Image / lag $(\\Delta x, \\Delta y)$", ylabel="Lag-1 autocorr. [%]",
                title=f"Blank-sky noise correlation ({pix['n_pairs']} pairs)",
                mode="diff", xticklabels=lbls, ratio_ylim=(-4.0, 4.0),
            )
            panels[2][1].tick_params(axis="x", labelsize=6.5)
        else:
            _draw_panel_pair(
                *panels[2], h["depth_r"]["edges"], h["depth_r"],
                xlabel="$r$-band 5$\\sigma$ depth [mag]", ylabel="PDF",
                title="$r$-band depth distribution", ratio_ylim=(0.65, 1.35),
            )
        # 4. Exposures per tile (N_EPOCH).
        _draw_panel_pair(
            *panels[3], h["n_epoch"]["edges"], h["n_epoch"],
            xlabel="MegaCam $r$ exposures per galaxy", ylabel="PDF",
            title="Exposures per tile ($N_{\\rm epoch}$)", ratio_ylim=(0.75, 1.25),
        )
        # 5. Subaru visits (g & z).
        _draw_panel_pair(
            *panels[4], h["n_visits_g"]["edges"], h["n_visits_g"],
            xlabel="Subaru visits per galaxy", ylabel="",
            title="Subaru $g$ visits (dashed: $z$)", ratio_ylim=(0.75, 1.25),
            extra_series=(h["n_visits_z"], "$z$ visits"),
        )
        # 6. Masked area fraction across tiles.
        _draw_panel_pair(
            *panels[5], h["masked_fraction"]["edges"], h["masked_fraction"],
            xlabel="Masked sky fraction ($\\mathrm{MASK\\_NATIVE} \\neq 0$)", ylabel="",
            title="Masked area per tile", ratio_ylim=(0.55, 1.45),
        )
        _save_fig(fig, out_path)


def plot_image_artifacts(data: dict[str, Any], out_path: str | Path) -> None:
    """Figure 10: Cosmic rays, CTI trail, satellite trails, bad columns, bright star halos, leftover sky, ghosts/asteroids."""
    pix = data.get("pixels")
    h_img = data["histograms"]
    with style.figure_style():
        n_pix_pairs = pix["n_pairs"] if pix else 0
        fig, panels = _make_grid(
            2, 4, (12.4, 6.4),
            f"Exposure artifacts & leftover sky (pixels: {n_pix_pairs} redrawn pairs; SKYSIG: {data['n_pairs']} pairs)",
        )
        if pix:
            ph = pix["histograms"]
            _draw_panel_pair(
                *panels[0], ph["cr_count"]["edges"], ph["cr_count"],
                xlabel="Cosmic rays / CCD / 150 s", ylabel="PDF",
                title="Cosmic-ray rate per CCD", ratio_ylim=(0.45, 1.55), show_legend=True,
            )
            _draw_panel_pair(
                *panels[1], ph["cr_length"]["edges"], ph["cr_length"],
                xlabel="CR track length [px]", ylabel="",
                title="Cosmic-ray length", logx=True, ratio_ylim=(0.45, 1.55),
            )
            _draw_panel_pair(
                *panels[2], ph["cr_flux"]["edges"], ph["cr_flux"],
                xlabel="CR integrated flux [ADU]", ylabel="",
                title="Cosmic-ray brightness", logx=True, ratio_ylim=(0.45, 1.55),
            )
            cti = pix["cti_trail"]
            _draw_binned_points_with_ratio(
                *panels[3], np.asarray(cti["lag_px"], dtype=float), cti,
                xlabel="Pixels behind CR hit", ylabel="Trail [$10^{-4}$ of hit]",
                title="Serial CTI charge trail", mode="diff", ratio_ylim=(-4.0, 4.0),
            )
            bp = pix["bright_star_profile"]
            _draw_binned_points_with_ratio(
                *panels[4], _geom_centers(bp["radius_arcsec_edges"]), bp,
                xlabel="Radius from bright star [arcsec]", ylabel="Surface brightness / $F_{\\star}$",
                title="Saturated star wings & halo", mode="ratio", logx=True, ratio_ylim=(0.4, 2.0),
            )
            bp_vals = np.asarray(bp["real"] + bp["sim"], dtype=float)
            if np.any(np.isfinite(bp_vals) & (bp_vals > 0)):
                panels[4][0].set_yscale("log")
            bc = pix["bad_col_adj_sigma"]
            _draw_binned_points_with_ratio(
                *panels[5], np.asarray(bc["dist_px"], dtype=float), bc,
                xlabel="Distance from bad column [px]", ylabel="Median sky [$\\sigma$]",
                title="Sky beside bad columns", mode="diff", ratio_ylim=(-0.15, 0.15),
            )
            _draw_panel_pair(
                *panels[6], h_img["skysig_g"]["edges"], h_img["skysig_g"],
                xlabel="Tractor $\\mathrm{SKYSIG}_g$ [$\\sigma$] (dashed: $r$)", ylabel="",
                title="Leftover sky (100 pairs)", ratio_ylim=(0.35, 1.65),
                extra_series=(h_img["skysig_r"], "$r$ band"),
            )
            # Panel 8: Summary scorecard of scalar artifact rates (CRs, dead px, sat px, spikes, sky slope).
            ax_t, ax_b = panels[7]
            sc = pix["scalars"]
            rows_lbl = ["CR rate", "Dead px", "Sat. px", "Spikes", "Sky slope"]
            keys_s = ["cr_per_ccd_150s", "dead_frac", "sat_frac", "spike_excess", "sky_slope_pct"]
            scales = [1.0, 100.0, 100.0, 1e6, 1.0]
            ratios = [sc[k]["cmp"] for k in keys_s]
            r_errs = [sc[k]["cmp_err"] for k in keys_s]
            y_pos = np.arange(len(rows_lbl))
            ax_t.axvline(1.0, color=style.INK_MUTED, lw=0.8, ls="--")
            ax_t.axvspan(0.90, 1.10, color=style.INK, alpha=BAND_5_ALPHA, lw=0)
            ax_t.errorbar(ratios, y_pos, xerr=r_errs, fmt="o", color=SIM_COLOR, ms=4.0, lw=1.0, capsize=2.0)
            ax_t.set_yticks(y_pos)
            ax_t.set_yticklabels(rows_lbl, fontsize=7.2)
            ax_t.set_xlim(0.45, 1.85)
            ax_t.set_ylim(-0.6, len(rows_lbl) - 0.4)
            ax_t.tick_params(axis="x", labelsize=7.5)
            ax_t.set_title("Exposure artifact ratios (sim/real)", fontsize=8.8, pad=3)
            for yi, (k, sc_f) in enumerate(zip(keys_s, scales, strict=True)):
                sv = sc[k]["sim"] * sc_f
                rv = sc[k]["real"] * sc_f
                ax_t.text(1.82, yi, f"{sv:.3g}/{rv:.3g}", ha="right", va="center", fontsize=6.4, color=style.INK_MUTED)
            # Bottom subpanel: satellite trail weightmask calibration + opt-in effects status.
            ax_b.axis("off")
            opt_lines = [
                "Sat. trails: ~2.3%/CCD (weightmask)",
                "Opt-in (off in cal. pairs; every-effect):",
                "- Ghosts: $|\\Delta m|<3\\times10^{-3}$ (4 tiles)",
                "- Asteroids: rate matched, $|\\Delta m|<2\\times10^{-3}$",
                "- Cirrus/dust: $+1.2\\pm2.0\\times10^{-3}$ / unit",
            ]
            ax_b.text(
                0.0, 0.92, "\n".join(opt_lines),
                transform=ax_b.transAxes,
                va="top", ha="left", fontsize=5.8, color=style.INK, linespacing=1.22,
            )
        else:
            # Fallback when only 100-pair catalog SKYSIG is available.
            for idx, b in enumerate(("u", "g", "r", "i", "z", "z2")):
                _draw_panel_pair(
                    *panels[idx], h_img[f"skysig_{b}"]["edges"], h_img[f"skysig_{b}"],
                    xlabel=f"Tractor $\\mathrm{{SKYSIG}}_{{{b}}}$ [$\\sigma$]",
                    ylabel="PDF" if idx % 4 == 0 else "",
                    title=f"Leftover sky ${b}$ band",
                    show_legend=(idx == 0),
                )
            for ax_t, ax_b in panels[6:]:
                ax_t.axis("off")
                ax_b.axis("off")
        _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Ranked mismatch report
# ---------------------------------------------------------------------------


def rank_mismatches(
    gal_data: dict[str, Any],
    star_data: dict[str, Any] | None = None,
    img_data: dict[str, Any] | None = None,
    *,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build a ranked list of real-vs-simulated mismatches by population impact."""
    items: list[dict[str, Any]] = []

    def _add(
        category: str,
        quantity: str,
        sim_val: float,
        real_val: float,
        cmp_val: float,
        cmp_err: float,
        *,
        mode: str = "ratio",
        impact_weight: float = 1.0,
        note: str = "",
    ) -> None:
        if not (np.isfinite(cmp_val) and np.isfinite(cmp_err) and cmp_err > 0):
            return
        delta = (cmp_val - 1.0) if mode == "ratio" else cmp_val
        sigma = abs(delta) / cmp_err
        # Impact score combines fractional magnitude and statistical significance.
        mag_frac = abs(delta) if mode == "ratio" else abs(delta) / max(abs(real_val), 0.1)
        score = impact_weight * mag_frac * min(sigma, 20.0)
        items.append(
            {
                "category": category,
                "quantity": quantity,
                "sim": float(sim_val),
                "real": float(real_val),
                "mode": mode,
                "cmp": float(cmp_val),
                "cmp_err": float(cmp_err),
                "delta_pct": float(100.0 * delta) if mode == "ratio" else None,
                "sigma": float(sigma),
                "impact_score": float(score),
                "note": note,
            }
        )

    # 1. Response mismatches (highest impact_weight = 3.0 because R enters shear directly).
    resp = gal_data["response"]
    for slice_name, label_fmt in (
        ("all", lambda i, e: "Global weighted R_score"),
        ("r", lambda i, e: f"R_score at r = {e[i]:.2f}-{e[i+1]:.2f}"),
        ("T/T_PSF", lambda i, e: f"R_score at T/T_PSF = {e[i]:.2f}-{e[i+1]:.2f}"),
        ("S/N", lambda i, e: f"R_score at S/N = {e[i]:.0f}-{e[i+1]:.0f}"),
        ("photoz", lambda i, e: f"R_score in photo-z bin {i+1} ({e[i]:.3f}-{e[i+1]:.3f})"),
        ("bands", lambda i, e: f"R_score in band combo {['r only','r+g','r+z','r+g+z'][i]}"),
    ):
        edges = resp[slice_name]["edges"]
        rs = resp[slice_name]["R_score"]
        for i in range(len(edges) - 1):
            _add(
                "response",
                label_fmt(i, edges),
                rs["sim"][i],
                rs["real"][i],
                rs["cmp"][i],
                rs["cmp_err"][i],
                mode="ratio",
                impact_weight=4.0,
            )

    # 2. Headline weighted galaxy population scalars (impact_weight = 3.0).
    for name, entry in gal_data["scalars"].items():
        _add(
            "galaxy_population",
            name,
            entry["sim"],
            entry["real"],
            entry["cmp"],
            entry["cmp_err"],
            mode="ratio",
            impact_weight=3.0,
        )

    # 3. Colors & v4 photo-z vs r magnitude.
    cvr = gal_data["color_vs_r"]
    re_ = cvr["r_edges"]
    for k in ("u-r", "g-r", "i-r", "z-r", "z2-r", "photoz"):
        if k not in cvr:
            continue
        ent = cvr[k]
        # Report worst bin in r = 21-24 (the core shear sample).
        best_i = max(range(2, len(re_) - 1), key=lambda i: abs(ent["cmp"][i]) if np.isfinite(ent["cmp"][i]) else -1.0)
        _add(
            "color_photoz",
            f"{k} at r = {re_[best_i]:.0f}-{re_[best_i+1]:.0f}",
            ent["sim"][best_i],
            ent["real"][best_i],
            ent["cmp"][best_i],
            ent["cmp_err"][best_i],
            mode="diff",
            impact_weight=2.0,
        )

    # 4. Star & PSF mismatches.
    if star_data:
        mr = star_data["residuals_by_mag"]
        _add(
            "star_psf",
            "Held-out star rms(dT/T) at r=19-20",
            mr["dt_over_t_rms"]["sim"][2],
            mr["dt_over_t_rms"]["real"][2],
            mr["dt_over_t_rms"]["cmp"][2],
            mr["dt_over_t_rms"]["cmp_err"][2],
            mode="ratio",
            impact_weight=1.8,
        )
        _add(
            "star_psf",
            "Held-out star rms(de1) at r=19-20",
            mr["de1_rms"]["sim"][2],
            mr["de1_rms"]["real"][2],
            mr["de1_rms"]["cmp"][2],
            mr["de1_rms"]["cmp_err"][2],
            mode="ratio",
            impact_weight=1.8,
        )
        rd = star_data.get("red_dwarf_dust", {}).get("slope", {})
        if "sim" in rd:
            _add(
                "star_psf",
                "Red-dwarf dust slope d(g-r)/dE(g-r)",
                rd["sim"],
                rd["real"],
                rd["diff"],
                rd["diff_err"],
                mode="diff",
                impact_weight=1.5,
            )
        sc_col = star_data.get("star_size_by_color", {})
        if "sim" in sc_col and len(sc_col["sim"]) >= 5:
            _add(
                "star_psf",
                "Chromatic star T/T_PSF at g-r = 1.4-1.8",
                sc_col["sim"][-1],
                sc_col["real"][-1],
                sc_col["cmp"][-1],
                sc_col["cmp_err"][-1],
                mode="diff",
                impact_weight=1.6,
            )

    # 5. Image & exposure mismatches.
    if img_data:
        for b in ("u", "g", "r", "i", "z", "z2"):
            ent = img_data["noise_uJy_by_band"][b]
            _add(
                "image_noise",
                f"Sky noise ({b} FLUXERR at r=24-25)",
                ent["sim"],
                ent["real"],
                ent["cmp"],
                ent["cmp_err"],
                mode="ratio",
                impact_weight=1.6,
            )
        for b in ("g", "z", "r"):
            ent_s = img_data.get("skysig_med_by_band", {}).get(b)
            if ent_s:
                _add(
                    "image_sky",
                    f"Leftover sky SKYSIG_{b} [sigma]",
                    ent_s["sim"],
                    ent_s["real"],
                    ent_s["cmp"],
                    ent_s["cmp_err"],
                    mode="diff",
                    impact_weight=1.4,
                )
        pix = img_data.get("pixels")
        if pix:
            for k, lbl in (
                ("white_rms", "r-exposure blank-sky white noise"),
                ("cr_per_ccd_150s", "Cosmic rays per CCD (150s)"),
                ("spike_excess", "Bright-star diffraction spike excess"),
                ("dead_frac", "Dead/bad-column pixel fraction"),
                ("sat_frac", "Saturated/bleeding pixel fraction"),
                ("sky_slope_pct", "2D CCD sky gradient"),
            ):
                ent = pix["scalars"].get(k)
                if ent:
                    _add(
                        "image_artifacts",
                        lbl,
                        ent["sim"],
                        ent["real"],
                        ent["cmp"],
                        ent["cmp_err"],
                        mode="ratio",
                        impact_weight=0.7,
                    )

    items.sort(key=lambda x: x["impact_score"], reverse=True)
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(items, indent=1))
    if out_md is not None:
        lines = [
            "# Ranked Real-vs-Simulated Mismatches",
            "",
            "| Rank | Category | Quantity | Simulated | Real | Sim vs Real | Significance |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
        for r_i, it in enumerate(items[:35], start=1):
            if it["mode"] == "ratio":
                diff_s = f"{it['delta_pct']:+.2f}% ± {100.0 * it['cmp_err']:.2f}%"
            else:
                diff_s = f"{it['cmp']:+.4f} ± {it['cmp_err']:.4f}"
            lines.append(
                f"| {r_i} | {it['category']} | {it['quantity']} | {it['sim']:.4g} | {it['real']:.4g} | {diff_s} | {it['sigma']:.1f}σ |"
            )
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text("\n".join(lines) + "\n")
    return items


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    fig_cmds = {
        "galaxy-magnitudes": plot_galaxy_magnitudes,
        "galaxy-colors-photoz": plot_galaxy_colors_photoz,
        "galaxy-morphology": plot_galaxy_morphology,
        "galaxy-snr-weights": plot_galaxy_snr_weights,
        "galaxy-blending": plot_galaxy_blending,
        "response-by-property": plot_response_by_property,
        "stars-psf-field": plot_stars_psf_field,
        "psf-residuals": plot_psf_residuals,
        "image-noise-coverage": plot_image_noise_coverage,
        "image-artifacts": plot_image_artifacts,
    }
    for name in fig_cmds:
        p = sub.add_parser(name)
        p.add_argument("input_json")
        p.add_argument("--out", required=True)

    pm = sub.add_parser("mismatches")
    pm.add_argument("--galaxies", required=True)
    pm.add_argument("--stars", default=None)
    pm.add_argument("--images", default=None)
    pm.add_argument("--out-json", required=True)
    pm.add_argument("--out-md", default=None)

    args = parser.parse_args(argv)
    if args.cmd in fig_cmds:
        data = json.loads(Path(args.input_json).read_text())
        fig_cmds[args.cmd](data, args.out)
    elif args.cmd == "mismatches":
        g = json.loads(Path(args.galaxies).read_text())
        s = json.loads(Path(args.stars).read_text()) if args.stars else None
        im = json.loads(Path(args.images).read_text()) if args.images else None
        rank_mismatches(g, s, im, out_json=args.out_json, out_md=args.out_md)


if __name__ == "__main__":
    main()
