"""Catalogue-paper figure renderers matching the DECADE catalogue diagnostics.

Every renderer reads only a compact precomputed diagnostic product (JSON / NPZ
from :mod:`sp_validation.dashboard.catalogue_diagnostics`) or a SACC file
through :mod:`sp_validation.sacc_io` (verifying any blind stamp on cosmological
vectors) and writes a publication-width PNG via :mod:`sp_validation.dashboard.style`.
"""

import argparse
import json
from pathlib import Path

import healpy as hp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.stats import chi2 as chi2_dist

from sp_validation import sacc_io

from . import sky
from . import style as S
from .catalogue_diagnostics import MEGACAM_NX, MEGACAM_NY, megacam_ccd_rc

# Clean, colour-blind-safe series accents harmonized with dashboard.style
C_CORAL = "#D1533E"
C_TEAL = "#2B7A8C"
C_COBALT = "#3D5BA0"
C_OCHRE = "#C9922B"
C_SAGE = "#3F8278"
C_PLUM = "#7B3FA0"
BIN_COLORS = [C_COBALT, C_SAGE, C_OCHRE, C_CORAL]


def _fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return r"< 10^{-4}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.2f}"


# --------------------------------------------------------------------------- #
# Fig 1: Magnitude distribution across cumulative selection cuts
# --------------------------------------------------------------------------- #
def plot_selection_mag(summary_path, out):
    data = json.loads(Path(summary_path).read_text())
    edges = np.asarray(data["mag_edges"], dtype=np.float64)
    groups = data["groups"]
    colors = ["#E8C547", "#E58E26", "#C84B31", S.INK]
    # Show the 4 cumulative stages (raw, masks, epochs+ngmix, final metacal)
    indices = [0, 2, 3, 4] if len(groups) >= 5 else list(range(len(groups)))

    with S.figure_style():
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for ci, gi in enumerate(indices):
            g = groups[gi]
            hist = np.asarray(g["mag_hist"], dtype=np.float64) / 1e7
            lbl = f"{g['label']} ({g['cumulative_pct']:.1f}%)"
            is_final = gi == indices[-1]
            if is_final:
                ax.stairs(hist, edges, color=S.INK, lw=1.6, zorder=5, label=lbl)
            else:
                ax.stairs(
                    hist,
                    edges,
                    fill=True,
                    color=colors[ci % len(colors)],
                    alpha=0.88,
                    edgecolor="none",
                    zorder=ci + 1,
                    label=lbl,
                )
        ax.set_xlim(16.0, 26.5)
        ax.set_ylim(0, None)
        ax.set_xlabel(
            r"$r$-band magnitude (\texttt{MAG\_AUTO})"
            if False
            else r"$r$-band magnitude"
        )
        ax.set_ylabel(r"Objects per $0.1\,\mathrm{mag}$ [$10^7$]")
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 2: Full-sky footprint & galaxy number density map
# --------------------------------------------------------------------------- #
def _galactic_plane_radec(b_deg, n=720):
    """Equatorial ``(ra_deg, dec_deg)`` curve at Galactic latitude ``b_deg``."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    l_deg = np.linspace(0.0, 360.0, n, endpoint=False)
    c = SkyCoord(l=l_deg * u.deg, b=np.full(n, b_deg) * u.deg, frame="galactic").icrs
    return c.ra.deg, c.dec.deg


def _mollweide_lon(ra_deg, ra_center=180.0):
    """Map RA in degrees to Mollweide longitude in radians (RA increases left)."""
    dlon = ((ra_deg - ra_center + 180.0) % 360.0) - 180.0
    return -np.deg2rad(dlon)


def _draw_mollweide_healpix(
    ax, m, *, cmap, vmin, vmax, ra_center=180.0, nlon=720, nlat=360
):
    """Rasterize a RING HEALPix map cleanly onto a matplotlib Mollweide axis."""
    nside = hp.get_nside(m)
    lon = np.linspace(-np.pi, np.pi, nlon)
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    LON, LAT = np.meshgrid(lon, lat)
    # Invert _mollweide_lon: dlon = -rad2deg(lon) -> ra = (ra_center - rad2deg(lon)) % 360
    ra = (ra_center - np.rad2deg(LON)) % 360.0
    dec = np.rad2deg(LAT)
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    img = m[pix]
    masked = np.ma.masked_invalid(img)
    return ax.pcolormesh(
        LON,
        LAT,
        masked,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )


def plot_footprint_density(sky_maps_path, out):
    d = np.load(sky_maps_path)
    n_dens = d["n_density"].astype(np.float64)
    valid = n_dens[np.isfinite(n_dens)]
    vmax = float(np.percentile(valid, 99)) if len(valid) else 15.0

    with S.figure_style():
        fig = plt.figure(figsize=(7.2, 3.9))
        ax = fig.add_subplot(111, projection="mollweide")
        mesh = _draw_mollweide_healpix(
            ax, n_dens, cmap="magma", vmin=0.0, vmax=max(vmax, 1.0), ra_center=180.0
        )
        # Galactic plane b = 0, +-10 deg
        for b_deg, ls, lw in ((0.0, "-", 1.1), (10.0, "--", 0.75), (-10.0, "--", 0.75)):
            ra_g, dec_g = _galactic_plane_radec(b_deg)
            x = _mollweide_lon(ra_g, ra_center=180.0)
            y = np.deg2rad(dec_g)
            # Break line at +/- pi wrap
            jumps = np.where(np.abs(np.diff(x)) > 1.0)[0] + 1
            for xs, ys in zip(np.split(x, jumps), np.split(y, jumps)):
                ax.plot(xs, ys, color=S.INK, ls=ls, lw=lw, alpha=0.85)

        ra_degs = [-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150]
        ax.set_xticks(np.deg2rad(ra_degs))
        ax.set_xticklabels(
            [rf"${int((180 - deg) % 360)}^\circ$" for deg in ra_degs],
            fontsize=7.5,
        )
        dec_degs = [-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75]
        ax.set_yticks(np.deg2rad(dec_degs))
        ax.set_yticklabels([rf"${d}^\circ$" for d in dec_degs], fontsize=7.5)
        ax.grid(True, color=S.RULE, lw=0.45, ls=":")
        ax.set_xlabel("Right Ascension")
        ax.set_ylabel("Declination")
        cbar = fig.colorbar(mesh, ax=ax, pad=0.03, fraction=0.035, aspect=24)
        cbar.set_label(r"Galaxies / $\mathrm{arcmin}^2$")
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 3: Limiting magnitude distributions across the footprint
# --------------------------------------------------------------------------- #
def plot_maglim(sky_maps_path, out):
    d = np.load(sky_maps_path)
    bands = [str(b) for b in d["maglim_bands"]]
    edges = d["maglim_edges"]
    hists = d["maglim_hists"]
    medians = d["maglim_medians"]

    band_colors = {
        "u": C_PLUM,
        "g": C_COBALT,
        "r": C_TEAL,
        "i": C_SAGE,
        "z": C_CORAL,
        "z2": C_OCHRE,
    }
    band_labels = {
        "u": r"$u$",
        "g": r"$g$",
        "r": r"$r$ (lensing)",
        "i": r"$i$",
        "z": r"$z$ (HSC)",
        "z2": r"$z_2$ (PS)",
    }

    with S.figure_style():
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        for bi, b in enumerate(bands):
            h = hists[bi]
            if not np.any(h > 0):
                continue
            c = band_colors.get(b, S.INK)
            lw = 1.8 if b == "r" else 1.2
            med = float(medians[bi])
            ax.stairs(
                h,
                edges,
                color=c,
                lw=lw,
                label=f"{band_labels.get(b, b)} (med {med:.2f})",
            )
            if np.isfinite(med):
                ax.axvline(med, color=c, ls=":", lw=1.0, alpha=0.8)
        ax.set_xlim(21.0, 25.6)
        ax.set_ylim(0, None)
        ax.set_xlabel(r"$10\sigma$ GAaP limiting magnitude")
        ax.set_ylabel(r"Area-weighted $P(m_{\rm lim})$")
        ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.0)
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 4: 2D (T/T_PSF, SNR) weight grid (counts, <R>, sigma_e, weights)
# --------------------------------------------------------------------------- #
def plot_weight_grid(weight_grid_path, out):
    d = np.load(weight_grid_path)
    snr_edges = d["snr_edges"]
    size_edges = d["size_edges"]
    count = np.where(d["count"] > 0, d["count"].astype(np.float64), np.nan)
    mean_r = d["mean_r"]
    sigma_e = d["sigma_e"]
    weight = d["weight"]

    panels = [
        (count, "Number of galaxies", True, "magma"),
        (mean_r, r"Shear response $\langle R \rangle$", False, "magma"),
        (sigma_e, r"Shape noise $\sqrt{\sigma_e^2}$", False, "magma"),
        (weight, "Shear weight $w$", False, "magma"),
    ]

    with S.figure_style():
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
        for ax, (vals, title, is_log, cmap) in zip(axes.flat, panels):
            norm = LogNorm() if is_log else None
            # x = T/T_PSF (size_edges), y = SNR (snr_edges), matching DECADE Fig 4
            mesh = ax.pcolormesh(size_edges, snr_edges, vals, cmap=cmap, norm=norm)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([0.8, 1.0, 2.0, 3.0, 5.0, 8.0])
            ax.set_xticklabels(["0.8", "1", "2", "3", "5", "8"])
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_title(title, fontsize=9.5, pad=4)
            cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.048)
            cbar.ax.tick_params(labelsize=7.5)
        for ax in axes[1, :]:
            ax.set_xlabel(r"$T / T_{\rm PSF}$")
        for ax in axes[:, 0]:
            ax.set_ylabel("SNR")
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 5: Mean PSF residuals in the MegaCam focal plane
# --------------------------------------------------------------------------- #
def plot_psf_focalplane(focalplane_path, out):
    d = np.load(focalplane_path)
    de1 = d["de1"] * 1e3  # 10^-3
    de2 = d["de2"] * 1e3  # 10^-3
    dtf = d["dt_frac"] * 1e2  # 10^-2

    panels = [
        (de1, r"$e_{1,\star} - e_{1,\mathrm{psf}}\ [10^{-3}]$", -5.0, 5.0),
        (de2, r"$e_{2,\star} - e_{2,\mathrm{psf}}\ [10^{-3}]$", -5.0, 5.0),
        (dtf, r"$1 - T_{\mathrm{psf}} / T_\star\ [10^{-2}]$", -2.5, 2.5),
    ]

    with S.figure_style():
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
        gap_x = 0.06
        gap_y = 0.12
        ccd_w = 1.0
        ccd_h = MEGACAM_NY / MEGACAM_NX  # ~2.25

        for ax, (arr, label, vmin, vmax) in zip(axes, panels):
            cmap = plt.get_cmap("magma")
            norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
            for ccd in range(40):
                row, col = megacam_ccd_rc(ccd)
                x0 = col * (ccd_w + gap_x)
                y0 = (3 - row) * (ccd_h + gap_y)
                # arr[ccd] has shape (ny_bins, nx_bins), y increasing North (up)
                ax.imshow(
                    arr[ccd],
                    origin="lower",
                    extent=(x0, x0 + ccd_w, y0, y0 + ccd_h),
                    cmap=cmap,
                    norm=norm,
                    interpolation="nearest",
                    aspect="equal",
                )
            ax.set_xlim(-0.2, 11 * (ccd_w + gap_x) + 0.1)
            ax.set_ylim(-0.3, 4 * (ccd_h + gap_y) + 0.2)
            ax.set_aspect("equal")
            ax.set_axis_off()
            sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            cbar = fig.colorbar(
                sm, ax=ax, location="top", pad=0.03, fraction=0.055, aspect=20
            )
            cbar.set_label(label, fontsize=8.5, labelpad=4)
            cbar.ax.tick_params(labelsize=7.5)
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 6: Brighter-fatter effect vs star magnitude
# --------------------------------------------------------------------------- #
def plot_brighter_fatter(bf_path, out):
    d = json.loads(Path(bf_path).read_text())
    cnt = np.asarray(d["counts"], dtype=np.int64)
    ok = cnt >= 500
    mag = np.asarray(d["mag_mean"], dtype=np.float64)[ok]
    dt = np.asarray(d["dT_arcsec2"], dtype=np.float64)[ok] * 1e3
    dt_e = np.asarray(d["dT_arcsec2_err"], dtype=np.float64)[ok] * 1e3
    dtf = np.asarray(d["dT_frac"], dtype=np.float64)[ok] * 1e3
    dtf_e = np.asarray(d["dT_frac_err"], dtype=np.float64)[ok] * 1e3
    de1 = np.asarray(d["de1"], dtype=np.float64)[ok] * 1e4
    de1_e = np.asarray(d["de1_err"], dtype=np.float64)[ok] * 1e4
    de2 = np.asarray(d["de2"], dtype=np.float64)[ok] * 1e4
    de2_e = np.asarray(d["de2_err"], dtype=np.float64)[ok] * 1e4

    with S.figure_style():
        fig, axes = plt.subplots(3, 1, figsize=(5.2, 6.2), sharex=True)
        axes[0].errorbar(
            mag, dt, yerr=dt_e, fmt="o", ms=3.2, color=C_CORAL, elinewidth=0.9
        )
        axes[0].set_ylabel(
            r"$T_\star - T_{\mathrm{psf}}\ [10^{-3}\,\mathrm{arcsec}^2]$"
        )

        axes[1].errorbar(
            mag, dtf, yerr=dtf_e, fmt="o", ms=3.2, color=C_CORAL, elinewidth=0.9
        )
        axes[1].set_ylabel(r"$1 - T_{\mathrm{psf}} / T_\star\ [10^{-3}]$")

        axes[2].errorbar(
            mag - 0.02,
            de1,
            yerr=de1_e,
            fmt="o",
            ms=3.2,
            color=C_CORAL,
            elinewidth=0.9,
            label=r"$e_1$",
        )
        axes[2].errorbar(
            mag + 0.02,
            de2,
            yerr=de2_e,
            fmt="o",
            ms=3.2,
            color=C_TEAL,
            elinewidth=0.9,
            label=r"$e_2$",
        )
        axes[2].set_ylabel(r"$e_\star^{1,2} - e_{\mathrm{psf}}^{1,2}\ [10^{-4}]$")
        axes[2].set_xlabel(r"$r$-band magnitude of star")
        axes[2].legend(loc="best", ncol=2, frameon=False)

        for ax in axes:
            S.zero_line(ax)
        return S.save(fig, out, "full", width=5.2)


# --------------------------------------------------------------------------- #
# Fig 7: PSF color dependence vs r - i
# --------------------------------------------------------------------------- #
def plot_psf_color(psf_color_path, out):
    d = json.loads(Path(psf_color_path).read_text())
    cnt = np.asarray(d["counts"], dtype=np.int64)
    ok = cnt >= 500
    ri = np.asarray(d["color_mean"], dtype=np.float64)[ok]
    t_s = np.asarray(d["T_star_arcsec2"], dtype=np.float64)[ok]
    t_e = np.asarray(d["T_star_arcsec2_err"], dtype=np.float64)[ok]
    dtf = np.asarray(d["dT_frac"], dtype=np.float64)[ok] * 1e3
    dtf_e = np.asarray(d["dT_frac_err"], dtype=np.float64)[ok] * 1e3
    de1 = np.asarray(d["de1"], dtype=np.float64)[ok] * 1e4
    de1_e = np.asarray(d["de1_err"], dtype=np.float64)[ok] * 1e4
    de2 = np.asarray(d["de2"], dtype=np.float64)[ok] * 1e4
    de2_e = np.asarray(d["de2_err"], dtype=np.float64)[ok] * 1e4

    q025 = float(d["galaxy_ri_p025"])
    med = float(d["galaxy_ri_median"])
    q975 = float(d["galaxy_ri_p975"])

    with S.figure_style():
        fig, axes = plt.subplots(3, 1, figsize=(5.2, 6.2), sharex=True)
        for ax in axes:
            ax.axvspan(q025, q975, color=S.INK, alpha=0.08, lw=0, zorder=0)
            ax.axvline(med, color=S.INK_MUTED, ls=":", lw=1.0, zorder=1)

        axes[0].errorbar(
            ri, t_s, yerr=t_e, fmt="o", ms=3.2, color=C_CORAL, elinewidth=0.9
        )
        axes[0].set_ylabel(r"$T_\star\ [\mathrm{arcsec}^2]$")

        axes[1].errorbar(
            ri, dtf, yerr=dtf_e, fmt="o", ms=3.2, color=C_CORAL, elinewidth=0.9
        )
        axes[1].set_ylabel(r"$1 - T_{\mathrm{psf}} / T_\star\ [10^{-3}]$")
        S.zero_line(axes[1])

        axes[2].errorbar(
            ri - 0.01,
            de1,
            yerr=de1_e,
            fmt="o",
            ms=3.2,
            color=C_CORAL,
            elinewidth=0.9,
            label=r"$e_1$",
        )
        axes[2].errorbar(
            ri + 0.01,
            de2,
            yerr=de2_e,
            fmt="o",
            ms=3.2,
            color=C_TEAL,
            elinewidth=0.9,
            label=r"$e_2$",
        )
        axes[2].set_ylabel(r"$e_\star^{1,2} - e_{\mathrm{psf}}^{1,2}\ [10^{-4}]$")
        axes[2].set_xlabel(r"$r - i$")
        axes[2].legend(loc="best", ncol=2, frameon=False)
        S.zero_line(axes[2])
        return S.save(fig, out, "full", width=5.2)


# --------------------------------------------------------------------------- #
# Fig 8: Mean calibrated shear vs Metacalibration quantities
# --------------------------------------------------------------------------- #
def _fmt_slope(val, sig):
    if not np.isfinite(val):
        return "n/a"
    if val == 0:
        return f"0 ({sig:.1f}σ)"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}\ ({sig:+.1f}\sigma)"


def plot_shear_vs_mcal(mcal_path, out):
    d = json.loads(Path(mcal_path).read_text())
    qs = d["quantities"]
    order = ["e1_psf", "e2_psf", "r_minus_i", "snr", "T_psf", "size_ratio"]
    order = [k for k in order if k in qs]

    with S.figure_style():
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), sharey=True)
        for ax, key in zip(axes.flat, order):
            q = qs[key]
            x = np.asarray(q["x_mean"], dtype=np.float64)
            g1 = np.asarray(q["gamma1"], dtype=np.float64) * 1e3
            e1 = np.asarray(q["gamma1_err"], dtype=np.float64) * 1e3
            g2 = np.asarray(q["gamma2"], dtype=np.float64) * 1e3
            e2 = np.asarray(q["gamma2_err"], dtype=np.float64) * 1e3

            ax.axhspan(-0.2, 0.2, color=S.INK, alpha=0.08, lw=0, zorder=0)
            S.zero_line(ax)

            dx = (
                np.geomspace(np.nanmin(x), np.nanmax(x), 80)
                if q["log_x"]
                else np.linspace(np.nanmin(x), np.nanmax(x), 80)
            )
            y1_fit = (q["alpha1"] * dx + q["beta1"]) * 1e3
            y2_fit = (q["alpha2"] * dx + q["beta2"]) * 1e3

            ax.errorbar(
                x,
                g1,
                yerr=e1,
                fmt="o",
                ms=2.6,
                color=C_CORAL,
                elinewidth=0.75,
                zorder=3,
            )
            ax.errorbar(
                x, g2, yerr=e2, fmt="o", ms=2.6, color=C_TEAL, elinewidth=0.75, zorder=3
            )
            ax.plot(
                dx,
                y1_fit,
                ls="--",
                lw=0.9,
                color=C_CORAL,
                label=rf"$\alpha^1 = {_fmt_slope(q['alpha1'], q['alpha1_sigma'])}$",
            )
            ax.plot(
                dx,
                y2_fit,
                ls="--",
                lw=0.9,
                color=C_TEAL,
                label=rf"$\alpha^2 = {_fmt_slope(q['alpha2'], q['alpha2_sigma'])}$",
            )

            if q["log_x"]:
                ax.set_xscale("log")
                if key == "size_ratio":
                    ax.set_xticks([0.8, 1.0, 2.0, 3.0, 5.0, 8.0])
                    ax.set_xticklabels(["0.8", "1", "2", "3", "5", "8"])
                    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_xlabel(q["label"])
            ax.legend(loc="upper center", frameon=False, fontsize=6.4, handlelength=1.4)

        axes[0, 0].set_ylabel(r"$\langle \gamma^{1,2} \rangle\ [10^{-3}]$")
        axes[1, 0].set_ylabel(r"$\langle \gamma^{1,2} \rangle\ [10^{-3}]$")
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Figs 9 & 10: Leakage-scaled Rowe statistics & Tau statistics with model fit
# --------------------------------------------------------------------------- #
def fit_tau_lsq(s):
    """Linear least-squares fit of ``(alpha, beta, eta)`` per tomographic bin
    from the ``rho_tau_part`` SACC object using its stored ``tau`` covariance."""
    cov = s.covariance.dense
    nbin = sum(name.startswith("source_") for name in s.tracers)
    rhos = {}
    rho_err = {}
    for k in range(6):
        idx = s.indices(sacc_io.RHO_PLUS.format(k=k), (sacc_io.PSF_TRACER,) * 2)
        rhos[k] = s.mean[idx]
        rho_err[k] = np.sqrt(np.diag(cov)[idx])
    idx_rho0 = s.indices(sacc_io.RHO_PLUS.format(k=0), (sacc_io.PSF_TRACER,) * 2)
    theta = np.array([s.data[i].tags["theta"] for i in idx_rho0], dtype=float)

    M = np.vstack(
        [
            np.column_stack([rhos[0], rhos[2], rhos[5]]),
            np.column_stack([rhos[2], rhos[1], rhos[4]]),
            np.column_stack([rhos[5], rhos[4], rhos[3]]),
        ]
    )

    fits = []
    for b in range(nbin):
        tr = (sacc_io.source_name(b), sacc_io.PSF_TRACER)
        idx0 = s.indices(sacc_io.TAU_PLUS.format(k=0), tr)
        idx2 = s.indices(sacc_io.TAU_PLUS.format(k=2), tr)
        idx5 = s.indices(sacc_io.TAU_PLUS.format(k=5), tr)
        idx = np.concatenate([idx0, idx2, idx5])
        y = s.mean[idx]
        C = cov[np.ix_(idx, idx)]
        CiM = np.linalg.solve(C, M)
        Ciy = np.linalg.solve(C, y)
        p_cov = np.linalg.inv(M.T @ CiM)
        p = p_cov @ (M.T @ Ciy)
        pe = np.sqrt(np.diag(p_cov))
        pred = M @ p
        r = y - pred
        chi2_v = float(r @ np.linalg.solve(C, r))
        dof = len(y) - 3
        pte = float(chi2_dist.sf(chi2_v, dof))
        n = len(theta)
        fits.append(
            {
                "bin": b + 1,
                "alpha": float(p[0]),
                "alpha_err": float(pe[0]),
                "beta": float(p[1]),
                "beta_err": float(pe[1]),
                "eta": float(p[2]),
                "eta_err": float(pe[2]),
                "chi2": chi2_v,
                "dof": int(dof),
                "pte": pte,
                "model": {0: pred[:n], 2: pred[n : 2 * n], 5: pred[2 * n :]},
                "tau": {
                    0: (s.mean[idx0], np.sqrt(np.diag(cov)[idx0])),
                    2: (s.mean[idx2], np.sqrt(np.diag(cov)[idx2])),
                    5: (s.mean[idx5], np.sqrt(np.diag(cov)[idx5])),
                },
            }
        )
    return theta, rhos, rho_err, fits


def plot_rho_scaled(rho_tau_sacc, data_vector_sacc, out):
    """DECADE Fig 9 equivalent: leakage-scaled Rowe statistics against 10% of
    blinded xi_+^{11} and 1/3 sigma(xi_+^{11})."""
    s_rt = sacc_io.load(rho_tau_sacc)
    s_dv = sacc_io.load(data_vector_sacc)
    # Require blind stamp on data vector when blinded
    _ = sacc_io.stamp(s_dv)

    theta, rhos, rho_err, fits = fit_tau_lsq(s_rt)

    # Bin 1 autocorrelation xi_+^{11} (blinded) and its analytic error
    idx11 = s_dv.indices(
        sacc_io.XI_PLUS, (sacc_io.source_name(0), sacc_io.source_name(0))
    )
    th_dv = np.array([s_dv.data[k].tags["theta"] for k in idx11], dtype=float)
    xi11 = np.abs(s_dv.mean[idx11])
    sig11 = np.sqrt(np.diag(s_dv.covariance.dense)[idx11])

    # 68% upper bounds on |alpha|, |beta|, |eta| per bin (DECADE convention)
    terms = [
        (0, r"$|\hat{\rho}_0| = |\alpha^2 \rho_0|$", lambda a, b, e: a * a),
        (1, r"$|\hat{\rho}_1| = |\beta^2 \rho_1|$", lambda a, b, e: b * b),
        (2, r"$|\hat{\rho}_2| = |\alpha\beta \rho_2|$", lambda a, b, e: a * b),
        (3, r"$|\hat{\rho}_3| = |\eta^2 \rho_3|$", lambda a, b, e: e * e),
        (4, r"$|\hat{\rho}_4| = |\beta\eta \rho_4|$", lambda a, b, e: b * e),
        (5, r"$|\hat{\rho}_5| = |\alpha\eta \rho_5|$", lambda a, b, e: a * e),
    ]

    with S.figure_style():
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
        for ax, (k, ylabel, coeff_fn) in zip(axes.flat, terms):
            ax.fill_between(
                th_dv, 1e-11, 0.1 * xi11, color=S.INK, alpha=0.10, lw=0, zorder=0
            )
            ax.plot(th_dv, sig11 / 3.0, color=S.INK_MUTED, ls="--", lw=1.0, zorder=1)
            for bi, fit in enumerate(fits):
                a_hi = abs(fit["alpha"]) + fit["alpha_err"]
                b_hi = abs(fit["beta"]) + fit["beta_err"]
                e_hi = abs(fit["eta"]) + fit["eta_err"]
                c = coeff_fn(a_hi, b_hi, e_hi)
                y = c * np.abs(rhos[k])
                ye = c * rho_err[k]
                shift = 1.0 + (bi - 1.5) * 0.04
                ax.errorbar(
                    theta * shift,
                    y,
                    yerr=ye,
                    fmt="o",
                    ms=2.5,
                    color=BIN_COLORS[bi % len(BIN_COLORS)],
                    elinewidth=0.7,
                    label=f"Bin {bi + 1}" if k == 2 else None,
                    zorder=3 + bi,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-10, 5e-5)
            ax.set_ylabel(ylabel, fontsize=8.5)
        for ax in axes[1, :]:
            ax.set_xlabel(r"$\theta$ [arcmin]")
        # Reference handles in top-left panel; bin handles in top-right panel
        axes[0, 0].legend(
            handles=[
                mpl.patches.Patch(
                    color=S.INK,
                    alpha=0.12,
                    lw=0,
                    label=r"$\frac{1}{10}\,\xi_+^{11}$ (blinded)",
                ),
                Line2D(
                    [],
                    [],
                    color=S.INK_MUTED,
                    ls="--",
                    lw=1.0,
                    label=r"$\frac{1}{3}\,\sigma_{\xi_+^{11}}$",
                ),
            ],
            loc="lower left",
            frameon=False,
            fontsize=7.2,
        )
        axes[0, 2].legend(
            loc="lower left",
            ncol=2,
            frameon=True,
            facecolor=S.RAG,
            edgecolor="none",
            framealpha=0.88,
            fontsize=7.2,
        )
        return S.save(fig, out, "full")


def plot_tau_fit_tomo(rho_tau_sacc, out):
    """DECADE Fig 10 equivalent: tomographic tau_{0,2,5,+} with fitted Rowe-template models."""
    s = sacc_io.load(rho_tau_sacc)
    theta, _, _, fits = fit_tau_lsq(s)
    nbin = len(fits)

    cols = [
        (0, r"$\tau_{0,+}$", False),
        (2, r"$\theta\,\tau_{2,+}$ [arcmin]", True),
        (5, r"$\theta\,\tau_{5,+}$ [arcmin]", True),
    ]

    with S.figure_style():
        fig, axes = plt.subplots(nbin, 3, figsize=(7.2, 1.85 * nbin), sharex=True)
        if nbin == 1:
            axes = axes[None, :]
        for bi, fit in enumerate(fits):
            for ci, (k, title, mult_theta) in enumerate(cols):
                ax = axes[bi, ci]
                y, ye = fit["tau"][k]
                ym = fit["model"][k]
                f = theta if mult_theta else np.ones_like(theta)
                ax.errorbar(
                    theta,
                    f * y,
                    yerr=f * ye,
                    fmt="o",
                    ms=2.8,
                    color=C_CORAL,
                    elinewidth=0.8,
                    zorder=3,
                    label=r"Measured $\tau_{k,+}$" if (bi == 0 and ci == 0) else None,
                )
                ax.plot(
                    theta,
                    f * ym,
                    color=C_COBALT,
                    ls="--",
                    lw=1.1,
                    zorder=4,
                    label=r"Fitted $(\alpha,\beta,\eta)$ model"
                    if (bi == 0 and ci == 0)
                    else None,
                )
                S.zero_line(ax)
                ax.set_xscale("log")
                ax.set_xticks([1, 10, 100])
                ax.set_xticklabels(["1", "10", "100"])
                if bi == 0:
                    ax.set_title(title, fontsize=9.5, pad=16)
                if bi == nbin - 1:
                    ax.set_xlabel(r"$\theta$ [arcmin]")
            # Compact bin label on left and fit parameters cleanly above right frame
            axes[bi, 0].set_ylabel(f"Bin {bi + 1}")
            pte_color = S.CINNABAR if fit["pte"] < S.PTE_THRESHOLD else S.INK_MUTED
            fit_label = (
                rf"$\alpha={fit['alpha']:.3f},\ \beta={fit['beta']:.2f},"
                rf"\ \eta={fit['eta']:.1f},\ p={_fmt_p(fit['pte'])}$"
            )
            if bi == 0:
                axes[0, 2].text(
                    1.0,
                    1.03,
                    fit_label,
                    transform=axes[0, 2].transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    color=pte_color,
                )
            else:
                axes[bi, 2].set_title(
                    fit_label,
                    loc="right",
                    fontsize=7.2,
                    color=pte_color,
                    pad=3,
                )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=C_CORAL,
                    marker="o",
                    ms=3.2,
                    ls="none",
                    label=r"Measured $\tau_{k,+}$",
                ),
                Line2D(
                    [],
                    [],
                    color=C_COBALT,
                    ls="--",
                    lw=1.1,
                    label=r"Fitted $(\alpha,\beta,\eta)$ model",
                ),
            ],
            loc="outside upper center",
            ncol=2,
            frameon=False,
        )
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Fig 11: Tangential shear around stars and exposure centers
# --------------------------------------------------------------------------- #
def plot_tangential_shear(gammat_path, out):
    d = json.loads(Path(gammat_path).read_text())
    split = float(d["star_mag_split"])
    bs = d["bright_stars"]
    fs = d["faint_stars"]
    fc = d["field_centers"]

    with S.figure_style():
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.0), sharex=True)

        th_b = np.asarray(bs["theta"])
        th_f = np.asarray(fs["theta"])
        axes[0].errorbar(
            th_b * 0.97,
            np.asarray(bs["gamma_t"]) * 1e5,
            yerr=np.asarray(bs["gamma_t_err"]) * 1e5,
            fmt="o",
            ms=3.2,
            color=C_CORAL,
            elinewidth=0.9,
            label=rf"$r < {split:.1f}$ ($p = {_fmt_p(bs['pte_t'])}$)",
        )
        axes[0].errorbar(
            th_f * 1.03,
            np.asarray(fs["gamma_t"]) * 1e5,
            yerr=np.asarray(fs["gamma_t_err"]) * 1e5,
            fmt="o",
            ms=3.2,
            color=C_TEAL,
            elinewidth=0.9,
            label=rf"$r > {split:.1f}$ ($p = {_fmt_p(fs['pte_t'])}$)",
        )
        axes[0].set_ylabel(r"$\gamma_t\ [10^{-5}]$")
        axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
        S.zero_line(axes[0])

        th_c = np.asarray(fc["theta"])
        axes[1].errorbar(
            th_c,
            np.asarray(fc["gamma_t"]) * 1e4,
            yerr=np.asarray(fc["gamma_t_err"]) * 1e4,
            fmt="o",
            ms=3.2,
            color=C_SAGE,
            elinewidth=0.9,
            label=rf"Exposure centers ($p = {_fmt_p(fc['pte_t'])}$)",
        )
        axes[1].set_ylabel(r"$\gamma_t\ [10^{-4}]$")
        axes[1].set_xlabel(r"$\theta$ [arcmin]")
        axes[1].set_xscale("log")
        axes[1].legend(loc="lower right", frameon=False, fontsize=8.5)
        S.zero_line(axes[1])
        return S.save(fig, out, "full", width=6.2)


# --------------------------------------------------------------------------- #
# Fig 12: Survey observing condition maps (depth, seeing, exposure count)
# --------------------------------------------------------------------------- #
def plot_survey_property_maps(sky_maps_path, out):
    d = np.load(sky_maps_path)
    nside = int(d["nside"])
    f_sky = d["f_sky"].astype(np.float64)
    bands = [str(b) for b in d["maglim_bands"]]
    r_idx = bands.index("r")
    maglim_r = d["maglim"][r_idx].astype(np.float64)
    fwhm = d["fwhm"].astype(np.float64)
    n_epoch = d["n_epoch"].astype(np.float64)

    occ = np.flatnonzero(f_sky > 0.05)
    parts = sky.make_parts(occ, nside, nest=False)
    part = parts[0]  # main UNIONS footprint patch
    res = max(part.width / 600.0, 0.08)

    def _range(arr, lo=2, hi=98):
        v = arr[occ]
        v = v[np.isfinite(v)]
        return (
            (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
            if len(v)
            else (0.0, 1.0)
        )

    panels = [
        (maglim_r, r"$r$ mag. limit ($10\sigma$)", *_range(maglim_r)),
        (fwhm, r"Seeing FWHM [arcsec]", *_range(fwhm)),
        (n_epoch, r"Mean $N_{\mathrm{epoch}}$", *_range(n_epoch)),
    ]

    aspect = part.height / max(part.width, 1e-3)
    panel_h = max(2.0, min(3.4, 5.8 * aspect))

    with S.figure_style():
        fig, axes = plt.subplots(3, 1, figsize=(6.6, 3.0 * panel_h + 0.5))
        for i, (ax, (arr, label, vmin, vmax)) in enumerate(zip(axes, panels)):
            img = sky.raster(part, occ, arr[occ], nside, res, nest=False)
            sky.graticule(ax, part, label=(i == 2))
            mesh = ax.imshow(
                img,
                origin="lower",
                extent=(*part.xlim, *part.ylim),
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                aspect="equal",
                zorder=2,
            )
            ax.set_xlim(part.xlim)
            ax.set_ylim(part.ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.032, aspect=18)
            cbar.set_label(label, fontsize=8.5)
            cbar.ax.tick_params(labelsize=7.5)
        return S.save(fig, out, "full", width=6.6)


# --------------------------------------------------------------------------- #
# Fig 13: Significance of mean shear regression vs survey observing conditions
# --------------------------------------------------------------------------- #
def plot_shear_vs_sys(sys_path, out):
    d = json.loads(Path(sys_path).read_text())
    entries = d["observing_conditions"]
    labels = [e["label"] for e in entries]
    s1 = np.array([e["alpha1_sigma"] for e in entries], dtype=np.float64)
    s2 = np.array([e["alpha2_sigma"] for e in entries], dtype=np.float64)
    x = np.arange(len(entries))

    with S.figure_style():
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, sharey=True)
        ymax = max(5.0, float(np.nanmax(np.abs(np.concatenate([s1, s2])))) + 0.8)
        for ax, vals, ylab, color in (
            (axes[0], s1, r"$\alpha / \sigma_\alpha\ (\gamma_1)$", C_CORAL),
            (axes[1], s2, r"$\alpha / \sigma_\alpha\ (\gamma_2)$", C_TEAL),
        ):
            ax.axhspan(-3.0, 3.0, color=S.INK, alpha=0.06, lw=0, zorder=0)
            ax.axhspan(-2.0, 2.0, color=S.INK, alpha=0.10, lw=0, zorder=1)
            S.zero_line(ax)
            ax.scatter(x, vals, s=26, color=color, zorder=4)
            ax.set_ylabel(ylab)
            ax.set_ylim(-ymax, ymax)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="figure", required=True)

    for name in (
        "selection-mag",
        "footprint-density",
        "maglim",
        "weight-grid",
        "psf-focalplane",
        "brighter-fatter",
        "psf-color",
        "shear-vs-mcal",
        "tau-fit-tomo",
        "tangential-shear",
        "survey-property-maps",
        "shear-vs-sys",
    ):
        s = sub.add_parser(name)
        s.add_argument("input", help="diagnostic data product or SACC file")
        s.add_argument("--out", required=True)

    s = sub.add_parser("rho-scaled")
    s.add_argument("rho_tau", help="rho_tau_part SACC file")
    s.add_argument(
        "--data-vector", required=True, help="blinded data_vector_tomo SACC file"
    )
    s.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.figure == "selection-mag":
        plot_selection_mag(args.input, args.out)
    elif args.figure == "footprint-density":
        plot_footprint_density(args.input, args.out)
    elif args.figure == "maglim":
        plot_maglim(args.input, args.out)
    elif args.figure == "weight-grid":
        plot_weight_grid(args.input, args.out)
    elif args.figure == "psf-focalplane":
        plot_psf_focalplane(args.input, args.out)
    elif args.figure == "brighter-fatter":
        plot_brighter_fatter(args.input, args.out)
    elif args.figure == "psf-color":
        plot_psf_color(args.input, args.out)
    elif args.figure == "shear-vs-mcal":
        plot_shear_vs_mcal(args.input, args.out)
    elif args.figure == "rho-scaled":
        plot_rho_scaled(args.rho_tau, args.data_vector, args.out)
    elif args.figure == "tau-fit-tomo":
        plot_tau_fit_tomo(args.input, args.out)
    elif args.figure == "tangential-shear":
        plot_tangential_shear(args.input, args.out)
    elif args.figure == "survey-property-maps":
        plot_survey_property_maps(args.input, args.out)
    elif args.figure == "shear-vs-sys":
        plot_shear_vs_sys(args.input, args.out)


if __name__ == "__main__":
    main()
