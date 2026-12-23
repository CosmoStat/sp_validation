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
        return r"p = \mathrm{n/a}"
    if p < 1e-4:
        return r"p < 10^{-4}"
    if p < 0.01:
        return f"p = {p:.4f}"
    return f"p = {p:.2f}"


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
            if plt.rcParams["text.usetex"]:
                lbl = lbl.replace("&", r"\&").replace("%", r"\%")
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
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=3,
            frameon=False,
            fontsize=8.0,
        )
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
def plot_shear_vs_mcal(mcal_path, mocks_path, out):
    """Mean shear in bins of each galaxy and PSF property, with the +-1 sigma
    scatter of the mocks; significances are read against the mocks."""
    data = json.loads(Path(mcal_path).read_text())["quantities"]
    mocks = json.loads(Path(mocks_path).read_text())["quantities"]
    order = ["e1_psf", "e2_psf", "r_minus_i", "snr", "T_psf", "size_ratio"]
    with S.figure_style():
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharey=True)
        for ax, key in zip(axes.flat, order, strict=True):
            q = data[key]
            x = np.asarray(q["x_mean"])
            S.zero_line(ax)
            for c, color, y_text in ((1, C_CORAL, 1.13), (2, C_TEAL, 1.03)):
                mock = mocks[key][f"gamma{c}"]["full"]
                band = np.asarray(mock["band"]) * 1e3
                ax.fill_between(x, -band, band, color=color, alpha=0.14, lw=0)
                ax.errorbar(
                    x,
                    np.asarray(q[f"gamma{c}"]) * 1e3,
                    yerr=np.asarray(q[f"gamma{c}_err"]) * 1e3,
                    fmt="o",
                    ms=2.6,
                    color=color,
                    elinewidth=0.75,
                    zorder=3,
                )
                ax.plot(
                    x,
                    (q[f"alpha{c}"] * x + q[f"beta{c}"]) * 1e3,
                    ls="--",
                    lw=0.9,
                    color=color,
                )
                ax.text(
                    0.0,
                    y_text,
                    rf"$\gamma_{c}$: slope ${mock['mock_sigma']:+.1f}\sigma$, "
                    rf"shape ${_fmt_p(mock['chi2_pte'])}$",
                    transform=ax.transAxes,
                    color=color,
                    fontsize=8,
                )
            if q["log_x"]:
                ax.set_xscale("log")
                if key == "size_ratio":
                    ticks = [1, 2, 3, 5]
                    ax.set_xticks(ticks, [str(t) for t in ticks])
                    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_xlabel(q["label"])
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$\langle \gamma_{1,2} \rangle\ [10^{-3}]$")
        fig.legend(
            handles=[
                mpl.patches.Patch(color=S.INK, alpha=0.14, lw=0),
                Line2D([], [], color=S.INK, marker="o", ms=2.6, ls="none"),
            ],
            labels=[
                r"$\pm1\sigma$ of the mocks (shear and shape noise)",
                "catalogue, jackknife errors",
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
        return S.save(fig, out, "full")


# --------------------------------------------------------------------------- #
# Figs 9 & 10: the PSF systematic per bin, and the tau fit behind it
# --------------------------------------------------------------------------- #
# The star fields of the leakage fit, in the order of its parameters.
LEAKAGE_SYMBOLS = (r"\alpha", r"\beta", r"\eta")
XI_SYS_TERMS = (
    ((0, 0), r"$\alpha^2\rho_0$", C_CORAL),
    ((1, 1), r"$\beta^2\rho_1$", C_COBALT),
    ((0, 1), r"$2\alpha\beta\rho_2$", C_OCHRE),
    ((2, 2), r"$\eta^2\rho_3$", C_PLUM),
    ((1, 2), r"$2\beta\eta\rho_4$", C_SAGE),
    ((0, 2), r"$2\alpha\eta\rho_5$", C_TEAL),
)


def _leakage_bins(fit_path, inputs_path):
    """``[(fit record, fit inputs)]`` of each tomographic bin, from the JSON
    and the npz of ``sp_validation.leakage_fit``."""
    fits = json.loads(Path(fit_path).read_text())["samples"]
    names = sorted(name for name in fits if name.startswith("bin"))
    with np.load(inputs_path) as d:
        return [
            (
                fits[name],
                {
                    key: d[f"{name}__{key}"]
                    for key in ("tau", "design", "v0", "w", "m_cen")
                },
            )
            for name in names
        ]


def _alpha_eta_correlation(fit):
    cov = np.asarray(fit["cov"])
    return cov[0, 2] / np.sqrt(cov[0, 0] * cov[2, 2])


def plot_xi_sys_tomo(fit_path, inputs_path, data_vector_sacc, out):
    """DECADE Fig 9 equivalent: the summed PSF systematic of each bin (top) and
    its six terms with their fitted signs (bottom), against the blinded
    xi_+^{11} and its error."""
    bins = _leakage_bins(fit_path, inputs_path)
    dv = sacc_io.load(data_vector_sacc)
    _ = sacc_io.stamp(dv)  # refuses a data vector without its blind's record
    autos = [
        dv.indices(sacc_io.XI_PLUS, (sacc_io.source_name(b),) * 2)
        for b in range(len(bins))
    ]
    theta11 = np.array([dv.data[k].tags["theta"] for k in autos[0]], dtype=float)
    xi11 = dv.mean[autos[0]]
    sigma11 = np.sqrt(np.diag(dv.covariance.dense)[autos[0]])

    def signed(ax, x, y, color, lw):
        """|y|, dashed where y is negative."""
        for keep, ls in ((y > 0, "-"), (y < 0, "--")):
            ax.plot(x, np.where(keep, np.abs(y), np.nan), color=color, lw=lw, ls=ls)

    with S.figure_style():
        fig, axes = plt.subplots(
            2, len(bins), figsize=(7.4, 4.6), sharex=True, sharey=True, squeeze=False
        )
        for b, (fit, inputs) in enumerate(bins):
            theta = np.asarray(fit["theta"])
            total = np.asarray(fit["xi_sys_plus"])
            error = np.asarray(fit["sigma_xi_sys_plus"])
            for ax in axes[:, b]:
                ax.fill_between(
                    theta11, 1e-12, 0.1 * xi11, color=S.INK, alpha=0.10, lw=0
                )
                ax.plot(theta11, sigma11 / 3, color=S.INK_MUTED, ls=":", lw=1.2)
            axes[0, b].errorbar(
                theta,
                np.abs(total),
                yerr=error,
                fmt="none",
                ecolor=BIN_COLORS[b],
                elinewidth=1.0,
            )
            for keep, face in ((total > 0, BIN_COLORS[b]), (total < 0, S.RAG)):
                axes[0, b].plot(
                    theta[keep],
                    np.abs(total[keep]),
                    "o",
                    ms=3.2,
                    color=BIN_COLORS[b],
                    mfc=face,
                )
            if b:
                own = 0.1 * dv.mean[autos[b]]
                axes[0, b].plot(
                    theta11, np.where(own > 0, own, np.nan), color=S.INK_MUTED, lw=0.9
                )
            axes[0, b].set_title(f"bin {b + 1}", fontsize=9.5)
            axes[0, b].text(
                0.96,
                0.96,
                rf"$\alpha = {fit['alpha']:.3f} \pm {fit['sigma_alpha']:.3f}$"
                "\n"
                rf"$r_{{\alpha\eta}} = {_alpha_eta_correlation(fit):.2f}$",
                transform=axes[0, b].transAxes,
                ha="right",
                va="top",
                fontsize=7.4,
            )
            par = [fit["alpha"], fit["beta"], fit["eta"]]
            for (i, j), _, color in XI_SYS_TERMS:
                term = (1 if i == j else 2) * par[i] * par[j] * inputs["m_cen"][i, j]
                signed(axes[1, b], theta, term, color, 1.1)
            axes[1, b].set_xlabel(r"$\theta$ [arcmin]")
        ax = axes[0, 0]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 3e-5)
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        axes[0, 0].set_ylabel(r"summed $|\xi_+^{\rm sys}|$")
        axes[1, 0].set_ylabel("its six terms")
        handles = [
            mpl.patches.Patch(
                color=S.INK, alpha=0.12, lw=0, label=r"$\xi_+^{11}/10$ (blinded)"
            ),
            Line2D(
                [],
                [],
                color=S.INK_MUTED,
                ls=":",
                lw=1.2,
                label=r"$\sigma(\xi_+^{11})/3$",
            ),
            Line2D(
                [],
                [],
                color=S.INK_MUTED,
                lw=0.9,
                label=r"the bin's own $\xi_+/10$ (blinded)",
            ),
            *(Line2D([], [], color=c, lw=1.2, label=t) for _, t, c in XI_SYS_TERMS),
            Line2D([], [], color=S.INK, lw=1.1, ls="--", label="negative"),
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=5,
            frameon=False,
            fontsize=8,
        )
        return S.save(fig, out, "full")


def plot_tau_fit_tomo(fit_path, inputs_path, out):
    """DECADE Fig 10 equivalent: tau_{0,2,5,+} of each bin and the leakage fit.

    The errors are those of the fit's residuals, which carry the noise of the
    star-star templates as well as that of tau."""
    bins = _leakage_bins(fit_path, inputs_path)
    labels = (
        r"$\tau_{0,+}$",
        r"$\theta\,\tau_{2,+}$ [arcmin]",
        r"$\theta\,\tau_{5,+}$ [arcmin]",
    )
    with S.figure_style():
        fig, axes = plt.subplots(
            len(bins), 3, figsize=(7.2, 1.85 * len(bins)), sharex=True, squeeze=False
        )
        for b, (fit, d) in enumerate(bins):
            theta = np.asarray(fit["theta"])
            par = np.array([fit[name] for name in fit["params"]])
            k = len(d["w"])
            cov = d["v0"] + np.einsum("i,j,ijab->ab", par[:k], par[:k], d["w"])
            rows = (3, len(theta))
            tau, model = d["tau"].reshape(rows), (d["design"] @ par).reshape(rows)
            error = np.sqrt(np.diag(cov)).reshape(rows)
            for c, ax in enumerate(axes[b]):
                f = theta if c else 1.0
                ax.errorbar(
                    theta,
                    f * tau[c],
                    yerr=f * error[c],
                    fmt="o",
                    ms=2.8,
                    color=C_CORAL,
                    elinewidth=0.8,
                )
                ax.plot(theta, f * model[c], color=C_COBALT, lw=1.2, zorder=4)
                S.zero_line(ax)
                ax.set_xscale("log")
                ax.set_xticks([1, 10, 100], ["1", "10", "100"])
                ax.set_ylabel(labels[c] if c else f"bin {b + 1}    {labels[0]}")
            values = ",\\ ".join(
                rf"{symbol}={fit[name]:.{p}f}\pm{fit[f'sigma_{name}']:.{p}f}"
                for symbol, name, p in zip(
                    LEAKAGE_SYMBOLS, ("alpha", "beta", "eta"), (3, 2, 1), strict=True
                )
            )
            axes[b, 2].set_title(
                rf"${values},\ r_{{\alpha\eta}}={_alpha_eta_correlation(fit):.2f},"
                rf"\ {_fmt_p(fit['pte'])}$",
                loc="right",
                fontsize=7.4,
                pad=3,
                color=S.CINNABAR if fit["pte"] < S.PTE_THRESHOLD else S.INK_MUTED,
            )
        for ax in axes[-1]:
            ax.set_xlabel(r"$\theta$ [arcmin]")
        fig.legend(
            handles=[
                Line2D([], [], color=C_CORAL, marker="o", ms=3.2, ls="none"),
                Line2D([], [], color=C_COBALT, lw=1.2),
            ],
            labels=[
                r"measured $\tau_{k,+}$",
                r"fit in $\alpha, \beta, \eta, c_1, c_2$",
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
            label=rf"$r < {split:.1f}$ (${_fmt_p(bs['pte_t'])}$)",
        )
        axes[0].errorbar(
            th_f * 1.03,
            np.asarray(fs["gamma_t"]) * 1e5,
            yerr=np.asarray(fs["gamma_t_err"]) * 1e5,
            fmt="o",
            ms=3.2,
            color=C_TEAL,
            elinewidth=0.9,
            label=rf"$r > {split:.1f}$ (${_fmt_p(fs['pte_t'])}$)",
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
            label=rf"Exposure centers (${_fmt_p(fc['pte_t'])}$)",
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
    """Slopes of the mean shear against each survey map, in units of the same
    slope's scatter in the mocks, for the full sample and each bin."""
    d = json.loads(Path(sys_path).read_text())
    entries = d["observing_conditions"]
    x = np.arange(len(entries))
    samples = [("full", "full sample", S.INK, "D", 4.6)] + [
        (f"bin{b + 1}", f"bin {b + 1}", BIN_COLORS[b], "o", 3.6) for b in range(4)
    ]
    with S.figure_style():
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.9), sharex=True, sharey=True)
        largest = 3.0
        for c, ax in enumerate(axes, start=1):
            for level, alpha in ((2, 0.07), (1, 0.10)):
                ax.axhspan(-level, level, color=S.INK, alpha=alpha, lw=0, zorder=0)
            S.zero_line(ax)
            for i, (name, label, color, marker, size) in enumerate(samples):
                rows = [e["samples"][name][f"gamma{c}"] for e in entries]
                at = x + 0.15 * (i - 2)
                value = np.array([row["mock_sigma"] for row in rows])
                largest = max(largest, np.abs(value).max())
                ax.plot(at, value, marker, ms=size, color=color, label=label)
                if name == "full":
                    jackknife = np.array([row["jackknife_sigma"] for row in rows])
                    largest = max(largest, np.abs(jackknife).max())
                    ax.plot(
                        at,
                        jackknife,
                        marker,
                        ms=size,
                        mfc="none",
                        color=S.INK_MUTED,
                        label="full, in jackknife errors",
                    )
            ax.set_ylabel(rf"slope of $\gamma_{c}$ [mock $\sigma$]")
        axes[0].set_ylim(-largest - 0.5, largest + 0.5)
        axes[1].set_xticks(x, [e["label"] for e in entries], rotation=35, ha="right")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside upper center",
            ncol=6,
            frameon=False,
            fontsize=8.5,
            columnspacing=1.1,
            handletextpad=0.2,
        )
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
        "tangential-shear",
        "survey-property-maps",
        "shear-vs-sys",
    ):
        s = sub.add_parser(name)
        s.add_argument("input", help="diagnostic data product or SACC file")
        s.add_argument("--out", required=True)

    s = sub.add_parser("shear-vs-mcal")
    s.add_argument("input", help="shear_vs_mcal_data JSON")
    s.add_argument("--mocks", required=True, help="shear_vs_mcal_mocks JSON")
    s.add_argument("--out", required=True)

    for name in ("xi-sys-tomo", "tau-fit-tomo"):
        s = sub.add_parser(name)
        s.add_argument("fit", help="leakage_fit JSON")
        s.add_argument("--inputs", required=True, help="leakage_fit_inputs npz")
        s.add_argument("--out", required=True)
        if name == "xi-sys-tomo":
            s.add_argument("--data-vector", required=True, help="blinded tomo SACC")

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
        plot_shear_vs_mcal(args.input, args.mocks, args.out)
    elif args.figure == "xi-sys-tomo":
        plot_xi_sys_tomo(args.fit, args.inputs, args.data_vector, args.out)
    elif args.figure == "tau-fit-tomo":
        plot_tau_fit_tomo(args.fit, args.inputs, args.out)
    elif args.figure == "tangential-shear":
        plot_tangential_shear(args.input, args.out)
    elif args.figure == "survey-property-maps":
        plot_survey_property_maps(args.input, args.out)
    elif args.figure == "shear-vs-sys":
        plot_shear_vs_sys(args.input, args.out)


if __name__ == "__main__":
    main()
