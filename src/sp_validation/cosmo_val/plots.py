"""Single-file figure entry points for 2D validation, PSF, n(z) and footprint plots.

Every figure renders from cached data products (SACC parts, NPZ scans,
OneCovariance matrices, leakage-fit JSON, n(z) files, footprint FITS) by
delegating to the shared plotting routines in
:mod:`sp_validation.cosmo_val.diagnostic_plots`, :mod:`sp_validation.b_modes`,
:mod:`sp_validation.cosmo_val.pseudo_cl`, :mod:`sp_validation.dashboard.psf`,
and :mod:`sp_validation.dashboard.sky`.
"""

import argparse
import json
from pathlib import Path

import healpy as hp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.io import fits
from cs_util.cat import mask_area_deg2
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .. import b_modes, blinding, fetch, sacc_io
from ..dashboard import psf as dash_psf
from ..dashboard import sky as dash_sky
from ..dashboard import style as S
from ..dashboard.tomography import BIN_COLORS
from . import diagnostic_plots, pseudo_cl, recipe


def _version_style(cat_config, ver):
    cc = yaml.safe_load(Path(cat_config).read_text())
    entry = cc.get(ver, {})
    return {
        "colour": entry.get("colour", "C0"),
        "marker": entry.get("marker", "o"),
        "label": entry.get("label", ver),
    }


def _blind_name(blind_arg):
    return blinding.name_of(fetch.product(blind_arg)) if blind_arg else None


def _draw_xi(xi_path, out, *, ver, style, blind, times_theta):
    part = sacc_io.load(xi_path, blind=blind)
    gg = sacc_io.xi_correlation(part, grid="reporting")
    factor = gg.meanr if times_theta else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, xi, var, sign in zip(
        axes, (gg.xip, gg.xim), (gg.varxip, gg.varxim), ("+", "-")
    ):
        ax.errorbar(
            gg.meanr,
            xi * factor,
            yerr=np.sqrt(var) * factor,
            fmt=style["marker"],
            color=style["colour"],
            label=ver,
        )
        ax.set(
            xscale="log",
            xlabel=r"$\theta$ [arcmin]",
            ylabel=(r"$\theta$ " if times_theta else "") + rf"$\xi_{sign}(\theta)$",
        )
    axes[0].legend()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_xi_sys_ratio(xi_path, leakage_fit_path, out, *, ver, style, blind, sample):
    part = sacc_io.load(xi_path, blind=blind)
    gg = sacc_io.xi_correlation(part, grid="reporting")
    fit = json.loads(Path(leakage_fit_path).read_text())["samples"][sample]
    mean_p = np.asarray(fit["xi_sys_plus"], dtype=float)
    sig_p = np.asarray(fit["sigma_xi_sys_plus"], dtype=float)
    theta = np.asarray(fit.get("theta", gg.meanr), dtype=float)
    ratio = mean_p / gg.xip
    ratio_err = np.sqrt(
        (sig_p / gg.xip) ** 2 + (mean_p**2 * gg.varxip) / (gg.xip**4)
    )

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.axhspan(-0.1, 0.1, color="black", alpha=0.1, label=r"$\pm 10\%$")
    ax.axhline(0.0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.errorbar(
        theta,
        ratio,
        yerr=ratio_err,
        fmt=style["marker"],
        color=style["colour"],
        markersize=4,
        capsize=2,
        label=ver,
    )
    ax.set(
        xscale="log",
        xlabel=r"$\theta$ [arcmin]",
        ylabel=r"$\xi^{\rm PSF,sys}_+ / \xi_+$",
    )
    ax.legend()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_tau_full(rho_tau_path, out, *, ver, style, blind):
    part = sacc_io.load(rho_tau_path, blind=blind)
    err = np.sqrt(np.diag(part.covariance.dense))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, stat in zip(axes, (0, 2, 5)):
        dtype = sacc_io.TAU_PLUS.format(k=stat)
        rows = np.asarray(
            part.indices(dtype, (sacc_io.source_name(0), sacc_io.PSF_TRACER)), int
        )
        theta = np.array([part.data[k].tags["theta"] for k in rows], float)
        ax.axhline(0.0, color="black", lw=0.7, ls="--", alpha=0.5)
        ax.errorbar(
            theta,
            part.mean[rows],
            yerr=err[rows],
            color=style["colour"],
            fmt="o",
            markersize=3.5,
            capsize=2,
            label=ver,
        )
        ax.set(
            xscale="log",
            xlabel=r"$\theta$ [arcmin]",
            ylabel=rf"$\tau_{{{stat},+}}(\theta)$",
        )
        ax.legend()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_leakage_contours(leakage_fit_path, out, *, sample="all", n_draws=20_000):
    fit = json.loads(Path(leakage_fit_path).read_text())["samples"][sample]
    mean = np.array([fit["alpha"], fit["beta"], fit["eta"]], dtype=float)
    cov = np.asarray(fit["cov"], dtype=float)[:3, :3]
    rng = np.random.default_rng(0)
    draws = rng.multivariate_normal(mean, cov, size=n_draws)
    dash_psf.coefficient_draws({"fit": {"flat_samples": draws}}, out)


def _draw_xi_sys(leakage_fit_path, out, *, ver, style, sample="all"):
    fit = json.loads(Path(leakage_fit_path).read_text())["samples"][sample]
    theta = np.asarray(fit["theta"], dtype=float)
    mean = np.asarray(fit["xi_sys_plus"], dtype=float)
    sigma = np.asarray(fit["sigma_xi_sys_plus"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.axhline(0.0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.plot(theta, mean, color=style["colour"], lw=1.5, label=ver)
    ax.fill_between(
        theta, mean - sigma, mean + sigma, color=style["colour"], alpha=0.25
    )
    ax.set(
        xscale="log",
        xlabel=r"$\theta$ [arcmin]",
        ylabel=r"$\xi^{\rm PSF,sys}_+(\theta)$",
    )
    ax.legend()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_pseudo_cl(cl_path, cov_path, spectrum, out, *, ver, style, blind):
    part = sacc_io.load(cl_path, blind=blind)
    ell, ee, bb, eb, _window = sacc_io.get_pseudo_cl(part, (0, 0))
    cl_map = {"EE": ee, "BB": bb, "EB": eb}
    with fits.open(cov_path) as hdul:
        cov = np.asarray(hdul[f"COVAR_{spectrum}_{spectrum}"].data, float)
    datasets = {ver: {"ell": ell, "cl": cl_map[spectrum], "cov": cov, "style": style}}
    pseudo_cl.plot_pseudo_cl_spectrum(datasets, spectrum, out)


def _draw_nz_tomo(nz_path, realisations_path, out, *, summary_path=None):
    """Plot the four tomographic n(z) distributions with 68%/95% realisation bands."""
    table = np.loadtxt(nz_path)
    z = table[:, 0]
    bins = table[:, 1:]
    nbin = bins.shape[1]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz

    reals = None
    if realisations_path:
        with np.load(realisations_path) as data:
            for key in ("realisations", "draws", "nz"):
                if key in data:
                    reals = np.asarray(data[key], dtype=float)
                    break

    summary = json.loads(Path(summary_path).read_text()) if summary_path else None

    with S.figure_style():
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        for i in range(nbin):
            col = BIN_COLORS[i % len(BIN_COLORS)]
            norm = trapezoid(bins[:, i], z)
            pdf = bins[:, i] / norm if norm > 0 else bins[:, i]
            mean_z = float(trapezoid(z * pdf, z))
            if summary and "bins" in summary and i < len(summary["bins"]):
                mean_z = float(summary["bins"][i].get("mean", mean_z))
            if reals is not None and reals.ndim == 3 and reals.shape[1] > i:
                draws_i = reals[:, i, :]
                lo95, lo68, hi68, hi95 = np.percentile(
                    draws_i, [2.5, 16, 84, 97.5], axis=0
                )
                ax.fill_between(z, lo95, hi95, color=col, alpha=0.14, lw=0)
                ax.fill_between(z, lo68, hi68, color=col, alpha=0.30, lw=0)
            ax.plot(
                z,
                pdf,
                color=col,
                lw=1.4,
                label=rf"Bin {i + 1} ($\langle z \rangle = {mean_z:.3f}$)",
            )
            ax.axvline(mean_z, color=col, lw=0.7, ls=":", alpha=0.8)
        ax.set_xlim(0.0, min(2.5, float(z.max())))
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"Redshift $z$")
        ax.set_ylabel(r"$n(z)$ [unit integral]")
        ax.legend(loc="upper right", frameon=False)
        S.save(fig, out, "full")


def _draw_footprint_tomo(
    footprint_full_path,
    footprint_tomo_path,
    out,
    *,
    survey_path=None,
    survey_tomo_path=None,
    nside_plot=256,
):
    """Plot the full and tomographic footprints in Lambert equal-area projection."""
    m_full = hp.read_map(str(footprint_full_path), dtype=np.uint8)
    m_tomo = hp.read_map(str(footprint_tomo_path), dtype=np.uint8)
    area_full = mask_area_deg2(m_full)
    area_tomo = mask_area_deg2(m_tomo)

    # Coarsen both binary masks to nside_plot in NEST order (at least 64 for sky.footprint_parts):
    # 1 = full-only (non-tomographic tiles), 2 = tomographic footprint
    nside_in = hp.npix2nside(len(m_full))
    if nside_in < 64:
        m_full = hp.ud_grade(m_full.astype(float), 64) > 0.5
        m_tomo = hp.ud_grade(m_tomo.astype(float), 64) > 0.5
        nside_in = 64
    nside_plot = min(nside_plot, nside_in)
    ratio = (nside_in // nside_plot) ** 2
    full_nest = hp.ring2nest(nside_in, np.flatnonzero(m_full > 0)) // ratio
    tomo_nest = hp.ring2nest(nside_in, np.flatnonzero(m_tomo > 0)) // ratio

    full_occ = np.unique(full_nest)
    tomo_occ = np.unique(tomo_nest)
    values = np.ones(len(full_occ), dtype=float)
    values[np.isin(full_occ, tomo_occ)] = 2.0

    parts = dash_sky.make_parts(full_occ, nside_plot, nest=True)
    cmap = ListedColormap(["#d9a066", "#2c6e63"])
    norm = mpl.colors.BoundaryNorm([0.5, 1.5, 2.5], cmap.N)

    tiles_line = ""
    if survey_tomo_path:
        st = json.loads(Path(survey_tomo_path).read_text())
        if "tiles" in st:
            t_all = st["tiles"]["all"]
            t_tomo = st["tiles"]["tomographic"]
            tiles_line = f"\nTiles: {t_tomo:,} / {t_all:,}"

    stats_text = (
        rf"Full footprint: {area_full:,.1f} $\mathrm{{deg}}^2$"
        + "\n"
        + rf"Tomographic: {area_tomo:,.1f} $\mathrm{{deg}}^2$ ({100 * area_tomo / area_full:.1f}%)"
        + f"{tiles_line}"
    )

    with S.figure_style():
        fig = plt.figure(figsize=(7.2, 7.2 * dash_sky._aspect(parts) + 0.5))
        gs = fig.add_gridspec(1, 1)
        axes = dash_sky.map_grid(fig, gs[0], parts)
        for i, (ax, part) in enumerate(zip(axes, parts)):
            dash_sky.draw_map(
                ax,
                part,
                full_occ,
                values,
                nside_plot,
                cmap,
                norm,
                scale_bar=i == 0,
            )
        axes[0].text(
            0.0,
            1.0,
            stats_text,
            transform=axes[0].transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color=S.INK_MUTED,
            linespacing=1.45,
        )
        fig.legend(
            handles=[
                Patch(facecolor="#2c6e63", label="Tomographic footprint"),
                Patch(facecolor="#d9a066", label="Full sample only"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
        S.save(fig, out, "full")


def _add_common(parser, *, needs_version=True, needs_settings=False):
    if needs_version:
        parser.add_argument(
            "--version",
            default="auto",
            help="catalogue version (e.g. SP_v2.0.1) or 'auto' from --options",
        )
        parser.add_argument(
            "--cat-config",
            default=str(blinding.REPO_CAT_CONFIG),
            help="catalogue config",
        )
    if needs_settings or needs_version:
        recipe.add_settings_arguments(parser, options_required=False)
    parser.add_argument("--out", required=True, help="output figure path")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="figure", required=True)

    for name in ("xi", "xi_theta"):
        p = sub.add_parser(name)
        p.add_argument("xi", help="reporting-grid xi .sacc")
        p.add_argument("--blind", required=True)
        _add_common(p)

    p = sub.add_parser("xi_sys_ratio")
    p.add_argument("--xi", required=True, help="reporting-grid xi .sacc")
    p.add_argument("--leakage-fit", required=True, help="leakage_fit .json")
    p.add_argument("--blind", required=True)
    p.add_argument("--sample", default="all")
    _add_common(p)

    p = sub.add_parser("covariance")
    p.add_argument("matrix", help="OneCovariance .dat matrix")
    _add_common(p, needs_version=False)

    for name in ("cosebis_modes", "cosebis_cov", "cosebis_ptes"):
        p = sub.add_parser(name)
        p.add_argument("npz", help="cosebis_scan .npz")
        p.add_argument("--blind", required=True)
        _add_common(p, needs_settings=True)

    for name in ("pure_eb_xis", "pure_eb_ptes", "pure_eb_cov", "pure_eb_grid_check"):
        p = sub.add_parser(name)
        p.add_argument("npz", help="pure_eb_scan .npz")
        p.add_argument("--blind", required=True)
        _add_common(p, needs_settings=True)

    for name in ("cl_ee", "cl_bb", "cl_eb"):
        p = sub.add_parser(name)
        p.add_argument("pseudo_cl", help="pseudo_cl .sacc")
        p.add_argument("--cov", required=True, help="pseudo_cl_cov .fits")
        p.add_argument("--blind", required=True)
        _add_common(p)

    p = sub.add_parser("tau")
    p.add_argument("rho_tau", help="full-sample rho_tau .sacc")
    p.add_argument("--blind", required=True)
    _add_common(p)

    p = sub.add_parser("leakage_contours")
    p.add_argument("leakage_fit", help="leakage_fit .json")
    p.add_argument("--sample", default="all")
    _add_common(p, needs_version=False)

    p = sub.add_parser("xi_sys")
    p.add_argument("leakage_fit", help="leakage_fit .json")
    p.add_argument("--sample", default="all")
    _add_common(p)

    p = sub.add_parser("objectwise_leakage")
    p.add_argument("coefficients", help="objectwise_leakage .json")
    _add_common(p)

    p = sub.add_parser("nz_tomo")
    p.add_argument("--nz", required=True, help="nz_tomo.txt")
    p.add_argument("--realisations", help="realisations.npz")
    p.add_argument("--summary", help="nz_summary.json")
    _add_common(p, needs_version=False)

    p = sub.add_parser("footprint_tomo")
    p.add_argument("--footprint", required=True, help="full footprint .fits")
    p.add_argument("--footprint-tomo", required=True, help="tomographic footprint .fits")
    p.add_argument("--survey", help="survey.json")
    p.add_argument("--survey-tomo", help="survey_tomo.json")
    _add_common(p, needs_version=False)

    args = parser.parse_args(argv)
    fig = args.figure

    if fig == "covariance":
        diagnostic_plots.plot_covariance(np.loadtxt(args.matrix), args.out)
        return
    if fig == "leakage_contours":
        _draw_leakage_contours(args.leakage_fit, args.out, sample=args.sample)
        return
    if fig == "nz_tomo":
        _draw_nz_tomo(
            args.nz, args.realisations, args.out, summary_path=args.summary
        )
        return
    if fig == "footprint_tomo":
        _draw_footprint_tomo(
            args.footprint,
            args.footprint_tomo,
            args.out,
            survey_path=args.survey,
            survey_tomo_path=args.survey_tomo,
        )
        return

    ver = recipe.version(args)
    style = _version_style(args.cat_config, ver)

    if fig in ("xi", "xi_theta"):
        _draw_xi(
            args.xi,
            args.out,
            ver=ver,
            style=style,
            blind=_blind_name(args.blind),
            times_theta=(fig == "xi_theta"),
        )
    elif fig == "xi_sys_ratio":
        _draw_xi_sys_ratio(
            args.xi,
            args.leakage_fit,
            args.out,
            ver=ver,
            style=style,
            blind=_blind_name(args.blind),
            sample=args.sample,
        )
    elif fig in ("cosebis_modes", "cosebis_cov", "cosebis_ptes"):
        suite = recipe.suite(args)
        cut = tuple(suite["fiducial_scale_cut"])
        results, edges = b_modes.load_cosebis_results(
            args.npz, blind=_blind_name(args.blind)
        )
        fid = results[b_modes.find_conservative_scale_cut_key(results, cut)]
        if fig == "cosebis_modes":
            b_modes.plot_cosebis_modes(fid, ver, args.out, cut)
        elif fig == "cosebis_cov":
            b_modes.plot_cosebis_covariance_matrix(fid, ver, "analytic", args.out)
        else:
            b_modes.plot_cosebis_scale_cut_heatmap(results, edges, ver, args.out, cut)
    elif fig in ("pure_eb_xis", "pure_eb_ptes", "pure_eb_cov", "pure_eb_grid_check"):
        suite = recipe.suite(args)
        cut = tuple(suite["fiducial_scale_cut"])
        results = b_modes.load_pure_eb_results(args.npz, blind=_blind_name(args.blind))
        kw = dict(fiducial_xip_scale_cut=cut, fiducial_xim_scale_cut=cut)
        if fig == "pure_eb_xis":
            b_modes.plot_pure_eb_correlations(results, args.out, ver, **kw)
        elif fig == "pure_eb_ptes":
            b_modes.plot_pte_2d_heatmaps(results, ver, args.out, **kw)
        elif fig == "pure_eb_cov":
            b_modes.plot_eb_covariance_matrix(
                results["cov"], b_modes.covariance_label(results["npatch"]), args.out, ver
            )
        else:
            b_modes.plot_integration_vs_reporting(results, args.out, ver)
    elif fig in ("cl_ee", "cl_bb", "cl_eb"):
        spectrum = fig.split("_", 1)[1].upper()
        _draw_pseudo_cl(
            args.pseudo_cl,
            args.cov,
            spectrum,
            args.out,
            ver=ver,
            style=style,
            blind=_blind_name(args.blind),
        )
    elif fig == "tau":
        _draw_tau_full(
            args.rho_tau, args.out, ver=ver, style=style, blind=_blind_name(args.blind)
        )
    elif fig == "xi_sys":
        _draw_xi_sys(
            args.leakage_fit, args.out, ver=ver, style=style, sample=args.sample
        )
    elif fig == "objectwise_leakage":
        coefficients = json.loads(Path(args.coefficients).read_text())
        styles = {v: _version_style(args.cat_config, v) for v in coefficients}
        diagnostic_plots.plot_objectwise_leakage(coefficients, styles, args.out)


if __name__ == "__main__":
    main()
