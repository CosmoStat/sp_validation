# %%
"""PSF systematics diagnostics.

Rho/tau statistics, their fits, and PSF leakage tests (scale-dependent and
object-wise) for catalogue validation.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml
from shear_psf_leakage import leakage
from shear_psf_leakage.rho_tau_stat import PSFErrorFit
from uncertainties import ufloat

from .. import blinding, leakage_fit, sacc_io
from ..io import open_entry
from ..masks import catalogue_selection
from ..rho_tau import (
    fiducial_xi_pm,
    get_params_rho_tau,
    get_rho_tau_w_cov,
    get_samples,
)
from .sacc_writers import rho_tau_to_sacc


# TODO: Reorganise the order of functions so it is more readable
def jittered_theta_for(theta, idx, n_versions, offset):
    """Get the jittered theta values for better visualisation."""
    theta_widths = np.diff(theta)
    theta_widths = np.append(theta_widths, theta_widths[-1])
    jitter_fraction = (idx - (n_versions - 1) / 2) * offset
    jittered_theta = theta + jitter_fraction * theta_widths
    return jittered_theta


def plot_tau_stats_tomo(
    tau,
    tomo_bins,
    versions,
    colors,
    labels,
    offset=0,
    savefig=None,
    show=True,
    close=True,
    plot_tau_m=False,
    plot_theta_times_tau=False,
    fmt="",
    capsize=2,
    fig=None,
    errorbar_kw=None,
    row_label=None,
    titles=None,
    legend=True,
):
    """
    Draw tau_{0,2,5} per tomographic bin: one row per bin (and component),
    one column per tau statistic, versions overlaid.

    Parameters
    ----------
    tau : dict
        ``tau[ver][tomo_bin_id]`` holds ``"theta"`` and, for each
        ``(k, p_or_m)`` with ``k`` in ``"0", "2", "5"`` and ``p_or_m`` in
        ``"p", "m"``, the pair ``(tau, sigma)``.
    tomo_bins : dict
        ``{ver: {"ids": ..., "pairs": ...}}``.
    versions, colors : list
        Versions to draw and their colours.
    labels : dict
        ``{ver: legend label}``.
    fig : Figure, optional
        Figure to draw into, sized and laid out by the caller; a new
        20 x 10 inch figure, tight-laid-out, if None.
    errorbar_kw : dict, optional
        Extra errorbar kwargs (markers, sizes).
    row_label : callable, optional
        ``(tomo_bin_id, "+" or "-") -> y label`` of a row's first panel.
    titles : list of str, optional
        Column titles for tau_0, tau_2, tau_5.
    legend : bool
        Draw the version legend below the last row.

    Returns
    -------
    fig, all_axs
    """
    # Write the whole script for the tomography. It does not exist in shear_psf_leakage
    e_obs = r"e^\mathrm{obs}"
    e_psf = r"e^\mathrm{PSF}"
    delta_e_psf = r"\delta e^\mathrm{PSF}"
    delta_T_psf = r"\delta T^\mathrm{PSF}"

    factor_theta_label = r"\theta" if plot_theta_times_tau else r""

    titles = titles or [
        rf"$\tau_0 = \langle {e_obs} {e_psf} \rangle$",
        rf"${factor_theta_label} \tau_2 = {factor_theta_label} \langle {e_obs} {delta_e_psf} \rangle$",
        rf"${factor_theta_label} \tau_5 = {factor_theta_label} \langle {e_obs} {delta_T_psf} \rangle$",
    ]

    dict_index_tau = {
        0: "0",
        1: "2",
        2: "5",
    }

    n_tomo_bins_plot = max(len(bins["ids"]) for bins in tomo_bins.values())

    n_rows = n_tomo_bins_plot * (1 + plot_tau_m)

    own_figure = fig is None
    if own_figure:
        fig = plt.figure(figsize=(20 * (1 + plot_tau_m), 10 * (1 + plot_tau_m)))
    gs = fig.add_gridspec(n_rows, 3, wspace=0.1, hspace=0)
    all_axs = gs.subplots(sharex="col")

    for k in range(n_rows):
        axs = all_axs[k]

        tomo_bin_id = k // 2 + 1 if plot_tau_m else k + 1
        is_m_component = k % 2 if plot_tau_m else 0

        for file_idx, (ver, color) in enumerate(zip(versions, colors)):
            # Check if the tomo bin is valid for this version
            if tomo_bin_id not in tomo_bins[ver]["ids"]:
                continue

            tau_bin = tau[ver][tomo_bin_id]

            # Plot the different tau-stats per row
            for i in range(3):
                p_or_m = "m" if is_m_component else "p"
                p_or_m_label = "-" if is_m_component else "+"

                # Get the jittered angular scale for the x-axis
                theta = tau_bin["theta"]

                jittered_theta = jittered_theta_for(
                    theta, file_idx, len(versions), offset
                )

                factor_theta = (
                    np.ones_like(jittered_theta)
                    if (i == 0) or not plot_theta_times_tau
                    else theta
                )

                y_plot = tau_bin[(dict_index_tau[i], p_or_m)][0] * factor_theta

                yerr_plot = tau_bin[(dict_index_tau[i], p_or_m)][1] * factor_theta

                ver_label = labels[ver]
                axs[i].errorbar(
                    jittered_theta,
                    y_plot,
                    yerr=yerr_plot,
                    fmt=fmt,
                    label=ver_label,
                    capsize=capsize,
                    color=color,
                    **(errorbar_kw or {}),
                )

        # Set the style of the plot
        for i in range(3):
            axs[i].set_xscale("log")
            axs[i].set_xlim(theta.min() * 0.9, theta.max() * 1.1)
            if i == 0:
                axs[i].set_ylabel(
                    f"Bin {tomo_bin_id}\n `{p_or_m_label}' comp."
                    if row_label is None
                    else row_label(tomo_bin_id, p_or_m_label)
                )
            if k == n_rows - 1:
                axs[i].set_xlabel(r"$\theta$ [arcmin]")
            if k == 0:
                axs[i].set_title(titles[i])

            # --- Force scientific notation and scaling ---
            axs[i].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            axs[i].yaxis.offsetText.set_visible(True)

            # --- Make it look clean ---
            axs[i].yaxis.set_major_locator(
                mticker.MaxNLocator(nbins=5)
            )  # Fewer, rounded ticks
            # axs[i].yaxis.get_offset_text().set_fontsize(10)        # Smaller ×10⁻⁴ label
            axs[i].yaxis.get_offset_text().set_position(
                (0, 1.02)
            )  # Move scale factor slightly above axis
            axs[i].yaxis.get_offset_text().set_ha("left")

        if legend and k == n_rows - 1:
            axs[1].legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.5),  # (x, y) relative to the axes
                ncol=3,  # number of columns
                frameon=False,
            )

    if own_figure:
        plt.tight_layout()

    if savefig is not None:
        plt.savefig(savefig, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    if close:
        plt.close()

    return fig, all_axs


class PSFSystematicsMixin:
    # --- property definitions ---
    @property
    def rho_stat_handler(self):
        if not hasattr(self, "_rho_stat_handler"):
            self.calculate_rho_tau_stats(tomography=False)
            if self.compute_tomography:
                self.calculate_rho_tau_stats(tomography=True)
        return self._rho_stat_handler

    @property
    def tau_stat_handler(self):
        if not hasattr(self, "_tau_stat_handler"):
            self.calculate_rho_tau_stats(tomography=False)
            if self.compute_tomography:
                self.calculate_rho_tau_stats(tomography=True)
        return self._tau_stat_handler

    @property
    def psf_fitter(self):
        if not hasattr(self, "_psf_fitter"):
            self._psf_fitter = PSFErrorFit(
                self.rho_stat_handler,
                self.tau_stat_handler,
                self.rho_stat_handler.catalogs._output,
            )
        return self._psf_fitter

    # --- calculate functions ---
    def calculate_rho_tau_stats(self, tomography=True):
        """Measure ρ/τ statistics per version and tomographic bin.

        Write one SACC part per version, with ρ once and τ for each source bin.
        """
        out_dir = f"{self.cc['paths']['output']}/rho_tau_stats"
        if not os.path.exists(out_dir):
            os.mkdir(out_dir)

        self.print_start("Rho stats")
        for ver in self.versions:
            # Get the tomographic bins
            if tomography:
                tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)

                if tomo_bin_ids is None or tomo_bin_pairs is None:
                    raise ValueError(
                        f"Version {ver} does not have tomography information."
                    )

            else:
                tomo_bin_ids, tomo_bin_pairs = ["all"], [("all", "all")]

            # Get the selection for stars
            mask_star = self._get_star_mask(ver)
            # Each source sample's own calibrated shear
            shear = self._calibrated_g(
                ver, open_entry(self.cc[ver]["shear"]), tomography
            )

            th_nz = (
                self.sacc_nz(ver, tomography=tomography)
                if self.cov_estimate_method == "th"
                else None
            )
            match_rho_sky = bool(
                self.cc[ver].get("psf", {}).get("match_rho_sky", False)
            )
            cosmo = getattr(self, "cosmo_params", None)
            if cosmo is None:
                cosmo = getattr(self, "cosmo", None)

            tau_tables = []
            tau_covariances = []
            for index, tomo_bin_id in enumerate(sorted(tomo_bin_ids)):
                self.print_cyan(f"Computing for the tomographic bin: {tomo_bin_id}")
                base_rho = self.basename(ver)
                base_tau = self.basename(ver, tomo_bin_a=tomo_bin_id)

                # Get the selection for galaxies
                mask_gal = self._get_galaxy_mask(ver, tomo_bin_id)

                th_kwargs = (
                    {
                        "nz": th_nz[index],
                        "cosmo": cosmo,
                        "match_rho_sky": match_rho_sky,
                    }
                    if self.cov_estimate_method == "th"
                    else {}
                )

                # Compute rho and tau statistics
                rho_stat_handler, tau_stat_handler = get_rho_tau_w_cov(
                    self.cc,
                    ver,
                    self.treecorr_config,
                    out_dir,
                    base_rho,
                    base_tau,
                    mask_star=mask_star,
                    mask_gal=mask_gal,
                    method=self.cov_estimate_method,
                    cov_rho=self.compute_cov_rho,
                    npatch=self.npatch,
                    shear=shear,
                    **th_kwargs,
                )
                tau_tables.append((index, tau_stat_handler.tau_stats))
                tau_covariances.append((index, base_tau))

            self.rho_tau_to_sacc_part(
                ver,
                out_dir,
                self.basename(ver),
                rho_stat_handler,
                tau_tables,
                tau_covariances,
                tomography=tomography,
            )
        self.print_done("Rho stats finished")

        self._rho_stat_handler = rho_stat_handler
        self._tau_stat_handler = tau_stat_handler

    def leakage_fit_inputs(self, ver):
        """``{"bin<k>": record}``: what :mod:`sp_validation.leakage_fit` fits in
        each tomographic bin of ``ver``, measured by its
        ``measure_sample_inputs`` on the galaxies and stars ρ and τ are
        measured on."""
        info = self.cc[ver]
        params = get_params_rho_tau(info, calibrated=True)
        galaxies = open_entry(info["shear"])
        stars = open_entry(info["psf"])[self._get_star_mask(ver)]
        shear = self._calibrated_g(ver, galaxies, tomography=True)
        columns = {
            params[key]: np.asarray(galaxies[params[key]])
            for key in ("ra_col", "dec_col", "w_col")
        }
        columns |= {params["e1_col"]: shear[0], params["e2_col"]: shear[1]}
        # The fit's covariance is analytic: no variance is estimated from patches.
        binning = {
            key: value
            for key, value in self.treecorr_config.items()
            if key not in ("var_method", "cross_patch_weight")
        }
        nz = self.sacc_nz(ver, tomography=True)
        samples = {}
        for index, tomo_bin_id in enumerate(sorted(self._get_tomo_bins(ver)[0])):
            self.print_cyan(f"Leakage fit inputs of bin {tomo_bin_id}")
            keep = self._get_galaxy_mask(ver, tomo_bin_id)
            xi_plus, xi_minus = fiducial_xi_pm(
                *nz[index], cosmo=getattr(self, "cosmo_params", None)
            )
            samples[f"bin{int(tomo_bin_id)}"] = leakage_fit.measure_sample_inputs(
                {name: column[keep] for name, column in columns.items()},
                stars,
                binning,
                params,
                xi_plus=xi_plus,
                xi_minus=xi_minus,
                match_rho_sky=bool(info["psf"].get("match_rho_sky", False)),
            )
        return samples

    def rho_tau_to_sacc_part(
        self,
        version,
        out_dir,
        base,
        rho_stat_handler,
        tau_tables,
        tau_bases,
        tomography=False,
    ):
        """Write the ρ/τ SACC part for one version, under the version's blind.

        The part contains ρ_0…ρ_5 and τ_0/τ_2/τ_5 per source bin.
        Each available ``CovTauTh`` block is attached to its bin; otherwise
        its τ covariance falls back to a variance diagonal.
        """
        covariances = []
        for index, tau_base in tau_bases:
            tau_cov_path = os.path.join(out_dir, f"cov_tau_{tau_base}_th.npy")
            if os.path.exists(tau_cov_path):
                covariances.append((index, np.load(tau_cov_path)))
            else:
                self.print_magenta(
                    f"No τ theory covariance at {tau_cov_path}; using a variance diagonal."
                )
        s = rho_tau_to_sacc(
            self.sacc_nz(version, tomography=tomography),
            self.sacc_metadata(version),
            rho_stat_handler.rho_stats,
            tau_tables,
            tau_cov_th_by_bin=covariances or None,
        )
        suffix = "_tomo" if tomography else ""
        out_path = os.path.join(out_dir, f"rho_tau_{base}{suffix}.sacc")
        sacc_io.save(s, out_path, blind=self.blind(version), theory=blinding.no_signal)

    def calculate_objectwise_leakage(self, tomography=False):
        """Fit the object-wise PSF leakage, per version and tomographic bin.

        Stores ``a11``, ``a22`` and ``aii_mean`` (as ufloats) in
        ``self.leakage_coeff[ver]["tomo_bin_<id>"]``, with ``<id>`` ``all`` when
        ``tomography`` is False. A version whose catalogue lacks a required
        column is dropped from ``results_objectwise`` and ``leakage_coeff``.
        """
        tomo_bins = self._get_tomo_bins_for_versions(
            self.versions, tomography=tomography
        )

        self.print_start("Object-wise leakage:")
        mix = True
        order = "lin"
        if not hasattr(self, "leakage_coeff"):
            self.leakage_coeff = {}
        for ver in self.versions:
            if ver not in self.results_objectwise:
                # Dropped earlier for a missing catalogue column
                continue
            self.print_magenta(ver)

            results_obj = self.results_objectwise[ver]
            results_obj.check_params()
            results_obj.update_params()
            results_obj.prepare_output()

            coeff_ver = self.leakage_coeff.setdefault(ver, {})
            try:
                for tomo_bin_id in tomo_bins[ver]["ids"]:
                    coeff_ver[f"tomo_bin_{tomo_bin_id}"] = self._objectwise_leakage_bin(
                        results_obj, ver, tomo_bin_id, mix, order
                    )
            except KeyError as e:
                print(f"{e}\nExpected key is missing from catalog.")
                self.results_objectwise.pop(ver)
                self.leakage_coeff.pop(ver)

    def _objectwise_leakage_bin(self, results_obj, ver, tomo_bin_id, mix, order):
        """Object-wise leakage coefficients of one tomographic bin."""
        selection = (
            None if tomo_bin_id == "all" else self._get_galaxy_mask(ver, tomo_bin_id)
        )
        suffix = f"tomo_bin_{tomo_bin_id}"

        out_path = f"{results_obj.get_out_base(mix, order, suffix=suffix)}.pkl"
        if os.path.exists(out_path):
            self.print_green(f"Skipping object-wise leakage, file {out_path} exists")
            results_obj.par_best_fit = leakage.read_from_file(out_path)
        else:
            self.print_cyan(f"Computing object-wise leakage regression, {suffix}")
            with results_obj.temporarily_read_data(selection=selection):
                # Use the regression primitive, not PSF_leakage: that driver
                # also fits unrelated 1D models and writes exploratory plots.
                _, weights = results_obj.get_ellipticity_weights()
                e = self._calibrated_g(
                    ver, results_obj._dat, tomography=tomo_bin_id != "all"
                )
                x = [
                    results_obj._dat[results_obj._params[key]]
                    for key in ("e1_PSF_col", "e2_PSF_col")
                ]
                results_obj.par_best_fit = leakage.corr_2d(
                    x,
                    e,
                    weights=weights,
                    order=order,
                    mix=mix,
                    stats_file=results_obj._stats_file,
                    verbose=results_obj._params["verbose"],
                )
                leakage.save_to_file(results_obj.par_best_fit, out_path)

        par_best_fit = results_obj.par_best_fit
        a11 = ufloat(par_best_fit["a11"].value, par_best_fit["a11"].stderr)
        a22 = ufloat(par_best_fit["a22"].value, par_best_fit["a22"].stderr)
        return {"a11": a11, "a22": a22, "aii_mean": 0.5 * (a11 + a22)}

    def calculate_alpha_leakage_summaries(self, tomography=False, cov_type=None):
        """Summarise the scale-dependent leakage alpha(theta) = tau_0 / rho_0.

        For each version in ``leakage_coeff`` and each of its tomographic bins,
        stores ``alpha_mean``, ``alpha_1`` and ``alpha_0`` (see
        `_alpha_summaries`) next to the object-wise coefficients in
        ``self.leakage_coeff[ver]["tomo_bin_<id>"]``.
        """
        tomo_bins = self._get_tomo_bins_for_versions(
            list(self.leakage_coeff), tomography=tomography
        )
        for ver, coeff_ver in self.leakage_coeff.items():
            for tomo_bin_id in tomo_bins[ver]["ids"]:
                theta, alpha, alpha_err = self._load_alpha_leakage(
                    ver, tomo_bin_id, cov_type
                )
                coeff_ver.setdefault(f"tomo_bin_{tomo_bin_id}", {}).update(
                    self._alpha_summaries(theta, alpha, alpha_err)
                )

    # --- utility functions ---
    # The masks index the rows of the catalogue entry as open_entry reads them,
    # which are the rows rho_tau._CatalogueLoader hands to shear_psf_leakage.
    def _get_galaxy_mask(self, ver, tomo_bin_id):
        cat_gal = open_entry(self.cc[ver]["shear"])
        if tomo_bin_id != "all":
            gal_mask = cat_gal[self.cc[ver]["shear"]["tomo_bin_col"]] == tomo_bin_id
        else:
            gal_mask = np.ones(len(cat_gal), dtype=bool)
        return gal_mask

    def _get_star_mask(self, ver):
        """Return the stars that enter rho/tau for version ``ver``.

        A star is kept when the psf block's ``PSF_flag`` and ``star_flag``
        columns, where configured, are zero, its size agrees with the PSF
        model's to ``max_size_residual`` (|1 - T_PSF / T_star|, where
        configured; cosmic rays and galaxies in the star sample pass HSM's
        flags with sizes far from the model's), and it passes the block's
        ``mask_config``: a mask config file (relative to the catalogue
        config) whose ``mask_cuts`` (column names; default all) select the
        stars as they select galaxies. Star catalogues carry no mask columns,
        so those cuts read the config's ``maps`` at ``ra_col``/``dec_col``.
        """
        entry = self.cc[ver]["psf"]
        cat_star = open_entry(entry)
        star_mask = np.ones(len(cat_star), dtype=bool)
        for key in ("PSF_flag", "star_flag"):
            if entry.get(key) is not None:
                star_mask &= cat_star[entry[key]] == 0
        if entry.get("max_size_residual") is not None:
            residual = 1 - cat_star[entry["PSF_size"]] / cat_star[entry["star_size"]]
            star_mask &= np.abs(residual) < entry["max_size_residual"]
        if entry.get("mask_config"):
            with open(entry["mask_config"]) as f:
                mask_config = yaml.safe_load(f)
            star_mask &= catalogue_selection(
                mask_config,
                cat_star,
                cuts=entry.get("mask_cuts"),
                ra_col=entry["ra_col"],
                dec_col=entry["dec_col"],
            )
        return star_mask

    def set_params_leakage_scale(self, ver):
        params_in = {}

        # Set parameters
        params_in["input_path_shear"] = self.cc[ver]["shear"]["path"]
        shear_cfg = self.cc[ver]["shear"]
        output_dir = f"{self.cc['paths']['output']}/leakage_{ver}"
        if "dndz_path" in shear_cfg:
            params_in["dndz_path"] = shear_cfg["dndz_path"]
        elif "redshift_path" in shear_cfg:
            if "tomo_bin_col" in shear_cfg:
                params_in["dndz_path"] = f"{output_dir}/dndz_{ver}_nontomo.txt"
            else:
                params_in["dndz_path"] = shear_cfg["redshift_path"]
        elif "nz" in self.cc:
            params_in["dndz_path"] = self.cc["nz"]["dndz"]["path"].replace(
                "{pipeline}", str(self.cc[ver]["pipeline"])
            )
        else:
            raise KeyError(
                f"{ver}: neither shear.redshift_path nor global nz.dndz.path is configured"
            )
        params_in["output_dir"] = output_dir

        # Note: for SP these are calibrated shear estimates
        params_in["e1_col"] = self.cc[ver]["shear"]["e1_col"]
        params_in["e2_col"] = self.cc[ver]["shear"]["e2_col"]
        params_in["w_col"] = self.cc[ver]["shear"]["w_col"]
        params_in["R11"] = None if ver != "DES" else self.cc[ver]["shear"]["R11"]
        params_in["R22"] = None if ver != "DES" else self.cc[ver]["shear"]["R22"]

        # A sample without a star catalogue has its shear read, not its leakage.
        if star := self.cc[ver].get("star"):
            params_in["input_path_PSF"] = star["path"]
            params_in["ra_star_col"] = star["ra_col"]
            params_in["dec_star_col"] = star["dec_col"]
            params_in["e1_PSF_star_col"] = star["e1_col"]
            params_in["e2_PSF_star_col"] = star["e2_col"]

        params_in["theta_min_amin"] = self.theta_min
        params_in["theta_max_amin"] = self.theta_max
        params_in["n_theta"] = self.nbins

        params_in["verbose"] = False

        return params_in

    def set_params_leakage_object(self, ver):
        params_in = {}

        # Set parameters
        params_in["input_path_shear"] = self.cc[ver]["shear"]["path"]
        params_in["output_dir"] = f"{self.cc['paths']['output']}/leakage_{ver}"

        # Note: for SP these are calibrated shear estimates
        params_in["e1_col"] = self.cc[ver]["shear"]["e1_col"]
        params_in["e2_col"] = self.cc[ver]["shear"]["e2_col"]
        params_in["w_col"] = self.cc[ver]["shear"]["w_col"]

        if (
            "e1_PSF_col" in self.cc[ver]["shear"]
            and "e2_PSF_col" in self.cc[ver]["shear"]
        ):
            params_in["e1_PSF_col"] = self.cc[ver]["shear"]["e1_PSF_col"]
            params_in["e2_PSF_col"] = self.cc[ver]["shear"]["e2_PSF_col"]
        else:
            raise KeyError(
                "Keys 'e1_PSF_col' and 'e2_PSF_col' not found in"
                + f" shear yaml entry for version {ver}"
            )

        params_in["verbose"] = False

        return params_in

    def get_samples(self, version, params, tomo_bin_id):
        # Hartlap debiasing of the inverse covariance: the number of jackknife
        # patches or of simulations the covariance was estimated from.
        n_realisations = {"jk": params["patch_number"], "sim": self.n_sim_cov}.get(
            self.cov_estimate_method
        )

        base_rho = self.basename(version)
        base_tau = self.basename(version, tomo_bin_a=tomo_bin_id)

        flat_samples, _, _ = get_samples(
            self.psf_fitter,
            base_rho,
            base_tau,
            cov_type=self.cov_estimate_method,
            apply_debias=n_realisations,
            sampler=self.rho_tau_method,
            nsamples=10_000,
            nwalkers=124,
        )

        return flat_samples

    def get_xi_psf_sys_samples(self, ver, params, tomo_bin_a, tomo_bin_b):
        base_rho = self.basename(ver)
        self.psf_fitter.load_rho_stat(f"rho_stats_{base_rho}.fits")
        nbins = self.psf_fitter.rho_stat_handler._treecorr_config["nbins"]

        # Get the samples for the given tomographic bins
        flat_samples_a = self.get_samples(ver, params, tomo_bin_a)
        flat_samples_b = self.get_samples(ver, params, tomo_bin_b)

        xi_psf_sys_samples_plus = np.array(
            [
                self.psf_fitter.compute_xi_psf_sys(sample_a, sample_b, p_or_m="p")
                for (sample_a, sample_b) in zip(flat_samples_a, flat_samples_b)
            ]
        ).reshape(-1, nbins)

        xi_psf_sys_samples_minus = np.array(
            [
                self.psf_fitter.compute_xi_psf_sys(sample_a, sample_b, p_or_m="m")
                for (sample_a, sample_b) in zip(flat_samples_a, flat_samples_b)
            ]
        ).reshape(-1, nbins)

        return xi_psf_sys_samples_plus, xi_psf_sys_samples_minus

    def _load_alpha_leakage(self, ver, tomo_bin_id, cov_type=None, seed=0):
        """Alpha(theta) of one version and tomographic bin from its rho/tau files.

        With ``cov_type`` None the errors use the variances in the rho/tau
        files; otherwise the ``cov_tau_*_<cov_type>.npy`` and jackknife
        ``cov_rho_*_jk.npy`` covariances under ``rho_tau_stats/``.
        """
        base_rho = self.basename(ver)
        base_tau = self.basename(ver, tomo_bin_a=tomo_bin_id)
        self.rho_stat_handler.load_rho_stats(f"rho_stats_{base_rho}.fits")
        self.tau_stat_handler.load_tau_stats(f"tau_stats_{base_tau}.fits")

        if cov_type is not None:
            out_dir = Path(self.cc["paths"]["output"]) / "rho_tau_stats"
            cov_tau = np.load(out_dir / f"cov_tau_{base_tau}_{cov_type}.npy")
            cov_rho = np.load(out_dir / f"cov_rho_{base_rho}_jk.npy")
        else:
            cov_tau = None
            cov_rho = None

        return self._get_alpha_leakage(
            self.rho_stat_handler,
            self.tau_stat_handler,
            cov_rho,
            cov_tau,
            seed=seed,
        )

    def _get_alpha_leakage(
        self,
        rho_stat_handler,
        tau_stat_handler,
        cov_rho=None,
        cov_tau=None,
        n_samples=10_000,
        seed=0,
    ):
        """
        Compute the alpha leakage parameter from the rho and tau statistics.

        alpha(theta) = tau_0,+(theta) / rho_0,+(theta); its error is the standard
        deviation of that ratio over Gaussian draws of rho_0,+ and tau_0,+.

        Parameters
        ----------
        rho_stat_handler : RhoStatHandler
            The handler for the rho statistics.
        tau_stat_handler : TauStatHandler
            The handler for the tau statistics.
        cov_rho : np.ndarray, optional
            The covariance matrix for the rho statistics; its leading block is
            the rho_0,+ covariance. If None, the variances in the rho-statistics
            table are used.
        cov_tau : np.ndarray, optional
            The covariance matrix for the tau statistics; its leading block is
            the tau_0,+ covariance. If None, the variances in the tau-statistics
            table are used.
        n_samples : int, optional
            Number of Gaussian draws for the error.
        seed : int or np.random.Generator, optional
            Seed (or generator) for the draws, so that errors are reproducible.

        Returns
        -------
        theta, alpha, alpha_err : np.ndarray
            Angular scales, alpha leakage and its error.
        """
        if cov_rho is None:
            cov_rho = np.diag(rho_stat_handler.rho_stats["varrho_0_p"])
        if cov_tau is None:
            cov_tau = np.diag(tau_stat_handler.tau_stats["vartau_0_p"])

        theta = rho_stat_handler.rho_stats["theta"]
        n_bins = len(theta)
        alpha = (
            tau_stat_handler.tau_stats["tau_0_p"]
            / rho_stat_handler.rho_stats["rho_0_p"]
        )

        rng = np.random.default_rng(seed)
        rho_samples = rng.multivariate_normal(
            mean=rho_stat_handler.rho_stats["rho_0_p"],
            cov=cov_rho[:n_bins, :n_bins],
            size=n_samples,
        )
        tau_samples = rng.multivariate_normal(
            mean=tau_stat_handler.tau_stats["tau_0_p"],
            cov=cov_tau[:n_bins, :n_bins],
            size=n_samples,
        )

        alpha_samples = tau_samples / rho_samples
        alpha_err = np.std(alpha_samples, axis=0)

        return theta, alpha, alpha_err

    @staticmethod
    def _alpha_summaries(theta, alpha, alpha_err):
        """Scalar summaries of alpha(theta), as ufloats.

        Returns
        -------
        dict
            ``alpha_mean``: inverse-variance weighted mean of alpha(theta), with
            the weighted standard deviation; ``alpha_1``: alpha and its error at
            the smallest theta; ``alpha_0``: intercept c of the weighted
            least-squares affine fit alpha(theta) = c + m theta, with its error
            from the fit covariance (errors taken as absolute).
        """
        theta = np.asarray(theta, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        alpha_err = np.asarray(alpha_err, dtype=float)

        weights = 1 / alpha_err**2
        mean = np.average(alpha, weights=weights)
        std = np.sqrt(np.average((alpha - mean) ** 2, weights=weights))

        i_min = np.argmin(theta)

        (_, c), cov = np.polyfit(theta, alpha, 1, w=1 / alpha_err, cov="unscaled")

        return {
            "alpha_mean": ufloat(mean, std),
            "alpha_1": ufloat(alpha[i_min], alpha_err[i_min]),
            "alpha_0": ufloat(c, np.sqrt(cov[1, 1])),
        }
