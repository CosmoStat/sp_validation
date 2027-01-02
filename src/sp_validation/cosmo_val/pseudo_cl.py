"""Pseudo-Cl / harmonic-space diagnostic for cosmology validation.

This mixin holds the pseudo-Cl (harmonic-space) machinery: NaMaster
field/workspace construction, the analytic (iNKA) Gaussian covariance, map- and
catalog-based pseudo-Cl estimation, random-rotation noise debiasing, and
standalone spectrum plotting.
"""

import itertools
import os

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import sp_validation.pseudo_cl as spv_pseudo_cl

from .. import sacc_io
from ..io import open_entry
from ..rho_tau import get_params_rho_tau
from .sacc_writers import pseudo_cl_to_sacc


def _apply_pixel_window_to_fiducial_cl(fiducial_cl, nside, cell_method):
    """Apply ``pw²(ℓ)`` to fiducial spectra only for HEALPix-map measurements.

    Each spectrum array uses index ``ell``, so the window spans the matching
    ``ell = 0..len(spectrum)-1`` grid. Catalogue spectra are point-sampled and
    must remain unchanged.
    """
    if cell_method != "map" or not fiducial_cl:
        return fiducial_cl

    lmax = len(next(iter(fiducial_cl.values()))) - 1
    pixwin = hp.pixwin(nside, lmax=lmax)
    return {
        key: np.asarray(cl, dtype=float) * pixwin**2 for key, cl in fiducial_cl.items()
    }


def plot_pseudo_cl_spectrum(datasets, spectrum, output_path):
    """Two-panel ℓC_ℓ / C_ℓ figure for one spectrum across catalogue versions.

    ``datasets`` maps a version to ``{"ell", "cl", "cov", "style"}``, where
    ``style`` carries the ``marker`` and ``colour`` the version is drawn with.
    """
    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(8, 8), layout="constrained")
    minor_ticks = [i * 10 for i in range(1, 10)] + [i * 100 for i in range(1, 21)]

    for panel, scaled in ((ax[0], True), (ax[1], False)):
        for version, data in datasets.items():
            ell, cl = np.asarray(data["ell"]), np.asarray(data["cl"])
            err = np.sqrt(np.diag(np.asarray(data["cov"])))
            style = data.get("style", {})
            panel.errorbar(
                ell,
                ell * cl if scaled else cl,
                yerr=ell * err if scaled else err,
                fmt=style.get("marker", "."),
                color=style.get("colour"),
                label=f"{version} {spectrum}",
                capsize=2 if scaled else None,
            )
        panel.set_ylabel(r"$\ell C_\ell$" if scaled else r"$C_\ell$")
        panel.set_xlim(ell.min() - 10, ell.max() + 100)
        panel.set_xscale("squareroot")
        panel.set_xticks(np.array([100, 400, 900, 1600]))
        panel.minorticks_on()
        panel.tick_params(axis="x", which="minor", length=2, width=0.8)
        panel.xaxis.set_ticks(minor_ticks, minor=True)

    ax[1].set_xlabel(r"$\ell$")
    # A signed scale preserves negative spectra and both ends of error bars.
    amplitudes = np.concatenate([np.abs(d["cl"]) for d in datasets.values()])
    positive = amplitudes[np.isfinite(amplitudes) & (amplitudes > 0)]
    threshold = np.median(positive) if positive.size else 1.0
    ax[1].set_yscale("symlog", linthresh=threshold)
    ax[1].yaxis.get_major_locator().set_params(numticks=7)
    ticks = ax[1].get_yticks()
    ax[1].set_yticks([t for t in ticks if t == 0 or abs(t) >= 100 * threshold])
    ax[1].axhline(0, color="grey", linewidth=0.5)
    plt.suptitle(f"Pseudo-Cl {spectrum} (Gaussian covariance)")
    plt.legend()
    plt.savefig(output_path)
    plt.close(fig)


def plot_pseudo_cl_grid(
    spectra,
    tomo_bins,
    versions,
    styles,
    pol_list,
    color_for_pol=None,
    grouped_legend=None,
    ell_factor="ell",
    offset=0.15,
    tomography=True,
    savefig=None,
    show=True,
    axs=None,
    sigma_units=False,
    pol_style=None,
    pol_offset=0.0,
    pair_label=True,
    ell_range=None,
    minor_ticks=None,
    zero_line=None,
):
    """
    Draw pseudo-C_ell spectra in a grid of tomographic bin pairs.

    Parameters
    ----------
    spectra : dict
        ``spectra[ver][(tomo_bin_a, tomo_bin_b)]`` holds ``"ell"`` and, for
        each polarisation in ``pol_list``, ``(C_ell, sigma)``.
    tomo_bins : dict
        ``{ver: {"ids": ..., "pairs": ...}}`` as
        ``_get_tomo_bins_for_versions`` returns it.
    versions : list
        Versions to draw, in jitter order.
    styles : dict
        ``{ver: (label, colour)}``.
    pol_list : list
        Polarisations to draw (e.g. ``["EE", "BB"]``).
    color_for_pol : callable, optional
        ``(version colour, pol, pol_list) -> colour``; the version colour
        if None.
    grouped_legend : callable, optional
        ``(fig, fmt_dict) -> legend axes``; no legend if None.
    ell_factor : {"None", "ell", "ell(ell+1)"}
        Factor to multiply the C_ell by.
    offset : float
        Jitter between versions, in units of the bandpower spacing.
    tomography : bool
        Whether the spectra are tomographic (a grid) or one panel.
    savefig : str, optional
        Path to save the figure.
    show : bool
        Whether to show the figure.
    axs : array of Axes, optional
        Grid to draw into (row ``tomo_bin_b - 1``, column ``tomo_bin_a - 1``);
        a 12-inch grid with shared axes and no spacing if None.
    sigma_units : bool
        Draw each C_ell divided by its sigma, without error bars.
    pol_style : dict, optional
        ``{pol: errorbar kwargs}`` overriding the marker, colour and caps.
    pol_offset : float
        Jitter between polarisations, in units of the bandpower spacing.
    pair_label : bool
        Write the bin pair inside each panel.
    ell_range : tuple, optional
        x limits; the first and last bandpower if None.
    minor_ticks : list, optional
        Minor ell ticks; every 10 below 100 and every 100 above if None.
    zero_line : dict, optional
        axhline kwargs of the zero line; black dashed if None.

    Returns
    -------
    fig, axs, legend_ax
    """

    def get_ell_factor(ell):
        """Given some ell, return the ell_factor for the plot."""
        if ell_factor == "None":
            return 1
        elif ell_factor == "ell":
            return ell
        elif ell_factor == "ell(ell+1)":
            return ell * (ell + 1)

    fmt_dict = {"EE": "o", "BB": "s", "EB": "^", "BE": "v"}
    max_key = max(tomo_bins, key=lambda k: len(tomo_bins[k]["ids"]))
    n_tomo_bins_plot = len(tomo_bins[max_key]["ids"])
    reference_tomo_bin_pairs = tomo_bins[max_key]["pairs"]

    own_axes = axs is None
    if own_axes:
        fig, axs = plt.subplots(
            n_tomo_bins_plot,
            n_tomo_bins_plot,
            figsize=(12, 12),
            sharex=True,
            sharey=True,
        )
    else:
        fig = np.ravel(axs)[0].figure
    pol_style = pol_style or {}

    for j, ver in enumerate(versions):
        # Plot the pseudo-cl for each tomo bin of the considered version
        for tomo_bin_a, tomo_bin_b in tomo_bins[ver]["pairs"]:
            if tomography:
                ax = axs[tomo_bin_b - 1, tomo_bin_a - 1]
            else:
                ax = axs
            spectrum = spectra[ver][(tomo_bin_a, tomo_bin_b)]
            ver_label, ver_color = styles[ver]

            ell = spectrum["ell"]

            ell_widths = np.diff(ell)
            ell_widths = np.append(
                ell_widths, ell_widths[-1]
            )  # Assume last bin width is same as second last

            # Better jittering: symmetric around original ell values
            jitter_fraction = (j - (len(versions) - 1) / 2) * offset
            jittered_ell = ell + jitter_fraction * ell_widths
            ell_factor_ = get_ell_factor(ell)

            for i_pol, pol in enumerate(pol_list):
                pol_color = (
                    ver_color
                    if color_for_pol is None
                    else color_for_pol(ver_color, pol, pol_list)
                )
                pol_jitter = (i_pol - (len(pol_list) - 1) / 2) * pol_offset
                value, sigma = spectrum[pol]
                ax.errorbar(
                    jittered_ell + pol_jitter * ell_widths,
                    value / sigma if sigma_units else ell_factor_ * value,
                    yerr=None if sigma_units else sigma * ell_factor_,
                    **{
                        "fmt": fmt_dict[pol],
                        "label": ver_label + f" {pol}",
                        "color": pol_color,
                        "capsize": 2,
                        **pol_style.get(pol, {}),
                    },
                )

    # Draw to extract the yaxis text offset
    fig.canvas.draw()

    if sigma_units:
        ell_label = r"$C_\ell / \sigma_\ell$"
    elif ell_factor == "None":
        ell_label = r"$C_\ell$"
    elif ell_factor == "ell":
        ell_label = r"$\ell C_\ell$"
    else:
        ell_label = r"$\ell(\ell+1) C_\ell$"

    for tomo_bin_a, tomo_bin_b in reference_tomo_bin_pairs:
        if tomography:
            ax = axs[tomo_bin_b - 1, tomo_bin_a - 1]
        else:
            ax = axs
        if pair_label:
            ax.text(
                0.8,
                0.95,
                f"{tomo_bin_a}-{tomo_bin_b}",
                transform=ax.transAxes,
                verticalalignment="top",
            )
        ax.axhline(0, **(zero_line or {"color": "black", "ls": "--"}))
        ax.set_xlim(*(ell_range or (ell.min(), ell.max())))
        ax.set_xscale("squareroot")
        ax.set_xticks(np.array([100, 400, 900, 1600]))
        ax.minorticks_on()
        ax.xaxis.set_ticks(
            minor_ticks
            if minor_ticks is not None
            else [i * 10 for i in range(1, 10)] + [i * 100 for i in range(1, 21)],
            minor=True,
        )
        ax.tick_params(axis="both", which="both", direction="in")
        if tomo_bin_b == n_tomo_bins_plot or tomo_bin_b == "all":
            ax.set_xlabel(r"$\ell$")
        if tomo_bin_a == 1 or tomo_bin_a == "all":
            text_offset = ax.yaxis.get_offset_text().get_text()
            ax.yaxis.get_offset_text().set_visible(False)
            unit = text_offset.replace(r"\times", "")
            ax.set_ylabel(f"{ell_label} [{unit}]" if unit else ell_label)
        else:
            ax.yaxis.get_offset_text().set_visible(False)
        if tomo_bin_a != tomo_bin_b:
            ax = axs[tomo_bin_a - 1, tomo_bin_b - 1]
            ax.set_visible(False)

    # Setup the legend
    if own_axes:
        plt.subplots_adjust(hspace=0.0, wspace=0.0)  # Remove space between subplots

    legend_ax = None if grouped_legend is None else grouped_legend(fig, fmt_dict)

    if savefig is not None:
        plt.savefig(savefig, dpi=300, bbox_inches="tight")
    if show:
        plt.show()

    return fig, axs, legend_ax


def _spectra(part, bins=(0, 0)):
    """The ELL/EE/EB/BE/BB view of a sealed part, whose BE is EB."""
    ell, ee, bb, eb, _window = sacc_io.get_pseudo_cl(part, bins)
    return {"ELL": ell, "EE": ee, "EB": eb, "BE": eb.copy(), "BB": bb}


class _ShearCatalogue:
    """Override shear columns without modifying the source catalogue."""

    def __init__(self, catalog, columns):
        self.catalog = catalog
        self.columns = columns

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.columns:
                return self.columns[key]
            return self.catalog[key]
        return _ShearCatalogue(
            self.catalog[key],
            {name: value[key] for name, value in self.columns.items()},
        )


class PseudoClMixin:
    def _pseudo_cl_catalogue(self, ver, tomography=False):
        """Read the catalogue with the same calibrated shear used for ξ±: the
        whole catalogue's, or with ``tomography`` each bin's own
        (:meth:`_calibrated_g`)."""
        cache = getattr(self, "_pseudo_cl_cat_cache", None)
        key = (ver, bool(tomography))
        if cache is not None and key in cache:
            return cache[key]
        catalog = open_entry(self.cc[ver]["shear"])
        g1, g2 = self._calibrated_g(ver, catalog, tomography)
        shear = self.cc[ver]["shear"]
        out = _ShearCatalogue(catalog, {shear["e1_col"]: g1, shear["e2_col"]: g2})
        if cache is not None:
            cache[key] = out
        return out

    # ---------------- Pseudo-Cl calculation methods ---------------- #
    def calculate_pseudo_cl(self, compute_tomography=True, out_path=None):
        """
        Compute the pseudo-Cl of a `CosmologyValidation` inputs with tomography.

        With ``compute_tomography=False`` the single ``("all", "all")`` pair is
        computed and written as a SACC part sealed under the version's blind,
        by default to ``pseudo_cl_{ver}.sacc``; ``out_path`` overrides that
        destination (one version only). An existing part is reused only if it
        was sealed under the blind declared now. With
        ``compute_tomography=True`` all pairs are written to one sealed SACC
        part; ``out_path`` overrides its destination for a single version.
        """
        if out_path is not None:
            if len(self.versions) != 1:
                raise ValueError(
                    "calculate_pseudo_cl(out_path=...) writes one part to one "
                    f"path, but {len(self.versions)} versions are configured; "
                    "call per version"
                )

        out_dir = self._output_path("pseudo_cl")
        os.makedirs(out_dir, exist_ok=True)

        if compute_tomography:
            self.print_start("Computing tomographic pseudo-Cl's")
        else:
            self.print_start("Computing non-tomographic pseudo-Cl's")

        self._pseudo_cls = getattr(self, "_pseudo_cls", {})

        for ver in self.versions:
            self.print_magenta(ver)

            self._pseudo_cls.setdefault(ver, {})
            if compute_tomography:
                tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)
                if tomo_bin_ids is None or tomo_bin_pairs is None:
                    raise ValueError(
                        f"Version {ver} does not have tomography information."
                    )
                index = {b: i for i, b in enumerate(sorted(tomo_bin_ids))}
            else:
                tomo_bin_pairs = [("all", "all")]
                index = {"all": 0}

            path = out_path or self._output_path_pseudo_cl(
                ver, tomography=compute_tomography
            )
            part = None
            if os.path.exists(path) and not self.force_run:
                candidate = sacc_io.load(path)
                if sacc_io.stamp(candidate) == self.blind(ver).name:
                    part = candidate
            if part is None:
                nz = self.sacc_nz(ver, tomography=compute_tomography)
                if len(nz) != len(index):
                    raise ValueError(
                        f"{ver}: the n(z) file has {len(nz)} distribution column(s) "
                        f"but the catalogue has {len(index)} tomographic bin(s); "
                        "every bin needs its own n(z)"
                    )
                measured = []
                self._pseudo_cl_cat_cache = {}
                try:
                    for a, b in tomo_bin_pairs:
                        self.print_cyan(f"Tomo Bin Pair: ({a}, {b})")
                        if self.cell_method == "map":
                            ell, cl, window = self._measure_pseudo_cl_map(
                                ver, self.nside, a, b
                            )
                        elif self.cell_method == "catalog":
                            ell, cl, window = self._measure_pseudo_cl_catalog(ver, a, b)
                        else:
                            raise ValueError(f"Unknown cell method: {self.cell_method}")
                        measured.append(
                            (
                                (index[a], index[b]),
                                {"ell_eff": ell, "cl_all": cl, "window": window},
                            )
                        )
                finally:
                    self._pseudo_cl_cat_cache = None
                s = pseudo_cl_to_sacc(nz, self.sacc_metadata(ver), measured)
                part = sacc_io.save(s, path, blind=self.blind(ver))
            else:
                self.print_done(f"Skipping Pseudo-Cl's calculation, {path} exists")

            for a, b in tomo_bin_pairs:
                key = f"tomo_bin_{a}_tomo_bin_{b}"
                self._pseudo_cls[ver].setdefault(key, {})["pseudo_cl"] = _spectra(
                    part, (index[a], index[b])
                )

        self.print_done("Done pseudo-Cl's")

    def _measure_pseudo_cl_map(self, ver, nside, tomo_bin_a, tomo_bin_b):
        assert (tomo_bin_a == "all" and tomo_bin_b == "all") or (
            isinstance(tomo_bin_a, (int, np.integer))
            and isinstance(tomo_bin_b, (int, np.integer))
        ), "tomo_bin_a and tomo_bin_b must be either both 'all' or both integers."

        params = get_params_rho_tau(self.cc[ver])

        self.print_cyan(
            f"Computing pseudo-Cl's for tomographic bins {tomo_bin_a} and {tomo_bin_b}..."
        )

        cat_gal = self._pseudo_cl_catalogue(ver, tomography=tomo_bin_a != "all")

        # Get the tomographic bin
        cat_gal_a = self._get_tomographic_bin(params, cat_gal, tomo_bin_a)
        cat_gal_b = self._get_tomographic_bin(params, cat_gal, tomo_bin_b)

        self.print_cyan("Creating maps and computing Cl's...")
        # Get the pixels and indices for the catalogs
        unique_pix_a, idx_a, idx_rep_a = self.get_pixels(params, nside, cat_gal_a)
        unique_pix_b, idx_b, idx_rep_b = self.get_pixels(params, nside, cat_gal_b)

        # Create number density maps for each tomographic bin
        n_gal_map_a = self.get_n_gal_map(
            params,
            nside,
            cat_gal_a,
            unique_pix=unique_pix_a,
            idx=idx_a,
            idx_rep=idx_rep_a,
        )
        n_gal_map_b = self.get_n_gal_map(
            params,
            nside,
            cat_gal_b,
            unique_pix=unique_pix_b,
            idx=idx_b,
            idx_rep=idx_rep_b,
        )

        # Create shear maps for each tomographic bin
        shear_map_a_e1, shear_map_a_e2 = self.get_shear_map(
            params,
            nside,
            cat_gal_a,
            unique_pix=unique_pix_a,
            idx=idx_a,
            idx_rep=idx_rep_a,
            n_gal_map=n_gal_map_a,
        )
        shear_map_a = shear_map_a_e1 + 1j * shear_map_a_e2
        del shear_map_a_e1, shear_map_a_e2

        shear_map_b_e1, shear_map_b_e2 = self.get_shear_map(
            params,
            nside,
            cat_gal_b,
            unique_pix=unique_pix_b,
            idx=idx_b,
            idx_rep=idx_rep_b,
            n_gal_map=n_gal_map_b,
        )
        shear_map_b = shear_map_b_e1 + 1j * shear_map_b_e2
        del shear_map_b_e1, shear_map_b_e2

        # Compute the pseudo-Cl's
        ell_eff, cl_shear, wsp = self.get_pseudo_cls_map(
            shear_map_a, n_gal_map_a, shear_map_b=shear_map_b, mask_b=n_gal_map_b
        )

        # Remove the noise bias for auto-correlations.
        if tomo_bin_a == tomo_bin_b:
            # Compute the noise bias using noise_bias_method
            cl_noise = self.get_noise_bias_from_gaussian_real(
                params,
                nside,
                cat_gal_a,
                unique_pix=unique_pix_a,
                idx=idx_a,
                idx_rep=idx_rep_a,
                n_gal_map=n_gal_map_a,
                wsp=wsp,
            )

            # Subtract the noise bias from the pseudo-Cl's
            cl_shear = cl_shear - cl_noise

        window = spv_pseudo_cl.bandpower_window_from_workspace(wsp, nside)
        return ell_eff, cl_shear, window

    def _measure_pseudo_cl_catalog(self, ver, tomo_bin_a, tomo_bin_b):
        assert (tomo_bin_a == "all" and tomo_bin_b == "all") or (
            isinstance(tomo_bin_a, (int, np.integer))
            and isinstance(tomo_bin_b, (int, np.integer))
        ), "tomo_bin_a and tomo_bin_b must be either both 'all' or both integers."

        params = get_params_rho_tau(self.cc[ver])

        cat_gal = self._pseudo_cl_catalogue(ver, tomography=tomo_bin_a != "all")

        ell_eff, cl_shear, wsp = self.get_pseudo_cls_catalog(
            catalog=cat_gal, params=params, tomo_bin_a=tomo_bin_a, tomo_bin_b=tomo_bin_b
        )

        def mask(tomo_bin):
            cat = self._get_tomographic_bin(params, cat_gal, tomo_bin)
            return tuple(cat[params[c]] for c in ("ra_col", "dec_col", "w_col"))

        window = spv_pseudo_cl.bandpower_window_from_catalog(
            wsp,
            mask(tomo_bin_a),
            mask(tomo_bin_b) if tomo_bin_b != tomo_bin_a else None,
        )
        return ell_eff, cl_shear, window

    def calculate_pseudo_cl_inka_cov(
        self, compute_tomography=True, load_all_block=False
    ):
        """Compute the Gaussian iNKA covariance for EE, EB, and BB.

        Apply the HEALPix pixel window ``pw²(ℓ)`` to each fiducial spectrum only
        when ``cell_method == "map"``. Catalogue-based spectra have no pixel
        window and use the unmodified fiducial.
        """
        self.print_start("Computing Pseudo-Cl covariance")

        nside = self.nside

        self._pseudo_cls = getattr(self, "_pseudo_cls", {})
        for ver in self.versions:
            self.print_magenta(ver)

            out_dir_block = self._output_path(f"pseudo_cl/iNKA_block_{ver}/")
            os.makedirs(out_dir_block, exist_ok=True)

            if ver not in self._pseudo_cls.keys():
                self._pseudo_cls[ver] = {}

            out_path_merged = self._output_path_pseudo_cl_cov(
                ver, "iNKA", tomography=compute_tomography
            )
            tomo_str = "tomo" if compute_tomography else "non_tomo"

            if compute_tomography:
                tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)

                if tomo_bin_ids is None or tomo_bin_pairs is None:
                    raise ValueError(
                        f"Version {ver} does not have tomography information."
                    )

            else:
                tomo_bin_pairs = [("all", "all")]

            if os.path.exists(out_path_merged) and not self.force_run:
                self.print_done(
                    f"Skipping Pseudo-Cl iNKA covariance calculation, {out_path_merged} exists"
                )
                self._pseudo_cls[ver][f"cov_iNKA_{tomo_str}"] = fits.open(
                    out_path_merged
                )

                if load_all_block:
                    self.print_done("Loading all the iNKA covariance blocks")
                    n_spectra = len(tomo_bin_pairs)

                    # indices into tomo_bin_pairs for all unique covariance blocks
                    block_indices = list(
                        itertools.combinations_with_replacement(range(n_spectra), 2)
                    )

                    for index_a, index_b in block_indices:
                        bin_key_a1, bin_key_a2 = tomo_bin_pairs[index_a]
                        bin_key_b1, bin_key_b2 = tomo_bin_pairs[index_b]

                        load_path = self._output_path_iNKA_block_cov(
                            ver,
                            tomo_bin_quad=(
                                bin_key_a1,
                                bin_key_a2,
                                bin_key_b1,
                                bin_key_b2,
                            ),
                        )

                        if os.path.exists(load_path):
                            self._pseudo_cls[ver][
                                f"spectra_{bin_key_a1}{bin_key_a2}_spectra_{bin_key_b1}{bin_key_b2}"
                            ] = fits.open(load_path)

                            if bin_key_a1 == bin_key_b1 and bin_key_a2 == bin_key_b2:
                                self._pseudo_cls[ver][
                                    f"tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}"
                                ]["cov"] = fits.open(load_path)
                        else:
                            raise FileNotFoundError(
                                "The file does not exist, please run `cosmo_val` with `force_run` to True."
                            )

                continue

            # Initialise dictionnary to store field and workspace
            n_gal_map_dict = {}
            field_dict = {}
            wsp_dict = {}

            self.print_cyan(f"Extracting the fiducial power spectrum for {ver}")

            fiducial_cl = self.get_fiducial_cl(ver, compute_tomography)

            # Add a zero multipole and drop the last value to align
            # Namaster and fiducial binning
            fiducial_cl = {
                key: np.concatenate(([0.0], np.asarray(value[:-1], dtype=float)))
                for key, value in fiducial_cl.items()
            }
            fiducial_cl = _apply_pixel_window_to_fiducial_cl(
                fiducial_cl, nside, self.cell_method
            )

            self.print_cyan(
                "Estimating and adding the noise bias to the fiducial power spectra"
            )
            self.print_cyan(f"Method used: {self.noise_bias_method}")

            params = get_params_rho_tau(self.cc[ver])
            cat_gal = self._pseudo_cl_catalogue(ver, compute_tomography)

            lmin, lmax, b_lmax = spv_pseudo_cl.pseudo_cl_geometry(self.nside)
            b = self.get_namaster_bin(lmin, lmax, b_lmax)

            # Build each unique tomographic bin's NaMaster field once, then
            # compute the pair workspaces across the cached fields.
            unique_bins = list(
                dict.fromkeys(k for pair in tomo_bin_pairs for k in pair)
            )
            for bin_key in unique_bins:
                w_key = f"W{bin_key}"
                if w_key in field_dict:
                    continue
                cat_bin = self._get_tomographic_bin(params, cat_gal, bin_key)
                if self.cell_method == "map":
                    n_gal_map = self.get_n_gal_map(params, nside, cat_bin)
                    e1_map, e2_map = self.get_shear_map(
                        params,
                        self.nside,
                        cat_bin,
                        n_gal_map=n_gal_map,
                    )
                    field, _, _ = spv_pseudo_cl.get_field_and_workspace_from_map(
                        b,
                        mask_a=n_gal_map,
                        e1_map_a=e1_map,
                        e2_map_a=e2_map,
                        pol_factor=self.pol_factor,
                        return_wsp=False,
                    )
                    n_gal_map_dict[w_key] = n_gal_map
                else:
                    # The catalogue estimator's covariance must use the same
                    # catalogue fields and catalogue coupling as its data vector.
                    field, _, _ = spv_pseudo_cl.get_field_and_workspace_from_catalog(
                        b,
                        ra_a=cat_bin[params["ra_col"]],
                        dec_a=cat_bin[params["dec_col"]],
                        e1_a=cat_bin[params["e1_col"]],
                        e2_a=cat_bin[params["e2_col"]],
                        w_a=cat_bin[params["w_col"]],
                        pol_factor=self.pol_factor,
                        return_wsp=False,
                        same_bin=True,
                        retain_catalog=True,
                    )
                field_dict[w_key] = field

            for bin_key1, bin_key2 in tomo_bin_pairs:
                self.print_cyan(f"Computing workspace for {bin_key1}, {bin_key2}")
                if bin_key1 <= bin_key2 and f"W{bin_key1}xW{bin_key2}" not in wsp_dict:
                    wsp_dict[f"W{bin_key1}xW{bin_key2}"] = (
                        spv_pseudo_cl.nmt.NmtWorkspace.from_fields(
                            field_dict[f"W{bin_key1}"],
                            field_dict[f"W{bin_key2}"],
                            b,
                        )
                    )

            for bin_key1, bin_key2 in tomo_bin_pairs:
                if bin_key1 == bin_key2:
                    self.print_cyan(
                        f"Adding the noise bias for tomographic bins {bin_key1}, {bin_key2}"
                    )

                    cat_gal_ = self._get_tomographic_bin(params, cat_gal, bin_key1)

                    if self.cell_method == "catalog":
                        # NmtCovarianceWorkspace builds the catalogue NN, NS,
                        # and SN terms from the retained weighted ellipticities.
                        # Its input Cls (including get_iNKA_cell's cl_guess) must
                        # contain signal only, or shape noise is counted twice.
                        noise_bias_cl = np.zeros((4, lmax))
                    else:
                        noise_bias_cl = self.get_noise_bias(params, nside, cat_gal_)

                    # Map-field workspaces do not add noise themselves: decouple
                    # the analytical map noise before adding it to the theory.
                    if (
                        self.noise_bias_method == "analytic"
                        and self.cell_method == "map"
                    ):
                        self.print_cyan(
                            "Decoupling the noise bias for the analytic method..."
                        )
                        wsp = wsp_dict[f"W{bin_key1}xW{bin_key2}"]
                        noise_bias_cl = wsp.decouple_cell(noise_bias_cl)

                        # Unbin, then continue the white noise below lmin at the
                        # lowest band's value
                        noise_bias_cl = b.unbin_cell(noise_bias_cl)
                        lowest_ell = b.get_ell_list(0)[0]
                        noise_bias_cl[:, :lowest_ell] = noise_bias_cl[:, [lowest_ell]]

                else:
                    noise_bias_cl = np.zeros((4, 2 * nside))

                # Update the fiducial_cl dictionnary
                fiducial_cl[f"W{bin_key1}xW{bin_key2}"] = (
                    np.array(
                        [
                            fiducial_cl[f"W{bin_key1}xW{bin_key2}"],
                            0.0 * fiducial_cl[f"W{bin_key1}xW{bin_key2}"],
                            0.0 * fiducial_cl[f"W{bin_key1}xW{bin_key2}"],
                            0.0 * fiducial_cl[f"W{bin_key1}xW{bin_key2}"],
                        ]
                    )
                    + noise_bias_cl
                )

            if self.fiducial_input_inka == "coupled" and self.cell_method == "map":
                # The map estimator couples spectra with its map workspace and
                # divides by the number-density mask amplitude.
                self.print_cyan("Coupling the fiducial Cls.")
                for bin_key1, bin_key2 in tomo_bin_pairs:
                    # Get the coupling workspace for this field pair.
                    wsp = wsp_dict[f"W{bin_key1}xW{bin_key2}"]

                    coupling_mat = wsp.get_coupling_matrix()
                    coupling_mat_re = np.reshape(
                        coupling_mat, (4, lmax, 4, lmax), order="F"
                    )
                    coupled_cl = np.tensordot(
                        coupling_mat_re, fiducial_cl[f"W{bin_key1}xW{bin_key2}"]
                    )
                    if self.cell_method == "map":
                        n_gal_map_a = n_gal_map_dict[f"W{bin_key1}"]
                        n_gal_map_b = n_gal_map_dict[f"W{bin_key2}"]
                        coupled_cl /= np.mean(n_gal_map_a * n_gal_map_b)
                    fiducial_cl[f"W{bin_key1}xW{bin_key2}"] = coupled_cl

            # To compute all the blocks in the covariance,
            # we must compute all the (i, j, k, l) bin combinations
            # Or equivalently, compute the covariance for all spectra pairs
            n_spectra = len(tomo_bin_pairs)

            # indices into tomo_bin_pairs for all unique covariance blocks
            block_indices = list(
                itertools.combinations_with_replacement(range(n_spectra), 2)
            )
            # Loop on the different tomographic bin pairs to compute the covariance
            for index_a, index_b in block_indices:
                bin_key_a1, bin_key_a2 = tomo_bin_pairs[index_a]
                bin_key_b1, bin_key_b2 = tomo_bin_pairs[index_b]
                self.print_cyan(
                    f"Tomo Bin Quad: ({bin_key_a1}, {bin_key_a2}, {bin_key_b1}, {bin_key_b2})"
                )

                if (
                    bin_key_a1 == bin_key_b1
                    and bin_key_a2 == bin_key_b2
                    and (
                        f"tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}"
                        not in self._pseudo_cls[ver].keys()
                    )
                ):
                    self._pseudo_cls[ver][
                        f"tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}"
                    ] = {}

                out_path = self._output_path_iNKA_block_cov(
                    ver, tomo_bin_quad=(bin_key_a1, bin_key_a2, bin_key_b1, bin_key_b2)
                )

                if os.path.exists(out_path) and not self.force_run:
                    self.print_done(
                        f"Skipping Pseudo-Cl covariance block Cl ({bin_key_a1, bin_key_a2}), Cl ({bin_key_b1, bin_key_b2}) calculation, {out_path} exists"
                    )

                    self._pseudo_cls[ver][
                        f"spectra_{bin_key_a1}{bin_key_a2}_spectra_{bin_key_b1}{bin_key_b2}"
                    ] = fits.open(out_path)

                    if bin_key_a1 == bin_key_b1 and bin_key_a2 == bin_key_b2:
                        self._pseudo_cls[ver][
                            f"tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}"
                        ]["cov"] = fits.open(out_path)

                    continue

                self.print_cyan("Computing the Pseudo-Cl covariance")

                input_cl_a1_b1 = (
                    fiducial_cl[f"W{bin_key_a1}xW{bin_key_b1}"]
                    if bin_key_a1 <= bin_key_b1
                    else fiducial_cl[f"W{bin_key_b1}xW{bin_key_a1}"]
                )
                input_cl_a1_b2 = (
                    fiducial_cl[f"W{bin_key_a1}xW{bin_key_b2}"]
                    if bin_key_a1 <= bin_key_b2
                    else fiducial_cl[f"W{bin_key_b2}xW{bin_key_a1}"]
                )
                input_cl_a2_b1 = (
                    fiducial_cl[f"W{bin_key_a2}xW{bin_key_b1}"]
                    if bin_key_a2 <= bin_key_b1
                    else fiducial_cl[f"W{bin_key_b1}xW{bin_key_a2}"]
                )
                input_cl_a2_b2 = (
                    fiducial_cl[f"W{bin_key_a2}xW{bin_key_b2}"]
                    if bin_key_a2 <= bin_key_b2
                    else fiducial_cl[f"W{bin_key_b2}xW{bin_key_a2}"]
                )

                if (
                    self.cell_method == "catalog"
                    and self.fiducial_input_inka == "coupled"
                ):
                    # NaMaster's catalogue iNKA helper applies the catalogue
                    # mode coupling and its normalization; a raw coupling
                    # matrix cannot be rescaled like the map mask matrix.
                    input_cl_a1_b1 = spv_pseudo_cl.nmt.get_iNKA_cell(
                        field_dict[f"W{bin_key_a1}"],
                        field_dict[f"W{bin_key_b1}"],
                        cl_guess=input_cl_a1_b1,
                        w=wsp_dict[
                            f"W{min(bin_key_a1, bin_key_b1)}xW{max(bin_key_a1, bin_key_b1)}"
                        ],
                    )
                    input_cl_a1_b2 = spv_pseudo_cl.nmt.get_iNKA_cell(
                        field_dict[f"W{bin_key_a1}"],
                        field_dict[f"W{bin_key_b2}"],
                        cl_guess=input_cl_a1_b2,
                        w=wsp_dict[
                            f"W{min(bin_key_a1, bin_key_b2)}xW{max(bin_key_a1, bin_key_b2)}"
                        ],
                    )
                    input_cl_a2_b1 = spv_pseudo_cl.nmt.get_iNKA_cell(
                        field_dict[f"W{bin_key_a2}"],
                        field_dict[f"W{bin_key_b1}"],
                        cl_guess=input_cl_a2_b1,
                        w=wsp_dict[
                            f"W{min(bin_key_a2, bin_key_b1)}xW{max(bin_key_a2, bin_key_b1)}"
                        ],
                    )
                    input_cl_a2_b2 = spv_pseudo_cl.nmt.get_iNKA_cell(
                        field_dict[f"W{bin_key_a2}"],
                        field_dict[f"W{bin_key_b2}"],
                        cl_guess=input_cl_a2_b2,
                        w=wsp_dict[
                            f"W{min(bin_key_a2, bin_key_b2)}xW{max(bin_key_a2, bin_key_b2)}"
                        ],
                    )

                covar_22_22 = spv_pseudo_cl.get_pseudo_cl_iNKA_covariance(
                    input_cl_a1_b1,
                    input_cl_a1_b2,
                    input_cl_a2_b1,
                    input_cl_a2_b2,
                    field_dict[f"W{bin_key_a1}"],
                    field_dict[f"W{bin_key_a2}"],
                    field_dict[f"W{bin_key_b1}"],
                    field_dict[f"W{bin_key_b2}"],
                    wsp_a=wsp_dict[f"W{bin_key_a1}xW{bin_key_a2}"],
                    wsp_b=wsp_dict[f"W{bin_key_b1}xW{bin_key_b2}"],
                    b=b,
                )

                self.print_cyan("Saving Pseudo-Cl covariance")

                self._pseudo_cls[ver][
                    f"spectra_{bin_key_a1}{bin_key_a2}_spectra_{bin_key_b1}{bin_key_b2}"
                ] = self._save_iNKA_covariance(covar_22_22, out_path)

                if bin_key_a1 == bin_key_b1 and bin_key_a2 == bin_key_b2:
                    self._pseudo_cls[ver][
                        f"tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}"
                    ]["cov"] = self._pseudo_cls[ver][
                        f"spectra_{bin_key_a1}{bin_key_a2}_spectra_{bin_key_b1}{bin_key_b2}"
                    ]

            # Merge the covariance blocks
            self._pseudo_cls[ver][f"cov_iNKA_{tomo_str}"] = self._merge_iNKA_covariance(
                ver, tomography=compute_tomography
            )
            self.print_done(f"Done Pseudo-Cl covariance calculation for {ver}")
        self.print_done("Done Pseudo-Cl covariance")

    # ---------------- Utility functions for pseudo-Cl calculations ---------------- #
    def get_namaster_bin(self, lmin, lmax, b_lmax):
        """Build NaMaster binning object (thin wrapper, state -> primitive)."""
        return spv_pseudo_cl.make_namaster_bin(
            lmin,
            lmax,
            b_lmax,
            self.binning,
            ell_step=self.ell_step,
            n_ell_bins=self.n_ell_bins,
            power=self.power,
        )

    def get_pixels(self, params, nside, cat_gal):
        """Get unique pixels and indices for a catalog (thin wrapper -> primitive)."""
        return spv_pseudo_cl.get_pixels(
            cat_gal[params["ra_col"]], cat_gal[params["dec_col"]], nside
        )

    def get_n_gal_map(
        self, params, nside, cat_gal, unique_pix=None, idx=None, idx_rep=None
    ):
        """Weighted galaxy number-density map (thin wrapper -> primitive)."""
        return spv_pseudo_cl.get_n_gal_map(
            nside,
            cat_gal[params["ra_col"]],
            cat_gal[params["dec_col"]],
            weights=cat_gal[params["w_col"]],
            unique_pix=unique_pix,
            idx=idx,
            idx_rep=idx_rep,
        )

    def get_shear_map(
        self,
        params,
        nside,
        cat_gal,
        unique_pix=None,
        idx=None,
        idx_rep=None,
        n_gal_map=None,
    ):
        """Weighted shear map (thin wrapper -> primitive)."""
        return spv_pseudo_cl.get_shear_map(
            cat_gal[params["ra_col"]],
            cat_gal[params["dec_col"]],
            cat_gal[params["e1_col"]],
            cat_gal[params["e2_col"]],
            cat_gal[params["w_col"]],
            nside,
            unique_pix=unique_pix,
            idx=idx,
            idx_rep=idx_rep,
            n_gal_map=n_gal_map,
        )

    def get_noise_bias_from_gaussian_real(
        self,
        params,
        nside,
        cat_gal,
        unique_pix=None,
        idx=None,
        idx_rep=None,
        n_gal_map=None,
        wsp=None,
    ):
        """Noise-bias from Gaussian realisations (thin wrapper, state -> primitive)"""
        return spv_pseudo_cl.get_noise_bias_from_gaussian_real(
            cat_gal[params["ra_col"]],
            cat_gal[params["dec_col"]],
            cat_gal[params["e1_col"]],
            cat_gal[params["e2_col"]],
            cat_gal[params["w_col"]],
            nside,
            nrandom_cell=self.nrandom_cell,
            binning=self.binning,
            ell_step=self.ell_step,
            n_ell_bins=self.n_ell_bins,
            power=self.power,
            unique_pix=unique_pix,
            idx=idx,
            idx_rep=idx_rep,
            n_gal_map=n_gal_map,
            wsp=wsp,
            seed=self.cell_seed,
        )

    def get_noise_bias(self, params, nside, cat_gal):
        """Noise-bias estimation (thin wrapper, state -> primitive)"""
        return spv_pseudo_cl.get_noise_bias(
            cat_gal[params["ra_col"]],
            cat_gal[params["dec_col"]],
            cat_gal[params["e1_col"]],
            cat_gal[params["e2_col"]],
            cat_gal[params["w_col"]],
            nside,
            noise_bias_method=self.noise_bias_method,
            binning=self.binning,
            ell_step=self.ell_step,
            n_ell_bins=self.n_ell_bins,
            power=self.power,
            nrandom_cell=self.nrandom_cell,
            seed=self.cell_seed,
        )

    def get_pseudo_cls_map(
        self, map_a, mask_a, wsp=None, shear_map_b=None, mask_b=None
    ):
        """Map-based pseudo-cl (thin wrapper, state -> primitive)."""
        return spv_pseudo_cl.get_pseudo_cls_map(
            map_a,
            mask_a,
            self.nside,
            self.binning,
            shear_map_b=shear_map_b,
            mask_b=mask_b,
            pol_factor=self.pol_factor,
            wsp=wsp,
            ell_step=self.ell_step,
            n_ell_bins=self.n_ell_bins,
            power=self.power,
        )

    def get_pseudo_cls_catalog(
        self, catalog, params, wsp=None, tomo_bin_a="all", tomo_bin_b="all"
    ):
        """Catalog-based pseudo-cl (thin wrapper, state -> primitive)."""
        return spv_pseudo_cl.get_pseudo_cls_catalog(
            catalog,
            params,
            self.nside,
            self.binning,
            tomo_bin_a=tomo_bin_a,
            tomo_bin_b=tomo_bin_b,
            pol_factor=self.pol_factor,
            wsp=wsp,
            ell_step=self.ell_step,
            n_ell_bins=self.n_ell_bins,
            power=self.power,
        )

    def read_redshift_distribution(self, ver, is_tomography):
        path_redshift_distr = self.cc[ver]["shear"]["redshift_path"]
        redshift_distribution = np.loadtxt(path_redshift_distr)
        z = redshift_distribution[:, 0]
        dndz = redshift_distribution[:, 1:]

        # Here it is assumed that the tomographic redshift distribution sum to the non-tomographic one and that the latter is normalised
        if not is_tomography:
            dndz = np.sum(dndz, axis=1)

        return z, dndz

    def get_fiducial_cl(self, ver, is_tomography):
        """Get a theory prediction for the angular power spectra (thin wrapper, state -> primitive)."""
        lmax = 2 * self.nside

        z, dndz = self.read_redshift_distribution(ver, is_tomography)

        fiducial_cl = spv_pseudo_cl.get_fiducial_cl(z, dndz, lmax, self.cosmo_params)

        # If non-tomographic, change the key to 'WallxWall'
        if not is_tomography:
            fiducial_cl = {"WallxWall": fiducial_cl["W1xW1"]}

        return fiducial_cl

    def _get_tomographic_bin(self, params, cat_gal, tomo_bin):
        """Extract tomographic bin from a given catalogue"""
        if tomo_bin == "all":
            return cat_gal
        else:
            tomo_bin_id = cat_gal[params["tomo_bin_col"]]
            mask = tomo_bin_id == tomo_bin
            return cat_gal[mask]

    def _output_path_pseudo_cl(self, ver, tomography=False):
        """Default path of the non-tomographic or tomographic SACC part."""
        suffix = "_tomo" if tomography else ""
        return self._output_path(f"pseudo_cl_{ver}{suffix}.sacc")

    def _output_path_pseudo_cl_cov(self, ver, method, tomography):
        is_tomo = "tomo" if tomography else "non_tomo"
        return self._output_path(
            "pseudo_cl",
            f"pseudo_cl_cov_{is_tomo}_{ver}_from_{method}_binning_{self.binning}_nbins_{self.n_ell_bins}.fits",
        )

    def _output_path_iNKA_block_cov(self, ver, tomo_bin_quad):
        bin_key_a1, bin_key_a2, bin_key_b1, bin_key_b2 = tomo_bin_quad
        return self._output_path(
            "pseudo_cl",
            f"iNKA_block_{ver}",
            f"pseudo_cl_cov_from_iNKA_tomo_bin_{bin_key_a1}_tomo_bin_{bin_key_a2}_tomo_bin_{bin_key_b1}_tomo_bin_{bin_key_b2}_{ver}_binning_{self.binning}_nbins_{self.n_ell_bins}.fits",
        )

    def _save_iNKA_covariance(self, covar, out_path):
        # covar_22_22 is indexed [ell, pol_a, ell, pol_b]; store each of the
        # 16 EE/EB/BE/BB cross-blocks as a named HDU (row-major pol order).
        # Append rather than construct from a list so astropy promotes the
        # first HDU to a PrimaryHDU on write.
        pols = ["EE", "EB", "BE", "BB"]
        hdu = fits.HDUList()
        for i, pa in enumerate(pols):
            for j, pb in enumerate(pols):
                hdu.append(fits.ImageHDU(covar[:, i, :, j], name=f"COVAR_{pa}_{pb}"))

        hdu.writeto(out_path, overwrite=True)

        return hdu

    def _merge_iNKA_covariance(self, ver, tomography):
        """
        Merge the iNKA covariance matrices for a given version to get the data vector covariance.
        """
        out_path = self._output_path_pseudo_cl_cov(
            ver, method="iNKA", tomography=tomography
        )

        if tomography:
            # Merge the tomographic covariance matrices
            tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)

            if tomo_bin_ids is None or tomo_bin_pairs is None:
                raise AssertionError(
                    f"Tomographic bin IDs of version {ver} is not available."
                )

            # Covariance blocks exist independently of measured spectra.
            a, b = tomo_bin_pairs[0]
            first_block = self._output_path_iNKA_block_cov(
                ver, tomo_bin_quad=(a, b, a, b)
            )
            with fits.open(first_block) as block_cov:
                n_ell = block_cov["COVAR_EE_EE"].data.shape[0]

            n_spectra = len(tomo_bin_pairs)
            block_indices = list(
                itertools.combinations_with_replacement(range(n_spectra), 2)
            )

            pols = ["EE", "EB", "BE", "BB"]
            covar = fits.HDUList()
            for pa in pols:
                for pb in pols:
                    full_cov = np.zeros((n_spectra * n_ell, n_spectra * n_ell))
                    for index_a, index_b in block_indices:
                        bin_key_a1, bin_key_a2 = tomo_bin_pairs[index_a]
                        bin_key_b1, bin_key_b2 = tomo_bin_pairs[index_b]

                        block_path = self._output_path_iNKA_block_cov(
                            ver,
                            tomo_bin_quad=(
                                bin_key_a1,
                                bin_key_a2,
                                bin_key_b1,
                                bin_key_b2,
                            ),
                        )
                        sl_a = slice(index_a * n_ell, (index_a + 1) * n_ell)
                        sl_b = slice(index_b * n_ell, (index_b + 1) * n_ell)

                        with fits.open(block_path) as block_cov:
                            full_cov[sl_a, sl_b] = block_cov[f"COVAR_{pa}_{pb}"].data
                            if index_a != index_b:
                                # Cov(P_b, Q_a) = Cov(Q_a, P_b).T.
                                full_cov[sl_b, sl_a] = block_cov[
                                    f"COVAR_{pb}_{pa}"
                                ].data.T

                    covar.append(fits.ImageHDU(full_cov, name=f"COVAR_{pa}_{pb}"))

        else:
            block_path = self._output_path_iNKA_block_cov(
                ver, tomo_bin_quad=("all", "all", "all", "all")
            )
            covar = fits.open(block_path)

        covar.writeto(out_path, overwrite=True)

        return covar
