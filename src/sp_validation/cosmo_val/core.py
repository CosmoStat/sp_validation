# %%
import copy
import itertools
import os
import re
from pathlib import Path

import colorama
import numpy as np
import yaml
from shear_psf_leakage import leakage, run_object, run_scale

from sp_validation.data_roots import load_yaml, localise

from .. import blinding, io, survey_record, theory
from ..b_modes import (
    _get_pte_from_scale_cut,
    covariance_label,
    find_conservative_scale_cut_key,
)
from ..response import calibrated_shear, sample_response
from ..sample import snapshot
from ..statistics import chi2_and_pte
from ..version import __version__
from .catalog_characterization import CatalogCharacterizationMixin
from .cosebis import CosebisMixin
from .pseudo_cl import PseudoClMixin
from .psf_systematics import PSFSystematicsMixin
from .pure_eb import PureEBMixin
from .real_space import RealSpaceMixin


class _LeakageScale(run_scale.LeakageScale):
    """``LeakageScale`` reading its catalogues through ``sp_validation.io``.

    ``entries`` holds the version's cat_config ``shear`` and ``star`` blocks.
    """

    entries = None

    def read_data(self, shear=True, psf=True):
        if shear:
            self.dat_shear = leakage.cut_data(
                io.open_entry(self.entries["shear"]),
                self._params["cut"],
                self._params["verbose"],
            )
        if psf:
            self.dat_PSF = self.handle_close_objects(
                io.open_entry(self.entries["star"])
            )


class _LeakageObject(run_object.LeakageObject):
    """``LeakageObject`` reading its catalogue through ``sp_validation.io``."""

    entries = None

    def read_data(self, selection=None):
        """Read the shear entry, keeping the rows ``selection`` marks.

        ``selection`` is an optional boolean array over the rows of
        ``io.open_entry(entries["shear"])``, in that order.
        """
        dat = io.open_entry(self.entries["shear"])
        if selection is not None:
            if len(selection) != len(dat):
                raise ValueError("Selection array has different length than catalogue")
            dat = dat[selection]
        self._dat = dat


# %%
BMODE_COLUMNS = {
    "xip_B": r"xi+B",
    "xim_B": r"xi-B",
    "combined": "Combined",
    "COSEBIS": "COSEBIS",
    "C_l_BB": "C_l^BB",
}


def print_bmode_summary(summary, fiducial_scale_cut, cov_methods=()):
    """Print the B-mode PTE table for ``{version: {statistic: pte}}``.

    Statistics absent from a row print as ``--``.
    """
    sc_label = f"[{fiducial_scale_cut[0]}-{fiducial_scale_cut[1]} arcmin]"
    sep = "\u2500" * 70
    header = f"{'Version':<28s}" + "".join(
        f"{label:>10s}" for label in BMODE_COLUMNS.values()
    )

    print(f"\nB-mode summary {sc_label}")
    print(sep)
    print(header)
    print(sep)
    for ver, row in summary.items():
        cells = "".join(
            f"{row[s]:>10.4f}" if s in row else f"{'--':>10s}" for s in BMODE_COLUMNS
        )
        print(f"{ver:<28s}{cells}")
    print(sep)
    if cov_methods:
        print(f"Covariance: {', '.join(sorted(cov_methods))}")
    print()


class CosmologyValidation(
    CosebisMixin,
    PureEBMixin,
    RealSpaceMixin,
    PSFSystematicsMixin,
    CatalogCharacterizationMixin,
    PseudoClMixin,
):
    """Framework for cosmic shear validation and systematics analysis.

    Handles two-point correlation function measurements, PSF systematics (rho/tau),
    pseudo-C_ell analysis, and covariance estimation for weak lensing surveys.
    Supports multiple catalog versions with automatic leakage-corrected variants.

    Parameters
    ----------
    versions : list of str
        Catalog version identifiers to analyze. Appending '_leak_corr' to a base
        version creates a virtual catalog using leakage-corrected ellipticity columns
        (e1_col_corrected/e2_col_corrected) from the base version configuration.
    catalog_config : str, default the repository's ``cosmo_val/cat_config.yaml``
        Path to catalog configuration YAML defining survey metadata, file paths,
        and analysis settings for each version.
    output_dir : str, optional
        Output directory. If None, the catalog config's paths.output.
    rho_tau_method : {'lsq', 'mcmc'}, default 'lsq'
        Fitting method for PSF leakage systematics parameters.
    cov_estimate_method : {'th', 'jk', 'sim'}, default 'th'
        Covariance estimation: 'th' for semi-analytic theory, 'jk' for jackknife,
        'sim' for a covariance measured on simulations.
    n_sim_cov : int, default 300
        Number of simulations the 'sim' rho/tau covariance was measured on.
        The covariance file does not record it; it sets the Hartlap debiasing
        of the inverse covariance in the PSF-leakage fits.
    compute_cov_rho : bool, default True
        Whether to compute covariance for rho statistics during PSF analysis.
    n_cov : int, default 100
        Number of realizations for covariance estimation when using theory method.
    theta_min : float, default 0.1
        Minimum angular separation in arcminutes for correlation function binning.
    theta_max : float, default 250
        Maximum angular separation in arcminutes for correlation function binning.
    nbins : int, default 20
        Number of angular bins for TreeCorr real-space correlation functions.
    b_target : float, default 0.01
        Maximum logarithmic-bin tolerance for full-sample means, with bin_slop
        capped at 1 per grid. Patched covariance passes use TreeCorr's default.
    var_method : {'jackknife', 'sample', 'bootstrap', 'marked_bootstrap'}, default 'jackknife'
        TreeCorr variance estimation method.
    npatch : int, default 20
        Number of spatial patches for jackknife variance estimation.
    quantile : float, default 0.1587
        Quantile for uncertainty bands in plots (default: 1-sigma ≈ 0.159).
    theta_min_plot : float, default 0.08
        Minimum angular scale for plotting (may differ from analysis cut).
    theta_max_plot : float, default 250
        Maximum angular scale for plotting.
    ylim_alpha : list of float, default [-0.005, 0.05]
        Y-axis limits for alpha systematic parameter plots.
    ylim_xi_sys_ratio : list of float, default [-0.02, 0.5]
        Y-axis limits for xi systematics ratio plots.
    nside : int, default 1024
        HEALPix resolution for pseudo-C_ell analysis and area computation.
    binning : {'powspace', 'linspace', 'logspace'}, default 'powspace'
        Ell binning scheme for pseudo-C_ell (powspace = ell^power spacing).
    power : float, default 0.5
        Exponent for power-law binning when binning='powspace'.
    n_ell_bins : int, default 32
        Number of ell bins for pseudo-C_ell analysis (used with binning='powspace').
    ell_step : int, default 10
        Bin width in ell for linear binning (used with binning='linear').
    pol_factor : int, default -1
        Apply polarization correction factor in pseudo-C_ell calculations.
    nrandom_cell : int, default 10
        Number of random realizations for C_ell error estimation.
    cell_seed : int, default 8192
        Seed for the random-rotation noise realizations in the pseudo-C_ell
        noise debiasing, making those realizations reproducible run-to-run.
    cosmo_params : dict, optional
        Cosmological parameters to pass to get_cosmo(). If None, uses Planck 2018.
    compute_tomography : bool, default False
        Whether to compute tomographic correlation functions and pseudo-C_ell.
    full_sample : {'every_calibrated_galaxy', 'union_of_bins'}
        The sample of every non-tomographic statistic of a version with
        tomographic bins (:func:`sp_validation.survey_record.select_full_sample`).
    force_run : bool, default False
        If True, forces re-computation of results even if cached outputs exist.

    Attributes
    ----------
    versions : list of str
        Validated catalog versions after processing _leak_corr variants.
    cc : dict
        Loaded catalog configuration with resolved absolute paths.
    catalog_config_path : Path
        Resolved path to the catalog configuration file.
    treecorr_config : dict
        Configuration dictionary passed to TreeCorr correlation objects.
    cosmo : pyccl.Cosmology
        Cosmology object for theory predictions.

    Notes
    -----
    - Path resolution: Relative paths in catalog config are resolved using each
      version's 'subdir' field as the base directory.
    - Virtual _leak_corr versions: These create deep copies of the base version
      config, swapping e1_col/e2_col with e1_col_corrected/e2_col_corrected.
    - TreeCorr cross_patch_weight: Automatically set to 'match' for jackknife,
      'simple' otherwise, following TreeCorr best practices.
    """

    @staticmethod
    def _split_seed_variant(version):
        """Return the base version and seed label if version encodes a seed."""
        if "_seed" not in version:
            return None, None
        base, seed_label = version.rsplit("_seed", 1)
        if not base or not seed_label.isdigit():
            return None, None
        return base, seed_label

    @staticmethod
    def _materialize_seed_path(
        base_cfg, seed_label, version, base_version, catalog_config
    ):
        """Render the seed-specific shear path using Python string formatting."""
        shear_cfg = base_cfg["shear"]
        template = shear_cfg.get("path_template")

        try:
            seed_value = int(seed_label)
        except ValueError as error:
            raise ValueError(
                f"Seed suffix for '{version}' is not numeric; cannot materialize path."
            ) from error

        format_context = {"seed": seed_value, "seed_label": seed_label}

        if template:
            try:
                escaped = re.sub(
                    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", r"${{\1}}", template
                )
                return escaped.format(**format_context)
            except KeyError as error:
                raise KeyError(
                    f"Missing placeholder '{error.args[0]}' in path_template for "
                    f"'{base_version}' while materializing '{version}'. Update "
                    f"{catalog_config}."
                ) from error
            except ValueError as error:
                raise ValueError(
                    f"Invalid format specification in path_template for '{base_version}' "
                    f"while materializing '{version}'."
                ) from error

        path = shear_cfg.get("path", "")
        token_start = path.rfind("seed")
        if token_start == -1:
            raise ValueError(
                f"Cannot materialize '{version}': '{base_version}' lacks a shear "
                f"path_template and its shear path '{path}' does not contain a 'seed' "
                f"token. Update {catalog_config}."
            )
        cursor = token_start + 4  # len("seed")
        if cursor < len(path) and not path[cursor].isdigit():
            cursor += 1
        digit_start = cursor
        while cursor < len(path) and path[cursor].isdigit():
            cursor += 1
        digit_end = cursor
        digits = path[digit_start:digit_end]
        if not digits:
            raise ValueError(
                f"Cannot materialize '{version}': shear path '{path}' for base version "
                f"'{base_version}' lacks digits after the seed token. Update "
                f"{catalog_config}."
            )

        template = f"{path[:digit_start]}{{seed_label}}{path[digit_end:]}"
        return template.format(**format_context)

    def __init__(
        self,
        versions,
        catalog_config=blinding.REPO_CAT_CONFIG,
        output_dir=None,
        rho_tau_method="lsq",
        cov_estimate_method="th",
        compute_cov_rho=True,
        n_cov=100,
        n_sim_cov=300,
        theta_min=0.1,
        theta_max=250,
        nbins=20,
        var_method="jackknife",
        npatch=20,
        quantile=0.1587,
        theta_min_plot=0.08,
        theta_max_plot=250,
        ylim_alpha=[-0.005, 0.05],
        ylim_xi_sys_ratio=[-0.02, 0.5],
        nside=1024,
        nside_mask=2048,
        binning="powspace",
        power=1 / 2,
        n_ell_bins=32,
        ell_step=10,
        pol_factor=-1,
        cell_method="catalog",
        noise_bias_method="analytic",
        fiducial_input_inka="coupled",
        nrandom_cell=10,
        cell_seed=8192,
        path_onecovariance=None,
        cosmo_params=None,
        compute_tomography=False,
        force_run=False,
        b_target=0.01,
        full_sample="every_calibrated_galaxy",
    ):
        self.b_target = b_target
        self.rho_tau_method = rho_tau_method
        self.cov_estimate_method = cov_estimate_method
        self.compute_cov_rho = compute_cov_rho
        self.n_cov = n_cov
        self.n_sim_cov = n_sim_cov
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.npatch = npatch
        self.nbins = nbins
        self.quantile = quantile
        self.theta_min_plot = theta_min_plot
        self.theta_max_plot = theta_max_plot
        self.ylim_alpha = ylim_alpha
        self.ylim_xi_sys_ratio = ylim_xi_sys_ratio
        # For pseudo-Cls
        self.nside = nside
        self.binning = binning
        self.power = power
        self.n_ell_bins = n_ell_bins
        self.ell_step = ell_step

        # bool is an int subclass: True would pass `in (-1, 1)` and mean "no flip"
        if isinstance(pol_factor, bool) or pol_factor not in (-1, 1):
            raise ValueError(f"pol_factor must be -1 or 1, got {pol_factor!r}")
        self.pol_factor = pol_factor

        self.nrandom_cell = nrandom_cell
        self.cell_seed = cell_seed
        self.cell_method = cell_method
        self.noise_bias_method = noise_bias_method
        self.fiducial_input_inka = fiducial_input_inka
        self.nside_mask = nside_mask
        self.path_onecovariance = path_onecovariance
        self.compute_tomography = compute_tomography
        self.force_run = force_run

        assert self.cell_method in ["map", "catalog"], (
            "cell_method must be 'map' or 'catalog'"
        )
        assert self.noise_bias_method in ["analytic", "randoms"], (
            "noise_bias_method must be 'analytic' or 'randoms'"
        )
        assert self.fiducial_input_inka in ["coupled", "decoupled"], (
            "fiducial_input_inka must be 'coupled' or 'decoupled'"
        )

        # Cosmology for theory predictions: normalize caller-supplied params
        # (defaulting to analysis_cosmology.json / Planck 2018 with logT_AGN=7.8)
        # and build the cached pyccl.Cosmology through sp_validation.theory.
        self.cosmo_params = theory.normalize_params(cosmo_params)
        self.cosmo = theory.cosmology(self.cosmo_params)

        self.treecorr_config = {
            "ra_units": "degrees",
            "dec_units": "degrees",
            "min_sep": theta_min,
            "max_sep": theta_max,
            "sep_units": "arcmin",
            "nbins": nbins,
            "var_method": var_method,
            "cross_patch_weight": "match" if var_method == "jackknife" else "simple",
            # min_top fixes TreeCorr's root-cell depth, which controls the pairs
            # bin_slop approximates. Its default depends on thread count and would
            # make ξ± depend on the machine; 6 is used on candide's 48/64-CPU nodes.
            "min_top": 6,
            # The CPUs this process may use; TreeCorr's own default is the
            # node's count, whatever share of it the job holds.
            "num_threads": len(os.sched_getaffinity(0)),
        }

        self.treecorr_config = self._binning()

        self.catalog_config_path = Path(catalog_config)
        self.cc = cc = load_yaml(self.catalog_config_path)
        # The config as written, before virtual versions and resolved paths:
        # what each catalogue's blind is checked against.
        self._config_as_read = copy.deepcopy(cc)

        def resolve_paths_for_version(ver):
            """Resolve relative paths for a version using its subdir."""
            subdir = Path(cc[ver]["subdir"])
            for section in cc[ver].values():
                if isinstance(section, dict) and "path" in section:
                    raw_path = str(section["path"])
                    path = Path(raw_path)
                    section["path"] = (
                        raw_path
                        if path.is_absolute() or raw_path.startswith(("${", "vos:"))
                        else str(subdir / path)
                    )
            # A psf block's mask config is a config file, not data: relative
            # to the catalogue config, not to subdir.
            psf = cc[ver].get("psf")
            if isinstance(psf, dict) and psf.get("mask_config"):
                psf["mask_config"] = str(
                    self.catalog_config_path.parent / psf["mask_config"]
                )
            # Inputs on a vos: root are fetched now, those of this version only.
            for key, value in cc[ver].items():
                if key not in ("subdir", "blind"):
                    cc[ver][key] = localise(value)
            # A catalogue built from another snapshot than its entry names
            # stops the run here, before anything is measured; and a catalogue
            # whose header carries a calibration record names its weight column.
            shear = cc[ver].get("shear")
            if isinstance(shear, dict):
                snapshot.check(shear)
                if "w_col" not in shear and "path" in shear:
                    record = io.read_record(shear["path"])
                    if record and "weights" in record:
                        shear["w_col"] = f"w_{record['weights']}"

        processed = set()
        if "nz" in cc:
            resolve_paths_for_version("nz")
            processed.add("nz")
        final_versions = []
        leak_suffix = "_leak_corr"

        def ensure_version_exists(ver):
            if ver in processed:
                return

            if ver in cc:
                resolve_paths_for_version(ver)
                processed.add(ver)
                return

            seed_base, seed_label = self._split_seed_variant(ver)

            if ver.endswith(leak_suffix):
                base_ver = ver[: -len(leak_suffix)]
                ensure_version_exists(base_ver)
                shear_cfg = cc[base_ver]["shear"]
                if (
                    "e1_col_corrected" not in shear_cfg
                    or "e2_col_corrected" not in shear_cfg
                ):
                    raise ValueError(
                        f"{base_ver} does not have e1_col_corrected/e2_col_corrected "
                        f"fields; cannot create {ver}"
                    )
                if ver not in cc:
                    cc[ver] = copy.deepcopy(cc[base_ver])
                    cc[ver]["shear"]["e1_col"] = shear_cfg["e1_col_corrected"]
                    cc[ver]["shear"]["e2_col"] = shear_cfg["e2_col_corrected"]
                resolve_paths_for_version(ver)
                processed.add(ver)
                return

            if seed_base is not None:
                ensure_version_exists(seed_base)
                if ver not in cc:
                    cc[ver] = copy.deepcopy(cc[seed_base])
                    seed_path = self._materialize_seed_path(
                        cc[seed_base],
                        seed_label,
                        ver,
                        seed_base,
                        catalog_config,
                    )
                    cc[ver]["shear"]["path"] = seed_path
                resolve_paths_for_version(ver)
                processed.add(ver)
                return

            raise KeyError(
                f"Version string {ver} not found in config file {catalog_config}"
            )

        for ver in versions:
            ensure_version_exists(ver)
            cc[ver] = survey_record.select_full_sample(cc[ver], full_sample)
            final_versions.append(ver)

        self.versions = final_versions

        if output_dir is not None:
            cc["paths"]["output"] = output_dir

        os.makedirs(cc["paths"]["output"], exist_ok=True)

        # B-mode results storage for summarize_bmodes()
        self._pure_eb_results = {}
        self._cosebis_results = {}
        # The sealed ξ± parts calculate_2pcf_version made, by (version, grid):
        # the ("all", "all") pair, and every tomographic bin pair.
        self.xi_parts = {}
        self.xi_tomo_parts = {}

    def _output_path(self, *parts):
        """Absolute path under the catalog config's output directory.

        Joins ``*parts`` onto ``self.cc["paths"]["output"]`` and absolutises
        the result, mirroring the ``os.path.abspath(f"{output}/...")`` pattern
        used throughout the mixins. A single ``parts`` string may contain
        ``/`` separators.
        """
        return os.path.abspath(os.path.join(self.cc["paths"]["output"], *parts))

    def sacc_nz(self, version, tomography=False):
        """``nz`` mapping ``{i: (z, nz_i)}`` for the SACC writers.

        Non-tomographic parts carry the ("all", "all") pair only, so the
        whole-survey n(z) of :meth:`get_redshift` is bin 0. With
        ``tomography``, bin ``i`` is column ``i + 1`` of the ``redshift_path``
        file (column 0 is z), one per tomographic bin.
        """
        if not tomography:
            return {0: tuple(self.get_redshift(version))}
        z, dndz = self.read_redshift_distribution(version, is_tomography=True)
        return {i: (z, dndz[:, i]) for i in range(dndz.shape[1])}

    def sacc_metadata(self, version):
        """Provenance metadata stored on every SACC part for ``version``."""
        return {
            "catalogue_version": version,
            "sp_validation_version": __version__,
            "npatch": self.npatch,
        }

    def get_redshift(self, version):
        """Load the whole-survey redshift distribution of a catalog version.

        The ``redshift_path`` file holds z in column 0 and one n(z) column per
        tomographic bin (a single column for a non-tomographic version); the
        whole-survey n(z) is their sum, as
        ``read_redshift_distribution(version, is_tomography=False)`` returns it.

        Parameters
        ----------
        version : str
            Catalog version identifier

        Returns
        -------
        z : ndarray
            Redshift values
        nz : ndarray
            n(z) probability density
        """
        return self.read_redshift_distribution(version, is_tomography=False)

    def _write_catalog_config(self):
        with self.catalog_config_path.open("w") as file:
            yaml.dump(self.cc, file, sort_keys=False)

    def color_reset(self):
        print(colorama.Fore.BLACK, end="")

    def _cprint(self, color, msg, end="\n"):
        """Print ``msg`` in ``color``, then restore the default foreground."""
        print(color + msg, end=end)
        self.color_reset()

    def print_blue(self, msg, end="\n"):
        self._cprint(colorama.Fore.BLUE, msg, end=end)

    def print_start(self, msg, end="\n"):
        print()
        self.print_blue(msg, end=end)

    def print_done(self, msg):
        self.print_blue(msg)

    def print_magenta(self, msg):
        self._cprint(colorama.Fore.MAGENTA, msg)

    def print_green(self, msg):
        self._cprint(colorama.Fore.GREEN, msg)

    def print_cyan(self, msg):
        self._cprint(colorama.Fore.CYAN, msg)

    def init_results(self, objectwise=False):
        # Branch is loop-invariant: pick the leakage class and its parameter
        # builder once, then apply per version.
        make_leakage, set_params = (
            (_LeakageObject, self.set_params_leakage_object)
            if objectwise
            else (_LeakageScale, self.set_params_leakage_scale)
        )

        results = {}
        for ver in self.versions:
            obj = results[ver] = make_leakage()
            obj.entries = self.cc[ver]
            obj._params.update(set_params(ver))
            obj.check_params()
            obj.prepare_output()

        return results

    @property
    def results(self):
        if not hasattr(self, "_results"):
            self._results = self.init_results(objectwise=False)
        return self._results

    @property
    def results_objectwise(self):
        if not hasattr(self, "_results_objectwise"):
            self._results_objectwise = self.init_results(objectwise=True)
        return self._results_objectwise

    def blind(self, version):
        """The blind every SACC this object writes for ``version`` is saved
        under, as the catalogue config declares it."""
        entry = version
        while entry not in self._config_as_read:
            base = re.sub(r"_leak_corr$", "", entry)
            if base == entry:
                base = self._split_seed_variant(entry)[0] or entry
            if base == entry:
                raise ValueError(f"no catalogue {version} in the catalogue config")
            entry = base
        catalogues = self._config_as_read
        return blinding.entry_blind(catalogues, entry)

    def basename(
        self,
        version,
        tomo_bin_a="all",
        tomo_bin_b=None,
        treecorr_config=None,
        npatch=None,
    ):
        cfg = treecorr_config or self.treecorr_config
        patches = npatch or self.npatch
        tomo_bin_a_str = f"tomo_bin_{tomo_bin_a}"
        tomo_bin_b_str = f"_tomo_bin_{tomo_bin_b}" if tomo_bin_b is not None else ""
        return (
            f"{version}_{tomo_bin_a_str}{tomo_bin_b_str}_minsep={cfg['min_sep']}"
            f"_maxsep={cfg['max_sep']}"
            f"_nbins={cfg['nbins']}"
            f"_npatch={patches}"
        )

    def _binning(self, min_sep=None, max_sep=None, nbins=None, **extra):
        """Means-pass TreeCorr config with min_sep/max_sep/nbins overridden.

        None falls back to the instance's treecorr_config value for that key;
        any further keys in `extra` override on top. The shared two-pass
        measurement removes ``bin_slop`` from the patched config, leaving
        TreeCorr's default for covariance and resampling products.
        """
        config = {
            **self.treecorr_config,
            "min_sep": min_sep or self.treecorr_config["min_sep"],
            "max_sep": max_sep or self.treecorr_config["max_sep"],
            "nbins": nbins or self.treecorr_config["nbins"],
            **extra,
        }
        bin_size = np.log(config["max_sep"] / config["min_sep"]) / config["nbins"]
        # This is the means tolerance; measure_with_patches drops it for the
        # patched covariance pass so TreeCorr uses its standard default there.
        config["bin_slop"] = extra.get("bin_slop", min(1, self.b_target / bin_size))
        return config

    def _read_shear_cols(self, ver, *keys):
        """Read shear-catalog columns by their config-key names.

        Each key in ``*keys`` (e.g. ``"e1_col"``, ``"w_col"``) is resolved to a
        column name via ``self.cc[ver]["shear"][key]`` and indexed out of
        ``self.results[ver].dat_shear``. Must be called inside a
        ``self.results[ver].temporarily_read_data()`` context, since it touches
        ``dat_shear`` directly.

        Returns one array per key (a bare array, not a 1-tuple, when a single
        key is requested). A column name ``one`` gives unit values, e.g.
        ``w_col: one`` for unweighted statistics.
        """
        dat = self.results[ver].dat_shear
        cols = tuple(
            (
                np.ones(len(dat))
                if self.cc[ver]["shear"][key] == "one"
                else dat[self.cc[ver]["shear"][key]]
            )
            for key in keys
        )
        return cols[0] if len(cols) == 1 else cols

    @staticmethod
    def _as_column_view(table, cols):
        """Read ``cols`` from a lazy table into a lightweight dict carrying ``.record``."""

        class _ColumnView(dict):
            pass

        view = _ColumnView(table.read(list(dict.fromkeys(cols))))
        view.record = getattr(table, "record", None)
        return view

    def _calibrated_g(self, ver, catalog, tomography=False):
        """Calibrated shear ``(g1, g2)`` of every row of ``catalog``.

        ``catalog`` maps the entry's column names to arrays: rows of the
        version's shear catalogue (carrying ``catalog.record`` when the
        catalogue embeds a calibration record). Each sample measured is
        calibrated with its own response and additive bias
        (:func:`sp_validation.response.calibrated_shear`). With
        ``tomography``, each tomographic bin (``tomo_bin_col`` equal to k > 0)
        is a sample, and a row in no bin has NaN shear. Without it, the sample
        is every row of ``catalog``, or, where the full sample is the union of
        the bins, each bin as with ``tomography``: every galaxy then has the
        same shear in both data vectors.
        """
        shear = self.cc[ver]["shear"]
        per_bin = tomography or survey_record.measures_union(shear)
        if hasattr(catalog, "read") and hasattr(catalog, "row_major"):
            need = [shear["e1_col"], shear["e2_col"]]
            if shear["w_col"] != "one":
                need.append(shear["w_col"])
            if per_bin:
                need.append(shear["tomo_bin_col"])
            if "R11" in shear and getattr(catalog, "record", None) is None:
                need.extend([shear["R11"], shear["R22"]])
            catalog = self._as_column_view(catalog, need)
        e = np.array([catalog[shear["e1_col"]], catalog[shear["e2_col"]]], float)
        w = (
            np.ones(e.shape[1])
            if shear["w_col"] == "one"
            else np.asarray(catalog[shear["w_col"]])
        )
        if not per_bin:
            return calibrated_shear(e, w, *self._responses(ver, catalog))
        tomo_bin = np.asarray(catalog[shear["tomo_bin_col"]])
        g = np.full_like(e, np.nan)
        for b in np.unique(tomo_bin[tomo_bin > 0]):
            rows = tomo_bin == b
            g[:, rows] = calibrated_shear(
                e[:, rows], w[rows], *self._responses(ver, catalog, b, rows)
            )
        return g

    def _responses(self, ver, catalog, tomo_bin="all", rows=slice(None)):
        """``(response, applied)`` of one sample: its own 2 × 2 response, and
        the one the catalogue's ``e1``, ``e2`` already carry.

        A catalogue with an embedded calibration record (``catalog.record``)
        takes both from it: ``applied`` is the whole sample's ``R``,
        ``response`` that of the sample (:func:`sp_validation.response.sample_response`).
        An entry with per-object ``R11``, ``R22`` columns takes their mean over
        the sample's ``rows`` of ``catalog``; any other its scalar ``R``. Their
        ``e1``, ``e2`` carry no response.
        """
        shear = self.cc[ver]["shear"]
        record = getattr(catalog, "record", None)
        if record is not None:
            column = None if tomo_bin == "all" else shear["tomo_bin_col"]
            return sample_response(record, column, tomo_bin), record["R"]
        if "R11" in shear:
            R = [np.mean(np.asarray(catalog[shear[k]])[rows]) for k in ("R11", "R22")]
            return np.diag(R), None
        return shear["R"] * np.eye(2), None

    @property
    def colors(self):
        return [self.cc[ver]["colour"] for ver in self.versions]

    def summarize_bmodes(self, fiducial_scale_cut=(12, 83), versions=None):
        """Print and return B-mode PTE summary across all statistics.

        Collects the PTEs of the non-tomographic ``("all", "all")`` pair from
        pure E/B, COSEBIs, and pseudo-Cl at the specified fiducial scale cut.
        Statistics that haven't been computed show '--'.

        Parameters
        ----------
        fiducial_scale_cut : tuple, optional
            (min_theta, max_theta) for extracting PTEs (default: (12, 83)).
        versions : list, optional
            Versions to summarize. Uses self.versions if None.

        Returns
        -------
        dict
            ``{version: {statistic: pte_value, ...}, ...}``
        """
        versions = versions or self.versions
        summary = {}
        cov_methods = set()
        pair = "tomo_bin_all_tomo_bin_all"

        for ver in versions:
            row = {}

            # Pure E/B PTEs from stored results
            pure_eb = self._pure_eb_results.get(ver, {}).get(pair)
            if pure_eb is not None:
                edges = (pure_eb["left_edges"], pure_eb["right_edges"])
                try:
                    for stat in ("xip_B", "xim_B", "combined"):
                        row[stat] = _get_pte_from_scale_cut(
                            pure_eb["pte_matrices"][stat], edges, fiducial_scale_cut
                        )
                except RuntimeError:
                    # The scale cut selects no bin of this grid.
                    pass
                cov_methods.add(covariance_label(pure_eb["npatch"]))

            # COSEBIs PTE from stored results
            cosebis = self._cosebis_results.get(ver, {}).get(pair)
            if cosebis is not None:
                if all(isinstance(k, tuple) for k in cosebis):
                    key = find_conservative_scale_cut_key(cosebis, fiducial_scale_cut)
                    row["COSEBIS"] = cosebis[key]["pte_B"]
                else:
                    row["COSEBIS"] = cosebis["pte_B"]

            # Pseudo-Cl BB PTE, once both the spectrum and its covariance are
            # loaded (_pseudo_cls is lazy; read it without triggering computation)
            pseudo_cl = getattr(self, "_pseudo_cls", {}).get(ver, {}).get(pair, {})
            if "pseudo_cl" in pseudo_cl and "cov" in pseudo_cl:
                cl_bb = pseudo_cl["pseudo_cl"]["BB"]
                cov_bb = pseudo_cl["cov"]["COVAR_BB_BB"].data
                _, _, row["C_l_BB"] = chi2_and_pte(cl_bb, cov_bb)
                cov_methods.add("Gaussian (NaMaster)")

            summary[ver] = row

        print_bmode_summary(summary, fiducial_scale_cut, cov_methods)
        return summary

    def _get_tomo_bins(self, version):
        """
        Return the tomo_bin_ids for a given version. If the version does not have tomography, return None.

        Returns
        -------
        tomo_bin_ids : list or None
            List of unique tomographic bin IDs for the version, or None if no tomography is available
        tomo_bin_pairs : list of tuples or None
            List of unique pairs of tomographic bin IDs (including self-pairs) for the version, or None if no tomography is available
        """
        shear = self.cc[version]["shear"]
        if "tomo_bin_col" in shear:
            cache = getattr(self, "_tomo_bins_cache", None)
            if cache is None:
                cache = self._tomo_bins_cache = {}
            key = (
                version,
                shear.get("path"),
                shear.get("tomo_bin_col"),
                shear.get("full_sample"),
            )
            cached = cache.get(key)
            if cached is not None:
                return cached
            self.print_cyan(
                f"Extracting tomography information from version {version}."
            )
            cat_gal = io.open_entry(shear)
            tomo_bin = cat_gal[shear["tomo_bin_col"]]
            tomo_bin_ids = np.unique(tomo_bin)
            tomo_bin_ids = tomo_bin_ids[
                tomo_bin_ids > 0
            ]  # Exclude zero or negative bins
            self.print_cyan(
                f"Found {len(tomo_bin_ids)} tomographic bins for version {version}: {tomo_bin_ids}."
            )

            tomo_bin_pairs = list(
                itertools.combinations_with_replacement(tomo_bin_ids, 2)
            )
            result = (tomo_bin_ids, tomo_bin_pairs)
            cache[key] = result
            return result
        else:
            self.print_cyan(f"Version {version} does not have tomography information.")
            return None, None

    def _get_tomo_bins_for_versions(self, versions, tomography):
        """
        Return a dictionary of tomo_bin_ids and tomo_bin_pairs for each version in versions.

        Parameters
        ----------
        versions : list of str
            List of catalog version identifiers
        tomography : bool
            If True, assumes tomography else returns the format for non-tomographic versions.

        Returns
        -------
        dict
            Dictionary with version as key and a dictionary containing 'ids' and 'pairs' as values.
            Example: {version1: {'ids': tomo_bin_ids1, 'pairs': tomo_bin_pairs1}, ...}
        """
        tomo_bins = {}
        for ver in versions:
            if tomography:
                tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)
            else:
                tomo_bin_ids, tomo_bin_pairs = ["all"], [("all", "all")]

            tomo_bins[ver] = {"ids": tomo_bin_ids, "pairs": tomo_bin_pairs}

        return tomo_bins
