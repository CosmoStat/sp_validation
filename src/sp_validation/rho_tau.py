import contextlib
import gc
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.table import Table
from shear_psf_leakage.rho_tau_cov import CovTauTh
from shear_psf_leakage.rho_tau_stat import Catalogs, RhoStat, TauStat

from sp_validation import io, survey_record
from sp_validation.correlation import (
    measure_with_patches,
    measurement_matches,
    write_measurement_metadata,
)

# SquareRootScale lives in sp_validation.plots; re-exported here so that
# `from sp_validation.rho_tau import SquareRootScale` keeps working.
from sp_validation.plots import SquareRootScale  # noqa: F401
from sp_validation.statistics import jackknife_patch_centers


def _extract_xip(correlations):
    """Return flattened array of xip values from a list of correlations."""
    return np.array([corr.xip for corr in correlations]).flatten()


def _compute_stats_with_patches(
    handler, kind, catalog_id, filename, save_cov=False, means=None
):
    """Publish unpatched ρ/τ means with the patched variances and covariance.

    The handlers expose catalogue mappings and FITS tables, rather than their
    internal GG objects. The shared measurement mechanism uses the configured
    bin_slop for means and TreeCorr's default for the patched covariance pass.
    Cached means avoid repeating the full-sample pass across covariance draws.
    """
    catalogs = handler.catalogs.catalogs_dict
    config = handler._treecorr_config
    selected = {
        key: cat for key, cat in catalogs.items() if key.endswith(f"_{catalog_id}")
    }
    attribute = f"{kind}_stats"
    compute = getattr(handler, f"compute_{kind}_stats")

    def measure(cats, measurement_config):
        patched = any(cat.npatch > 1 for cat in cats.values())
        handler.catalogs.catalogs_dict = cats
        handler._treecorr_config = {
            **measurement_config,
            "var_method": measurement_config.get("var_method", "shot")
            if patched
            else "shot",
        }
        try:
            compute(
                catalog_id,
                filename,
                save_cov=save_cov and patched,
                func=_extract_xip if save_cov and patched else None,
                var_method="jackknife" if patched else "shot",
            )
            return getattr(handler, attribute).copy()
        finally:
            handler.catalogs.catalogs_dict = catalogs
            handler._treecorr_config = config

    means, patched = measure_with_patches(measure, selected, config, means=means)
    table = Table(patched)
    for name in table.colnames:
        if not name.startswith("var"):
            table[name] = means[name]
    setattr(handler, attribute, table)
    getattr(handler, f"save_{kind}_stats")(filename)
    getattr(handler, f"load_{kind}_stats")(filename)
    write_measurement_metadata(Path(handler.catalogs._output) / filename, config)
    return means


_SPL_IN_MEMORY_SUPPORTED = None


def _spl_accepts_tables():
    """Return True when both ``Catalogs.read_shear_cat`` and ``CovTauTh`` accept tables."""
    global _SPL_IN_MEMORY_SUPPORTED
    if _SPL_IN_MEMORY_SUPPORTED is None:
        try:
            import inspect

            probe = Table({"x": [0.0]})
            cat_ok = Catalogs().read_shear_cat(path_gal=probe, path_psf=None) is probe
            cov_src = inspect.getsource(CovTauTh.__init__)
            cov_ok = "PathLike" in cov_src and "path_gal" in cov_src
            _SPL_IN_MEMORY_SUPPORTED = bool(cat_ok and cov_ok)
        except Exception:
            _SPL_IN_MEMORY_SUPPORTED = False
    return _SPL_IN_MEMORY_SUPPORTED


class _CatalogueLoader:
    """Supply catalogues to the rho/tau readers without redundant disk I/O.

    When ``in_memory=True`` (used by the rho/tau drivers whenever the installed
    ``shear_psf_leakage`` accepts in-memory tables directly), columns are read
    in one streaming pass via :func:`sp_validation.io.read_entry_columns` and
    handed over as an astropy ``Table`` with zero temporary FITS writes. When
    ``in_memory=False``, a native HDU-1 FITS file passes through unchanged and
    any transformed/HATS/HDF5 catalogue stages to a temporary FITS file.
    """

    def __init__(self, info, params, shear=None, mask_gal=None, *, in_memory=False):
        self._info = info
        self._params = params
        self._shear = shear
        self._mask_gal = mask_gal
        self._in_memory = bool(in_memory)
        self._cache = {}
        self._temporary_directory = None

    def __enter__(self):
        if self._temporary_directory is not None:
            raise RuntimeError("catalogue loader is already open")
        if not self._in_memory:
            self._temporary_directory = TemporaryDirectory(
                prefix="sp-validation-rho-tau-"
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None
        self._cache.clear()

    def _columns(self, block):
        if block == "psf":
            keys = (
                "ra_PSF_col",
                "dec_PSF_col",
                "e1_PSF_col",
                "e2_PSF_col",
                "e1_star_col",
                "e2_star_col",
                "PSF_size",
                "star_size",
                "PSF_flag",
                "star_flag",
            )
        elif block == "shear":
            keys = ("ra_col", "dec_col", "w_col", "e1_col", "e2_col")
        else:
            raise KeyError(f"unknown rho/tau catalogue block {block!r}")

        columns = [self._params.get(key) for key in keys]
        if block == "psf":
            for psf_key, shear_key in (
                ("ra_PSF_col", "ra_col"),
                ("dec_PSF_col", "dec_col"),
            ):
                if self._params.get(psf_key) is None:
                    columns.append(self._params.get(shear_key))
            columns.extend(
                self._params.get(key)
                for key in (
                    "M_4_1_psf_col",
                    "M_4_2_psf_col",
                    "M_4_1_star_col",
                    "M_4_2_star_col",
                )
            )
        else:
            columns.extend(
                value
                for value in (self._params.get("R11"), self._params.get("R22"))
                if isinstance(value, str)
            )
        return tuple(dict.fromkeys(name for name in columns if name is not None))

    def __call__(self, block):
        if block not in self._cache:
            entry = self._info[block]
            calibrated = block == "shear" and self._shear is not None
            masked = block == "shear" and self._mask_gal is not None
            union = survey_record.measures_union(entry)
            if self._in_memory:
                cols = list(self._columns(block))
                if calibrated:
                    # e1/e2 are replaced by calibrated shear; skip reading raw ones
                    skip = {self._params["e1_col"], self._params["e2_col"]}
                    read_cols = [c for c in cols if c not in skip]
                else:
                    read_cols = cols
                data, _ = io.read_entry_columns(entry, read_cols)
                if masked:
                    data = {k: v[self._mask_gal] for k, v in data.items()}
                if calibrated:
                    g1, g2 = self._shear[0], self._shear[1]
                    if masked:
                        g1, g2 = g1[self._mask_gal], g2[self._mask_gal]
                    data[self._params["e1_col"]] = np.asarray(g1)
                    data[self._params["e2_col"]] = np.asarray(g2)
                for arr in data.values():
                    if getattr(arr, "flags", None) is not None and arr.flags.owndata:
                        arr.setflags(write=False)
                self._cache[block] = data
            else:
                with io.Catalogue(
                    entry["path"],
                    hdu=entry.get("hdu"),
                    column_map=entry.get("column_map"),
                ) as catalogue:
                    if (
                        catalogue.hdu == 1
                        and not catalogue.table().renames
                        and not calibrated
                        and not masked
                        and not union
                    ):
                        self._cache[block] = catalogue.path
                    else:
                        if self._temporary_directory is None:
                            raise RuntimeError(
                                "use the catalogue loader inside a with block"
                            )
                        table = catalogue.read(columns=self._columns(block))
                        if union:
                            table = table[
                                np.asarray(catalogue.table()[entry["tomo_bin_col"]]) > 0
                            ]
                        if masked:
                            table = table[self._mask_gal]
                        if calibrated:
                            table = Table(table, copy=False)
                            g1, g2 = self._shear[0], self._shear[1]
                            if masked:
                                g1, g2 = g1[self._mask_gal], g2[self._mask_gal]
                            table[self._params["e1_col"]] = g1
                            table[self._params["e2_col"]] = g2
                        output = Path(self._temporary_directory.name) / f"{block}.fits"
                        with fits.HDUList(
                            [fits.PrimaryHDU(), fits.BinTableHDU(data=table)]
                        ) as hdus:
                            hdus.writeto(output)
                        self._cache[block] = os.fspath(output)
        cached = self._cache[block]
        if self._in_memory and isinstance(cached, dict):
            return Table(cached, copy=False)
        return cached


def get_params_rho_tau(cat, calibrated=False):
    """Rho/tau parameters for one catalogue-config entry ``cat``.

    The jackknife patch count is the entry's ``patch_number``; a missing key
    raises ``KeyError``. ``calibrated``: the galaxy shear is handed over
    calibrated, so no per-object response is applied to it.
    """
    params = {"patch_number": cat["patch_number"]}
    params["ra_PSF_col"] = cat["psf"]["ra_col"]
    params["dec_PSF_col"] = cat["psf"]["dec_col"]
    params["e1_PSF_col"] = cat["psf"]["e1_PSF_col"]
    params["e2_PSF_col"] = cat["psf"]["e2_PSF_col"]
    params["e1_star_col"] = cat["psf"]["e1_star_col"]
    params["e2_star_col"] = cat["psf"]["e2_star_col"]
    params["PSF_size"] = cat["psf"]["PSF_size"]
    params["star_size"] = cat["psf"]["star_size"]
    params["PSF_flag"] = cat["psf"].get("PSF_flag")
    params["star_flag"] = cat["psf"].get("star_flag")
    params["ra_units"] = "deg"
    params["dec_units"] = "deg"

    params["ra_col"] = cat["shear"].get("ra_col", "RA")
    params["dec_col"] = cat["shear"].get("dec_col", "Dec")
    params["w_col"] = cat["shear"]["w_col"]
    params["e1_col"] = cat["shear"]["e1_col"]
    params["e2_col"] = cat["shear"]["e2_col"]
    params["tomo_bin_col"] = cat["shear"].get("tomo_bin_col")
    params["R11"] = None if calibrated else cat["shear"].get("R11")
    params["R22"] = None if calibrated else cat["shear"].get("R22")

    return params


def fiducial_xi_pm(z, nz, cosmo=None, theta_arcmin=None):
    """Blind-safe fiducial theory ``((theta, xi_plus), (theta, xi_minus))`` for ``CovTauTh``.

    Evaluates real-space ``xi_+`` and ``xi_-`` on ``theta_arcmin`` (default 200
    log-spaced points spanning ``[0.01, 1000.0]`` arcmin, matching
    ``CovTauTh``'s radial integration grid) via :func:`sp_validation.theory.xi_pm`.
    ``cosmo`` may be ``None`` (loads ``analysis_cosmology.json``), an
    :class:`~sp_validation.theory.AnalysisCosmology`, a flat parameter mapping,
    or a prebuilt ``pyccl.Cosmology``.
    """
    from collections.abc import Mapping

    from . import theory

    theta = (
        np.geomspace(1e-2, 1e3, 200)
        if theta_arcmin is None
        else np.asarray(theta_arcmin, dtype=float)
    )
    if cosmo is None or isinstance(cosmo, (theory.AnalysisCosmology, Mapping)):
        xi_plus, xi_minus = theory.xi_pm(cosmo, z, nz, theta)
    else:
        import pyccl as ccl

        ell = theory._ell()
        tracer = ccl.WeakLensingTracer(
            cosmo, dndz=(np.asarray(z, dtype=float), np.asarray(nz, dtype=float))
        )
        cl = ccl.angular_cl(cosmo, tracer, tracer, ell)
        theta_deg = theta / 60.0
        xi_plus = ccl.correlation(cosmo, ell=ell, C_ell=cl, theta=theta_deg, type="GG+")
        xi_minus = ccl.correlation(
            cosmo, ell=ell, C_ell=cl, theta=theta_deg, type="GG-"
        )
    return (theta, xi_plus), (theta, xi_minus)


def _load_whole_survey_nz(info):
    """Load ``(z, dndz)`` from ``info['shear']['redshift_path']`` (summed over bins)."""
    redshift_path = info.get("shear", {}).get("redshift_path")
    if not redshift_path:
        return None
    table = np.loadtxt(redshift_path)
    return table[:, 0], np.sum(table[:, 1:], axis=1)


def get_rho_tau_w_cov(
    config,
    version,
    treecorr_config,
    outdir,
    base_rho,
    base_tau,
    method,
    mask_star=None,
    mask_gal=None,
    cov_rho=False,
    ncov=100,
    shear=None,
    **kwargs,
):
    """Compute rho/tau statistics and, if requested, their covariance.

    ``shear`` is the galaxies' calibrated shear, as :class:`_CatalogueLoader`
    takes it.
    """
    if method == "th":
        params = get_params_rho_tau(config[version], calibrated=shear is not None)
        with _CatalogueLoader(
            config[version],
            params,
            shear,
            mask_gal=mask_gal,
            in_memory=_spl_accepts_tables(),
        ) as shared_loader:
            rho_stat_handler, tau_stat_handler = get_rho_tau(
                config,
                version,
                treecorr_config,
                outdir,
                base_rho,
                base_tau,
                cov_rho=cov_rho,
                mask_star=mask_star,
                mask_gal=mask_gal,
                shear=shear,
                _loader=shared_loader,
            )
            get_theory_cov(
                config,
                version,
                treecorr_config,
                outdir,
                base_tau,
                mask_star=mask_star,
                mask_gal=mask_gal,
                shear=shear,
                xi_plus=kwargs.get("xi_plus"),
                xi_minus=kwargs.get("xi_minus"),
                cosmo=kwargs.get("cosmo"),
                nz=kwargs.get("nz"),
                use_data_xi_pm=kwargs.get("use_data_xi_pm", False),
                match_rho_sky=kwargs.get("match_rho_sky", False),
                nside=kwargs.get("nside", 128),
                _loader=shared_loader,
            )
        return rho_stat_handler, tau_stat_handler
    elif method == "jk":
        npatch = kwargs.get("npatch", 100)
        return get_jackknife_cov(
            config,
            version,
            treecorr_config,
            outdir,
            base_rho,
            base_tau,
            npatch=npatch,
            ncov=ncov,
            mask_star=mask_star,
            mask_gal=mask_gal,
            shear=shear,
        )
    elif method == "sim":
        tau_cov_path = Path(outdir) / f"cov_tau_{base_tau}_th.npy"

        if tau_cov_path.exists():
            print(f"Found existing covariance at {tau_cov_path}")
            print(f"Computing rho/tau statistics for {version}")
            return get_rho_tau(
                config,
                version,
                treecorr_config,
                outdir,
                base_rho,
                base_tau,
                cov_rho=cov_rho,
                mask_star=mask_star,
                mask_gal=mask_gal,
                shear=shear,
            )
        else:
            raise ValueError(
                "Covariance from simulation not available. Please compute it first."
            )
    else:
        raise ValueError("Method must be either 'jk' or 'th' or 'sim'.")


def get_rho_tau(
    config,
    version,
    treecorr_config,
    outdir,
    base_rho,
    base_tau,
    mask_star=None,
    mask_gal=None,
    cov_rho=False,
    force_run=False,
    shear=None,
    *,
    _loader=None,
):
    """
    Compute rho and tau statistics for a given version of the catalogue.

    Parameters
    ----------
    config: dict
        Configuration file.
    version : str
        Version of the catalogue to use.
    treecorr_config : dict
        TreeCorr configuration (must include 'min_sep', 'max_sep', and 'nbins').
    outdir : str
        Output directory.
    base_rho : str
        Base name for the rho output files.
    base_tau : str
        Base name for the tau output files.
    mask_star : array-like, optional
        Boolean selection over the rows of the ``psf`` entry, in the order
        ``io.open_entry`` reads them. If None, no masking is applied.
    mask_gal : array-like, optional
        Boolean selection over the rows of the ``shear`` entry, in the order
        ``io.open_entry`` reads them. If None, no masking is applied.
    cov_rho : bool, optional
        If True, compute the covariance of rho statistics.
    force_run : bool, optional
        If True, force the computation even if output files already exist.
    shear : array-like, optional
        Calibrated shear (2, n) of the ``shear`` entry's rows, in the order
        ``io.open_entry`` reads them, used in place of its ``e1_col``,
        ``e2_col`` and response. If None, those columns are used as they are.
    """

    params = get_params_rho_tau(config[version], calibrated=shear is not None)

    print("Compute Rho and Tau statistics for the version: ", version)
    start_time = time.time()

    outdir_path = Path(outdir)
    rho_path = outdir_path / f"rho_stats_{base_rho}.fits"
    catalog_id = f"{base_rho}_jk" if cov_rho else base_rho
    cov_rho_path = outdir_path / f"cov_rho_{catalog_id}.npy" if cov_rho else None

    rho_stat_handler = RhoStat(
        output=outdir, treecorr_config=treecorr_config, verbose=True
    )

    # Pre-slice galaxy rows before handing the catalogue to shear_psf_leakage
    # so per-bin centring runs on the selected bin alone (avoiding NaNs from
    # unbinned rows and CosmoStat/shear_psf_leakage#52).
    loader_ctx = (
        contextlib.nullcontext(_loader)
        if _loader is not None
        else _CatalogueLoader(
            config[version],
            params,
            shear,
            mask_gal=mask_gal,
            in_memory=_spl_accepts_tables(),
        )
    )
    with loader_ctx as load:
        rho_stats_exists = measurement_matches(rho_path, treecorr_config)
        cov_exists = True if not cov_rho else cov_rho_path.exists()
        need_compute = (not rho_stats_exists) or (not cov_exists) or force_run

        if need_compute:
            rho_stat_handler.catalogs.set_params(params, outdir)
            rho_stat_handler.build_cat_to_compute_rho(
                load("psf"), catalog_id=catalog_id, mask=mask_star
            )

            _compute_stats_with_patches(
                rho_stat_handler, "rho", catalog_id, rho_path.name, save_cov=cov_rho
            )
            rho_stat_handler.load_rho_stats(rho_path.name)
        else:
            print(
                f"Skipping rho statistics computation, file {rho_path} already exists."
            )
            rho_stat_handler.load_rho_stats(rho_path.name)

        tau_path = outdir_path / f"tau_stats_{base_tau}.fits"
        tau_stat_handler = TauStat(
            catalogs=rho_stat_handler.catalogs,
            output=outdir,
            treecorr_config=treecorr_config,
            verbose=True,
        )

        if measurement_matches(tau_path, treecorr_config) and not force_run:
            print(
                f"Skipping tau statistics computation, file {tau_path} already exists."
            )
            tau_stat_handler.load_tau_stats(tau_path.name)
        else:
            tau_stat_handler.catalogs.set_params(params, outdir)

            # Build the different catalogs if necessary
            if f"psf_{version}" not in tau_stat_handler.catalogs.catalogs_dict:
                tau_stat_handler.build_cat_to_compute_tau(
                    load("psf"), cat_type="psf", catalog_id=version, mask=mask_star
                )

            # Build the catalog of galaxies. PSF was computed above
            tau_stat_handler.build_cat_to_compute_tau(
                load("shear"), cat_type="gal", catalog_id=version, mask=None
            )

            _compute_stats_with_patches(tau_stat_handler, "tau", version, tau_path.name)

    print(f"Time to compute rho and tau statistics: {time.time() - start_time:.2f} s")
    return rho_stat_handler, tau_stat_handler


def get_theory_cov(
    config,
    version,
    treecorr_config,
    outdir,
    base,
    mask_star=None,
    mask_gal=None,
    shear=None,
    *,
    xi_plus=None,
    xi_minus=None,
    cosmo=None,
    nz=None,
    use_data_xi_pm=False,
    match_rho_sky=False,
    nside=128,
    _loader=None,
):
    """
    Compute the semi-analytical Gaussian covariance of the tau statistics.

    Passes blind-safe fiducial theory ``xi_plus``/``xi_minus`` (computed from
    ``nz`` or ``config[version]["shear"]["redshift_path"]`` via
    :func:`fiducial_xi_pm` unless supplied directly) to ``CovTauTh`` so
    galaxy-galaxy shear correlations are never measured on blinded data. Pass
    ``use_data_xi_pm=True`` explicitly to measure ``xi_pm`` directly from the
    galaxy catalogue on unblinded or mock data. ``match_rho_sky=True`` weights
    star-side correlations and pair densities by ``n_gal / n_star`` at
    ``nside``.
    """
    params = get_params_rho_tau(config[version], calibrated=shear is not None)

    info = config[version]

    target_cov = Path(outdir) / f"cov_tau_{base}_th.npy"

    if target_cov.exists():
        print(f"Skipping covariance computation, file {target_cov} already exists.")
        return

    if (xi_plus is None) != (xi_minus is None):
        raise ValueError("Pass both xi_plus and xi_minus, or neither.")

    if xi_plus is None and not use_data_xi_pm:
        nz_pair = nz if nz is not None else _load_whole_survey_nz(info)
        if nz_pair is None:
            raise ValueError(
                f"{version}: get_theory_cov requires fiducial xi_plus/xi_minus, "
                "an n(z) via nz or shear.redshift_path, or explicit "
                "use_data_xi_pm=True for unblinded/mock catalogues."
            )
        xi_plus, xi_minus = fiducial_xi_pm(*nz_pair, cosmo=cosmo)

    cov_kwargs = {
        "mask_star": mask_star,
        "mask_gal": None,
        "match_rho_sky": match_rho_sky,
        "nside": nside,
    }
    if xi_plus is not None:
        cov_kwargs["xi_plus"] = xi_plus
        cov_kwargs["xi_minus"] = xi_minus
    elif use_data_xi_pm:
        cov_kwargs["use_data_xi_pm"] = True

    print("Computing the covariance matrix for the version: ", version)
    start_time = time.time()

    loader_ctx = (
        contextlib.nullcontext(_loader)
        if _loader is not None
        else _CatalogueLoader(
            info,
            params,
            shear,
            mask_gal=mask_gal,
            in_memory=_spl_accepts_tables(),
        )
    )
    with loader_ctx as load:
        cov_tau_th = CovTauTh(
            path_gal=load("shear"),
            path_psf=load("psf"),
            hdu_psf=1,
            treecorr_config=treecorr_config,
            params=params,
            **cov_kwargs,
        )

        elapsed = time.time() - start_time
        print(f"--- Rho/tau statistics for covariance computed in {elapsed:.2f}s ---")

        cov = cov_tau_th.build_cov()
        print(f"--- Covariance matrix assembled in {time.time() - start_time:.2f}s ---")
        target_cov.parent.mkdir(parents=True, exist_ok=True)
        np.save(target_cov, cov)
        print("Saved covariance matrix of version: ", version)
        del cov_tau_th
    gc.collect()
    return


def rho_cache_valid(rho_path, cov_rho_path, treecorr_config, force_run=False):
    """Whether a cached ρ measurement and its jackknife covariance can be reused.

    The ρ FITS must record the current means and patched configurations
    (:func:`~sp_validation.correlation.measurement_matches`); the PSF-only
    result is then shared by every source bin of a tomographic run.
    """
    return (
        not force_run
        and Path(cov_rho_path).exists()
        and measurement_matches(rho_path, treecorr_config)
    )


def get_jackknife_cov(
    config,
    version,
    treecorr_config,
    outdir,
    base_rho,
    base_tau,
    npatch,
    ncov=100,
    mask_star=None,
    mask_gal=None,
    force_run=False,
    shear=None,
    _loader=None,
):
    """
    Compute the covariance matrix of rho and tau-statistics using the jackknife method.
    Also compute rho and tau-statistics.
    """
    rho_filename = f"rho_stats_{base_rho}.fits"
    tau_filename = f"tau_stats_{base_tau}.fits"
    tau_cov_path = Path(outdir) / f"cov_tau_{base_tau}_jk.npy"

    if (
        tau_cov_path.exists()
        and (Path(outdir) / f"cov_rho_{base_rho}_jk.npy").exists()
        and measurement_matches(Path(outdir) / rho_filename, treecorr_config)
        and measurement_matches(Path(outdir) / tau_filename, treecorr_config)
        and not force_run
    ):
        print(f"Skipping covariance computation, file {tau_cov_path} already exists.")
        rho_stat_handler = RhoStat(
            output=outdir, treecorr_config=treecorr_config, verbose=False
        )

        tau_stat_handler = TauStat(
            catalogs=rho_stat_handler.catalogs,
            output=outdir,
            treecorr_config=treecorr_config,
            verbose=True,
        )

        rho_path = Path(outdir) / rho_filename
        tau_path = Path(outdir) / tau_filename
        if rho_path.exists() and not force_run:
            rho_stat_handler.load_rho_stats(rho_path.name)
        if tau_path.exists() and not force_run:
            tau_stat_handler.load_tau_stats(tau_path.name)
        return rho_stat_handler, tau_stat_handler

    params = get_params_rho_tau(config[version], calibrated=shear is not None)
    params["patch_number"] = npatch

    rho_stat_handler = RhoStat(
        output=outdir, treecorr_config=treecorr_config, verbose=False
    )

    rho_stat_handler.catalogs.set_params(params, outdir)

    tau_stat_handler = TauStat(
        catalogs=rho_stat_handler.catalogs,
        output=outdir,
        treecorr_config=treecorr_config,
        verbose=True,
    )

    tau_stat_handler.catalogs.set_params(params, outdir)

    rho_path = Path(outdir) / rho_filename
    cov_rho_path = Path(outdir) / f"cov_rho_{base_rho}_jk.npy"
    reuse_rho = rho_cache_valid(rho_path, cov_rho_path, treecorr_config, force_run)
    if reuse_rho:
        rho_stat_handler.load_rho_stats(rho_filename)
        cached_rho_cov = np.load(cov_rho_path)

    # shear_psf_leakage keys its catalogues by catalog_id and writes each
    # draw's covariance to cov_{rho,tau}_{catalog_id}.npy; base_tau names the
    # draws so that the bins of a tomographic run never share them.
    def catalog_id(i):
        return f"{base_tau}{i}"

    def chunks(i):
        return [
            os.path.join(outdir, f"cov_{kind}_{catalog_id(i)}.npy")
            for kind in ("rho", "tau")
        ]

    rho_means = tau_means = None
    loader_ctx = (
        contextlib.nullcontext(_loader)
        if _loader is not None
        else _CatalogueLoader(
            config[version],
            params,
            shear,
            mask_gal=mask_gal,
            in_memory=_spl_accepts_tables(),
        )
    )
    with loader_ctx as load:
        for i in range(ncov):
            if not all(os.path.exists(chunk) for chunk in chunks(i)):
                print(f"Computing rho-statistics for {version} (patch {i + 1}/{ncov})")

                if (
                    f"psf_{catalog_id(i)}"
                    not in rho_stat_handler.catalogs.catalogs_dict
                ):
                    # Build catalogues
                    rho_stat_handler.build_cat_to_compute_rho(
                        load("psf"), catalog_id=catalog_id(i), mask=mask_star
                    )

                    tau_stat_handler.catalogs.catalogs_dict = (
                        rho_stat_handler.catalogs.catalogs_dict
                    )

                catalogs = rho_stat_handler.catalogs
                centers = jackknife_patch_centers(
                    catalogs.catalogs_dict[f"psf_{catalog_id(i)}"],
                    catalogs._params["patch_number"],
                    seed=i,
                    init="kmeans++",
                )
                # Fresh catalogues keep TreeCorr's cached patches consistent with
                # this draw's shared star/galaxy layout.
                stars = catalogs.read_shear_cat(
                    path_gal=None, path_psf=load("psf"), hdu=1
                )
                for cat_type in ("psf", "psf_error", "psf_size_error"):
                    catalogs.build_catalog(
                        cat=stars,
                        cat_type=cat_type,
                        key=f"{cat_type}_{catalog_id(i)}",
                        patch_centers=centers,
                        mask=mask_star,
                    )
                tau_stat_handler.build_cat_to_compute_tau(
                    load("shear"),
                    cat_type="gal",
                    catalog_id=catalog_id(i),
                    mask=None,
                )

                # The PSF-only result is shared by every source bin.
                if reuse_rho:
                    np.save(chunks(i)[0], cached_rho_cov)
                else:
                    rho_means = _compute_stats_with_patches(
                        rho_stat_handler,
                        "rho",
                        catalog_id(i),
                        rho_filename,
                        save_cov=True,
                        means=rho_means,
                    )
                tau_means = _compute_stats_with_patches(
                    tau_stat_handler,
                    "tau",
                    catalog_id(i),
                    tau_filename,
                    save_cov=True,
                    means=tau_means,
                )

                # Update the keys in the dictionaries
                rho_dict = rho_stat_handler.catalogs.catalogs_dict
                tau_dict = tau_stat_handler.catalogs.catalogs_dict
                for prefix in ("psf", "psf_error", "psf_size_error"):
                    rho_dict[f"{prefix}_{catalog_id(i + 1)}"] = rho_dict.pop(
                        f"{prefix}_{catalog_id(i)}"
                    )
                tau_dict[f"gal_{catalog_id(i + 1)}"] = tau_dict.pop(
                    f"gal_{catalog_id(i)}"
                )

    cov_rho_loc, cov_tau_loc = (np.zeros_like(np.load(c)) for c in chunks(0))
    for i in range(ncov):
        rho_chunk, tau_chunk = chunks(i)
        cov_rho_loc += np.load(rho_chunk)
        cov_tau_loc += np.load(tau_chunk)
        os.remove(rho_chunk)
        os.remove(tau_chunk)

    cov_tau = cov_tau_loc / ncov
    cov_rho = cov_rho_loc / ncov

    tau_cov_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(tau_cov_path, cov_tau)

    cov_rho_path.parent.mkdir(parents=True, exist_ok=True)
    if not reuse_rho:
        np.save(cov_rho_path, cov_rho)

    return rho_stat_handler, tau_stat_handler


def get_samples(
    psf_fitter,
    base_rho,
    base_tau,
    cov_type="jk",
    apply_debias=None,
    sampler="emcee",
    nsamples=10000,
    nwalkers=124,
):
    """Return (alpha, beta, eta) samples using ``emcee`` or least squares.

    Parameters
    ----------
    psf_fitter : PSFFitter
        PSF fitter instance that provides ``load_*`` helpers.
    base_rho : str
        Precomputed basename (e.g. ``SP_v1.4_minsep=…``) used for rho-stat filenames.
    base_tau : str
        Precomputed basename (e.g. ``SP_v1.4_minsep=…``) used for tau-stat filenames.
    cov_type : str, optional
        Covariance label (``'jk'``, ``'th'``, or ``'sim'``). Defaults to ``'jk'``.
    apply_debias : int or None, optional
        Jackknife patch count used to debias samples. Disabled when ``None``.
    sampler : str, optional
        ``'emcee'`` for MCMC sampling, ``'lsq'`` for least squares
        (default ``'emcee'``).
    nsamples : int, optional
        Number of samples to draw (default ``10000``).
    nwalkers : int, optional
        Number of walkers for the MCMC run (default ``124``).
    """
    if sampler == "emcee":
        return get_samples_emcee(
            psf_fitter,
            base_rho,
            base_tau,
            cov_type=cov_type,
            apply_debias=apply_debias,
            nsamples=nsamples,
            nwalkers=nwalkers,
        )
    elif sampler == "lsq":
        return get_samples_lsq(
            psf_fitter,
            base_rho,
            base_tau,
            cov_type=cov_type,
            apply_debias=apply_debias,
            nsamples=nsamples,
        )
    else:
        raise ValueError("Sampler must be either 'emcee' or 'lsq'.")


def get_samples_emcee(
    psf_fitter,
    base_rho,
    base_tau,
    nwalkers=124,
    nsamples=10000,
    cov_type="jk",
    apply_debias=None,
):
    """Draw (alpha, beta, eta) samples using ``emcee`` and the tau covariance.

    Parameters
    ----------
    psf_fitter : PSFFitter
        PSF fitter instance managing rho/tau statistics and covariances.
    base_rho : str
        Precomputed basename for locating rho statistics/covariance files.
    base_tau : str
        Precomputed basename for locating tau statistics/covariance files.
    nwalkers : int, optional
        Number of walkers for the MCMC run (default ``124``).
    nsamples : int, optional
        Number of samples drawn per walker (default ``10000``).
    cov_type : str, optional
        Covariance label (``'jk'``/``'th'``/``'sim'``). Defaults to ``'jk'``.
    apply_debias : int or None, optional
        Jackknife patch count applied during debiasing. Disabled when ``None``.
    """
    # Load rho and tau stats
    psf_fitter.load_rho_stat(f"rho_stats_{base_rho}.fits")
    psf_fitter.load_tau_stat(f"tau_stats_{base_tau}.fits")

    # Check if the path exists (use base for cache key to account for different TreeCorr configs)
    base_sample = f"{base_tau}_sampler_emcee_cov_tau_type_{cov_type}"
    sample_file_path = psf_fitter.get_sample_path(base_sample)
    if os.path.exists(sample_file_path):
        print(f"Skipping sampling; {sample_file_path} exists.")
        flat_samples = psf_fitter.load_samples(base_sample)
        mcmc_result, q = psf_fitter.get_mcmc_from_samples(flat_samples)
        print(mcmc_result)
    # Or run MCMC
    else:
        print("MCMC sampling")
        cov_filename = f"cov_tau_{base_tau}_{cov_type}.npy"
        psf_fitter.load_covariance(cov_filename, cov_type="tau")

        debias_npatch = apply_debias if (apply_debias is not None) else None
        flat_samples, mcmc_result, q = psf_fitter.run_chain(
            nwalkers=nwalkers,
            nsamples=nsamples,
            npatch=debias_npatch,
            apply_debias=debias_npatch is not None,
            savefig="mcmc_samples_" + base_tau + ".png",
        )
        psf_fitter.save_samples(flat_samples, base_sample)
    return flat_samples, mcmc_result, q


def get_samples_lsq(
    psf_fitter,
    base_rho,
    base_tau,
    nsamples=10000,
    apply_debias=None,
    cov_type="jk",
):
    """Compute least-squares samples of (alpha, beta, eta) using the tau covariance.

    Parameters
    ----------
    psf_fitter : PSFFitter
        PSF fitter instance managing rho/tau statistics and covariances.
    base_rho : str
        Precomputed basename for locating rho statistics/covariance files.
    base_tau : str
        Precomputed basename for locating tau statistics/covariance files.
    apply_debias : int or None, optional
        Jackknife patch count applied during debiasing. Disabled when ``None``.
    cov_type : str, optional
        Covariance label (defaults to ``'jk'``).
    """
    # Load rho and tau stats
    psf_fitter.load_rho_stat(f"rho_stats_{base_rho}.fits")
    psf_fitter.load_tau_stat(f"tau_stats_{base_tau}.fits")

    base_sample = f"{base_tau}_sampler_lsq_cov_tau_type_{cov_type}"
    # Check if the path exists (use base for cache key to account for different TreeCorr configs)
    sample_file_path = psf_fitter.get_sample_path(base_sample)
    if os.path.exists(sample_file_path):
        print(f"Skipping sampling; {sample_file_path} exists.")
        flat_samples = psf_fitter.load_samples(base_sample)
        mcmc_result, q = psf_fitter.get_mcmc_from_samples(flat_samples)
        print(mcmc_result)
    # Or run MCMC
    else:
        print("Least square sampling")
        tau_covariance = f"cov_tau_{base_tau}_{cov_type}.npy"
        rho_covariance = f"cov_rho_{base_rho}_jk.npy"
        psf_fitter.load_covariance(tau_covariance, cov_type="tau")
        psf_fitter.load_covariance(rho_covariance, cov_type="rho")
        debias_npatch = apply_debias if (apply_debias is not None) else None
        flat_samples, mcmc_result, q = psf_fitter.get_least_squares_params_samples(
            npatch=debias_npatch,
            apply_debias=(debias_npatch is not None),
            n_samples=nsamples,
        )
        psf_fitter.save_samples(flat_samples, base_sample)
    return flat_samples, mcmc_result, q
