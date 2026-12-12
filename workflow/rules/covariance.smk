# COSMOLOGY (the analysis cosmology) and theory defined in workflow/common.py
# cov_output(), covariance_dir(), covariance_base(), covariance_path() defined in Snakefile

# DEFAULT_MASK_SUFFIX defined in Snakefile


def get_footprint_path(version, tomo_suffix=""):
    """Healpix FITS footprint map OneCovariance reads as ``mask_file_lensing``.

    A tomographic covariance reads ``cov_th.tomo.mask`` when the entry has one:
    the binned sample can cover less sky than the whole catalogue (bins need
    photometry the whole sample does not). Otherwise the entry's ``mask``."""
    entry = catalogue_entry(version)
    tomo = entry.get("cov_th", {}).get("tomo", {}) if tomo_suffix else {}
    return tomo["mask"] if "mask" in tomo else entry["mask"]


# ---------------------------------------------------------------------------
# OneCovariance: real-space ξ± covariance for cosmic shear, optionally
# tomographic. Named by covariance_base() in common.py.
# ---------------------------------------------------------------------------

def get_onecov_cat_params(version, tomo_suffix=""):
    """OneCovariance survey parameters (sigma_e, n_e, area) of ``version``'s
    catalogue entry, as comma-separated strings with one entry per bin.

    Reads survey statistics through ``read_survey_params``: inline ``cov_th``
    (or ``cov_th.tomo``) when present, otherwise from the catalogue's HATS
    ``calibration`` header property or sibling ``survey.json`` /
    ``survey_tomo.json``. A tomographic covariance of an entry that declares
    ``shear.tomo_bin_col`` refuses single whole-sample values, which would
    stand in for every bin."""
    entry = catalogue_entry(version)
    survey = read_survey_params(version, tomo=bool(tomo_suffix))

    def per_bin(value):
        values = value if isinstance(value, (list, tuple)) else str(value).split(",")
        return [repr(float(v)) for v in values]

    # Both survey records / cov_th and OneCovariance use per-component dispersion.
    sigma_e, n_e = per_bin(survey["sigma_e"]), per_bin(survey["n_e"])
    if tomo_suffix and "tomo_bin_col" in entry["shear"] and len(n_e) == 1:
        raise ValueError(
            f"{version}: a tomographic covariance needs per-bin n_e and sigma_e "
            "in cov_th.tomo"
        )
    return ", ".join(sigma_e), ", ".join(n_e), survey["A"]


def onecov_nz_path(version, tomo_suffix=""):
    """The n(z) file OneCovariance reads for one covariance.

    The catalogue's own ``redshift_path`` for a tomographic covariance or a
    catalogue without tomographic bins; for a non-tomographic covariance of a
    catalogue that declares ``shear.tomo_bin_col``, the bin sum written by
    ``nz_bin_sum`` (the whole-sample n(z), as
    ``CosmologyValidation.get_redshift`` reads it)."""
    path = redshift_path(version)
    if tomo_suffix or "tomo_bin_col" not in catalogue_entry(version)["shear"]:
        return path
    return str(COSMO_VAL / "nz" / f"{version}_nz_bin_sum.txt")


rule nz_bin_sum:
    """Whole-sample n(z) of a multi-bin catalogue: z and the sum of its bins.

    The bins' columns must carry their relative weights (integrals summing to
    one, as the shear-weight fractions); a file whose every column integrates
    to one would weight the bins equally, and is refused."""
    input:
        lambda w: redshift_path(w.version),
    output:
        str(COSMO_VAL / "nz" / "{version}_nz_bin_sum.txt"),
    run:
        import numpy as np

        table = np.loadtxt(input[0])
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        integrals = trapezoid(table[:, 1:], table[:, 0], axis=0)
        if np.allclose(integrals, 1.0, atol=0.02):
            raise ValueError(
                f"{input[0]}: every bin's n(z) integrates to 1, so their sum "
                "would weight the bins equally; give each bin its weight fraction"
            )
        np.savetxt(
            output[0],
            np.column_stack([table[:, 0], table[:, 1:].sum(axis=1)]),
            header=f"z n(z): sum of the {table.shape[1] - 1} bins of {input[0]}",
        )


def _onecov_args(w):
    """covariance_base() arguments of one job, from its wildcards."""
    return (
        w.version, w.gaussian, w.min_sep, w.max_sep, w.nbins,
        w.mask_suffix, w.tomo_suffix,
    )


def _onecov_tool(key, default=None):
    """``config["tools"][key]``, read when a job runs rather than at parse time."""
    def lookup(w):
        value = config.get("tools", {}).get(key, default)
        if value is None:
            raise ValueError(f"Set tools.{key} in the workflow config to run OneCovariance.")
        return value
    return lookup


# Number of cores to use to execute OneCovariance
ONECOV_THREADS = 8


rule covariance_glass_mock:
    input:
        xi=expand(
            f"{GLASS_MOCK_DIR}/xi_glass_mock_{{seed:05d}}_4096_nbins=20.fits",
            seed=range(config["glass_mocks"]["seed_range"][0], config["glass_mocks"]["seed_range"][1] + 1),
        ),
        cl=expand(
            f"{GLASS_MOCK_DIR}/cl_glass_mock_{{seed:05d}}_4096.npy",
            seed=range(config["glass_mocks"]["seed_range"][0], config["glass_mocks"]["seed_range"][1] + 1),
        ),
    output:
        xi_covariance=f"results/covariance/{GLASS_MOCK_SUITE}/xi_covariance.npy",
        cl_covariance=f"results/covariance/{GLASS_MOCK_SUITE}/cl_covariance.npy",
        combined_covariance=f"results/covariance/{GLASS_MOCK_SUITE}/combined_covariance.npy",
        correlation_plot=f"results/covariance/{GLASS_MOCK_SUITE}/combined_correlation.png",
        xi_mean=f"results/covariance/{GLASS_MOCK_SUITE}/xi_mean.npy",
        cl_mean=f"results/covariance/{GLASS_MOCK_SUITE}/cl_mean.npy",
        combined_mean=f"results/covariance/{GLASS_MOCK_SUITE}/combined_mean.npy",
    script:
        "../scripts/compute_glass_mock_covariance.py"


rule generate_glass_mock_rhotau_samples:
    """Generate sampled tau statistics for glass mocks.

    Only tau is sampled; inference_prep_glass_mock uses real rho data.
    """
    input:
        cov_tau=cv_cov_tau(FIDUCIAL["mock_version"]),
        ref_tau=cv_tau_stats(FIDUCIAL["mock_version"]),
    output:
        tau="results/glass_mock_rhotau_samples/{mock_id}/tau_stats_sampled.fits",
    params:
        mock_id="{mock_id}",
        output_dir="results/glass_mock_rhotau_samples",
    threads: 1
    script:
        "../scripts/generate_glass_mock_rhotau_samples.py"


def pair_counts(w):
    """The measured pair counts a covariance takes its shape noise from: its own
    version's, or those of the version ``covariance.pair_counts_reference``
    names for it. None with ``covariance.shape_noise: analytic``."""
    settings = config["covariance"]
    mode = settings.get("shape_noise", "pair_counts")
    if mode == "analytic":
        return []
    if mode != "pair_counts":
        raise ValueError(f"covariance.shape_noise: {mode!r}")
    version = settings.get("pair_counts_reference", {}).get(w.version, w.version)
    return [str(COSMO_VAL / (
        f"{version}_pairs_minsep={w.min_sep}_maxsep={w.max_sep}"
        f"_nbins={w.nbins}{w.tomo_suffix}.json"
    ))]


rule covariance_pair_counts:
    """Weighted pair counts of every bin pair on one ξ± grid, from positions,
    weights and bin labels alone: no shapes, no blind."""
    input:
        catalog=get_shear_catalog,
    output:
        str(COSMO_VAL / (
            "{version}_pairs_minsep={min_sep}_maxsep={max_sep}"
            "_nbins={nbins}{tomo_suffix}.json"
        )),
    params:
        columns=lambda w: {
            **{
                key: catalogue_entry(w.version)["shear"][key]
                for key in ("ra_col", "dec_col", "w_col")
                + (
                    ("tomo_bin_col",)
                    if w.tomo_suffix
                    or catalogue_entry(w.version)["shear"].get("full_sample")
                    == "union_of_bins"
                    else ()
                )
                if key in catalogue_entry(w.version)["shear"]
            },
            **(
                {"union_of_bins": True}
                if (
                    not w.tomo_suffix
                    and catalogue_entry(w.version)["shear"].get("full_sample")
                    == "union_of_bins"
                )
                else {}
            ),
        },
    threads: 48
    resources:
        mem_mb=160000,
        disk_mb=20000,
        runtime=720,
    script:
        "../scripts/measure_pair_counts.py"


def onecov_run(w):
    """The arguments of ``onecovariance.prepare`` for one covariance job."""
    survey = get_onecov_cat_params(w.version, w.tomo_suffix)
    return dict(
        filename=covariance_base(*_onecov_args(w)) + ".dat",
        non_gaussian=w.gaussian == "ng",
        min_sep=w.min_sep,
        max_sep=w.max_sep,
        nbins=w.nbins,
        sigma_e=survey[0].split(", "),
        n_e=survey[1].split(", "),
        area=survey[2],
        nz=onecov_nz_path(w.version, w.tomo_suffix),
        cosmology=theory.onecovariance(COSMOLOGY),
        mask=(
            get_footprint_path(w.version, w.tomo_suffix)
            if w.mask_suffix == "_masked"
            else None
        ),
        pair_counts=next(iter(pair_counts(w)), None),
        num_cores=ONECOV_THREADS,
    )


rule covariance_ini:
    input:
        nz_file=lambda w: onecov_nz_path(w.version, w.tomo_suffix),
        survey=lambda w: (
            [p]
            if (p := survey_params_source(w.version, tomo=bool(w.tomo_suffix)))
            else []
        ),
        mask=lambda w: (
            [] if w.mask_suffix != "_masked"
            else [get_footprint_path(w.version, w.tomo_suffix)]
        ),
        pair_counts=pair_counts,
    output:
        cov_output(".ini"),
    params:
        run=onecov_run,
    run:
        onecovariance.prepare(output[0], **params.run)


rule covariance_run:
    """Run OneCovariance on its generated .ini, in the workflow container.

    The container image carries OneCovariance at ``/opt/OneCovariance`` and its
    dependencies; ``tools.onecov_executable`` overrides the checkout path when
    needed.
    """
    input:
        rules.covariance_ini.output,
    output:
        cov_output(".dat"),
    params:
        outdir=lambda w: covariance_dir(*_onecov_args(w)),
        onecov=_onecov_tool("onecov_executable", "/opt/OneCovariance/covariance.py"),
        python_executable=_onecov_tool("python_executable", "python"),
    threads: ONECOV_THREADS
    shell:
        """
        cd {params.outdir:q}
        {params.python_executable:q} {params.onecov:q} {input:q}
        """


rule covariance_plot:
    """Render the correlation matrix from cached OneCovariance output only."""
    input:
        matrix=cov_output(".dat"),
        plot_code=str(REPO_ROOT / "src/sp_validation/cosmo_val/diagnostic_plots.py"),
    output:
        figure=cov_output("_corr_plot.pdf"),
    script:
        "../scripts/covariance_plot.py"


def fiducial_covariance_outputs(mask_suffix="", tomo_suffix=""):
    """Return the covariance matrices for the fiducial version: non-Gaussian on
    the reporting grid, Gaussian on the integration grid."""
    ng_path = covariance_path(
        FIDUCIAL["version"], "ng",
        FIDUCIAL["min_sep"], FIDUCIAL["max_sep"], FIDUCIAL["nbins"],
        mask_suffix, tomo_suffix,
    )
    g_path = covariance_path(
        FIDUCIAL["version"], "g",
        FIDUCIAL["min_sep_int"], FIDUCIAL["max_sep_int"], FIDUCIAL["nbins_int"],
        mask_suffix, tomo_suffix,
    )
    return [ng_path, g_path]


rule covariance:
    input:
        fiducial_covariance_outputs(mask_suffix=DEFAULT_MASK_SUFFIX)


rule covariance_masked:
    input:
        fiducial_covariance_outputs(mask_suffix="_masked")


rule covariance_unmasked:
    input:
        fiducial_covariance_outputs(mask_suffix="")


rule covariance_tomo:
    input:
        fiducial_covariance_outputs(mask_suffix=DEFAULT_MASK_SUFFIX, tomo_suffix="_tomo")


ruleorder: covariance_ini > covariance_run > covariance

localrules:
    nz_bin_sum,
    covariance_ini,
    generate_glass_mock_rhotau_samples,
