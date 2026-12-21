"""OneCovariance: the analytic covariance of ξ±.

:func:`prepare` writes the configuration of one run and :func:`run` runs it.
Snakemake's ``covariance_ini`` and ``covariance_run`` rules do the two as
separate jobs; a Lightcone recipe calls the command line, for a tomographic
sample:

    python -m sp_validation.onecovariance --code <OneCovariance checkout> \\
        --nz <nz_tomo.txt> --survey <survey_tomo.json> \\
        --footprint <footprint_tomo.fits> --pair-counts <pairs.json> \\
        --options options.yaml \\
        --select reporting_grid=log_20_bins_1_250 --grid reporting --out cov.dat

On the reporting grid the covariance has its Gaussian, non-Gaussian and
super-sample terms; on the integration grid, the Gaussian term alone. Shape
noise comes from the pair counts :mod:`sp_validation.pair_counts` measures on
the same grid, and theory is at the analysis cosmology. The output is
OneCovariance's dense matrix as text: all of ξ+, then all of ξ−, each by bin
pair, then by θ (:func:`sp_validation.cosmo_val.sacc_writers.onecov_xi_covariance`
reorders it to a SACC part).

The module's top level is standard library only: the host's Snakemake loads it
by path.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_INI = """\
[covariance terms]
gauss = True
split_gauss = False
nongauss = {terms}
ssc = {terms}
sn_only = False

[observables]
cosmic_shear = True
est_shear = xi_pm
clustering = False
ggl = False

[output settings]
directory = {directory}
file = {filename}
style = matrix
save_configs = False
corrmatrix_plot = False

[covTHETAspace settings]
theta_min = {min_sep}
theta_max = {max_sep}
theta_bins = {nbins}
theta_type = log
xi_pp = True
xi_mm = True
theta_accuracy = 1e-3
integration_intervals = 400

[survey specs]
mask_directory = {mask_dir}
mask_file_lensing = {mask_file}
ellipticity_dispersion = {sigma_e}
survey_area_lensing_in_deg2 = {area}
n_eff_lensing = {n_e}

{tabulated}
[redshift]
zlens_directory = {nz_dir}
zlens_file = {nz_file}
value_loc_in_lensbin = mid

[cosmo]
sigma8 = {cosmology[cosmo][sigma8]}
h = {cosmology[cosmo][h]}
omega_m = {cosmology[cosmo][omega_m]}
omega_b = {cosmology[cosmo][omega_b]}
omega_de = {cosmology[cosmo][omega_de]}
w0 = {cosmology[cosmo][w0]}
wa = {cosmology[cosmo][wa]}
ns = {cosmology[cosmo][ns]}
neff = 3.046
m_nu = {cosmology[cosmo][m_nu]}
tcmb0 = 2.725

[IA]
A_IA = {cosmology[IA][A_IA]}
eta_IA = {cosmology[IA][eta_IA]}
z_pivot_IA = {cosmology[IA][z_pivot_IA]}

[powspec evaluation]
non_linear_model = {cosmology[powspec evaluation][non_linear_model]}
HMCode_logT_AGN = {cosmology[powspec evaluation][HMCode_logT_AGN]}
log10k_bins = 300
log10k_min = -3.46
log10k_max = 3.15

[hod]
model_mor_cen = double_powerlaw
model_mor_sat = double_powerlaw
dpow_logm0_cen = 10.51
dpow_logm1_cen = 11.38
dpow_a_cen = 7.096
dpow_b_cen = 0.2
dpow_norm_cen = 1.0
dpow_norm_sat = 0.56
model_scatter_cen = lognormal
model_scatter_sat = modschechter
logn_sigma_c_cen = 0.35
modsch_logmref_sat = 13.0
modsch_alpha_s_sat = -0.858
modsch_b_sat = -0.024, 1.149

[halomodel evaluation]
m_bins = 900
log10m_min = 6
log10m_max = 18
hmf_model = Tinker10
mdef_model = SOMean
mdef_params = overdensity, 200
disable_mass_conversion = True
delta_c = 1.686
transfer_model = CAMB
small_k_damping_for1h = damped

[misc]
num_cores = {num_cores}

"""


def prepare(
    ini,
    *,
    filename,
    non_gaussian,
    min_sep,
    max_sep,
    nbins,
    n_e,
    sigma_e,
    area,
    nz,
    cosmology,
    mask=None,
    pair_counts=None,
    num_cores=8,
):
    """Write the configuration ``ini`` of a run that leaves its matrix beside
    it as ``filename``.

    ``min_sep``/``max_sep`` (arcmin) and ``nbins`` are the logarithmic θ grid.
    ``n_e`` (arcmin⁻²) and ``sigma_e`` (per component) are lists with one entry
    per column of the n(z) file ``nz``; ``area`` is in deg². ``cosmology`` is
    :func:`sp_validation.theory.onecovariance`'s sections. ``mask`` is a
    HEALPix footprint; OneCovariance writes the mask's multipoles beside the
    file it reads, so it is given a link to it in the run's own directory.
    ``pair_counts`` is the file :func:`sp_validation.pair_counts.measure`
    wrote on this θ grid; without it the shape noise takes galaxies as uniform
    over ``area``.
    """
    directory = Path(ini).parent
    directory.mkdir(parents=True, exist_ok=True)
    mask_dir = mask_file = ""
    if mask:
        mask_dir, mask_file = directory / "mask", Path(mask).name
        mask_dir.mkdir(exist_ok=True)
        (mask_dir / mask_file).unlink(missing_ok=True)
        (mask_dir / mask_file).symlink_to(Path(mask).absolute())
    tabulated = ""
    if pair_counts:
        counts = json.loads(Path(pair_counts).read_text())
        names = []
        for pair in counts["pairs"]:
            names.append("pairs_{}-{}.dat".format(*pair["bins"]))
            rows = zip(counts["theta"], pair["effective"])
            (directory / names[-1]).write_text(
                "# theta_arcmin npair\n" + "".join(f"{t!r} {n!r}\n" for t, n in rows)
            )
        tabulated = (
            f"[tabulated inputs files]\nnpair_directory = {directory}\n"
            f"npair_mm_file = {', '.join(names)}\n"
        )
    Path(ini).write_text(
        _INI.format(
            terms=bool(non_gaussian),
            directory=directory,
            filename=filename,
            min_sep=min_sep,
            max_sep=max_sep,
            nbins=nbins,
            mask_dir=mask_dir,
            mask_file=mask_file,
            sigma_e=", ".join(repr(float(v)) for v in sigma_e),
            area=area,
            n_e=", ".join(repr(float(v)) for v in n_e),
            tabulated=tabulated,
            nz_dir=Path(nz).parent,
            nz_file=Path(nz).name,
            cosmology=cosmology,
            num_cores=num_cores,
        )
    )


def run(code, ini):
    """Run the OneCovariance checkout ``code`` on ``ini``, in its directory."""
    subprocess.run(
        [sys.executable, str(Path(code).absolute() / "covariance.py"), str(ini)],
        cwd=Path(ini).parent,
        check=True,
    )


def _sum_nz_if_needed(nz_path, tmp):
    """Return a 2-column n(z) path for a 1-bin run (summing bin columns if needed)."""
    import numpy as np

    table = np.loadtxt(nz_path)
    if table.ndim == 2 and table.shape[1] > 2:
        out = Path(tmp) / "nz_sum.txt"
        np.savetxt(
            out,
            np.column_stack([table[:, 0], table[:, 1:].sum(axis=1)]),
            header=f"z n(z): sum of the {table.shape[1] - 1} bins of {nz_path}",
        )
        return out
    return Path(nz_path).resolve()


def main(argv=None):
    from . import fetch, survey_record, theory
    from .cosmo_val import recipe
    from .cosmo_val.xi import grid_settings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--code", required=True, help="OneCovariance: fetch manifest or checkout"
    )
    parser.add_argument("--nz", required=True, help="the n(z) file, a column per bin")
    parser.add_argument("--survey", required=True, help="the sample's survey_tomo.json")
    parser.add_argument("--footprint", required=True, help="its HEALPix footprint")
    parser.add_argument(
        "--survey-full",
        help="full-sample survey.json (used with --full-sample every_calibrated_galaxy)",
    )
    parser.add_argument(
        "--footprint-full",
        help="full-sample footprint FITS (used with --full-sample every_calibrated_galaxy)",
    )
    parser.add_argument(
        "--full-sample",
        choices=("every_calibrated_galaxy", "union_of_bins"),
        help="compute a 1-bin full-sample covariance instead of tomographic",
    )
    parser.add_argument(
        "--pair-counts", required=True, help="its pair counts on the same grid"
    )
    recipe.add_settings_arguments(parser)
    parser.add_argument("--grid", choices=("reporting", "integration"), required=True)
    parser.add_argument("--out", required=True, help="the matrix to write")
    args = parser.parse_args(argv)

    grid = grid_settings(recipe.suite(args), args.grid)
    if args.full_sample == "every_calibrated_galaxy":
        survey_path = args.survey_full or args.survey
        footprint_path = args.footprint_full or args.footprint
        survey = survey_record.read_survey(
            {"cov_th": {"survey": survey_path}}, tomo=False
        )
        n_e = [survey["n_e"]]
        sigma_e = [survey["sigma_e"]]
    elif args.full_sample == "union_of_bins":
        footprint_path = args.footprint
        survey = survey_record.read_survey(
            {
                "shear": {"tomo_bin_col": "TOM_BIN_ID", "full_sample": "union_of_bins"},
                "cov_th": {"tomo": {"survey": args.survey, "mask": args.footprint}},
            },
            tomo=False,
        )
        n_e = [survey["n_e"]]
        sigma_e = [survey["sigma_e"]]
    else:
        footprint_path = args.footprint
        survey = survey_record.read_survey(
            {"cov_th": {"tomo": {"survey": args.survey, "mask": args.footprint}}},
            tomo=True,
        )
        n_e = survey["n_e"]
        sigma_e = survey["sigma_e"]

    with tempfile.TemporaryDirectory(prefix="onecovariance-") as tmp:
        nz_path = (
            _sum_nz_if_needed(args.nz, tmp)
            if args.full_sample
            else Path(args.nz).resolve()
        )
        ini = Path(tmp) / "covariance.ini"
        prepare(
            ini,
            filename="covariance.dat",
            non_gaussian=args.grid == "reporting",
            min_sep=grid["min_sep"],
            max_sep=grid["max_sep"],
            nbins=grid["nbins"],
            n_e=n_e,
            sigma_e=sigma_e,
            area=survey["A"],
            nz=nz_path,
            cosmology=theory.onecovariance(),
            mask=footprint_path,
            pair_counts=args.pair_counts,
            num_cores=int(os.environ.get("OMP_NUM_THREADS", 8)),
        )
        run(fetch.product(args.code), ini)
        shutil.move(Path(tmp) / "covariance.dat", args.out)


if __name__ == "__main__":
    main()
