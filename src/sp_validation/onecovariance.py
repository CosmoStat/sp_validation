"""OneCovariance: the analytic covariance of ξ± and 3×2pt (ξ±, γ_t, w(θ)).

:func:`prepare` writes the configuration of one run, :func:`run` executes it,
and :func:`read_list_covariance` maps OneCovariance's list output onto any
target row ordering (e.g. a DES Y6 FITS file or SACC vector).
The 3×2pt configuration layout and list-output converter follow Calum Murray's
``des_y6_redo`` covariance tooling (``covariance/make_config.py`` and
``covariance/convert_onecov.py``).

Snakemake's ``covariance_ini`` and ``covariance_run`` rules call :func:`prepare`
and :func:`run` as separate jobs; a Lightcone recipe calls the command line for
a tomographic sample:

    python -m sp_validation.onecovariance --code <OneCovariance checkout> \\
        --nz <nz_tomo.txt> --survey <survey_tomo.json> \\
        --footprint <footprint_tomo.fits> --pair-counts <pairs.json> \\
        --options options.yaml \\
        --select reporting_grid=log_20_bins_1_250 --grid reporting --out cov.dat

On the reporting grid the covariance has its Gaussian, non-Gaussian and
super-sample terms; on the integration grid, the Gaussian term alone. Shape
noise comes from the pair counts :mod:`sp_validation.pair_counts` measures on
the same grid, and theory is at the analysis cosmology. For cosmic shear alone,
the output is OneCovariance's dense matrix as text: all of ξ+, then all of ξ−,
each by bin pair, then by θ (:func:`sp_validation.cosmo_val.sacc_writers.onecov_xi_covariance`
reorders it to a SACC part).

The module's top level is standard library only: the host's Snakemake loads it
by path.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_INI = """\
[covariance terms]
gauss = True
split_gauss = {split_gauss}
nongauss = {nongauss}
ssc = {ssc}
sn_only = False

[observables]
cosmic_shear = {cosmic_shear}
est_shear = {est_shear}
clustering = {clustering}
{clust_obs}ggl = {ggl}
{ggl_obs}{extra_obs}
[output settings]
directory = {directory}
file = {filename}
style = {style}
{list_style}save_configs = False
corrmatrix_plot = False

{ell_section}[covTHETAspace settings]
{theta_section}xi_pp = True
xi_mm = True
theta_accuracy = 1e-3
integration_intervals = 400

[survey specs]
{survey_section}

{tabulated}[redshift]
{redshift_section}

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

{bias_section}[IA]
A_IA = {cosmology[IA][A_IA]}
eta_IA = {cosmology[IA][eta_IA]}
z_pivot_IA = {cosmology[IA][z_pivot_IA]}

[powspec evaluation]
non_linear_model = {cosmology[powspec evaluation][non_linear_model]}
HMCode_logT_AGN = {cosmology[powspec evaluation][HMCode_logT_AGN]}
log10k_bins = {powspec_log10k_bins}
log10k_min = {powspec_log10k_min}
log10k_max = {powspec_log10k_max}

{trispec_section}[hod]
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

_PROBE_MAP = {"gg": "wtheta", "gm": "gammat", "xip": "xip", "xim": "xim"}


def _fmt_seq(values):
    return ", ".join(repr(float(v)) for v in values)


def _link_file(target_dir, source_path):
    """Symlink ``source_path`` into ``target_dir`` and return its filename."""
    target_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source_path).absolute()
    dst = target_dir / src.name
    dst.unlink(missing_ok=True)
    dst.symlink_to(src)
    return src.name


def _write_bias_table(path, bias, z_max=3.0, n_z=301):
    """Write a constant-per-bin linear bias table ``z b1 ... bN`` for OneCovariance."""
    bias = [float(b) for b in bias]
    lines = ["# z " + " ".join(f"b{i + 1}" for i in range(len(bias))) + "\n"]
    for i in range(n_z):
        z = z_max * i / (n_z - 1)
        lines.append(f"{z:.6f} " + " ".join(f"{b:.8g}" for b in bias) + "\n")
    Path(path).write_text("".join(lines))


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
    cosmic_shear=True,
    clustering=False,
    ggl=False,
    cross_terms=None,
    split_gauss=False,
    ssc=None,
    style="matrix",
    est_shear="xi_pm",
    est_clust="w",
    est_ggl="gamma_t",
    n_e_clust=None,
    area_clust=None,
    area_ggl=None,
    mask_clust=None,
    mask_ggl=None,
    nz_clust=None,
    bias=None,
    bias_files=None,
    min_sep_clust=None,
    max_sep_clust=None,
    nbins_clust=None,
    limber=True,
    mult_shear_bias=None,
    npair_dir=None,
    npair_mm_file=None,
    npair_gm_file=None,
    npair_gg_file=None,
):
    """Write the configuration ``ini`` of a OneCovariance run that leaves its
    output beside it as ``filename``.

    For cosmic shear alone (``clustering=False, ggl=False``, the default),
    ``min_sep``/``max_sep`` (arcmin) and ``nbins`` define the logarithmic θ
    grid, ``n_e`` (arcmin⁻²) and ``sigma_e`` (per component) match the columns
    of ``nz``, ``area`` is in deg², ``cosmology`` is
    :func:`sp_validation.theory.onecovariance`'s sections, ``mask`` is a
    HEALPix footprint, and ``pair_counts`` is a JSON file written by
    :func:`sp_validation.pair_counts.measure`.

    For 3×2pt runs (``clustering=True`` and/or ``ggl=True``), supply
    ``n_e_clust`` (lens densities in arcmin⁻²), ``nz_clust`` (lens n(z) table),
    and either ``bias`` (per-bin linear biases, written to ``bias.ascii``) or
    ``bias_files`` (path to a OneCovariance bias file). Optional ``npair_dir``
    with ``npair_{mm,gm,gg}_file`` patterns passes geometry-corrected pair-count
    tables (as in Calum Murray's ``des_y6_redo/covariance/make_config.py``).
    """
    directory = Path(ini).parent
    directory.mkdir(parents=True, exist_ok=True)
    is_3x2pt = bool(clustering or ggl)
    if ssc is None:
        ssc = bool(non_gaussian)
    if cross_terms is None:
        cross_terms = is_3x2pt

    # Masks: OneCovariance writes multipole caches beside the mask file it reads,
    # so link masks into a local subdirectory of the run.
    mask_dir = ""
    mask_file_lensing = ""
    mask_file_clust = ""
    mask_file_ggl = ""
    if mask or mask_clust or mask_ggl:
        mask_dir = str(directory / "mask")
        if mask:
            mask_file_lensing = _link_file(directory / "mask", mask)
        if clustering:
            src_c = mask_clust or mask
            if src_c:
                mask_file_clust = _link_file(directory / "mask", src_c)
        if ggl:
            src_g = mask_ggl or mask
            if src_g:
                mask_file_ggl = _link_file(directory / "mask", src_g)

    # Survey specs
    survey_lines = []
    if mask_dir or not is_3x2pt:
        survey_lines.append(f"mask_directory = {mask_dir}")
        if clustering and mask_file_clust:
            survey_lines.append(f"mask_file_clust = {mask_file_clust}")
        if ggl and mask_file_ggl:
            survey_lines.append(f"mask_file_ggl = {mask_file_ggl}")
        if cosmic_shear or not is_3x2pt:
            survey_lines.append(f"mask_file_lensing = {mask_file_lensing}")
    if clustering:
        if n_e_clust is None:
            raise ValueError("n_e_clust is required when clustering=True")
        survey_lines.append(
            f"survey_area_clust_in_deg2 = {area if area_clust is None else area_clust}"
        )
        survey_lines.append(f"n_eff_clust = {_fmt_seq(n_e_clust)}")
    if ggl:
        survey_lines.append(
            f"survey_area_ggl_in_deg2 = {area if area_ggl is None else area_ggl}"
        )
        if not clustering and n_e_clust is not None:
            survey_lines.append(f"n_eff_clust = {_fmt_seq(n_e_clust)}")
    survey_lines.append(f"ellipticity_dispersion = {_fmt_seq(sigma_e)}")
    survey_lines.append(f"survey_area_lensing_in_deg2 = {area}")
    survey_lines.append(f"n_eff_lensing = {_fmt_seq(n_e)}")
    survey_section = "\n".join(survey_lines)

    # Tabulated pair counts
    tabulated = ""
    if npair_dir is not None:
        tab_lines = [
            "[tabulated inputs files]",
            f"npair_directory = {Path(npair_dir).absolute()}",
        ]
        if npair_mm_file or cosmic_shear:
            tab_lines.append(f"npair_mm_file = {npair_mm_file or 'npair_mm_??.ascii'}")
        if npair_gm_file or ggl:
            tab_lines.append(f"npair_gm_file = {npair_gm_file or 'npair_gm_??.ascii'}")
        if npair_gg_file or clustering:
            tab_lines.append(f"npair_gg_file = {npair_gg_file or 'npair_gg_??.ascii'}")
        tabulated = "\n".join(tab_lines) + "\n\n"
    elif pair_counts:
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
            f"npair_mm_file = {', '.join(names)}\n\n"
        )

    # Redshift distributions
    if is_3x2pt:
        if nz_clust is None:
            raise ValueError("nz_clust is required when clustering=True or ggl=True")
        nz_p, nzc_p = Path(nz).absolute(), Path(nz_clust).absolute()
        if nz_p.parent == nzc_p.parent:
            z_dir, z_lens, z_clust = nz_p.parent, nz_p.name, nzc_p.name
        else:
            z_dir = directory / "nz"
            z_lens = _link_file(z_dir, nz_p)
            z_clust = _link_file(z_dir, nzc_p)
        redshift_section = (
            f"z_directory = {z_dir}\n"
            f"zclust_file = {z_clust}\n"
            f"value_loc_in_clustbin = mid\n"
            f"zlens_file = {z_lens}\n"
            f"value_loc_in_lensbin = mid"
        )
    else:
        redshift_section = (
            f"zlens_directory = {Path(nz).parent}\n"
            f"zlens_file = {Path(nz).name}\n"
            f"value_loc_in_lensbin = mid"
        )

    # Galaxy bias section (3x2pt)
    bias_section = ""
    if is_3x2pt:
        if bias_files is not None:
            bpath = Path(bias_files).absolute()
        elif bias is not None:
            bpath = directory / "bias.ascii"
            _write_bias_table(bpath, bias)
        else:
            raise ValueError(
                "bias or bias_files is required when clustering=True or ggl=True"
            )
        bias_section = (
            "[bias]\n"
            "model = Tinker10\n"
            "bias_2h = 1.0\n"
            "mc_relation_cen = duffy08\n"
            "mc_relation_sat = duffy08\n"
            f"bias_files = {bpath}\n\n"
        )

    # Ell-space & theta-space & trispec sections
    if is_3x2pt:
        m_str = (
            _fmt_seq(mult_shear_bias)
            if mult_shear_bias is not None
            else ", ".join("0" for _ in n_e)
        )
        ell_section = (
            "[covELLspace settings]\n"
            "delta_z = 0.08\n"
            "tri_delta_z = 0.5\n"
            "integration_steps = 500\n"
            "nz_interpolation_polynom_order = 1\n"
            f"mult_shear_bias = {m_str}\n"
            "ell_max = 100000\n"
            "ell_bins = 500\n"
            "ell_min = 2\n"
            "ell_type = log\n"
            f"limber = {bool(limber)}\n\n"
        )
        theta_section = (
            f"theta_min_clustering = {min_sep if min_sep_clust is None else min_sep_clust}\n"
            f"theta_max_clustering = {max_sep if max_sep_clust is None else max_sep_clust}\n"
            f"theta_bins_clustering = {nbins if nbins_clust is None else nbins_clust}\n"
            "theta_type_clustering = log\n"
            f"theta_min_lensing = {min_sep}\n"
            f"theta_max_lensing = {max_sep}\n"
            f"theta_bins_lensing = {nbins}\n"
            "theta_type_lensing = log\n"
        )
        trispec_section = (
            "[trispec evaluation]\n"
            "log10k_bins = 100\n"
            "log10k_min = -3.49\n"
            "log10k_max = 2.0\n"
            "matter_klim = 0.001\n"
            "matter_mulim = 0.001\n"
            "small_k_damping_for1h = damped\n"
            "lower_calc_limit = 1e-200\n\n"
        )
        powspec_log10k_bins, powspec_log10k_min, powspec_log10k_max = 200, -3.49, 2.15
    else:
        ell_section = ""
        theta_section = (
            f"theta_min = {min_sep}\n"
            f"theta_max = {max_sep}\n"
            f"theta_bins = {nbins}\n"
            "theta_type = log\n"
        )
        trispec_section = ""
        powspec_log10k_bins, powspec_log10k_min, powspec_log10k_max = 300, -3.46, 3.15

    clust_obs = f"est_clust = {est_clust}\n" if clustering else ""
    ggl_obs = f"est_ggl = {est_ggl}\n" if ggl else ""
    extra_obs = (
        f"cstellar_mf = False\ncross_terms = {bool(cross_terms)}\n"
        "unbiased_clustering = False\n"
        if is_3x2pt
        else ""
    )
    list_style = (
        "list_style_spatial_first = True\n" if "list" in str(style).lower() else ""
    )

    Path(ini).write_text(
        _INI.format(
            split_gauss=bool(split_gauss),
            nongauss=bool(non_gaussian),
            ssc=bool(ssc),
            cosmic_shear=bool(cosmic_shear),
            est_shear=est_shear,
            clustering=bool(clustering),
            clust_obs=clust_obs,
            ggl=bool(ggl),
            ggl_obs=ggl_obs,
            extra_obs=extra_obs,
            directory=directory,
            filename=filename,
            style=style,
            list_style=list_style,
            ell_section=ell_section,
            theta_section=theta_section,
            survey_section=survey_section,
            tabulated=tabulated,
            redshift_section=redshift_section,
            bias_section=bias_section,
            cosmology=cosmology,
            powspec_log10k_bins=powspec_log10k_bins,
            powspec_log10k_min=powspec_log10k_min,
            powspec_log10k_max=powspec_log10k_max,
            trispec_section=trispec_section,
            num_cores=num_cores,
        )
    )


def read_list_covariance(list_path, row_map, *, n_rows=None, probe_map=None):
    """Read a OneCovariance ``covariance_list.dat`` into symmetric matrices
    indexed by ``row_map``.

    Modeled on Calum Murray's ``des_y6_redo/covariance/convert_onecov.py``.
    ``row_map`` maps ``(probe, bin1, bin2, angbin)`` (1-indexed tomographic
    bins, 0-indexed angular bin) to integer matrix row indices. ``probe`` uses
    ``probe_map`` (default ``{'gg': 'wtheta', 'gm': 'gammat', 'xip': 'xip',
    'xim': 'xim'}``).

    Returns ``{col: ndarray(N, N)}`` with ``col`` in
    ``('cov', 'covg', 'covng', 'covssc')`` for unsplit Gaussian output or
    ``('cov', 'gsva', 'gmix', 'gsn', 'covng', 'covssc')`` when
    ``split_gauss=True``. Raises ``ValueError`` if any row in ``0..N-1`` is
    left unfilled.
    """
    import numpy as np

    pmap = _PROBE_MAP if probe_map is None else probe_map
    obs_list, num_rows = [], []
    with open(list_path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            obs_list.append(parts[0])
            num_rows.append([float(x) for x in parts[1:]])
    if not obs_list:
        raise ValueError(f"no covariance rows found in {list_path}")
    obs = np.asarray(obs_list, dtype=str)
    num = np.asarray(num_rows, dtype=float)
    n_val = num.shape[1] - 8
    cols = {
        4: ("cov", "covg", "covng", "covssc"),
        6: ("cov", "gsva", "gmix", "gsn", "covng", "covssc"),
    }.get(n_val)
    if cols is None:
        raise ValueError(f"unexpected number of value columns ({n_val}) in {list_path}")

    th1, th2 = num[:, 0], num[:, 1]
    bins = np.rint(num[:, 4:8]).astype(int)

    pat = re.compile("|".join(sorted(pmap, key=len, reverse=True)))
    obs_probes = {}
    probe_thetas: dict[str, list[np.ndarray]] = {}
    for o in np.unique(obs):
        found = pat.findall(o)
        if len(found) != 2:
            raise ValueError(f"cannot parse probe pair from observable label {o!r}")
        pa, pb = pmap[found[0]], pmap[found[1]]
        obs_probes[o] = (pa, pb)
        idx = np.flatnonzero(obs == o)
        probe_thetas.setdefault(pa, []).append(th1[idx])
        probe_thetas.setdefault(pb, []).append(th2[idx])

    probe_grids = {
        probe: np.unique(np.concatenate(chunks))
        for probe, chunks in probe_thetas.items()
    }

    n = (max(row_map.values()) + 1) if n_rows is None else int(n_rows)
    row_i = np.full(len(obs), -1, dtype=int)
    row_j = np.full(len(obs), -1, dtype=int)
    for o, (pa, pb) in obs_probes.items():
        idx = np.flatnonzero(obs == o)
        a1 = np.searchsorted(probe_grids[pa], th1[idx])
        a2 = np.searchsorted(probe_grids[pb], th2[idx])
        for pos, k in enumerate(idx):
            row_i[k] = row_map.get(
                (pa, int(bins[k, 0]), int(bins[k, 1]), int(a1[pos])), -1
            )
            row_j[k] = row_map.get(
                (pb, int(bins[k, 2]), int(bins[k, 3]), int(a2[pos])), -1
            )

    ok = (row_i >= 0) & (row_j >= 0)
    out = {}
    for c_idx, name in enumerate(cols):
        mat = np.full((n, n), np.nan, dtype=float)
        vals = num[ok, 8 + c_idx]
        mat[row_i[ok], row_j[ok]] = vals
        mat[row_j[ok], row_i[ok]] = vals
        missing = int(np.isnan(mat).sum())
        if missing:
            raise ValueError(
                f"{name}: {missing} of {n * n} covariance entries unfilled from {list_path}"
            )
        out[name] = mat
    return out


def run(code, ini):
    """Run the OneCovariance checkout ``code`` on ``ini``, in its directory."""
    subprocess.run(
        [sys.executable, str(Path(code).absolute() / "covariance.py"), str(ini)],
        cwd=Path(ini).parent,
        check=True,
    )


def main(argv=None):
    from . import fetch, survey_record, theory
    from . import suite_recipe as recipe

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--code", required=True, help="OneCovariance: fetch manifest or checkout"
    )
    parser.add_argument("--nz", required=True, help="the n(z) file, a column per bin")
    parser.add_argument("--survey", required=True, help="the sample's survey_tomo.json")
    parser.add_argument("--footprint", required=True, help="its HEALPix footprint")
    parser.add_argument(
        "--pair-counts", required=True, help="its pair counts on the same grid"
    )
    recipe.add_settings_arguments(parser)
    parser.add_argument("--grid", choices=("reporting", "integration"), required=True)
    parser.add_argument("--out", required=True, help="the matrix to write")
    args = parser.parse_args(argv)

    grid = recipe.grid_settings(recipe.suite(args), args.grid)
    survey = survey_record.read_survey(
        {"cov_th": {"tomo": {"survey": args.survey, "mask": args.footprint}}},
        tomo=True,
    )
    with tempfile.TemporaryDirectory(prefix="onecovariance-") as tmp:
        ini = Path(tmp) / "covariance.ini"
        prepare(
            ini,
            filename="covariance.dat",
            non_gaussian=args.grid == "reporting",
            min_sep=grid["min_sep"],
            max_sep=grid["max_sep"],
            nbins=grid["nbins"],
            n_e=survey["n_e"],
            sigma_e=survey["sigma_e"],
            area=survey["A"],
            nz=Path(args.nz).resolve(),
            cosmology=theory.onecovariance(),
            mask=args.footprint,
            pair_counts=args.pair_counts,
            num_cores=int(os.environ.get("OMP_NUM_THREADS", 8)),
        )
        run(fetch.product(args.code), ini)
        shutil.move(Path(tmp) / "covariance.dat", args.out)


if __name__ == "__main__":
    main()
