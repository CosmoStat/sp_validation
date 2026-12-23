"""COSEBIs and pure-E/B correlation functions, from a concealed ξ± part.

Both are linear in ξ±, so they are derived from the integration-grid part and
never from a catalogue: the part's blind carries over, and the covariance is
the ξ± covariance through the same operator, across every bin pair. Snakemake's
``cv_cosebis`` and ``cv_pure_eb`` rules call :func:`cosebis` and
:func:`pure_eb`; a Lightcone recipe calls the command line:

    python -m sp_validation.cosmo_val.derived cosebis \\
        --xi <integration part> --covariance <OneCovariance matrix> \\
        --config cosmo_val/config/v2.0.0.yaml --options options.yaml \\
        --select integration_grid=log_1000_bins_0p08_300 \\
        --select cosebis_modes=modes_20_cut_12_83 --out cosebis.sacc

Every pair uses the same scale cut or reporting bins.
"""

import argparse
from pathlib import Path

import numpy as np

from .. import sacc_io
from ..b_modes import (
    calculate_eb_statistics,
    calculate_pure_eb_correlation,
    cosebis_operator,
    cosebis_scan_from_xi,
    find_conservative_scale_cut_key,
    log_bin_edges,
    pure_eb_operator,
    save_cosebis_results,
    save_pure_eb_results,
)
from . import recipe
from .derived_covariance import propagate, xi_covariance, xi_pairs
from .sacc_writers import cosebis_to_sacc, pure_eb_to_sacc


def _save(to_sacc, part, outputs, *args, covariance, out):
    nz = {i: sacc_io.get_nz(part, i) for pair, _ in outputs for i in pair}
    s = to_sacc(nz, part.metadata, outputs, *args, covariance=covariance)
    return sacc_io.save(s, out, derived_from=[part])


def _npz_paths(npz, pair, pairs):
    """Where one pair's diagnostics go: ``npz``, and with several pairs a file
    per pair beside it (``npz`` itself then holds the first pair)."""
    path = Path(npz)
    if len(pairs) == 1:
        return [path]
    own = path.with_name(f"{path.stem}_{pair[0]}_{pair[1]}{path.suffix}")
    return [own, path] if pair == pairs[0] else [own]


def cosebis(
    xi,
    covariance,
    out,
    *,
    integration,
    nmodes,
    scale_cuts,
    fiducial,
    blind=None,
    npz=None,
):
    """Write the COSEBIs of the ξ± part ``xi`` at the ``fiducial`` scale cut.

    ``covariance`` is the OneCovariance matrix on the part's grid (none: the
    part's own). ``integration`` gives the grid's ``min_sep``, ``max_sep`` and
    ``nbins``. With ``npz``, every cut of ``scale_cuts`` is computed and kept
    there. The E×B blocks of the covariance are zero, across pairs too.
    """
    part = sacc_io.load(xi, blind=blind)
    pairs = xi_pairs(part)
    # Read only after the declared blind has been checked.
    xis = [sacc_io.get_xi(part, pair, grid="integration") for pair in pairs]
    cov, npatch = xi_covariance(part, covariance)
    edges = log_bin_edges(
        integration["min_sep"], integration["max_sep"], integration["nbins"]
    )
    cuts = [tuple(cut) for cut in (scale_cuts if npz else [fiducial])]
    outputs, operators = [], []
    for pair, (theta, xip, xim) in zip(pairs, xis):
        rows = sacc_io.xi_correlation(part, pair, grid="integration")._rows
        results = cosebis_scan_from_xi(
            theta,
            xip,
            xim,
            cov[rows[:, None], rows],
            *edges,
            nmodes=nmodes,
            scale_cuts=cuts,
            npatch=npatch,
        )
        key = find_conservative_scale_cut_key(results, tuple(fiducial))
        outputs.append((pair, results[key]))
        if len(pairs) > 1:
            operators.append(cosebis_operator(theta, *edges, key, nmodes))
        for path in _npz_paths(npz, pair, pairs) if npz else ():
            save_cosebis_results(
                results, path, tuple(fiducial), edges, derived_from=[part]
            )
    if out is None:
        return None
    total = (
        outputs[0][1]["cov"]
        if len(pairs) == 1
        else propagate(operators, cov, cosebis=True)
    )
    return _save(cosebis_to_sacc, part, outputs, key, covariance=total, out=out)


def pure_eb(xi, covariance, out, *, integration, reporting, blind=None, npz=None):
    """Write the pure E, B and ambiguous modes of the ξ± part ``xi``.

    ``covariance`` and ``integration`` as for :func:`cosebis`; ``reporting``
    gives the ``min_sep``, ``max_sep`` and ``nbins`` of the bins the modes are
    averaged over. With ``npz``, the modes and their PTE for every scale cut
    are kept there.
    """
    part = sacc_io.load(xi, blind=blind)
    pairs = xi_pairs(part)
    views = [sacc_io.xi_correlation(part, pair, grid="integration") for pair in pairs]
    cov, npatch = xi_covariance(part, covariance)
    edges, bins = (
        np.geomspace(float(g["min_sep"]), float(g["max_sep"]), int(g["nbins"]) + 1)
        for g in (integration, reporting)
    )
    outputs, operators = [], []
    for pair, gg in zip(pairs, views):
        results = calculate_pure_eb_correlation(
            gg.meanr,
            gg.xip,
            gg.xim,
            gg.weight,
            edges,
            cov[gg._rows[:, None], gg._rows],
            bins,
            npatch=npatch,
        )
        if npz:
            results = calculate_eb_statistics(results)
        for path in _npz_paths(npz, pair, pairs) if npz else ():
            save_pure_eb_results(results, path, derived_from=[part])
        outputs.append((pair, results))
        if len(pairs) > 1:
            operators.append(pure_eb_operator(gg.weight, edges, bins)[0])
    if out is None:
        return None
    total = outputs[0][1]["cov"] if len(pairs) == 1 else propagate(operators, cov)
    return _save(pure_eb_to_sacc, part, outputs, covariance=total, out=out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("statistic", choices=("cosebis", "pure_eb"))
    parser.add_argument("--xi", required=True, help="the integration-grid ξ± part")
    parser.add_argument("--covariance", required=True, help="its OneCovariance matrix")
    recipe.add_settings_arguments(parser)
    parser.add_argument("--out", help="the SACC part to write")
    parser.add_argument("--npz", help="the multi-cut diagnostic .npz to write")
    args = parser.parse_args(argv)
    if not args.out and not args.npz:
        parser.error("provide --out and/or --npz")

    suite = recipe.suite(args)
    if args.statistic == "cosebis":
        cosebis(
            args.xi,
            args.covariance,
            args.out,
            integration=suite["integration"],
            nmodes=suite["cosebis"]["nmodes"],
            scale_cuts=suite["cosebis"]["scale_cuts"],
            fiducial=suite["fiducial_scale_cut"],
            npz=args.npz,
        )
    else:
        pure_eb(
            args.xi,
            args.covariance,
            args.out,
            integration=suite["integration"],
            reporting=dict(
                min_sep=suite["theta_min"],
                max_sep=suite["theta_max"],
                nbins=suite["nbins"],
            ),
            npz=args.npz,
        )


if __name__ == "__main__":
    main()
