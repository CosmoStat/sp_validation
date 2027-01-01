"""χ² and PTE of every B-mode null test of an assembled tomographic data vector.

    python -m sp_validation.cosmo_val.bmode_ptes <data vector .sacc> \\
        --config cosmo_val/config/v2.0.0.yaml --options options.yaml \\
        --select reporting_grid=log_20_bins_1_250 \\
        --select cosebis_modes=modes_20_cut_1_250 --out ptes.json

Both the data and the covariance are the file's. Each test is made per bin
pair and over all pairs jointly with their cross-covariance: Cℓ^BB, Cℓ^EB, the
COSEBIs B_n, and pure-mode ξ+^B, ξ−^B and both together inside the scale cut.

A χ² over many points does not see a small offset they share, so Cℓ^BB and
Cℓ^EB also get one amplitude, their covariance-weighted mean over the ℓ range,
for all pairs and for each group of pairs. ``--mocks`` gives the amplitudes'
distribution over an ensemble.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .. import sacc_io
from .. import suite_recipe as recipe
from ..b_modes import bins_from_scale_cut, log_bin_edges
from ..statistics import chi2_and_pte

# Test name -> the data types it takes, and whether the scale cut applies.
TESTS = {
    "cl_bb": ((sacc_io.CL_BB,), False),
    "cl_eb": ((sacc_io.CL_EB,), False),
    "cosebis_b": ((sacc_io.COSEBI_BB,), False),
    "xip_b": ((sacc_io.PURE_TYPES["xip_B"],), True),
    "xim_b": ((sacc_io.PURE_TYPES["xim_B"],), True),
    "xi_b": ((sacc_io.PURE_TYPES["xip_B"], sacc_io.PURE_TYPES["xim_B"]), True),
}

# Group of tomographic bin pairs -> the pairs in it, by one-based bins.
GROUPS = {
    "all": lambda i, j: True,
    "auto": lambda i, j: i == j,
    "low": lambda i, j: max(i, j) <= 2,
    "low_high": lambda i, j: min(i, j) <= 2 < max(i, j),
    "high": lambda i, j: min(i, j) > 2,
}


def _bins(pair):
    """One-based bin numbers of a pair of ``source_<i>`` tracers."""
    return tuple(int(t.removeprefix("source_")) + 1 for t in pair)


def amplitudes(s, ell_range, mocks=None):
    """``{group: {"cl_bb": …, "cl_eb": …}}``: the covariance-weighted mean of the
    bandpowers whose effective ℓ lies in ``ell_range``, over the pairs of each
    of :data:`GROUPS`, with its ``sigma`` and two-sided ``pte`` from the
    covariance.

    ``mocks`` is an array of data vectors (mock, row) in the row order of
    ``s``. The same weights applied to them give ``mocks``: the ``n`` of
    mocks, their ``mean`` and ``scatter``, and how many lie at or above the data.
    """
    cov = s.covariance.dense
    out = {}
    for group, member in GROUPS.items():
        for name in ("cl_bb", "cl_eb"):
            (dtype,), _ = TESTS[name]
            rows = np.array(
                [
                    i
                    for pair in s.get_tracer_combinations(dtype)
                    if member(*_bins(pair))
                    for i in s.indices(dtype, pair)
                    if ell_range[0] < s.data[i].tags["ell"] < ell_range[1]
                ],
                dtype=int,
            )
            if not len(rows):
                continue
            weight = np.linalg.solve(cov[np.ix_(rows, rows)], np.ones(len(rows)))
            sigma = weight.sum() ** -0.5
            weight /= weight.sum()
            value = weight @ s.mean[rows]
            found = out.setdefault(group, {})[name] = {
                "value": float(value),
                "sigma": float(sigma),
                "pte": float(2 * stats.norm.sf(abs(value) / sigma)),
            }
            if mocks is not None:
                drawn = mocks[:, rows] @ weight
                found["mocks"] = {
                    "n": len(drawn),
                    "mean": float(drawn.mean()),
                    "scatter": float(drawn.std(ddof=1)),
                    "at_or_above": int((drawn >= value).sum()),
                }
    return out


def ptes(s, reporting, scale_cut, ell_range, mocks=None):
    """``{"scale_cut", "pairs": {"1x1": {test: …}}, "joint": {test: …}}``, each
    test as its ``chi2``, ``dof`` and ``pte``, and the :func:`amplitudes` with
    their ``ell_range``.

    ``reporting`` is ``(min_sep, max_sep, nbins)`` of the reporting grid,
    whose bins inside ``scale_cut`` the pure-mode tests use.
    """
    cov = s.covariance.dense
    keep = slice(*bins_from_scale_cut(*log_bin_edges(*reporting), scale_cut))

    def test(rows):
        chi2, _, pte = chi2_and_pte(s.mean[rows], cov[np.ix_(rows, rows)])
        return {"chi2": float(chi2), "dof": len(rows), "pte": float(pte)}

    table = {
        "scale_cut": list(scale_cut),
        "pairs": {},
        "joint": {},
        "ell_range": list(ell_range),
        "amplitudes": amplitudes(s, ell_range, mocks),
    }
    for name, (types, cut) in TESTS.items():
        rows = {}
        for dtype in types:
            for pair in s.get_tracer_combinations(dtype):
                found = np.asarray(s.indices(dtype, pair))
                rows.setdefault(pair, []).append(found[keep] if cut else found)
        rows = {pair: np.concatenate(found) for pair, found in rows.items()}
        for pair, found in rows.items():
            label = "x".join(map(str, _bins(pair)))
            table["pairs"].setdefault(label, {})[name] = test(found)
        table["joint"][name] = test(np.concatenate(list(rows.values())))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_vector", help="the assembled .sacc")
    recipe.add_settings_arguments(parser)
    parser.add_argument(
        "--ell-range",
        nargs=2,
        type=float,
        default=(300, 1600),
        metavar=("MIN", "MAX"),
        help="effective ℓ of the bandpowers the amplitudes average",
    )
    parser.add_argument(
        "--mocks",
        help="an .npz whose ``mean`` holds the data vectors of a mock ensemble, "
        "rows ordered as the data vector's",
    )
    parser.add_argument("--out", required=True, help="the .json to write")
    args = parser.parse_args(argv)
    suite = recipe.suite(args)
    table = ptes(
        sacc_io.load(args.data_vector),
        (suite["theta_min"], suite["theta_max"], suite["nbins"]),
        suite["fiducial_scale_cut"],
        args.ell_range,
        np.load(args.mocks)["mean"] if args.mocks else None,
    )
    for name, result in table["joint"].items():
        print(
            f"{name}: χ² {result['chi2']:.1f}/{result['dof']}, PTE {result['pte']:.3f}"
        )
    for group, tests in table["amplitudes"].items():
        for name, a in tests.items():
            line = f"{name} mean, {group}: {a['value']:+.2e} ± {a['sigma']:.2e}"
            if "mocks" in a:
                m = a["mocks"]
                line += (
                    f"; {m['n']} mocks {m['mean']:+.2e}, scatter {m['scatter']:.2e}, "
                    f"{m['at_or_above']} at or above"
                )
            print(line)
    Path(args.out).write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
