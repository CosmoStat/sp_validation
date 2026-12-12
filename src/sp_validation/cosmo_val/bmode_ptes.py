"""χ² and PTE of every B-mode null test of an assembled tomographic data vector.

    python -m sp_validation.cosmo_val.bmode_ptes <data vector .sacc> \\
        --config cosmo_val/config/v2.0.0.yaml --options options.yaml \\
        --select reporting_grid=log_20_bins_1_250 \\
        --select cosebis_modes=modes_20_cut_12_83 --out ptes.json

Both the data and the covariance are the file's. Each test is made per bin
pair and over all pairs jointly with their cross-covariance: Cℓ^BB, Cℓ^EB, the
COSEBIs B_n, and pure-mode ξ+^B, ξ−^B and both together inside the scale cut.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import sacc_io
from ..b_modes import bins_from_scale_cut, log_bin_edges
from ..statistics import chi2_and_pte
from . import recipe

# Test name -> the data types it takes, and whether the scale cut applies.
TESTS = {
    "cl_bb": ((sacc_io.CL_BB,), False),
    "cl_eb": ((sacc_io.CL_EB,), False),
    "cosebis_b": ((sacc_io.COSEBI_BB,), False),
    "xip_b": ((sacc_io.PURE_TYPES["xip_B"],), True),
    "xim_b": ((sacc_io.PURE_TYPES["xim_B"],), True),
    "xi_b": ((sacc_io.PURE_TYPES["xip_B"], sacc_io.PURE_TYPES["xim_B"]), True),
}


def ptes(s, reporting, scale_cut):
    """``{"scale_cut", "pairs": {"1x1": {test: …}}, "joint": {test: …}}``, each
    test as its ``chi2``, ``dof`` and ``pte``.

    ``reporting`` is ``(min_sep, max_sep, nbins)`` of the reporting grid,
    whose bins inside ``scale_cut`` the pure-mode tests use.
    """
    cov = s.covariance.dense
    keep = slice(*bins_from_scale_cut(*log_bin_edges(*reporting), scale_cut))

    def test(rows):
        chi2, _, pte = chi2_and_pte(s.mean[rows], cov[np.ix_(rows, rows)])
        return {"chi2": float(chi2), "dof": len(rows), "pte": float(pte)}

    table = {"scale_cut": list(scale_cut), "pairs": {}, "joint": {}}
    for name, (types, cut) in TESTS.items():
        rows = {}
        for dtype in types:
            for pair in s.get_tracer_combinations(dtype):
                found = np.asarray(s.indices(dtype, pair))
                rows.setdefault(pair, []).append(found[keep] if cut else found)
        rows = {pair: np.concatenate(found) for pair, found in rows.items()}
        for pair, found in rows.items():
            label = "x".join(str(int(t.removeprefix("source_")) + 1) for t in pair)
            table["pairs"].setdefault(label, {})[name] = test(found)
        table["joint"][name] = test(np.concatenate(list(rows.values())))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_vector", help="the assembled .sacc")
    recipe.add_settings_arguments(parser)
    parser.add_argument("--out", required=True, help="the .json to write")
    args = parser.parse_args(argv)
    suite = recipe.suite(args)
    table = ptes(
        sacc_io.load(args.data_vector),
        (suite["theta_min"], suite["theta_max"], suite["nbins"]),
        suite["fiducial_scale_cut"],
    )
    for name, result in table["joint"].items():
        print(
            f"{name}: χ² {result['chi2']:.1f}/{result['dof']}, PTE {result['pte']:.3f}"
        )
    Path(args.out).write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
