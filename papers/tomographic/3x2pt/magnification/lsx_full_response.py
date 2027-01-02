#!/usr/bin/env python
"""The full magnification coefficient of the LSx v0.92 UNIONS lens bins and shells, combined from the committed JSONs.

    c = (5 s - 2)  +  2 gamma_w eta_refit  +  c_mig  +  c_type
- 5 s - 2 and gamma_w (the w-weighted fraction in the last 0.1 of ln sigma_z_norm below the cut, over the whole overlap): lsx_bin_slopes.py.
- eta_refit = c_sigma / (2 gamma) on the six refitted cells: the sigma-cut response measured by refitting the redshifts (lsx_zsel_response.py),
  divided by gamma on those same rows, unweighted as the refit counts are (gamma_check.py). Per cell first; the bin value is their mean and
  the error their standard error. The refit's own c_sigma is not used directly because those cells' gamma is not the overlap's (one cell,
  d015c0010, has half the others') and because the clustering counts are weighted.
- c_mig: z50 crossing shell edges, from the refit (all six cells together); c_type: TYPE != PSF (lsx_type_response.py, eps 0.1).
Shells use the same recipe with eta_refit of the bin they belong to (the per-shell refit statistics are too thin per cell).

    python lsx_full_response.py OUT.json
"""

import json
import math
import sys
from pathlib import Path

H = Path(__file__).parent
S, Z, T, D, G = (
    json.loads((H / f).read_text())
    for f in (
        "lsx_bin_slopes.json",
        "lsx_zsel_response.json",
        "lsx_type_response.json",
        "zsel_diag.json",
        "gamma_check.json",
    )
)


def main(out):
    res = dict(method=__doc__.split("\n\n")[0], bins={}, shells={})
    for k in range(1, 6):
        nm = f"L{k}"
        b, z, t, d, g = (
            S["bins_overlap"][nm],
            Z["bins"][nm],
            T["bins"][nm],
            D["bins"][nm],
            G[nm],
        )
        pc = d["c_sigma_per_cell"]
        etas = [pc[ck]["c_sigma"] / (2 * g["per_cell_unweighted"][ck]) for ck in pc]
        eta = sum(etas) / len(etas)
        eta_err = math.sqrt(
            sum((e - eta) ** 2 for e in etas) / (len(etas) - 1) / len(etas)
        )
        gw = b["gamma"]
        c_sig = 2 * gw * eta
        c = b["c_rlimit"] + c_sig + z["c_mig"] + t["c_type"]
        err = math.sqrt(
            b["c_stat"] ** 2
            + (2 * gw * eta_err) ** 2
            + t["c_type_err"] ** 2
            + z["c_z_err"] ** 2
        )
        res["bins"][nm] = dict(
            c=c,
            c_err=err,
            s=(c + 2) / 5,
            s_err=err / 5,
            c_rlimit=b["c_rlimit"],
            gamma_w=gw,
            eta=eta,
            eta_err=eta_err,
            eta_per_cell=dict(zip(pc, etas)),
            c_sigma=c_sig,
            c_mig=z["c_mig"],
            c_type=t["c_type"],
            c_count_slope=b["c"],
            change=c - b["c"],
            gamma_unweighted_overlap=g["overlap_unweighted"],
            gamma_unweighted_cells=g["cells_unweighted"],
            c_sigma_refit_cells=z["c_sigma"],
        )
    for sh in range(10):
        b, nm = S["shells_overlap"][str(sh)], f"L{sh // 2 + 1}"
        eta = res["bins"][nm]["eta"]
        c = (
            b["c_rlimit"]
            + 2 * b["gamma"] * eta
            + Z["shells"][str(sh)]["c_mig"]
            + T["shells"][str(sh)]["0.1"]
        )
        res["shells"][sh] = dict(
            c=c,
            c_rlimit=b["c_rlimit"],
            c_sigma=2 * b["gamma"] * eta,
            c_mig=Z["shells"][str(sh)]["c_mig"],
            c_type=T["shells"][str(sh)]["0.1"],
            c_count_slope=b["c"],
            change=c - b["c"],
        )
    Path(out).write_text(json.dumps(res, indent=1))
    for nm, r in res["bins"].items():
        print(
            f"{nm}: c {r['c']:+.3f} ± {r['c_err']:.3f} (count slope {r['c_count_slope']:+.3f}, change {r['change']:+.3f})  "
            f"eta {r['eta']:.2f} ± {r['eta_err']:.2f}  mig {r['c_mig']:+.3f}  type {r['c_type']:+.3f}"
        )
    for sh, r in res["shells"].items():
        print(
            f"shell {sh}: c {r['c']:+.3f} (count slope {r['c_count_slope']:+.3f}, change {r['change']:+.3f})"
        )


if __name__ == "__main__":
    main(sys.argv[1])
