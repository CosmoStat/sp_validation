#!/usr/bin/env python
"""Why the refitted sigma-cut response (lsx_zsel_response.json) differs from the count-slope estimate 2 gamma eta (lsx_bin_slopes.py, eta = 0.8).

On the refitted rows themselves, per UNIONS bin: gamma (fraction of the kappa = 0 sample in the last 0.1 in ln sigma_z_norm below the cut, / 0.1),
the per-galaxy eta = -d ln sigma_z_norm / d ln mu from the -kappa and +kappa refits (median and mean over the rows in that band), 2 gamma eta from
those, and c_sigma per cell (the cell-to-cell spread, which the patch bootstrap inside six cells does not see).

    python zsel_diag.py OUT_DIR OUT.json
"""

import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lsx_zsel_response import BINS, LSX, MASK, SZN_CUT, V2TAB, sample

DL = 0.1


def lnszn(f):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(
            (f.z84.to_numpy() - f.z16.to_numpy()) / 2 / (1 + f.z50.to_numpy())
        )


def main(out, path_out):
    cells = json.loads((Path(out) / "cells.json").read_text())["cells"]
    kp = 0.01
    tomo = hp.read_map(MASK, dtype=np.float32) > 0
    rpix = np.unique(
        pq.read_table(LSX / "LSx_v0.92_randoms_r2.parquet", columns=["pix256"])
        .column(0)
        .to_numpy()
    )
    rows = []
    for ck in cells:
        v2 = pd.read_parquet(
            V2TAB / f"{ck}.parquet",
            columns=["targetid", "ra", "dec", "list", "is_star_v4"],
        )
        F = {
            k: pd.read_parquet(Path(out) / "fits" / f"{ck}_k{k:+.3f}.parquet")
            for k in (-kp, 0.0, kp)
        }
        ra, dec = v2.ra.to_numpy(), v2.dec.to_numpy()
        keep = (
            ~v2.is_star_v4.to_numpy()
            & v2["list"].isin([0, 1, 4]).to_numpy()
            & np.isin(hp.ang2pix(256, ra, dec, lonlat=True), rpix)
            & tomo[hp.ang2pix(hp.npix2nside(len(tomo)), ra, dec, lonlat=True)]
        )
        S = {
            k: sample(
                f.z50.to_numpy(), f.z16.to_numpy(), f.z84.to_numpy(), f.z_ok.to_numpy()
            )
            for k, f in F.items()
        }
        L = {k: lnszn(f) for k, f in F.items()}
        rows.append(
            pd.DataFrame(
                dict(
                    ck=ck,
                    s0=S[0.0][0][keep],
                    sp=S[kp][0][keep],
                    sm=S[-kp][0][keep],
                    qp=S[kp][1][keep],
                    qm=S[-kp][1][keep],
                    l0=L[0.0][keep],
                    lp=L[kp][keep],
                    lm=L[-kp][keep],
                )
            )
        )
    A = pd.concat(rows, ignore_index=True)
    sig = (A.qp != A.qm).to_numpy()
    lc = np.log(SZN_CUT)
    res = dict(method=__doc__.split("\n\n")[0], bins={})
    for name, shells in BINS.items():
        a = A[np.isin(A.s0, shells)]
        band = (a.l0 > lc - DL) & (a.l0 <= lc)
        gamma = float(band.sum() / len(a) / DL)
        eta = -(a.lp - a.lm)[band] / (np.log(1 + 2 * kp) - np.log(1 - 2 * kp))
        percell = {}
        for ck, g in A.groupby("ck"):
            i0, ip, im = (np.isin(g[c], shells) for c in ("s0", "sp", "sm"))
            s = sig[g.index]
            percell[ck] = dict(
                c_sigma=float(((ip & s).sum() - (im & s).sum()) / (2 * kp) / i0.sum()),
                n0=int(i0.sum()),
            )
        cs = np.array([v["c_sigma"] for v in percell.values()])
        res["bins"][name] = dict(
            gamma=gamma,
            eta_median=float(np.nanmedian(eta)),
            eta_mean=float(np.nanmean(np.clip(eta, -5, 5))),
            two_gamma_eta_median=2 * gamma * float(np.nanmedian(eta)),
            two_gamma_eta_mean=2 * gamma * float(np.nanmean(np.clip(eta, -5, 5))),
            c_sigma_per_cell=percell,
            c_sigma_cell_std=float(cs.std(ddof=1)),
            c_sigma_cell_sem=float(cs.std(ddof=1) / np.sqrt(len(cs))),
        )
        b = res["bins"][name]
        print(
            f"{name}: gamma {gamma:.3f}  eta med {b['eta_median']:.3f} mean {b['eta_mean']:.3f}  2 gamma eta {b['two_gamma_eta_median']:.3f}"
            f"  c_sigma per cell {np.round(cs, 3)}  sem {b['c_sigma_cell_sem']:.3f}",
            flush=True,
        )
    Path(path_out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
