#!/usr/bin/env python
"""Where the gap between the refitted sigma-cut response and the count-slope 2 gamma eta comes from: gamma per UNIONS bin from the release's
sigma_z_norm, weighted by w (as lsx_bin_slopes.py) and unweighted (as the refit counts), over the whole overlap and over the six refitted cells.

    python gamma_check.py ZSEL_DIR OUT.json
"""

import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lsx_bin_slopes import BINS, LSX, MASK, SZN_CUT

DL = 0.1


def gamma(lsz, w):
    return float(
        w[(lsz > np.log(SZN_CUT) - DL) & (lsz <= np.log(SZN_CUT))].sum() / w.sum() / DL
    )


def main(zdir, out):
    wt = (
        pq.read_table(
            LSX / "LSx_v0.92_weights_r2.parquet",
            columns=["targetid", "region", "shell", "w"],
        )
        .to_pandas()
        .sort_values("targetid")
    )
    ids = wt.targetid.to_numpy()
    pf = pq.ParquetFile(LSX / "LSx_v0.92.parquet")
    parts = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(
            g, columns=["targetid", "ra", "dec", "sigma_z_norm"]
        ).to_pandas()
        j = np.clip(np.searchsorted(ids, t.targetid.to_numpy()), 0, len(ids) - 1)
        parts.append(t[ids[j] == t.targetid.to_numpy()])
    cat = pd.concat(parts).merge(wt, on="targetid")
    tomo = hp.read_map(MASK, dtype=np.float32) > 0
    cat = cat[
        tomo[
            hp.ang2pix(
                hp.npix2nside(len(tomo)),
                cat.ra.to_numpy(),
                cat.dec.to_numpy(),
                lonlat=True,
            )
        ]
    ]
    cells = json.loads((Path(zdir) / "cells.json").read_text())["cells"]
    cid = {
        ck: pd.read_parquet(
            Path(zdir) / "fits" / f"{ck}_k+0.000.parquet", columns=["targetid"]
        ).targetid.to_numpy()
        for ck in cells
    }
    res = {}
    for name, shells in BINS.items():
        a = cat[cat.shell.isin(shells)]
        lsz, w = np.log(a.sigma_z_norm.to_numpy()), a.w.to_numpy()
        r = dict(
            overlap_weighted=gamma(lsz, w),
            overlap_unweighted=gamma(lsz, np.ones_like(w)),
        )
        for reg in (0, 1):
            m = (a.region == reg).to_numpy()
            r[f"region{reg}_weighted"], r[f"region{reg}_unweighted"] = (
                gamma(lsz[m], w[m]),
                gamma(lsz[m], np.ones(m.sum())),
            )
        incell = a.targetid.isin(np.concatenate(list(cid.values()))).to_numpy()
        r["cells_weighted"], r["cells_unweighted"] = (
            gamma(lsz[incell], w[incell]),
            gamma(lsz[incell], np.ones(incell.sum())),
        )
        r["per_cell_unweighted"] = {
            ck: gamma(lsz[m], np.ones(m.sum()))
            for ck in cells
            if (m := a.targetid.isin(cid[ck]).to_numpy()).sum() > 100
        }
        res[name] = r
        print(
            name,
            {
                k: (
                    round(v, 3)
                    if isinstance(v, float)
                    else {c[:9]: round(x, 3) for c, x in v.items()}
                )
                for k, v in r.items()
            },
            flush=True,
        )
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
