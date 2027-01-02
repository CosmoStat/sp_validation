#!/usr/bin/env python
"""Magnification response of the five LSx v0.92 UNIONS lens bins (L1-L5, z_est 0.05-0.55 in 0.1).

The quantity is c = d ln N / d kappa of a bin's selection, the coefficient of kappa in the lens
overdensity (delta_obs = delta_g + c kappa, weak lensing, mu = 1 + 2 kappa).  LSx selects on
dereddened r < 20.5 (r < 20.55 in DR9-north, region 0) and sigma_z_norm <= 0.0429, so
(spherex-allsky 2973b230, src/lss/wp_model2.py, but with each region's own r limit: that code took
20.3-20.5 everywhere, which in DR9-north, 89 % of the UNIONS overlap, misses the last 0.05 mag):

    c = 5 s - 2 + 2 gamma eta
    s     = d log10 N(<r) / dr at the r limit (fraction in the last dm, / (dm ln 10))
    gamma = d ln N / d ln sigma_z_norm at the quality cut (fraction in the last d ln sigma, / d ln sigma)
    eta   = -d ln sigma_z / d ln flux = 0.8 (measured 0.7-0.9 in shells 2-8)

Conventions, all the same number written four ways:
    CCL   mag_bias s_eff = (c + 2) / 5          (pyccl NumberCountsTracer, cmbx mag_slope_<i>)
    CLOE  q = 5 s_eff - 2 = c                   (cloelib magnification_bias_i)
    DES   alpha = 2.5 s_eff,  C = 2 (alpha - 1) = c
The flux-only number (gamma = 0) is reported too, as c_rlimit.

Sample: Cail's 3x2pt-first lens sample, i.e. LSx_v0.92_weights_r2 rows joined to the release,
inside the UNIONS v2.0.0 tomographic footprint (nside 4096), weighted w = w_sys w_sel.
The full-LSx per-shell values are recomputed as a check against 2973b230.

Uncertainty: the spread over the finite-difference windows (dm 0.1/0.2/0.3, d ln sigma 0.05/0.1/0.2)
and eta in [0.7, 0.9], added in quadrature with a 200-draw bootstrap over nside-32 sky patches.
Not included: the response of the TYPE != PSF cut (magnification enlarges images, so it adds to c),
any surface-brightness response, and the photometric-noise
response of z_est (bin migration), which also respond to kappa.

Usage (on nibi, in a job): python lsx_bin_slopes.py OUT.json COMMIT
"""

import json
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LSX = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92")
MASK = Path(
    "/project/6001537/cdaley/unions/data/v2.x/v2.0.0/masks/footprint-tomo-nside4096-ring.fits"
)
R_NORTH, R_SOUTH, SZN_CUT, ETA, ETA_RANGE = (
    20.55,
    20.5,
    0.04288983345031738,
    0.8,
    (0.7, 0.9),
)
DM = (0.1, 0.2, 0.3)  # 0.2 is the fiducial, as in wp_model2.py
DLS = (0.05, 0.1, 0.2)  # 0.1 is the fiducial
BINS = {f"L{k + 1}": (2 * k, 2 * k + 1) for k in range(5)}
NBOOT = 200


def pieces(r, lsz, w):
    """Weighted fractions in the last dm (r, the distance below each galaxy's own r limit) and the
    last d ln sigma (sigma_z_norm), per window."""
    W = w.sum()
    s = {dm: (w[(r > -dm) & (r <= 0)].sum() / W) / (dm * np.log(10)) for dm in DM}
    g = {
        dl: (w[(lsz > np.log(SZN_CUT) - dl) & (lsz <= np.log(SZN_CUT))].sum() / W) / dl
        for dl in DLS
    }
    return s, g


def response(r, lsz, w, pix=None):
    s, g = pieces(r, lsz, w)
    c = 5 * s[0.2] - 2 + 2 * g[0.1] * ETA
    alts = [5 * s[dm] - 2 + 2 * g[0.1] * ETA for dm in DM]
    alts += [5 * s[0.2] - 2 + 2 * g[dl] * ETA for dl in DLS]
    alts += [5 * s[0.2] - 2 + 2 * g[0.1] * e for e in ETA_RANGE]
    sys_err = float(max(abs(a - c) for a in alts))
    out = dict(
        n=int(len(w)),
        s=s[0.2],
        gamma=g[0.1],
        c_rlimit=5 * s[0.2] - 2,
        c=c,
        s_by_dm={str(k): v for k, v in s.items()},
        gamma_by_dlnsigma={str(k): v for k, v in g.items()},
        c_sys=sys_err,
    )
    if pix is not None:
        rng = np.random.default_rng(1)
        up, inv = np.unique(pix, return_inverse=True)
        bs = []
        for _ in range(NBOOT):
            k = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv]
            s_b, g_b = pieces(r, lsz, w * k)
            bs.append(5 * s_b[0.2] - 2 + 2 * g_b[0.1] * ETA)
        out["c_stat"] = float(np.std(bs))
        out["c_err"] = float(np.hypot(sys_err, out["c_stat"]))
    for key in ("c", "c_rlimit"):
        out[key.replace("c", "s_eff", 1)] = (out[key] + 2) / 5
    out["s_eff_err"] = out.get("c_err", sys_err) / 5
    out["alpha_des"] = 2.5 * out["s_eff"]
    return out


def main(path_out):
    t0 = time.time()
    wt = pq.read_table(
        LSX / "LSx_v0.92_weights_r2.parquet",
        columns=["targetid", "region", "shell", "w"],
    ).to_pandas()
    wt = wt.sort_values("targetid").reset_index(drop=True)
    ids = wt.targetid.to_numpy()
    pf = pq.ParquetFile(LSX / "LSx_v0.92.parquet")
    parts = []
    for gidx in range(pf.num_row_groups):
        t = pf.read_row_group(
            gidx, columns=["targetid", "ra", "dec", "mag_r", "sigma_z_norm"]
        ).to_pandas()
        j = np.clip(np.searchsorted(ids, t.targetid.to_numpy()), 0, len(ids) - 1)
        parts.append(t[ids[j] == t.targetid.to_numpy()])
    cat = pd.concat(parts).merge(wt, on="targetid", how="inner")
    assert len(cat) == len(wt), (len(cat), len(wt))
    rlim = np.where(cat.region.to_numpy() == 0, R_NORTH, R_SOUTH)
    checks = dict(
        joined=len(cat),
        szn_max=float(cat.sigma_z_norm.max()),
        r_max_by_region={
            int(k): float(v) for k, v in cat.groupby("region").mag_r.max().items()
        },
        over_limit=int((cat.mag_r.to_numpy() >= rlim + 1e-4).sum()),
    )
    # The response formula is only right if these are the sample's flux-dependent edges.
    assert checks["over_limit"] == 0 and checks["szn_max"] <= SZN_CUT * (1 + 1e-6), (
        checks
    )

    tomo = hp.read_map(MASK, dtype=np.float32) > 0
    inside = tomo[
        hp.ang2pix(
            hp.npix2nside(len(tomo)), cat.ra.to_numpy(), cat.dec.to_numpy(), lonlat=True
        )
    ]
    pix = hp.ang2pix(32, cat.ra.to_numpy(), cat.dec.to_numpy(), lonlat=True)
    r, lsz, w, sh = (
        cat.mag_r.to_numpy() - rlim,
        np.log(cat.sigma_z_norm.to_numpy()),
        cat.w.to_numpy(),
        cat.shell.to_numpy(),
    )

    res = dict(
        method=__doc__.split("\n\n")[0],
        checks=checks,
        overlap_rows=int(inside.sum()),
        fiducial=dict(
            r_lim=dict(north=R_NORTH, south=R_SOUTH),
            szn_cut=SZN_CUT,
            eta=ETA,
            eta_range=ETA_RANGE,
            dm=0.2,
            dlnsigma=0.1,
        ),
    )
    res["shells_full_lsx"] = {
        int(b): response(r[sh == b], lsz[sh == b], w[sh == b]) for b in range(10)
    }
    res["shells_overlap"] = {
        int(b): response(
            r[inside & (sh == b)], lsz[inside & (sh == b)], w[inside & (sh == b)]
        )
        for b in range(10)
    }
    res["bins_overlap"] = {}
    for name, shells in BINS.items():
        m = inside & np.isin(sh, shells)
        res["bins_overlap"][name] = response(r[m], lsz[m], w[m], pix=pix[m])
        res["bins_overlap"][name]["shells"] = list(shells)
        reg = cat.region.to_numpy()
        res["bins_overlap"][name]["by_region"] = {
            int(g): response(r[m & (reg == g)], lsz[m & (reg == g)], w[m & (reg == g)])
            for g in (0, 1)
            if (m & (reg == g)).sum() > 1000
        }
    res["provenance"] = dict(
        script=str(Path(__file__).resolve()),
        argv=sys.argv,
        seconds=time.time() - t0,
        commit=sys.argv[2] if len(sys.argv) > 2 else "unknown",
        inputs=[
            str(LSX / "LSx_v0.92.parquet"),
            str(LSX / "LSx_v0.92_weights_r2.parquet"),
            str(MASK),
        ],
    )
    Path(path_out).write_text(json.dumps(res, indent=1))
    for name, b in res["bins_overlap"].items():
        print(
            f"{name}  n={b['n']:>9d}  s={b['s']:.3f}  gamma={b['gamma']:.3f}  c={b['c']:+.3f} ± {b['c_err']:.3f}"
            f"  (flux-only {b['c_rlimit']:+.3f})  s_eff={b['s_eff']:.3f} ± {b['s_eff_err']:.3f}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
