#!/usr/bin/env python
"""Magnification response of the TYPE != PSF cut of LSx v0.92, from the Tractor catalogues' own model-selection statistics.

legacypipe DR10.0.1 (oneblob.py:2394-2465, read in the container) keeps a source extended when
    REX:       chi2_rex - chi2_psf > max(1, 0.01 chi2_psf)               (the 1 is the extra parameter, nparams rex 3 - psf 2)
    EXP / DEV: chi2_exp|dev - chi2_psf > max(12, 0.01 chi2_psf)          (galaxy_margin 3^2 + 5 - 2, against psf when psf is kept)
where chi2_<model> is DCHISQ, the chi2 improvement over no source. So for each catalogue galaxy the margin
    m = max((d_rex - d_psf) / max(1, 0.01 d_psf), (max(d_exp, d_dev) - d_psf) / max(12, 0.01 d_psf))
exceeds 1, and a galaxy whose margin crosses 1 under magnification enters or leaves the sample. Magnification multiplies the image's S/N^2 by
mu^2 (background-limited, d ln/d kappa = 4) and its size by mu^(1/2). Writing D = d_ext - d_psf = d_psf X(t) with X the fractional improvement,
    d ln m / d kappa = k_t                      where the fractional threshold 0.01 d_psf applies (it scales with S/N^2 too)
                     = 4 + k_t                  where the constant 1 or 12 applies
    k_t = d ln X / d kappa at the threshold, from a noiseless Tractor fit of PSF and REX to exponential discs (type_xslope.py, in the container).
Then c_type = (fraction of the sample with 0 < ln m <= eps) / eps x <d ln m / d kappa> over that band: the same one-sided estimate as the count
slope s, assuming the density of galaxies in ln m continues smoothly through the threshold (PSF-typed galaxies are not in LSx to count).
Approximation: the observed DCHISQ carries noise, and the noise part of D does not scale as the signal part; treated as scaling with it.

Sample: the LSx v0.92 clustering rows inside the UNIONS v2 tomographic footprint, in a random set of bricks (north and south in the overlap's
proportion), joined to the DR9-north / DR10-south Tractor catalogues on (brickid, objid). Bricks are downloaded inside the job and deleted.

    python lsx_type_response.py OUT.json NBRICKS KT_JSON
"""

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LSX = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92")
MASK = Path(
    "/project/6001537/cdaley/unions/data/v2.x/v2.0.0/masks/footprint-tomo-nside4096-ring.fits"
)
PORTAL = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey"
TRACTOR = {
    0: PORTAL + "/dr9/north/tractor/{b3}/tractor-{b}.fits",
    1: PORTAL + "/dr10/south/tractor/{b3}/tractor-{b}.fits",
}
BRICKS = PORTAL + "/dr9/survey-bricks.fits.gz"
BINS = {f"L{k + 1}": (2 * k, 2 * k + 1) for k in range(5)}
EPS = (0.05, 0.1, 0.2)


def fetch(url, dest, tries=4):
    for i in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception as e:  # noqa: BLE001  (portal hiccups: retry a few times, then record the brick as missing)
            err = e
            time.sleep(5 * (i + 1))
    print("failed", url, err, flush=True)
    return False


def margin(dch):
    dpsf, drex, ddev, dexp = dch[:, 0], dch[:, 1], dch[:, 2], dch[:, 3]
    trex, tgal = np.maximum(1.0, 0.01 * dpsf), np.maximum(12.0, 0.01 * dpsf)
    mr, mg = (drex - dpsf) / trex, (np.maximum(dexp, ddev) - dpsf) / tgal
    m = np.maximum(mr, mg)
    frac = np.where(
        mr >= mg, 0.01 * dpsf >= 1.0, 0.01 * dpsf >= 12.0
    )  # is the binding threshold the fractional one?
    return m, frac


def main(path_out, nbricks, kt_json):
    t0 = time.time()
    tmp = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / "typeresp"
    tmp.mkdir(parents=True, exist_ok=True)
    kt = json.loads(Path(kt_json).read_text())["k_t_at_threshold"]

    wt = pq.read_table(
        LSX / "LSx_v0.92_weights_r2.parquet", columns=["targetid", "region", "shell"]
    ).to_pandas()
    wt = wt[wt.region.isin([0, 1])]
    tid = wt.targetid.to_numpy()
    wt["brickid"] = (tid >> 22) & ((1 << 20) - 1)
    wt["objid"] = tid & ((1 << 22) - 1)
    ids = np.sort(tid)
    pf = pq.ParquetFile(LSX / "LSx_v0.92.parquet")
    parts = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(
            g, columns=["targetid", "ra", "dec", "mag_r", "list"]
        ).to_pandas()
        j = np.clip(np.searchsorted(ids, t.targetid.to_numpy()), 0, len(ids) - 1)
        parts.append(t[(ids[j] == t.targetid.to_numpy()) & (t["list"] == 0)])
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
    ].reset_index(drop=True)

    fetch(BRICKS, tmp / "bricks.fits.gz")
    B = fitsio.read(tmp / "bricks.fits.gz", columns=["BRICKID", "BRICKNAME"])
    name = dict(
        zip(
            B["BRICKID"].astype(int),
            [
                s.strip() if isinstance(s, str) else s.decode().strip()
                for s in B["BRICKNAME"]
            ],
        )
    )
    per = cat.groupby(["region", "brickid"]).size().rename("n").reset_index()
    rng = np.random.default_rng(3)
    fn = float((cat.region == 0).mean())
    chosen = []
    for reg, nb in (
        (0, int(round(nbricks * fn))),
        (1, nbricks - int(round(nbricks * fn))),
    ):
        p = per[per.region == reg]
        chosen += [
            (reg, int(b))
            for b in rng.choice(p.brickid.to_numpy(), min(nb, len(p)), replace=False)
        ]

    def one(rb):
        reg, bid = rb
        b = name[bid]
        f = tmp / f"tractor-{reg}-{b}.fits"
        if not fetch(TRACTOR[reg].format(b3=b[:3], b=b), f):
            return None
        T = fitsio.read(
            f,
            columns=[
                "brickid",
                "objid",
                "type",
                "dchisq",
                "shape_r",
                "flux_r",
                "flux_ivar_r",
            ],
        )
        f.unlink()
        d = pd.DataFrame(
            dict(
                brickid=T["brickid"].astype(int),
                objid=T["objid"].astype(int),
                type=[
                    s.strip() if isinstance(s, str) else s.decode().strip()
                    for s in T["type"]
                ],
                shape_r=T["shape_r"],
                snr_r=T["flux_r"] * np.sqrt(np.clip(T["flux_ivar_r"], 0, None)),
            )
        )
        dch = np.asarray(T["dchisq"], float)
        for i, k in enumerate(("d_psf", "d_rex", "d_dev", "d_exp", "d_ser")):
            d[k] = dch[:, i]
        d["region"] = reg
        return d

    with ThreadPoolExecutor(16) as ex:
        tr = [x for x in ex.map(one, chosen) if x is not None]
    tr = pd.concat(tr, ignore_index=True)
    sub = cat[cat.brickid.isin([b for _, b in chosen])]
    J = sub.merge(tr, on=["region", "brickid", "objid"], how="left")
    checks = dict(
        bricks_requested=len(chosen),
        bricks_read=int(tr.brickid.nunique()),
        rows_in_bricks=len(sub),
        joined=float(J.d_psf.notna().mean()),
        type_counts=J.type.value_counts().to_dict(),
    )
    J = J[J.d_psf.notna()].reset_index(drop=True)
    m, frac = margin(J[["d_psf", "d_rex", "d_dev", "d_exp"]].to_numpy(float))
    J["lnm"], J["frac"] = np.log(np.where(m > 0, m, np.nan)), frac
    checks["frac_margin_le_1"] = float(
        (~(m > 1)).mean()
    )  # every catalogue galaxy should be above its threshold
    checks["frac_fractional_threshold"] = float(frac.mean())
    J["dlnm"] = np.where(J.frac, kt, 4 + kt)

    def resp(a):
        out = {}
        for e in EPS:
            band = (a.lnm > 0) & (a.lnm <= e)
            out[str(e)] = float(a.dlnm[band].sum() / e / len(a))
        return out

    res = dict(
        method=__doc__.split("\n\n")[0],
        k_t=kt,
        checks=checks,
        eps=EPS,
        bins={},
        shells={},
    )
    pix = hp.ang2pix(32, J.ra.to_numpy(), J.dec.to_numpy(), lonlat=True)
    for nm, shells in BINS.items():
        a = J[J.shell.isin(shells)]
        r = resp(a)
        up, inv = np.unique(pix[J.shell.isin(shells).to_numpy()], return_inverse=True)
        bs = []
        for _ in range(200):
            w = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv]
            idx = np.repeat(np.arange(len(a)), w)
            bs.append(resp(a.iloc[idx])["0.1"])
        res["bins"][nm] = dict(
            c_type=r["0.1"],
            c_type_by_eps=r,
            c_type_stat=float(np.std(bs)),
            c_type_err=float(
                np.hypot(np.std(bs), max(abs(v - r["0.1"]) for v in r.values()))
            ),
            n=len(a),
            median_shape_r_in_band=float(
                a.shape_r[(a.lnm > 0) & (a.lnm <= 0.1)].median()
            ),
            frac_rex_in_band=float(
                (a.type[(a.lnm > 0) & (a.lnm <= 0.1)] == "REX").mean()
            ),
        )
    for s in range(10):
        res["shells"][s] = resp(J[J.shell == s])
    hist, edges = np.histogram(J.lnm.dropna(), bins=np.linspace(-0.5, 3, 71))
    res["lnm_hist"] = dict(counts=hist.tolist(), edges=edges.tolist())
    res["provenance"] = dict(
        script=str(Path(__file__).resolve()),
        argv=sys.argv,
        seconds=time.time() - t0,
        commit=os.environ.get("MAG_COMMIT", "unknown"),
    )
    Path(path_out).write_text(json.dumps(res, indent=1))
    print(json.dumps(checks, indent=1))
    for nm, b in res["bins"].items():
        print(
            f"{nm}: c_type {b['c_type']:+.3f} ± {b['c_type_err']:.3f}  n {b['n']}  REX share in band {b['frac_rex_in_band']:.2f}"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
