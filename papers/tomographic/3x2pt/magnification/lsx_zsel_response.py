#!/usr/bin/env python
"""Magnification response of the LSx v0.92 redshift selection, by refitting the redshifts with magnified fluxes.

The count-slope numbers (lsx_bin_slopes.py) took the response of the sigma_z_norm cut from the population: c_sigma = 2 gamma eta, with
eta = -d ln sigma_z / d ln flux measured across galaxies. They also left out z_est migration across bin edges. Here, both come from the fit itself.
For a few SPHEREx cells in the UNIONS overlap, the production L11 bank (zsed v2 + griz, stream M, read-only from ~/spherex-allsky at 541ceb11) is
rerun with every SPHEREx and Legacy griz flux multiplied by mu = 1 + 2 kappa, errors unchanged, shape_r times 1 + kappa. That is the flux-perturbation
convention: the observed noise is scaled with the signal, so to first order in kappa only the S/N changes. Colours do not change: magnification is
achromatic.

Selection (README v0.92, section 1 and 4): galaxy (~is_star_v4, list 0/1/4), zq_fit (z_ok & z50 > 0), sigma_z_norm <= 0.0429, on the clustering mask,
in the shell 0.05 + 0.05 k <= z50 < 0.10 + 0.05 k. The UNIONS bins L1-L5 are shell pairs (0,1) ... (8,9), inside the UNIONS v2 tomographic footprint.

    c_z = d ln N_bin / d kappa = (N(+kappa) - N(-kappa)) / (2 kappa N(0))      unweighted counts
split into c_sigma (rows that pass or fail the sigma cut, in or out of the sample) and c_mig (rows that change bin).
Not varied here: the r limit (that is the 5 s - 2 of lsx_bin_slopes.py: refitting cannot add rows from beyond r = 20.55), is_star_v4 (a classifier
whose inputs are not rerun), and TYPE != PSF (lsx_type_response.py).

    python lsx_zsel_response.py pick OUT_DIR NCELLS        (CPU)  choose the cells: most clustering rows inside the UNIONS footprint
    python lsx_zsel_response.py fit OUT_DIR KAPPA          (GPU)  refit those cells at -KAPPA, 0, +KAPPA
    python lsx_zsel_response.py analyse OUT_DIR OUT.json   (CPU)  responses per bin, closure checks, patch bootstrap
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJ = Path("/project/6001537/cmurray/spherex-allsky")
LSX = PROJ / "release/LSx_v0.92"
COADD = PROJ / "zsed_2026-11-07/coadd_n102"
V2TAB = PROJ / "zsed_2026-11-07/fullsky_v2/tables"
BANDS = Path(
    "/scratch/cmurray/spherex-allsky/zsed_2026-11-07/stream_h/bands/bandcols.parquet"
)
BANK = Path(
    "/scratch/cmurray/spherex-allsky/zsed_2026-11-07/stream_l/bank/L11_opt_modes8_learn_s0"
)
MASK = Path(
    "/project/6001537/cdaley/unions/data/v2.x/v2.0.0/masks/footprint-tomo-nside4096-ring.fits"
)
SZN_CUT = 0.04288983345031738
BINS = {f"L{k + 1}": (2 * k, 2 * k + 1) for k in range(5)}


def pick(out, ncells):
    import healpy as hp

    wt = pq.read_table(
        LSX / "LSx_v0.92_weights_r2.parquet", columns=["targetid", "region", "shell"]
    ).to_pandas()
    wt = wt[wt.shell <= 9]
    ids = np.sort(wt.targetid.to_numpy())
    pf = pq.ParquetFile(LSX / "LSx_v0.92.parquet")
    parts = []
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["targetid", "ra", "dec", "ckey"]).to_pandas()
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
    per = (
        cat.groupby("ckey")
        .agg(n=("targetid", "size"), north=("region", lambda r: float((r == 0).mean())))
        .sort_values("n", ascending=False)
    )
    # the overlap is 89 % DR9-north: take the cells in that proportion, the fullest of each kind
    nn = int(round(ncells * float((cat.region == 0).mean())))
    north, south = per[per.north > 0.5], per[per.north <= 0.5]
    chosen = list(north.index[:nn]) + list(south.index[: ncells - nn])
    res = dict(
        cells=chosen,
        n_overlap_rows=per.loc[chosen, "n"].astype(int).tolist(),
        north_frac=per.loc[chosen, "north"].tolist(),
        overlap_total=int(len(cat)),
        overlap_north_frac=float((cat.region == 0).mean()),
    )
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "cells.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def fit(out, kappa):
    tmp = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / "zselresp"
    os.environ["ZSED_DATA"], os.environ["ZSED_OUT"] = str(tmp / "ds"), str(tmp / "out")
    import torch
    import zsed.bank as BK
    from zmodel import data as D_
    from zmodel import response as RS
    from zmodel import s_lib as SL
    from zsed import h_bandfit as BF
    from zsed import h_common as H
    from zsed import h_flags as HF

    cells = json.loads((Path(out) / "cells.json").read_text())["cells"]
    ckeys = np.array(H.all_ckeys())
    zg = RS.log_zgrid()
    ch = RS.Channels(measured_wl=True)
    fcols = [f"n102_f{j}" for j in range(H.NCH)]
    for ck in cells:
        t0 = time.time()
        t = H.science(H.cell_rows(ck))
        co0 = pd.read_parquet(COADD / f"{ck}.parquet")
        d0 = co0.merge(
            t[["targetid", "ra", "dec", "mag_r", "list", "is_star_v4"]],
            on="targetid",
            how="left",
            validate="one_to_one",
        )
        assert d0.ra.notna().all(), ck
        bp0 = pd.read_parquet(
            BANDS, filters=[("ckcode", "==", int(np.flatnonzero(ckeys == ck)[0]))]
        )
        bp0 = (
            bp0.drop_duplicates("targetid")
            .set_index("targetid")
            .reindex(d0.targetid.to_numpy())
            .reset_index(drop=True)
        )
        nmax = int(
            os.environ.get("ZSEL_NROWS", 0)
        )  # smoke tests only: the first n rows (each row's fit is independent of the others)
        if nmax:
            d0, bp0 = (
                d0.iloc[:nmax].reset_index(drop=True),
                bp0.iloc[:nmax].reset_index(drop=True),
            )
        for k in (-kappa, 0.0, kappa):
            fo = Path(out) / "fits" / f"{ck}_k{k:+.3f}.parquet"
            if fo.exists():
                continue
            mu = 1 + 2 * k
            d, bp = d0.copy(), bp0.copy()
            d[fcols] = d[fcols].to_numpy() * mu
            for b in "GRIZ":
                bp[f"flux_{b}"] = bp[f"flux_{b}"] * mu
            bp["shape_r"] = bp["shape_r"] * np.sqrt(mu)
            ph = D_.Photometry(d, ch)
            fs = SL.running_median(ph.f, ph.ok)
            inp = HF.input_columns(ph.f, ph.var, ph.ok)
            prep = BK.prepare(
                dict(
                    f=ph.f.astype(np.float32),
                    var=np.where(ph.ok, ph.var, np.inf).astype(np.float32),
                    ok=ph.ok,
                    fs=fs,
                ),
                "c4_6",
            )
            ext = BF.ext_arrays(bp, "opt")
            L = BF.line_lnl("L11", BANK, "opt", *prep, ext)
            cols = HF.bank_columns(L, zg, inp, "L11")
            tab = pd.DataFrame(
                dict(
                    targetid=d.targetid.to_numpy(np.int64),
                    z50=cols["z50_L11"],
                    z16=cols["z16_L11"],
                    z84=cols["z84_L11"],
                    z_ok=cols["z_ok_L11"],
                    snr_tot=inp["snr_tot"],
                )
            )
            fo.parent.mkdir(parents=True, exist_ok=True)
            tab.to_parquet(fo)
            print(
                f"{ck} kappa {k:+.3f}: {len(tab)} rows, {time.time() - t0:.0f}s, gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
                flush=True,
            )


def sample(z50, z16, z84, zok):
    """Shell index (-1 outside) of the clustering selection, before the mask and the galaxy cut."""
    with np.errstate(invalid="ignore"):
        szn = (z84 - z16) / 2 / (1 + z50)
        q = zok & (z50 > 0) & (szn <= SZN_CUT)
        sh = np.floor((z50 - 0.05) / 0.05 + 1e-9)
    sh = np.where(q & (z50 >= 0.05) & (z50 < 0.55), sh, -1).astype(int)
    return sh, q


def analyse(out, path_out):
    import healpy as hp

    cells = json.loads((Path(out) / "cells.json").read_text())["cells"]
    kap = sorted(
        {float(p.stem.split("_k")[1]) for p in (Path(out) / "fits").glob("*.parquet")}
    )
    km, kp = kap[0], kap[-1]
    tomo = hp.read_map(MASK, dtype=np.float32) > 0
    rpix = np.unique(
        pq.read_table(LSX / "LSx_v0.92_randoms_r2.parquet", columns=["pix256"])
        .column(0)
        .to_numpy()
    )
    wt = (
        pq.read_table(
            LSX / "LSx_v0.92_weights_r2.parquet", columns=["targetid", "shell"]
        )
        .to_pandas()
        .set_index("targetid")
        .shell
    )
    rows, checks = [], {}
    for ck in cells:
        v2 = pd.read_parquet(
            V2TAB / f"{ck}.parquet",
            columns=[
                "targetid",
                "ra",
                "dec",
                "list",
                "is_star_v4",
                "z50_L11",
                "z16_L11",
                "z84_L11",
                "z_ok_L11",
            ],
        )
        F = {
            k: pd.read_parquet(Path(out) / "fits" / f"{ck}_k{k:+.3f}.parquet")
            for k in (km, 0.0, kp)
        }
        for k in F:
            assert (F[k].targetid.to_numpy() == v2.targetid.to_numpy()).all(), ck
        # closure 1: the kappa = 0 refit is the production fit
        with np.errstate(invalid="ignore"):
            dz = np.abs(F[0.0].z50.to_numpy() - v2.z50_L11.to_numpy())
        checks[ck] = dict(
            n=len(v2),
            max_abs_dz50_vs_production=float(np.nanmax(dz)),
            frac_dz50_gt_1e4=float(np.nanmean(dz > 1e-4)),
            z_ok_agree=float((F[0.0].z_ok.to_numpy() == v2.z_ok_L11.to_numpy()).mean()),
        )
        gal = ~v2.is_star_v4.to_numpy() & v2["list"].isin([0, 1, 4]).to_numpy()
        ra, dec = v2.ra.to_numpy(), v2.dec.to_numpy()
        onmask = np.isin(hp.ang2pix(256, ra, dec, lonlat=True), rpix)
        inu = tomo[hp.ang2pix(hp.npix2nside(len(tomo)), ra, dec, lonlat=True)]
        keep = gal & onmask & inu
        S = {
            k: sample(
                f.z50.to_numpy(), f.z16.to_numpy(), f.z84.to_numpy(), f.z_ok.to_numpy()
            )
            for k, f in F.items()
        }
        # closure 2: the kappa = 0 selection is the release's clustering sample (shell for shell)
        rel = wt.reindex(v2.targetid.to_numpy()).fillna(-1).astype(int).to_numpy()
        m0 = keep & (S[0.0][0] >= 0)
        checks[ck].update(
            n_selected=int(m0.sum()),
            n_release_on_same_rows=int((keep & (rel >= 0)).sum()),
            shell_agree=float(
                (
                    S[0.0][0][keep & ((rel >= 0) | (S[0.0][0] >= 0))]
                    == rel[keep & ((rel >= 0) | (S[0.0][0] >= 0))]
                ).mean()
            ),
        )
        rows.append(
            pd.DataFrame(
                dict(
                    ck=ck,
                    pix=hp.ang2pix(32, ra[keep], dec[keep], lonlat=True),
                    s0=S[0.0][0][keep],
                    sm=S[km][0][keep],
                    sp=S[kp][0][keep],
                    q0=S[0.0][1][keep],
                    qm=S[km][1][keep],
                    qp=S[kp][1][keep],
                    z0=F[0.0].z50.to_numpy()[keep],
                    zp=F[kp].z50.to_numpy()[keep],
                    zm=F[km].z50.to_numpy()[keep],
                )
            )
        )
    A = pd.concat(rows, ignore_index=True)

    up, inv = np.unique(A.pix.to_numpy(), return_inverse=True)
    sig = (
        A.qp != A.qm
    ).to_numpy()  # quality flips between -kappa and +kappa: the sigma cut; the rest of the change is z50 crossing an edge

    def per_patch(shells):
        """Per nside-32 patch: N(0), N(+), N(-), and N(+), N(-) among quality-flipping rows."""
        i0, ip, im = (np.isin(A[c].to_numpy(), shells) for c in ("s0", "sp", "sm"))
        return np.stack(
            [
                np.bincount(inv, x.astype(float), len(up))
                for x in (i0, ip, im, ip & sig, im & sig)
            ]
        )

    def resp(P, k=None):
        n0, npl, nmi, sp_, sm_ = P.sum(1) if k is None else P @ k
        c, cs = (npl - nmi) / (kp - km) / n0, (sp_ - sm_) / (kp - km) / n0
        return float(c), float(cs), float(c - cs), int(round(n0))

    res = dict(
        method=__doc__.split("\n\n")[0],
        kappa=[km, 0.0, kp],
        cells=cells,
        checks=checks,
        bins={},
        shells={},
    )
    rng = np.random.default_rng(2)
    for name, shells in BINS.items():
        P = per_patch(shells)
        c, cs, cm, n0 = resp(P)
        bs = [
            resp(
                P,
                np.bincount(
                    rng.integers(0, len(up), len(up)), minlength=len(up)
                ).astype(float),
            )[0]
            for _ in range(500)
        ]
        ins = A[np.isin(A.s0, shells)]
        res["bins"][name] = dict(
            c_z=c,
            c_sigma=cs,
            c_mig=cm,
            c_z_err=float(np.std(bs)),
            n0=n0,
            median_dz50_per_kappa=float(np.nanmedian((ins.zp - ins.zm) / (kp - km))),
            mean_dz50_per_kappa=float(
                np.nanmean(np.clip((ins.zp - ins.zm) / (kp - km), -5, 5))
            ),
        )
    for b in range(10):
        c, cs, cm, n0 = resp(per_patch((b,)))
        res["shells"][b] = dict(c_z=c, c_sigma=cs, c_mig=cm, n0=n0)
    res["provenance"] = dict(
        script=str(Path(__file__).resolve()),
        argv=sys.argv,
        commit=os.environ.get("MAG_COMMIT", "unknown"),
    )
    Path(path_out).write_text(json.dumps(res, indent=1))
    for name, b in res["bins"].items():
        print(
            f"{name}: c_z {b['c_z']:+.3f} ± {b['c_z_err']:.3f}  (sigma cut {b['c_sigma']:+.3f}, migration {b['c_mig']:+.3f})  n0 {b['n0']}"
        )
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pick":
        pick(sys.argv[2], int(sys.argv[3]))
    elif mode == "fit":
        fit(sys.argv[2], float(sys.argv[3]))
    else:
        analyse(sys.argv[2], sys.argv[3])
