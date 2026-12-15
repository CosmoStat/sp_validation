#!/usr/bin/env python3
"""Match UNIONS DR6 spec-z (spec.npz) and wide-field high-z candidates (phot_full)
to Legacy Surveys DR9 forced unWISE W1/W2 photometry.

Matching protocol:
  - Groups targets by 10x5 deg Legacy sweep box.
  - Uses DR9 North (Dec >= 32.375 deg) and DR9 South (Dec < 32.375 deg) along the exact
    Legacy Survey hemisphere split (zero duplicate Legacy sources), with fallback if only
    one hemisphere covers a box.
  - 1-to-1 nearest-neighbour match on the unit sphere within 1.5 arcsec: if two UNIONS
    objects claim the same Legacy source, only the closer UNIONS object receives W1/W2.
  - Converts Legacy nanomaggies to UNIONS GAaP uJy scale:
      f_uJy = (FLUX / MW_TRANSMISSION) * 3.631
      e_uJy = (1 / sqrt(FLUX_IVAR) / MW_TRANSMISSION) * 3.631
  - Sets ok_w1 / ok_w2 = True only when matched, FLUX_IVAR > 0, MW_TRANSMISSION > 0.05,
    WISEMASK == 0, and finite fluxes/errors. Unmatched or masked rows keep ok_w1=ok_w2=False
    so frostz seamlessly falls back to ugrizz2.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ZSED_ROOT = Path("/project/6001537/cmurray/zsed_unions")
SHAPE_CAT = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
OUT_ROOT = Path("/project/6001537/cmurray/highz_frostz_unwise")
SWEEP_ROOT = OUT_ROOT / "sweeps"
NMGY_TO_UJY = 3.631
MAX_SEP_ARCSEC = 1.5
DEC_SPLIT = 32.375


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    c = np.cos(dec)
    return np.column_stack((c * np.cos(ra), c * np.sin(ra), np.sin(dec)))


def box_name(r0: int, d0: int) -> str:
    r1 = r0 + 10
    d1 = d0 + 5
    def fmt(r: int, d: int) -> str:
        s = "p" if d >= 0 else "m"
        return f"{r:03d}{s}{abs(d):03d}"
    return f"sweep-{fmt(r0, d0)}-{fmt(r1, d1)}.parquet"


def load_sweep_box(r0: int, d0: int) -> pd.DataFrame | None:
    fn = box_name(r0, d0)
    pn = SWEEP_ROOT / "dr9n" / fn
    ps = SWEEP_ROOT / "dr9s" / fn
    cols = [
        "ra", "dec", "wisemask_w1", "wisemask_w2",
        "flux_w1", "flux_ivar_w1", "mw_transmission_w1",
        "flux_w2", "flux_ivar_w2", "mw_transmission_w2",
        "psfdepth_w1",
    ]
    has_n = pn.exists()
    has_s = ps.exists()
    if not has_n and not has_s:
        return None
    if has_n and has_s:
        dn = pd.read_parquet(pn, columns=cols)
        ds = pd.read_parquet(ps, columns=cols)
        dn = dn[dn["dec"] >= DEC_SPLIT]
        ds = ds[ds["dec"] < DEC_SPLIT]
        return pd.concat([dn, ds], ignore_index=True)
    return pd.read_parquet(pn if has_n else ps, columns=cols)


def match_arrays(ra: np.ndarray, dec: np.ndarray) -> dict[str, np.ndarray]:
    N = len(ra)
    f_w = np.zeros((N, 2), dtype=np.float32)
    e_w = np.ones((N, 2), dtype=np.float32)
    ok_w = np.zeros((N, 2), dtype=bool)
    matched = np.zeros(N, dtype=bool)
    sep_arcsec = np.full(N, np.nan, dtype=np.float32)
    wm1 = np.zeros(N, dtype=np.uint8)
    wm2 = np.zeros(N, dtype=np.uint8)
    psfdepth_w1 = np.full(N, np.nan, dtype=np.float32)

    r0_arr = (np.floor(ra / 10.0).astype(np.int32) * 10) % 360
    d0_arr = np.floor(dec / 5.0).astype(np.int32) * 5
    box_key = r0_arr * 1000 + (d0_arr + 200)
    order = np.argsort(box_key)
    keys_sorted = box_key[order]
    uniq_keys, starts, counts = np.unique(keys_sorted, return_index=True, return_counts=True)

    max_chord = 2.0 * np.sin(0.5 * np.radians(MAX_SEP_ARCSEC / 3600.0))
    t0 = time.time()
    n_boxes_found, n_boxes_miss = 0, 0

    for bi, (k, st, cnt) in enumerate(zip(uniq_keys, starts, counts)):
        r0 = int(k // 1000)
        d0 = int(k % 1000) - 200
        sw = load_sweep_box(r0, d0)
        if sw is None or len(sw) == 0:
            n_boxes_miss += 1
            continue
        n_boxes_found += 1
        idx_u = order[st:st + cnt]
        xyz_s = radec_to_xyz(sw["ra"].to_numpy(dtype=np.float64), sw["dec"].to_numpy(dtype=np.float64))
        tree = cKDTree(xyz_s)
        xyz_u = radec_to_xyz(ra[idx_u].astype(np.float64), dec[idx_u].astype(np.float64))
        dist, j_s = tree.query(xyz_u, distance_upper_bound=max_chord, workers=-1)
        hit = np.isfinite(dist) & (j_s < len(sw))
        if not np.any(hit):
            continue

        # Enforce 1-to-1 matching: keep closest UNIONS row for each Legacy source
        h_local = np.flatnonzero(hit)
        h_dist = dist[h_local]
        h_js = j_s[h_local]
        ord_d = np.argsort(h_dist)
        h_local = h_local[ord_d]
        h_dist = h_dist[ord_d]
        h_js = h_js[ord_d]
        _, first_pos = np.unique(h_js, return_index=True)
        h_local = h_local[first_pos]
        h_dist = h_dist[first_pos]
        h_js = h_js[first_pos]

        u_out = idx_u[h_local]
        matched[u_out] = True
        sep_arcsec[u_out] = (2.0 * np.arcsin(np.clip(0.5 * h_dist, 0.0, 1.0)) * 206264.806247).astype(np.float32)

        w1_m = sw["wisemask_w1"].to_numpy(dtype=np.uint8)[h_js]
        w2_m = sw["wisemask_w2"].to_numpy(dtype=np.uint8)[h_js]
        wm1[u_out] = w1_m
        wm2[u_out] = w2_m
        psfdepth_w1[u_out] = sw["psfdepth_w1"].to_numpy(dtype=np.float32)[h_js]

        for b_idx, bname, wm in ((0, "w1", w1_m), (1, "w2", w2_m)):
            fl = sw[f"flux_{bname}"].to_numpy(dtype=np.float64)[h_js]
            iv = sw[f"flux_ivar_{bname}"].to_numpy(dtype=np.float64)[h_js]
            tr = sw[f"mw_transmission_{bname}"].to_numpy(dtype=np.float64)[h_js]
            good = (iv > 0) & (tr > 0.05) & (wm == 0) & np.isfinite(fl) & np.isfinite(iv) & np.isfinite(tr)
            fu = np.where(good, (fl / np.maximum(tr, 1e-6)) * NMGY_TO_UJY, 0.0)
            eu = np.where(good, (1.0 / np.sqrt(np.maximum(iv, 1e-30)) / np.maximum(tr, 1e-6)) * NMGY_TO_UJY, 1.0)
            good &= np.isfinite(fu) & np.isfinite(eu) & (eu > 1e-5) & (np.abs(fu) < 1e7)
            f_w[u_out, b_idx] = fu.astype(np.float32)
            e_w[u_out, b_idx] = eu.astype(np.float32)
            ok_w[u_out, b_idx] = good

        if (bi + 1) % 40 == 0 or (bi + 1) == len(uniq_keys):
            print(f"  boxes {bi+1}/{len(uniq_keys)} (found={n_boxes_found}, miss={n_boxes_miss}) | matched={matched.sum():,} | elapsed={time.time()-t0:.1f}s", flush=True)

    return dict(
        f_w=f_w, e_w=e_w, ok_w=ok_w,
        wise_matched=matched, wise_sep_arcsec=sep_arcsec,
        wisemask_w1=wm1, wisemask_w2=wm2, psfdepth_w1=psfdepth_w1,
    )


def run_spec() -> None:
    print("=== Matching spec.npz to Legacy DR9 unWISE W1/W2 ===", flush=True)
    spec = np.load(ZSED_ROOT / "data" / "spec.npz", allow_pickle=False)
    ra = spec["ra"]
    dec = spec["dec"]
    res = match_arrays(ra, dec)

    f8 = np.concatenate([spec["f"], res["f_w"]], axis=1)
    e8 = np.concatenate([spec["e"], res["e_w"]], axis=1)
    ok8 = np.concatenate([spec["ok"], res["ok_w"]], axis=1)

    out_path = OUT_ROOT / "data" / "spec_unwise.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: spec[k] for k in spec.files if k not in ("f", "e", "ok")}
    payload.update(
        f=f8, e=e8, ok=ok8,
        wise_matched=res["wise_matched"],
        wise_sep_arcsec=res["wise_sep_arcsec"],
        wisemask_w1=res["wisemask_w1"],
        wisemask_w2=res["wisemask_w2"],
        psfdepth_w1=res["psfdepth_w1"],
    )
    np.savez(out_path, **payload)

    use = spec["use"]
    stats = {}
    for label, m in [
        ("all_use", use),
        ("train_use", use & (spec["split"] == "train")),
        ("val_use", use & (spec["split"] == "val")),
        ("val_z06_08", use & (spec["split"] == "val") & (spec["z_true"] >= 0.6) & (spec["z_true"] < 0.8)),
        ("val_z08_10", use & (spec["split"] == "val") & (spec["z_true"] >= 0.8) & (spec["z_true"] < 1.0)),
        ("val_z10_12", use & (spec["split"] == "val") & (spec["z_true"] >= 1.0) & (spec["z_true"] < 1.2)),
        ("val_deep_z06_12", use & (spec["split"] == "val") & (spec["pop"] == "deep") & (spec["z_true"] >= 0.6) & (spec["z_true"] < 1.2)),
    ]:
        n = int(m.sum())
        stats[label] = dict(
            n=n,
            wise_matched_frac=round(float(res["wise_matched"][m].mean()), 4) if n else 0.0,
            ok_w1_frac=round(float(res["ok_w"][m, 0].mean()), 4) if n else 0.0,
            ok_w2_frac=round(float(res["ok_w"][m, 1].mean()), 4) if n else 0.0,
            median_sep_arcsec=round(float(np.nanmedian(res["wise_sep_arcsec"][m])), 3) if n and np.any(res["wise_matched"][m]) else None,
        )
    (OUT_ROOT / "products" / "spec_match_summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)
    print(f"Saved {out_path}", flush=True)


def run_widefield(mref_max: float = 23.5, z_min: float = 0.45) -> None:
    print(f"=== Extracting & matching wide-field UNIONS high-z candidates (mref<{mref_max}, z>={z_min}) ===", flush=True)
    parts = sorted(glob.glob(str(ZSED_ROOT / "catalogue" / "p3_deep_akl_mix50" / "phot_full_learnt_mix50_*.parquet")))
    rows_list, z50_list, szn_list, chi2_list, odds_list = [], [], [], [], []
    for p in parts:
        df = pd.read_parquet(p, columns=["row", "z16", "z50", "z84", "z_ml", "odds", "fail", "chi2_min", "nband", "mref"])
        m = (
            (~df["fail"].to_numpy())
            & (df["nband"].to_numpy() >= 5)
            & (df["mref"].to_numpy() < mref_max)
            & ((df["z50"].to_numpy() >= z_min) | (df["z_ml"].to_numpy() >= z_min))
        )
        if m.any():
            rows_list.append(df["row"].to_numpy()[m])
            z50_list.append(df["z50"].to_numpy(dtype=np.float32)[m])
            szn_list.append(((df["z84"].to_numpy() - df["z16"].to_numpy()) / (2.0 * (1.0 + df["z50"].to_numpy()))).astype(np.float32)[m])
            chi2_list.append(df["chi2_min"].to_numpy(dtype=np.float32)[m])
            odds_list.append(df["odds"].to_numpy(dtype=np.float32)[m])

    rows = np.concatenate(rows_list)
    z50_opt = np.concatenate(z50_list)
    szn_opt = np.concatenate(szn_list)
    chi2_opt = np.concatenate(chi2_list)
    odds_opt = np.concatenate(odds_list)
    print(f"Selected {len(rows):,} wide-field candidates across {len(parts)} shards", flush=True)

    print("Loading RA, Dec from shape_catalog_tomo.fits...", flush=True)
    with fits.open(str(SHAPE_CAT), memmap=True) as hdul:
        ra = np.asarray(hdul[1].data["RA"], dtype=np.float32)[rows]
        dec = np.asarray(hdul[1].data["Dec"], dtype=np.float32)[rows]

    print("Loading 6-band fluxes from phot_full...", flush=True)
    pf = ZSED_ROOT / "data" / "phot_full"
    f6 = np.asarray(np.load(pf / "f.npy", mmap_mode="r")[rows], dtype=np.float32)
    e6 = np.asarray(np.load(pf / "e.npy", mmap_mode="r")[rows], dtype=np.float32)
    ok6 = np.asarray(np.load(pf / "ok.npy", mmap_mode="r")[rows], dtype=bool)

    res = match_arrays(ra, dec)
    f8 = np.concatenate([f6, res["f_w"]], axis=1)
    e8 = np.concatenate([e6, res["e_w"]], axis=1)
    ok8 = np.concatenate([ok6, res["ok_w"]], axis=1)

    od = OUT_ROOT / "data" / "widefield_unwise"
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / "row.npy", rows)
    np.save(od / "ra.npy", ra)
    np.save(od / "dec.npy", dec)
    np.save(od / "f.npy", f8)
    np.save(od / "e.npy", e8)
    np.save(od / "ok.npy", ok8)
    np.save(od / "wise_matched.npy", res["wise_matched"])
    np.save(od / "psfdepth_w1.npy", res["psfdepth_w1"])
    np.save(od / "z50_opt.npy", z50_opt)
    np.save(od / "szn_opt.npy", szn_opt)
    np.save(od / "chi2_opt.npy", chi2_opt)
    np.save(od / "odds_opt.npy", odds_opt)

    summary = dict(
        n_candidates=int(len(rows)),
        mref_max=mref_max,
        z_min=z_min,
        wise_matched_frac=round(float(res["wise_matched"].mean()), 4),
        ok_w1_frac=round(float(res["ok_w"][:, 0].mean()), 4),
        ok_w2_frac=round(float(res["ok_w"][:, 1].mean()), 4),
    )
    (OUT_ROOT / "products" / "widefield_match_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved wide-field dataset -> {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["spec", "widefield", "both"], default="both")
    ap.add_argument("--mref-max", type=float, default=23.5)
    ap.add_argument("--z-min", type=float, default=0.45)
    args = ap.parse_args()
    if args.mode in ("spec", "both"):
        run_spec()
    if args.mode in ("widefield", "both"):
        run_widefield(mref_max=args.mref_max, z_min=args.z_min)


if __name__ == "__main__":
    main()
