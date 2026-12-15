#!/usr/bin/env python3
"""Fetch and slim Legacy Surveys DR9 North + South sweeps covering UNIONS DR6.

Keeps forced unWISE W1/W2 photometry (and basic flags/depths) for every non-DUP
source with DEC >= 28.8 deg in the 254 sweeps overlapping UNIONS DR6 (202 DR9N + 52 DR9S).
Streams each FITS sweep to /scratch, writes a compact zstd parquet to OUT_DIR, and deletes
the raw FITS immediately.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitsio
import numpy as np
import pandas as pd

URLS = {
    "dr9n": "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/north/sweep/9.0/",
    "dr9s": "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/south/sweep/9.0/",
}
SWEEPLISTS = {
    "dr9n": Path("/project/6001537/cmurray/spherex-allsky/catalogues/sweeplists/dr9n.txt"),
    "dr9s": Path("/project/6001537/cmurray/spherex-allsky/catalogues/sweeplists/dr9s.txt"),
}
SPEC_NPZ = Path("/project/6001537/cmurray/zsed_unions/data/spec.npz")
HIGHZ_PARQUET = Path("/project/6001537/cmurray/highz_frostz_sample/products/highz_unions_frostz_clean_z04_12.parquet")
DEFAULT_OUT = Path("/project/6001537/cmurray/highz_frostz_unwise/sweeps")
TMP_DIR = Path("/scratch/cmurray/highz_frostz_unwise_tmp")

COLS = [
    "RA", "DEC", "TYPE", "MASKBITS",
    "WISEMASK_W1", "WISEMASK_W2",
    "FLUX_W1", "FLUX_IVAR_W1", "MW_TRANSMISSION_W1",
    "FLUX_W2", "FLUX_IVAR_W2", "MW_TRANSMISSION_W2",
    "PSFDEPTH_W1", "FLUX_R", "FLUX_Z",
]


def parse_sweep(name: str) -> tuple[int, int, int, int]:
    p = name.strip().replace(".fits", "").split("-")
    def pdm(s: str) -> tuple[int, int]:
        return int(s[:3]), (1 if s[3] == "p" else -1) * int(s[4:7])
    r0, d0 = pdm(p[1])
    r1, d1 = pdm(p[2])
    return r0, r1, d0, d1


def get_unions_boxes() -> set[tuple[int, int]]:
    spec = np.load(SPEC_NPZ)
    use = spec["use"]
    ra_s, dec_s = spec["ra"][use], spec["dec"][use]
    boxes = set(zip((ra_s // 10).astype(int) * 10, (np.floor(dec_s / 5)).astype(int) * 5))
    hz = pd.read_parquet(HIGHZ_PARQUET, columns=["ra", "dec"])
    boxes |= set(zip((hz["ra"].to_numpy() // 10).astype(int) * 10, (np.floor(hz["dec"].to_numpy() / 5)).astype(int) * 5))
    return boxes


def fetch_one(task: tuple[str, str], out_dir: Path) -> tuple[str, int, str]:
    tag, name = task
    sub_dir = out_dir / tag
    sub_dir.mkdir(parents=True, exist_ok=True)
    dst = sub_dir / name.replace(".fits", ".parquet")
    if dst.exists() and dst.stat().st_size > 1000:
        return f"{tag}/{name}", -1, "cached"

    tmp = TMP_DIR / f"{tag}_{name}"
    try:
        subprocess.run(
            [
                "curl", "-sSfL",
                "--retry", "5", "--retry-delay", "10", "--retry-all-errors",
                "--connect-timeout", "60", "--speed-time", "120", "--speed-limit", "10000",
                "-o", str(tmp), URLS[tag] + name,
            ],
            check=True,
        )
        with fitsio.FITS(str(tmp)) as f:
            h = f[1]
            avail = set(h.get_colnames())
            use_cols = [c for c in COLS if c in avail]
            d = h.read(columns=use_cols)
        d = d.astype(d.dtype.newbyteorder("="))
        typ = np.char.strip(d["TYPE"].astype(str))
        keep = (
            (d["DEC"] >= 28.8)
            & (typ != "DUP")
            & ((d["FLUX_IVAR_W1"] > 0) | (d["FLUX_IVAR_W2"] > 0))
        )
        out_dict = {}
        for c in d.dtype.names:
            arr = d[c][keep]
            if c == "TYPE":
                out_dict[c.lower()] = typ[keep]
            elif arr.dtype.kind in "SU":
                out_dict[c.lower()] = arr.astype(str)
            else:
                out_dict[c.lower()] = arr
        df = pd.DataFrame(out_dict)
        tmp_pq = dst.with_suffix(".tmp")
        df.to_parquet(tmp_pq, compression="zstd", index=False)
        tmp_pq.rename(dst)
        return f"{tag}/{name}", len(df), "ok"
    except Exception as e:
        return f"{tag}/{name}", 0, f"FAIL: {repr(e)[:200]}"
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    boxes = get_unions_boxes()
    tasks: list[tuple[str, str]] = []
    for tag in ("dr9n", "dr9s"):
        names = [n.strip() for n in open(SWEEPLISTS[tag]) if n.strip()]
        ov = [n for n in names if (parse_sweep(n)[0], parse_sweep(n)[2]) in boxes]
        for n in ov:
            tasks.append((tag, n))
    print(f"Total UNIONS-overlapping sweeps to fetch: {len(tasks)} (boxes={len(boxes)})", flush=True)

    t0 = time.time()
    n_done, n_fail, total_rows = 0, 0, 0
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futs = [pool.submit(fetch_one, t, args.out) for t in tasks]
        for fut in as_completed(futs):
            label, nrows, status = fut.result()
            n_done += 1
            if nrows > 0:
                total_rows += nrows
            if status.startswith("FAIL"):
                n_fail += 1
                print(f"[{n_done}/{len(tasks)}] {label}: {status}", flush=True)
            elif n_done % 20 == 0 or n_done == len(tasks):
                dt = time.time() - t0
                print(f"[{n_done}/{len(tasks)}] {label}: rows={nrows} ({status}) | total_new_rows={total_rows:,} | elapsed={dt:.1f}s", flush=True)
    print(f"DONE in {time.time() - t0:.1f}s: {n_done} processed, {n_fail} failed, {total_rows:,} new rows.", flush=True)


if __name__ == "__main__":
    main()
