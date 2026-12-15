#!/usr/bin/env python3
"""Download a 100%-complete (untruncated) Euclid Q1 MER truth catalog over EDF-N.

Queries ESA Euclid TAP (q1.mer_catalogue) on a 2D (RA, Dec) grid with recursive
subdivision whenever a cell hits the 50,000-row synchronous TAP cap, guaranteeing
zero truncation. Keeps VIS detections brighter than VIS ~ 25.0 (flux_detection_total > 0.36 uJy).
"""
import io
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

TAP_URL = "https://eas.esac.esa.int/tap-server/tap/sync"
TAP_CAP = 50000
COLS = [
    "object_id",
    "right_ascension",
    "declination",
    "vis_det",
    "point_like_prob",
    "point_like_flag",
    "extended_prob",
    "extended_flag",
    "spurious_prob",
    "spurious_flag",
    "det_quality_flag",
    "fwhm",
    "mu_max",
    "kron_radius",
    "semimajor_axis",
    "ellipticity",
    "flux_detection_total",
    "flux_vis_psf",
    "flux_vis_2fwhm_aper",
    "flux_r_ext_megacam_2fwhm_aper",
    "gaia_id",
    "gaia_match_quality",
]

OUT_DIR = "/project/6001537/cmurray/sharp_seeing_sg_sep/data/euclid_cells"
OUT_PATH = "/project/6001537/cmurray/sharp_seeing_sg_sep/data/euclid_q1_edfn.parquet"


def query_box(ra0, ra1, dec0, dec1):
    sql = (
        f"SELECT {','.join(COLS)} FROM q1.mer_catalogue "
        f"WHERE right_ascension >= {ra0:.5f} AND right_ascension < {ra1:.5f} "
        f"AND declination >= {dec0:.5f} AND declination < {dec1:.5f} "
        f"AND vis_det = 1 AND flux_detection_total > 0.36"
    )
    url = TAP_URL + "?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sql}
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "unions-psf-study/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
            df = pd.read_csv(io.BytesIO(raw))
            for c in df.columns:
                if c in ("right_ascension", "declination", "object_id", "gaia_id"):
                    continue
                if df[c].dtype == np.float64:
                    df[c] = df[c].astype(np.float32)
            return df
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"Box [{ra0},{ra1})x[{dec0},{dec1}) failed: {e}") from e
            time.sleep(4 * (attempt + 1))


def fetch_box_complete(ra0, ra1, dec0, dec1, depth=0):
    df = query_box(ra0, ra1, dec0, dec1)
    if len(df) >= TAP_CAP - 1:
        if depth >= 4:
            raise RuntimeError(f"Still hit TAP cap at depth {depth} for [{ra0},{ra1})x[{dec0},{dec1})")
        if (ra1 - ra0) * np.cos(np.radians(0.5 * (dec0 + dec1))) >= (dec1 - dec0):
            rm = 0.5 * (ra0 + ra1)
            return pd.concat(
                [fetch_box_complete(ra0, rm, dec0, dec1, depth + 1),
                 fetch_box_complete(rm, ra1, dec0, dec1, depth + 1)],
                ignore_index=True,
            )
        else:
            dm = 0.5 * (dec0 + dec1)
            return pd.concat(
                [fetch_box_complete(ra0, ra1, dec0, dm, depth + 1),
                 fetch_box_complete(ra0, ra1, dm, dec1, depth + 1)],
                ignore_index=True,
            )
    return df


def fetch_cell(cell_id, ra0, ra1, dec0, dec1):
    path = os.path.join(OUT_DIR, f"cell_{cell_id:03d}.parquet")
    if os.path.exists(path) and os.path.getsize(path) > 500:
        n = len(pd.read_parquet(path, columns=["object_id"]))
        return cell_id, n, "cached"
    df = fetch_box_complete(ra0, ra1, dec0, dec1)
    df.to_parquet(path, index=False)
    return cell_id, len(df), "downloaded"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # Full EDF-N footprint: RA [262.0, 277.2] (16 bins), Dec [63.0, 69.0] (12 bins) -> 192 cells
    ra_edges = np.linspace(262.0, 277.2, 17)
    dec_edges = np.linspace(63.0, 69.0, 13)
    cells = []
    cid = 0
    for i in range(len(ra_edges) - 1):
        for j in range(len(dec_edges) - 1):
            cells.append((cid, ra_edges[i], ra_edges[i + 1], dec_edges[j], dec_edges[j + 1]))
            cid += 1

    t0 = time.time()
    total = 0
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_cell, *c) for c in cells]
        for fut in as_completed(futs):
            cell_id, n, status = fut.result()
            total += n
            done += 1
            if done % 24 == 0 or done == len(cells):
                print(f"Progress {done}/{len(cells)} cells, {total:,} rows, {time.time()-t0:.1f}s", flush=True)

    dfs = [pd.read_parquet(os.path.join(OUT_DIR, f"cell_{c[0]:03d}.parquet")) for c in cells]
    full = pd.concat(dfs, ignore_index=True)
    # Verify uniqueness of object_id
    n_uniq = full["object_id"].nunique()
    if n_uniq != len(full):
        full = full.drop_duplicates(subset=["object_id"])
    full.to_parquet(OUT_PATH, index=False)
    print(f"Saved {len(full):,} untruncated Euclid Q1 EDF-N rows (VIS < 25.0) to {OUT_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
