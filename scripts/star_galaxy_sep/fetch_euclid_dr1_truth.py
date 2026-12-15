#!/usr/bin/env python3
"""Download untruncated Euclid DR1 MER/VIS truth catalogues (VIS < 25.0) from ESA IDR SAS.

Stages both:
  - DR1 EDF-N Deep (`catalogue.mer_catalogue_deep_survey`, DR1_R1, ~4.9M sources, |b| ~ 30 deg)
  - DR1 Wide North (`catalogue.mer_catalogue_wide_survey`, DR1_R2, ~6.8M sources across |b| = 26-60 deg)

Each chunk is fetched as an async TAP FITS job (<= 2M rows), converted to compact Parquet,
and immediately removed from the SAS server-side job store.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astroquery.esa.euclid import EuclidClass

OUT_DIR = Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/chunks")
CRED_FILE = os.environ.get("EUCLID_SAS_CREDENTIALS", "/home/cmurray/.euclid_sas_credentials")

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
    "deblended_flag",
    "blended_prob",
    "binary_flag",
    "data_set_release",
]

# (chunk_name, field_group, table, ra0, ra1, dec0, dec1)
CHUNKS = [
    ("dr1_edfn_deep_0", "dr1_edfn_deep", "catalogue.mer_catalogue_deep_survey", 262.0, 265.8, 63.0, 69.0),
    ("dr1_edfn_deep_1", "dr1_edfn_deep", "catalogue.mer_catalogue_deep_survey", 265.8, 269.6, 63.0, 69.0),
    ("dr1_edfn_deep_2", "dr1_edfn_deep", "catalogue.mer_catalogue_deep_survey", 269.6, 273.4, 63.0, 69.0),
    ("dr1_edfn_deep_3", "dr1_edfn_deep", "catalogue.mer_catalogue_deep_survey", 273.4, 277.2, 63.0, 69.0),
    ("dr1_wide_b28_0", "dr1_wide_b28", "catalogue.mer_catalogue_wide_survey", 268.0, 276.0, 56.0, 61.0),
    ("dr1_wide_b41_0", "dr1_wide_b41", "catalogue.mer_catalogue_wide_survey", 140.0, 144.0, 64.0, 69.0),
    ("dr1_wide_b41_1", "dr1_wide_b41", "catalogue.mer_catalogue_wide_survey", 144.0, 148.0, 64.0, 69.0),
    ("dr1_wide_b47_0", "dr1_wide_b47", "catalogue.mer_catalogue_wide_survey", 180.0, 185.0, 65.0, 70.0),
    ("dr1_wide_b47_1", "dr1_wide_b47", "catalogue.mer_catalogue_wide_survey", 185.0, 190.0, 65.0, 70.0),
    ("dr1_wide_b57_0", "dr1_wide_b57", "catalogue.mer_catalogue_wide_survey", 180.0, 195.0, 55.0, 65.0),
    ("dr1_wide_b57_1", "dr1_wide_b57", "catalogue.mer_catalogue_wide_survey", 195.0, 215.0, 55.0, 65.0),
]


def fits_to_df(fits_path: Path) -> pd.DataFrame:
    with fits.open(fits_path, memmap=False) as hdul:
        data = hdul[1].data
        out = {}
        for col in data.names:
            arr = np.asarray(data[col])
            # Convert big-endian FITS arrays to native byte order for pyarrow
            if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "!" ):
                arr = arr.byteswap().view(arr.dtype.newbyteorder("="))
            lc = col.lower()
            if arr.dtype.kind in ("S", "U", "O"):
                out[lc] = np.array([x.decode("utf-8").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip() for x in arr])
            elif lc in ("right_ascension", "declination", "object_id", "gaia_id"):
                out[lc] = arr
            elif arr.dtype == np.float64:
                out[lc] = arr.astype(np.float32)
            else:
                out[lc] = arr
    return pd.DataFrame(out)


def fetch_one(idx: int):
    name, group, table, ra0, ra1, dec0, dec1 = CHUNKS[idx]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = OUT_DIR / f"{name}.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 10000:
        n = len(pd.read_parquet(out_pq, columns=["object_id"]))
        print(f"[{name}] already cached: {n:,} rows -> {out_pq}", flush=True)
        return

    client = EuclidClass(environment="IDR")
    client.login(credentials_file=CRED_FILE)
    print(f"[{name}] logged in; querying {table} RA[{ra0},{ra1}) Dec[{dec0},{dec1})", flush=True)

    adql = (
        f"SELECT {', '.join(COLS)} FROM {table} "
        f"WHERE right_ascension >= {ra0} AND right_ascension < {ra1} "
        f"AND declination >= {dec0} AND declination < {dec1} "
        f"AND vis_det = 1 AND flux_detection_total > 0.36"
    )
    tmp_fits = OUT_DIR / f"{name}.tmp.fits"
    for attempt in range(4):
        try:
            t0 = time.time()
            if tmp_fits.exists():
                tmp_fits.unlink()
            job = client.launch_job_async(
                adql, output_format="fits", dump_to_file=True, output_file=str(tmp_fits)
            )
            try:
                client.remove_jobs([job.jobid])
            except Exception as exc:
                print(f"[{name}] warning removing job {job.jobid}: {exc}", flush=True)
            df = fits_to_df(tmp_fits)
            tmp_fits.unlink()
            df.to_parquet(out_pq, index=False)
            print(
                f"[{name}] wrote {len(df):,} rows ({out_pq.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s",
                flush=True,
            )
            return
        except Exception as exc:
            print(f"[{name}] attempt {attempt} failed: {exc}", flush=True)
            if tmp_fits.exists():
                tmp_fits.unlink()
            if attempt == 3:
                raise
            time.sleep(30 * (attempt + 1))


if __name__ == "__main__":
    idx = int(sys.argv[1])
    fetch_one(idx)
