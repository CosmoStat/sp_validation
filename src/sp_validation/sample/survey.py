"""Survey statistics of the calibrated sample on its full and tomographic footprints.

    python -m sp_validation.sample.survey <sample: release directory or .tar> \\
        --footprint <footprint.fits> --footprint-tomo <footprint_tomo.fits> \\
        [--out survey.json] [--out-tomo survey_tomo.json]

Streams the HATS partitions of ``catalogs/calibrated`` once to compute rows,
survey area, ``n_eff``, per-component ``sigma_e`` (of each sample's own
recalibrated shear ``R_k⁻¹ R_all e`` minus its weighted mean), ``sum_w``,
``sum_w2``, tile counts and the ``nside=256`` analytic-to-measured shape-noise
variance ratio on both footprints.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from cs_util.cat import mask_area_deg2

from .. import bundle, io, response

NOISE_NSIDE = 256


def _tile_keys(tile_ids):
    return np.rint(np.asarray(tile_ids, dtype=np.float64) * 1000.0).astype(np.int64)


def _sample_moments(e1, e2, w, recal):
    """Additive moments of ``recal @ [e1, e2]`` weighted by ``w``."""
    if len(w) == 0:
        return np.zeros(7, dtype=np.float64)
    g1 = recal[0, 0] * e1 + recal[0, 1] * e2
    g2 = recal[1, 0] * e1 + recal[1, 1] * e2
    w2 = w * w
    return np.array(
        [
            float(np.sum(w)),
            float(np.sum(w2)),
            float(np.sum(w * g1)),
            float(np.sum(w * g2)),
            float(np.sum(w2 * g1)),
            float(np.sum(w2 * g2)),
            float(np.sum(w2 * (g1 * g1 + g2 * g2))),
        ],
        dtype=np.float64,
    )


def _moments_to_stats(moments, area_deg2):
    sum_w, sum_w2, sw_g1, sw_g2, sw2_g1, sw2_g2, sw2_g2sq = moments
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return {
            "n_eff": 0.0,
            "sigma_e": 0.0,
            "sum_w": float(sum_w),
            "sum_w2": float(sum_w2),
            "sigma_e_per_component": 0.0,
        }
    c1 = sw_g1 / sum_w
    c2 = sw_g2 / sum_w
    sum_w2_e2 = (
        sw2_g2sq - 2.0 * c1 * sw2_g1 - 2.0 * c2 * sw2_g2 + (c1 * c1 + c2 * c2) * sum_w2
    )
    sigma_e = float(np.sqrt(max(sum_w2_e2, 0.0) / (2.0 * sum_w2)))
    n_eff = float((sum_w * sum_w) / (area_deg2 * 3600.0 * sum_w2))
    return {
        "n_eff": n_eff,
        "sigma_e": sigma_e,
        "sum_w": float(sum_w),
        "sum_w2": float(sum_w2),
        "sigma_e_per_component": sigma_e,
    }


def _recal_matrices(record, bin_ids):
    """Map each sample name to ``R_sample⁻¹ R_all`` (identity for ``all``)."""
    matrices = {"all": np.eye(2, dtype=np.float64)}
    if record is None or "R" not in record:
        for b in bin_ids:
            matrices[f"bin{b}"] = np.eye(2, dtype=np.float64)
        return matrices
    r_all = np.asarray(record["R"], dtype=np.float64)
    bin_col = (record.get("bins") or {}).get("column", "TOM_BIN_ID")
    for b in bin_ids:
        r_bin = response.sample_response(record, bin_col, b)
        matrices[f"bin{b}"] = np.linalg.solve(r_bin, r_all)
    return matrices


def compute(
    catalogue,
    footprint_full,
    footprint_tomo,
    *,
    workers=None,
):
    """Compute ``(survey, survey_tomo)`` dictionaries for HATS ``catalogue``."""
    catalogue = Path(catalogue)
    record = io.read_record(catalogue)
    w_col = f"w_{record['weights']}" if record and "weights" in record else "w_des"
    bin_col = (record.get("bins") or {}).get("column", "TOM_BIN_ID") if record else "TOM_BIN_ID"

    files = sorted(glob.glob(f"{catalogue}/dataset/**/*.parquet", recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {catalogue}/dataset")
    schema = set(pq.read_schema(files[0]).names)
    dec_col = "Dec" if "Dec" in schema else "DEC"
    has_bins = bin_col in schema
    has_tiles = "TILE_ID" in schema

    fp_full = hp.read_map(str(footprint_full), dtype=np.uint8)
    fp_tomo = hp.read_map(str(footprint_tomo), dtype=np.uint8)
    nside_full = hp.npix2nside(len(fp_full))
    nside_tomo = hp.npix2nside(len(fp_tomo))
    area_full = float(mask_area_deg2(fp_full))
    area_tomo = float(mask_area_deg2(fp_tomo))

    record_bins = sorted(
        int(k) for k in ((record or {}).get("bins") or {}).get("records", {})
    )
    matrices = _recal_matrices(record, record_bins)

    cols = ["RA", dec_col, "e1", "e2", w_col]
    if has_bins:
        cols.append(bin_col)
    if has_tiles:
        cols.append("TILE_ID")

    npix256 = hp.nside2npix(NOISE_NSIDE)

    def _process_file(path):
        table = pq.read_table(path, columns=cols)
        ra = table["RA"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        dec = table[dec_col].to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        e1 = table["e1"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        e2 = table["e2"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        w = table[w_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)

        moments = {"all": _sample_moments(e1, e2, w, matrices["all"])}
        bin_counts = {}
        pix_w = {}
        binned_w_tot = 0.0
        binned_w_in = 0.0
        tiles_all = set()
        tiles_tomo = set()

        if has_tiles and len(ra):
            tkeys = _tile_keys(table["TILE_ID"].to_numpy(zero_copy_only=False))
            tiles_all.update(np.unique(tkeys).tolist())
        else:
            tkeys = None

        if has_bins and len(ra):
            tb = table[bin_col].to_numpy(zero_copy_only=False)
            uniq, cnts = np.unique(tb, return_counts=True)
            for b, c in zip(uniq.tolist(), cnts.tolist()):
                bin_counts[int(b)] = int(c)
            pos = tb > 0
            if np.any(pos):
                if tkeys is not None:
                    tiles_tomo.update(np.unique(tkeys[pos]).tolist())
                pix_tomo = hp.ang2pix(nside_tomo, ra[pos], dec[pos], lonlat=True)
                in_fp = fp_tomo[pix_tomo] > 0
                w_pos = w[pos]
                binned_w_tot = float(np.sum(w_pos))
                binned_w_in = float(np.sum(w_pos[in_fp]))
                pix256_pos = hp.ang2pix(NOISE_NSIDE, ra[pos], dec[pos], lonlat=True)
                tb_pos = tb[pos]
                e1_pos, e2_pos = e1[pos], e2[pos]
                for b in np.unique(tb_pos).tolist():
                    b = int(b)
                    key = f"bin{b}"
                    sel = tb_pos == b
                    recal = matrices.get(key, np.eye(2, dtype=np.float64))
                    moments[key] = _sample_moments(
                        e1_pos[sel], e2_pos[sel], w_pos[sel], recal
                    )
                    pix_w[key] = np.bincount(
                        pix256_pos[sel], weights=w_pos[sel], minlength=npix256
                    )

        return (
            len(ra),
            moments,
            bin_counts,
            pix_w,
            binned_w_tot,
            binned_w_in,
            tiles_all,
            tiles_tomo,
        )

    n_workers = workers or min(32, int(os.environ.get("OMP_NUM_THREADS", 8)))
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        parts = list(pool.map(_process_file, files))

    total_rows = 0
    total_moments = {"all": np.zeros(7, dtype=np.float64)}
    total_bin_counts = {}
    total_pix_w = {}
    binned_w_tot = 0.0
    binned_w_in = 0.0
    all_tiles = set()
    tomo_tiles = set()

    for (
        n_rows,
        m_part,
        bc_part,
        pw_part,
        bw_tot,
        bw_in,
        ta,
        tt,
    ) in parts:
        total_rows += n_rows
        for key, arr in m_part.items():
            if key in total_moments:
                total_moments[key] += arr
            else:
                total_moments[key] = arr.copy()
        for b, cnt in bc_part.items():
            total_bin_counts[b] = total_bin_counts.get(b, 0) + cnt
        for key, arr in pw_part.items():
            if key in total_pix_w:
                total_pix_w[key] += arr
            else:
                total_pix_w[key] = arr.copy()
        binned_w_tot += bw_tot
        binned_w_in += bw_in
        all_tiles.update(ta)
        tomo_tiles.update(tt)

    bin_ids = sorted(b for b in total_bin_counts if b > 0)
    all_stats = _moments_to_stats(total_moments["all"], area_full)
    all_sum_w = all_stats["sum_w"]
    all_stats["weight_fraction"] = 1.0 if all_sum_w > 0 else 0.0

    survey_samples = {"all": all_stats}
    tomo_samples = {}
    pix256_area_deg2 = float(hp.nside2pixarea(NOISE_NSIDE, degrees=True))

    for b in bin_ids:
        key = f"bin{b}"
        m = total_moments[key]
        full_entry = _moments_to_stats(m, area_full)
        full_entry["weight_fraction"] = (
            float(full_entry["sum_w"] / all_sum_w) if all_sum_w > 0 else 0.0
        )
        survey_samples[key] = full_entry

        tomo_entry = _moments_to_stats(m, area_tomo)
        pw = total_pix_w[key]
        sum_w = tomo_entry["sum_w"]
        if sum_w > 0:
            w_inhom = float(np.sum(pw * pw) / (sum_w * sum_w))
            tomo_entry["noise_ratio_nside256"] = {
                "full_area": (area_full / pix256_area_deg2) * w_inhom,
                "tomographic_area": (area_tomo / pix256_area_deg2) * w_inhom,
            }
        else:
            tomo_entry["noise_ratio_nside256"] = {
                "full_area": 0.0,
                "tomographic_area": 0.0,
            }
        tomo_samples[key] = tomo_entry

    survey = {
        "rows": int(total_rows),
        "area_deg2": area_full,
        "nside": int(nside_full),
        "bin_counts": {str(b): int(total_bin_counts[b]) for b in sorted(total_bin_counts)},
        "samples": survey_samples,
    }
    survey_tomo = {
        "nside": int(nside_tomo),
        "area_deg2": area_tomo,
        "full_area_deg2": area_full,
        "tiles": {
            "all": int(len(all_tiles)),
            "tomographic": int(len(tomo_tiles)),
        },
        "binned_weight_in_footprint": (
            float(binned_w_in / binned_w_tot) if binned_w_tot > 0 else 0.0
        ),
        "samples": tomo_samples,
    }
    return survey, survey_tomo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", help="release directory or .tar")
    parser.add_argument("--footprint", required=True, help="full footprint FITS")
    parser.add_argument(
        "--footprint-tomo", required=True, help="tomographic footprint FITS"
    )
    parser.add_argument("--out", help="write survey.json here")
    parser.add_argument("--out-tomo", help="write survey_tomo.json here")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    if not args.out and not args.out_tomo:
        parser.error("provide --out and/or --out-tomo")

    with bundle.reading(args.sample) as sample:
        survey, survey_tomo = compute(
            Path(sample) / "catalogs" / "calibrated",
            args.footprint,
            args.footprint_tomo,
            workers=args.workers,
        )
    if args.out:
        Path(args.out).write_text(json.dumps(survey, indent=1) + "\n")
    if args.out_tomo:
        Path(args.out_tomo).write_text(json.dumps(survey_tomo, indent=1) + "\n")


if __name__ == "__main__":
    main()
