"""Lay out calibrated footprint units as one release tree that the catalogue
analysis reads like a built release.

The v2.1.0 campaign calibrates its sky unit by unit (the scorecard,
``sp_validation.scorecard.catalogues``): each unit directory holds
``galaxies.parquet`` (calibrated ``e1, e2`` with the unit's own response and
additive bias, DES weight ``w``, the release's tomographic bin), ``stars.parquet``
(every PSF star of the unit's exposures), ``record.json`` (the unit's
calibration record, the release's layout) and ``meta.json`` (its tiles and
area). This script writes, under ``output``:

- ``catalogs/calibrated/``: every unit's galaxies in the release's columns, as
  a HATS catalogue at order 5, with one calibration record in
  ``hats.properties``: the units' responses and additive biases averaged with
  their weight sums as weights, their counts summed, their jackknife
  covariances combined as independent, the survey statistics of the union, and
  under ``bins`` each tomographic bin's record combined the same way;
- ``catalogs/stars/`` and ``catalogs/psf/`` (the PSF model's ellipticity at the
  galaxies' positions), as HATS catalogues;
- ``masks/footprint-nside4096-ring.fits``: the occupied pixels;
- ``nz/calibration/``: the n(z) calibration the units' bins come from (the
  release's: the units assign bins with its SOM model), unpacked;
- ``units.json`` and ``MD5SUMS``.

    python scripts/assembly/build_units_release.py <output> <unit dir>... \\
        --nz-calibration <nz_calibration.tar> --name v2.1.0-rc.2-units --workers 32

Run it inside the project's container in a Slurm job.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import healpy as hp
import lsdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sp_validation import bundle, io
from sp_validation.assembly.object_id import OBJECT_ID
from sp_validation.hats import code_commit, dask_client, write_hats

NSIDE = 4096
ORDER = 5
MATRICES = ("R", "R_shear", "R_selection", "R_joint", "R_total", "c_e", "c_g")
STAR_COLUMNS = (
    "X", "Y", "RA", "DEC",
    "HSM_G1_PSF", "HSM_G2_PSF", "HSM_T_PSF",
    "HSM_M4_1_PSF", "HSM_M4_2_PSF", "HSM_RHO4_PSF",
    "HSM_G1_STAR", "HSM_G2_STAR", "HSM_T_STAR",
    "HSM_M4_1_STAR", "HSM_M4_2_STAR", "HSM_RHO4_STAR",
    "HSM_FLAG_PSF", "HSM_FLAG_STAR", "MAG", "SNR", "CCD_NB", "EXPOSURE",
)  # fmt: skip


def combined(records):
    """One calibration record from independent units' records: weight-sum
    averages of the responses and additive biases, summed counts, and the
    jackknife covariance of the average."""
    weights = np.array([r["branch_weight_sums"]["ns"] for r in records])
    f = weights / weights.sum()
    out = {k: v for k, v in records[0].items() if k not in ("bins", "weight_table")}
    for key in MATRICES:
        if key in records[0]:
            out[key] = np.tensordot(f, [np.array(r[key]) for r in records], 1).tolist()
    for key in ("branch_counts", "branch_weight_sums"):
        out[key] = {
            b: type(records[0][key][b])(sum(r[key][b] for r in records))
            for b in records[0][key]
        }
    out["covariance"] = np.tensordot(
        f**2, [np.array(r["covariance"]) for r in records], 1
    ).tolist()
    return out


def frame(unit):
    """The unit's galaxies in the release's columns."""
    t = pq.read_table(unit / "galaxies.parquet").to_pandas()
    oid = t["OBJECT_ID"].to_numpy(np.int64)
    return pd.DataFrame(
        {
            "RA": t["RA"].to_numpy(float),
            "Dec": t["Dec"].to_numpy(float),
            "e1": t["e1"].to_numpy(float),
            "e2": t["e2"].to_numpy(float),
            "w_des": t["w"].to_numpy(float),
            "e1_PSF": t["e1_PSF"].to_numpy(float),
            "e2_PSF": t["e2_PSF"].to_numpy(float),
            "SIZE_RATIO": t["SIZE_RATIO"].to_numpy(float),
            "SNR": t["SNR"].to_numpy(float),
            "N_EPOCH": t["N_EPOCH"].to_numpy(np.int16),
            "TILE_KEY": t["TILE_KEY"].to_numpy(np.int32),
            "TILE_ID": t["TILE_KEY"].to_numpy(float) / 1000.0,
            "NUMBER": (oid % 1_000_000).astype(np.int32),
            OBJECT_ID: oid,
            "TOM_BIN_ID": t["TOM_BIN_ID"].to_numpy(np.int8),
        }
    )


def catalogue(df, ra="RA", dec="Dec"):
    return lsdb.from_dataframe(
        df,
        ra_column=ra,
        dec_column=dec,
        lowest_order=ORDER,
        highest_order=ORDER,
        drop_empty_siblings=False,
    )


def survey(gal, footprint):
    """Occupied-pixel footprint, written to ``footprint``, and the sample's
    survey statistics as the release records them."""
    pix = np.unique(hp.ang2pix(NSIDE, gal["RA"], gal["Dec"], lonlat=True))
    mask = np.zeros(hp.nside2npix(NSIDE), dtype=np.uint8)
    mask[pix] = 1
    footprint.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(
        footprint,
        mask,
        nest=False,
        dtype=np.uint8,
        extra_header=[("COORDSYS", "C"), ("MASKTYPE", "OCCUPIED")],
        overwrite=True,
    )
    area = float(mask.sum() * hp.nside2pixarea(NSIDE, degrees=True))
    w = gal["w_des"].to_numpy()
    sum_w, sum_w2 = float(w.sum()), float((w**2).sum())
    e2 = gal["e1"].to_numpy() ** 2 + gal["e2"].to_numpy() ** 2
    stats = dict(
        n_eff=sum_w**2 / (area * 3600.0 * sum_w2),
        sigma_e=float(np.sqrt(np.sum(w**2 * e2) / (2 * sum_w2))),
        sum_w=sum_w,
        sum_w2=sum_w2,
    )
    return dict(rows=len(gal), area_deg2=area, nside=NSIDE, samples={"all": stats})


def md5sums(root):
    lines = []
    for p in sorted(q for q in root.rglob("*") if q.is_file() and q.name != "MD5SUMS"):
        h = hashlib.md5()
        with open(p, "rb") as f:
            while block := f.read(1 << 24):
                h.update(block)
        lines.append(f"{h.hexdigest()}  {p.relative_to(root).as_posix()}")
    (root / "MD5SUMS").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("units", nargs="+", type=Path)
    parser.add_argument("--nz-calibration", required=True)
    parser.add_argument("--name", required=True, help="the tree's snapshot name")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    out = args.output
    metas = {u.name: json.loads((u / "meta.json").read_text()) for u in args.units}
    records = [json.loads((u / "record.json").read_text()) for u in args.units]
    tiles = sorted(t for m in metas.values() for t in m["tiles"])
    if len(set(tiles)) != len(tiles):
        raise ValueError("units overlap")

    gal = pd.concat([frame(u) for u in args.units], ignore_index=True)
    record = combined(records)
    binned = [r for r in records if r.get("bins")]
    bin_ids = sorted({b for r in binned for b in r["bins"]["records"]})
    record["bins"] = {
        "column": "TOM_BIN_ID",
        "records": {
            b: combined(
                [r["bins"]["records"][b] for r in binned if b in r["bins"]["records"]]
            )
            for b in bin_ids
        },
    }
    record.update(
        weight_table=records[0]["weight_table"],
        weight_table_note="the first unit's; each unit fits its own table",
        raw_rows=sum(m["cut_flow"]["read"] for m in metas.values()),
        preselection=sum(
            m["cut_flow"]["NGMIX_G2_PSF_ORIG_NOSHEAR"] for m in metas.values()
        ),
        selected_rows=len(gal),
        survey=survey(gal, out / "masks" / f"footprint-nside{NSIDE}-ring.fits"),
        snapshot={
            "name": args.name,
            "tiles": len(tiles),
            "manifest_sha256": hashlib.sha256("\n".join(tiles).encode()).hexdigest(),
        },
        units=sorted(metas),
        code_commit=code_commit(),
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    snap = record["snapshot"]
    properties = {
        "ra_column": "RA",
        "dec_column": "Dec",
        "snapshot_name": snap["name"],
        "snapshot_tiles": snap["tiles"],
        "snapshot_manifest_sha256": snap["manifest_sha256"],
        "code_commit": record["code_commit"],
    }
    psf = gal[["RA", "Dec", "e1_PSF", "e2_PSF", OBJECT_ID]].rename(
        columns={"e1_PSF": "e1", "e2_PSF": "e2"}
    )
    stars = pd.concat(
        [
            pd.read_parquet(u / "stars.parquet", columns=list(STAR_COLUMNS))
            for u in args.units
        ],
        ignore_index=True,
    )
    stars[OBJECT_ID] = pd.array([None] * len(stars), dtype=pd.ArrowDtype(pa.int64()))
    with dask_client(args.workers):
        write_hats(
            catalogue(gal),
            out / "catalogs" / "calibrated",
            name="calibrated",
            builder="scripts/assembly/build_units_release.py",
            properties={
                **properties,
                io.CALIBRATION_PROPERTY: json.dumps(
                    record, separators=(",", ":"), default=float
                ),
            },
        )
        write_hats(
            catalogue(psf),
            out / "catalogs" / "psf",
            name="psf",
            builder="scripts/assembly/build_units_release.py",
            properties=properties,
        )
        write_hats(
            catalogue(stars, dec="DEC"),
            out / "catalogs" / "stars",
            name="stars",
            builder="scripts/assembly/build_units_release.py",
            properties=properties,
        )
    bundle.unpack_into(args.nz_calibration, out / "nz" / "calibration")
    (out / "units.json").write_text(
        json.dumps({"units": metas, "record": record}, indent=1, default=float) + "\n"
    )
    md5sums(out)
    print(
        json.dumps({"rows": len(gal), "tiles": len(tiles), "survey": record["survey"]})
    )


if __name__ == "__main__":
    main()
