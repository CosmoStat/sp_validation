"""Patch catalogues: a stack's ShapePipe products and v2.0.1, on the same tiles.

A patch catalogue is a directory holding

- ``galaxies.parquet``: one row per selected galaxy, the columns of
  :data:`GALAXY_COLUMNS`;
- ``stars.parquet``: one row per PSF star and exposure, :data:`STAR_COLUMNS`;
- ``record.json``: the calibration record (``R``, ``c_e``, per-bin ``R`` under
  ``bins``, weight table, cut flow), in the release's layout;
- ``meta.json``: what was read, the tiles, and the area;
- ``epochs.parquet`` (a stack whose run wrote single-epoch refits): one row
  per selected galaxy and epoch (:func:`sp_validation.scorecard.single_epoch.load`).

``e1``, ``e2`` carry the whole sample's response, as in the release; ``g1``,
``g2`` are each galaxy's shear calibrated with its own tomographic bin's
response and the bin's weighted mean removed
(``sp_validation.response.calibrated_shear``), the whole sample's for bin 0.
:func:`sp_validation.scorecard.measure.measure` reads ``e`` for the whole sample and ``g``
for bins, so a catalogue whose shapes are replaced (a mock twin) sets both.

``new`` builds the catalogue of a stack's run with ``sp_validation``'s own
selection and calibration functions (``sample.pipeline``, ``response``,
``sample.bins``) over the patch's ``final_cat`` files, a patch-wide DES weight
table and response. ``old`` cuts the released v2.0.1 catalogue, stars and
calibration record to the patch's tiles. A galaxy belongs to the tile whose
unique area holds it (the release's overlap cut), so tile lists define the
same sky on both sides.

    python -m sp_validation.scorecard.catalogues new --tiles T.txt --release R \
        --snapshot S --photometry P --runs DIR... --out OUT
    python -m sp_validation.scorecard.catalogues old --tiles T.txt --release R --out OUT
"""

import argparse
import glob
import json
import os
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from sp_validation import ccds, masks, response
from sp_validation.assembly.object_id import object_id
from sp_validation.nz.inputs import MAGS
from sp_validation.sample import bins as spbins
from sp_validation.sample import pipeline, snapshot

from . import single_epoch

REPO_ROOT = Path(__file__).resolve().parents[3]

GALAXY_COLUMNS = (
    "RA",
    "Dec",
    "e1",
    "e2",
    "g1",
    "g2",
    "w",
    "e1_PSF",
    "e2_PSF",
    "SIZE_RATIO",
    "SNR",
    "N_EPOCH",
    "TOM_BIN_ID",
    "OBJECT_ID",
    "TILE_KEY",
    "ON_LISTED",
)
STAR_COLUMNS = (
    "RA",
    "DEC",
    "X",
    "Y",
    "EXPOSURE",
    "CCD_NB",
    "MAG",
    "SNR",
    "HSM_G1_STAR",
    "HSM_G2_STAR",
    "HSM_T_STAR",
    "HSM_G1_PSF",
    "HSM_G2_PSF",
    "HSM_T_PSF",
    "HSM_M4_1_STAR",
    "HSM_M4_2_STAR",
    "HSM_RHO4_STAR",
    "HSM_M4_1_PSF",
    "HSM_M4_2_PSF",
    "HSM_RHO4_PSF",
)
NBINS = 4
MIN_BIN_TILES = 10
"""Fewest tiles a tomographic bin must occupy to be measured: a patch that only
grazes the photometry footprint cannot jackknife its bins."""


def tile_key(ra, dec):
    """The integer key (194248 for tile 194.248) of the tile whose unique area
    holds each position: the release's overlap cut. A row counts its tiles from
    0 h, and its last tile borders the first halfway between their centres."""
    y = np.rint((np.asarray(dec) + 90) * 2).astype(np.int64)
    row = 720 * np.cos(np.radians(y / 2 - 90))
    x = np.asarray(ra) * row / 360
    last = np.ceil(row) - 1
    x = np.where(x > (last + row) / 2, 0, np.rint(x)).astype(np.int64)
    return x * 1000 + y


def measurable_bins(tom, tiles):
    """``tom`` with the bins found on fewer than :data:`MIN_BIN_TILES` tiles set to 0."""
    out = tom.copy()
    for b in set(np.unique(tom).tolist()) - {0}:
        if len(np.unique(tiles[tom == b])) < MIN_BIN_TILES:
            out[tom == b] = 0
    return out


def read_tiles(path):
    """Tile names (``"194.248"``) of a ``tiles.txt``, one per line."""
    return sorted({t.strip() for t in Path(path).read_text().split() if t.strip()})


def keys_of(tiles):
    return np.sort(pipeline.tile_key(np.array(tiles, dtype=float)))


def hats_rows(catalogue, ra, dec, columns, keep=None):
    """Rows of a HATS catalogue in the pixels that hold any of the positions,
    restricted by ``keep(table) -> bool mask``."""
    info = pd.read_csv(Path(catalogue) / "partition_info.csv")
    parts = []
    for order in sorted(info["Norder"].unique()):
        pix = set(hp.ang2pix(2**order, ra, dec, nest=True, lonlat=True).tolist())
        for npix in info.loc[info["Norder"] == order, "Npix"]:
            if int(npix) not in pix:
                continue
            f = (
                Path(catalogue)
                / "dataset"
                / f"Norder={order}"
                / f"Dir={int(npix) // 10000 * 10000}"
                / f"Npix={npix}.parquet"
            )
            t = pq.read_table(f, columns=list(columns))
            if keep is not None:
                t = t.filter(pa.array(keep(t)))
            parts.append(t)
    return pa.concat_tables(parts)


def patch_points(tiles):
    """A grid of positions covering the tiles (for picking HATS pixels)."""
    pts = []
    for t in tiles:
        x, y = (int(s) for s in t.split("."))
        dec = y / 2 - 90
        ra = x / 2 / np.cos(np.radians(dec))
        for dd in np.linspace(-0.3, 0.3, 7):
            for dr in np.linspace(-0.3, 0.3, 7):
                pts.append((ra + dr / np.cos(np.radians(dec)), dec + dd))
    pts = np.array(pts)
    return pts[:, 0] % 360, pts[:, 1]


def area_deg2(ra, dec, nside=4096):
    """Occupied area of positions on an nside map (the release's footprint
    convention)."""
    return len(np.unique(hp.ang2pix(nside, ra, dec, lonlat=True))) * hp.nside2pixarea(
        nside, degrees=True
    )


def nz_model(release):
    """The release's SOM bin-assignment model (``provenance/``)."""
    model = dict(np.load(release / "provenance/nz_som_model.npz"))
    gold = np.load(release / "provenance/nz_calibration_arrays.npz")["gold"]
    offset = yaml.safe_load((release / "provenance/nz_recipe.yaml").read_text())[
        "z2_offset"
    ]
    return model, gold, offset


def with_photometry(data, photometry):
    """``data`` with ``Z_B`` and ``MAG_GAAP_*`` joined from ``photometry``
    (a DataFrame indexed by OBJECT_ID); rows without a DR6 object get NaN."""
    ids = np.asarray(object_id(data["TILE_ID"], data["NUMBER"]).fill_null(-1))
    joined = photometry.reindex(ids)
    names = ["Z_B", *MAGS]
    out = np.empty(len(data), dtype=data.dtype.descr + [(n, "f8") for n in names])
    for n in data.dtype.names:
        out[n] = data[n]
    for n in names:
        out[n] = joined[n].to_numpy(dtype=float, na_value=np.nan)
    return out, ids


def final_cats(runs, tiles):
    """The ``final_cat`` of each tile under the run directories (the newest
    when a tile ran more than once)."""
    want, found = set(tiles), {}
    for run in runs:
        for p in glob.glob(f"{run}/**/final_cat-*.hdf5", recursive=True):
            t = Path(p).name[len("final_cat-") : -len(".hdf5")]
            if t in want and (
                t not in found or os.path.getmtime(p) > os.path.getmtime(found[t])
            ):
                found[t] = p
    return found


def read_final(path, columns):
    with h5py.File(path, "r") as f:
        cols = [c for c in columns if c in f]
        out = np.empty(len(f["NUMBER"]), dtype=[(c, f[c].dtype) for c in cols])
        for c in cols:
            out[c] = f[c][:]
    return out


def stack_selection(release, size_min):
    """The release's selection with the stack's size cut; the run-1 broken-PSF
    CCD list is dropped (the stack's own per-CCD PSF gate replaces it)."""
    sel = yaml.safe_load((release / "catalogs/config_mask.yaml").read_text())
    sel = masks.without_cut(sel, "MASK_PSF_CCD")
    sel["metacal"]["gal_rel_size_min"] = size_min
    return sel


def shear_columns(e, w, tom, record):
    """Bin-calibrated ``g`` from sample-calibrated ``e`` (release convention)."""
    g = np.empty_like(e)
    R = np.array(record["R"])
    for b in range(NBINS + 1):
        m = tom == b
        if not m.any():
            continue
        Rb = R if b == 0 else response.sample_response(record, "TOM_BIN_ID", b)
        g[:, m] = response.calibrated_shear(e[:, m], w[m], Rb, R)
    return g


def build_new(
    runs,
    tiles,
    out,
    release,
    snapshot_dir,
    photometry,
    *,
    size_min=0.4,
    estimator="joint",
):
    """Select and calibrate a stack's run over ``tiles`` the way ``release``
    does, with a patch-wide weight table and the ``estimator`` response.
    ``snapshot_dir`` is the run-1 snapshot (its tile list defines the overlap
    cut), ``photometry`` the HATS catalogue of DR6 ``Z_B`` and GAaP magnitudes
    by ``OBJECT_ID``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selection = stack_selection(release, size_min)
    selection["metacal"]["response_estimator"] = estimator
    weighting = response.Weighting.from_config(selection["metacal"])
    all_tiles = sorted(snapshot.read(snapshot_dir)["objects"])
    paths = final_cats(runs, tiles)
    missing = sorted(set(tiles) - set(paths))
    print(
        f"{len(paths)} of {len(tiles)} tiles have a final_cat; missing {missing[:10]}",
        flush=True,
    )

    model, gold, offset = nz_model(release)
    width = len(gold) + 1
    ra0, dec0 = patch_points(tiles)
    phot = hats_rows(photometry, ra0, dec0, ["OBJECT_ID", "Z_B", *MAGS])
    phot = phot.to_pandas().drop_duplicates("OBJECT_ID").set_index("OBJECT_ID")

    listed = ccds.read(ccds.RUN1)
    sums_all, sums_bin, rows, flows = [], [], [], []
    for t in sorted(paths):
        with h5py.File(paths[t], "r") as f:
            avail = tuple(f.keys())
        want = list(
            dict.fromkeys(
                pipeline.source_columns(selection, avail)
                + ["MAG_AUTO", "XWIN_WORLD", "YWIN_WORLD", *ccds.EPOCH_COLUMNS]
            )
        )
        data = read_final(paths[t], want)
        data, ids = with_photometry(data, phot)
        columns, kept = pipeline.preselect(data, selection, all_tiles)
        keep = kept[-1]
        tom = spbins.tomographic_bins(data, model, gold, offset)
        key = pipeline.tile_key(data["TILE_ID"])
        sums_all.append(weighting.accumulate(data, preselection=keep, groups=key))
        sums_bin.append(
            weighting.accumulate(data, preselection=keep, groups=key * width + tom)
        )
        ns = weighting.branch(data, "ns")
        sel = keep & response.select(ns, weighting.cuts)
        flows.append([int(k.sum()) for k in kept] + [int(sel.sum())])
        r = pipeline._selected_rows(columns, ns, sel)
        b = {k: weighting.branch(data, k) for k in ("p1", "m1", "p2", "m2")}
        r["R_DIAG"] = (
            (b["p1"]["g1"] - b["m1"]["g1"] + b["p2"]["g2"] - b["m2"]["g2"])
            / (4 * weighting.step)
        )[sel]
        r["TOM_BIN_ID"] = tom[sel].astype(np.int16)
        r["OBJECT_ID"] = ids[sel]
        r["HAS_PHOTOMETRY"] = np.isfinite(data["Z_B"][sel])
        r["ON_LISTED"] = ccds.on_list(data, listed)[sel]
        rows.append(r)
        print(f"  {t}: {len(data)} rows, {int(sel.sum())} selected", flush=True)

    tkeys = keys_of(sorted(paths))
    sums = response.Sums.gather(sums_all, tkeys)
    per_bin = spbins.split(
        response.Sums.gather(
            sums_bin, (tkeys[:, None] * width + np.arange(width)).ravel()
        ),
        width,
    )
    table = weighting.table(sums)
    est = response.estimate(sums, table, estimator=estimator)
    _, _, cov = response.jackknife(sums, weighting.rule, estimator=estimator)
    record = response.record(est, weighting.scheme, cov)
    record["R_total"] = est["total"].tolist()
    record["estimator"] = estimator
    record["weight_table"] = response.table_to_dict(table)
    record["bins"] = {"column": "TOM_BIN_ID", "records": {}}
    r = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    tom = measurable_bins(r["TOM_BIN_ID"], r["TILE_ID"])
    for b in sorted(set(np.unique(tom).tolist()) - {0}):
        eb = response.estimate(per_bin[b], table, estimator=estimator)
        _, _, cb = response.jackknife(per_bin[b], table, estimator=estimator)
        record["bins"]["records"][str(b)] = response.record(eb, weighting.scheme, cb)
    record["selection"] = pipeline._selection_summary(selection)

    e = response.calibrate(np.array([r["g1"], r["g2"]]), est)
    w = table.evaluate(r["SNR"], r["SIZE_RATIO"])
    g = shear_columns(e, w, tom, record)
    gal = pd.DataFrame(
        {
            "RA": r["RA"],
            "Dec": r["Dec"],
            "e1": e[0],
            "e2": e[1],
            "g1": g[0],
            "g2": g[1],
            "w": w,
            "e1_PSF": r["e1_PSF"],
            "e2_PSF": r["e2_PSF"],
            "SIZE_RATIO": r["SIZE_RATIO"],
            "SNR": r["SNR"],
            "N_EPOCH": r["N_EPOCH"].astype(np.int16),
            "TOM_BIN_ID": tom,
            "OBJECT_ID": r["OBJECT_ID"],
            "TILE_KEY": pipeline.tile_key(r["TILE_ID"]).astype(np.int32),
            "ON_LISTED": r["ON_LISTED"],
            "R_DIAG": r["R_DIAG"],
        }
    )
    gal.to_parquet(out / "galaxies.parquet", index=False)

    stars = new_stars(runs, tkeys)
    pd.DataFrame(stars).to_parquet(out / "stars.parquet", index=False)
    psf_ccds = psf_ccds_new(runs, set(np.unique(stars["EXPOSURE"]).tolist()))
    epochs = single_epoch.load(runs, paths, gal["OBJECT_ID"])
    if epochs is not None:
        epochs.to_parquet(out / "epochs.parquet", index=False)

    stages = [c["col_name"] for c in pipeline.masks.catalogue_cuts(selection)]
    meta = dict(
        kind="new",
        runs=[str(x) for x in runs],
        tiles=sorted(paths),
        missing_tiles=missing,
        area_deg2=area_deg2(gal["RA"], gal["Dec"]),
        n_gal=len(gal),
        no_photometry_fraction=float(1 - r["HAS_PHOTOMETRY"].mean()),
        bin_counts={str(b): int((tom == b).sum()) for b in range(width)},
        cut_flow=dict(
            zip(["read", *stages, "metacal"], np.sum(flows, axis=0).tolist())
        ),
        size_min=size_min,
        estimator=estimator,
        psf_ccds=psf_ccds,
        n_epochs=None if epochs is None else len(epochs),
    )
    (out / "record.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return gal, stars, record, meta


def new_stars(runs, tkeys):
    """PSF stars of the run's exposures from ``full_starcat`` files, each
    exposure once, kept where they fall in the patch's tiles, without those that
    ShapePipe marks as binaries or not certainly single (``GAIA_BINARY`` > 0)."""
    seen, parts = set(), []
    for run in runs:
        for p in sorted(glob.glob(f"{run}/**/full_starcat*.hdf5", recursive=True)):
            with h5py.File(p, "r") as f:
                if "exposures" not in f:
                    continue
                for ek, ds in f["exposures"].items():
                    if int(ek) in seen:
                        continue
                    seen.add(int(ek))
                    d = ds[:]
                    if "GAIA_BINARY" in d.dtype.names:
                        d = d[d["GAIA_BINARY"] == 0]
                    cols = {
                        c: d[c]
                        for c in STAR_COLUMNS
                        if c in d.dtype.names and c != "EXPOSURE"
                    }
                    cols["EXPOSURE"] = np.full(len(d), int(ek), dtype=np.int64)
                    for flag in ("HSM_FLAG_STAR", "HSM_FLAG_PSF"):
                        cols[flag] = d[flag]
                    parts.append(cols)
    st = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    inside = np.isin(tile_key(st["RA"], st["DEC"]), tkeys)
    return {c: v[inside] for c, v in st.items()}


def psf_ccds_new(runs, exposures):
    """Per-CCD PSF model summary of a stack's run over the patch's exposures:
    PSFEx stars accepted (``psf_headers.json``) and the CCDs its PSF gate
    declined, with the reason (``psf_gate.json``; from ``RSV_OK`` alone for a
    run that wrote no gate record, the gate's rule is applied to the headers:
    fewer than 22 accepted stars, χ² > 2, or failed reserve stars).
    ``declined`` holds CCD keys, ``100 × exposure + ccd``."""
    rows, declined, gated = {}, {}, False
    for run in runs:
        for p in glob.glob(f"{run}/**/psf_headers.json", recursive=True):
            rows.update(json.loads(Path(p).read_text()))
        for p in glob.glob(f"{run}/**/psf_gate.json", recursive=True):
            gated = True
            declined.update(json.loads(Path(p).read_text())["declined"])
    if not gated:
        for k, v in rows.items():
            if not isinstance(v, dict):
                continue
            if (v.get("ACCEPTED") or 0) < 22:
                declined[k] = "few_stars"
            elif (v.get("CHI2") or 0) > 2:
                declined[k] = "chi2"
            elif not v.get("RSV_OK", True):
                declined[k] = "bad_reserve"

    def key(k):
        exp, ccd = (int(x) for x in k.split("-"))
        return exp * 100 + ccd if exp in exposures else None

    rows = {
        key(k): v for k, v in rows.items() if key(k) is not None and isinstance(v, dict)
    }
    declined = {key(k): v for k, v in declined.items() if key(k) is not None}
    acc = np.array([v.get("ACCEPTED") or 0 for v in rows.values()], float)
    reasons = pd.Series(list(declined.values()), dtype=object)
    return dict(
        n_ccds=len(rows),
        n_rejected=len(declined),
        rejected_fraction=len(declined) / max(len(rows), 1),
        by_reason=reasons.value_counts().to_dict(),
        declined=sorted(declined),
        psfex_accepted_median=float(np.median(acc)),
        psfex_accepted_p10=float(np.percentile(acc, 10)),
    )


def psf_ccds_old(release, exposures):
    """The CCDs a release cuts for its PSF model (its mask config's
    ``MASK_PSF_CCD`` list) over the patch's exposures; none for a release
    without one."""
    sel = yaml.safe_load((release / "catalogs/config_mask.yaml").read_text())
    path = (sel.get("ccds") or {}).get("MASK_PSF_CCD")
    t = (
        pd.read_csv(REPO_ROOT / path, comment="#")
        if path
        else pd.DataFrame(columns=["exp", "ccd"])
    )
    t = t[t["exp"].isin(list(exposures))]
    keys = [
        e * 100 + c
        for e, ccd in zip(t["exp"].astype(int), t["ccd"].astype(int))
        for c in (range(40) if ccd == -1 else [ccd])
    ]
    return dict(
        n_ccds=40 * len(exposures),
        n_rejected=len(keys),
        rejected_fraction=len(keys) / max(40 * len(exposures), 1),
        declined=sorted(keys),
    )


def listed_ccds(tiles, ccd_stars, path=ccds.RUN1):
    """The CCD-exposures of the list at ``path`` (``sp_validation.ccds``) that
    fall on ``tiles``: those holding a star of ``ccd_stars``, a star catalogue
    that keeps every CCD (v2.0.0's). ``keys`` are ``100 × exposure + ccd``."""
    ra0, dec0 = patch_points(tiles)
    st = hats_rows(
        ccd_stars,
        ra0,
        dec0,
        ["RA", "DEC", "EXPOSURE", "CCD_NB"],
        keep=lambda t: np.isin(
            tile_key(t["RA"].to_numpy(), t["DEC"].to_numpy()), keys_of(tiles)
        ),
    ).to_pandas()
    on = st[["EXPOSURE", "CCD_NB"]].drop_duplicates()
    on = on[ccds.listed(ccds.read(path), on["EXPOSURE"], on["CCD_NB"])]
    table = pd.read_csv(REPO_ROOT / path, comment="#")
    reason = dict(zip(table["exp"] * 100 + table["ccd"], table["reason"]))
    keys = (on["EXPOSURE"].astype(np.int64) * 100 + on["CCD_NB"]).tolist()
    why = [reason.get(k, reason.get(k // 100 * 100 - 1)) for k in keys]
    return dict(
        n=len(keys),
        n_exposures=int(on["EXPOSURE"].nunique()),
        by_reason=pd.Series(why, dtype=object).value_counts().to_dict(),
        keys=sorted(keys),
    )


def on_listed_old(gal, tiles, epochs):
    """Whether each release galaxy used an epoch on a CCD of
    ``sp_validation.ccds.RUN1``, from the per-epoch exposure and CCD columns
    of the HATS catalogue ``epochs`` (v2.0.0's comprehensive; the same
    detections, by ``TILE_ID`` and ``NUMBER``)."""
    ra0, dec0 = patch_points(tiles)
    t = hats_rows(
        epochs,
        ra0,
        dec0,
        ["TILE_ID", "NUMBER", *ccds.EPOCH_COLUMNS],
        keep=lambda t: np.isin(
            pipeline.tile_key(t["TILE_ID"].to_numpy()), keys_of(tiles)
        ),
    ).to_pandas()
    ids = np.asarray(object_id(t["TILE_ID"], t["NUMBER"]).fill_null(-1))
    hit = pd.Series(ccds.on_list(t, ccds.read(ccds.RUN1)), index=ids)
    hit = hit[~hit.index.duplicated()]
    return hit.reindex(gal["OBJECT_ID"].to_numpy()).fillna(False).to_numpy(bool)


def build_old(tiles, out, release, epochs=None):
    """The released catalogue cut to ``tiles``: galaxies, stars and its
    calibration record. ``epochs`` (:func:`on_listed_old`) flags the
    galaxies with an epoch on a listed CCD."""
    from sp_validation import io as spio

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tkeys = keys_of(tiles)
    ra0, dec0 = patch_points(tiles)
    cols = [
        "RA",
        "Dec",
        "e1",
        "e2",
        "w_des",
        "e1_PSF",
        "e2_PSF",
        "SIZE_RATIO",
        "SNR",
        "N_EPOCH",
        "TOM_BIN_ID",
        "TILE_ID",
        "NUMBER",
        "TILE_KEY",
    ]
    t = hats_rows(
        release / "catalogs/calibrated",
        ra0,
        dec0,
        cols,
        keep=lambda t: np.isin(t["TILE_KEY"].to_numpy(), tkeys),
    )
    gal = t.to_pandas().rename(columns={"w_des": "w"})
    gal["OBJECT_ID"] = np.asarray(
        object_id(gal["TILE_ID"], gal["NUMBER"]).fill_null(-1)
    )
    gal["ON_LISTED"] = (
        on_listed_old(gal, tiles, epochs) if epochs else np.zeros(len(gal), bool)
    )
    with spio.Catalogue(release / "catalogs/calibrated") as cat:
        record = cat.record
    e = gal[["e1", "e2"]].to_numpy().T
    tom = measurable_bins(
        gal["TOM_BIN_ID"].to_numpy().astype(np.int16), gal["TILE_KEY"].to_numpy()
    )
    g = shear_columns(e, gal["w"].to_numpy(), tom, record)
    gal["g1"], gal["g2"] = g[0], g[1]
    gal["TOM_BIN_ID"] = tom
    gal = gal[list(GALAXY_COLUMNS)]
    gal.to_parquet(out / "galaxies.parquet", index=False)

    scols = list(STAR_COLUMNS) + ["HSM_FLAG_STAR", "HSM_FLAG_PSF", "ACCEPTED"]
    st = hats_rows(
        release / "catalogs/stars",
        ra0,
        dec0,
        scols,
        keep=lambda t: np.isin(
            tile_key(t["RA"].to_numpy(), t["DEC"].to_numpy()), tkeys
        ),
    )
    st = st.to_pandas()
    st.to_parquet(out / "stars.parquet", index=False)

    meta = dict(
        kind="release",
        release=str(release),
        tiles=list(tiles),
        area_deg2=area_deg2(gal["RA"], gal["Dec"]),
        n_gal=len(gal),
        bin_counts={str(b): int((tom == b).sum()) for b in range(NBINS + 1)},
        psf_ccds=psf_ccds_old(release, set(st["EXPOSURE"].unique().tolist())),
        accepted_fraction=float(st["ACCEPTED"].mean()),
    )
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return gal, st, record, meta


def load(directory):
    """A patch catalogue: galaxies and stars as DataFrames, record and meta."""
    d = Path(directory)
    return (
        pd.read_parquet(d / "galaxies.parquet"),
        pd.read_parquet(d / "stars.parquet"),
        json.loads((d / "record.json").read_text()),
        json.loads((d / "meta.json").read_text()),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("kind", choices=["new", "old"])
    p.add_argument("--tiles", required=True, help="tiles.txt, one tile name per line")
    p.add_argument(
        "--release", required=True, type=Path, help="release directory (v2.0.1)"
    )
    p.add_argument("--snapshot", type=Path, help="run-1 snapshot directory (new)")
    p.add_argument(
        "--photometry",
        type=Path,
        help="HATS catalogue of DR6 Z_B and GAaP magnitudes (new)",
    )
    p.add_argument(
        "--runs",
        nargs="*",
        default=[],
        help="directories holding the stack's products (new)",
    )
    p.add_argument(
        "--epochs",
        type=Path,
        help="HATS catalogue with per-epoch EXP_ID_k/CCD_k (v2.0.0 comprehensive), "
        "to flag galaxies on listed CCDs (old)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--size-min", type=float, default=0.4)
    p.add_argument("--estimator", default="joint", choices=["joint", "total"])
    a = p.parse_args(argv)
    tiles = read_tiles(a.tiles)
    if a.kind == "new":
        build_new(
            a.runs,
            tiles,
            a.out,
            a.release,
            a.snapshot,
            a.photometry,
            size_min=a.size_min,
            estimator=a.estimator,
        )
    else:
        build_old(tiles, a.out, a.release, a.epochs)


if __name__ == "__main__":
    main()
