"""Tile/shard extraction (``spv-check tiles``) and cached aggregation (``spv-check page``).

Absorbs the Shapes ``extract.py`` / ``analyze.py`` workflow using live
``sp_validation.sample.pipeline`` and ``sp_validation.response`` via
:mod:`sp_validation.validate_catalog.primitives`. Caches are keyed strictly by
:func:`primitives.selection_fingerprint`, never by git commit SHA.
"""

from __future__ import annotations

import glob
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np

from .. import response
from ..sample import pipeline as sample_pipeline
from .primitives import (
    _UNIT_TABLE,
    DEFAULT_Z_EDGES,
    FWHM_SCALE,
    accumulate_slice_branch,
    cell_calibration_lookup,
    contract_fixed_weight_sums,
    iter_metacal_branches,
    load_selection_config,
    measure_joint_slices,
    resolve_data_file,
    rounded_size_snr,
    selection_fingerprint,
)

NSIDE_HI, N_SLOTS = (
    4096,
    6,
)  # slot 0: unbinned r<r_limit, 1..4: zbins 1..4, 5: r>=r_limit
SIZE_EDGES = np.array([0.2, 0.5, 0.8, 1.2, 2.0, 9.0])
SNR_R_EDGES = np.array([10.0, 15.0, 20.0, 30.0, 50.0, 500.0])
PSF_FWHM_EDGES = np.array([0.0, 0.65, 0.72, 0.80, 99.0])
MAG_EDGES = np.array([0.0, 22.0, 23.0, 24.0, 24.5, 99.0])
GSHARE_EDGES = np.array([0.0, 1e-6, 0.24, 0.48, 1.01])
GALB_EDGES = np.array([0.0, 25.0, 40.0, 55.0, 90.0])
SLICE_LABELS = {
    "size_round": ["0.2-0.5", "0.5-0.8", "0.8-1.2", "1.2-2.0", "2.0-9.0"],
    "snr_round": ["10-15", "15-20", "20-30", "30-50", ">=50"],
    "size_catalog": ["0.2-0.5", "0.5-0.8", "0.8-1.2", "1.2-2.0", "2.0-9.0"],
    "psf_fwhm": ["<0.65", "0.65-0.72", "0.72-0.80", ">=0.80"],
    "mag_r": ["<22", "22-23", "23-24", "24-24.5", ">=24.5"],
    "g_share": ["0", "0-0.24", "0.24-0.48", ">=0.48"],
    "abs_gal_b": ["<25", "25-40", "40-55", ">=55"],
}
_GAL_Z = np.array([-0.8676661490, -0.1980763734, 0.4559837762], dtype=np.float64)
_GAL_SPECS = (
    ("ra", "ra", np.float64, np.nan),
    ("dec", "dec", np.float64, np.nan),
    ("g1", "g1", np.float32, np.nan),
    ("g2", "g2", np.float32, np.nan),
    ("w", "w", np.float32, np.nan),
    ("cell", "cell", np.uint8, 0),
    ("slot", "slot", np.uint8, 0),
    ("e1_psf", "e1_psf", np.float32, np.nan),
    ("e2_psf", "e2_psf", np.float32, np.nan),
    ("e1_psf_g", "NGMIX_G1_PSF_ORIG_G", np.float32, np.nan),
    ("e2_psf_g", "NGMIX_G2_PSF_ORIG_G", np.float32, np.nan),
    ("e1_psf_z", "NGMIX_G1_PSF_ORIG_Z", np.float32, np.nan),
    ("e2_psf_z", "NGMIX_G2_PSF_ORIG_Z", np.float32, np.nan),
    ("t_psf", "psf_area", np.float32, np.nan),
    ("size_ratio", "size", np.float32, np.nan),
    ("snr", "snr", np.float32, np.nan),
    ("mag_r", "r_mag", np.float32, np.nan),
    ("g_share", "g_share", np.float32, np.nan),
    ("z_fitted", "z_fitted", bool, False),
    ("gaia_star", "GAIA_STAR", bool, False),
)
_EXTRA_H5 = (
    "GAIA_STAR",
    "NGMIX_G1_PSF_ORIG_G",
    "NGMIX_G2_PSF_ORIG_G",
    "NGMIX_G1_PSF_ORIG_Z",
    "NGMIX_G2_PSF_ORIG_Z",
    "N_EPOCH",
    "NGMIX_N_EPOCH",
)
_FORK_CTX: dict[str, Any] = {}


def abs_gal_b(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    cd = np.cos(dec)
    return np.abs(
        np.degrees(
            np.arcsin(
                np.clip(
                    _GAL_Z[0] * cd * np.cos(ra)
                    + _GAL_Z[1] * cd * np.sin(ra)
                    + _GAL_Z[2] * np.sin(dec),
                    -1.0,
                    1.0,
                )
            )
        )
    )


def read_tile_list(path: str | None) -> set[str] | None:
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as z:
            return {
                str(t) for t in z["tile" if "tile" in z.files else z.files[0]].tolist()
            }
    return {tok.strip() for tok in p.read_text().split() if tok.strip()}


def discover_shards(
    run_path: Path, tile_filter: set[str] | None = None
) -> list[tuple[str, float, list[tuple[str, str]]]]:
    if run_path.is_file():
        tid = run_path.stem.replace("final_cat-", "")
        return (
            []
            if (tile_filter is not None and tid not in tile_filter)
            else [
                (
                    "single_tile",
                    float(os.stat(run_path).st_mtime),
                    [(tid, str(run_path))],
                )
            ]
        )
    shards: list[tuple[str, float, list[tuple[str, str]]]] = []
    if (looks := run_path / "looks").is_dir():
        for e in sorted(os.scandir(looks), key=lambda x: x.name):
            if not (
                e.name.startswith("shard_") and e.name.endswith(".json") and e.is_file()
            ):
                continue
            try:
                d = json.loads(Path(e.path).read_text())
            except Exception:
                continue
            sh = str(d.get("shard", e.name[:-5]))
            sdir = sh if sh.startswith("shard_") else f"shard_{int(sh):05d}"
            items = sorted(
                (str(t["tile"]), str(p))
                for t in d.get("tiles", [])
                if (tile_filter is None or str(t["tile"]) in tile_filter)
                and (
                    p := run_path
                    / sdir
                    / "products"
                    / "tiles"
                    / str(t["tile"])[:2]
                    / str(t["tile"])
                    / f"final_cat-{t['tile']}.hdf5"
                ).is_file()
            )
            if items:
                shards.append((sdir, float(e.stat().st_mtime), items))
        if shards:
            return shards
    if complete := sorted(glob.glob(str(run_path / "shard_*" / "COMPLETE.json"))):
        for cf in complete:
            sdir = Path(cf).parent
            items = []
            for p in sorted(
                glob.glob(str(sdir / "products/tiles/*/*/final_cat-*.hdf5"))
            ):
                tid = Path(p).stem.replace("final_cat-", "")
                if tile_filter is None or tid in tile_filter:
                    items.append((tid, p))
            if items:
                shards.append((sdir.name, float(os.stat(cf).st_mtime), items))
        return shards
    paths = sorted(glob.glob(str(run_path / "final_cat-*.hdf5"))) or sorted(
        glob.glob(str(run_path / "**" / "final_cat-*.hdf5"), recursive=True)
    )
    all_it = []
    for p in paths:
        tid = Path(p).stem.replace("final_cat-", "")
        if tile_filter is None or tid in tile_filter:
            all_it.append((tid, p, float(os.stat(p).st_mtime)))
    all_it.sort()
    return [
        (
            f"chunk_{i // 16:05d}",
            max(m for _, _, m in all_it[i : i + 16]),
            [(t, p) for t, p, _ in all_it[i : i + 16]],
        )
        for i in range(0, len(all_it), 16)
    ]


def _load_metacal_spec(selection_path: str | None, star_light: str | None):
    sel = load_selection_config(selection_path, star_light=star_light)
    wt = response.Weighting.from_config(sel["metacal"])
    if wt.fixed is None:
        raise ValueError(
            f"Shard extractor expects a fixed weight table, got {wt.scheme!r}"
        )
    psf_e = tuple(float(x) for x in sel["metacal"]["psf_size_edges"])
    g_e = tuple(float(x) for x in sel["metacal"].get("g_share_edges", ()))
    try:
        survey_tiles = sorted(
            resolve_data_file("config/calibration/survey_tiles.txt").read_text().split()
        )
    except FileNotFoundError:
        survey_tiles = None
    return (
        sel,
        wt,
        psf_e,
        g_e,
        response.n_response_cells(psf_e, g_e or None),
        survey_tiles,
    )


def _shard_cache_valid(
    cache_path: Path, want_tiles: list[str], smtime: float, r_limit: float
) -> bool:
    try:
        with np.load(cache_path) as z:
            return (
                "moments" in z.files
                and "sl_size_round" in z.files
                and z["tile"].astype(str).tolist() == want_tiles
                and abs(float(z["shard_mtime"]) - smtime) < 1e-2
                and abs(float(z["r_limit"]) - float(r_limit)) < 1e-6
            )
    except Exception:
        return False


def _extract_shard_worker(args: tuple[Any, ...]) -> tuple[str, int, bool]:
    sname, smtime, items, cache_path_s, sel_path, star_light, r_limit = args
    cache_path, want_tiles = Path(cache_path_s), [t for t, _ in items]
    if cache_path.is_file() and _shard_cache_valid(
        cache_path, want_tiles, smtime, r_limit
    ):
        return sname, len(items), True

    if _FORK_CTX.get("key") == (sel_path, star_light):
        sel, wt, _, _, n_cells, survey_tiles = _FORK_CTX["spec"]
        sl_map = _FORK_CTX["sl_map"]
    else:
        sel, wt, _, _, n_cells, survey_tiles = _load_metacal_spec(sel_path, star_light)
        sl_map = None
        if star_light and os.path.isfile(star_light):
            import healsparse as hsp

            sl_map = hsp.HealSparseMap.read(star_light)

    n_grp, inv_4h = N_SLOTS * n_cells, 1.0 / (4.0 * wt.step)
    tnames, tra, tdec, sc_l, sw_l, sn_l, so_l, mom_l = [], [], [], [], [], [], [], []
    sl_l: dict[str, list[np.ndarray]] = {k: [] for k in SLICE_LABELS}
    gal_c: dict[str, list[np.ndarray]] = {k: [] for k, *_ in _GAL_SPECS} | {
        "tile_idx": [],
        "n_epoch": [],
    }
    pk_l, pw_l, pq_l = [], [], []

    for local_i, (tid, h5_path) in enumerate(items):
        sc, sw = np.zeros((5, n_grp), np.int64), np.zeros((5, n_grp))
        sn, so, mom = (
            np.zeros((5, 2, n_grp)),
            np.zeros((5, 2, n_grp)),
            np.zeros((n_grp, 8)),
        )
        slices = {k: np.zeros((len(labs), 12)) for k, labs in SLICE_LABELS.items()}
        t_ra_m, t_dec_m, half_all = np.nan, np.nan, None
        seed = (
            int(tid.replace(".", ""))
            if tid.replace(".", "").isdigit()
            else abs(hash(tid)) % (2**31)
        )

        for br in iter_metacal_branches(
            h5_path,
            sel,
            star_light_map=sl_map,
            r_limit=r_limit,
            bin_edges=DEFAULT_Z_EDGES,
            survey_tiles=survey_tiles,
            extra_columns=_EXTRA_H5,
        ):
            if half_all is None:
                half_all = np.random.default_rng(seed).integers(
                    0, 2, size=br["n_presel"], dtype=np.uint64
                )
            ib, idx, sl, ce = br["branch_index"], br["index"], br["slot"], br["cell"]
            grp, wr, g1r, g2r = sl * n_cells + ce, br["w"], br["g1"], br["g2"]

            sc[ib] += np.bincount(grp, minlength=n_grp)
            sw[ib] += np.bincount(grp, wr, minlength=n_grp)
            so[ib, 0] += np.bincount(grp, wr * g1r, minlength=n_grp)
            so[ib, 1] += np.bincount(grp, wr * g2r, minlength=n_grp)
            if ib == 0:
                sn[0] = so[0]
                w2 = wr * wr
                for ci, vec in enumerate(
                    (
                        None,
                        wr,
                        w2,
                        w2 * g1r,
                        w2 * g2r,
                        w2 * g1r * g1r,
                        w2 * g1r * g2r,
                        w2 * g2r * g2r,
                    )
                ):
                    mom[:, ci] += np.bincount(grp, vec, minlength=n_grp)
                if len(br["ra"]):
                    t_ra_m, t_dec_m = (
                        float(np.nanmedian(br["ra"])),
                        float(np.nanmedian(br["dec"])),
                    )
            else:
                sn[ib, 0] += np.bincount(grp, wr * br["g1_ns"], minlength=n_grp)
                sn[ib, 1] += np.bincount(grp, wr * br["g2_ns"], minlength=n_grp)

            in_r = sl < 5
            accumulate_slice_branch(
                slices["size_catalog"],
                ib,
                np.clip(np.digitize(br["size"], SIZE_EDGES) - 1, 0, 4),
                in_r,
                wr,
                g1r,
                g2r,
            )
            size_r, snr_r = rounded_size_snr(br["size"], br["snr"], g1r, g2r)
            if np.any(
                m_rnd := in_r
                & np.isfinite(size_r)
                & np.isfinite(snr_r)
                & (snr_r > 10.0)
                & (size_r > 0.2)
                & (size_r < 9.0)
            ):
                w_rnd = np.zeros_like(wr)
                ws = response.weights(
                    wt.fixed, dict(snr=snr_r[m_rnd], size=size_r[m_rnd])
                )
                w_rnd[m_rnd] = np.where(np.isfinite(ws) & (ws > 0), ws, 0.0)
                ok_r = m_rnd & (w_rnd > 0)
                accumulate_slice_branch(
                    slices["size_round"],
                    ib,
                    np.clip(np.digitize(size_r, SIZE_EDGES) - 1, 0, 4),
                    ok_r,
                    w_rnd,
                    g1r,
                    g2r,
                )
                accumulate_slice_branch(
                    slices["snr_round"],
                    ib,
                    np.clip(np.digitize(snr_r, SNR_R_EDGES) - 1, 0, 4),
                    ok_r,
                    w_rnd,
                    g1r,
                    g2r,
                )
            accumulate_slice_branch(
                slices["psf_fwhm"],
                ib,
                np.clip(
                    np.digitize(
                        FWHM_SCALE * np.sqrt(np.maximum(br["psf_area"], 0.0)),
                        PSF_FWHM_EDGES,
                    )
                    - 1,
                    0,
                    3,
                ),
                in_r,
                wr,
                g1r,
                g2r,
            )
            accumulate_slice_branch(
                slices["mag_r"],
                ib,
                np.where(
                    np.isfinite(br["r_mag"]),
                    np.clip(np.digitize(br["r_mag"], MAG_EDGES) - 1, 0, 4),
                    4,
                ),
                np.ones(len(wr), bool),
                wr,
                g1r,
                g2r,
            )
            accumulate_slice_branch(
                slices["g_share"],
                ib,
                np.clip(
                    np.digitize(np.nan_to_num(br["g_share"]), GSHARE_EDGES) - 1, 0, 3
                ),
                in_r,
                wr,
                g1r,
                g2r,
            )
            accumulate_slice_branch(
                slices["abs_gal_b"],
                ib,
                np.clip(
                    np.digitize(abs_gal_b(br["ra"], br["dec"]), GALB_EDGES) - 1, 0, 3
                ),
                in_r,
                wr,
                g1r,
                g2r,
            )

            px = hp.ang2pix(
                NSIDE_HI, br["ra"], br["dec"], nest=True, lonlat=True
            ).astype(np.uint64)
            pk_l.append(
                (px << 10)
                | (
                    (ce.astype(np.uint64) * N_SLOTS + sl.astype(np.uint64)) * 2
                    + half_all[idx]
                )
            )
            if ib == 0:
                pw_l.append(wr)
                pq_l.append(np.zeros(len(wr)))
                for ok, bk, dt, fill in _GAL_SPECS:
                    v = br.get(bk)
                    gal_c[ok].append(
                        np.asarray(v, dtype=dt)
                        if v is not None
                        else np.full(len(idx), fill, dtype=dt)
                    )
                nep = (
                    br.get("NGMIX_N_EPOCH")
                    if "NGMIX_N_EPOCH" in br
                    else br.get("N_EPOCH")
                )
                gal_c["n_epoch"].append(
                    np.asarray(nep, np.float32)
                    if nep is not None
                    else np.full(len(idx), np.nan, np.float32)
                )
                gal_c["tile_idx"].append(np.full(len(idx), local_i, np.int16))
            else:
                pw_l.append(np.zeros(len(wr)))
                pq_l.append(
                    (1.0 if ib in (1, 3) else -1.0)
                    * wr
                    * (g1r if ib in (1, 2) else g2r)
                    * inv_4h
                )

        tnames.append(tid)
        tra.append(t_ra_m)
        tdec.append(t_dec_m)
        sc_l.append(sc)
        sw_l.append(sw)
        sn_l.append(sn)
        so_l.append(so)
        mom_l.append(mom.reshape(N_SLOTS, n_cells, 8))
        for k in SLICE_LABELS:
            sl_l[k].append(slices[k])

    if pk_l:
        uk, uinv = np.unique(np.concatenate(pk_l), return_inverse=True)
        pw_u = np.bincount(uinv, np.concatenate(pw_l), minlength=len(uk)).astype(
            np.float32
        )
        pq_u = np.bincount(uinv, np.concatenate(pq_l), minlength=len(uk)).astype(
            np.float32
        )
    else:
        uk, pw_u, pq_u = (
            np.empty(0, np.uint64),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
        )

    packed: dict[str, Any] = dict(
        shard=np.array(sname),
        shard_mtime=np.float64(smtime),
        r_limit=np.float64(r_limit),
        tile=np.array(tnames),
        tile_ra=np.array(tra, float),
        tile_dec=np.array(tdec, float),
        sums_count=np.stack(sc_l),
        sums_weight=np.stack(sw_l),
        sums_ns_e=np.stack(sn_l),
        sums_own_e=np.stack(so_l),
        moments=np.stack(mom_l),
        pix_key=uk,
        pix_w=pw_u,
        pix_q=pq_u,
        **{f"sl_{k}": np.stack(sl_l[k]) for k in SLICE_LABELS},
        **{
            f"gal_{k}": (np.concatenate(v) if v else np.empty(0, np.float32))
            for k, v in gal_c.items()
        },
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **packed)
    os.replace(tmp, cache_path)
    return sname, len(items), False


def extract_tiles(
    run_dir: str | Path,
    cache_dir: str | Path,
    *,
    selection_config: str | None = None,
    star_light: str | None = None,
    tiles_file: str | None = None,
    r_limit: float = 24.5,
    threads: int = 4,
    part: str | None = None,
) -> dict[str, Any]:
    """Extract and cache every tile/shard once under ``cache_dir/<selection_fingerprint>/``."""
    run_path = Path(run_dir)
    shards = discover_shards(run_path, tile_filter=read_tile_list(tiles_file))
    if not shards:
        raise FileNotFoundError(f"No completed tiles/shards found under {run_path}")
    if part:
        ki, _, ni = part.partition("/")
        shards = [s for idx, s in enumerate(shards) if idx % int(ni) == int(ki)]
    sel_hash = selection_fingerprint(
        selection_config, star_light=star_light, r_limit=r_limit
    )
    cache_root = Path(cache_dir) / sel_hash
    cache_root.mkdir(parents=True, exist_ok=True)
    work = [
        (
            sn,
            mt,
            it,
            str(cache_root / f"{sn}.npz"),
            selection_config,
            star_light,
            float(r_limit),
        )
        for sn, mt, it in shards
    ]
    # Check fast-path cache hits before loading the 645 MB star-light map.
    all_cached = all(
        (
            Path(w[3]).is_file()
            and _shard_cache_valid(Path(w[3]), [t for t, _ in w[2]], w[1], w[6])
        )
        for w in work
    )
    if all_cached:
        done = [(w[0], len(w[2]), True) for w in work]
    else:
        spec = _load_metacal_spec(selection_config, star_light)
        sl_map = None
        if star_light and os.path.isfile(star_light):
            import healsparse as hsp

            sl_map = hsp.HealSparseMap.read(star_light)
        _FORK_CTX.clear()
        _FORK_CTX.update(key=(selection_config, star_light), spec=spec, sl_map=sl_map)
        try:
            nw = min(max(1, int(threads)), len(work), 12)
            if nw > 1 and len(work) > 1:
                with ProcessPoolExecutor(
                    max_workers=nw, mp_context=multiprocessing.get_context("fork")
                ) as pool:
                    done = list(pool.map(_extract_shard_worker, work))
            else:
                done = [_extract_shard_worker(w) for w in work]
        finally:
            _FORK_CTX.clear()
    (cache_root / "cache_meta.json").write_text(
        json.dumps(
            dict(
                run_dir=str(run_path),
                selection_fingerprint=sel_hash,
                r_limit=float(r_limit),
                selection_config=selection_config,
                star_light=star_light,
                updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ),
            indent=2,
        )
        + "\n"
    )
    return dict(
        selection_fingerprint=sel_hash,
        cache_dir=str(cache_root),
        n_shards=len(done),
        n_tiles=sum(n for _, n, _ in done),
        n_cached=sum(1 for _, _, c in done if c),
        n_extracted=sum(1 for _, _, c in done if not c),
    )


def is_shard_cache_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / "cache_meta.json").is_file() or any(path.glob("*.npz")):
        return True
    return any((p / "cache_meta.json").is_file() for p in path.iterdir() if p.is_dir())


def resolve_shard_cache_dir(path: Path, sel_hash: str | None = None) -> Path | None:
    if not path.is_dir():
        return None
    if (path / "cache_meta.json").is_file() or any(path.glob("*.npz")):
        return path
    if sel_hash and (path / sel_hash).is_dir():
        return path / sel_hash
    subs = sorted(
        p for p in path.iterdir() if p.is_dir() and (p / "cache_meta.json").is_file()
    )
    return subs[0] if len(subs) == 1 else None


def _exact_moments_stats(
    mc: np.ndarray, rec: dict[str, Any], area_deg2: float
) -> dict[str, Any]:
    r_inv, c_cells, _ = cell_calibration_lookup(rec, mc.shape[0])
    sw, sw2, sw2_e2 = float(mc[:, 1].sum()), float(mc[:, 2].sum()), 0.0
    for rc in range(mc.shape[0]):
        _, _, w2, sg1, sg2, sg11, sg12, sg22 = mc[rc]
        if w2 > 0:
            ri, cv = r_inv[rc], c_cells[rc]
            m, a = ri.T @ ri, cv @ ri
            sw2_e2 += (
                m[0, 0] * sg11
                + 2.0 * m[0, 1] * sg12
                + m[1, 1] * sg22
                - 2.0 * a[0] * sg1
                - 2.0 * a[1] * sg2
                + float(cv @ cv) * w2
            )
    return dict(
        count=int(round(float(mc[:, 0].sum()))),
        area_deg2=float(area_deg2),
        n_eff=float(sw * sw / max(area_deg2 * 3600.0 * sw2, 1e-30)),
        sigma_e=float(np.sqrt(max(sw2_e2, 0.0) / max(2.0 * sw2, 1e-30))),
    )


def aggregate_cached_shards(
    cache_root: Path,
    *,
    selection_config: str | None = None,
    star_light: str | None = None,
    r_limit: float | None = None,
    tile_filter: set[str] | None = None,
    no_mcal_2pt: bool = False,
) -> dict[str, Any]:
    """Load cached shard ``.npz`` files and fit exact ``sp_validation.response`` calibration."""
    meta = (
        json.loads((cache_root / "cache_meta.json").read_text())
        if (cache_root / "cache_meta.json").is_file()
        else {}
    )
    sel_cfg, sl_path, r_lim_c = (
        selection_config or meta.get("selection_config"),
        star_light or meta.get("star_light"),
        float(meta.get("r_limit", 24.5)),
    )
    use_r_cut = True if r_limit is None else (0.0 < float(r_limit) < 90.0)
    _, wt, psf_e, g_e, n_cells, _ = _load_metacal_spec(sel_cfg, sl_path)

    npz_files = sorted(
        p for p in cache_root.glob("*.npz") if not p.name.startswith(".")
    )
    if not npz_files:
        raise FileNotFoundError(f"No cached shard .npz files in {cache_root}")

    gal_keys = [k for k, *_ in _GAL_SPECS] + ["n_epoch"]
    all_tiles, tra_l, tdec_l, sc_l, sw_l, sn_l, so_l, mom_l = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    sl_buf: dict[str, list[np.ndarray]] = {k: [] for k in SLICE_LABELS}
    gal_buf: dict[str, list[np.ndarray]] = {k: [] for k in (*gal_keys, "tile_id")}
    pk_l, pw_l, pq_l = [], [], []

    for sf in npz_files:
        with np.load(sf) as z:
            stiles = z["tile"].astype(str)
            kt = np.array(
                [tile_filter is None or t in tile_filter for t in stiles], bool
            )
            if not np.any(kt):
                continue
            all_tiles.extend(stiles[kt].tolist())
            tra_l.append(z["tile_ra"][kt])
            tdec_l.append(z["tile_dec"][kt])
            sc_l.append(z["sums_count"][kt].astype(np.int64))
            sw_l.append(z["sums_weight"][kt].astype(float))
            sn_l.append(z["sums_ns_e"][kt].astype(float))
            so_l.append(z["sums_own_e"][kt].astype(float))
            mom_l.append(z["moments"][kt].astype(float))
            for k in SLICE_LABELS:
                sl_buf[k].append(z[f"sl_{k}"][kt].astype(float))
            if len(z["gal_ra"]) and np.any(
                kg := kt[z["gal_tile_idx"]]
                & ((z["gal_slot"] < 5) if use_r_cut else True)
            ):
                for k in gal_keys:
                    gal_buf[k].append(z[f"gal_{k}"][kg])
                gal_buf["tile_id"].append(stiles[z["gal_tile_idx"][kg]])
            if len(z["pix_key"]) and bool(np.all(kt)):
                pk_l.append(z["pix_key"])
                pw_l.append(z["pix_w"])
                pq_l.append(z["pix_q"])

    if not all_tiles or not gal_buf["ra"]:
        raise RuntimeError(f"Zero selected galaxies in shard cache {cache_root}")

    sc_all = np.concatenate(sc_l).reshape(-1, 5, N_SLOTS, n_cells)
    sw_all = np.concatenate(sw_l).reshape(-1, 5, N_SLOTS, n_cells)
    sn_all = np.concatenate(sn_l).reshape(-1, 5, 2, N_SLOTS, n_cells)
    so_all = np.concatenate(so_l).reshape(-1, 5, 2, N_SLOTS, n_cells)
    mom_all, n_tiles = np.concatenate(mom_l), len(all_tiles)
    apply_cells = n_tiles >= sample_pipeline.MIN_TILES_FOR_CELLS

    def _fit(osl: slice | int) -> dict[str, Any] | None:
        s_obj = contract_fixed_weight_sums(
            sc_all.sum(0),
            sw_all.sum(0),
            sn_all.sum(0),
            so_all.sum(0),
            step=wt.step,
            outer_slice=osl,
        )
        if not np.all(s_obj.arrays["weight"].sum(axis=(1, 2)) > 0):
            return None
        est = response.estimate(s_obj, _UNIT_TABLE, estimator=wt.estimator)
        rec = response.record(est, wt.scheme)
        rec.update(
            count=int(est["counts"]["ns"]),
            weight=float(est["weight_sums"]["ns"]),
            cells=response.cell_responses(
                s_obj,
                _UNIT_TABLE,
                psf_e,
                estimator=wt.estimator,
                g_share_edges=g_e or None,
                min_share=sample_pipeline.MIN_STEP_SHARE,
                apply_cells=apply_cells,
            ),
        )
        return rec

    rec_3x2, rec_rel = _fit(slice(0, 5)), _fit(slice(0, N_SLOTS))
    primary = rec_3x2 if (use_r_cut and rec_3x2 is not None) else rec_rel
    assert primary is not None
    primary.update(
        n_tiles=n_tiles,
        apply_cells=apply_cells,
        sample=f"r<{r_lim_c:g}" if use_r_cut else "released",
        samples={
            "3x2pt": rec_3x2,
            "released": rec_rel,
            **{f"bin{b + 1}": _fit(b + 1) for b in range(4)},
        },
    )

    r_inv, c_cells, r_scalar = cell_calibration_lookup(primary, n_cells)
    ra, dec, g1, g2, w = (
        np.concatenate(gal_buf[k]).astype(float) for k in ("ra", "dec", "g1", "g2", "w")
    )
    ce, sl = (
        np.concatenate(gal_buf["cell"]).astype(np.int64),
        np.concatenate(gal_buf["slot"]).astype(np.int8),
    )
    ri, cc = r_inv[ce], c_cells[ce]
    e1, e2 = (
        ri[:, 0, 0] * g1 + ri[:, 0, 1] * g2 - cc[:, 0],
        ri[:, 1, 0] * g1 + ri[:, 1, 1] * g2 - cc[:, 1],
    )

    t_ra, t_dec, t_pix = (
        np.concatenate(tra_l),
        np.concatenate(tdec_l),
        np.zeros(n_tiles, np.int64),
    )
    if np.any(ok_p := np.isfinite(t_ra) & np.isfinite(t_dec)):
        t_pix[ok_p] = hp.ang2pix(16, t_ra[ok_p], t_dec[ok_p], lonlat=True)
    _, t_blk = np.unique(t_pix, return_inverse=True)
    if int(t_blk.max()) + 1 < 2 and n_tiles >= 2:
        t_blk = np.arange(n_tiles, dtype=np.int64)
    joint_slices = {
        k: measure_joint_slices(np.concatenate(sl_buf[k]), t_blk, labs, step=wt.step)
        for k, labs in SLICE_LABELS.items()
    }

    slot_sl = slice(0, 5) if use_r_cut else slice(0, N_SLOTS)
    sc_t, sw_t, so_t = (
        sc_all[:, :, slot_sl].sum(2),
        sw_all[:, :, slot_sl].sum(2),
        so_all[:, :, :, slot_sl].sum(3),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        r_pred = (sw_t[:, 0] @ r_scalar) / np.maximum(sw_t[:, 0].sum(1), 1e-30)
        r_obs = (
            0.5
            * (
                (
                    so_t[:, 1, 0].sum(1) / np.maximum(sw_t[:, 1].sum(1), 1e-30)
                    - so_t[:, 2, 0].sum(1) / np.maximum(sw_t[:, 2].sum(1), 1e-30)
                )
                + (
                    so_t[:, 3, 1].sum(1) / np.maximum(sw_t[:, 3].sum(1), 1e-30)
                    - so_t[:, 4, 1].sum(1) / np.maximum(sw_t[:, 4].sum(1), 1e-30)
                )
            )
            / (2.0 * wt.step)
        )
    area_pri = float(
        len(np.unique(hp.ang2pix(NSIDE_HI, ra, dec, nest=True, lonlat=True)))
        * hp.nside2pixarea(NSIDE_HI, degrees=True)
    )
    if rec_3x2 is not None:
        primary["moments_3x2pt"] = _exact_moments_stats(
            mom_all[:, :5].sum((0, 1)), rec_3x2, area_pri
        )
    if rec_rel is not None:
        primary["moments_released"] = _exact_moments_stats(
            mom_all.sum((0, 1)), rec_rel, area_pri
        )

    raw_mcal = None
    if pk_l and not no_mcal_2pt:
        ak, aw, aq = (
            np.concatenate(pk_l),
            np.concatenate(pw_l).astype(float),
            np.concatenate(pq_l).astype(float),
        )
        px, rem = (ak >> 10).astype(np.uint32), (ak & 0x3FF).astype(np.int64)
        half_p, cs = rem & 1, rem >> 1
        ce_p, sl_p = cs // N_SLOTS, cs % N_SLOTS
        if np.any(kp := (sl_p < 5) if use_r_cut else np.ones(len(sl_p), bool)):
            r_glob = 0.5 * (primary["R"][0][0] + primary["R"][1][1])
            up, uinv = np.unique(px[kp], return_inverse=True)
            ih, mcal = uinv * 2 + half_p[kp], np.zeros((len(up), 2, 3), float)
            mcal[:, :, 0] = np.bincount(ih, aw[kp], minlength=len(up) * 2).reshape(
                -1, 2
            )
            mcal[:, :, 1] = np.bincount(
                ih, aq[kp] / r_scalar[ce_p[kp]], minlength=len(up) * 2
            ).reshape(-1, 2)
            mcal[:, :, 2] = np.bincount(
                ih, aq[kp] / r_glob, minlength=len(up) * 2
            ).reshape(-1, 2)
            raw_mcal = dict(upix=up, mcal=mcal, nside=NSIDE_HI)

    def _opt(key, dt=np.float64):
        arr = np.concatenate(gal_buf[key]).astype(dt)
        return arr if (dt is bool or np.any(np.isfinite(arr))) else None

    return dict(
        ra=ra,
        dec=dec,
        e1=e1,
        e2=e2,
        w=w,
        bin_id=np.where((sl >= 1) & (sl <= 4), sl - 1, -1).astype(np.int8),
        tile_id=np.concatenate(gal_buf["tile_id"]),
        cell=ce,
        **{
            k: _opt(k)
            for k in (
                "e1_psf",
                "e2_psf",
                "e1_psf_g",
                "e2_psf_g",
                "e1_psf_z",
                "e2_psf_z",
                "t_psf",
                "size_ratio",
                "snr",
                "mag_r",
                "g_share",
                "n_epoch",
            )
        },
        z_fitted=_opt("z_fitted", bool),
        gaia_star=_opt("gaia_star", bool),
        calibration_record=primary,
        weight_column=f"w_{wt.scheme}",
        selection_fingerprint=meta.get("selection_fingerprint")
        or selection_fingerprint(sel_cfg, star_light=sl_path, r_limit=r_lim_c),
        cache_stats=dict(
            cache_dir=str(cache_root), n_shards=len(npz_files), n_tiles=n_tiles
        ),
        joint_slices=joint_slices,
        raw_mcal_pixels=raw_mcal,
        r_cut_applied=use_r_cut,
        tile_response_table=dict(
            tiles=np.array(all_tiles),
            count=sc_t[:, 0].sum(1),
            r_obs=r_obs,
            r_pred=r_pred,
            res32=(r_obs - r_pred) / np.maximum(r_pred, 1e-12),
        ),
    )
