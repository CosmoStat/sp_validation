"""Single-pass catalogue, star/PSF, and shard-cache loading for ``spv-check``."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .. import blinding, io
from ..data_roots import load_yaml, localise
from .config import ValidationConfig
from .primitives import FWHM_SCALE, SPV_ROOT, selection_fingerprint
from .shards import (
    aggregate_cached_shards,
    extract_tiles,
    is_shard_cache_dir,
    read_tile_list,
    resolve_shard_cache_dir,
)

COL_MAP: dict[str, tuple[str, ...]] = {
    "ra": ("RA", "ra", "XWIN_WORLD", "ALPHA_J2000"),
    "dec": ("Dec", "DEC", "dec", "YWIN_WORLD", "DELTA_J2000"),
    "e1": ("e1", "g1", "e1_uncal"),
    "e2": ("e2", "g2", "e2_uncal"),
    "w": ("w_score", "w_des", "w_iv", "w", "weight"),
    "bin": ("bin", "TOM_BIN_ID", "tomo_bin"),
    "tile": ("TILE_ID", "TILE_KEY", "tile_id"),
    "e1_psf": ("e1_PSF", "e1_psf", "NGMIX_G1_PSF_ORIG_NOSHEAR", "HSM_G1_PSF"),
    "e2_psf": ("e2_PSF", "e2_psf", "NGMIX_G2_PSF_ORIG_NOSHEAR", "HSM_G2_PSF"),
    "t_psf": (
        "T_PSF_FIT",
        "T_PSF",
        "NGMIX_T_PSF_RECONV_NOSHEAR",
        "NGMIX_T_PSF_ORIG_NOSHEAR",
    ),
    "fwhm_psf": ("fwhm_PSF", "FWHM_PSF"),
    "size_ratio": ("SIZE_RATIO", "size_ratio"),
    "snr": ("SNR", "snr", "NGMIX_SNR_NOSHEAR"),
    "mag_r": ("MAG_r", "mag", "MAG_AUTO", "r_mag"),
    "g_share": ("G_SHARE", "g_share"),
    "z_fitted": ("Z_FITTED", "z_fitted"),
    "n_epoch": ("N_EPOCH", "NGMIX_N_EPOCH", "n_epoch"),
    "gaia_star": ("GAIA_STAR", "gaia_star"),
    "cell": ("cell", "COLOR_CELL"),
    "star_e1p": ("HSM_G1_PSF", "e1_PSF", "piff_e1", "e1"),
    "star_e2p": ("HSM_G2_PSF", "e2_PSF", "piff_e2", "e2"),
    "star_e1s": ("HSM_G1_STAR", "e1_star", "obs_e1"),
    "star_e2s": ("HSM_G2_STAR", "e2_star", "obs_e2"),
    "star_tp": ("HSM_T_PSF", "piff_T", "T_PSF"),
    "star_ts": ("HSM_T_STAR", "obs_T", "T_STAR"),
    "star_mag": ("MAG", "mag"),
    "star_exp": ("EXPOSURE", "EXPID"),
}
_FILTER_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|==|!=|<|>)\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*$"
)
_ARRAY_FIELDS = (
    "ra",
    "dec",
    "e1",
    "e2",
    "w",
    "bin_id",
    "tile_id",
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
    "z_fitted",
    "n_epoch",
    "gaia_star",
    "cell",
)


@dataclass
class CatalogData:
    ra: np.ndarray
    dec: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    w: np.ndarray
    source_path: str
    source_format: str
    declared_blind: str | None
    is_blinded: bool
    bin_id: np.ndarray | None = None
    tile_id: np.ndarray | None = None
    e1_psf: np.ndarray | None = None
    e2_psf: np.ndarray | None = None
    e1_psf_g: np.ndarray | None = None
    e2_psf_g: np.ndarray | None = None
    e1_psf_z: np.ndarray | None = None
    e2_psf_z: np.ndarray | None = None
    t_psf: np.ndarray | None = None
    size_ratio: np.ndarray | None = None
    snr: np.ndarray | None = None
    mag_r: np.ndarray | None = None
    g_share: np.ndarray | None = None
    z_fitted: np.ndarray | None = None
    n_epoch: np.ndarray | None = None
    gaia_star: np.ndarray | None = None
    cell: np.ndarray | None = None
    calibration_record: dict[str, Any] | None = None
    area_deg2: float | None = None
    n_raw: int = 0
    n_nonfinite_dropped: int = 0
    weight_column: str | None = None
    columns_loaded: list[str] = field(default_factory=list)
    load_seconds: float = 0.0
    selection_key: str | None = None
    shard_cache_stats: dict[str, Any] | None = None
    joint_slices: dict[str, Any] | None = None
    raw_mcal_pixels: dict[str, Any] | None = None
    tile_response_table: dict[str, Any] | None = None
    nz: tuple[np.ndarray, np.ndarray] | None = None
    resolved_stars_path: str | None = None
    resolved_mask_path: str | None = None

    @property
    def n_gal(self) -> int:
        return int(len(self.ra))

    def has_tomography(self) -> bool:
        return self.bin_id is not None and bool(np.any(self.bin_id >= 0))

    def bin_values(self) -> list[int]:
        return (
            sorted(int(b) for b in np.unique(self.bin_id[self.bin_id >= 0]))
            if self.has_tomography()
            else []
        )


@dataclass
class StarData:
    ra: np.ndarray
    dec: np.ndarray
    e1_psf: np.ndarray
    e2_psf: np.ndarray
    e1_star: np.ndarray
    e2_star: np.ndarray
    t_psf: np.ndarray
    t_star: np.ndarray
    mag: np.ndarray | None = None
    exposure: np.ndarray | None = None
    w: np.ndarray | None = None
    source_path: str = ""
    n_raw: int = 0
    n_flagged_dropped: int = 0

    @property
    def n_stars(self) -> int:
        return int(len(self.ra))


def current_spv_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(SPV_ROOT), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def resolve_blinding(
    declared_blind: str | None, *, allow_unblinded: bool = False
) -> bool:
    """Return ``is_blinded`` and refuse unblinding any catalogue declaring an active blind."""
    norm = None if declared_blind is None else str(declared_blind).strip()
    if allow_unblinded and norm not in (None, "", "none"):
        raise blinding.BlindingError(
            f"Refusing unblinded mode on catalogue declaring blind {norm!r}. "
            "Drop --unblinded-published/--mock to run blind-safe null tests, or use --save-sacc --blind."
        )
    return not allow_unblinded


def _pick(avail: set[str], key: str, explicit: str | None = None) -> str | None:
    return (
        explicit
        if (explicit and explicit in avail)
        else next((c for c in COL_MAP[key] if c in avail), None)
    )


def detect_input_format(
    catalog: str, cat_config: str | None = None
) -> tuple[str, Path | None]:
    p = Path(catalog)
    if cat_config is not None and not p.exists():
        return "cat_config", None
    if p.is_dir():
        if io.hats_catalogue_dir(p) is not None:
            return "hats", p
        if (cal := p / "catalogs" / "calibrated").is_dir() and io.hats_catalogue_dir(
            cal
        ) is not None:
            return "hats", cal
        if is_shard_cache_dir(p):
            return "shard_cache", p
        if (
            ((p / "looks").is_dir() and any((p / "looks").glob("shard_*.json")))
            or any(p.glob("shard_*/COMPLETE.json"))
            or any(p.glob("final_cat-*.hdf5"))
        ):
            return "survey_shards", p
        if any(p.glob("*.parquet")):
            return "parquet_dir", p
        raise ValueError(f"Unrecognized catalogue directory: {p}")
    if not p.exists():
        raise FileNotFoundError(f"Catalogue path does not exist: {catalog}")
    if p.suffix.lower() in (".npz", ".parquet"):
        return p.suffix.lower()[1:], p
    if h5py.is_hdf5(p):
        with h5py.File(p, "r") as f:
            keys = set(f.keys())
        return (
            ("survey_shards", p)
            if (
                "NGMIX_G1_NOSHEAR" in keys
                and "NGMIX_G1_1P" in keys
                and "e1" not in keys
            )
            else ("hdf5", p)
        )
    return "fits", p


def _normalize_bins(raw: np.ndarray | None, col: str | None) -> np.ndarray | None:
    if raw is None:
        return None
    b = np.asarray(raw)
    b = (
        np.where(np.isfinite(b), np.rint(b), -1).astype(np.int8)
        if np.issubdtype(b.dtype, np.floating)
        else b.astype(np.int8, copy=False)
    )
    return (
        np.where(b > 0, b - 1, -1).astype(np.int8)
        if (
            col == "TOM_BIN_ID"
            or (col != "bin" and np.any(b > 0) and not np.any(b == 0))
        )
        else b
    )


def _canonical_tile(val: Any) -> str:
    s = (val.decode() if isinstance(val, (bytes, np.bytes_)) else str(val)).strip()
    if "." in s and all(x.isdigit() for x in s.split(".", 1)):
        a, b = s.split(".", 1)
        return f"{int(a):03d}.{b.ljust(3, '0')[:3]}"
    return (
        f"{int(s) // 1000:03d}.{int(s) % 1000:03d}"
        if (s.isdigit() and len(s) >= 4)
        else s
    )


_FILTER_COLS = {
    "z_fitted": "z_fitted",
    "g_share": "g_share",
    "mag_r": "mag_r",
    "mag": "mag_r",
    "snr": "snr",
    "size_ratio": "size_ratio",
    "t_psf": "t_psf",
    "n_epoch": "n_epoch",
    "bin": "bin_id",
    "ra": "ra",
    "dec": "dec",
}


def _apply_filters(
    cat: CatalogData, cfg: ValidationConfig, *, skip_r_limit: bool = False
) -> CatalogData:
    n = cat.n_gal
    mask = (
        np.isfinite(cat.ra)
        & np.isfinite(cat.dec)
        & np.isfinite(cat.e1)
        & np.isfinite(cat.e2)
        & np.isfinite(cat.w)
        & (cat.w > 0)
    )
    cat.n_nonfinite_dropped += int(n - np.count_nonzero(mask))
    if cfg.region is not None:
        r0, r1, d0, d1 = cfg.region
        mask &= (cat.ra >= r0) & (cat.ra < r1) & (cat.dec >= d0) & (cat.dec < d1)
    if (tf := read_tile_list(cfg.tiles_file)) is not None and cat.tile_id is not None:
        mask &= np.isin(
            np.array([_canonical_tile(t) for t in cat.tile_id]),
            list({_canonical_tile(t) for t in tf}),
        )
    if not skip_r_limit and cfg.r_limit is not None and cat.mag_r is not None:
        mask &= np.isfinite(cat.mag_r) & (cat.mag_r < float(cfg.r_limit))
    for tok in (
        t.strip() for t in re.split(r"[,;&]+", cfg.filter_expr or "") if t.strip()
    ):
        low = tok.lower()
        if low in ("with_z", "no_z"):
            if cat.z_fitted is None:
                raise ValueError(f"--filter {tok} requires Z_FITTED")
            mask &= (
                np.asarray(cat.z_fitted, bool)
                if low == "with_z"
                else ~np.asarray(cat.z_fitted, bool)
            )
        elif low in ("g_high", "g_low"):
            if cat.g_share is None:
                raise ValueError(f"--filter {tok} requires G_SHARE")
            mask &= np.isfinite(cat.g_share) & (
                cat.g_share >= 0.48 if low == "g_high" else cat.g_share < 0.24
            )
        elif m := _FILTER_RE.match(tok):
            col, op, val_s = m.groups()
            attr = _FILTER_COLS.get(col.lower())
            if attr is None or (arr := getattr(cat, attr)) is None:
                raise ValueError(f"Filter column {col!r} is not available")
            af, v = np.asarray(arr, float), float(val_s)
            mask &= (
                np.isfinite(af)
                & {
                    "<": af < v,
                    "<=": af <= v,
                    ">": af > v,
                    ">=": af >= v,
                    "==": af == v,
                    "!=": af != v,
                }[op]
            )
        else:
            raise ValueError(f"Unsupported filter predicate {tok!r}")
    idx = np.flatnonzero(mask)
    if cfg.max_rows is not None and len(idx) > int(cfg.max_rows):
        idx = np.sort(
            np.random.default_rng(20270102).choice(
                idx, size=int(cfg.max_rows), replace=False
            )
        )
    if len(idx) < n:
        for f in _ARRAY_FIELDS:
            if (arr := getattr(cat, f)) is not None:
                setattr(cat, f, np.ascontiguousarray(arr[idx]))
        if cfg.region is not None or cfg.tiles_file or cfg.filter_expr:
            cat.area_deg2 = None
    return cat


def _load_nz(path: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    if not path or not os.path.isfile(path):
        return None
    tbl = np.loadtxt(path)
    if tbl.ndim == 1:
        raise ValueError(f"Expected >=2 columns in n(z) file {path}")
    return np.asarray(tbl[:, 0], float), (
        np.sum(tbl[:, 1:], axis=1) if tbl.shape[1] > 2 else np.asarray(tbl[:, 1], float)
    )


def _load_table_or_npz(
    path: Path,
    fmt: str,
    cfg: ValidationConfig,
    *,
    declared_blind: str | None = None,
    col_overrides: dict[str, str] | None = None,
    r_scalar: float | None = None,
    r11_col: str | None = None,
    r22_col: str | None = None,
    resolved_stars: str | None = None,
    resolved_mask: str | None = None,
    resolved_nz: str | None = None,
    area_hint: float | None = None,
) -> CatalogData:
    t0, ov = time.perf_counter(), col_overrides or {}
    rec = io.read_record(path) if fmt not in ("parquet", "parquet_dir") else None
    if declared_blind is None and isinstance(rec, dict) and "blind" in rec:
        declared_blind = str(rec["blind"])

    if fmt == "npz":
        with np.load(path) as z:
            declared_blind = (
                declared_blind
                if declared_blind is not None
                else (str(z["blind"]) if "blind" in z.files else None)
            )
            is_blinded = resolve_blinding(
                declared_blind, allow_unblinded=cfg.unblinded_published or cfg.is_mock
            )
            cols = {k: z[k] for k in z.files if k != "blind"}
    else:
        is_blinded = resolve_blinding(
            declared_blind, allow_unblinded=cfg.unblinded_published or cfg.is_mock
        )
        if fmt in ("parquet", "parquet_dir"):
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
            avail, reader = set(pq.read_schema(pq_files[0]).names), None
        else:
            reader = io.Catalogue(path, column_map=cfg.column_map or None)
            avail = set(reader.whole.dtype.names or ())
        try:
            en = set(cfg.enabled_tests())
            need_d = bool(en & {"catalog_summary", "psf_object", "systematic_splits"})
            wkeys = ["ra", "dec", "e1", "e2", "w", "bin"] + (
                ["tile"]
                if (need_d or "tangential_nulls" in en or cfg.tiles_file)
                else []
            )
            wkeys += (
                [
                    "e1_psf",
                    "e2_psf",
                    "t_psf",
                    "fwhm_psf",
                    "size_ratio",
                    "snr",
                    "mag_r",
                    "g_share",
                    "z_fitted",
                    "n_epoch",
                    "gaia_star",
                ]
                if need_d
                else (
                    ["mag_r", "g_share", "z_fitted"]
                    if (cfg.r_limit is not None or cfg.filter_expr)
                    else []
                )
            )
            if "systematic_splits" in en:
                wkeys.append("cell")
            ovm = {
                "ra": ov.get("ra_col"),
                "dec": ov.get("dec_col"),
                "e1": ov.get("e1_col"),
                "e2": ov.get("e2_col"),
                "w": ov.get("w_col"),
                "bin": ov.get("tomo_bin_col"),
                "e1_psf": ov.get("e1_PSF_col"),
                "e2_psf": ov.get("e2_PSF_col"),
            }
            extras = [
                c
                for c in (
                    "NGMIX_G1_PSF_ORIG_G",
                    "NGMIX_G2_PSF_ORIG_G",
                    "NGMIX_G1_PSF_ORIG_Z",
                    "NGMIX_G2_PSF_ORIG_Z",
                    "NGMIX_T_NOSHEAR",
                )
                if need_d and c in avail
            ]
            extras += [
                c
                for c in (
                    r11_col,
                    r22_col,
                    "R_g11" if rec is None else None,
                    "R_g22" if rec is None else None,
                )
                if c and c in avail
            ]
            want = [
                c
                for c in dict.fromkeys(
                    [*(_pick(avail, k, ovm.get(k)) for k in wkeys), *extras]
                )
                if c
            ]
            if reader is not None:
                cols = reader.read_columns(want)
            else:
                tbl = (
                    pa.concat_tables([pq.read_table(f, columns=want) for f in pq_files])
                    if len(pq_files) > 1
                    else pq.read_table(pq_files[0], columns=want)
                )
                cols = {c: tbl.column(c).to_numpy(zero_copy_only=False) for c in want}
        finally:
            if reader is not None:
                reader.close()

    av = set(cols)
    ra_c, dec_c = _pick(av, "ra", ov.get("ra_col")), _pick(av, "dec", ov.get("dec_col"))
    e1_c, e2_c, w_c = (
        _pick(av, "e1", ov.get("e1_col")),
        _pick(av, "e2", ov.get("e2_col")),
        _pick(av, "w", ov.get("w_col")),
    )
    if not all((ra_c, dec_c, e1_c, e2_c)):
        raise KeyError(f"{path} missing RA/Dec/e1/e2; available={sorted(av)[:25]}")

    ra, dec, e1, e2 = (np.asarray(cols[c], float) for c in (ra_c, dec_c, e1_c, e2_c))
    w = np.asarray(cols[w_c], float) if w_c else np.ones(len(ra))
    if r11_col and r11_col in cols and r22_col and r22_col in cols:
        r1m, r2m = (
            float(np.average(cols[r11_col], weights=w)),
            float(np.average(cols[r22_col], weights=w)),
        )
        e1, e2, rec = (
            e1 / r1m,
            e2 / r2m,
            (rec or {"R": [[r1m, 0.0], [0.0, r2m]], "source": "column_mean_R11_R22"}),
        )
    elif r_scalar is not None and abs(float(r_scalar) - 1.0) > 1e-12:
        e1, e2, rec = (
            e1 / float(r_scalar),
            e2 / float(r_scalar),
            (
                rec
                or {
                    "R": [[float(r_scalar), 0.0], [0.0, float(r_scalar)]],
                    "source": "scalar_R",
                }
            ),
        )
    elif rec is None and "R_g11" in cols and "R_g22" in cols:
        rg1, rg2 = np.asarray(cols["R_g11"], float), np.asarray(cols["R_g22"], float)
        if np.any(
            ok_r := np.isfinite(rg1) & np.isfinite(rg2) & np.isfinite(w) & (w > 0)
        ):
            rec = {
                "R_g": [
                    [float(np.average(rg1[ok_r], weights=w[ok_r])), 0.0],
                    [0.0, float(np.average(rg2[ok_r], weights=w[ok_r]))],
                ]
            }

    def _opt(key, dt=np.float64, exp=None):
        c = _pick(av, key, exp)
        return (
            None
            if c is None
            else (
                np.asarray(cols[c], dtype=dt) if dt is not None else np.asarray(cols[c])
            )
        )

    t_psf = _opt("t_psf")
    if t_psf is None and (fwhm := _opt("fwhm_psf")) is not None:
        t_psf = (fwhm / FWHM_SCALE) ** 2
    size_ratio = _opt("size_ratio")
    if size_ratio is None and "NGMIX_T_NOSHEAR" in cols and t_psf is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            size_ratio = np.asarray(cols["NGMIX_T_NOSHEAR"], float) / t_psf

    bin_c, st = (
        _pick(av, "bin", ov.get("tomo_bin_col")),
        (path.stat() if path.is_file() else None),
    )
    cat = CatalogData(
        ra=ra,
        dec=dec,
        e1=e1,
        e2=e2,
        w=w,
        source_path=str(path),
        source_format=fmt,
        declared_blind=declared_blind,
        is_blinded=is_blinded,
        bin_id=_normalize_bins(cols[bin_c] if bin_c else None, bin_c),
        tile_id=_opt("tile", None),
        e1_psf=_opt("e1_psf", exp=ov.get("e1_PSF_col")),
        e2_psf=_opt("e2_psf", exp=ov.get("e2_PSF_col")),
        e1_psf_g=np.asarray(cols["NGMIX_G1_PSF_ORIG_G"], float)
        if "NGMIX_G1_PSF_ORIG_G" in cols
        else None,
        e2_psf_g=np.asarray(cols["NGMIX_G2_PSF_ORIG_G"], float)
        if "NGMIX_G2_PSF_ORIG_G" in cols
        else None,
        e1_psf_z=np.asarray(cols["NGMIX_G1_PSF_ORIG_Z"], float)
        if "NGMIX_G1_PSF_ORIG_Z" in cols
        else None,
        e2_psf_z=np.asarray(cols["NGMIX_G2_PSF_ORIG_Z"], float)
        if "NGMIX_G2_PSF_ORIG_Z" in cols
        else None,
        t_psf=t_psf,
        size_ratio=size_ratio,
        snr=_opt("snr"),
        mag_r=_opt("mag_r"),
        g_share=_opt("g_share"),
        z_fitted=_opt("z_fitted", bool),
        n_epoch=_opt("n_epoch"),
        gaia_star=_opt("gaia_star", bool),
        cell=_opt("cell", np.int64),
        calibration_record=rec,
        area_deg2=area_hint,
        n_raw=len(ra),
        weight_column=w_c or "<unit>",
        columns_loaded=sorted(av),
        load_seconds=time.perf_counter() - t0,
        selection_key=f"{path.name}:{st.st_size}:{int(st.st_mtime)}"
        if st
        else path.name,
        nz=_load_nz(cfg.nz_path or resolved_nz),
        resolved_stars_path=cfg.stars or resolved_stars,
        resolved_mask_path=cfg.mask or resolved_mask,
    )
    return _apply_filters(cat, cfg)


def _load_cat_config_entry(version: str, cfg: ValidationConfig) -> CatalogData:
    cc = localise(load_yaml(cfg.cat_config))
    if version not in cc:
        raise KeyError(f"Version {version!r} not found in {cfg.cat_config}")
    entry, shear, declared_blind = (
        cc[version],
        cc[version]["shear"],
        blinding.blind_of(cc, version),
    )
    resolve_blinding(
        declared_blind, allow_unblinded=cfg.unblinded_published or cfg.is_mock
    )
    sub = Path(entry.get("subdir", ""))

    def _res(p):
        cand = Path(p) if (p and Path(p).is_absolute()) else (sub / p if p else None)
        return str(cand) if (cand and cand.exists()) else None

    shear_p = (
        Path(shear["path"])
        if Path(shear["path"]).is_absolute()
        else sub / shear["path"]
    )
    fmt, resolved = detect_input_format(str(shear_p))
    assert resolved is not None
    ov = {
        k: shear[k]
        for k in (
            "ra_col",
            "dec_col",
            "e1_col",
            "e2_col",
            "w_col",
            "e1_PSF_col",
            "e2_PSF_col",
            "tomo_bin_col",
        )
        if k in shear
    }
    mask_p = _res(entry.get("mask"))
    area_h = (
        float(entry["cov_th"]["A"])
        if (entry.get("cov_th") or {}).get("A") is not None and not mask_p
        else None
    )
    cat = _load_table_or_npz(
        resolved,
        fmt,
        cfg,
        declared_blind=declared_blind,
        col_overrides=ov,
        r_scalar=shear.get("R"),
        r11_col=shear.get("R11") if isinstance(shear.get("R11"), str) else None,
        r22_col=shear.get("R22") if isinstance(shear.get("R22"), str) else None,
        resolved_stars=_res((entry.get("psf") or {}).get("path")),
        resolved_mask=mask_p,
        resolved_nz=_res(shear.get("redshift_path")),
        area_hint=area_h,
    )
    cat.source_format = f"cat_config:{fmt}"
    return cat


def _load_shards_or_cache(path: Path, fmt: str, cfg: ValidationConfig) -> CatalogData:
    t0 = time.perf_counter()
    declared_blind = "none" if cfg.is_mock else "unions"
    is_blinded = resolve_blinding(
        declared_blind, allow_unblinded=cfg.unblinded_published or cfg.is_mock
    )
    r_lim, ext = (24.5 if cfg.r_limit is None else float(cfg.r_limit)), None
    if fmt == "survey_shards":
        ext = extract_tiles(
            path,
            cfg.cache_dir or (cfg.out_dir / "shard_cache"),
            selection_config=cfg.selection_config,
            star_light=cfg.star_light,
            tiles_file=cfg.tiles_file,
            r_limit=r_lim,
            threads=cfg.threads,
        )
        cache_root = Path(ext["cache_dir"])
    else:
        cache_root = resolve_shard_cache_dir(
            path,
            selection_fingerprint(
                cfg.selection_config, star_light=cfg.star_light, r_limit=r_lim
            ),
        )
        if cache_root is None:
            raise FileNotFoundError(f"No shard cache under {path}")

    agg = aggregate_cached_shards(
        cache_root,
        selection_config=cfg.selection_config,
        star_light=cfg.star_light,
        r_limit=cfg.r_limit,
        tile_filter=read_tile_list(cfg.tiles_file),
        no_mcal_2pt=cfg.no_mcal_2pt,
    )
    cat = CatalogData(
        ra=agg["ra"],
        dec=agg["dec"],
        e1=agg["e1"],
        e2=agg["e2"],
        w=agg["w"],
        source_path=str(path),
        source_format=fmt,
        declared_blind=declared_blind,
        is_blinded=is_blinded,
        **{
            k: agg[k]
            for k in (
                "bin_id",
                "tile_id",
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
                "z_fitted",
                "n_epoch",
                "gaia_star",
                "cell",
                "calibration_record",
                "weight_column",
                "joint_slices",
                "raw_mcal_pixels",
                "tile_response_table",
            )
        },
        n_raw=len(agg["ra"]),
        columns_loaded=[f"{fmt}:sample.pipeline"],
        load_seconds=time.perf_counter() - t0,
        selection_key=agg["selection_fingerprint"],
        shard_cache_stats={
            **(ext or {}),
            **agg["cache_stats"],
            "selection_fingerprint": agg["selection_fingerprint"],
        },
        nz=_load_nz(cfg.nz_path),
        resolved_stars_path=cfg.stars,
        resolved_mask_path=cfg.mask,
    )
    return _apply_filters(cat, cfg, skip_r_limit=agg["r_cut_applied"])


def load_catalog(cfg: ValidationConfig) -> CatalogData:
    fmt, resolved = detect_input_format(cfg.catalog, cfg.cat_config)
    if fmt == "cat_config":
        return _load_cat_config_entry(cfg.catalog, cfg)
    assert resolved is not None
    return (
        _load_shards_or_cache(resolved, fmt, cfg)
        if fmt in ("survey_shards", "shard_cache")
        else _load_table_or_npz(resolved, fmt, cfg)
    )


def _read_table_cols(path: Path, want: set[str]) -> dict[str, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path) as z:
            return {k: z[k] for k in z.files if not want or k in want}
    with io.Catalogue(path) as cat:
        avail = set(cat.whole.dtype.names or ())
        return cat.read_columns(
            [c for c in want if c in avail] if want else sorted(avail)
        )


def load_stars(path: str | Path, region=None) -> StarData:
    p = Path(path)
    want = {
        c
        for k in (
            "ra",
            "dec",
            "star_e1p",
            "star_e2p",
            "star_e1s",
            "star_e2s",
            "star_tp",
            "star_ts",
            "star_mag",
            "star_exp",
        )
        for c in COL_MAP[k]
    } | {"HSM_FLAG_PSF", "HSM_FLAG_STAR", "de1", "de2", "w"}
    cols = _read_table_cols(p, want)
    av = set(cols)
    c_ra, c_dec, c_p1, c_p2 = (
        _pick(av, "ra"),
        _pick(av, "dec"),
        _pick(av, "star_e1p"),
        _pick(av, "star_e2p"),
    )
    c_s1, c_s2, c_tp, c_ts = (
        _pick(av, "star_e1s"),
        _pick(av, "star_e2s"),
        _pick(av, "star_tp"),
        _pick(av, "star_ts"),
    )
    if not all((c_ra, c_dec, c_p1, c_p2)):
        raise KeyError(
            f"Star catalogue {path} missing RA/DEC/PSF ellipticity; found {sorted(av)}"
        )
    ra, dec, e1p, e2p = (np.asarray(cols[c], float) for c in (c_ra, c_dec, c_p1, c_p2))
    if c_s1 and c_s2:
        e1s, e2s = np.asarray(cols[c_s1], float), np.asarray(cols[c_s2], float)
    elif "de1" in av and "de2" in av:
        e1s, e2s = (
            e1p + np.asarray(cols["de1"], float),
            e2p + np.asarray(cols["de2"], float),
        )
    else:
        raise KeyError(f"Star catalogue {path} missing star ellipticity or de1/de2")
    tp, ts = (
        (np.asarray(cols[c_tp], float) if c_tp else np.ones(len(ra))),
        (np.asarray(cols[c_ts], float) if c_ts else np.ones(len(ra))),
    )
    keep = (
        np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(e1p)
        & np.isfinite(e2p)
        & np.isfinite(e1s)
        & np.isfinite(e2s)
        & np.isfinite(tp)
        & np.isfinite(ts)
        & (tp > 0)
        & (ts > 0)
    )
    for fc in ("HSM_FLAG_PSF", "HSM_FLAG_STAR"):
        if fc in av:
            keep &= np.asarray(cols[fc]) == 0
    n_flag = int(len(ra) - np.count_nonzero(keep))
    if region is not None:
        r0, r1, d0, d1 = region
        keep &= (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
    mc, ec = _pick(av, "star_mag"), _pick(av, "star_exp")
    return StarData(
        ra=np.ascontiguousarray(ra[keep]),
        dec=np.ascontiguousarray(dec[keep]),
        e1_psf=np.ascontiguousarray(e1p[keep]),
        e2_psf=np.ascontiguousarray(e2p[keep]),
        e1_star=np.ascontiguousarray(e1s[keep]),
        e2_star=np.ascontiguousarray(e2s[keep]),
        t_psf=np.ascontiguousarray(tp[keep]),
        t_star=np.ascontiguousarray(ts[keep]),
        mag=np.ascontiguousarray(np.asarray(cols[mc], float)[keep]) if mc else None,
        exposure=np.ascontiguousarray(cols[ec][keep]) if ec else None,
        w=np.ascontiguousarray(np.asarray(cols["w"], float)[keep])
        if "w" in av
        else None,
        source_path=str(p),
        n_raw=len(ra),
        n_flagged_dropped=n_flag,
    )


def load_positions(path: str | Path, region=None) -> tuple[np.ndarray, np.ndarray]:
    cols = _read_table_cols(Path(path), set(COL_MAP["ra"]) | set(COL_MAP["dec"]))
    av = set(cols)
    ra, dec = (
        np.asarray(cols[_pick(av, "ra")], float),
        np.asarray(cols[_pick(av, "dec")], float),
    )
    keep = np.isfinite(ra) & np.isfinite(dec)
    if region is not None:
        r0, r1, d0, d1 = region
        keep &= (ra >= r0) & (ra < r1) & (dec >= d0) & (dec < d1)
    return np.ascontiguousarray(ra[keep]), np.ascontiguousarray(dec[keep])
