"""Reusable shape- and calibration-validation primitives.

Provides the five shared building blocks used across Shapes diagnostics and
``spv-check``:

1. :func:`resolve_data_file`, :func:`load_selection_config`,
   :func:`selection_fingerprint` — checkout/package-data resolution and
   content-based cache keying (never git SHA).
2. :func:`iter_metacal_branches` — single-tile 5-image selected-row iterator.
3. :func:`contract_fixed_weight_sums` and :func:`cell_calibration_lookup` —
   fixed-weight contracted :class:`sp_validation.response.Sums` (supporting a
   second group axis) and shared ``(R_inv, c_cells, R_scalar)`` lookup.
4. :func:`rounded_size_snr`, :func:`accumulate_slice_branch`,
   :func:`measure_joint_slices`, :func:`measure_slices` — slice mean shear and
   joint response with sky-block jackknife errors.
5. :func:`measure_mcal_fft` — float64 2D-FFT ``m_cal(theta)`` with split-half
   shot-noise cancellation and sky-part errors (delegates directly to
   ``preferred_axis.sky_ring_sums`` when present).
"""

from __future__ import annotations

import hashlib
import importlib.resources
import math
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import h5py
import healpy as hp
import numpy as np
import yaml
from scipy import fft as sp_fft

from .. import preferred_axis, response, star_probability
from ..nz import inputs as nz_inputs
from ..sample import pipeline as sample_pipeline

SPV_ROOT = Path(response.__file__).resolve().parents[2]
DEFAULT_SELECTION_REL = "config/calibration/mask_per_image_detection.yaml"
DEFAULT_Z_EDGES = (0.10, 0.460, 0.590, 0.834, 1.20)
FWHM_SCALE = 2.0 * math.sqrt(math.log(2.0))

_UNIT_EDGES = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
_UNIT_TABLE = response.unit_table(_UNIT_EDGES)


def resolve_data_file(path_or_rel: str | Path) -> Path:
    """Resolve an absolute, checkout-relative, or installed package-data file."""
    p = Path(path_or_rel)
    for cand in (p, SPV_ROOT / p):
        if cand.is_file():
            return cand.resolve()
    res = importlib.resources.files("sp_validation").joinpath(str(p))
    if res.is_file():
        return Path(str(res))
    raise FileNotFoundError(
        f"Cannot locate {path_or_rel!r} directly, under {SPV_ROOT}, or in package data"
    )


def load_selection_config(
    selection_path: str | Path | None = None, *, star_light: str | Path | None = None
) -> dict[str, Any]:
    """Load the metacalibration selection YAML from path, checkout, or package data."""
    resolved = resolve_data_file(selection_path or DEFAULT_SELECTION_REL)
    sel = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if star_light is not None:
        sel.setdefault("maps", {})["MASK_STAR_LIGHT"] = str(star_light)
    sel["_resolved_path"] = str(resolved)
    return sel


def _hash_file(h: "hashlib._Hash", path: Path) -> None:
    if path.is_file():
        st = path.stat()
        h.update(path.name.encode())
        h.update(
            path.read_bytes()
            if st.st_size <= 25 * 1024 * 1024
            else f"{st.st_size}:{st.st_mtime:.3f}".encode()
        )


def selection_fingerprint(
    selection_path: str | Path | None = None,
    *,
    star_light: str | Path | None = None,
    r_limit: float | None = None,
) -> str:
    """Content hash of everything that decides selected tile rows (never git SHA)."""
    sel = load_selection_config(selection_path, star_light=star_light)
    h = hashlib.sha256(f"r_limit={r_limit!r}\n".encode())
    if resolved := sel.get("_resolved_path"):
        _hash_file(h, Path(resolved))
    mc = sel.get("metacal") or {}
    refs = [mc[k] for k in ("score_weight_table", "weight_table") if mc.get(k)]
    if mc.get("gal_star_prob_max") is not None or mc.get("star_prob_max") is not None:
        refs.append("config/calibration/star_trees.npz")
    refs.extend(
        str(v)
        for sec in ("circles", "ccds")
        for _, v in sorted((sel.get(sec) or {}).items())
    )
    for ref in refs:
        try:
            _hash_file(h, resolve_data_file(ref))
        except FileNotFoundError:
            h.update(f"missing:{ref}\n".encode())
    for name, val in sorted((sel.get("maps") or {}).items()):
        p = Path(str(val))
        p = p if p.is_absolute() else (SPV_ROOT / p)
        if p.is_file():
            st = p.stat()
            h.update(f"map:{name}:{p.name}:{st.st_size}:{st.st_mtime:.3f}\n".encode())
        else:
            h.update(f"map:{name}:{val}\n".encode())
    for mod in (response, sample_pipeline, star_probability, nz_inputs):
        _hash_file(h, Path(mod.__file__).resolve())
    return h.hexdigest()[:12]


def rounded_size_snr(
    size: np.ndarray, snr: np.ndarray, g1: np.ndarray, g2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """DES-style round size ``T_r / T_PSF`` and round ``S/N_r`` (Jarvis et al. 2016)."""
    g2_sq = np.minimum(g1 * g1 + g2 * g2, 0.999)
    e2_sq = 4.0 * g2_sq / (1.0 + g2_sq) ** 2
    size_r = size * (1.0 - g2_sq) / (1.0 + g2_sq)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr_r = (
            snr
            * (((size + 1.0) ** 2 - (size * size) * e2_sq) / (size_r + 1.0) ** 2)
            ** 0.25
        )
    return size_r, snr_r


def contract_fixed_weight_sums(
    count: np.ndarray,
    weight: np.ndarray,
    ns_e: np.ndarray,
    own_e: np.ndarray,
    *,
    step: float = 0.01,
    labels: np.ndarray | None = None,
    outer_slice: slice | int | None = None,
) -> response.Sums:
    """Build a 1-weight-cell :class:`sp_validation.response.Sums` for fixed weights.

    Supports ``(5, n_groups)`` or two-group-axis ``(5, n_outer, n_inner)`` inputs;
    when 3D, slices ``outer_slice`` and sums over the outer group axis.
    """
    cnt, wgt, nse, owe = (
        np.asarray(count, np.int64),
        np.asarray(weight, float),
        np.asarray(ns_e, float),
        np.asarray(own_e, float),
    )
    if cnt.ndim == 3:
        sl = slice(None) if outer_slice is None else outer_slice
        if isinstance(sl, int):
            cnt, wgt, nse, owe = cnt[:, sl], wgt[:, sl], nse[:, :, sl], owe[:, :, sl]
        else:
            cnt, wgt, nse, owe = (
                cnt[:, sl].sum(1),
                wgt[:, sl].sum(1),
                nse[:, :, sl].sum(2),
                owe[:, :, sl].sum(2),
            )
    n_grp = int(cnt.shape[-1])
    return response.Sums(
        arrays=dict(
            count=cnt[..., None],
            weight=wgt[..., None],
            ns_e=nse[..., None],
            own_e=owe[..., None],
            rg=np.full((2, 2, n_grp, 1), np.nan),
            train_count=np.zeros((n_grp, 1), np.int64),
            train=np.zeros((2, n_grp, 1)),
        ),
        edges=_UNIT_EDGES,
        labels=np.arange(n_grp) if labels is None else np.asarray(labels),
        step=float(step),
        sigma_e=None,
    )


def cell_calibration_lookup(
    rec: Mapping[str, Any] | None, n_cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R_inv [n_cells, 2, 2], c_cells [n_cells, 2], R_scalar [n_cells])``."""
    if rec is None:
        return (
            np.broadcast_to(np.eye(2), (n_cells, 2, 2)).copy(),
            np.zeros((n_cells, 2)),
            np.ones(n_cells),
        )
    cells = rec.get("cells")
    if isinstance(cells, Mapping) and "R" in cells:
        r_all, c_def = (
            np.asarray(cells["R"], float),
            np.asarray(cells.get("c_g", [0.0, 0.0]), float),
        )
        if (c_by := cells.get("c_g_by_band")) and (
            ge := cells.get("g_share_edges")
        ) is not None:
            grps = response.cell_band_group(
                np.arange(n_cells), cells["psf_size_edges"], ge
            )
            c_cells = np.array(
                [c_by.get(response.BAND_GROUPS[g], c_def) for g in grps], float
            )
        else:
            c_cells = np.broadcast_to(c_def, (n_cells, 2)).copy()
    else:
        r_all = np.broadcast_to(
            np.asarray(rec.get("R", np.eye(2)), float), (n_cells, 2, 2)
        ).copy()
        c_cells = np.broadcast_to(
            np.asarray(rec.get("c_g", [0.0, 0.0]), float), (n_cells, 2)
        ).copy()
    return np.linalg.inv(r_all), c_cells, 0.5 * (r_all[:, 0, 0] + r_all[:, 1, 1])


def iter_metacal_branches(
    source: str | Path | Mapping[str, np.ndarray],
    selection: Mapping[str, Any] | None = None,
    *,
    star_light: str | Path | None = None,
    star_light_map: Any = None,
    r_limit: float = 24.5,
    bin_edges: tuple[float, ...] = DEFAULT_Z_EDGES,
    survey_tiles: list[str] | None = None,
    extra_columns: tuple[str, ...] = (),
) -> Iterator[dict[str, Any]]:
    """Yield selected rows for each of the five metacalibration images in one pass."""
    sel = (
        dict(selection)
        if selection is not None
        else load_selection_config(star_light=star_light)
    )
    wt = response.Weighting.from_config(sel["metacal"])
    if wt.fixed is None:
        raise ValueError(
            f"iter_metacal_branches requires a fixed weight table, got {wt.scheme!r}"
        )
    psf_e = tuple(float(x) for x in sel["metacal"]["psf_size_edges"])
    g_e = tuple(float(x) for x in sel["metacal"].get("g_share_edges", ()))
    r_idx, psf_cols = (
        nz_inputs.BANDS.index("r"),
        ("NGMIX_G1_PSF_ORIG_NOSHEAR", "NGMIX_G2_PSF_ORIG_NOSHEAR"),
    )

    if isinstance(source, (str, Path)):
        h5_path = str(source)
        with h5py.File(h5_path, "r", driver="core", backing_store=False) as f:
            avail = set(f.keys())
            in_h5 = nz_inputs.of_each_image(avail)
            want = set(
                sample_pipeline.source_columns(sel, avail, need_branch_photometry=True)
            )
            if not in_h5:
                want.update(("OBJECT_ID", "NGMIX_SLOT"))
            want.update(c for c in (*psf_cols, *extra_columns) if c in avail)
            data = {c: f[c][()] for c in sorted(want) if c in avail}
        if not in_h5:
            beside = (
                Path(h5_path)
                .with_name(Path(h5_path).name.replace("final_cat", "aperture_phot"))
                .with_suffix(".parquet")
            )
            if beside.is_file():
                nz_inputs.ensure_photometry_of_each_image(data, h5_path)
    else:
        data, avail = dict(source), set(source.keys())

    if star_light_map is None and star_light and os.path.isfile(str(star_light)):
        import healsparse as hsp

        star_light_map = hsp.HealSparseMap.read(str(star_light))
    if star_light_map is not None and "MASK_STAR_LIGHT" not in data:
        rk, dk = ("RA", "DEC") if "DEC" in data else ("XWIN_WORLD", "YWIN_WORLD")
        data["MASK_STAR_LIGHT"] = star_light_map.get_values_pos(
            data[rk], data[dk], lonlat=True
        ).astype(bool)

    per_img = sample_pipeline.per_image_detection(avail) and "DEC" in avail
    if survey_tiles is None and not per_img:
        try:
            survey_tiles = sorted(
                resolve_data_file("config/calibration/survey_tiles.txt")
                .read_text()
                .split()
            )
        except FileNotFoundError:
            survey_tiles = None
    derived, kept = sample_pipeline.preselect(
        data, sel, None if per_img else survey_tiles
    )
    pick = np.flatnonzero(kept[-1])
    if not len(pick):
        return

    dp = {k: v[pick] for k, v in data.items()}
    ra, dec = (
        np.asarray(derived["RA"], float)[pick],
        np.asarray(derived["Dec"], float)[pick],
    )
    has_phot = nz_inputs.of_each_image(dp)
    branches = [wt.branch(dp, b) for b in response.BRANCHES]
    g1_ns, g2_ns = branches[0]["g1"], branches[0]["g2"]

    for ib, b_name in enumerate(response.BRANCHES):
        c = branches[ib]
        idx = np.flatnonzero(response.select(c, wt.cuts))
        if not len(idx):
            continue
        w_all = response.weights(wt.fixed, c)
        if has_phot:
            r_mag = nz_inputs.row_photometry(dp, branch=b_name)[0][:, r_idx]
            zbin = sample_pipeline.assign_fiveband_bins(dp, b_name, bin_edges)
        else:
            r_mag = (
                np.asarray(dp["MAG_AUTO"], float)
                if "MAG_AUTO" in dp
                else np.full(len(pick), np.nan)
            )
            zbin = np.full(len(pick), -1, np.int8)
        slot = np.where(
            np.isfinite(r_mag) & (r_mag < float(r_limit)), zbin.astype(np.int64) + 1, 5
        )
        cell = response.response_cell(
            c["psf_area"], psf_e, c["g_share"], g_e or None, c["z_fitted"]
        ).astype(np.int64)
        out: dict[str, Any] = dict(
            branch=b_name,
            branch_index=ib,
            index=idx,
            n_presel=len(pick),
            ra=ra[idx],
            dec=dec[idx],
            g1=c["g1"][idx],
            g2=c["g2"][idx],
            g1_ns=g1_ns[idx],
            g2_ns=g2_ns[idx],
            w=w_all[idx],
            cell=cell[idx],
            zbin=zbin[idx],
            slot=slot[idx],
            r_mag=r_mag[idx],
            snr=c["snr"][idx],
            size=c["size"][idx],
            psf_area=c["psf_area"][idx],
            e1_psf=dp[psf_cols[0]][idx] if psf_cols[0] in dp else None,
            e2_psf=dp[psf_cols[1]][idx] if psf_cols[1] in dp else None,
            g_share=c["g_share"][idx],
            z_fitted=c["z_fitted"][idx],
            **{col: dp[col][idx] for col in extra_columns if col in dp},
        )
        yield out


def accumulate_slice_branch(
    arr: np.ndarray,
    branch_index: int,
    bin_idx: np.ndarray,
    mask: np.ndarray,
    w: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
) -> None:
    """Accumulate 5-branch joint-response sums into ``arr`` of shape ``(n_bins, 12)``."""
    if not np.any(mask):
        return
    nb, im, wm = arr.shape[0], bin_idx[mask], w[mask]
    if branch_index == 0:
        arr[:, 0] += np.bincount(im, minlength=nb)
        arr[:, 1] += np.bincount(im, wm, minlength=nb)
        arr[:, 2] += np.bincount(im, wm * g1[mask], minlength=nb)
        arr[:, 3] += np.bincount(im, wm * g2[mask], minlength=nb)
    else:
        col, gm = (
            4 + 2 * (branch_index - 1),
            (g1[mask] if branch_index in (1, 2) else g2[mask]),
        )
        arr[:, col] += np.bincount(im, wm, minlength=nb)
        arr[:, col + 1] += np.bincount(im, wm * gm, minlength=nb)


def measure_joint_slices(
    arr12_by_unit: np.ndarray,
    block_ids: np.ndarray,
    labels: list[str],
    *,
    step: float = 0.01,
    min_count: int = 20,
) -> list[dict[str, Any]]:
    """Exact joint response ``R1, R2`` and calibrated mean shear ``c1, c2`` with sky-block errors."""
    arr, blk = np.asarray(arr12_by_unit, float), np.asarray(block_ids, np.int64)
    k = int(blk.max()) + 1 if len(blk) else 0
    acc = np.zeros((k, arr.shape[1], 12), float)
    if k:
        np.add.at(acc, blk, arr)
    tot = acc.sum(0)

    def _eval(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = (a[..., 5] / a[..., 4] - a[..., 7] / a[..., 6]) / (2.0 * step)
            r2 = (a[..., 9] / a[..., 8] - a[..., 11] / a[..., 10]) / (2.0 * step)
            return np.stack(
                [
                    r1,
                    r2,
                    1e3 * (a[..., 2] / a[..., 1]) / r1,
                    1e3 * (a[..., 3] / a[..., 1]) / r2,
                ],
                -1,
            )

    full = _eval(tot)
    if k >= 2:
        loo = _eval(tot[None] - acc)
        fin = np.isfinite(loo)
        cnt_f = np.sum(fin, 0)
        mean_f = np.divide(
            np.where(fin, loo, 0.0).sum(0),
            cnt_f,
            out=np.full_like(full, np.nan),
            where=cnt_f > 0,
        )
        err = np.sqrt(
            (k - 1.0) / k * np.sum(np.where(fin, (loo - mean_f) ** 2, 0.0), 0)
        )
        err = np.where(cnt_f >= 2, err, np.nan)
    else:
        err = np.full_like(full, np.nan)
    return [
        dict(label=lab, count=int(round(tot[i, 0])), valid=False)
        if int(round(tot[i, 0])) < min_count or not np.all(np.isfinite(full[i]))
        else dict(
            label=lab,
            count=int(round(tot[i, 0])),
            valid=True,
            R1=float(full[i, 0]),
            sigma_R1=float(err[i, 0]),
            R2=float(full[i, 1]),
            sigma_R2=float(err[i, 1]),
            c1_1e3=float(full[i, 2]),
            sigma_c1_1e3=float(err[i, 2]),
            c2_1e3=float(full[i, 3]),
            sigma_c2_1e3=float(err[i, 3]),
        )
        for i, lab in enumerate(labels)
    ]


def measure_slices(
    values: np.ndarray,
    edges: np.ndarray,
    labels: list[str],
    e1: np.ndarray,
    e2: np.ndarray,
    w: np.ndarray,
    blocks: np.ndarray,
    *,
    min_count: int = 20,
) -> list[dict[str, Any]]:
    """Weighted mean calibrated shear in property slices with sky-block jackknife errors."""
    ok, k, rows = np.isfinite(values), (int(blocks.max()) + 1 if len(blocks) else 0), []
    for i, (lo, hi, lab) in enumerate(zip(edges[:-1], edges[1:], labels)):
        m = ok & (values >= lo) & (values < hi if i < len(labels) - 1 else values <= hi)
        if (cnt := int(np.count_nonzero(m))) < min_count:
            rows.append(dict(label=lab, count=cnt, valid=False))
            continue
        wm, bm, sw, out = (
            w[m],
            blocks[m],
            float(np.sum(w[m])),
            dict(label=lab, count=cnt, valid=True),
        )
        for tag, comp in (("1", e1[m]), ("2", e2[m])):
            err = float("nan")
            if k >= 2:
                bw, bv = (
                    np.bincount(bm, wm, minlength=k),
                    np.bincount(bm, wm * comp, minlength=k),
                )
                act = bw > 0
                loo_w = sw - bw[act]
                if int(np.count_nonzero(ok_l := loo_w > 0)) >= 2:
                    est = (bv[act].sum() - bv[act][ok_l]) / loo_w[ok_l]
                    err = math.sqrt(
                        (len(est) - 1.0)
                        / len(est)
                        * float(np.sum((est - est.mean()) ** 2))
                    )
            out[f"c{tag}_1e3"], out[f"sigma_c{tag}_1e3"] = (
                1e3 * float(np.sum(wm * comp) / sw),
                1e3 * err,
            )
        rows.append(out)
    return rows


def _mcal_grid_squares_fallback(ra, dec, mcal, pixel, side, g_edges) -> np.ndarray:
    nb, reach, sq_vals = len(g_edges) - 1, g_edges[-1] / 60.0 * 1.02, []
    for ra0, half, lo, hi in preferred_axis.squares(ra, dec, side):
        near = np.arange(*np.searchsorted(dec, [lo - reach, hi + reach]))
        if not len(near):
            continue
        dra = (ra[near] - ra0 + 180.0) % 360.0 - 180.0
        keep = np.abs(dra) < half + reach / math.cos(
            math.radians(min(max(abs(lo), abs(hi)) + reach, 89.0))
        )
        near, dra = near[keep], dra[keep]
        d_n = dec[near]
        core = (d_n >= lo) & (d_n < hi) & (dra >= -half) & (dra < half)
        if not np.any(core):
            continue
        x, y = preferred_axis.tangent_plane(dra, d_n, 0.5 * (lo + hi))
        x0, y0 = (
            x[core].min() - g_edges[-1] - 2.0 * pixel,
            y[core].min() - g_edges[-1] - 2.0 * pixel,
        )
        n = sp_fft.next_fast_len(
            int(
                math.ceil(
                    (max(np.ptp(x[core]), np.ptp(y[core])) + 2.0 * g_edges[-1]) / pixel
                )
            )
            + 5
        )
        ix, iy = (
            np.floor((x - x0) / pixel).astype(np.int64),
            np.floor((y - y0) / pixel).astype(np.int64),
        )
        on = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        cell, c_on, mc = ix[on] * n + iy[on], core[on], mcal[near[on]]
        off = sp_fft.fftfreq(n, 1.0 / n) * pixel
        r_g = np.hypot(off[:, None], off).ravel()
        at = np.flatnonzero((r_g >= g_edges[0]) & (r_g < g_edges[-1]))
        ring, row = np.digitize(r_g[at], g_edges) - 1, np.empty((3, nb), float)
        for col in range(3):
            f0i = sp_fft.rfft2(
                np.bincount(cell[c_on], mc[c_on, 0, col], minlength=n * n).reshape(n, n)
            )
            f1a = sp_fft.rfft2(
                np.bincount(cell, mc[:, 1, col], minlength=n * n).reshape(n, n)
            )
            f1i = sp_fft.rfft2(
                np.bincount(cell[c_on], mc[c_on, 1, col], minlength=n * n).reshape(n, n)
            )
            f0a = sp_fft.rfft2(
                np.bincount(cell, mc[:, 0, col], minlength=n * n).reshape(n, n)
            )
            row[col] = np.bincount(
                ring,
                sp_fft.irfft2(np.conj(f0i) * f1a + np.conj(f1i) * f0a, (n, n)).ravel()[
                    at
                ],
                minlength=nb,
            )
        sq_vals.append(row)
    return np.array(sq_vals, float) if sq_vals else np.zeros((1, 3, nb), float)


def measure_mcal_fft(
    upix: np.ndarray,
    mcal: np.ndarray,
    nside: int = 4096,
    edges: np.ndarray | None = None,
    *,
    parts: int = 60,
) -> dict[str, Any]:
    """Float64 tangent-plane 2D-FFT ``m_cal(theta)`` with split-half shot-noise
    cancellation and sky-part jackknife errors (blind-safe)."""
    ra, dec = hp.pix2ang(nside, upix, nest=True, lonlat=True)
    order = np.argsort(dec, kind="stable")
    ra, dec, mcal = ra[order], dec[order], np.asarray(mcal, float)[order]
    edges = np.geomspace(1.0, 250.0, 13) if edges is None else np.asarray(edges, float)
    mid = len(edges) // 2
    grids = ((0.25, 1.5, edges[: mid + 1]), (1.0, 4.0, edges[mid:]))

    if (sky_fn := getattr(preferred_axis, "sky_ring_sums", None)) is not None:
        fields = [
            mcal[:, 0, 0],
            mcal[:, 1, 0],
            mcal[:, 0, 1],
            mcal[:, 1, 1],
            mcal[:, 0, 2],
            mcal[:, 1, 2],
        ]
        pairs = (
            ((0, 1, 1.0), (1, 0, 1.0)),
            ((2, 3, 1.0), (3, 2, 1.0)),
            ((4, 5, 1.0), (5, 4, 1.0)),
        )
        per_grid = sky_fn(
            ra, dec, fields, pairs, grids, dtype=np.float64, per_square=True
        )
    else:
        per_grid = [
            _mcal_grid_squares_fallback(ra, dec, mcal, px, sd, ge)
            for px, sd, ge in grids
        ]

    eff_p = min(int(parts), *(max(len(s), 1) for s in per_grid))
    tot = np.concatenate([s.sum(0) for s in per_grid], -1)
    tot_w = max(float(mcal[:, :, 0].sum()), 1e-30)
    r32, r1 = float(mcal[:, :, 1].sum()) / tot_w, float(mcal[:, :, 2].sum()) / tot_w

    def _to_m(a3):
        with np.errstate(divide="ignore", invalid="ignore"):
            ww = np.where(a3[..., 0, :] > 0, a3[..., 0, :], np.nan)
            return (a3[..., 1, :] / ww / (r32**2) - 1.0) / 2e-3, (
                a3[..., 2, :] / ww / (r1**2) - 1.0
            ) / 2e-3

    m32, m1 = _to_m(tot)
    if eff_p >= 2 and all(len(s) >= eff_p for s in per_grid):
        left = np.concatenate(
            [
                np.array(
                    [
                        s[(np.arange(len(s)) * eff_p // len(s)) != p].sum(0)
                        for p in range(eff_p)
                    ]
                )
                for s in per_grid
            ],
            -1,
        )
        lm32, lm1 = _to_m(left)
        s32 = np.sqrt(
            (eff_p - 1.0) / eff_p * np.sum((lm32 - np.nanmean(lm32, 0)) ** 2, 0)
        )
        s1 = np.sqrt((eff_p - 1.0) / eff_p * np.sum((lm1 - np.nanmean(lm1, 0)) ** 2, 0))
    else:
        s32, s1 = np.full_like(m32, np.nan), np.full_like(m1, np.nan)

    return dict(
        theta_arcmin=np.sqrt(edges[:-1] * edges[1:]).tolist(),
        m_32cell_1e3=m32.tolist(),
        sigma_m_32cell_1e3=s32.tolist(),
        m_1cell_1e3=m1.tolist(),
        sigma_m_1cell_1e3=s1.tolist(),
        max_abs_m32_1e3=float(np.nanmax(np.abs(m32)))
        if np.any(np.isfinite(m32))
        else float("nan"),
        parts=eff_p if eff_p >= 2 else 0,
    )
