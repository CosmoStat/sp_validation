"""Modular validation checks for ``spv-check``."""

from __future__ import annotations

import contextlib
import io as stdlib_io
import math
import resource
import time
from dataclasses import dataclass, field
from typing import Any

import healpy as hp
import numpy as np
from cs_util.cat import mask_area_deg2, occupied_area_deg2
from scipy import stats
from scipy.spatial import cKDTree

from .. import (
    b_modes,
    blinding,
    detection_checks,
    leakage_fit,
    measure_3x2pt,
    null_tests_3x2pt,
    preferred_axis,
    pseudo_cl,
    rho_tau,
    sacc_io,
    statistics,
    survey,
    theory,
)
from ..dashboard import correlations as dash_corr
from ..dashboard import position_shear
from ..scorecard import measure as scorecard_measure
from .config import ValidationConfig
from .io_loader import CatalogData, StarData, _canonical_tile
from .primitives import FWHM_SCALE, measure_mcal_fft, measure_slices, rounded_size_snr
from .shards import (
    GALB_EDGES,
    GSHARE_EDGES,
    MAG_EDGES,
    PSF_FWHM_EDGES,
    SIZE_EDGES,
    SLICE_LABELS,
    SNR_R_EDGES,
    abs_gal_b,
)

CL_BAND_EDGES = (
    8,
    50,
    100,
    200,
    300,
    450,
    650,
    1000,
    1250,
    1500,
    1750,
    2048,
    2374,
    2700,
    3072,
    3584,
    4096,
)
COSEBIS_CUTS = ((1.0, 250.0), (12.0, 83.0), (1.0, 12.0), (83.0, 250.0))
RHO_PAIRS = {
    (0, 0): "rho0",
    (1, 1): "rho1",
    (0, 1): "rho2",
    (2, 2): "rho3",
    (1, 2): "rho4",
    (0, 2): "rho5",
}


@dataclass
class TestResult:
    name: str
    status: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    runtime_s: float = 0.0
    peak_rss_mb: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            name=self.name,
            status=self.status,
            summary=self.summary,
            runtime_s=round(float(self.runtime_s), 3),
            peak_rss_mb=round(float(self.peak_rss_mb), 1),
            warnings=list(self.warnings),
            metrics=self.metrics,
        )


@dataclass
class SharedState:
    stars: StarData | None = None
    randoms: tuple[np.ndarray, np.ndarray] | None = None
    area_deg2: float | None = None
    sky_blocks: np.ndarray | None = None
    sky_block_kind: str = ""
    patch_centers: np.ndarray | None = None
    patch_npatch: int = 0
    gal_tc: Any = None
    gal_tc_patched: Any = None
    fiducial_xi_pm: Any = None
    sacc_parts: dict[str, Any] = field(default_factory=dict)


def peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def get_area_deg2(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> float:
    if shared.area_deg2 is None:
        mp = cfg.mask or cat.resolved_mask_path
        shared.area_deg2 = (
            float(mask_area_deg2(mp))
            if (
                mp
                and cfg.region is None
                and cfg.tiles_file is None
                and not cfg.filter_expr
            )
            else (
                float(cat.area_deg2)
                if cat.area_deg2 is not None
                else float(occupied_area_deg2(cat.ra, cat.dec, nside=4096))
            )
        )
    return shared.area_deg2


def get_sky_blocks(cat: CatalogData, shared: SharedState) -> tuple[np.ndarray, str]:
    if shared.sky_blocks is not None:
        return shared.sky_blocks, shared.sky_block_kind
    if cat.tile_id is not None:
        u, inv = np.unique(cat.tile_id, return_inverse=True)
        if len(u) >= 10:
            shared.sky_blocks, shared.sky_block_kind = (
                inv.astype(np.int64),
                f"tiles({len(u)})",
            )
            return shared.sky_blocks, shared.sky_block_kind
    for nside in (16, 32, 64):
        u, inv = np.unique(
            hp.ang2pix(nside, cat.ra, cat.dec, lonlat=True), return_inverse=True
        )
        if len(u) >= 8:
            shared.sky_blocks, shared.sky_block_kind = (
                inv.astype(np.int64),
                f"healpix_nside{nside}({len(u)})",
            )
            return shared.sky_blocks, shared.sky_block_kind
    k, blk = min(8, max(2, cat.n_gal // 20)), np.empty(cat.n_gal, np.int64)
    blk[np.argsort(cat.ra, kind="stable")] = (np.arange(cat.n_gal) * k) // max(
        cat.n_gal, 1
    )
    shared.sky_blocks, shared.sky_block_kind = blk, f"ra_strips({k})"
    return shared.sky_blocks, shared.sky_block_kind


def get_patch_centers(cat: CatalogData, cfg: ValidationConfig, shared: SharedState):
    import treecorr

    npatch = int(cfg.npatch)
    if npatch <= 1 or cat.n_gal < 2 * npatch:
        return None, 1
    if shared.patch_centers is None or shared.patch_npatch != npatch:
        pos = treecorr.Catalog(
            ra=cat.ra, dec=cat.dec, w=cat.w, ra_units="deg", dec_units="deg"
        )
        shared.patch_centers, shared.patch_npatch = (
            statistics.jackknife_patch_centers(pos, npatch, seed=20261213),
            npatch,
        )
    return shared.patch_centers, npatch


def get_gal_tc(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState, *, patched: bool
):
    import treecorr

    if (cached := (shared.gal_tc_patched if patched else shared.gal_tc)) is not None:
        return cached
    kw: dict[str, Any] = dict(
        ra=cat.ra,
        dec=cat.dec,
        w=cat.w,
        ra_units="deg",
        dec_units="deg",
        g1=cat.e1 - np.average(cat.e1, weights=cat.w),
        g2=cat.e2 - np.average(cat.e2, weights=cat.w),
    )
    if patched and (centers := get_patch_centers(cat, cfg, shared)[0]) is not None:
        kw["patch_centers"] = centers
    tc = treecorr.Catalog(**kw)
    if patched:
        shared.gal_tc_patched = tc
    else:
        shared.gal_tc = tc
    return tc


def get_fiducial_xi_pm(cat: CatalogData, shared: SharedState):
    if shared.fiducial_xi_pm is None:
        if cat.nz is not None:
            z, nz = cat.nz
        else:
            z = np.linspace(0.02, 2.5, 250)
            nz = (z**2) * np.exp(-((z / 0.40) ** 1.5))
            nz /= np.trapezoid(nz, z)
        shared.fiducial_xi_pm = rho_tau.fiducial_xi_pm(
            z, nz, cosmo=theory.normalize_params(None)
        )
    return shared.fiducial_xi_pm


def _jk_mean(
    values: np.ndarray, weights: np.ndarray, blocks: np.ndarray
) -> tuple[float, float]:
    w, v = np.asarray(weights, float), np.asarray(values, float)
    if float(np.sum(w)) <= 0:
        return float("nan"), float("nan")
    k = int(blocks.max()) + 1 if len(blocks) else 0
    bw, bv = (
        np.bincount(blocks, w, minlength=k),
        np.bincount(blocks, w * v, minlength=k),
    )
    act = bw > 0
    if int(np.count_nonzero(act)) < 2:
        return float(np.sum(w * v) / np.sum(w)), float("nan")
    tot, err = scorecard_measure.jackknife((bv[act], bw[act]))
    return float(tot), float(err)


def _jk_alpha(e1, e2, p1, p2, w, blocks) -> dict[str, float]:
    _, g = np.unique(blocks, return_inverse=True)
    sums = np.stack(
        [
            np.bincount(g, c)
            for c in (
                w,
                w * e1,
                w * e2,
                w * p1,
                w * p2,
                w * e1 * p1,
                w * e2 * p2,
                w * p1**2,
                w * p2**2,
            )
        ],
        1,
    )
    sums = sums[sums[:, 0] > 0]
    tot = sums.sum(0)

    def _eval(t):
        sw, se1, se2, sp1, sp2, sep1, sep2, spp1, spp2 = t.T
        n1, n2, d1, d2 = (
            sep1 - se1 * sp1 / sw,
            sep2 - se2 * sp2 / sw,
            spp1 - sp1**2 / sw,
            spp2 - sp2**2 / sw,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([(n1 + n2) / (d1 + d2), n1 / d1, n2 / d2], -1)

    cf = _eval(tot[None])[0]
    if len(sums) >= 2:
        loo = _eval(tot[None] - sums)
        loo = loo[np.all(np.isfinite(loo), 1)]
        err = (
            np.sqrt((len(loo) - 1.0) / len(loo) * np.sum((loo - loo.mean(0)) ** 2, 0))
            if len(loo) >= 2
            else np.full(3, np.nan)
        )
    else:
        err = np.full(3, np.nan)
    return dict(
        alpha=float(cf[0]),
        sigma_alpha=float(err[0]),
        alpha1=float(cf[1]),
        sigma_alpha1=float(err[1]),
        alpha2=float(cf[2]),
        sigma_alpha2=float(err[2]),
    )


def _safe_chi2_pte(
    vec: np.ndarray, cov: np.ndarray, npatch: int | None = None
) -> dict[str, Any]:
    v, c, dof = np.asarray(vec, float), np.asarray(cov, float), int(len(vec))
    if (
        dof == 0
        or not (np.all(np.isfinite(v)) and np.all(np.isfinite(c)))
        or (npatch is not None and npatch <= dof + 2)
    ):
        return dict(chi2=float("nan"), dof=dof, pte=float("nan"), hartlap=float("nan"))
    h = float(b_modes.hartlap_factor(npatch, dof))
    try:
        chi2_raw, _, _ = statistics.chi2_and_pte(v, c)
    except np.linalg.LinAlgError:
        chi2_raw = float(v @ (np.linalg.pinv(c) @ v))
    chi2_val = float(chi2_raw) * h
    return dict(
        chi2=chi2_val,
        dof=dof,
        pte=float(stats.chi2.sf(chi2_val, dof)) if chi2_val >= 0 else float("nan"),
        hartlap=h,
    )


def _grade_pte(ptes: list[float], label: str) -> tuple[str, float, list[str]]:
    if not (fin := [p for p in ptes if np.isfinite(p)]):
        return "warn", float("nan"), []
    mp = min(fin)
    return (
        ("fail", mp, [f"{label} min PTE = {mp:.4g} < 0.003"])
        if mp < 0.003
        else (
            ("warn", mp, [f"{label} min PTE = {mp:.4g} < 0.05"])
            if mp < 0.05
            else ("pass", mp, [])
        )
    )


def _group_outliers(
    groups: np.ndarray, e1: np.ndarray, e2: np.ndarray, w: np.ndarray, min_c: int
):
    uniq, inv = np.unique(groups, return_inverse=True)
    cnt, tw = np.bincount(inv), np.maximum(np.bincount(inv, w), 1e-30)
    ge1, ge2, ok = (
        np.bincount(inv, w * e1) / tw,
        np.bincount(inv, w * e2) / tw,
        cnt >= min_c,
    )
    if int(np.count_nonzero(ok)) < 5:
        z = np.zeros(len(uniq))
    else:
        m1, m2 = np.median(ge1[ok]), np.median(ge2[ok])
        z = np.hypot(
            (ge1 - m1) / max(1.4826 * np.median(np.abs(ge1[ok] - m1)), 1e-5),
            (ge2 - m2) / max(1.4826 * np.median(np.abs(ge2[ok] - m2)), 1e-5),
        )
    return uniq, inv, cnt, tw, ge1, ge2, ok, z


def check_catalog_summary(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0, warn = time.perf_counter(), []
    area_deg2 = get_area_deg2(cat, cfg, shared)
    eff = survey.effective_survey_stats(cat.e1, cat.e2, cat.w, area_deg2)
    blocks, block_kind = get_sky_blocks(cat, shared)
    c1, sc1 = _jk_mean(cat.e1, cat.w, blocks)
    c2, sc2 = _jk_mean(cat.e2, cat.w, blocks)
    z1, z2 = (
        (abs(c1) / sc1 if (np.isfinite(sc1) and sc1 > 0) else 0.0),
        (abs(c2) / sc2 if (np.isfinite(sc2) and sc2 > 0) else 0.0),
    )

    cal: dict[str, Any] = {}
    if isinstance(rec := cat.calibration_record, dict):
        for k in ("R", "R_g", "R_s", "R_total", "c_g", "c_e"):
            if rec.get(k) is not None:
                arr = np.asarray(rec[k], float)
                cal[k] = arr.tolist()
                if k == "R" and arr.shape == (2, 2):
                    cal.update(
                        R11=float(arr[0, 0]),
                        R22=float(arr[1, 1]),
                        R_mean=float(0.5 * (arr[0, 0] + arr[1, 1])),
                    )
        if isinstance(rec.get("cells"), dict):
            cal["n_response_cells"] = len(rec["cells"].get("R", []))
        cal.update(
            {
                k: rec[k]
                for k in ("n_tiles", "sample", "moments_3x2pt", "moments_released")
                if k in rec
            }
        )
        if isinstance(rec.get("samples"), dict):
            cal["samples"] = {
                sk: {k: sr[k] for k in ("R", "c_g", "count", "weight") if k in sr}
                for sk, sr in rec["samples"].items()
                if isinstance(sr, dict)
            }

    use_tomo = (
        cat.has_tomography()
        if cfg.tomography is None
        else (cfg.tomography and cat.has_tomography())
    )
    tomo = {}
    if use_tomo:
        tomo_mask = cat.bin_id >= 0
        tomo_area = float(
            occupied_area_deg2(cat.ra[tomo_mask], cat.dec[tomo_mask], nside=4096)
        )
        for b in cat.bin_values():
            m = cat.bin_id == b
            be = survey.effective_survey_stats(
                cat.e1[m], cat.e2[m], cat.w[m], tomo_area
            )
            bc1, bsc1 = _jk_mean(cat.e1[m], cat.w[m], blocks[m])
            bc2, bsc2 = _jk_mean(cat.e2[m], cat.w[m], blocks[m])
            tomo[f"bin{b + 1}"] = dict(
                n_gal=int(np.count_nonzero(m)),
                area_deg2=tomo_area,
                n_eff=float(be["n_eff"]),
                sigma_e=float(be["sigma_e"]),
                mean_e1=bc1,
                sigma_e1=bsc1,
                mean_e2=bc2,
                sigma_e2=bsc2,
            )

    outliers: dict[str, Any] = {}
    if cat.tile_id is not None:
        ut, inv, tc, tw, te1, te2, ok_t, zt = _group_outliers(
            cat.tile_id, cat.e1, cat.e2, cat.w, 50
        )
        tra, tdec = (
            np.bincount(inv, cat.w * cat.ra) / tw,
            np.bincount(inv, cat.w * cat.dec) / tw,
        )
        bad = np.flatnonzero(ok_t & (zt > 4.2))
        bad = bad[np.argsort(zt[bad])[::-1]]
        outliers["tiles"] = dict(
            n_tiles=len(ut),
            n_valid=int(np.count_nonzero(ok_t)),
            n_outliers_4p2sigma=len(bad),
            top_outliers=[
                dict(
                    tile=str(ut[i]),
                    ra=float(tra[i]),
                    dec=float(tdec[i]),
                    n_gal=int(tc[i]),
                    mean_e1_1e3=float(1e3 * te1[i]),
                    mean_e2_1e3=float(1e3 * te2[i]),
                    z_score=float(zt[i]),
                )
                for i in bad[:15]
            ],
        )
        if cat.tile_response_table is not None:
            rt = cat.tile_response_table
            r32 = np.asarray(rt["res32"], float)
            if np.any(ok_r := np.isfinite(r32) & (rt["count"] >= 50)):
                outliers["tile_response_scatter_pct"] = float(
                    100.0 * 1.4826 * np.median(np.abs(r32[ok_r] - np.median(r32[ok_r])))
                )
    _, _, _, _, _, _, ok256, z256 = _group_outliers(
        hp.ang2pix(256, cat.ra, cat.dec, lonlat=True), cat.e1, cat.e2, cat.w, 100
    )
    outliers["patches_14arcmin"] = dict(
        n_patches_valid=int(np.count_nonzero(ok256)),
        n_outliers_4p2sigma=int(np.count_nonzero(ok256 & (z256 > 4.2))),
    )

    if cat.joint_slices is not None:
        slices = cat.joint_slices
    else:
        sr_p = (
            rounded_size_snr(cat.size_ratio, cat.snr, cat.e1, cat.e2)
            if (cat.size_ratio is not None and cat.snr is not None)
            else (None, None)
        )
        specs = (
            ("abs_gal_b", abs_gal_b(cat.ra, cat.dec), GALB_EDGES),
            ("size_catalog", cat.size_ratio, SIZE_EDGES),
            ("size_round", sr_p[0], SIZE_EDGES),
            ("snr_round", sr_p[1], SNR_R_EDGES),
            (
                "psf_fwhm",
                FWHM_SCALE * np.sqrt(np.maximum(cat.t_psf, 0.0))
                if cat.t_psf is not None
                else None,
                PSF_FWHM_EDGES,
            ),
            ("mag_r", cat.mag_r, MAG_EDGES),
            ("g_share", cat.g_share, GSHARE_EDGES),
        )
        slices = {
            k: measure_slices(arr, ed, SLICE_LABELS[k], cat.e1, cat.e2, cat.w, blocks)
            for k, arr, ed in specs
            if arr is not None
        }

    wtb: dict[str, Any] = {}
    if cat.size_ratio is not None:
        sz = (
            rounded_size_snr(cat.size_ratio, cat.snr, cat.e1, cat.e2)[0]
            if cat.snr is not None
            else cat.size_ratio
        )
        if np.count_nonzero(ok_b := np.isfinite(sz) & (sz > 0.2) & (sz < 9.0)) >= 100:
            xi = 1.0 / sz[ok_b]
            br = _jk_alpha(
                cat.e1[ok_b], cat.e2[ok_b], xi, xi, cat.w[ok_b], blocks[ok_b]
            )
            wtb = dict(
                size_definition="round" if cat.snr is not None else "catalog",
                B_g1_1e4=1e4 * br["alpha1"],
                sigma_B_g1_1e4=1e4 * br["sigma_alpha1"],
                B_g2_1e4=1e4 * br["alpha2"],
                sigma_B_g2_1e4=1e4 * br["sigma_alpha2"],
            )

    if cat.n_nonfinite_dropped > 0:
        warn.append(
            f"Dropped {cat.n_nonfinite_dropped:,} rows with non-finite values or w<=0."
        )
    status = "pass"
    if cat.n_gal == 0 or not (
        np.isfinite(eff["n_eff"]) and np.isfinite(eff["sigma_e"])
    ):
        status = "fail"
    elif (abs(c1) > 5e-4 and z1 > 3.0) or (abs(c2) > 5e-4 and z2 > 3.0):
        status, warn = (
            "fail",
            warn
            + [
                f"Mean shear >5e-4 at >3sigma: <e1>={c1:+.2e} ({z1:.1f}s), <e2>={c2:+.2e} ({z2:.1f}s)."
            ],
        )
    elif abs(c1) > 5e-4 or abs(c2) > 5e-4:
        status, warn = (
            "warn",
            warn
            + [f"Mean shear >5e-4 (within 3sigma): <e1>={c1:+.2e}, <e2>={c2:+.2e}."],
        )
    if "R11" in cal and "R22" in cal and abs(cal["R11"] - cal["R22"]) > 0.01:
        status, warn = (
            ("warn" if status == "pass" else status),
            warn + [f"|R11 - R22| = {abs(cal['R11'] - cal['R22']):.4f} > 0.01"],
        )

    metrics = dict(
        n_gal=cat.n_gal,
        n_raw=cat.n_raw,
        n_nonfinite_dropped=cat.n_nonfinite_dropped,
        area_deg2=area_deg2,
        n_eff=float(eff["n_eff"]),
        sigma_e=float(eff["sigma_e"]),
        sum_w=float(eff["sum_w"]),
        sum_w2=float(eff["sum_w2"]),
        mean_e1=c1,
        sigma_e1=sc1,
        z_e1=z1,
        mean_e2=c2,
        sigma_e2=sc2,
        z_e2=z2,
        jackknife_blocks=block_kind,
        calibration=cal,
        tomography=tomo,
        outliers=outliers,
        slices=slices,
        within_tile_B=wtb,
    )
    if cat.gaia_star is not None:
        metrics["gaia_star_weight_pct"] = float(
            100.0 * np.sum(cat.w[cat.gaia_star]) / max(float(np.sum(cat.w)), 1e-30)
        )
    if cat.shard_cache_stats is not None:
        metrics["shard_cache"] = cat.shard_cache_stats
    return TestResult(
        "catalog_summary",
        status,
        f"N={cat.n_gal:,}  area={area_deg2:.1f} deg2  n_eff={eff['n_eff']:.2f}/arcmin2  sigma_e={eff['sigma_e']:.4f}  <e1>={1e4 * c1:+.2f}+/-{1e4 * sc1:.2f}  <e2>={1e4 * c2:+.2f}+/-{1e4 * sc2:.2f} [1e-4]",
        metrics,
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def check_psf_object(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0 = time.perf_counter()
    if cat.e1_psf is None or cat.e2_psf is None:
        return TestResult(
            "psf_object",
            "skip",
            "Skipped (no e1_PSF/e2_PSF columns)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    ok = (
        np.isfinite(cat.e1_psf)
        & np.isfinite(cat.e2_psf)
        & (cat.e1_psf > -9.0)
        & (cat.e2_psf > -9.0)
    )
    if np.count_nonzero(ok) < 20:
        return TestResult(
            "psf_object",
            "skip",
            "Skipped (<20 finite PSF rows)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    blocks, block_kind = get_sky_blocks(cat, shared)
    one_pt = _jk_alpha(
        cat.e1[ok], cat.e2[ok], cat.e1_psf[ok], cat.e2_psf[ok], cat.w[ok], blocks[ok]
    )
    spin2: dict[str, Any] = {}
    try:
        from shear_psf_leakage import leakage as spl_leakage

        pars = spl_leakage.corr_2d(
            [cat.e1_psf[ok], cat.e2_psf[ok]],
            [cat.e1[ok], cat.e2[ok]],
            weights=cat.w[ok],
            order="lin",
            mix=True,
            verbose=False,
        )
        for pn in ("a11", "a22", "a12", "a21", "c1", "c2"):
            if pn in pars:
                spin2[pn], spin2[f"sigma_{pn}"] = (
                    float(pars[pn].value),
                    float(pars[pn].stderr or np.nan),
                )
    except Exception as exc:
        spin2["error"] = str(exc)

    bands: dict[str, Any] = {"r": one_pt}
    for b, p1, p2 in (
        ("g", cat.e1_psf_g, cat.e2_psf_g),
        ("z", cat.e1_psf_z, cat.e2_psf_z),
    ):
        if p1 is None or p2 is None:
            continue
        ok_b = (
            np.isfinite(p1)
            & np.isfinite(p2)
            & (p1 > -9.0)
            & (p2 > -9.0)
            & (cat.g_share >= 1e-6 if (b == "g" and cat.g_share is not None) else True)
            & (cat.z_fitted if (b == "z" and cat.z_fitted is not None) else True)
        )
        if np.count_nonzero(ok_b) >= 50:
            bands[b] = _jk_alpha(
                cat.e1[ok_b],
                cat.e2[ok_b],
                p1[ok_b],
                p2[ok_b],
                cat.w[ok_b],
                blocks[ok_b],
            )
    by_size = (
        scorecard_measure.alpha_by_size(
            np.array([cat.e1[ok], cat.e2[ok]]),
            np.array([cat.e1_psf[ok], cat.e2_psf[ok]]),
            cat.w[ok],
            blocks[ok],
            cat.size_ratio[ok],
        )
        if (cat.size_ratio is not None and int(np.unique(blocks[ok]).size) >= 2)
        else {}
    )
    use_tomo = (
        cat.has_tomography()
        if cfg.tomography is None
        else (cfg.tomography and cat.has_tomography())
    )
    by_bin = {
        f"bin{b + 1}": _jk_alpha(
            cat.e1[m], cat.e2[m], cat.e1_psf[m], cat.e2_psf[m], cat.w[m], blocks[m]
        )
        for b in (cat.bin_values() if use_tomo else ())
        if np.count_nonzero(m := ok & (cat.bin_id == b)) >= 50
    }
    a, sa = one_pt["alpha"], one_pt["sigma_alpha"]
    z_a = abs(a) / sa if (np.isfinite(sa) and sa > 0) else 0.0
    status, warn = (
        ("warn", [])
        if not np.isfinite(a)
        else (
            ("fail", [f"|alpha|={abs(a):.4f} > 0.015 ({z_a:.1f}sigma)"])
            if (abs(a) > 0.015 and z_a > 3.0)
            else (
                ("warn", [f"|alpha|={abs(a):.4f} > 0.015"])
                if abs(a) > 0.015
                else ("pass", [])
            )
        )
    )
    return TestResult(
        "psf_object",
        status,
        f"alpha={a:+.4f}+/-{sa:.4f} (a1={one_pt['alpha1']:+.4f}, a2={one_pt['alpha2']:+.4f})",
        dict(
            n_used=int(np.count_nonzero(ok)),
            jackknife_blocks=block_kind,
            one_point=one_pt,
            spin2_linear=spin2,
            bands=bands,
            by_size=by_size,
            by_bin=by_bin,
        ),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def check_preferred_axis(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0 = time.perf_counter()
    order = np.argsort(cat.dec, kind="stable")
    ra_s, dec_s, grids = cat.ra[order], cat.dec[order], preferred_axis.GRIDS
    min_sq = min(len(preferred_axis.squares(ra_s, dec_s, g[1])) for g in grids)
    if min_sq < 2:
        grids = ((5 / 60, 0.5, (1, 2, 3, 5, 8, 12, 20)), (0.5, 1.0, (20, 35, 60)))
        min_sq = min(len(preferred_axis.squares(ra_s, dec_s, g[1])) for g in grids)
    if min_sq < 2:
        return TestResult(
            "preferred_axis",
            "skip",
            "Skipped (<2 spatial squares)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    parts, use_tomo = (
        min(preferred_axis.PARTS, min_sq),
        (
            cat.has_tomography()
            if cfg.tomography is None
            else (cfg.tomography and cat.has_tomography())
        ),
    )
    res = preferred_axis.measure(
        dict(
            ra=cat.ra,
            dec=cat.dec,
            w=cat.w,
            e1=cat.e1,
            e2=cat.e2,
            bin=cat.bin_id if use_tomo else np.full(cat.n_gal, -1, np.int8),
        ),
        by_bin=use_tomo,
        grids=grids,
        parts=parts,
        workers=max(1, min(int(cfg.threads), min_sq)),
    )
    edges, ap = np.asarray(res["edges"], float), res["pairs"][0]
    w_a, d_a, x_a, cd, cx = (
        np.asarray(ap[k], float)
        for k in ("weight", "D", "X", "covariance_D", "covariance_X")
    )
    bands = {}
    for bn, lo, hi in (
        ("8_20", 8.0, 20.0),
        ("12_20", 12.0, 20.0),
        ("20_60", 20.0, 60.0),
        ("60_250", 60.0, 250.0),
    ):
        sel = (
            (edges[:-1] >= lo - 1e-6)
            & (edges[1:] <= hi + 1e-6)
            & np.isfinite(d_a)
            & (w_a > 0)
        )
        if np.any(sel) and float(w_a[sel].sum()) > 0:
            a = w_a[sel] / float(w_a[sel].sum())
            bands[bn] = dict(
                D_1e6=float(1e6 * (a @ d_a[sel])),
                sigma_D_1e6=float(
                    1e6 * math.sqrt(max(float(a @ cd[np.ix_(sel, sel)] @ a), 0.0))
                ),
                X_1e6=float(1e6 * (a @ x_a[sel])),
                sigma_X_1e6=float(
                    1e6 * math.sqrt(max(float(a @ cx[np.ix_(sel, sel)] @ a), 0.0))
                ),
            )
    ok = (w_a > 0) & np.isfinite(d_a) & np.isfinite(x_a)
    np_h = parts if parts > int(ok.sum()) + 2 else None
    sd, sx = (
        _safe_chi2_pte(d_a[ok], cd[np.ix_(ok, ok)], np_h),
        _safe_chi2_pte(x_a[ok], cx[np.ix_(ok, ok)], np_h),
    )
    status, _, warn = _grade_pte([sd["pte"], sx["pte"]], "Preferred-axis")
    b8 = bands.get("8_20")
    b_txt = f"8-20' D={b8['D_1e6']:+.2f}+/-{b8['sigma_D_1e6']:.2f}e-6  " if b8 else ""
    return TestResult(
        "preferred_axis",
        status,
        f"{b_txt}PTE(D)={sd['pte']:.3f}  PTE(X)={sx['pte']:.3f}  (parts={parts})",
        dict(
            edges=res["edges"],
            parts=parts,
            n_bin_pairs=len(res["pairs"]) - 1,
            pairs=res["pairs"][1:],
            all=dict(
                D=ap["D"],
                X=ap["X"],
                weight=ap["weight"],
                bands=bands,
                sigma_D=np.sqrt(np.maximum(np.diag(cd), 0.0)).tolist(),
                sigma_X=np.sqrt(np.maximum(np.diag(cx), 0.0)).tolist(),
                chi2_D=sd["chi2"],
                dof_D=sd["dof"],
                pte_D=sd["pte"],
                chi2_X=sx["chi2"],
                dof_X=sx["dof"],
                pte_X=sx["pte"],
            ),
        ),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def check_systematic_splits(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0 = time.perf_counter()
    blocks, block_kind = get_sky_blocks(cat, shared)
    bins_arr = (
        np.where(cat.bin_id >= 0, cat.bin_id + 1, 0).astype(np.int8)
        if (cat.has_tomography() and cfg.tomography is not False)
        else np.zeros(cat.n_gal, np.int8)
    )
    props = [("abs_gal_b", abs_gal_b(cat.ra, cat.dec))] + [
        (n, a)
        for n, a in (
            ("snr", cat.snr),
            ("size_ratio", cat.size_ratio),
            ("t_psf", cat.t_psf),
            ("mag_r", cat.mag_r),
            ("g_share", cat.g_share),
            ("n_epoch", cat.n_epoch),
        )
        if a is not None
        and np.count_nonzero(np.isfinite(a)) >= 100
        and np.nanmax(a) > np.nanmin(a)
    ]
    if cat.z_fitted is not None and np.any(cat.z_fitted) and not np.all(cat.z_fitted):
        props.append(("z_fitted", cat.z_fitted.astype(float)))
    splits, max_z, max_name, k = {}, 0.0, "", int(blocks.max()) + 1
    for pname, arr in props:
        half, factor = null_tests_3x2pt.halves(arr, cat.w, bins_arr, cell=cat.cell)
        we = cat.w * factor
        lo, hi = (half == 0) & (we > 0), (half == 1) & (we > 0)
        if np.count_nonzero(lo) < 50 or np.count_nonzero(hi) < 50:
            continue
        vals, errs = [], []
        for ea in (cat.e1, cat.e2):
            wl, el = (
                np.bincount(blocks[lo], we[lo], minlength=k),
                np.bincount(blocks[lo], we[lo] * ea[lo], minlength=k),
            )
            wh, eh = (
                np.bincount(blocks[hi], we[hi], minlength=k),
                np.bincount(blocks[hi], we[hi] * ea[hi], minlength=k),
            )
            twl, tel, twh, teh = (
                float(wl.sum()),
                float(el.sum()),
                float(wh.sum()),
                float(eh.sum()),
            )
            act = (wl > 0) | (wh > 0)
            lwl, lwh = twl - wl[act], twh - wh[act]
            ok_j = (lwl > 0) & (lwh > 0)
            if int(np.count_nonzero(ok_j)) >= 2:
                est = (teh - eh[act][ok_j]) / lwh[ok_j] - (tel - el[act][ok_j]) / lwl[
                    ok_j
                ]
                err = math.sqrt(
                    (len(est) - 1.0) / len(est) * float(np.sum((est - est.mean()) ** 2))
                )
            else:
                err = float("nan")
            vals.append(teh / twh - tel / twl)
            errs.append(err)
        zh = max(
            abs(v) / s if (np.isfinite(s) and s > 0) else 0.0
            for v, s in zip(vals, errs)
        )
        if zh > max_z:
            max_z, max_name = zh, pname
        splits[pname] = dict(
            n_low=int(np.count_nonzero(lo)),
            n_high=int(np.count_nonzero(hi)),
            color_matched=cat.cell is not None,
            dc1_1e3=1e3 * vals[0],
            sigma_dc1_1e3=1e3 * errs[0],
            dc2_1e3=1e3 * vals[1],
            sigma_dc2_1e3=1e3 * errs[1],
            max_sigma=zh,
        )

    mcal = (
        measure_mcal_fft(
            cat.raw_mcal_pixels["upix"],
            cat.raw_mcal_pixels["mcal"],
            nside=int(cat.raw_mcal_pixels["nside"]),
        )
        if (cat.raw_mcal_pixels is not None and not cfg.no_mcal_2pt)
        else None
    )
    warn, status = [], "pass"
    if max_z > 5.0:
        status, warn = "warn", [f"Largest split shift: {max_name} ({max_z:.1f}sigma)"]
    if mcal and np.isfinite(mcal["max_abs_m32_1e3"]) and mcal["max_abs_m32_1e3"] > 1.0:
        status, warn = (
            "warn",
            warn + [f"2pt 32-cell max|m_cal|={mcal['max_abs_m32_1e3']:.2f}e-3"],
        )
    summary = (
        f"{len(splits)} property splits (max |dc|/sigma={max_z:.1f} on {max_name or 'none'})"
        + (
            f"; FFT max|m_cal_32|={mcal['max_abs_m32_1e3']:.2f}e-3"
            if (mcal and np.isfinite(mcal["max_abs_m32_1e3"]))
            else ""
        )
    )
    return TestResult(
        "systematic_splits",
        status,
        summary,
        dict(jackknife_blocks=block_kind, splits=splits, mcal_2pt=mcal),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def _psd_floor(mat: np.ndarray) -> np.ndarray:
    ev, u = np.linalg.eigh(mat)
    return (
        mat
        if ev.min() > 0
        else (
            u
            * np.maximum(ev, max(abs(float(ev.min())), float(ev.max()) * 1e-12, 1e-30))
        )
        @ u.T
    )


def _psf_scale_jk(cat, cfg, shared, ra_s, dec_s, ws, fields, tc_cfg):
    import treecorr

    centers, _ = get_patch_centers(cat, cfg, shared)
    tc_jk = {
        k: v for k, v in tc_cfg.items() if k not in ("ra_units", "dec_units")
    } | dict(
        var_method="jackknife" if centers is not None else "shot",
        **({"cross_patch_weight": "match"} if centers is not None else {}),
    )
    pk = {"patch_centers": centers} if centers is not None else {}
    gal_c = get_gal_tc(cat, cfg, shared, patched=centers is not None)
    gal_u = treecorr.Catalog(
        ra=cat.ra,
        dec=cat.dec,
        w=cat.w,
        g1=np.ones_like(cat.w),
        g2=np.zeros_like(cat.w),
        ra_units="deg",
        dec_units="deg",
        **pk,
    )
    ps = dict(ra=ra_s, dec=dec_s, ra_units="deg", dec_units="deg", **pk)
    raw_c = [treecorr.Catalog(**ps, g1=a, g2=b) for a, b in fields]
    w_c = [treecorr.Catalog(**ps, w=ws, g1=a, g2=b) for a, b in fields]
    cen_c = [
        treecorr.Catalog(
            **ps,
            w=ws,
            g1=a - np.average(a, weights=ws),
            g2=b - np.average(b, weights=ws),
        )
        for a, b in fields
    ]

    def _gg(c1, c2=None):
        g = treecorr.GGCorrelation(tc_jk)
        g.process(c1) if c2 is None else g.process(c1, c2)
        return g

    tau_c, c_c = [_gg(gal_c, rc) for rc in raw_c], [_gg(gal_u, rc) for rc in raw_c]
    theta, tau_v = tau_c[0].meanr.copy(), np.concatenate([g.xip for g in tau_c])
    v0 = (
        treecorr.estimate_multi_cov(
            tau_c, "jackknife", func=lambda gs: np.concatenate([g.xip for g in gs])
        )
        if centers is not None
        else np.diag(np.concatenate([g.varxip for g in tau_c]))
    )
    design = np.column_stack(
        [
            *[
                np.concatenate([_gg(w_c[i], raw_c[j]).xip for j in range(3)])
                for i in range(3)
            ],
            np.concatenate([g.xip for g in c_c]),
            np.concatenate([-g.xip_im for g in c_c]),
        ]
    )
    m_cen = np.zeros((3, 3, len(theta)))
    for i in range(3):
        for j in range(i, 3):
            m_cen[i, j] = m_cen[j, i] = _gg(cen_c[i], None if i == j else cen_c[j]).xip
    return _psd_floor(v0), tau_v, design, theta, m_cen


def check_psf_scale(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    from shear_psf_leakage.rho_tau_cov import star_sky_weights

    t0, stars = time.perf_counter(), shared.stars
    if stars is None or stars.n_stars < 20:
        return TestResult(
            "psf_scale",
            "skip",
            "Skipped (no --stars / PSF catalogue supplied)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    warn: list[str] = []
    ws_all = star_sky_weights(
        cat.ra, cat.dec, cat.w, stars.ra, stars.dec, nside=128, units="deg"
    )
    keep = np.isfinite(ws_all) & (ws_all > 0)
    if np.count_nonzero(keep) < 20:
        ws_all, keep = np.ones(stars.n_stars), np.ones(stars.n_stars, bool)
        warn.append(
            "Stars did not overlap galaxy nside=128 pixels; using uniform star weights."
        )

    ra_s, dec_s, ws = stars.ra[keep], stars.dec[keep], ws_all[keep]
    p1, p2, s1, s2, tp, ts = (
        stars.e1_psf[keep],
        stars.e2_psf[keep],
        stars.e1_star[keep],
        stars.e2_star[keep],
        stars.t_psf[keep],
        stars.t_star[keep],
    )
    de1, de2, frac_dt, q1, q2 = (
        s1 - p1,
        s2 - p2,
        (ts - tp) / tp,
        s1 * (1.0 - tp / ts),
        s2 * (1.0 - tp / ts),
    )
    _, s_blk = np.unique(
        stars.exposure[keep]
        if stars.exposure is not None
        else hp.ang2pix(16, ra_s, dec_s, lonlat=True),
        return_inverse=True,
    )
    mean_dt, sig_dt = _jk_mean(frac_dt, ws, s_blk)
    mean_de1, sig_de1 = _jk_mean(de1, ws, s_blk)
    mean_de2, sig_de2 = _jk_mean(de2, ws, s_blk)
    rms_de = math.sqrt(0.5 * float(np.average(de1**2 + de2**2, weights=ws)))
    s_de_p, s_q_p = (
        _jk_alpha(de1, de2, p1, p2, ws, s_blk),
        _jk_alpha(q1, q2, p1, p2, ws, s_blk),
    )

    xi_pm = get_fiducial_xi_pm(cat, shared)
    use_th = cfg.psf_cov == "th" or (
        cfg.psf_cov == "auto" and cat.n_gal <= 15_000_000 and len(ra_s) <= 1_500_000
    )
    tc_cfg = dict(
        min_sep=float(cfg.theta_min),
        max_sep=float(cfg.theta_max),
        nbins=int(cfg.nbins),
        sep_units="arcmin",
        ra_units="deg",
        dec_units="deg",
        min_top=6,
        num_threads=int(cfg.threads),
        bin_slop=min(1.0, 0.01 / (math.log(cfg.theta_max / cfg.theta_min) / cfg.nbins)),
    )
    if use_th:
        cov_kind = "theory_CovTauTh"
        inp = leakage_fit.measure_sample_inputs(
            dict(RA=cat.ra, Dec=cat.dec, w=cat.w, e1=cat.e1, e2=cat.e2),
            dict(
                RA=ra_s,
                DEC=dec_s,
                HSM_G1_PSF=p1,
                HSM_G2_PSF=p2,
                HSM_G1_STAR=s1,
                HSM_G2_STAR=s2,
                HSM_T_PSF=tp,
                HSM_T_STAR=ts,
            ),
            tc_cfg,
            params=scorecard_measure.STAR_LEAKAGE_PARAMS,
            xi_plus=xi_pm[0],
            xi_minus=xi_pm[1],
            match_rho_sky=True,
            nside=128,
        )
        v0, tau_v, design, theta, m_cen = (
            _psd_floor(inp["v0"]),
            inp["tau"],
            inp["design"],
            inp["theta"],
            inp["m_cen"],
        )
    else:
        cov_kind = "jackknife"
        v0, tau_v, design, theta, m_cen = _psf_scale_jk(
            cat, cfg, shared, ra_s, dec_s, ws, ((p1, p2), (de1, de2), (q1, q2)), tc_cfg
        )

    fit_r = leakage_fit.fit(tau_v, design, v0, None, method="gls")
    sig_tau = np.sqrt(np.maximum(np.diag(v0), 0.0))
    xs, xs_sig, xs_bias = leakage_fit.xi_sys_plus(fit_r["theta"], fit_r["cov"], m_cen)
    xip_th = np.interp(theta, *xi_pm[0])
    xi_rat, xi_rat_s = (
        xs / np.where(np.abs(xip_th) > 1e-30, xip_th, np.nan),
        xs_sig / np.where(np.abs(xip_th) > 1e-30, np.abs(xip_th), np.nan),
    )
    nb, m_1_5, m_83 = (
        len(theta),
        (theta >= 1.0) & (theta <= 5.0),
        (theta >= 83.0) & (theta <= 250.0),
    )
    rho1_1_5 = float(np.mean(m_cen[1, 1, m_1_5])) if np.any(m_1_5) else float("nan")
    xisys_pct = (
        float(100.0 * np.nanmedian(xi_rat[m_83])) if np.any(m_83) else float("nan")
    )
    xisys_sig_pct = (
        float(100.0 * np.nanmedian(xi_rat_s[m_83])) if np.any(m_83) else float("nan")
    )
    fit_p = {
        **{
            n: float(v)
            for n, v in zip(leakage_fit.PARAM_NAMES, fit_r["theta"], strict=True)
        },
        **{
            f"sigma_{n}": float(s)
            for n, s in zip(leakage_fit.PARAM_NAMES, fit_r["sigma"], strict=True)
        },
        "chi2": float(fit_r["chi2"]),
        "dof": int(fit_r["dof"]),
        "pte": float(fit_r["pte"]),
        "cov_method": cov_kind,
    }

    status = "pass"
    if np.isfinite(mean_dt) and abs(100.0 * mean_dt) > 0.25:
        status, warn = "warn", warn + [f"PSF <dT/T>={100.0 * mean_dt:+.3f}% > 0.25%"]
    if np.isfinite(rho1_1_5) and abs(rho1_1_5) > 3e-6:
        status, warn = "warn", warn + [f"rho1(1-5')={rho1_1_5:.2e} > 3e-6"]
    if np.isfinite(xisys_pct) and abs(xisys_pct) > 10.0:
        status, warn = "fail", warn + [f"xi_sys/xi+(83-250')={xisys_pct:.2f}% > 10%"]
    return TestResult(
        "psf_scale",
        status,
        f"N_star={len(ra_s):,}  <dT/T>={100.0 * mean_dt:+.3f}%  alpha={fit_p['alpha']:+.4f}+/-{fit_p['sigma_alpha']:.4f}  beta={fit_p['beta']:+.2f}+/-{fit_p['sigma_beta']:.2f}  rho1(1-5')={rho1_1_5:.2e}  xi_sys/xi+(83-250')={xisys_pct:.2f}%",
        dict(
            n_stars_used=int(len(ra_s)),
            n_stars_raw=stars.n_stars,
            n_stars_flagged=stars.n_flagged_dropped,
            star_residuals=dict(
                mean_dT_over_T_pct=100.0 * mean_dt,
                sigma_dT_over_T_pct=100.0 * sig_dt,
                mean_de1=mean_de1,
                sigma_de1=sig_de1,
                mean_de2=mean_de2,
                sigma_de2=sig_de2,
                rms_de=rms_de,
                s_de_p=s_de_p["alpha"],
                sigma_s_de_p=s_de_p["sigma_alpha"],
                s_q_p=s_q_p["alpha"],
                sigma_s_q_p=s_q_p["sigma_alpha"],
            ),
            theta=theta.tolist(),
            rho={n: m_cen[i, j].tolist() for (i, j), n in RHO_PAIRS.items()},
            tau={
                n: dict(
                    xip=tau_v[i * nb : (i + 1) * nb].tolist(),
                    sigma=sig_tau[i * nb : (i + 1) * nb].tolist(),
                )
                for i, n in enumerate(("tau0", "tau2", "tau5"))
            },
            fit=fit_p,
            xi_sys_plus=xs.tolist(),
            sigma_xi_sys_plus=xs_sig.tolist(),
            xi_sys_noise_bias=xs_bias.tolist(),
            xi_sys_over_xi_plus=xi_rat.tolist(),
            sigma_xi_sys_over_xi_plus=xi_rat_s.tolist(),
            rho1_1_5=rho1_1_5,
            xisys_over_xip_83_250_pct=xisys_pct,
            sigma_xisys_over_xip_83_250_pct=xisys_sig_pct,
        ),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def _fine_xi_split_slop(gal_cat, edges_int: np.ndarray, *, use_jk: bool, threads: int):
    import treecorr

    nb, k = len(edges_int) - 1, int(np.argmin(np.abs(edges_int - 12.0)))
    kw = dict(
        sep_units="arcmin",
        num_threads=int(threads),
        var_method="jackknife" if use_jk else "shot",
        **({"cross_patch_weight": "match"} if use_jk else {}),
    )
    if 0 < k < nb:
        lo = treecorr.GGCorrelation(
            min_sep=float(edges_int[0]),
            max_sep=float(edges_int[k]),
            nbins=k,
            bin_slop=0.1,
            **kw,
        )
        hi = treecorr.GGCorrelation(
            min_sep=float(edges_int[k]),
            max_sep=float(edges_int[-1]),
            nbins=nb - k,
            bin_slop=1.0,
            **kw,
        )
        lo.process(gal_cat)
        hi.process(gal_cat)
        cov = (
            treecorr.estimate_multi_cov(
                [lo, hi],
                "jackknife",
                func=lambda g: np.concatenate([g[0].xip, g[1].xip, g[0].xim, g[1].xim]),
            )
            if use_jk
            else np.diag(np.concatenate([lo.varxip, hi.varxip, lo.varxim, hi.varxim]))
        )
        return (
            np.concatenate([lo.meanr, hi.meanr]),
            np.concatenate([lo.xip, hi.xip]),
            np.concatenate([lo.xim, hi.xim]),
            np.concatenate([lo.weight, hi.weight]),
            cov,
        )
    gg = treecorr.GGCorrelation(
        min_sep=float(edges_int[0]),
        max_sep=float(edges_int[-1]),
        nbins=nb,
        bin_slop=0.1,
        **kw,
    )
    gg.process(gal_cat)
    return (
        gg.meanr,
        gg.xip,
        gg.xim,
        gg.weight,
        (gg.cov if use_jk else np.diag(np.concatenate([gg.varxip, gg.varxim]))),
    )


def check_bmodes_config(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0 = time.perf_counter()
    use_jk = cfg.bmodes_cov == "jackknife" or (
        cfg.bmodes_cov == "auto" and cfg.npatch > 1 and cat.n_gal <= 15_000_000
    )
    centers, npatch_eff = get_patch_centers(cat, cfg, shared) if use_jk else (None, 1)
    use_jk = use_jk and centers is not None
    cov_npatch, cov_kind = (
        (npatch_eff if use_jk else None),
        (f"jackknife({npatch_eff})" if use_jk else "shot_noise"),
    )
    edges_int, rep_edges = (
        np.geomspace(cfg.theta_min_int, cfg.theta_max_int, cfg.nbins_int + 1),
        np.geomspace(cfg.theta_min, cfg.theta_max, cfg.nbins + 1),
    )
    th_i, xp_i, xm_i, w_i, cov_xi = _fine_xi_split_slop(
        get_gal_tc(cat, cfg, shared, patched=use_jk),
        edges_int,
        use_jk=use_jk,
        threads=cfg.threads,
    )
    if cfg.save_sacc is not None:
        shared.sacc_parts["xi_int"] = dict(
            theta=th_i.copy(),
            xip=xp_i.copy(),
            xim=xm_i.copy(),
            cov=cov_xi.copy(),
            weight=w_i.copy(),
        )

    eb = b_modes.calculate_pure_eb_correlation(
        th_i, xp_i, xm_i, w_i, edges_int, cov_xi, rep_edges, npatch=cov_npatch
    )
    nr = len(eb["theta"])
    cp, cm, cb = (
        eb["cov"][2 * nr : 3 * nr, 2 * nr : 3 * nr],
        eb["cov"][3 * nr : 4 * nr, 3 * nr : 4 * nr],
        eb["cov"][2 * nr : 4 * nr, 2 * nr : 4 * nr],
    )
    xbp, xbm = np.asarray(eb["xip_B"], float), np.asarray(eb["xim_B"], float)

    def _peb(sl: slice):
        both = np.concatenate([np.arange(nr)[sl], np.arange(nr)[sl] + nr])
        return dict(
            xip_B=_safe_chi2_pte(xbp[sl], cp[sl, sl], cov_npatch),
            xim_B=_safe_chi2_pte(xbm[sl], cm[sl, sl], cov_npatch),
            combined=_safe_chi2_pte(
                np.concatenate([xbp[sl], xbm[sl]]), cb[np.ix_(both, both)], cov_npatch
            ),
        )

    pure_full = _peb(slice(0, nr))
    try:
        pure_fid = _peb(
            slice(
                *b_modes.bins_from_scale_cut(
                    eb["left_edges"], eb["right_edges"], cfg.scale_cut
                )
            )
        )
    except RuntimeError:
        pure_fid = pure_full

    max_m = max(max(cfg.cosebis_nmodes_all), int(cfg.nmodes))
    cuts = [
        c
        for c in dict.fromkeys([*COSEBIS_CUTS, tuple(cfg.scale_cut)])
        if c[0] >= edges_int[0] and c[1] <= edges_int[-1] and c[1] > c[0] * 1.2
    ]
    stdout_guard = (
        contextlib.redirect_stdout(stdlib_io.StringIO())
        if cat.is_blinded
        else contextlib.nullcontext()
    )
    with stdout_guard:
        cos_raw = b_modes.cosebis_scan_from_xi(
            th_i,
            xp_i,
            xm_i,
            cov_xi,
            edges_int[:-1],
            edges_int[1:],
            nmodes=max_m,
            scale_cuts=cuts,
            npatch=cov_npatch,
        )
    cosebis_out = {}
    for cut, cr in cos_raw.items():
        bn, cov_b = (
            np.asarray(cr["Bn"], float),
            np.asarray(cr["cov"][max_m:, max_m:], float),
        )
        ent = dict(
            scale_cut=list(cut),
            Bn=bn.tolist(),
            sigma_Bn=np.sqrt(np.maximum(np.diag(cov_b), 0.0)).tolist(),
            cov_Bn=cov_b.tolist(),
            modes={
                f"n{nm}": _safe_chi2_pte(bn[:nm], cov_b[:nm, :nm], cov_npatch)
                for nm in sorted(set(cfg.cosebis_nmodes_all) | {int(cfg.nmodes)})
                if nm <= max_m
            },
        )
        if not cat.is_blinded:
            ent.update(
                En=np.asarray(cr["En"], float).tolist(), chi2_E=float(cr["chi2_E"])
            )
        cosebis_out[f"{cut[0]:g}_{cut[1]:g}"] = ent
    pure_out: dict[str, Any] = dict(
        theta=eb["theta"].tolist(),
        left_edges=eb["left_edges"].tolist(),
        right_edges=eb["right_edges"].tolist(),
        xip_B=xbp.tolist(),
        xim_B=xbm.tolist(),
        sigma_xip_B=np.sqrt(np.maximum(np.diag(cp), 0.0)).tolist(),
        sigma_xim_B=np.sqrt(np.maximum(np.diag(cm), 0.0)).tolist(),
        cov_xip_B=cp.tolist(),
        cov_xim_B=cm.tolist(),
        full_range=pure_full,
        fiducial_cut=list(cfg.scale_cut),
        fiducial=pure_fid,
    )
    if not cat.is_blinded:
        pure_out.update(
            xip=eb["xip"].tolist(),
            xim=eb["xim"].tolist(),
            xip_E=eb["xip_E"].tolist(),
            xim_E=eb["xim_E"].tolist(),
        )
    del th_i, xp_i, xm_i, eb, cos_raw

    fk, full_k, nk = (
        f"{cfg.scale_cut[0]:g}_{cfg.scale_cut[1]:g}",
        ("1_250" if "1_250" in cosebis_out else next(iter(cosebis_out))),
        f"n{int(cfg.nmodes)}",
    )
    pcf, pci = (
        cosebis_out[full_k]["modes"][nk]["pte"],
        (cosebis_out[fk]["modes"][nk]["pte"] if fk in cosebis_out else float("nan")),
    )
    status, min_pte, warn = _grade_pte(
        [pcf, pci, pure_full["combined"]["pte"], pure_fid["combined"]["pte"]],
        "Config-space B-mode",
    )
    return TestResult(
        "bmodes_config",
        status,
        f"pure-EB[{cfg.theta_min:g}-{cfg.theta_max:g}'] PTE={pure_full['combined']['pte']:.3f}  [{cfg.scale_cut[0]:g}-{cfg.scale_cut[1]:g}'] PTE={pure_fid['combined']['pte']:.3f}  COSEBIs(n={cfg.nmodes}) PTE={pcf:.3f}/{pci:.3f}  cov={cov_kind}",
        dict(
            cov_method=cov_kind,
            npatch=cov_npatch,
            blinded=cat.is_blinded,
            pure_eb=pure_out,
            cosebis=cosebis_out,
            min_pte=min_pte,
        ),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def _close_pair_white_power(
    ra, dec, w, e1, e2, radius_arcsec: float
) -> tuple[float, int]:
    if radius_arcsec <= 0 or len(ra) < 2:
        return 0.0, 0
    r, d = np.radians(ra), np.radians(dec)
    cd = np.cos(d)
    pairs = cKDTree(
        np.column_stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)]),
        balanced_tree=False,
        compact_nodes=False,
    ).query_pairs(
        2.0 * math.sin(math.radians(radius_arcsec / 3600.0) / 2.0),
        output_type="ndarray",
    )
    if not len(pairs):
        return 0.0, 0
    ii, jj = pairs[:, 0], pairs[:, 1]
    return float(
        2.0
        * np.sum(w[ii] * w[jj] * (e1[ii] * e1[jj] + e2[ii] * e2[jj]))
        / (8.0 * np.pi)
    ), int(len(pairs))


def check_bmodes_harmonic(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    import pymaster as nmt

    t0 = time.perf_counter()
    e1c, e2c = (
        cat.e1 - np.average(cat.e1, weights=cat.w),
        cat.e2 - np.average(cat.e2, weights=cat.w),
    )
    q_gal, u_gal = measure_3x2pt.healpix_shear(e1c, e2c)
    lmax = (
        min(int(cfg.lmax), 2 * int(cfg.nside) - 1)
        if cfg.cl_mode == "map"
        else int(cfg.lmax)
    )
    edges = np.array([e for e in CL_BAND_EDGES if e <= lmax], int)
    if len(edges) < 3 or edges[-1] < lmax:
        edges = np.unique(np.concatenate([edges, [lmax]]))
    if len(edges) < 3:
        edges = np.linspace(8, lmax, 8, dtype=int)

    b = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
    ell_eff, n_bands, nrot = (
        b.get_effective_ells(),
        b.get_n_bands(),
        max(4, int(cfg.nrot)),
    )
    rng, rot_bb, rot_eb = (
        np.random.default_rng(20261213),
        np.empty((nrot, n_bands)),
        np.empty((nrot, n_bands)),
    )

    if cfg.cl_mode == "map":
        nside = int(cfg.nside)
        ng = pseudo_cl.get_n_gal_map(nside, cat.ra, cat.dec, weights=cat.w)

        def _field(q, u, rw=False):
            qm, um = pseudo_cl.get_shear_map(
                cat.ra, cat.dec, q, u, cat.w, nside, n_gal_map=ng
            )
            return pseudo_cl.get_field_and_workspace_from_map(
                b, ng, qm, um, pol_factor=1.0, return_wsp=rw
            )

        fa, fb, wsp = _field(q_gal, u_gal, True)
        _, cl_dec = pseudo_cl.compute_cl_from_field_and_workspace(fa, fb, wsp, b)
        close_p, n_close, csub = 0.0, 0, 0.0
    else:

        def _field(q, u, rw=False):
            return pseudo_cl.get_field_and_workspace_from_catalog(
                b, cat.ra, cat.dec, q, u, cat.w, pol_factor=1.0, return_wsp=rw
            )

        fa, fb, wsp = _field(q_gal, u_gal, True)
        _, cl_dec = pseudo_cl.compute_cl_from_field_and_workspace(fa, fb, wsp, b)
        cl_m = hp.alm2cl(fa.get_mask_alms()) - fa.Nw
        mn = float(np.sum((2 * np.arange(len(cl_m)) + 1) * cl_m) / (4.0 * np.pi))
        close_p, n_close = _close_pair_white_power(
            cat.ra, cat.dec, cat.w, e1c, e2c, cfg.close_pair_arcsec
        )
        csub = (close_p / mn) if (close_p != 0.0 and mn > 0) else 0.0
    del fa, fb

    for i in range(nrot):
        qr, ur = pseudo_cl.apply_random_rotation(q_gal, u_gal, rng=rng)
        fr, _, _ = _field(qr, ur, False)
        _, rd = pseudo_cl.compute_cl_from_field_and_workspace(fr, fr, wsp, b)
        rot_bb[i], rot_eb[i] = rd[3], 0.5 * (rd[1] + rd[2])
    cl_bb = cl_dec[3] - (rot_bb.mean(0) if cfg.cl_mode == "map" else csub)
    cl_eb = 0.5 * (cl_dec[1] + cl_dec[2]) - (
        rot_eb.mean(0) if cfg.cl_mode == "map" else 0.0
    )
    cl_ee = cl_dec[0] - (rot_bb.mean(0) if cfg.cl_mode == "map" else csub)

    sig_bb, sig_eb, full_cov = (
        rot_bb.std(0, ddof=1),
        rot_eb.std(0, ddof=1),
        (nrot > n_bands + 2),
    )
    cov_bb, cov_eb = (
        (np.cov(rot_bb.T), np.cov(rot_eb.T))
        if full_cov
        else (np.diag(sig_bb**2), np.diag(sig_eb**2))
    )
    h_n = nrot if full_cov else None
    s_bb, s_eb = _safe_chi2_pte(cl_bb, cov_bb, h_n), _safe_chi2_pte(cl_eb, cov_eb, h_n)
    if np.any(inf := (ell_eff >= 300.0) & (ell_eff <= 1600.0)):
        s_fid = _safe_chi2_pte(
            cl_bb[inf],
            cov_bb[np.ix_(inf, inf)],
            nrot if (full_cov and nrot > int(inf.sum()) + 2) else None,
        )
        iv = 1.0 / np.maximum(sig_bb[inf] ** 2, 1e-60)
        amp_fid = dict(
            value=float(np.sum(cl_bb[inf] * iv) / iv.sum()),
            sigma=float(1.0 / math.sqrt(iv.sum())),
        )
    else:
        s_fid, amp_fid = s_bb, dict(value=float("nan"), sigma=float("nan"))

    if cfg.save_sacc is not None:
        shared.sacc_parts["cl"] = dict(
            ell=ell_eff.copy(),
            cl_ee=cl_ee.copy(),
            cl_bb=cl_bb.copy(),
            cl_eb=cl_eb.copy(),
            cov_bb=cov_bb.copy(),
        )
    metrics: dict[str, Any] = dict(
        mode=cfg.cl_mode,
        lmax=int(b.lmax),
        nrot=nrot,
        cov_skies=h_n,
        blinded=cat.is_blinded,
        close_pair_arcsec=float(cfg.close_pair_arcsec),
        n_close_pairs=n_close,
        close_pair_power=close_p,
        ell=ell_eff.tolist(),
        ell_edges=edges.tolist(),
        cl_bb=cl_bb.tolist(),
        sigma_bb=sig_bb.tolist(),
        cov_bb=cov_bb.tolist(),
        rotation_mean_bb=rot_bb.mean(0).tolist(),
        cl_eb=cl_eb.tolist(),
        sigma_eb=sig_eb.tolist(),
        cov_eb=cov_eb.tolist(),
        rotation_mean_eb=rot_eb.mean(0).tolist(),
        bb_full=s_bb,
        eb_full=s_eb,
        bb_300_1600=s_fid,
        amp_bb_300_1600=amp_fid,
    )
    if not cat.is_blinded:
        metrics["cl_ee"] = cl_ee.tolist()
    del cl_ee, cl_dec
    status, _, warn = _grade_pte(
        [s_bb["pte"], s_eb["pte"], s_fid["pte"]], "Harmonic B-mode"
    )
    return TestResult(
        "bmodes_harmonic",
        status,
        f'Cl^BB PTE={s_bb["pte"]:.3f} ([300-1600] {s_fid["pte"]:.3f})  Cl^EB PTE={s_eb["pte"]:.3f}  nrot={nrot}  close<{cfg.close_pair_arcsec:g}"={n_close}',
        metrics,
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def _unique_tile_centers(tile_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = [
        detection_checks.center(t)
        for t in {_canonical_tile(r) for r in np.unique(tile_ids)}
        if "." in t and all(p.isdigit() for p in t.split(".", 1))
    ]
    return (
        (np.asarray([p[0] for p in pts], float), np.asarray([p[1] for p in pts], float))
        if pts
        else (np.empty(0), np.empty(0))
    )


def check_tangential_nulls(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    import treecorr

    t0 = time.perf_counter()
    centers, npatch_eff = get_patch_centers(cat, cfg, shared)
    if centers is None or npatch_eff < 2:
        return TestResult(
            "tangential_nulls",
            "skip",
            "Skipped (jackknife requires npatch >= 2)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    sources = get_gal_tc(cat, cfg, shared, patched=True)
    rand_c = (
        treecorr.Catalog(
            ra=shared.randoms[0],
            dec=shared.randoms[1],
            ra_units="deg",
            dec_units="deg",
            patch_centers=centers,
        )
        if shared.randoms is not None
        else None
    )
    res_map, ptes = {}, []

    def _run(label, l_ra, l_dec, use_r: bool):
        m = position_shear.measure(
            treecorr.Catalog(
                ra=l_ra,
                dec=l_dec,
                ra_units="deg",
                dec_units="deg",
                patch_centers=centers,
            ),
            sources,
            randoms=rand_c if use_r else None,
            min_sep=float(cfg.theta_min),
            max_sep=float(cfg.theta_max),
            nbins=int(cfg.nbins),
            num_threads=int(cfg.threads),
        )
        nb = len(m["theta"])
        st, sx = (
            _safe_chi2_pte(m["xi_t"], m["covariance"][:nb, :nb], npatch_eff),
            _safe_chi2_pte(m["xi_x"], m["covariance"][nb:, nb:], npatch_eff),
        )
        ptes.extend([st["pte"], sx["pte"]])
        res_map[label] = dict(
            n_centers=len(l_ra),
            random_subtracted=bool(use_r and rand_c is not None),
            theta=m["theta"].tolist(),
            xi_t=m["xi_t"].tolist(),
            xi_x=m["xi_x"].tolist(),
            error_t=m["error_t"].tolist(),
            error_x=m["error_x"].tolist(),
            chi2_t=st["chi2"],
            pte_t=st["pte"],
            chi2_x=sx["chi2"],
            pte_x=sx["pte"],
            dof=nb,
        )

    if (
        cat.tile_id is not None
        and len((tc := _unique_tile_centers(cat.tile_id))[0]) >= 4
    ):
        _run("tile_centers", tc[0], tc[1], False)
    if shared.stars is not None and shared.stars.n_stars >= 10:
        sr, sd = shared.stars.ra, shared.stars.dec
        if len(sr) <= 2_000_000 and shared.stars.mag is not None:
            sr, sd, _ = dash_corr.unique_stars(
                {"RA": sr, "DEC": sd, "MAG": shared.stars.mag}, 2.0
            )
        _run("stars", sr, sd, True)
    if not res_map:
        return TestResult(
            "tangential_nulls",
            "skip",
            "Skipped (no TILE_ID column and no --stars supplied)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    status, min_pte, warn = _grade_pte(ptes, "Tangential-shear null")
    return TestResult(
        "tangential_nulls",
        status,
        "; ".join(
            f"{k}: PTE(t/x)={v['pte_t']:.3f}/{v['pte_x']:.3f}"
            for k, v in res_map.items()
        ),
        dict(npatch=npatch_eff, centers=res_map, min_pte=min_pte),
        time.perf_counter() - t0,
        peak_rss_mb(),
        warn,
    )


def check_nulls_3x2pt(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> TestResult:
    t0 = time.perf_counter()
    if not cfg.maps:
        return TestResult(
            "nulls_3x2pt",
            "skip",
            "Skipped (no --maps NAME=PATH supplied)",
            runtime_s=time.perf_counter() - t0,
            peak_rss_mb=peak_rss_mb(),
        )
    blocks, _ = get_sky_blocks(cat, shared)
    mres, max_z = {}, 0.0
    for name, path in sorted(cfg.maps.items()):
        vals = null_tests_3x2pt._values(
            hp.read_map(path, verbose=False), cat.ra, cat.dec
        )
        if np.count_nonzero(ok := np.isfinite(vals)) < 100:
            mres[name] = dict(valid=False, n_valid=int(np.count_nonzero(ok)))
            continue
        decile = np.searchsorted(
            null_tests_3x2pt._parts(vals[ok], cat.w[ok], 10), vals[ok]
        )
        pts = [
            (
                _jk_mean(cat.e1[ok][md], cat.w[ok][md], blocks[ok][md]),
                _jk_mean(cat.e2[ok][md], cat.w[ok][md], blocks[ok][md]),
            )
            if np.count_nonzero(md := decile == d) >= 10
            else ((float("nan"), float("nan")), (float("nan"), float("nan")))
            for d in range(10)
        ]
        e1m, s1m, e2m, s2m = (
            [p[0][0] for p in pts],
            [p[0][1] for p in pts],
            [p[1][0] for p in pts],
            [p[1][1] for p in pts],
        )
        zs, x = [], np.arange(10, dtype=float)
        for arr, err in (
            (np.asarray(e1m), np.asarray(s1m)),
            (np.asarray(e2m), np.asarray(s2m)),
        ):
            if (
                np.count_nonzero(od := np.isfinite(arr) & np.isfinite(err) & (err > 0))
                >= 3
            ):
                wt = 1.0 / err[od] ** 2
                xm, ym = np.sum(wt * x[od]) / wt.sum(), np.sum(wt * arr[od]) / wt.sum()
                sxx = float(np.sum(wt * (x[od] - xm) ** 2))
                zs.append(
                    abs(float(np.sum(wt * (x[od] - xm) * (arr[od] - ym)) / sxx))
                    * math.sqrt(sxx)
                )
        zm = max(zs, default=0.0)
        max_z = max(max_z, zm)
        mres[name] = dict(
            valid=True,
            n_valid=int(np.count_nonzero(ok)),
            mean_e1=e1m,
            sigma_e1=s1m,
            mean_e2=e2m,
            sigma_e2=s2m,
            max_slope_sigma=zm,
        )
    return TestResult(
        "nulls_3x2pt",
        "warn" if max_z > 3.5 else "pass",
        f"{len(mres)} survey-property map(s) checked (max slope={max_z:.1f}sigma)",
        dict(maps=mres, max_slope_sigma=max_z),
        time.perf_counter() - t0,
        peak_rss_mb(),
    )


def save_concealed_sacc(
    cat: CatalogData, cfg: ValidationConfig, shared: SharedState
) -> str | None:
    if cfg.save_sacc is None or not shared.sacc_parts:
        return None
    if cat.is_blinded and (not cfg.blind or cfg.blind == "none"):
        raise blinding.BlindingError(
            "--save-sacc on a blinded catalogue requires --blind <name> (never 'none')."
        )
    blind_obj = blinding.named(cfg.blind) if cfg.blind else blinding.NONE
    if cat.nz is not None:
        nz = {0: cat.nz}
    else:
        z = np.linspace(0.02, 2.5, 200)
        p = (z**2) * np.exp(-((z / 0.40) ** 1.5))
        nz = {0: (z, p / np.trapezoid(p, z))}
    s, blocks = sacc_io.new_sacc(nz, metadata={"label": cfg.resolved_label()}), []
    if xi := shared.sacc_parts.get("xi_int"):
        sacc_io.add_xi(
            s,
            (0, 0),
            xi["theta"],
            xi["xip"],
            xi["xim"],
            grid="integration",
            weight=xi["weight"],
        )
        blocks.append(xi["cov"])
    if cl := shared.sacc_parts.get("cl"):
        sacc_io.add_pseudo_cl(
            s, (0, 0), cl["ell"], cl["cl_ee"], cl_bb=cl["cl_bb"], cl_eb=cl["cl_eb"]
        )
        blocks.extend([cl["cov_bb"]] * 3)
    if blocks:
        sacc_io.assemble_covariance(s, blocks)
    cfg.save_sacc.parent.mkdir(parents=True, exist_ok=True)
    sacc_io.save(s, str(cfg.save_sacc), blind=blind_obj)
    return str(cfg.save_sacc)


CHECK_REGISTRY = {
    "catalog_summary": check_catalog_summary,
    "psf_object": check_psf_object,
    "preferred_axis": check_preferred_axis,
    "systematic_splits": check_systematic_splits,
    "psf_scale": check_psf_scale,
    "bmodes_config": check_bmodes_config,
    "bmodes_harmonic": check_bmodes_harmonic,
    "tangential_nulls": check_tangential_nulls,
    "nulls_3x2pt": check_nulls_3x2pt,
}
