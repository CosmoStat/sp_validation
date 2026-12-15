#!/usr/bin/env python3
"""River 4 Wave 6 Step 1:
1) Apply Delta Burst 5b's Gaia DR3 diffraction-spike (tier2_spikes_only, bit 0, G<11)
   and spike + 6.5' optical ghost-ring (tier2_recommended, bit 0|1, G<11 + G<8 ghost)
   NSIDE=4096 masks directly to the real frostz 5-band lens catalogue and uniform randoms,
   re-fit spatial-CV mb_mlp_cv w_sys weights, and measure w(theta) and strictly blinded
   gamma_t(theta) across all 5 lens bins.
2) Measure real strictly-blinded 3x2pt footprint & survey-property splits on the
   tier2_recommended-masked clean_5b footprint:
   - North vs South (median Dec)
   - Good vs Poor r-band seeing (median seeing_T)
   - Deep vs Shallow multi-band depth (median composite 5-band depth u,g,r,i,z)

HARD BLINDING WALL:
- Applies the exact sealed Muir-style 3x2pt blind (unions-r4-3x2pt-v1) atomically in memory
  to gamma_t and split xi_pm; reuses already-blinded full-footprint cosmic shear xi_p, xi_m.
- NEVER prints, logs, or writes unblinded shear spectra, gamma_t, or cosmology parameters.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import h5py
import healpy as hp
import jax
import numpy as np
import treecorr
from astropy.io import fits

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w6_tmp")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from bright_star_mask import (  # noqa: E402
    BIT_GHOST_RING_G8,
    BIT_TIER2_RECOMMENDED,
    BIT_TIER2_SPIKES,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave4_wsys_and_measure import (  # noqa: E402
    make_uniform_randoms,
    measure_gt_gx_boost,
    measure_w_for_weights,
)

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def measure_cs_10(cats: list[treecorr.Catalog], tc_kw: dict) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    nb = tc_kw["nbins"]
    xp = np.zeros((10, nb), dtype=np.float64)
    xm = np.zeros((10, nb), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        gg = treecorr.GGCorrelation(**tc_kw)
        if i == j:
            gg.process(cats[i])
        else:
            gg.process(cats[i], cats[j])
        xp[p_idx] = gg.xip
        xm[p_idx] = gg.xim
    return xp, xm


def main() -> None:
    t0 = time.time()
    cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    nb = int(tb["nbins"])

    # 1. Verify blind stamp & compute exact sealed blind shifts (never printed!)
    lsx_stamp = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(lsx_stamp)
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    blinded_xip = np.asarray(dl["xi_p"], dtype=np.float64)
    blinded_xim = np.asarray(dl["xi_m"], dtype=np.float64)
    theta_meas = np.asarray(dl["theta_arcmin"], dtype=np.float64)

    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    masks_fr_eft = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")
    zeros_dv = {
        "xi_p": np.zeros_like(blinded_xip),
        "xi_m": np.zeros_like(blinded_xim),
        "gt": np.zeros((5, 4, nb), dtype=np.float64),
        "w": np.zeros((5, nb), dtype=np.float64),
    }
    shift_dv, blind_stamp = apply_blind_atomic(zeros_dv, eng_fr, masks_fr_eft)
    shift_xip = np.asarray(shift_dv["xi_p"], dtype=np.float64)
    shift_xim = np.asarray(shift_dv["xi_m"], dtype=np.float64)
    shift_gt = np.asarray(shift_dv["gt"], dtype=np.float64)
    del shift_dv, zeros_dv
    log(f"Loaded sealed blind shifts (blind_id={blind_stamp['BLIND_ID']}).", t0)

    # 2. Load clean_5b multi-band SP map & Delta Burst 5b NSIDE=4096 bitmask
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    pix_area = hp.nside2pixarea(1024, degrees=True)
    area_5b = float(n_5b * pix_area)
    X_5b, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]

    # Build clean_5b footprint & survey-property split masks (pixel-level, exact 50/50 finite medians)
    ra_pix, dec_pix = hp.pix2ang(1024, pix_5b, nest=False, lonlat=True)
    dec_med = float(np.nanmedian(dec_pix))
    seeing_col = sp_5b[:, feat_names.index("seeing_T")]
    seeing_fin = np.isfinite(seeing_col)
    seeing_med = float(np.nanmedian(seeing_col))
    depth_cols = [sp_5b[:, feat_names.index(f"depth_{b}")] for b in ("u", "g", "r", "i", "z", "z2")]
    depth_z = np.nanmean(
        [(c - float(np.nanmedian(c))) / max(float(np.nanstd(c)), 1e-6) for c in depth_cols],
        axis=0,
    )
    depth_fin = np.isfinite(depth_z)
    depth_med = float(np.nanmedian(depth_z))

    pix_split_masks = {
        "north": dec_pix >= dec_med,
        "south": dec_pix < dec_med,
        "seeing_good": seeing_fin & (seeing_col <= seeing_med),
        "seeing_poor": seeing_fin & (seeing_col > seeing_med),
        "depth_deep": depth_fin & (depth_z >= depth_med),
        "depth_shallow": depth_fin & (depth_z < depth_med),
    }
    log(
        f"Loaded clean_5b ({n_5b:,} pix, {area_5b:.1f} deg^2) | medians: dec={dec_med:.2f} deg, "
        f"seeing_T={seeing_med:.4f}, depth_z={depth_med:.4f}",
        t0,
    )

    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    log(f"Loaded Delta Burst 5b NSIDE={nside_b5} bitmask ({len(b5_pix):,} flagged pixels).", t0)

    # 3. Load extracted frostz rows and map RA/Dec from SHAPE_FITS (NO shear columns!)
    prep = np.load(TMP_DIR / "frostz_w6_rows.npz")
    fr_rows = prep["rows"]
    fr_bin = prep["bin"]
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < n_5b) & (pix_5b[np.minimum(idx_5b_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    bin_5b = fr_bin[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    del fr_ra, fr_dec, fr_bin, fr_pix, idx_5b_raw, in_5b
    gc.collect()
    log(f"Mapped clean_5b frostz lenses: {len(ra_5b):,}", t0)

    # 4. Generate 4M uniform randoms & apply Delta Burst 5b bitmask to lenses AND randoms
    ran_ra, ran_dec = make_uniform_randoms(pix_5b, 4_000_000, seed=20261216)
    ran_pix = hp.ang2pix(1024, ran_ra.astype(np.float64), ran_dec.astype(np.float64), lonlat=True)
    ran_idx_5b = np.searchsorted(pix_5b, ran_pix).astype(np.int32)
    del ran_pix

    keep_l_sp = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_SPIKES)
    keep_l_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    keep_l_gh = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_GHOST_RING_G8)

    keep_r_sp = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_SPIKES)
    keep_r_rec = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    keep_r_gh = apply_burst5b_healpix_mask(ran_ra, ran_dec, nside_b5, b5_pix, b5_bits, bits=BIT_GHOST_RING_G8)

    f_area_sp, f_lens_sp = float(keep_r_sp.mean()), float(keep_l_sp.mean())
    f_area_gh, f_lens_gh = float(keep_r_gh.mean()), float(keep_l_gh.mean())
    f_area_rec, f_lens_rec = float(keep_r_rec.mean()), float(keep_l_rec.mean())
    log(
        f"Delta Burst 5b retention on clean_5b:\n"
        f"  tier2_spikes_only (bit 0):     area_kept={100*f_area_sp:.2f}% (lost {100*(1-f_area_sp):.2f}%), "
        f"lenses_kept={100*f_lens_sp:.2f}% (lost {100*(1-f_lens_sp):.2f}%)\n"
        f"  ghost_ring G<8 (bit 1):        area_kept={100*f_area_gh:.2f}% (lost {100*(1-f_area_gh):.2f}%), "
        f"lenses_kept={100*f_lens_gh:.2f}% (lost {100*(1-f_lens_gh):.2f}%)\n"
        f"  tier2_recommended (bit 0|1):   area_kept={100*f_area_rec:.2f}% (lost {100*(1-f_area_rec):.2f}%), "
        f"lenses_kept={100*f_lens_rec:.2f}% (lost {100*(1-f_lens_rec):.2f}%)",
        t0,
    )

    # 5. Fit spatial-CV mb_mlp_cv w_sys weights on masked lenses
    def fit_mlp_5bins(b_arr: np.ndarray, i_arr: np.ndarray, tag: str) -> tuple[np.ndarray, list[dict]]:
        w_out = np.ones((5, n_5b), dtype=np.float64)
        diag = []
        for k in range(5):
            cnt_k = np.bincount(i_arr[b_arr == k], minlength=n_5b).astype(np.float64)
            res = wsys.fit_mlp_sysnet_wsys(
                cnt_k, X_5b, fold_5b, completeness=f5b_col,
                hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9600 + k,
            )
            w_out[k] = res["weights"]
            diag.append({"bin": k + 1, "r2_oof": round(float(res["r2_oof"]), 5), "w_std": round(float(res["w_std"]), 4)})
            log(f"  [MLP {tag} L{k+1}] r2_oof={res['r2_oof']:.5f}, w_std={res['w_std']:.4f}", t0)
        return w_out, diag

    w_mlp_sp, diag_sp = fit_mlp_5bins(bin_5b[keep_l_sp], idx_5b[keep_l_sp], "b5b_spikes")
    w_mlp_rec, diag_rec = fit_mlp_5bins(bin_5b[keep_l_rec], idx_5b[keep_l_rec], "b5b_rec")

    # 6. Load tomographic source catalogs (keep raw arrays for split measurements too!)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tbin = np.asarray(d["TOM_BIN_ID"], dtype=np.int8)
        sel_s = tbin >= 1
        ra_s = np.asarray(d["RA"][sel_s], dtype=np.float32)
        dec_s = np.asarray(d["Dec"][sel_s], dtype=np.float32)
        e1_s = np.asarray(d["e1"][sel_s], dtype=np.float32)
        e2_s = np.asarray(d["e2"][sel_s], dtype=np.float32)
        w_s = np.asarray(d["w_des"][sel_s], dtype=np.float32)
        tbin = tbin[sel_s]
    log(f"Loaded {len(ra_s):,} tomographic sources.", t0)

    def build_src_cats(extra_mask: np.ndarray | None = None) -> list[treecorr.Catalog]:
        cats = []
        for k in range(1, 5):
            mk = (tbin == k) if extra_mask is None else ((tbin == k) & extra_mask)
            wk = w_s[mk].astype(np.float64)
            wsum = max(float(wk.sum()), 1e-12)
            c1 = float(np.sum(wk * e1_s[mk], dtype=np.float64) / wsum)
            c2 = float(np.sum(wk * e2_s[mk], dtype=np.float64) / wsum)
            cats.append(
                treecorr.Catalog(
                    ra=ra_s[mk], dec=dec_s[mk],
                    g1=(e1_s[mk] - c1).astype(np.float64),
                    g2=(e2_s[mk] - c2).astype(np.float64),
                    w=wk, ra_units="deg", dec_units="deg",
                )
            )
        return cats

    src_cats_full = build_src_cats(None)

    tc_nn = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.15, num_threads=THREADS)
    tc_ng = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=THREADS)
    tc_gg_split = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.50, num_threads=THREADS)

    # 7. Measure full-footprint tier2_spikes_only and tier2_recommended
    def measure_full_variant(
        tag: str, keep_l: np.ndarray, keep_r: np.ndarray, w_mlp: np.ndarray, out_name: str
    ) -> dict:
        rc = treecorr.Catalog(ra=ran_ra[keep_r], dec=ran_dec[keep_r], ra_units="deg", dec_units="deg")
        rr = treecorr.NNCorrelation(**tc_nn)
        rr.process(rc)
        rgs = []
        for j in range(4):
            rg = treecorr.NGCorrelation(**tc_ng)
            rg.process(rc, src_cats_full[j])
            rgs.append(rg)
        Wr = float(keep_r.sum())

        w_arr = measure_w_for_weights(ra_5b[keep_l], dec_5b[keep_l], bin_5b[keep_l], idx_5b[keep_l], w_mlp, rc, rr, tc_nn, nb)
        gt_raw, gx_arr, boost_arr = measure_gt_gx_boost(
            ra_5b[keep_l], dec_5b[keep_l], bin_5b[keep_l], idx_5b[keep_l], w_mlp, src_cats_full, rgs, Wr, tc_ng, nb
        )
        gt_bl = gt_raw + shift_gt
        del gt_raw

        np.savez_compressed(
            DATA_DIR / f"{out_name}.npz",
            xi_p=blinded_xip, xi_m=blinded_xim, gt=gt_bl, w=w_arr,
            gx=gx_arr, boost=boost_arr, theta_arcmin=theta_meas,
            blind_id=blind_stamp["BLIND_ID"],
        )
        (DATA_DIR / f"{out_name}.stamp.json").write_text(json.dumps(blind_stamp, indent=2))
        area_eff = area_5b * float(keep_r.mean())
        n_bar = [float((bin_5b[keep_l] == k).sum() / (area_eff * 3600.0)) for k in range(5)]
        log(f"  Saved {out_name}.npz (area_eff={area_eff:.2f} deg^2, N_lens={int(keep_l.sum()):,})", t0)
        return {
            "area_eff_deg2": round(area_eff, 2),
            "n_lens_total": int(keep_l.sum()),
            "n_lens_per_bin": [int((bin_5b[keep_l] == k).sum()) for k in range(5)],
            "n_bar_arcmin2": [round(x, 5) for x in n_bar],
        }

    meta_sp = measure_full_variant("b5b_spikes", keep_l_sp, keep_r_sp, w_mlp_sp, "unions_3x2pt_frostz_w6_b5b_spikes_blinded")
    meta_rec = measure_full_variant("b5b_rec", keep_l_rec, keep_r_rec, w_mlp_rec, "unions_3x2pt_frostz_w6_b5b_rec_blinded")
    del src_cats_full
    gc.collect()

    # 8. Measure the 6 half-footprint splits (North/South, Seeing Good/Poor, Depth Deep/Shallow)
    # on tier2_recommended-masked clean_5b!
    log("=== Measuring 6 blinded 3x2pt footprint/SP splits on tier2_recommended ===", t0)
    pix_s = hp.ang2pix(1024, ra_s.astype(np.float64), dec_s.astype(np.float64), lonlat=True)
    idx_s_raw = np.searchsorted(pix_5b, pix_s)
    in_s_5b = (idx_s_raw < n_5b) & (pix_5b[np.minimum(idx_s_raw, n_5b - 1)] == pix_s)
    idx_s_safe = np.minimum(idx_s_raw, n_5b - 1).astype(np.int32)
    del pix_s, idx_s_raw

    tc_nn_sp = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.25, num_threads=THREADS)
    tc_ng_sp = dict(min_sep=tb["min_arcmin"], max_sep=tb["max_arcmin"], nbins=nb, sep_units="arcmin", bin_slop=0.35, num_threads=THREADS)

    splits_npz: dict[str, np.ndarray | str] = {"theta_arcmin": theta_meas, "blind_id": blind_stamp["BLIND_ID"]}
    splits_meta: dict[str, dict] = {}
    for sname, pm in pix_split_masks.items():
        ml = keep_l_rec & pm[idx_5b]
        mr = keep_r_rec & pm[ran_idx_5b]
        ms = in_s_5b & pm[idx_s_safe]

        scats = build_src_cats(ms)
        xp_raw, xm_raw = measure_cs_10(scats, tc_gg_split)
        xp_bl = xp_raw + shift_xip
        xm_bl = xm_raw + shift_xim
        del xp_raw, xm_raw

        rc = treecorr.Catalog(ra=ran_ra[mr], dec=ran_dec[mr], ra_units="deg", dec_units="deg")
        rr = treecorr.NNCorrelation(**tc_nn_sp)
        rr.process(rc)
        rgs = []
        for j in range(4):
            rg = treecorr.NGCorrelation(**tc_ng_sp)
            rg.process(rc, scats[j])
            rgs.append(rg)

        w_s_arr = measure_w_for_weights(ra_5b[ml], dec_5b[ml], bin_5b[ml], idx_5b[ml], w_mlp_rec, rc, rr, tc_nn_sp, nb)
        gt_raw, gx_s, boost_s = measure_gt_gx_boost(
            ra_5b[ml], dec_5b[ml], bin_5b[ml], idx_5b[ml], w_mlp_rec, scats, rgs, float(mr.sum()), tc_ng_sp, nb
        )
        gt_bl = gt_raw + shift_gt
        del gt_raw, scats, rc, rr, rgs
        gc.collect()

        area_s = area_5b * float(mr.sum() / len(ran_ra))
        n_bar_s = [float((bin_5b[ml] == k).sum() / (area_s * 3600.0)) for k in range(5)]
        splits_npz[f"{sname}_xi_p"] = xp_bl
        splits_npz[f"{sname}_xi_m"] = xm_bl
        splits_npz[f"{sname}_gt"] = gt_bl
        splits_npz[f"{sname}_w"] = w_s_arr
        splits_npz[f"{sname}_gx"] = gx_s
        splits_npz[f"{sname}_boost"] = boost_s
        splits_meta[sname] = {
            "area_eff_deg2": round(area_s, 2),
            "n_lens_total": int(ml.sum()),
            "n_sources_total": int(ms.sum()),
            "n_bar_arcmin2": [round(x, 5) for x in n_bar_s],
        }
        log(f"  [Split {sname:14s}] area={area_s:.1f} deg^2, N_lens={int(ml.sum()):,}, N_src={int(ms.sum()):,}", t0)

    del shift_xip, shift_xim, shift_gt
    np.savez_compressed(DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.npz", **splits_npz)
    (DATA_DIR / "unions_3x2pt_frostz_w6_splits_blinded.stamp.json").write_text(json.dumps(blind_stamp, indent=2))

    summary_meta = {
        "blind_id": blind_stamp["BLIND_ID"],
        "blind_sha256": blind_stamp["BLIND_SHA256"],
        "area_clean_5b_deg2": round(area_5b, 2),
        "burst5b_retention_on_clean_5b": {
            "tier2_spikes_only": {
                "area_kept_pct": round(100.0 * f_area_sp, 3),
                "area_lost_pct": round(100.0 * (1.0 - f_area_sp), 3),
                "lens_kept_pct": round(100.0 * f_lens_sp, 3),
                "lens_lost_pct": round(100.0 * (1.0 - f_lens_sp), 3),
                "local_underdensity_pct": round(100.0 * ((1.0 - f_lens_sp) / max(1.0 - f_area_sp, 1e-6) - 1.0), 2),
            },
            "ghost_ring_g8": {
                "area_kept_pct": round(100.0 * f_area_gh, 3),
                "area_lost_pct": round(100.0 * (1.0 - f_area_gh), 3),
                "lens_kept_pct": round(100.0 * f_lens_gh, 3),
                "lens_lost_pct": round(100.0 * (1.0 - f_lens_gh), 3),
            },
            "tier2_recommended": {
                "area_kept_pct": round(100.0 * f_area_rec, 3),
                "area_lost_pct": round(100.0 * (1.0 - f_area_rec), 3),
                "lens_kept_pct": round(100.0 * f_lens_rec, 3),
                "lens_lost_pct": round(100.0 * (1.0 - f_lens_rec), 3),
            },
        },
        "wsys_mlp_diag": {"b5b_spikes": diag_sp, "b5b_rec": diag_rec},
        "variants": {"b5b_spikes": meta_sp, "b5b_rec": meta_rec},
        "splits_medians": {"dec_deg": round(dec_med, 3), "seeing_T": round(seeing_med, 5), "depth_z": round(depth_med, 5)},
        "splits": splits_meta,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave6_bstar_splits_meta.json").write_text(json.dumps(summary_meta, indent=2))
    log(f"Saved wave6_bstar_splits_meta.json & blinded data vectors in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
