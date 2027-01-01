"""Real-data UNIONS v2 sources + LSx v0.92 lenses + DESI DR1 v1.5 joint 3x2pt n(z) calibration driver.

Strictly blind to cosmic-shear cosmology: reads only positions, photometry,
photo-z, shear weights, and spectroscopic reference redshifts (zero galaxy
ellipticities, zero shear 2pt statistics, never touches unions.blind.json).

Run stages in Slurm inside ``sp_validation_cloe_jax.sif``:
    python run_unions_lsx.py prepare --data-root ... --work-dir ...
    python run_unions_lsx.py measure-tracer --tracer LRG --work-dir ... --threads 32
    python run_unions_lsx.py measure-split --split north --work-dir ... --threads 32
    python run_unions_lsx.py run-som --data-root ... --work-dir ... --workers 32
    python run_unions_lsx.py combine --data-root ... --work-dir ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THREEX2PT_DIR = Path(__file__).resolve().parents[1]
if str(THREEX2PT_DIR) not in sys.path:
    sys.path.insert(0, str(THREEX2PT_DIR))

import nz  # noqa: E402
from sp_validation.nz import calibration as sp_cal  # noqa: E402
from sp_validation.nz import ensemble as sp_ens  # noqa: E402

# Measured count-magnification responses c = d ln n / d kappa = 2(alpha - 1)
# LSx v0.92 L1..L5 overlap values from papers/tomographic/3x2pt/magnification/lsx_bin_slopes.json
LSX_MAG_C = np.array([-0.4674, -0.5119, -0.0337, 0.8220, 2.0231], dtype=np.float64)
LSX_BIAS_PRIOR = np.array([1.05, 1.19, 1.37, 1.35, 1.53], dtype=np.float64)
LSX_BIN_EDGES = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55], dtype=np.float64)

# UNIONS v2.0.0 source bins 1..4 weighted count responses from
# papers/tomographic/3x2pt/magnification/unions_size_response.json (all.w.all.c)
UNIONS_SRC_MAG_C = np.array([-1.3304, -0.8144, -0.7701, -0.6658], dtype=np.float64)

LRG_Z_EDGES = np.round(
    np.r_[np.arange(0.40, 0.65, 0.025), np.arange(0.65, 1.1001, 0.05)], 4
)
LRG_SPLIT_Z_EDGES = np.round(np.arange(0.40, 1.1001, 0.05), 4)


def lrg_mag_c(z_edges):
    """Count-magnification response of DESI LRGs in each slice of ``z_edges``: 2.75
    (s ~ 0.95), and 4.1 from z = 1, where the fiber-magnitude limit cuts the sample
    (real LRGs dimmed and selected again: 2.5 to 2.7 at z 0.4 to 1.0, 4.1 above)."""
    return np.where(np.asarray(z_edges)[:-1] >= 0.999, 4.1, 2.75)


# DESI DR1 LSS v1.5 tracer redshift slices & literature magnification responses c = 5s - 2
# Incorporates LRG extension to z = 1.10 (avoiding ELG-only bias on 0.80-1.10) with explicit
# LRG vs ELG overlap check on [0.80, 1.10].
DESI_TRACER_SPECS: dict[str, dict[str, Any]] = {
    "BGS_BRIGHT": dict(
        z_edges=np.round(np.arange(0.05, 0.4001, 0.025), 4),
        nominal_range=(0.05, 0.40),
        mag_c=1.00,  # s ~ 0.60 -> c = 5s - 2 ~ +1.0
    ),
    "LRG": dict(
        z_edges=LRG_Z_EDGES,
        nominal_range=(0.40, 1.10),
        mag_c=lrg_mag_c(LRG_Z_EDGES),
    ),
    "ELG_LOPnotqso": dict(
        z_edges=np.round(np.arange(0.80, 1.6001, 0.05), 4),
        nominal_range=(1.10, 1.60),
        mag_c=0.25,  # s ~ 0.45 -> c = 5s - 2 ~ +0.25
    ),
    "QSO": dict(
        z_edges=np.round(np.arange(1.60, 2.8001, 0.20), 4),
        nominal_range=(1.60, 2.80),
        mag_c=-0.50,  # s ~ 0.30 -> c = 5s - 2 ~ -0.50
    ),
}
DESI_OVERLAPS = [("LRG", "ELG_LOPnotqso", 0.80, 1.10)]
# DESI gives fibers to LRGs before ELGs, so ELGs are missing within a few arcminutes of
# an LRG. LRGs cluster, so around galaxies at LRG redshifts the loss persists beyond
# 3 Mpc/h at a third of the signal: ELGs check the fits but the source fits leave them out.
TRACER_ANNULI = {"ELG_LOPnotqso": (3.0, 10.0)}

# Coarse slice grid for fast high-S/N split stability checks
SPLIT_TRACER_SPECS: dict[str, dict[str, Any]] = {
    "BGS_BRIGHT": dict(
        z_edges=np.round(np.arange(0.05, 0.4001, 0.05), 4),
        nominal_range=(0.05, 0.40),
        mag_c=1.00,
    ),
    "LRG": dict(
        z_edges=LRG_SPLIT_Z_EDGES,
        nominal_range=(0.40, 1.10),
        mag_c=lrg_mag_c(LRG_SPLIT_Z_EDGES),
    ),
    "ELG_LOPnotqso": dict(
        z_edges=np.round(np.arange(1.10, 1.6001, 0.10), 4),
        nominal_range=(1.10, 1.60),
        mag_c=0.25,
    ),
}

# Alternative EGS surveys (>= 100 spectra) for spectroscopic selection systematic
ALT_EGS_SURVEYS = (
    "deep2_final",
    "deep3_final",
    "DESI_dr1_iron",
    "NED",
    "SIMBAD",
    "herschel_help",
    "SPITZER_DATAFUSION",
    "HETDEX_PSC_PDR1_V1.5",
    "SDSS_QSO",
    "c3r2_dr2",
    "rcsed_final",
    "SDSS_BHM_v6_2_1",
    "candels_v2",
)


def _read_desi_fits(
    desi_dir: Path, tracer: str, kind: str, n_random: int = 2
) -> dict[str, np.ndarray]:
    """Read DESI DR1 v1.5 clustering FITS (both NGC and SGC caps)."""
    import fitsio

    names = (
        ["clustering.dat"]
        if kind == "dat"
        else [f"{i}_clustering.ran" for i in range(n_random)]
    )
    cols = ["RA", "DEC", "Z", "WEIGHT", "PHOTSYS", "NTILE"]
    chunks = []
    for cap in ("NGC", "SGC"):
        for nm in names:
            p = desi_dir / f"{tracer}_{cap}_{nm}.fits"
            chunks.append(fitsio.read(str(p), columns=cols))
    arr = np.concatenate(chunks)
    photsys = np.char.strip(arr["PHOTSYS"].astype(str))
    is_north = (photsys == "N").astype(np.int8)
    return dict(
        ra=arr["RA"].astype(np.float64),
        dec=arr["DEC"].astype(np.float64),
        z=arr["Z"].astype(np.float64),
        w=arr["WEIGHT"].astype(np.float64),
        is_north=is_north,
        ntile=arr["NTILE"].astype(np.int16),
    )


def _region_normalised_weights(
    w: np.ndarray,
    region: np.ndarray,
    bins: np.ndarray,
    ran_region: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Divide each lens bin's weights by its per-region relative density (matching 3x2pt config)."""
    w_out = w.astype(np.float64).copy()
    ran_counts = np.bincount(np.clip(ran_region, 0, 2), minlength=3).astype(np.float64)
    ran_frac = ran_counts / np.maximum(ran_counts.sum(), 1.0)
    report: dict[str, Any] = dict(
        random_region_fractions=ran_frac.tolist(), per_bin_rel_density={}
    )
    for b in range(1, int(bins.max()) + 1):
        sel = bins == b
        rel = {}
        tot_w = float(w_out[sel].sum())
        for r_id in range(3):
            if ran_frac[r_id] <= 0:
                continue
            rm = sel & (region == r_id)
            if not np.any(rm):
                continue
            r_w = float(w_out[rm].sum())
            rel_dens = (r_w / max(tot_w, 1e-30)) / ran_frac[r_id]
            w_out[rm] /= rel_dens
            rel[str(r_id)] = round(float(rel_dens), 5)
        report["per_bin_rel_density"][f"g{b - 1}"] = rel
    return w_out, report


def cmd_prepare(args: argparse.Namespace) -> None:
    """Cut UNIONS sources, LSx lenses, and DESI DR1 tracers to overlap + build patches and split maps."""
    import healpy as hp

    t0 = time.time()
    data_root = Path(args.data_root)
    prep_dir = Path(args.work_dir) / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)

    tw_dir = data_root / "tomo-weight"
    lsx_dir = data_root / "lsx"
    desi_dir = data_root / "desi-dr1-v1.5"

    print("[prepare] Loading UNIONS v2 tomo-weight arrays (memmap)...", flush=True)
    ra_s = np.load(tw_dir / "ra.npy", mmap_mode="r")
    dec_s = np.load(tw_dir / "dec.npy", mmap_mode="r")
    w_s = np.load(tw_dir / "w.npy", mmap_mode="r")
    tom_s = np.load(tw_dir / "tom_bin.npy", mmap_mode="r")
    state_s = np.load(tw_dir / "state.npy", mmap_mode="r")

    # 1. Build nside=1024 UNIONS tomographic footprint + nside=64 seeing/depth split maps in chunks
    nside_foot = 1024
    nside_split = 64
    npix_foot = hp.nside2npix(nside_foot)
    npix_split = hp.nside2npix(nside_split)
    foot_counts = np.zeros(npix_foot, dtype=np.int64)
    split_w_sum = np.zeros(npix_split, dtype=np.float64)
    split_n_sum = np.zeros(npix_split, dtype=np.int64)
    split_all5_sum = np.zeros(npix_split, dtype=np.int64)
    split_tot_sum = np.zeros(npix_split, dtype=np.int64)

    n_total = len(ra_s)
    chunk = 10_000_000
    for s in range(0, n_total, chunk):
        e = min(s + chunk, n_total)
        ra_c = np.asarray(ra_s[s:e], dtype=np.float64)
        dec_c = np.asarray(dec_s[s:e], dtype=np.float64)
        w_c = np.asarray(w_s[s:e], dtype=np.float64)
        tom_c = np.asarray(tom_s[s:e], dtype=np.int8)
        st_c = np.asarray(state_s[s:e])

        # All-5-band detection fraction (state == 2 in u,g,r,i,z)
        all5 = (st_c == 2).all(axis=1)
        pix64_all = hp.ang2pix(nside_split, ra_c, dec_c, lonlat=True)
        split_tot_sum += np.bincount(pix64_all, minlength=npix_split)
        split_all5_sum += np.bincount(
            pix64_all, weights=all5.astype(np.int64), minlength=npix_split
        ).astype(np.int64)

        m_gold = (tom_c > 0) & (w_c > 0)
        if np.any(m_gold):
            pix1024 = hp.ang2pix(nside_foot, ra_c[m_gold], dec_c[m_gold], lonlat=True)
            foot_counts += np.bincount(pix1024, minlength=npix_foot)
            p64_g = pix64_all[m_gold]
            split_w_sum += np.bincount(p64_g, weights=w_c[m_gold], minlength=npix_split)
            split_n_sum += np.bincount(p64_g, minlength=npix_split)

    foot_mask = foot_counts > 0
    unions_area_deg2 = float(
        np.count_nonzero(foot_mask) * hp.nside2pixarea(nside_foot, degrees=True)
    )
    print(
        f"[prepare] UNIONS tomographic footprint (nside=1024): {unions_area_deg2:.1f} deg^2",
        flush=True,
    )

    # 2. Cut DESI DR1 v1.5 tracers to UNIONS footprint + build DESI random mask
    nside_src = 256
    desi_coarse = np.zeros(hp.nside2npix(nside_src), dtype=bool)
    desi_fine = np.zeros(npix_foot, dtype=bool)
    desi_summary: dict[str, Any] = {}

    for tracer in DESI_TRACER_SPECS:
        print(f"[prepare] Reading and cutting DESI {tracer}...", flush=True)
        dat = _read_desi_fits(desi_dir, tracer, "dat", n_random=2)
        ran = _read_desi_fits(desi_dir, tracer, "ran", n_random=2)
        desi_coarse[hp.ang2pix(nside_src, ran["ra"], ran["dec"], lonlat=True)] = True
        desi_fine[hp.ang2pix(nside_foot, ran["ra"], ran["dec"], lonlat=True)] = True

        md = foot_mask[hp.ang2pix(nside_foot, dat["ra"], dat["dec"], lonlat=True)]
        mr = foot_mask[hp.ang2pix(nside_foot, ran["ra"], ran["dec"], lonlat=True)]
        dat_cut = {k: v[md] for k, v in dat.items()}
        ran_cut = {k: v[mr] for k, v in ran.items()}
        np.savez(
            prep_dir / f"desi_{tracer}.npz",
            ra=dat_cut["ra"],
            dec=dat_cut["dec"],
            z=dat_cut["z"],
            w=dat_cut["w"],
            is_north=dat_cut["is_north"],
            ntile=dat_cut["ntile"],
            ran_ra=ran_cut["ra"],
            ran_dec=ran_cut["dec"],
            ran_z=ran_cut["z"],
            ran_w=ran_cut["w"],
            ran_is_north=ran_cut["is_north"],
            ran_ntile=ran_cut["ntile"],
        )
        desi_summary[tracer] = dict(
            n_dat=int(len(dat_cut["ra"])),
            n_ran=int(len(ran_cut["ra"])),
            north_frac=float(dat_cut["is_north"].mean())
            if len(dat_cut["is_north"])
            else 0.0,
        )
        print(
            f"  -> {tracer}: {len(dat_cut['ra']):,} data, {len(ran_cut['ra']):,} randoms",
            flush=True,
        )

    overlap_pix = np.flatnonzero(foot_mask & desi_fine)
    overlap_deg2 = float(len(overlap_pix) * hp.nside2pixarea(nside_foot, degrees=True))
    print(f"[prepare] UNIONS x DESI DR1 overlap: {overlap_deg2:.1f} deg^2", flush=True)

    # 3. Shared 100 k-means jackknife patches on the overlap pixels
    ra_pix, dec_pix = hp.pix2ang(nside_foot, overlap_pix, lonlat=True)
    patch_centers = nz.build_patch_centers(ra_pix, dec_pix, args.n_patches, seed=1)
    np.savez(prep_dir / "patch_centers.npz", centers=patch_centers)

    # 4. Build sky-quality split maps on occupied nside=64 pixels inside overlap
    overlap_64 = np.zeros(npix_split, dtype=bool)
    p64_ov = hp.ang2pix(nside_split, ra_pix, dec_pix, lonlat=True)
    overlap_64[p64_ov] = True
    mean_w_map = np.divide(
        split_w_sum,
        split_n_sum,
        out=np.full(npix_split, np.nan),
        where=split_n_sum > 50,
    )
    comp5_map = np.divide(
        split_all5_sum,
        split_tot_sum,
        out=np.full(npix_split, np.nan),
        where=split_tot_sum > 100,
    )

    # True r-band 5-sigma depth map (maglim_r) at nside=64 from 4.24M cal.parquet objects
    cal_pq_path = tw_dir / "cal.parquet"
    maglim_map = np.full(npix_split, np.nan, dtype=np.float64)
    if cal_pq_path.exists():
        import pyarrow.parquet as pq

        ctbl = pq.read_table(cal_pq_path, columns=["ra", "dec", "maglim_r"])
        cra = ctbl["ra"].to_numpy()
        cdec = ctbl["dec"].to_numpy()
        cml = ctbl["maglim_r"].to_numpy().astype(np.float64)
        ok_ml = (
            np.isfinite(cra)
            & np.isfinite(cdec)
            & np.isfinite(cml)
            & (cml > 20)
            & (cml < 30)
        )
        p64_c = hp.ang2pix(nside_split, cra[ok_ml], cdec[ok_ml], lonlat=True)
        ml_sum = np.bincount(p64_c, weights=cml[ok_ml], minlength=npix_split)
        ml_cnt = np.bincount(p64_c, minlength=npix_split)
        maglim_map = np.divide(
            ml_sum, ml_cnt, out=np.full(npix_split, np.nan), where=ml_cnt >= 5
        )

    valid_w = overlap_64 & np.isfinite(mean_w_map)
    valid_c = overlap_64 & np.isfinite(maglim_map)
    med_w = float(np.nanmedian(mean_w_map[valid_w]))
    med_comp5 = float(np.nanmedian(comp5_map[overlap_64 & np.isfinite(comp5_map)]))
    med_maglim_r = (
        float(np.nanmedian(maglim_map[valid_c])) if np.any(valid_c) else float("nan")
    )
    sharp_seeing_64 = valid_w & (mean_w_map >= med_w)
    # Use true r-band 5-sigma maglim_r where available, falling back to 5-band completeness
    deep_5band_64 = np.where(
        valid_c,
        maglim_map >= med_maglim_r,
        overlap_64 & np.isfinite(comp5_map) & (comp5_map >= med_comp5),
    )

    # North/South map at nside=64 from DESI LRG randoms PHOTSYS (fallback Dec > 32.375)
    lrg_p = np.load(prep_dir / "desi_LRG.npz")
    p64_lrg = hp.ang2pix(nside_split, lrg_p["ran_ra"], lrg_p["ran_dec"], lonlat=True)
    n_cnt = np.bincount(
        p64_lrg, weights=lrg_p["ran_is_north"].astype(float), minlength=npix_split
    )
    t_cnt = np.bincount(p64_lrg, minlength=npix_split)
    _, dec64 = hp.pix2ang(nside_split, np.arange(npix_split), lonlat=True)
    north_64 = np.where(
        t_cnt > 0, (n_cnt / np.maximum(t_cnt, 1)) >= 0.5, dec64 > 32.375
    )

    np.savez_compressed(
        prep_dir / "split_maps_nside64.npz",
        nside=nside_split,
        overlap=overlap_64,
        mean_w=mean_w_map,
        comp5=comp5_map,
        median_w=med_w,
        median_comp5=med_comp5,
        sharp_seeing=sharp_seeing_64,
        deep_5band=deep_5band_64,
        north=north_64,
    )

    # 5. Extract UNIONS gold sources inside DESI overlap
    print("[prepare] Extracting UNIONS v2 gold sources in DESI overlap...", flush=True)
    ra_out, dec_out, w_out, bin_out = [], [], [], []
    for s in range(0, n_total, chunk):
        e = min(s + chunk, n_total)
        tom_c = np.asarray(tom_s[s:e], dtype=np.int8)
        w_c = np.asarray(w_s[s:e], dtype=np.float32)
        m = (tom_c > 0) & (w_c > 0)
        if not np.any(m):
            continue
        ra_c = np.asarray(ra_s[s:e], dtype=np.float64)[m]
        dec_c = np.asarray(dec_s[s:e], dtype=np.float64)[m]
        in_d = desi_coarse[hp.ang2pix(nside_src, ra_c, dec_c, lonlat=True)]
        ra_out.append(ra_c[in_d])
        dec_out.append(dec_c[in_d])
        w_out.append(w_c[m][in_d])
        bin_out.append(tom_c[m][in_d])

    src_ra = np.concatenate(ra_out)
    src_dec = np.concatenate(dec_out)
    src_w = np.concatenate(w_out)
    src_bin = np.concatenate(bin_out)
    np.savez(prep_dir / "sources.npz", ra=src_ra, dec=src_dec, w=src_w, bin=src_bin)
    print(
        f"  -> UNIONS gold sources in DESI overlap: {len(src_ra):,} (bins {np.bincount(src_bin)[1:].tolist()})",
        flush=True,
    )

    # Uniform randoms on the exact UNIONS tomographic footprint (for source LS vs DP cross-check)
    rng = np.random.default_rng(2026)
    n_src_ran = 15_000_000
    # Draw uniform random points inside occupied overlap nside=1024 pixels with sub-pixel jitter
    pix_draw = rng.choice(overlap_pix, size=n_src_ran, replace=True)
    # Vectorized jitter inside pixel via nside=16384 subpixels
    nest_1024 = hp.ring2nest(nside_foot, pix_draw)
    sub = rng.integers(0, 256, size=n_src_ran)
    nest_16k = nest_1024 * 256 + sub
    sr_ra, sr_dec = hp.pix2ang(nside_foot * 16, nest_16k, nest=True, lonlat=True)
    np.savez(
        prep_dir / "source_randoms.npz",
        ra=sr_ra.astype(np.float64),
        dec=sr_dec.astype(np.float64),
        w=np.ones(n_src_ran, dtype=np.float32),
    )

    # 6. Prepare LSx v0.92 lenses + randoms (cut to DESI overlap, region-normalised weights)
    print("[prepare] Preparing LSx v0.92 lenses & randoms...", flush=True)
    lsx = np.load(lsx_dir / "lens.npz")
    lran = np.load(lsx_dir / "randoms.npz")
    in_d_l = desi_coarse[hp.ang2pix(nside_src, lsx["ra"], lsx["dec"], lonlat=True)]
    in_d_lr = desi_coarse[hp.ang2pix(nside_src, lran["ra"], lran["dec"], lonlat=True)]

    l_shell = lsx["shell"][in_d_l].astype(np.int8)
    l_bin = np.where((l_shell >= 0) & (l_shell < 10), l_shell // 2 + 1, 0).astype(
        np.int8
    )
    l_reg = lsx["region"][in_d_l].astype(np.int8)
    lr_reg = lran["region"][in_d_lr].astype(np.int8)
    l_w_raw = lsx["w"][in_d_l].astype(np.float64)
    l_w_reg, reg_report = _region_normalised_weights(l_w_raw, l_reg, l_bin, lr_reg)

    np.savez(
        prep_dir / "lenses.npz",
        ra=lsx["ra"][in_d_l].astype(np.float64),
        dec=lsx["dec"][in_d_l].astype(np.float64),
        w=l_w_reg.astype(np.float32),
        w_raw=l_w_raw.astype(np.float32),
        z_phot=lsx["z_est"][in_d_l].astype(np.float32),
        z16=lsx["z16"][in_d_l].astype(np.float32),
        z84=lsx["z84"][in_d_l].astype(np.float32),
        region=l_reg,
        bin=l_bin,
        shell=l_shell,
        mag_r=lsx["mag_r"][in_d_l].astype(np.float32),
    )
    np.savez(
        prep_dir / "lens_randoms.npz",
        ra=lran["ra"][in_d_lr].astype(np.float64),
        dec=lran["dec"][in_d_lr].astype(np.float64),
        w=np.ones(int(np.count_nonzero(in_d_lr)), dtype=np.float32),
        region=lr_reg,
    )

    summary = dict(
        unions_area_deg2=unions_area_deg2,
        unions_desi_overlap_deg2=overlap_deg2,
        n_patches=args.n_patches,
        sources_in_overlap=int(len(src_ra)),
        sources_per_bin=np.bincount(src_bin)[1:].tolist(),
        lenses_in_overlap=int(len(l_bin)),
        lenses_per_bin=np.bincount(l_bin)[1:].tolist(),
        lens_randoms_in_overlap=int(np.count_nonzero(in_d_lr)),
        desi=desi_summary,
        split_medians=dict(
            mean_shear_weight=med_w,
            five_band_completeness=med_comp5,
            maglim_r_5sigma=med_maglim_r,
            north_area_deg2=float(
                np.count_nonzero(overlap_64 & north_64)
                * hp.nside2pixarea(nside_split, degrees=True)
            ),
            south_area_deg2=float(
                np.count_nonzero(overlap_64 & (~north_64))
                * hp.nside2pixarea(nside_split, degrees=True)
            ),
        ),
        lens_region_normalisation=reg_report,
        elapsed_s=round(time.time() - t0, 1),
    )
    (prep_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[prepare] Done in {summary['elapsed_s']}s -> {prep_dir}", flush=True)


def _load_prepared_unknowns(
    prep_dir: Path, *, use_source_ls: bool = False, use_raw_lens_w: bool = False
) -> dict[str, dict[str, Any]]:
    lns = np.load(prep_dir / "lenses.npz")
    lran = np.load(prep_dir / "lens_randoms.npz")
    src = np.load(prep_dir / "sources.npz")
    lens_rand = dict(ra=lran["ra"], dec=lran["dec"], w=lran["w"])
    src_rand = None
    if use_source_ls:
        sr = np.load(prep_dir / "source_randoms.npz")
        src_rand = dict(ra=sr["ra"], dec=sr["dec"], w=sr["w"])

    lw = lns["w_raw"] if use_raw_lens_w else lns["w"]
    unknowns: dict[str, dict[str, Any]] = {}
    for k in range(1, int(lns["bin"].max()) + 1):
        m = lns["bin"] == k
        unknowns[f"g{k - 1}"] = dict(
            ra=lns["ra"][m],
            dec=lns["dec"][m],
            w=lw[m],
            randoms=lens_rand,
            randoms_group="lsx_rand",
        )
    for k in range(1, int(src["bin"].max()) + 1):
        m = src["bin"] == k
        entry: dict[str, Any] = dict(ra=src["ra"][m], dec=src["dec"][m], w=src["w"][m])
        if src_rand is not None:
            entry["randoms"] = src_rand
            entry["randoms_group"] = "src_rand"
        unknowns[f"l{k - 1}"] = entry
    return unknowns


def cmd_measure_tracer(args: argparse.Namespace) -> None:
    """Measure multi-scale auto & cross pairs for one DESI tracer across all 5 lens + 4 source bins."""
    t0 = time.time()
    work_dir = Path(args.work_dir)
    prep_dir = work_dir / "prepared"
    res_dir = work_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    tracer = args.tracer
    spec = DESI_TRACER_SPECS[tracer]
    d = np.load(prep_dir / f"desi_{tracer}.npz")
    centers = np.load(prep_dir / "patch_centers.npz")["centers"]
    cosmo = nz.make_cosmology()

    ref = nz.ReferenceTracer(
        name=tracer,
        ra=d["ra"],
        dec=d["dec"],
        z=d["z"],
        w=d["w"],
        ran_ra=d["ran_ra"],
        ran_dec=d["ran_dec"],
        ran_z=d["ran_z"],
        ran_w=d["ran_w"],
        z_edges=spec["z_edges"],
        nominal_range=spec["nominal_range"],
        mag_c=spec["mag_c"],
    )
    unknowns = _load_prepared_unknowns(prep_dir, use_source_ls=False)
    cfg = nz.ClusteringConfig(
        bin_slop=args.bin_slop,
        n_patches=len(centers),
        threads=args.threads,
    )
    if not args.skip_main:
        print(
            f"[measure-tracer] {tracer}: {len(ref.z_edges) - 1} slices x {len(unknowns)} bins, {args.threads} threads...",
            flush=True,
        )
        raw = nz.correlate_tracer(ref, unknowns, centers, cfg, cosmo=cosmo)
        raw.save(res_dir / f"raw_pairs_{tracer}.npz")
        print(
            f"[measure-tracer] Saved raw_pairs_{tracer}.npz in {time.time() - t0:.1f}s",
            flush=True,
        )

    # Known-answer tracer gate on BGS_BRIGHT and LRG
    if args.run_gate and tracer in ("BGS_BRIGHT", "LRG"):
        tg = time.time()
        gate_res = nz.known_answer_tracer_gate(ref, centers, cfg, cosmo=cosmo)
        (res_dir / f"gate_{tracer}.json").write_text(
            json.dumps(gate_res, indent=2) + "\n"
        )
        print(
            f"[gate] {tracer}: mean_z={gate_res['mean_z_est']:.4f} +- {gate_res['mean_z_err']:.4f} "
            f"(truth={gate_res['mean_z_truth']:.4f}, pull={gate_res['mean_z_pull']:+.2f}s, "
            f"chi2={gate_res['chi2']:.1f}/{gate_res['dof']}) in {time.time() - tg:.1f}s",
            flush=True,
        )

    # Optional Landy-Szalay cross-check on UNIONS sources (l0..l3) for LRG & BGS_BRIGHT
    if args.run_source_ls and tracer in ("BGS_BRIGHT", "LRG"):
        tl = time.time()
        src_u = {
            k: v
            for k, v in _load_prepared_unknowns(prep_dir, use_source_ls=True).items()
            if k.startswith("l")
        }
        raw_ls = nz.correlate_tracer(ref, src_u, centers, cfg, cosmo=cosmo)
        raw_ls.save(res_dir / f"raw_pairs_{tracer}_srcLS.npz")
        print(
            f"[src-LS] Saved raw_pairs_{tracer}_srcLS.npz in {time.time() - tl:.1f}s",
            flush=True,
        )

    # Optional DESI spectroscopic completeness check (unweighted w=1 & NTILE>=3 vs NTILE<=2) on LRG
    if args.run_completeness and tracer == "LRG":
        for tag, mask_fn, unw in [
            ("unweighted", lambda arr: np.ones(len(arr["z"]), bool), True),
            ("ntile_high", lambda arr: arr["ntile"] >= 3, False),
            ("ntile_low", lambda arr: arr["ntile"] <= 2, False),
        ]:
            md = mask_fn(d)
            mr = mask_fn(dict(z=d["ran_z"], ntile=d["ran_ntile"]))
            if np.count_nonzero(md) < 10_000 or np.count_nonzero(mr) < 20_000:
                continue
            ref_c = nz.ReferenceTracer(
                name=f"LRG_{tag}",
                ra=d["ra"][md],
                dec=d["dec"][md],
                z=d["z"][md],
                w=np.ones(int(np.count_nonzero(md))) if unw else d["w"][md],
                ran_ra=d["ran_ra"][mr],
                ran_dec=d["ran_dec"][mr],
                ran_z=d["ran_z"][mr],
                ran_w=np.ones(int(np.count_nonzero(mr))) if unw else d["ran_w"][mr],
                z_edges=LRG_SPLIT_Z_EDGES,
                nominal_range=(0.40, 1.10),
                mag_c=lrg_mag_c(LRG_SPLIT_Z_EDGES),
            )
            raw_c = nz.correlate_tracer(ref_c, unknowns, centers, cfg, cosmo=cosmo)
            raw_c.save(res_dir / f"raw_pairs_LRG_{tag}.npz")
            print(f"[completeness] Saved raw_pairs_LRG_{tag}.npz", flush=True)


def cmd_measure_split(args: argparse.Namespace) -> None:
    """Run clustering-z for one sky split (North/South, Sharp/Broad seeing, Deep/Shallow depth)."""
    import healpy as hp

    t0 = time.time()
    work_dir = Path(args.work_dir)
    prep_dir = work_dir / "prepared"
    split_dir = work_dir / "splits" / args.split
    split_dir.mkdir(parents=True, exist_ok=True)

    if (split_dir / "meta.json").exists():
        print(
            f"[measure-split] {args.split}: already complete (meta.json present), skipping.",
            flush=True,
        )
        return

    smap = np.load(prep_dir / "split_maps_nside64.npz")
    nside = int(smap["nside"])
    overlap = smap["overlap"]
    split_masks = dict(
        north=overlap & smap["north"],
        south=overlap & (~smap["north"]),
        sharp_seeing=overlap & smap["sharp_seeing"],
        broad_seeing=overlap & (~smap["sharp_seeing"]),
        deep_5band=overlap & smap["deep_5band"],
        shallow_5band=overlap & (~smap["deep_5band"]),
    )
    if args.split not in split_masks:
        raise ValueError(
            f"Unknown split '{args.split}'; choices: {sorted(split_masks)}"
        )
    mask64 = split_masks[args.split]
    area_deg2 = float(np.count_nonzero(mask64) * hp.nside2pixarea(nside, degrees=True))

    def _in_split(ra, dec):
        return mask64[hp.ang2pix(nside, ra, dec, lonlat=True)]

    # Build or reuse dedicated k-means patches inside this sky half
    n_patch_split = 40 if args.split == "south" else 60
    pc_path = split_dir / "patch_centers.npz"
    if pc_path.exists():
        centers = np.load(pc_path)["centers"]
        n_patch_split = len(centers)
    else:
        lrg = np.load(prep_dir / "desi_LRG.npz")
        mr_lrg = _in_split(lrg["ran_ra"], lrg["ran_dec"])
        centers = nz.build_patch_centers(
            lrg["ran_ra"][mr_lrg], lrg["ran_dec"][mr_lrg], n_patch_split, seed=11
        )
        np.savez(pc_path, centers=centers)

    # Filter lenses, lens randoms, and sources to this sky half
    lns = np.load(prep_dir / "lenses.npz")
    lran = np.load(prep_dir / "lens_randoms.npz")
    src = np.load(prep_dir / "sources.npz")

    ml = _in_split(lns["ra"], lns["dec"])
    mlr = _in_split(lran["ra"], lran["dec"])
    ms = _in_split(src["ra"], src["dec"])

    lens_rand = dict(ra=lran["ra"][mlr], dec=lran["dec"][mlr], w=lran["w"][mlr])
    unknowns: dict[str, dict[str, Any]] = {}
    for k in range(1, int(lns["bin"].max()) + 1):
        m = ml & (lns["bin"] == k)
        unknowns[f"g{k - 1}"] = dict(
            ra=lns["ra"][m],
            dec=lns["dec"][m],
            w=lns["w"][m],
            randoms=lens_rand,
            randoms_group="lsx_rand",
        )
    for k in range(1, int(src["bin"].max()) + 1):
        m = ms & (src["bin"] == k)
        unknowns[f"l{k - 1}"] = dict(ra=src["ra"][m], dec=src["dec"][m], w=src["w"][m])

    cosmo = nz.make_cosmology()
    cfg = nz.ClusteringConfig(
        bin_slop=args.bin_slop, n_patches=n_patch_split, threads=args.threads
    )

    print(
        f"[measure-split] {args.split}: area={area_deg2:.1f} deg^2, {n_patch_split} patches, "
        f"lenses={np.count_nonzero(ml):,}, sources={np.count_nonzero(ms):,}",
        flush=True,
    )
    for tracer, spec in SPLIT_TRACER_SPECS.items():
        out_p = split_dir / f"raw_pairs_{tracer}.npz"
        if out_p.exists():
            print(f"  -> {args.split}/{tracer} already exists, skipping.", flush=True)
            continue
        d = np.load(prep_dir / f"desi_{tracer}.npz")
        md = _in_split(d["ra"], d["dec"])
        mr = _in_split(d["ran_ra"], d["ran_dec"])
        ref = nz.ReferenceTracer(
            name=tracer,
            ra=d["ra"][md],
            dec=d["dec"][md],
            z=d["z"][md],
            w=d["w"][md],
            ran_ra=d["ran_ra"][mr],
            ran_dec=d["ran_dec"][mr],
            ran_z=d["ran_z"][mr],
            ran_w=d["ran_w"][mr],
            z_edges=spec["z_edges"],
            nominal_range=spec["nominal_range"],
            mag_c=spec["mag_c"],
        )
        raw = nz.correlate_tracer(ref, unknowns, centers, cfg, cosmo=cosmo)
        raw.save(out_p)
        print(f"  -> {args.split}/{tracer} done ({time.time() - t0:.1f}s)", flush=True)

    meta = dict(
        split=args.split,
        area_deg2=area_deg2,
        n_patches=n_patch_split,
        n_lenses=int(np.count_nonzero(ml)),
        n_sources=int(np.count_nonzero(ms)),
        elapsed_s=round(time.time() - t0, 1),
    )
    (split_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def cmd_run_som(args: argparse.Namespace) -> None:
    """Build 3x2pt source SOM n(z) + spec-z selection term + error budget + mag-err sensitivity."""
    import pyarrow.parquet as pq

    t0 = time.time()
    data_root = Path(args.data_root)
    work_dir = Path(args.work_dir)
    som_dir = work_dir / "som"
    som_dir.mkdir(parents=True, exist_ok=True)
    cosmo = nz.make_cosmology()

    z_grid = nz.JointNzConfig().z_grid
    nz_v2_dir = data_root / "nz-v2"
    tw_dir = data_root / "tomo-weight"

    # Load full-survey 191M calibration state from nz-v2 (or retrain from scratch if sources.npz present!)
    sources_full_path = nz_v2_dir / "inputs" / "sources.npz"
    cal_full_path = nz_v2_dir / "inputs" / "calibrators.npz"

    print(
        "[run-som] Building multi-survey alternative EGS calibrator shift from cal.parquet...",
        flush=True,
    )
    som_model = dict(np.load(nz_v2_dir / "som_model.npz"))
    cal_arr = dict(np.load(nz_v2_dir / "calibration_arrays.npz"))
    ens_inp = dict(np.load(nz_v2_dir / "ensemble_inputs.npz"))
    cal_orig = dict(np.load(cal_full_path, allow_pickle=True))

    som_grid = cal_arr["grid"].astype(np.float64)
    edges = cal_arr["edges"].astype(np.float64)
    gold = cal_arr["gold"].astype(bool)

    # Check cal.parquet columns & construct alternative EGS multi-survey calibrator shift
    alt_sel_shift = None
    alt_summary: dict[str, Any] = {}
    cal_pq_path = tw_dir / "cal.parquet"
    if cal_pq_path.exists():
        tbl = pq.read_table(cal_pq_path)
        cols = set(tbl.column_names)
        print(f"  cal.parquet rows={len(tbl):,}, cols={sorted(cols)}", flush=True)
        # Try matching standard columns in cal.parquet for EGS multi-survey selection shift
        ra_col = next((c for c in ("ra", "RA", "ALPHA_J2000") if c in cols), None)
        dec_col = next(
            (c for c in ("dec", "Dec", "DEC", "DELTA_J2000") if c in cols), None
        )
        z_col = next((c for c in ("z", "z_spec", "Z_SPEC", "Z") if c in cols), None)
        pz_col = next((c for c in ("photoz", "Z_B", "z_b") if c in cols), None)
        sv_col = next((c for c in ("survey", "SURVEY", "ref") if c in cols), None)
        mag_cols = [
            next((c for c in (f"mag_{b}", f"MAG_GAAP_{b}", f"{b}") if c in cols), None)
            for b in ("u", "g", "r", "i", "z")
        ]
        if all(x is not None for x in [ra_col, dec_col, z_col, pz_col, sv_col]) and all(
            mag_cols
        ):
            ra_c = tbl[ra_col].to_numpy()
            dec_c = tbl[dec_col].to_numpy()
            z_c = tbl[z_col].to_numpy().astype(np.float64)
            pz_c = tbl[pz_col].to_numpy().astype(np.float64)
            sv_c = tbl[sv_col].to_numpy().astype(str)
            mag_c = np.column_stack(
                [tbl[c].to_numpy().astype(np.float64) for c in mag_cols]
            )
            # Also check z2 fallback
            z2_col = next(
                (c for c in ("mag_z2", "MAG_GAAP_z2", "z2") if c in cols), None
            )
            if z2_col is not None:
                mag_c = np.column_stack(
                    [mag_c, tbl[z2_col].to_numpy().astype(np.float64)]
                )
            m5, ok = sp_cal.z_magnitudes(mag_c, -0.1104888916015625, use_z2=True)
            det5 = sp_cal.detected(m5).all(axis=1)
            in_egs = (
                (ra_c >= 213.0) & (ra_c <= 217.0) & (dec_c >= 51.5) & (dec_c <= 54.0)
            )
            in_srv = np.isin(sv_c, ALT_EGS_SURVEYS)
            keep_alt = (
                in_egs
                & in_srv
                & det5
                & np.isfinite(z_c)
                & (z_c >= 0.002)
                & (z_c <= som_grid[-1])
                & np.isfinite(pz_c)
            )
            if np.count_nonzero(keep_alt) > 5000:
                _, alt_cell = sp_cal.assign(
                    m5[keep_alt], som_model, workers=args.workers
                )
                alt_grp = som_model["group_map"][alt_cell]
                alt_sel_shift = sp_ens.selection_shift(
                    z_c[keep_alt],
                    pz_c[keep_alt],
                    alt_grp,
                    edges,
                    ens_inp["source_weight"] * gold,
                    som_grid,
                    cal_arr["bin_hists"],
                )
                alt_means = np.trapezoid(
                    (cal_arr["bin_hists"] + alt_sel_shift) * som_grid[None, :],
                    som_grid,
                    axis=-1,
                )
                fid_means = np.trapezoid(
                    cal_arr["bin_hists"] * som_grid[None, :], som_grid, axis=-1
                )
                alt_summary = dict(
                    n_alt_egs=int(np.count_nonzero(keep_alt)),
                    n_fid_egs=int(len(cal_arr["z"])),
                    fid_mean_z=fid_means.tolist(),
                    alt_mean_z=alt_means.tolist(),
                    shift_alt_minus_fid=(alt_means - fid_means).tolist(),
                )
                print(
                    f"  -> Alt EGS spec-z ({alt_summary['n_alt_egs']:,} vs {alt_summary['n_fid_egs']:,}): shifts = {np.round(alt_means - fid_means, 4)}",
                    flush=True,
                )

            # Also check ALL-SKY non-EGS DESI+SDSS+other calibrators for wide-field comparison
            keep_all = (
                (~in_egs)
                & det5
                & np.isfinite(z_c)
                & (z_c >= 0.002)
                & (z_c <= som_grid[-1])
                & np.isfinite(pz_c)
            )
            if np.count_nonzero(keep_all) > 5000:
                _, wf_cell = sp_cal.assign(
                    m5[keep_all], som_model, workers=args.workers
                )
                wf_shift = sp_ens.selection_shift(
                    z_c[keep_all],
                    pz_c[keep_all],
                    som_model["group_map"][wf_cell],
                    edges,
                    ens_inp["source_weight"] * gold,
                    som_grid,
                    cal_arr["bin_hists"],
                )
                wf_means = np.trapezoid(
                    (cal_arr["bin_hists"] + wf_shift) * som_grid[None, :],
                    som_grid,
                    axis=-1,
                )
                fid_means = np.trapezoid(
                    cal_arr["bin_hists"] * som_grid[None, :], som_grid, axis=-1
                )
                alt_summary["n_wide_non_egs"] = int(np.count_nonzero(keep_all))
                alt_summary["wide_non_egs_mean_z"] = wf_means.tolist()
                alt_summary["wide_minus_fid"] = (wf_means - fid_means).tolist()

    # Build full Calibration object + 2000 correlated realisations + term-by-term error budget!
    cal_state = sp_ens.Calibration(
        z=cal_arr["z"],
        photoz=cal_arr["cal_photoz"],
        group=cal_arr["cal_group"],
        weights=cal_arr["cal_weights"],
        gold=gold,
        edges=edges,
        grid=som_grid,
        source=ens_inp["source_weight"],
        source_photoz=ens_inp["source_photoz"],
        jacobian=ens_inp["catalogue_jacobian"],
        photoz_gradient=ens_inp["cal_photoz_gradient"],
        gold_qc=dict(floor=0.4, nmad_factor=5.0),
        selection=alt_sel_shift,
    )
    som_cfg = nz.SomConfig(n_draws=10_000, workers=args.workers)
    density_cov = sp_ens.density_covariance(
        som_grid, som_cfg.density_field, som_cfg.density_bias, cosmo
    )

    ens_settings: dict[str, Any] = dict(
        draws=som_cfg.n_draws,
        seed=som_cfg.ensemble_seed,
        bootstrap=True,
        zero_points=dict(
            colour_sigma=list(som_cfg.colour_sigma),
            colour_corr=[list(r) for r in som_cfg.colour_corr],
            grey=som_cfg.grey_sigma,
        ),
        z2_offset=som_cfg.z2_offset_sigma,
        specz_failure=som_cfg.specz_failure,
        nmad_factor=list(som_cfg.nmad_factor_range),
    )
    if alt_sel_shift is not None:
        ens_settings["specz_selection"] = dict(scale=som_cfg.specz_selection_scale)

    ens_diag: dict[str, Any] = {}
    real_native, raw_native = sp_ens.realisations(
        cal_state, ens_settings, density=density_cov, diagnostics=ens_diag
    )

    # Term-by-term error budget breakdown
    term_budget: dict[str, list[float]] = {}
    for tname, tcfg, tdens in [
        ("bootstrap_shot_noise", dict(draws=600, seed=11, bootstrap=True), None),
        ("lss_density", dict(draws=600, seed=12), density_cov),
        (
            "zero_points",
            dict(draws=600, seed=13, zero_points=ens_settings["zero_points"]),
            None,
        ),
        (
            "z2_offset",
            dict(draws=600, seed=14, z2_offset=som_cfg.z2_offset_sigma),
            None,
        ),
        (
            "specz_failure",
            dict(draws=600, seed=15, specz_failure=som_cfg.specz_failure),
            None,
        ),
        (
            "gold_qc_nmad",
            dict(draws=600, seed=16, nmad_factor=list(som_cfg.nmad_factor_range)),
            None,
        ),
    ]:
        tr, _ = sp_ens.realisations(cal_state, tcfg, density=tdens)
        tz = np.trapezoid(tr * som_grid[None, None, :], som_grid, axis=-1)
        term_budget[tname] = tz.std(axis=0).tolist()
    if alt_sel_shift is not None:
        tr, _ = sp_ens.realisations(
            cal_state,
            dict(
                draws=600,
                seed=17,
                specz_selection=dict(scale=som_cfg.specz_selection_scale),
            ),
        )
        tz = np.trapezoid(tr * som_grid[None, None, :], som_grid, axis=-1)
        term_budget["specz_selection"] = tz.std(axis=0).tolist()

    # Cell & group occupancy diagnostics on full 191M sample
    src_cell_w = cal_arr["source_weight_cell"]
    n_cells = len(src_cell_w)
    cal_cell_n = np.bincount(cal_arr["cal_cell"], minlength=n_cells)
    n_groups = int(som_model["group_map"].max()) + 1
    cal_grp_n = np.bincount(cal_arr["cal_group"], minlength=n_groups)
    src_grp_w = ens_inp["source_weight"].sum(axis=0)
    occupancy = dict(
        n_cells=n_cells,
        n_groups=n_groups,
        n_calibrators=int(len(cal_arr["z"])),
        cells_with_sources=int((src_cell_w > 0).sum()),
        cells_with_ge1_cal=int((cal_cell_n >= 1).sum()),
        cells_with_ge5_cal=int((cal_cell_n >= 5).sum()),
        median_cal_per_occupied_cell=float(np.median(cal_cell_n[cal_cell_n > 0])),
        groups_with_sources=int((src_grp_w > 0).sum()),
        groups_with_ge1_cal=int((cal_grp_n >= 1).sum()),
        groups_with_ge5_cal=int((cal_grp_n >= 5).sum()),
        median_cal_per_occupied_group=float(np.median(cal_grp_n[cal_grp_n > 0])),
        source_weight_in_supported_cells=float(
            src_cell_w[cal_cell_n > 0].sum() / src_cell_w.sum()
        ),
        source_weight_in_supported_groups=float(
            src_grp_w[cal_grp_n > 0].sum() / src_grp_w.sum()
        ),
    )

    # Part B: Photometric noise (mag_err) & SOM resolution sensitivity on real DR6+EGS patch (6.35M sources)
    patch_diag: dict[str, Any] = {}
    patch_src_p = Path("/scratch/cdaley/unions-nz/work/unions_sources.npz")
    patch_cal_p = Path("/scratch/cdaley/unions-nz/work/unions_calibrators.npz")
    if patch_src_p.exists() and patch_cal_p.exists():
        print(
            "[run-som] Running real DR6 photometric-error & SOM-resolution check on 6.35M-source patch...",
            flush=True,
        )
        ps = np.load(patch_src_p)
        pc = np.load(patch_cal_p)
        # Exact per-band magnitude errors from flux & ferr: sigma_m = 2.5/ln(10) * ferr / flux
        with np.errstate(divide="ignore", invalid="ignore"):
            mag_err = 1.0857362 * np.abs(ps["ferr"]) / np.maximum(ps["flux"], 1e-12)
        mag_err = np.where(np.isfinite(mag_err) & (mag_err < 2.0), mag_err, 0.0)
        # Subsample 500k sources for fast exact MC photometric-error check + 64x64 vs 101x101 SOM check
        rng = np.random.default_rng(7)
        idx = rng.choice(len(ps["ra"]), size=min(500_000, len(ps["ra"])), replace=False)
        egs_cal = pc["in_egs"] & pc["is_deep23"]
        p_src = nz.SourceCatalog(
            ra=ps["ra"][idx],
            dec=ps["dec"][idx],
            w=np.ones(len(idx)),
            photoz=ps["z_b"][idx],
            mag=ps["mag"][idx].astype(np.float64),
            mag_err=mag_err[idx].astype(np.float64),
        )
        p_cal = nz.SpecCalibratorCatalog(
            mag=pc["mag"][egs_cal].astype(np.float64),
            z=pc["z_spec"][egs_cal].astype(np.float64),
            photoz=pc["z_b"][egs_cal].astype(np.float64),
        )
        p_som_cfg = nz.SomConfig(
            som_side=64,
            som_epochs=40,
            n_groups=1000,
            n_draws=200,
            use_z2=False,
            density_field=None,
            colour_sigma=None,
            colour_corr=None,
            z2_offset_sigma=0.0,
            workers=args.workers,
        )
        p_res = nz.run_source_som(p_src, p_cal, p_som_cfg, z_grid=z_grid, cosmo=cosmo)
        patch_diag = dict(
            n_sources_sub=int(len(idx)),
            n_cal_egs_deep23=int(np.count_nonzero(egs_cal)),
            mean_z_64x64=p_res.mean_z.tolist(),
            gold_fractions=p_res.gold_fractions.tolist(),
            mag_error_sensitivity=p_res.diagnostics["mag_error_sensitivity"],
            occupancy=p_res.diagnostics["occupancy"],
        )
        print(
            f"  -> DR6 mag_err RMS <z> shift: {patch_diag['mag_error_sensitivity']}",
            flush=True,
        )

    # Part C: Full-survey 191M from-scratch 3x2pt SOM rebuild if sources.npz finished downloading!
    full_rebuild_diag: dict[str, Any] = {}
    if sources_full_path.exists() and not any(
        sources_full_path.parent.glob("sources.npz*.part")
    ):
        print(
            "[run-som] Full 191M sources.npz detected — running from-scratch 3x2pt SOM verification + relaxed-QC test!",
            flush=True,
        )
        sf = np.load(sources_full_path)
        src_full = nz.SourceCatalog(
            ra=np.zeros(len(sf["weight"]), dtype=np.float32),
            dec=np.zeros(len(sf["weight"]), dtype=np.float32),
            w=sf["weight"].astype(np.float64),
            photoz=sf["photoz"].astype(np.float64),
            mag=sf["mag"],
        )
        cal_full = nz.SpecCalibratorCatalog(
            mag=cal_orig["mag"].astype(np.float64),
            z=cal_orig["z"].astype(np.float64),
            photoz=cal_orig["photoz"].astype(np.float64),
        )
        res_rebuilt = nz.run_source_som(
            src_full,
            cal_full,
            nz.SomConfig(n_draws=200, density_field=None, workers=args.workers),
            z_grid=z_grid,
            som_z_grid=som_grid,
            cosmo=cosmo,
        )
        # Also test 5-bin equal-weight tomography for 3x2pt comparison
        res_5bin = nz.run_source_som(
            src_full,
            cal_full,
            nz.SomConfig(
                n_bins=5, n_draws=200, density_field=None, workers=args.workers
            ),
            z_grid=z_grid,
            som_z_grid=som_grid,
            cosmo=cosmo,
        )
        full_rebuild_diag = dict(
            rebuilt_4bin_edges=res_rebuilt.edges.tolist(),
            rebuilt_4bin_mean_z=res_rebuilt.mean_z.tolist(),
            rebuilt_4bin_gold_frac=res_rebuilt.gold_fractions.tolist(),
            rebuilt_4bin_max_diff_from_nzv2=float(
                np.max(
                    np.abs(
                        res_rebuilt.mean_z
                        - np.trapezoid(
                            cal_arr["bin_hists"] * som_grid[None, :], som_grid, axis=-1
                        )
                    )
                )
            ),
            alt_5bin_edges=res_5bin.edges.tolist(),
            alt_5bin_mean_z=res_5bin.mean_z.tolist(),
            alt_5bin_gold_frac=res_5bin.gold_fractions.tolist(),
        )
        print(
            f"  -> From-scratch 191M SOM max |Δ<z>| vs nz-v2: {full_rebuild_diag['rebuilt_4bin_max_diff_from_nzv2']:.6f}",
            flush=True,
        )

    # Regrid fiducial & 2000 realisations onto common 3x2pt z_grid
    from nz.som import _regrid_nz

    nz_out = _regrid_nz(som_grid, cal_arr["bin_hists"], z_grid)
    real_out = _regrid_nz(som_grid, real_native, z_grid)
    raw_out = _regrid_nz(som_grid, raw_native, z_grid)
    real_means = np.trapezoid(real_out * z_grid[None, None, :], z_grid, axis=-1)
    mean_z = np.trapezoid(nz_out * z_grid[None, :], z_grid, axis=-1)
    mean_z_cov = np.cov(real_means, rowvar=False)
    mean_z_std = np.sqrt(np.maximum(np.diag(mean_z_cov), 0.0))

    # Retained shear weight sums per bin
    weight_sums = (ens_inp["source_weight"] * gold).sum(axis=1)
    weight_fractions = weight_sums / np.sum(weight_sums)
    gold_fractions = weight_sums / np.maximum(
        ens_inp["source_weight"].sum(axis=1), 1e-30
    )

    np.savez_compressed(
        som_dir / "som_3x2pt.npz",
        z_grid=z_grid,
        edges=edges,
        nz=nz_out,
        realisations=real_out,
        raw_mean=raw_out,
        mean_z=mean_z,
        mean_z_cov=mean_z_cov,
        mean_z_std=mean_z_std,
        weight_sums=weight_sums,
        weight_fractions=weight_fractions,
        gold_fractions=gold_fractions,
        selection_shift=np.zeros_like(nz_out)
        if alt_sel_shift is None
        else np.stack(
            [
                np.interp(z_grid, som_grid, alt_sel_shift[k], left=0, right=0)
                for k in range(len(edges) - 1)
            ]
        ),
    )
    som_summary = dict(
        edges=edges.tolist(),
        mean_z=mean_z.tolist(),
        mean_z_std=mean_z_std.tolist(),
        mean_z_corr=(mean_z_cov / np.outer(mean_z_std, mean_z_std)).tolist(),
        weight_fractions=weight_fractions.tolist(),
        gold_fractions=gold_fractions.tolist(),
        occupancy=occupancy,
        error_budget_sigma_z=term_budget,
        ensemble_diagnostics={
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in ens_diag.items()
        },
        alt_calibrators=alt_summary,
        dr6_patch_mag_err_check=patch_diag,
        full_191m_rebuild=full_rebuild_diag,
        elapsed_s=round(time.time() - t0, 1),
    )
    (som_dir / "som_summary.json").write_text(json.dumps(som_summary, indent=2) + "\n")
    print(
        f"[run-som] Done in {som_summary['elapsed_s']}s. <z> = {np.round(mean_z, 4)} +- {np.round(mean_z_std, 4)}",
        flush=True,
    )


def _load_som_result(som_dir: Path) -> nz.SomResult:
    d = np.load(som_dir / "som_3x2pt.npz")
    diag = json.loads((som_dir / "som_summary.json").read_text())
    return nz.SomResult(
        z_grid=d["z_grid"],
        edges=d["edges"],
        tom_bin=np.zeros(0, dtype=np.int8),
        prelim_bin=np.zeros(0, dtype=np.int8),
        z_channel=np.zeros(0, dtype=np.int8),
        nz=d["nz"],
        weight_sums=d["weight_sums"],
        weight_fractions=d["weight_fractions"],
        gold_fractions=d["gold_fractions"],
        mean_z=d["mean_z"],
        realisations=d["realisations"],
        raw_mean=d["raw_mean"],
        mean_z_cov=d["mean_z_cov"],
        mean_z_std=d["mean_z_std"],
        diagnostics=diag,
        selection_shift=d["selection_shift"],
    )


def cmd_combine(args: argparse.Namespace) -> None:
    """Combine SOM + LSx photo-z + DESI clustering-z, run all stability/sensitivity suites, and export CLOE inputs."""
    t0 = time.time()
    work_dir = Path(args.work_dir)
    prep_dir = work_dir / "prepared"
    res_dir = work_dir / "results"
    som_dir = work_dir / "som"
    out_dir = work_dir / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)

    cosmo = nz.make_cosmology()
    som = _load_som_result(som_dir)
    z_grid = som.z_grid

    # Build LSx photo-z prior from prepared overlap lenses
    print("[combine] Stacking LSx v0.92 photo-z priors...", flush=True)
    lns_raw = np.load(prep_dir / "lenses.npz")
    lns_cat = nz.LensCatalog.from_input(
        dict(
            ra=lns_raw["ra"],
            dec=lns_raw["dec"],
            w=lns_raw["w"],
            z_phot=lns_raw["z_phot"],
            bin=lns_raw["bin"],
            bin_edges=LSX_BIN_EDGES,
            z16=lns_raw["z16"],
            z84=lns_raw["z84"],
            mag_c=LSX_MAG_C,
            bias_prior=LSX_BIAS_PRIOR,
        )
    )
    comb_cfg = nz.CombineConfig(
        source_alpha_prior=(1.0, 1.0),
        source_tracers_excluded=("ELG_LOPnotqso",),
        lens_alpha_prior=(0.0, 1.0),
        source_mag_c_sigma=0.5,
        lens_mag_c_sigma=0.25,
        ref_mag_c_sigma=0.5,
        lens_shift_prior=0.05,
        lens_ln_stretch_prior=0.25,
        lens_prior_draws=4000,
        source_core_windows=[(0.05, 0.55), (0.20, 0.75), (0.35, 1.00), (0.55, 1.50)],
        lens_window_pad=0.125,
        n_joint_draws=2000,
        seed=42,
    )
    lens_prior = nz.build_lens_photoz_prior(
        lns_cat,
        z_grid,
        shift_sigma=comb_cfg.lens_shift_prior,
        ln_stretch_sigma=comb_cfg.lens_ln_stretch_prior,
        n_draw=comb_cfg.lens_prior_draws,
        seed=comb_cfg.seed,
    )

    # Load all 4 DESI tracer raw pairs
    raw_tracers = [
        nz.RawTracerPairs.load(res_dir / f"raw_pairs_{t}.npz")
        for t in ("BGS_BRIGHT", "LRG", "ELG_LOPnotqso", "QSO")
    ]

    print(
        "[combine] Assembling fiducial 1.5-5 Mpc/h (ELG 3-10) joint measurement...",
        flush=True,
    )
    wz_fid = nz.assemble_joint_measurement(
        raw_tracers,
        z_grid,
        annulus=(1.5, 5.0),
        tracer_annuli=TRACER_ANNULI,
        r_power=-1.0,
        cosmo=cosmo,
        overlaps=DESI_OVERLAPS,
    )
    comb_fid = nz.run_joint_combination(
        som,
        lens_prior,
        wz_fid,
        comb_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
        use_magnification=True,
    )
    exported = nz.export_cloe_inputs(comb_fid, out_dir)
    print(f"[combine] Exported CLOE inputs: {list(exported.keys())}", flush=True)

    # Save full wz measurement + per-bin model curves for plotting
    np.savez_compressed(
        out_dir / "wz_fiducial_curves.npz",
        z_grid=z_grid,
        z_lo=wz_fid.z_lo,
        z_hi=wz_fid.z_hi,
        z_mid=wz_fid.z_mid,
        tracer=np.array(wz_fid.tracer, dtype=str),
        b_r=wz_fid.b_r,
        b_r_err=wz_fid.b_r_err,
        samples=np.array(wz_fid.samples, dtype=str),
        nb=wz_fid.nb,
        nb_err=wz_fid.nb_err,
        joint_cov=wz_fid.joint_cov,
        prior_nz=np.vstack([lens_prior["photoz_nz"], som.nz]),
        posterior_nz=np.vstack([comb_fid.lens_nz, comb_fid.source_nz]),
        wz_only_nz=np.stack(
            [b["wz_only"]["nz"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
        nb_model_all=np.stack(
            [b["nb_model_all"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
        nb_mag_only_all=np.stack(
            [b["nb_mag_only_all"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
        alpha_grid=comb_fid.source_bins[0]["alpha_grid"],
        alpha_post=np.stack(
            [b["alpha_posterior"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
        b0_mean=np.array(
            [b["b0_mean"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
        alpha_mean=np.array(
            [b["alpha_mean"] for b in (comb_fid.lens_bins + comb_fid.source_bins)]
        ),
    )

    # 1. SOM vs WZ agreement table
    agreement = nz.som_wz_agreement_table(comb_fid)

    # 2. Scale-range stability suite (zero re-counting!)
    print("[combine] Running physical scale-range stability suite...", flush=True)
    scales = nz.scale_stability_suite(
        raw_tracers,
        som,
        lens_prior,
        z_grid,
        combine_config=comb_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
        use_magnification=True,
        cosmo=cosmo,
    )

    # 3. Magnification & bias-evolution prior sensitivity
    print(
        "[combine] Running magnification & bias-evolution sensitivity suite...",
        flush=True,
    )
    sens = nz.systematic_prior_sensitivity(
        wz_fid,
        som,
        lens_prior,
        comb_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
    )

    # 4. LRG-to-1.10 vs LRG-to-0.80+ELG-from-0.80 & DESI LRG-on-ELG fiber-assignment priority-veto check
    print(
        "[combine] Comparing LRG-to-1.10 vs LRG-to-0.80+ELG-from-0.80 and ELG from 1.5 Mpc/h...",
        flush=True,
    )
    raw_080 = []
    for rt in raw_tracers:
        rt_copy = nz.RawTracerPairs(
            **{k: getattr(rt, k) for k in rt.__dataclass_fields__}
        )
        if rt.tracer == "LRG":
            rt_copy.nominal_range = (0.40, 0.80)
        elif rt.tracer == "ELG_LOPnotqso":
            rt_copy.nominal_range = (0.80, 1.60)
        raw_080.append(rt_copy)
    wz_080 = nz.assemble_joint_measurement(
        raw_080,
        z_grid,
        annulus=(1.5, 5.0),
        tracer_annuli=TRACER_ANNULI,
        r_power=-1.0,
        cosmo=cosmo,
    )
    comb_080 = nz.run_joint_combination(
        som,
        lens_prior,
        wz_080,
        comb_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
        use_magnification=True,
    )

    # ELG at the same scales as the other tracers, where fiber assignment removes pairs
    wz_elg_small = nz.assemble_joint_measurement(
        raw_tracers,
        z_grid,
        annulus=(1.5, 5.0),
        r_power=-1.0,
        cosmo=cosmo,
    )
    comb_elg_small = nz.run_joint_combination(
        som,
        lens_prior,
        wz_elg_small,
        comb_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
        use_magnification=True,
    )

    # Save exact 18-bin radial veto profiles + multi-scale LRG-ELG overlap diagnostics
    rt_lrg, rt_elg, rt_qso = raw_tracers[1], raw_tracers[2], raw_tracers[3]
    r_mid = np.sqrt(rt_elg.r_edges[:-1] * rt_elg.r_edges[1:])
    sl_lrg_hi = rt_lrg.z_edges[:-1] >= 0.80 - 1e-6
    sl_elg_nom = rt_elg.z_edges[:-1] >= 1.10 - 1e-6
    sl_qso_nom = rt_qso.z_edges[:-1] >= 1.60 - 1e-6
    prof_dict: dict[str, Any] = dict(r_edges=rt_elg.r_edges, r_mid=r_mid)
    for tname, rt_t, sl_m in (
        ("lrg", rt_lrg, sl_lrg_hi),
        ("elg", rt_elg, sl_elg_nom),
        ("qso", rt_qso, sl_qso_nom),
    ):
        for sname in ("g3", "g4", "l2", "l3"):
            si = rt_t.samples.index(sname)
            w_rad = rt_t.xi[sl_m, si, :].mean(axis=0)
            w_rad_jk = rt_t.xi_jk[:, sl_m, si, :].mean(axis=1)
            w_rad_err = np.sqrt(
                np.maximum(np.diag(nz.jackknife_covariance(w_rad_jk)), 0.0)
            )
            prof_dict[f"{tname}_{sname}_mean"] = w_rad
            prof_dict[f"{tname}_{sname}_err"] = w_rad_err
    np.savez_compressed(out_dir / "elg_veto_profile.npz", **prof_dict)

    multiscale_overlaps: dict[str, Any] = {}
    for o_lbl, o_ann in (
        ("small_0p45_1p5", (0.45, 1.5)),
        ("fiducial_1p5_5p0", (1.5, 5.0)),
        ("large_5p0_16p7", (5.0, 50.0 / 3.0)),
    ):
        wz_ov = nz.assemble_joint_measurement(
            [rt_lrg, rt_elg],
            z_grid,
            annulus=o_ann,
            r_power=-1.0,
            cosmo=cosmo,
            overlaps=DESI_OVERLAPS,
        )
        multiscale_overlaps[o_lbl] = wz_ov.overlaps[0] if wz_ov.overlaps else {}

    lrg_transition = dict(
        fields=comb_fid.all_fields,
        lrg_to_1p10_wz_only=[
            b["wz_only"]["mean_z"] for b in (comb_fid.lens_bins + comb_fid.source_bins)
        ],
        lrg_to_1p10_wz_std=[
            b["wz_only"]["mean_z_std"]
            for b in (comb_fid.lens_bins + comb_fid.source_bins)
        ],
        lrg_to_0p80_wz_only=[
            b["wz_only"]["mean_z"] for b in (comb_080.lens_bins + comb_080.source_bins)
        ],
        lrg_to_0p80_wz_std=[
            b["wz_only"]["mean_z_std"]
            for b in (comb_080.lens_bins + comb_080.source_bins)
        ],
        elg_from_1p5_wz_only=[
            b["wz_only"]["mean_z"]
            for b in (comb_elg_small.lens_bins + comb_elg_small.source_bins)
        ],
        elg_from_1p5_wz_std=[
            b["wz_only"]["mean_z_std"]
            for b in (comb_elg_small.lens_bins + comb_elg_small.source_bins)
        ],
        lrg_to_1p10_combined=comb_fid.joint_mean_z.tolist(),
        lrg_to_0p80_combined=comb_080.joint_mean_z.tolist(),
        elg_from_1p5_combined=comb_elg_small.joint_mean_z.tolist(),
        elg_from_1p5_combined_std=comb_elg_small.joint_mean_z_std.tolist(),
        multiscale_overlaps=multiscale_overlaps,
    )

    # 5. Matched BGS+LRG baseline (z <= 1.10) for apples-to-apples LS vs DP & LRG completeness checks
    bgs_lrg_cfg = nz.CombineConfig(
        source_alpha_prior=(1.0, 1.0),
        source_tracers_excluded=("ELG_LOPnotqso",),
        lens_alpha_prior=(0.0, 1.0),
        source_mag_c_sigma=0.5,
        lens_mag_c_sigma=0.25,
        ref_mag_c_sigma=0.5,
        lens_shift_prior=0.05,
        lens_ln_stretch_prior=0.25,
        lens_prior_draws=4000,
        source_core_windows=[(0.05, 0.55), (0.20, 0.75), (0.35, 1.00), (0.55, 1.10)],
        lens_window_pad=0.125,
        n_joint_draws=500,
        seed=42,
    )
    wz_bl = nz.assemble_joint_measurement(
        [raw_tracers[0], raw_tracers[1]],
        z_grid,
        annulus=(1.5, 5.0),
        r_power=-1.0,
        cosmo=cosmo,
    )
    comb_bl = nz.run_joint_combination(
        som,
        lens_prior,
        wz_bl,
        bgs_lrg_cfg,
        source_mag_c=UNIONS_SRC_MAG_C,
        lens_mag_c=LSX_MAG_C,
        lens_bias_prior=LSX_BIAS_PRIOR,
        lens_bin_edges=LSX_BIN_EDGES,
    )

    # Source Landy-Szalay vs Davis-Peebles cross-check on matched BGS + LRG
    src_ls_check: dict[str, Any] = {}
    if (res_dir / "raw_pairs_BGS_BRIGHT_srcLS.npz").exists() and (
        res_dir / "raw_pairs_LRG_srcLS.npz"
    ).exists():
        rt_ls = [
            nz.RawTracerPairs.load(res_dir / "raw_pairs_BGS_BRIGHT_srcLS.npz"),
            nz.RawTracerPairs.load(res_dir / "raw_pairs_LRG_srcLS.npz"),
        ]
        wz_ls = nz.assemble_joint_measurement(
            rt_ls, z_grid, annulus=(1.5, 5.0), r_power=-1.0, cosmo=cosmo
        )
        comb_ls = nz.run_joint_combination(
            som,
            None,
            wz_ls,
            bgs_lrg_cfg,
            source_mag_c=UNIONS_SRC_MAG_C,
        )
        src_ls_check = dict(
            fields=comb_ls.source_fields,
            dp_bgs_lrg_wz_only=[b["wz_only"]["mean_z"] for b in comb_bl.source_bins],
            dp_bgs_lrg_wz_std=[b["wz_only"]["mean_z_std"] for b in comb_bl.source_bins],
            ls_wz_only=[b["wz_only"]["mean_z"] for b in comb_ls.source_bins],
            ls_wz_std=[b["wz_only"]["mean_z_std"] for b in comb_ls.source_bins],
            ls_combined=comb_ls.joint_mean_z.tolist(),
            ls_combined_std=comb_ls.joint_mean_z_std.tolist(),
        )

    # 6. DESI spectroscopic completeness check (unweighted / NTILE high vs low on matched BGS + LRG)
    completeness_check: dict[str, Any] = dict(
        baseline_bgs_lrg=dict(
            fields=comb_bl.all_fields,
            mean_z=comb_bl.joint_mean_z.tolist(),
            mean_z_std=comb_bl.joint_mean_z_std.tolist(),
            wz_only=[
                b["wz_only"]["mean_z"]
                for b in (comb_bl.lens_bins + comb_bl.source_bins)
            ],
            wz_only_std=[
                b["wz_only"]["mean_z_std"]
                for b in (comb_bl.lens_bins + comb_bl.source_bins)
            ],
        )
    )
    for tag in ("unweighted", "ntile_high", "ntile_low"):
        p_c = res_dir / f"raw_pairs_LRG_{tag}.npz"
        if p_c.exists():
            rt_c = nz.RawTracerPairs.load(p_c)
            # Combine with nominal BGS on z <= 1.10 (no unmatched full-sky ELG mixing!)
            rt_mix = [raw_tracers[0], rt_c]
            wz_c = nz.assemble_joint_measurement(
                rt_mix, z_grid, annulus=(1.5, 5.0), r_power=-1.0, cosmo=cosmo
            )
            comb_c = nz.run_joint_combination(
                som,
                lens_prior,
                wz_c,
                bgs_lrg_cfg,
                source_mag_c=UNIONS_SRC_MAG_C,
                lens_mag_c=LSX_MAG_C,
                lens_bias_prior=LSX_BIAS_PRIOR,
                lens_bin_edges=LSX_BIN_EDGES,
            )
            completeness_check[tag] = dict(
                fields=comb_c.all_fields,
                mean_z=comb_c.joint_mean_z.tolist(),
                mean_z_std=comb_c.joint_mean_z_std.tolist(),
                wz_only=[
                    b["wz_only"]["mean_z"]
                    for b in (comb_c.lens_bins + comb_c.source_bins)
                ],
                wz_only_std=[
                    b["wz_only"]["mean_z_std"]
                    for b in (comb_c.lens_bins + comb_c.source_bins)
                ],
            )

    # 7. Sky splits (North/South, Sharp/Broad seeing, Deep/Shallow 5-band completeness)
    splits_summary: dict[str, Any] = {}
    splits_root = work_dir / "splits"
    if splits_root.exists():
        for sp_dir in sorted(splits_root.iterdir()):
            if not sp_dir.is_dir() or not (sp_dir / "meta.json").exists():
                continue
            sp_name = sp_dir.name
            try:
                rt_sp = [
                    nz.RawTracerPairs.load(sp_dir / f"raw_pairs_{t}.npz")
                    for t in ("BGS_BRIGHT", "LRG", "ELG_LOPnotqso")
                ]
                wz_sp = nz.assemble_joint_measurement(
                    rt_sp, z_grid, annulus=(1.5, 5.0), r_power=-1.0, cosmo=cosmo
                )
                sp_cfg = nz.CombineConfig(
                    source_alpha_prior=(1.0, 1.0),
                    lens_alpha_prior=(0.0, 1.0),
                    lens_prior_draws=2000,
                    n_joint_draws=500,
                    source_core_windows=[
                        (0.05, 0.55),
                        (0.20, 0.75),
                        (0.35, 1.00),
                        (0.55, 1.50),
                    ],
                    lens_window_pad=0.15,
                    seed=42,
                )
                comb_sp = nz.run_joint_combination(
                    som,
                    lens_prior,
                    wz_sp,
                    sp_cfg,
                    source_mag_c=UNIONS_SRC_MAG_C,
                    lens_mag_c=LSX_MAG_C,
                    lens_bias_prior=LSX_BIAS_PRIOR,
                    lens_bin_edges=LSX_BIN_EDGES,
                )
                meta = json.loads((sp_dir / "meta.json").read_text())
                splits_summary[sp_name] = dict(
                    meta=meta,
                    fields=comb_sp.all_fields,
                    combined_mean_z=comb_sp.joint_mean_z.tolist(),
                    combined_std=comb_sp.joint_mean_z_std.tolist(),
                    wz_only_mean_z=[
                        b["wz_only"]["mean_z"]
                        for b in (comb_sp.lens_bins + comb_sp.source_bins)
                    ],
                    wz_only_std=[
                        b["wz_only"]["mean_z_std"]
                        for b in (comb_sp.lens_bins + comb_sp.source_bins)
                    ],
                    chi2=[b["chi2"] for b in (comb_sp.lens_bins + comb_sp.source_bins)],
                    dof=[b["dof"] for b in (comb_sp.lens_bins + comb_sp.source_bins)],
                )
            except Exception as exc:
                splits_summary[sp_name] = dict(error=str(exc))

    # Load known-answer tracer gates
    gates = {}
    for t in ("BGS_BRIGHT", "LRG"):
        gp = res_dir / f"gate_{t}.json"
        if gp.exists():
            gates[t] = json.loads(gp.read_text())

    # Verify CLOE Survey loader compatibility directly!
    cloe_check = _verify_cloe_survey_compatibility(out_dir)

    full_report = dict(
        agreement=agreement,
        overlaps=wz_fid.overlaps,
        gates=gates,
        scale_stability=scales,
        systematic_sensitivity=sens,
        lrg_transition=lrg_transition,
        source_ls_vs_dp=src_ls_check,
        desi_completeness=completeness_check,
        sky_splits=splits_summary,
        cloe_compatibility=cloe_check,
        priors=comb_fid.priors,
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "full_report.json").write_text(json.dumps(full_report, indent=2) + "\n")
    print(
        f"[combine] Complete in {full_report['elapsed_s']}s -> {out_dir / 'full_report.json'}",
        flush=True,
    )


def _verify_cloe_survey_compatibility(out_dir: Path) -> dict[str, Any]:
    """Verify exported nz_sources.txt & nz_lenses.txt load cleanly via sp_validation.cloe.survey.Survey."""
    import tempfile

    import yaml

    from sp_validation.cloe.survey import Survey

    recipe_path = THREEX2PT_DIR / "config" / "unions_v2_lsx.yaml"
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["sources"]["nz"] = str(out_dir / "nz_sources.txt")
    recipe["lenses"]["nz"] = str(out_dir / "nz_lenses.txt")

    # Provide minimal survey_tomo.json matching the exported source bins when external release paths are absent
    src_tbl = np.loadtxt(out_dir / "nz_sources.txt")
    n_src = src_tbl.shape[1] - 1
    with tempfile.TemporaryDirectory() as td:
        srv_json = Path(td) / "survey_tomo.json"
        srv_json.write_text(
            json.dumps(
                {
                    "samples": {
                        f"bin{i + 1}": {"n_eff": 1.5, "sigma_e_per_component": 0.27}
                        for i in range(n_src)
                    }
                }
            )
        )
        recipe["sources"]["survey"] = str(srv_json)
        srv = Survey(recipe)
        nz_dict = srv.nz
        z = srv.z
        means = {k: float(np.trapezoid(v * z, z)) for k, v in nz_dict.items()}
        integrals = {k: float(np.trapezoid(v, z)) for k, v in nz_dict.items()}
    return dict(
        ok=True,
        fields=list(nz_dict.keys()),
        n_z=int(len(z)),
        means=means,
        max_integral_err=float(max(abs(v - 1.0) for v in integrals.values())),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--data-root", required=True)
    p_prep.add_argument("--work-dir", required=True)
    p_prep.add_argument("--n-patches", type=int, default=100)

    p_tr = sub.add_parser("measure-tracer")
    p_tr.add_argument("--tracer", required=True, choices=list(DESI_TRACER_SPECS))
    p_tr.add_argument("--work-dir", required=True)
    p_tr.add_argument("--threads", type=int, default=32)
    p_tr.add_argument("--bin-slop", type=float, default=0.02)
    p_tr.add_argument("--run-gate", action="store_true")
    p_tr.add_argument("--run-source-ls", action="store_true")
    p_tr.add_argument("--run-completeness", action="store_true")
    p_tr.add_argument("--skip-main", action="store_true")

    p_sp = sub.add_parser("measure-split")
    p_sp.add_argument("--split", required=True)
    p_sp.add_argument("--work-dir", required=True)
    p_sp.add_argument("--threads", type=int, default=32)
    p_sp.add_argument("--bin-slop", type=float, default=0.02)

    p_som = sub.add_parser("run-som")
    p_som.add_argument("--data-root", required=True)
    p_som.add_argument("--work-dir", required=True)
    p_som.add_argument("--workers", type=int, default=32)

    p_comb = sub.add_parser("combine")
    p_comb.add_argument("--data-root", required=True)
    p_comb.add_argument("--work-dir", required=True)

    args = p.parse_args(argv)
    {
        "prepare": cmd_prepare,
        "measure-tracer": cmd_measure_tracer,
        "measure-split": cmd_measure_split,
        "run-som": cmd_run_som,
        "combine": cmd_combine,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
