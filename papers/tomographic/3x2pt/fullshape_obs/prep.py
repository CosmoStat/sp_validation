#!/usr/bin/env python
"""Prepare compact per-slice galaxy and random .npz files for 3D full-shape clustering.

Supports:
1. LSx v0.92 release parquet files (`--mode lsx`), joining `LSx_v0.92_weights_r2.parquet`
   with `LSx_v0.92.parquet` and writing per-slice `.npz` files plus `ran.npz`.
2. Generic catalogue mode (`--mode generic`), accepting any parquet/npz/fits catalogue
   with columns `(ra, dec, z, w, region, sigma_z)` — designed to directly ingest the
   high-z `frostz` sigma_NMAD ~ 0.01 sample from `highz-frostz-sigma001-sample`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import healpy as hp
import numpy as np

from fullshape_obs import DEFAULT_SLICES
from fullshape_obs.utils import write_json

DEFAULT_LSX_RELEASE = Path("/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92")
DEFAULT_TRUTH_PARQUET = Path("/scratch/cmurray/spherex-allsky/bao_2026-11-14/work/thin/truth_rows.parquet")


def prep_truth_npz(truth_parquet: Path, out_dir: Path) -> None:
    """Export matched spectroscopic truth rows to a compact .npz for radial-smearing checks."""
    import pandas as pd

    if not truth_parquet.exists():
        print(f"[prep] Truth file not found at {truth_parquet}; skipping truth_matched.npz", flush=True)
        return
    S = pd.read_parquet(truth_parquet)
    out_path = out_dir / "truth_matched.npz"
    np.savez(
        out_path,
        z_est=S["z_est"].to_numpy(np.float64),
        z_true=S["z_true"].to_numpy(np.float64),
        sigma_z_norm=S["sigma_z_norm"].to_numpy(np.float32),
        mag_r=S["r"].to_numpy(np.float32),
        shell=S["shell"].to_numpy(np.int8),
        w_sel=S["w_sel"].to_numpy(np.float32),
    )
    print(f"[prep] Wrote {len(S):,} matched spec-z truth rows to {out_path}", flush=True)


def prep_lsx_v092(release_dir: Path, out_dir: Path, slices: dict[str, tuple[float, float]]) -> None:
    """Stream LSx v0.92 release parquet and write compact per-slice .npz + ran.npz."""
    import pandas as pd
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = release_dir / "LSx_v0.92_weights_r2.parquet"
    cat_path = release_dir / "LSx_v0.92.parquet"
    ran_path = release_dir / "LSx_v0.92_randoms_r2.parquet"

    print(f"[prep] Loading weights from {weights_path}...", flush=True)
    W = pd.read_parquet(weights_path, columns=["targetid", "region", "shell", "w_sel", "w_sys", "w"])
    idx = pd.Index(W["targetid"].to_numpy())

    print(f"[prep] Streaming positions & photo-z from {cat_path}...", flush=True)
    cols = ["targetid", "ra", "dec", "z_est", "z16", "z84", "sigma_z_norm", "mag_r"]
    parts = []
    pf = pq.ParquetFile(cat_path)
    for batch in pf.iter_batches(batch_size=4_000_000, columns=cols):
        df = batch.to_pandas()
        keep = idx.get_indexer(df["targetid"].to_numpy()) >= 0
        if np.any(keep):
            parts.append(df.loc[keep])

    G = W.merge(pd.concat(parts, ignore_index=True), on="targetid", how="left", validate="1:1")
    del W, parts

    z = G["z_est"].to_numpy(np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("Non-finite z_est found in LSx clustering sample")

    ra = G["ra"].to_numpy(np.float64)
    dec = G["dec"].to_numpy(np.float64)
    pix256 = hp.ang2pix(256, ra, dec, lonlat=True).astype(np.int32)
    sigma_z = (0.5 * (G["z84"].to_numpy(np.float32) - G["z16"].to_numpy(np.float32))).astype(np.float32)
    sigma_z_norm = G["sigma_z_norm"].to_numpy(np.float32)
    w = G["w"].to_numpy(np.float32)
    w_sel = G["w_sel"].to_numpy(np.float32)
    w_sys = G["w_sys"].to_numpy(np.float32)
    region = G["region"].to_numpy(np.int8)
    mag_r = G["mag_r"].to_numpy(np.float32)

    summary = {"mode": "lsx_v0.92", "total_clustering_galaxies": int(len(G)), "slices": {}}
    for name, (zlo, zhi) in slices.items():
        m = (z >= zlo) & (z < zhi)
        slice_path = out_dir / f"gal_{name}.npz"
        np.savez(
            slice_path,
            ra=ra[m],
            dec=dec[m],
            z=z[m],
            sigma_z=sigma_z[m],
            sigma_z_norm=sigma_z_norm[m],
            w=w[m],
            w_sel=w_sel[m],
            w_sys=w_sys[m],
            region=region[m],
            pix256=pix256[m],
            mag_r=mag_r[m],
        )
        reg_counts = {int(r): int(np.sum(region[m] == r)) for r in np.unique(region[m])}
        summary["slices"][name] = {
            "z_lo": zlo,
            "z_hi": zhi,
            "n_gal": int(np.sum(m)),
            "z_mean": float(np.average(z[m], weights=w[m])),
            "sigma_z_norm_median": float(np.median(sigma_z_norm[m])),
            "region_counts": reg_counts,
            "file": str(slice_path),
        }
        print(
            f"[prep] Slice {name} [{zlo:.2f}, {zhi:.2f}): {int(np.sum(m)):,} galaxies, "
            f"z_mean={summary['slices'][name]['z_mean']:.4f}, "
            f"med(sigma_z_norm)={summary['slices'][name]['sigma_z_norm_median']:.4f}",
            flush=True,
        )

    print(f"[prep] Loading randoms from {ran_path}...", flush=True)
    R = pd.read_parquet(ran_path, columns=["ra", "dec", "region", "pix256"])
    ran_out = out_dir / "ran.npz"
    np.savez(
        ran_out,
        ra=R["ra"].to_numpy(np.float64),
        dec=R["dec"].to_numpy(np.float64),
        region=R["region"].to_numpy(np.int8),
        pix256=R["pix256"].to_numpy(np.int32),
    )
    summary["n_randoms"] = int(len(R))
    summary["randoms_file"] = str(ran_out)
    write_json(out_dir / "prep_summary.json", summary)
    print(f"[prep] Wrote {len(R):,} randoms to {ran_out}", flush=True)


def prep_generic_catalogue(
    gal_path: Path,
    ran_path: Path,
    out_dir: Path,
    slices: dict[str, tuple[float, float]],
    z_col: str = "z",
    w_col: str = "w",
    region_col: str = "region",
    sigma_z_col: str = "sigma_z",
) -> None:
    """Ingest any generic galaxy + random catalogue (e.g. high-z frostz sigma_NMAD ~ 0.01)."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)

    def _load(p: Path) -> pd.DataFrame:
        if p.suffix == ".parquet":
            return pd.read_parquet(p)
        if p.suffix == ".npz":
            d = np.load(p)
            return pd.DataFrame({k: d[k] for k in d.files})
        raise ValueError(f"Unsupported input format: {p.suffix}")

    G = _load(gal_path)
    R = _load(ran_path)

    ra = G["ra"].to_numpy(np.float64)
    dec = G["dec"].to_numpy(np.float64)
    z = G[z_col].to_numpy(np.float64)
    w = G[w_col].to_numpy(np.float32) if w_col in G.columns else np.ones(len(G), dtype=np.float32)
    region = G[region_col].to_numpy(np.int8) if region_col in G.columns else np.zeros(len(G), dtype=np.int8)
    sigma_z = G[sigma_z_col].to_numpy(np.float32) if sigma_z_col in G.columns else np.full(len(G), np.nan, dtype=np.float32)
    pix256 = hp.ang2pix(256, ra, dec, lonlat=True).astype(np.int32)

    summary = {"mode": "generic", "input_gal": str(gal_path), "slices": {}}
    for name, (zlo, zhi) in slices.items():
        m = (z >= zlo) & (z < zhi) & np.isfinite(z) & np.isfinite(w)
        slice_path = out_dir / f"gal_{name}.npz"
        np.savez(
            slice_path,
            ra=ra[m],
            dec=dec[m],
            z=z[m],
            sigma_z=sigma_z[m],
            sigma_z_norm=(sigma_z[m] / (1.0 + z[m])).astype(np.float32),
            w=w[m],
            w_sel=np.ones(int(np.sum(m)), dtype=np.float32),
            w_sys=w[m],
            region=region[m],
            pix256=pix256[m],
        )
        summary["slices"][name] = {"z_lo": zlo, "z_hi": zhi, "n_gal": int(np.sum(m)), "file": str(slice_path)}

    r_ra = R["ra"].to_numpy(np.float64)
    r_dec = R["dec"].to_numpy(np.float64)
    r_reg = R[region_col].to_numpy(np.int8) if region_col in R.columns else np.zeros(len(R), dtype=np.int8)
    r_pix = hp.ang2pix(256, r_ra, r_dec, lonlat=True).astype(np.int32)
    np.savez(out_dir / "ran.npz", ra=r_ra, dec=r_dec, region=r_reg, pix256=r_pix)
    summary["n_randoms"] = int(len(R))
    write_json(out_dir / "prep_summary.json", summary)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare 3D clustering slices and randoms.")
    ap.add_argument("--mode", choices=("lsx", "generic"), default="lsx")
    ap.add_argument("--release", type=Path, default=DEFAULT_LSX_RELEASE)
    ap.add_argument("--gal-file", type=Path, default=None)
    ap.add_argument("--ran-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "lsx":
        prep_lsx_v092(args.release, args.out_dir, DEFAULT_SLICES)
        prep_truth_npz(DEFAULT_TRUTH_PARQUET, args.out_dir)
    else:
        if args.gal_file is None or args.ran_file is None:
            raise ValueError("--gal-file and --ran-file are required in generic mode")
        prep_generic_catalogue(args.gal_file, args.ran_file, args.out_dir, DEFAULT_SLICES)


if __name__ == "__main__":
    main()
