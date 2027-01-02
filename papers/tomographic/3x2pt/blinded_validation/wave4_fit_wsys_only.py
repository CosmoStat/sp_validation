#!/usr/bin/env python3
"""River 4 Wave 4 Step 2a: Fit multi-band linear/poly2/MLP (sysnet-style) w_sys weights
on clean_3b (4,924 deg^2) and clean_5b (3,907 deg^2) and save pixel weights to scratch.

Runs in its own process so JAX XLA memory is 100% freed before TreeCorr runs in Step 2b.
Zero shear columns touched.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import h5py
import numpy as np

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
TMP_DIR = Path("/scratch/cmurray/river4_w4_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    h5_path = HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5"
    with h5py.File(h5_path, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_3b = hf["clean_3b"][:]
        clean_5b = hf["clean_5b"][:]
        features = hf["features"][:].astype(np.float64)
        feat_names = [x.decode("utf-8") for x in hf["feature_names"][:]]
        counts_5bin = hf["frostz_counts_5bin"][:].astype(np.float64)
        area_3b = float(hf.attrs["area_clean_3b_deg2"])
        area_5b = float(hf.attrs["area_clean_5b_deg2"])

    f3b_col = feat_names.index("f_3b")
    f5b_col = feat_names.index("f_5b")
    r_only_cols = [
        feat_names.index(c)
        for c in ["star_T_psf", "maglim", "ebv_dust", "star_density", "airmass", "f_3b"]
        if c in feat_names
    ]
    inter_names = [
        "depth_u",
        "depth_g",
        "depth_r",
        "depth_i",
        "depth_z",
        "depth_z2",
        "f_ok_u",
        "f_ok_g",
        "f_ok_i",
        "f_ok_z",
        "f_5b",
        "ebv_dust",
        "star_density",
        "maglim",
    ]
    inter_idx = [feat_names.index(c) for c in inter_names if c in feat_names]

    # Fit clean_3b (4,924 deg^2)
    pix_3b = fp_pix[clean_3b]
    n_3b = len(pix_3b)
    X_3b, _, _ = wsys.standardize_features(features[clean_3b])
    comp_3b = features[clean_3b, f3b_col]
    fold_3b = wsys.assign_spatial_folds(
        pix_3b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261213
    )
    log(
        f"clean_3b: {n_3b:,} pix ({area_3b:.1f} deg^2), {X_3b.shape[1]} features, 5 spatial folds (NSIDE=8).",
        t0,
    )

    w3b = {
        m: np.ones((5, n_3b), dtype=np.float32)
        for m in ("r_ridge", "mb_ridge", "mb_poly2_cv", "mb_mlp_cv")
    }
    fit_summary_3b = {}
    for k in range(5):
        cnt_k = counts_5bin[k, clean_3b]
        r_lin = wsys.fit_ridge_wsys(
            cnt_k, X_3b[:, r_only_cols], l2=25.0, completeness=comp_3b
        )
        mb_lin = wsys.fit_ridge_wsys(cnt_k, X_3b, l2=50.0, completeness=comp_3b)
        mb_poly = wsys.fit_poly_ridge_wsys(
            cnt_k,
            X_3b,
            fold_3b,
            l2_grid=(100.0, 500.0, 2000.0, 10000.0),
            completeness=comp_3b,
            interaction_indices=inter_idx,
        )
        mb_mlp = wsys.fit_mlp_sysnet_wsys(
            cnt_k,
            X_3b,
            fold_3b,
            hidden_dims=(32, 16),
            l2=2e-4,
            lr=5e-3,
            n_epochs=35,
            batch_size=65536,
            n_ensemble=2,
            seed=2026 + k,
            completeness=comp_3b,
        )
        w3b["r_ridge"][k] = r_lin["weights"].astype(np.float32)
        w3b["mb_ridge"][k] = mb_lin["weights"].astype(np.float32)
        w3b["mb_poly2_cv"][k] = mb_poly["weights"].astype(np.float32)
        w3b["mb_mlp_cv"][k] = mb_mlp["weights"].astype(np.float32)

        fit_summary_3b[f"bin{k + 1}"] = {
            "r_ridge": {
                "r2": round(r_lin["r2"], 5),
                "dev": round(r_lin["poisson_deviance"], 5),
                "w_std": round(r_lin["w_std"], 4),
            },
            "mb_ridge": {
                "r2": round(mb_lin["r2"], 5),
                "dev": round(mb_lin["poisson_deviance"], 5),
                "w_std": round(mb_lin["w_std"], 4),
            },
            "mb_poly2_cv": {
                "r2_oof": round(mb_poly["r2_oof"], 5),
                "dev_oof": round(mb_poly["poisson_deviance_oof"], 5),
                "best_l2": mb_poly["best_l2"],
                "w_std": round(mb_poly["w_std"], 4),
            },
            "mb_mlp_cv": {
                "r2_oof": round(mb_mlp["r2_oof"], 5),
                "dev_oof": round(mb_mlp["poisson_deviance_oof"], 5),
                "w_std": round(mb_mlp["w_std"], 4),
            },
        }
        log(
            f"  [3b bin{k + 1}] dev: r_ridge={r_lin['poisson_deviance']:.5f} -> mb_ridge={mb_lin['poisson_deviance']:.5f} "
            f"-> poly2_oof={mb_poly['poisson_deviance_oof']:.5f} -> mlp_oof={mb_mlp['poisson_deviance_oof']:.5f}",
            t0,
        )

    # Fit clean_5b (3,907 deg^2)
    pix_5b = fp_pix[clean_5b]
    n_5b = len(pix_5b)
    X_5b, _, _ = wsys.standardize_features(features[clean_5b])
    comp_5b = features[clean_5b, f5b_col]
    fold_5b = wsys.assign_spatial_folds(
        pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214
    )
    log(
        f"clean_5b: {n_5b:,} pix ({area_5b:.1f} deg^2), fitting mb_ridge and mb_mlp_cv...",
        t0,
    )

    w5b = {m: np.ones((5, n_5b), dtype=np.float32) for m in ("mb_ridge", "mb_mlp_cv")}
    fit_summary_5b = {}
    for k in range(5):
        cnt_k = counts_5bin[k, clean_5b]
        mb_lin = wsys.fit_ridge_wsys(cnt_k, X_5b, l2=50.0, completeness=comp_5b)
        mb_mlp = wsys.fit_mlp_sysnet_wsys(
            cnt_k,
            X_5b,
            fold_5b,
            hidden_dims=(32, 16),
            l2=2e-4,
            lr=5e-3,
            n_epochs=35,
            batch_size=65536,
            n_ensemble=2,
            seed=3026 + k,
            completeness=comp_5b,
        )
        w5b["mb_ridge"][k] = mb_lin["weights"].astype(np.float32)
        w5b["mb_mlp_cv"][k] = mb_mlp["weights"].astype(np.float32)
        fit_summary_5b[f"bin{k + 1}"] = {
            "mb_ridge": {
                "r2": round(mb_lin["r2"], 5),
                "dev": round(mb_lin["poisson_deviance"], 5),
                "w_std": round(mb_lin["w_std"], 4),
            },
            "mb_mlp_cv": {
                "r2_oof": round(mb_mlp["r2_oof"], 5),
                "dev_oof": round(mb_mlp["poisson_deviance_oof"], 5),
                "w_std": round(mb_mlp["w_std"], 4),
            },
        }
        log(
            f"  [5b bin{k + 1}] dev: mb_ridge={mb_lin['poisson_deviance']:.5f} -> mlp_oof={mb_mlp['poisson_deviance_oof']:.5f}",
            t0,
        )

    np.savez(
        TMP_DIR / "wsys_weights_w4.npz",
        w3b_r_ridge=w3b["r_ridge"],
        w3b_mb_ridge=w3b["mb_ridge"],
        w3b_mb_poly2_cv=w3b["mb_poly2_cv"],
        w3b_mb_mlp_cv=w3b["mb_mlp_cv"],
        w5b_mb_ridge=w5b["mb_ridge"],
        w5b_mb_mlp_cv=w5b["mb_mlp_cv"],
    )
    (TMP_DIR / "wsys_fit_summary_w4.json").write_text(
        json.dumps(
            {"fit_summary_3b": fit_summary_3b, "fit_summary_5b": fit_summary_5b},
            indent=2,
        )
    )
    log("Saved wsys_weights_w4.npz and wsys_fit_summary_w4.json!", t0)


if __name__ == "__main__":
    main()
