#!/usr/bin/env python3
"""Run the full joint UNIONS 2D 3x2pt + 3D full-shape (LSx + high-z frostz) forecast suite.

Usage:
    PYTHONPATH=papers/tomographic/3x2pt/theory python run_all_forecasts.py --out /path/to/out_dir
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from joint_3d_fullshape.config import (
    ARCMIN2_PER_DEG2,
    ForecastConfig,
    default_lsx_lens_bins,
    default_unions_source_bins,
    make_highz_frostz_bins,
)
from joint_3d_fullshape.fisher_and_likelihood import (
    FisherOutput,
    build_cosmo_bank,
    compute_joint_fisher,
    run_synthetic_likelihood_validation,
    slice_fisher_model,
)


def _pack_fisher(f: FisherOutput) -> dict[str, object]:
    n_c = len(f.cosmo_names)
    cov_c = f.cov_post[:n_c, :n_c]
    return {
        "cosmo_names": f.cosmo_names,
        "sigmas": {p: f.sigmas[p] for p in f.cosmo_names},
        "cov_cosmo": cov_c.tolist(),
        "corr_cosmo": f.corr_cosmo.tolist(),
        "fom_om_s8": f.fom_om_s8,
        "fom_w0wa": f.fom_w0wa,
        "snr_2d": f.snr_2d,
        "snr_3d": f.snr_3d,
        "n_data_2d": f.n_data_2d,
        "n_data_3d": f.n_data_3d,
        "n_eff_params": f.n_eff_params,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="Output directory for JSON results"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    cfg = ForecastConfig()
    print(
        "[1/4] Building shared CAMB CosmoBank (9 cosmological parameters, central diffs)..."
    )
    bank = build_cosmo_bank(cfg)
    print(f"      CosmoBank ready in {time.time() - t_start:.1f}s")

    src = default_unions_source_bins()
    lsx = default_lsx_lens_bins()
    highz_fid = make_highz_frostz_bins(
        sigma_nmad=0.010,
        f_out=0.020,
        n_bar_h3mpc3=1.0e-3,
        z_edges=(0.55, 0.75, 0.95, 1.15),
        cosmo_bg=bank.fid,
    )
    all_lens_fid = lsx + highz_fid

    all_cosmo = ["omega_m", "S_8", "h", "n_s", "omega_b", "w0", "wa", "sum_mnu"]
    models = {
        "LCDM": ["omega_m", "S_8", "h", "n_s", "omega_b"],
        "w0waCDM": ["omega_m", "S_8", "h", "n_s", "omega_b", "w0", "wa"],
        "LCDM_mnu": ["omega_m", "S_8", "h", "n_s", "omega_b", "sum_mnu"],
    }

    # --- Section A: Probe comparisons across LCDM, w0waCDM, LCDM+sum_mnu ---
    print("[2/4] Running probe comparisons (2D 3x2pt vs 3D FS vs Joint)...", flush=True)
    probe_specs = {
        "2d_3x2pt_lsx": (lsx, [], True, True, False),
        "2d_3x2pt_lsx_highz": (all_lens_fid, [], True, True, False),
        "3d_fs_lsx": ([], lsx, False, False, True),
        "3d_fs_highz": ([], highz_fid, False, False, True),
        "3d_fs_lsx_highz": ([], all_lens_fid, False, False, True),
        "joint_lsx_only": (lsx, lsx, True, False, True),
        "joint_exact": (all_lens_fid, all_lens_fid, True, False, True),
        "joint_naive_doublecount": (all_lens_fid, all_lens_fid, True, True, True),
    }
    probe_results: dict[str, dict[str, object]] = {m: {} for m in models}
    for pname, (l2, l3, i2, i2g, i3) in probe_specs.items():
        f_full = compute_joint_fisher(bank, cfg, src, l2, l3, all_cosmo, i2, i2g, i3)
        for m_name, c_names in models.items():
            probe_results[m_name][pname] = _pack_fisher(
                slice_fisher_model(f_full, c_names)
            )

    # --- Section B: Sensitivity grid over sigma_NMAD x f_out ---
    print(
        "[3/4] Running sensitivity grid (sigma_NMAD x f_out) & high-z frostz sweet-spot scan...",
        flush=True,
    )
    sigma_grid = [0.0005, 0.005, 0.010, 0.020]
    fout_grid = [0.005, 0.020, 0.050]
    sensitivity_grid: list[dict[str, object]] = []
    for sig in sigma_grid:
        for fout in fout_grid:
            hz = make_highz_frostz_bins(
                sigma_nmad=sig,
                f_out=fout,
                n_bar_h3mpc3=1.0e-3,
                z_edges=(0.55, 0.75, 0.95, 1.15),
                cosmo_bg=bank.fid,
            )
            al = lsx + hz
            f_j_full = compute_joint_fisher(
                bank, cfg, src, al, al, all_cosmo, True, False, True
            )
            f_3_full = compute_joint_fisher(
                bank, cfg, src, [], al, all_cosmo, False, False, True
            )
            entry: dict[str, object] = {
                "sigma_nmad": sig,
                "f_out": fout,
            }
            for m_name, c_names in models.items():
                entry[f"joint_{m_name}"] = _pack_fisher(
                    slice_fisher_model(f_j_full, c_names)
                )
                entry[f"3d_{m_name}"] = _pack_fisher(
                    slice_fisher_model(f_3_full, c_names)
                )
            sensitivity_grid.append(entry)

    # --- Section C: High-z frostz sweet-spot optimization ---
    z_configs = {
        "z_055_085": (0.55, 0.70, 0.85),
        "z_055_105": (0.55, 0.72, 0.88, 1.05),
        "z_055_125": (0.55, 0.72, 0.90, 1.08, 1.25),
    }
    nbar_grid = [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3]
    sig_sweet_grid = [0.005, 0.007, 0.010, 0.015, 0.020]
    sweetspot_grid: list[dict[str, object]] = []

    for z_label, z_edges in z_configs.items():
        for nbar in nbar_grid:
            for sig in sig_sweet_grid:
                hz = make_highz_frostz_bins(
                    sigma_nmad=sig,
                    f_out=0.020,
                    n_bar_h3mpc3=nbar,
                    z_edges=z_edges,
                    cosmo_bg=bank.fid,
                )
                total_deg2 = sum(b.n_arcmin2 * ARCMIN2_PER_DEG2 for b in hz)
                al = lsx + hz
                f_full = compute_joint_fisher(
                    bank, cfg, src, al, al, all_cosmo, True, False, True
                )
                f_lcdm = slice_fisher_model(f_full, models["LCDM"])
                f_w0wa = slice_fisher_model(f_full, models["w0waCDM"])
                f_mnu = slice_fisher_model(f_full, models["LCDM_mnu"])
                sweetspot_grid.append(
                    {
                        "z_label": z_label,
                        "z_max": z_edges[-1],
                        "n_bar_h3mpc3": nbar,
                        "total_surface_density_deg2": float(total_deg2),
                        "total_surface_density_arcmin2": float(
                            total_deg2 / ARCMIN2_PER_DEG2
                        ),
                        "sigma_nmad": sig,
                        "sigma_omega_m": f_lcdm.sigmas["omega_m"],
                        "sigma_S8": f_lcdm.sigmas["S_8"],
                        "sigma_h": f_lcdm.sigmas["h"],
                        "fom_om_s8": f_lcdm.fom_om_s8,
                        "sigma_w0": f_w0wa.sigmas["w0"],
                        "sigma_wa": f_w0wa.sigmas["wa"],
                        "fom_w0wa": f_w0wa.fom_w0wa,
                        "sigma_sum_mnu": f_mnu.sigmas["sum_mnu"],
                        "snr_3d": f_lcdm.snr_3d,
                    }
                )

    # --- Section D: Synthetic-likelihood validation (LRT + MCMC + nonlinear check) ---
    print(
        "[4/4] Running synthetic-likelihood validation (theory-as-data, LRT, emcee MCMC)..."
    )
    validation = run_synthetic_likelihood_validation(
        bank,
        cfg,
        src,
        all_lens_fid,
        all_lens_fid,
        models["LCDM"],
        n_lrt_mocks=200,
        run_mcmc=True,
        seed=42,
    )

    out_payload = {
        "fiducial_cosmology": cfg.cosmo.as_dict(),
        "probe_comparisons": probe_results,
        "sensitivity_grid": sensitivity_grid,
        "sweetspot_grid": sweetspot_grid,
        "validation": validation,
        "elapsed_seconds": time.time() - t_start,
    }
    out_file = args.out / "results_joint_3d_fullshape.json"
    out_file.write_text(json.dumps(out_payload, indent=2))
    print(f"Done in {time.time() - t_start:.1f}s. Saved -> {out_file}")


if __name__ == "__main__":
    main()
