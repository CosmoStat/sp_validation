"""UNIONS 3x2pt lens tomographic binning design study.

Compares candidate lens binning designs (4 vs 5 vs 6 vs 8 bins; LSx-only vs
frostz DeepOpt vs Hybrid LSx + frostz DeepOpt vs LSx + high-z precise sample)
for:
  1. Total S_8, Omega_m, and (Omega_m, S_8) FoM
  2. Cross-bin w(theta) / C_ell^{g_i g_j} (i != j) self-calibration of lens dz
  3. Shear-ratio self-calibration of source dz (including UNIONS hazard H5:
     free source dz_4) and IA parameters (A_IA, eta_IA).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import photoz_tomo_core as core


def run_design_suite(out_path: Path) -> dict:
    z_grid, src_nz, src_cov = core.load_unions_sources()

    designs = [
        core.build_lsx_design(4),
        core.build_lsx_design(5, use_real_5bin=True),
        core.build_lsx_design(6),
        core.build_lsx_design(8),
        core.build_deepopt_design(4),
        core.build_deepopt_design(6),
        core.build_deepopt_design(8),
        core.build_hybrid_lsx_deepopt_design(4),
        core.build_hybrid_lsx_deepopt_design(6),
        core.build_hybrid_lsx_deepopt_design(8),
        core.build_hybrid_lsx_highz_precise_design(),
    ]

    # Reference cosmic-shear-only baseline (using dummy 1-bin lens with gg/gk disabled)
    t0 = time.time()
    dummy_lens = core.build_lsx_design(4)
    cfg_cs = core.ThreeXTwoConfig(
        lens_design=dummy_lens,
        z_grid=z_grid,
        source_nz=src_nz,
        source_dz_cov=src_cov,
        include_cross_gg=False,
        include_ggl=False,
        include_shear=True,
    )
    # Remove gg pairs for pure cosmic shear baseline
    m_cs = core.ThreeXTwoModel(cfg_cs)
    # Keep only kk pairs
    kk_keep = [k for k, p in enumerate(m_cs.pairs) if p[0] == "kk"]
    m_cs.pairs = [m_cs.pairs[k] for k in kk_keep]
    m_cs.ell_masks = [m_cs.ell_masks[k] for k in kk_keep]
    m_cs.n_data = sum(int(np.sum(m)) for m in m_cs.ell_masks)
    m_cs.cov = m_cs._build_knox_covariance(m_cs._fid_cl_dict)
    m_cs.inv_cov = np.linalg.inv(m_cs.cov)
    # Add tiny prior on unused lens params so Fisher is invertible
    for i in range(m_cs.n_l):
        idx_b = m_cs.param_names.index(f"b_{i}")
        m_cs.prior_prec[idx_b, idx_b] = 1.0
    res_cs = m_cs.fisher_summary()

    results = {
        "cosmic_shear_only": {
            "sigma_S8": res_cs["sigma"]["S_8"],
            "sigma_Om": res_cs["sigma"]["Omega_m"],
            "fom_om_s8": res_cs["fom_om_s8"],
            "sigma_A_IA": res_cs["sigma"]["A_IA"],
            "sigma_eta_IA": res_cs["sigma"]["eta_IA"],
            "sigma_dz_s": [res_cs["sigma"][f"dz_s_{j}"] for j in range(4)],
        },
        "designs": [],
    }

    print(
        f"Cosmic shear only: sigma(S8)={res_cs['sigma']['S_8']:.5f}, "
        f"sigma(Om)={res_cs['sigma']['Omega_m']:.5f}, FoM={res_cs['fom_om_s8']:.1f}"
    )
    print("-" * 115)
    print(
        f"{'Design':<25} {'N_d':>4} {'sig(S8)':>8} {'sig(Om)':>8} {'FoM':>7} "
        f"{'FoM_auto':>8} {'dz_l_x':>7} {'dz_l_au':>7} {'dz_l_wk':>7} {'dz_s4_H5':>8} {'sig(AIA)':>8}"
    )
    print("-" * 115)

    for des in designs:
        # 1. Full 3x2pt (auto + cross-bin gg)
        cfg_full = core.ThreeXTwoConfig(
            lens_design=des,
            z_grid=z_grid,
            source_nz=src_nz,
            source_dz_cov=src_cov,
            include_cross_gg=True,
        )
        m_full = core.ThreeXTwoModel(cfg_full)
        res_full = m_full.fisher_summary()

        # 2. Auto-only 3x2pt (no cross-bin gg)
        cfg_auto = core.ThreeXTwoConfig(
            lens_design=des,
            z_grid=z_grid,
            source_nz=src_nz,
            source_dz_cov=src_cov,
            include_cross_gg=False,
        )
        m_auto = core.ThreeXTwoModel(cfg_auto)
        res_auto = m_auto.fisher_summary()

        # 3. Weak lens dz prior (0.05) WITH cross-bin gg -> isolates pure internal self-calibration
        # Reuse Jacobian from m_full (only prior_prec changes!)
        prior_weak = m_full.prior_prec.copy()
        for i in range(des.n_bins):
            idx_dz = m_full.param_names.index(f"dz_l_{i}")
            prior_weak[idx_dz, idx_dz] = 1.0 / (0.05**2)
        cov_weak = np.linalg.inv(res_full["fisher_data"] + prior_weak)
        dz_l_weak = [
            float(
                np.sqrt(
                    cov_weak[
                        m_full.param_names.index(f"dz_l_{i}"),
                        m_full.param_names.index(f"dz_l_{i}"),
                    ]
                )
            )
            for i in range(des.n_bins)
        ]

        # 4. Shear-ratio H5 test: drop source dz_4 prior (sigma=0.15) using m_full's Jacobian!
        prior_h5 = m_full.prior_prec.copy()
        src_cov_h5 = src_cov.copy()
        src_cov_h5[3, :] = 0.0
        src_cov_h5[:, 3] = 0.0
        src_cov_h5[3, 3] = 0.15**2
        src_prec_h5 = np.linalg.inv(src_cov_h5)
        s_idx = [m_full.param_names.index(f"dz_s_{j}") for j in range(4)]
        for a in range(4):
            for b in range(4):
                prior_h5[s_idx[a], s_idx[b]] = src_prec_h5[a, b]
        cov_h5 = np.linalg.inv(res_full["fisher_data"] + prior_h5)
        sig_dz_s4_h5 = float(np.sqrt(cov_h5[s_idx[3], s_idx[3]]))
        sig_s8_h5 = float(
            np.sqrt(
                cov_h5[m_full.param_names.index("S_8"), m_full.param_names.index("S_8")]
            )
        )

        # Pure shear-ratio test on ALL source dz_s (weak source prior 0.10)
        prior_sr = m_full.prior_prec.copy()
        for a in range(4):
            for b in range(4):
                prior_sr[s_idx[a], s_idx[b]] = (1.0 / (0.10**2)) if a == b else 0.0
        cov_sr = np.linalg.inv(res_full["fisher_data"] + prior_sr)
        dz_s_sr = [float(np.sqrt(cov_sr[s_idx[j], s_idx[j]])) for j in range(4)]

        dz_l_full = [res_full["sigma"][f"dz_l_{i}"] for i in range(des.n_bins)]
        dz_l_auto = [res_auto["sigma"][f"dz_l_{i}"] for i in range(des.n_bins)]

        entry = {
            "name": des.name,
            "sample_type": des.sample_type,
            "n_bins": des.n_bins,
            "edges": [round(e, 4) for e in des.edges],
            "z_means": [round(zm, 4) for zm in des.z_means],
            "n_arcmin2": [round(n, 4) for n in des.n_arcmin2],
            "n_data_full": m_full.n_data,
            "n_data_auto": m_auto.n_data,
            "sigma_S8": res_full["sigma"]["S_8"],
            "sigma_Om": res_full["sigma"]["Omega_m"],
            "fom_om_s8": res_full["fom_om_s8"],
            "corr_om_s8": res_full["corr_om_s8"],
            "sigma_S8_auto": res_auto["sigma"]["S_8"],
            "sigma_Om_auto": res_auto["sigma"]["Omega_m"],
            "fom_om_s8_auto": res_auto["fom_om_s8"],
            "cross_gg_fom_gain_pct": 100.0
            * (res_full["fom_om_s8"] / res_auto["fom_om_s8"] - 1.0),
            "mean_sigma_dz_l_full": float(np.mean(dz_l_full)),
            "mean_sigma_dz_l_auto": float(np.mean(dz_l_auto)),
            "mean_sigma_dz_l_weakprior": float(np.mean(dz_l_weak)),
            "dz_l_shrink_vs_prior_pct": 100.0
            * (1.0 - float(np.mean(dz_l_full)) / 0.008),
            "sigma_dz_s_full": [res_full["sigma"][f"dz_s_{j}"] for j in range(4)],
            "sigma_dz_s_weakprior_sr": dz_s_sr,
            "sigma_dz_s4_H5": sig_dz_s4_h5,
            "sigma_S8_H5": sig_s8_h5,
            "sigma_A_IA": res_full["sigma"]["A_IA"],
            "sigma_eta_IA": res_full["sigma"]["eta_IA"],
        }
        results["designs"].append(entry)

        print(
            f"{des.name:<25} {m_full.n_data:>4d} {entry['sigma_S8']:>8.5f} {entry['sigma_Om']:>8.5f} "
            f"{entry['fom_om_s8']:>7.1f} {entry['fom_om_s8_auto']:>8.1f} "
            f"{entry['mean_sigma_dz_l_full']:>7.4f} {entry['mean_sigma_dz_l_auto']:>7.4f} "
            f"{entry['mean_sigma_dz_l_weakprior']:>7.4f} {sig_dz_s4_h5:>8.4f} {entry['sigma_A_IA']:>8.3f}"
        )

    results["runtime_sec"] = round(time.time() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(
        f"\nSaved tomography design summary to {out_path} ({results['runtime_sec']:.1f}s)"
    )
    return results


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results" / "tomography_design_summary.json"
    run_design_suite(out)
