"""Run the complete UNIONS + DES Y6 + DECADE + LSx joint 3x2pt Fisher forecast suite.

Produces:
  results/lcdm_forecasts.json       — Validation benchmarks, all survey combinations,
                                      and full systematics / scale-cut ablations.
  results/survey_assumptions.json   — Full provenance-tagged survey & overlap table.
  results/region_fishers.npz        — Saved regional Fisher matrices and Jacobians
                                      (reused by camb_w0wa_derivs.py for w0-wa).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from fisher_engine import (
    COSMO_PARAM_NAMES,
    COSMO_PRIOR_SIGMA,
    FIDUCIAL_COSMO,
    RegionSpec,
    combine_regions,
    compute_region_fisher,
    make_bandpowers,
)
from surveys import LensSample, load_all_surveys

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _concat_lenses(a: LensSample, b: LensSample, name: str, area_deg2: float) -> LensSample:
    """Concatenate two disjoint-in-redshift lens samples on the same footprint."""
    return LensSample(
        name=name,
        area_deg2=area_deg2,
        n_gal=np.concatenate([a.n_gal, b.n_gal]),
        nz=np.vstack([a.nz, b.nz]),
        bias=np.concatenate([a.bias, b.bias]),
        s_mag=np.concatenate([a.s_mag, b.s_mag]),
        sigma_s_mag=np.concatenate([a.sigma_s_mag, b.sigma_s_mag]),
        sigma_dz=np.concatenate([a.sigma_dz, b.sigma_dz]),
        provenance={"combined_from": f"{a.name} + {b.name}"},
    )


def _slice_lens(L: LensSample, indices: list[int], name: str) -> LensSample:
    idx = np.array(indices, dtype=int)
    return LensSample(
        name=name,
        area_deg2=L.area_deg2,
        n_gal=L.n_gal[idx],
        nz=L.nz[idx],
        bias=L.bias[idx],
        s_mag=L.s_mag[idx],
        sigma_s_mag=L.sigma_s_mag[idx],
        sigma_dz=L.sigma_dz[idx],
        provenance=dict(L.provenance),
    )


def _summarize(res: dict, label: str, area_deg2: float, notes: str = "") -> dict:
    return {
        "label": label,
        "area_deg2": round(float(area_deg2), 1),
        "n_data": res["n_data"],
        "n_params_free": res["n_params_free"],
        "S8_fid": round(float(res["S8_fid"]), 5),
        "Omega_m_fid": round(float(res["Omega_m_fid"]), 5),
        "sigma_S8": round(float(res["sigma_S8"]), 5),
        "sigma_Omega_m": round(float(res["sigma_Omega_m"]), 5),
        "sigma_sigma8": round(float(res["sigma_sigma8"]), 5),
        "rel_S8_pct": round(100.0 * res["sigma_S8"] / res["S8_fid"], 3),
        "rel_Om_pct": round(100.0 * res["sigma_Omega_m"] / res["Omega_m_fid"], 3),
        "corr_S8_Omega_m": round(float(res["corr_S8_Omega_m"]), 4),
        "cov_S8_Omega_m": res["cov_S8_Omega_m"],
        "FoM_S8_Omega_m": round(float(res["FoM_S8_Omega_m"]), 1),
        "notes": notes,
    }


def main() -> None:
    t0 = time.time()
    s = load_all_surveys()
    ov = s["overlaps"]
    W, l_eff, n_modes = make_bandpowers()

    unions = s["unions"]
    des_src = s["des_sources"]
    des_maglim = s["des_maglim"]  # bins 1, 3, 4, 5, 6 (nob2)
    # MagLim++ bins 3, 4, 5, 6 (disjoint in z from LSx L1-L5)
    des_maglim_3456 = _slice_lens(des_maglim, [1, 2, 3, 4], "des_y6_maglim_3456")
    lsx = s["lsx"]
    dec_ngc = s["decade_ngc"]
    dec_sgc = s["decade_sgc"]

    # Combined DES + LSx disjoint 9-bin lens sample: LSx L1-L5 (0.05-0.55) + MagLim++ 3,4,5,6 (0.55-1.05)
    des_lsx_maglim = _concat_lenses(lsx, des_maglim_3456, "lsx_plus_maglim3456", des_src.area_deg2)

    # ------------------------------------------------------------------
    # 1. Build reusable RegionFishers (baseline wide shear cut 20<ell<2000)
    # ------------------------------------------------------------------
    print("[1/4] Computing regional CLOE-JAX Fisher matrices (20 < ell < 2000)...", flush=True)

    # Validation benchmark: UNIONS v2 x LSx with first-release shear cut (300 < ell < 1600)
    rf_u_lsx_first = compute_region_fisher(
        RegionSpec(
            name="unions_lsx_first",
            area_deg2=ov["unions_x_lsx"]["area_deg2"],
            sources=unions,
            lenses=lsx,
            source_prefix="u",
            lens_prefix="lsx_n",
            shear_ell_range=(300.0, 1600.0),
        ),
        W, l_eff, n_modes,
    )
    rf_u_only_first = compute_region_fisher(
        RegionSpec(
            name="unions_only_first",
            area_deg2=ov["unions_only_no_lsx"]["area_deg2"],
            sources=unions,
            lenses=None,
            source_prefix="u",
            shear_ell_range=(300.0, 1600.0),
        ),
        W, l_eff, n_modes,
    )
    rf_u_shear_first = compute_region_fisher(
        RegionSpec(
            name="unions_shear_first",
            area_deg2=ov["unions_total"]["area_deg2"],
            sources=unions,
            lenses=None,
            source_prefix="u",
            shear_ell_range=(300.0, 1600.0),
        ),
        W, l_eff, n_modes,
    )

    # Uniform wide shear cut (20 < ell < 2000) for apples-to-apples multi-survey comparison
    rf_u_shear = compute_region_fisher(
        RegionSpec(
            name="unions_shear",
            area_deg2=ov["unions_total"]["area_deg2"],
            sources=unions,
            lenses=None,
            source_prefix="u",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_u_lsx = compute_region_fisher(
        RegionSpec(
            name="unions_lsx",
            area_deg2=ov["unions_x_lsx"]["area_deg2"],
            sources=unions,
            lenses=lsx,
            source_prefix="u",
            lens_prefix="lsx_n",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_u_outer = compute_region_fisher(
        RegionSpec(
            name="unions_outer_shear",
            area_deg2=ov["unions_only_no_lsx"]["area_deg2"],
            sources=unions,
            lenses=None,
            source_prefix="u",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )

    # DES Y6: shear-only, MagLim++ 3x2pt, and DES + LSx (LSx L1-L5 + MagLim 3,4,5,6)
    rf_des_shear = compute_region_fisher(
        RegionSpec(
            name="des_shear",
            area_deg2=ov["des_y6_x_lsx"]["area_deg2"],
            sources=des_src,
            lenses=None,
            source_prefix="des",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_des_3x2 = compute_region_fisher(
        RegionSpec(
            name="des_3x2_maglim",
            area_deg2=ov["des_y6_x_lsx"]["area_deg2"],
            sources=des_src,
            lenses=des_maglim,
            source_prefix="des",
            lens_prefix="des_ml",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_des_lsx_3x2 = compute_region_fisher(
        RegionSpec(
            name="des_lsx_3x2",
            area_deg2=ov["des_y6_x_lsx"]["area_deg2"],
            sources=des_src,
            lenses=des_lsx_maglim,
            source_prefix="des",
            lens_prefix="des_lsxml",  # LSx L1-5 (0..4) + MagLim 3-6 (5..8)
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )

    # DECADE NGC & SGC: full footprints (for standalone DECADE and DES+DECADE)
    rf_dec_ngc_full_shear = compute_region_fisher(
        RegionSpec(
            name="dec_ngc_full_shear",
            area_deg2=ov["decade_ngc_full"]["area_deg2"],
            sources=dec_ngc,
            lenses=None,
            source_prefix="dec_n",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_sgc_full_shear = compute_region_fisher(
        RegionSpec(
            name="dec_sgc_full_shear",
            area_deg2=ov["decade_sgc_full"]["area_deg2"],
            sources=dec_sgc,
            lenses=None,
            source_prefix="dec_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_ngc_full_lsx = compute_region_fisher(
        RegionSpec(
            name="dec_ngc_full_lsx",
            area_deg2=ov["decade_ngc_full"]["area_deg2"],
            sources=dec_ngc,
            lenses=lsx,
            source_prefix="dec_n",
            lens_prefix="lsx_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_sgc_full_lsx = compute_region_fisher(
        RegionSpec(
            name="dec_sgc_full_lsx",
            area_deg2=ov["decade_sgc_full"]["area_deg2"],
            sources=dec_sgc,
            lenses=lsx,
            source_prefix="dec_s",
            lens_prefix="lsx_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )

    # DECADE NGC & SGC independent of UNIONS (overlap subtracted so ZERO double-counting!)
    rf_dec_ngc_indep_shear = compute_region_fisher(
        RegionSpec(
            name="dec_ngc_indep_shear",
            area_deg2=ov["decade_ngc_indep"]["area_deg2"],
            sources=dec_ngc,
            lenses=None,
            source_prefix="dec_n",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_sgc_indep_shear = compute_region_fisher(
        RegionSpec(
            name="dec_sgc_indep_shear",
            area_deg2=ov["decade_sgc_indep"]["area_deg2"],
            sources=dec_sgc,
            lenses=None,
            source_prefix="dec_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_ngc_indep_lsx = compute_region_fisher(
        RegionSpec(
            name="dec_ngc_indep_lsx",
            area_deg2=ov["decade_ngc_indep"]["area_deg2"],
            sources=dec_ngc,
            lenses=lsx,
            source_prefix="dec_n",
            lens_prefix="lsx_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )
    rf_dec_sgc_indep_lsx = compute_region_fisher(
        RegionSpec(
            name="dec_sgc_indep_lsx",
            area_deg2=ov["decade_sgc_indep"]["area_deg2"],
            sources=dec_sgc,
            lenses=lsx,
            source_prefix="dec_s",
            lens_prefix="lsx_s",
            shear_ell_range=(20.0, 2000.0),
        ),
        W, l_eff, n_modes,
    )

    # LSx outer clustering-only region (outside all 3 shear footprints)
    rf_lsx_outer = compute_region_fisher(
        RegionSpec(
            name="lsx_outer_gg",
            area_deg2=ov["lsx_outer_clustering_only"]["area_deg2"],
            sources=None,
            lenses=lsx,
            lens_prefix="lsx_s",
        ),
        W, l_eff, n_modes,
    )

    print(f"  Core regions computed in {time.time() - t0:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # 2. Evaluate all survey combinations
    # ------------------------------------------------------------------
    print("[2/4] Evaluating survey combinations...", flush=True)
    combos = {}

    def _add(key, label, regs, notes="", **kw):
        res = combine_regions(regs, **kw)
        area = sum(r.area_deg2 for r in regs)
        combos[key] = _summarize(res, label, area, notes)
        print(
            f"  {key:28s}: s(S8)={res['sigma_S8']:.4f} ({100*res['sigma_S8']/res['S8_fid']:.2f}%), "
            f"s(Om)={res['sigma_Omega_m']:.4f}, FoM={res['FoM_S8_Omega_m']:6.0f}  [A={area:.0f}]",
            flush=True,
        )
        return res

    # Validation benchmarks
    _add("bench_unions_shear_first", "UNIONS v2 shear (300<l<1600)", [rf_u_shear_first], "First-release shear cut benchmark")
    _add("bench_unions_lsx_first", "UNIONS v2 + LSx 3x2pt (300<l<1600)", [rf_u_lsx_first, rf_u_only_first], "Benchmark vs unions-3x2pt-forecast (Fisher 0.0196, 0.034)")

    # Single surveys (uniform 20 < ell < 2000)
    _add("unions_shear", "UNIONS v2 shear", [rf_u_shear], "4582 deg2, 4 bins")
    _add("unions_lsx", "UNIONS v2 + LSx 3x2pt", [rf_u_lsx, rf_u_outer], "4099 deg2 3x2pt + 483 deg2 shear")
    _add("des_shear", "DES Y6 shear", [rf_des_shear], "4031 deg2, 4 bins")
    _add("des_3x2", "DES Y6 3x2pt (MagLim++)", [rf_des_3x2], "4031 deg2, MagLim++ nob2 (5 bins)")
    _add("des_lsx", "DES Y6 + LSx 3x2pt", [rf_des_lsx_3x2], "4031 deg2, LSx L1-5 + MagLim 3-6 (9 disjoint bins)")
    _add("decade_ngc_shear", "DECADE NGC shear", [rf_dec_ngc_full_shear], "5412 deg2 (arXiv:2502.17674)")
    _add("decade_shear", "DECADE (NGC+SGC) shear", [rf_dec_ngc_full_shear, rf_dec_sgc_full_shear], "8768 deg2 (NGC 5412 + SGC 3356)")
    _add("decade_lsx", "DECADE + LSx 3x2pt", [rf_dec_ngc_full_lsx, rf_dec_sgc_full_lsx], "8768 deg2 DECADE x LSx L1-5")

    # Pairwise combinations (overlap handled!)
    _add("unions_des_3x2", "UNIONS + DES Y6 (3x2pt)", [rf_u_shear, rf_des_3x2], "UNIONS shear + DES Y6 3x2pt (overlap 11 deg2 negligible)")
    _add("unions_des_lsx", "UNIONS + DES Y6 + LSx", [rf_u_lsx, rf_u_outer, rf_des_lsx_3x2], "UNIONS x LSx + DES x (LSx+MagLim3-6)")
    _add("unions_decade_shear", "UNIONS + DECADE (shear)", [rf_u_shear, rf_dec_ngc_indep_shear, rf_dec_sgc_indep_shear], "Overlap upper bound 949 deg2 subtracted from DECADE")
    _add("unions_decade_lsx", "UNIONS + DECADE + LSx", [rf_u_lsx, rf_u_outer, rf_dec_ngc_indep_lsx, rf_dec_sgc_indep_lsx], "Overlap 949 deg2 subtracted from DECADE")
    _add("des_decade_shear", "DES Y6 + DECADE (shear)", [rf_des_shear, rf_dec_ngc_full_shear, rf_dec_sgc_full_shear], "DECam 12.8k shear (zero overlap by construction)")
    _add("des_decade_3x2", "DES Y6 (3x2pt) + DECADE (shear)", [rf_des_3x2, rf_dec_ngc_full_shear, rf_dec_sgc_full_shear], "Zero overlap by construction")
    _add("des_decade_lsx", "DES Y6 + DECADE + LSx", [rf_des_lsx_3x2, rf_dec_ngc_full_lsx, rf_dec_sgc_full_lsx], "DECam 12.8k + LSx + MagLim 3-6")

    # Full 3-survey shear-only and full 4-survey 3x2pt!
    _add("all_shear", "UNIONS + DES + DECADE (shear)", [rf_u_shear, rf_des_shear, rf_dec_ngc_indep_shear, rf_dec_sgc_indep_shear], "16,433 deg2 unique shear sky")
    full_regs = [rf_u_lsx, rf_u_outer, rf_des_lsx_3x2, rf_dec_ngc_indep_lsx, rf_dec_sgc_indep_lsx]
    _add("full_3x2", "UNIONS + DES + DECADE + LSx", full_regs, "16,433 deg2 unique sky (UNIONS-DECADE 949 deg2 subtracted)")
    _add("full_3x2_plus_outer_lsx", "Full + outer LSx gg", full_regs + [rf_lsx_outer], "Adds ~3345 deg2 outer LSx-only clustering")
    _add(
        "full_3x2_no_ov_sub",
        "Full (no UNIONS-DECADE sub)",
        [rf_u_lsx, rf_u_outer, rf_des_lsx_3x2, rf_dec_ngc_full_lsx, rf_dec_sgc_full_lsx],
        "Sensitivity check if UNIONS-DECADE overlap = 0",
    )

    # ------------------------------------------------------------------
    # 3. Systematics ablation on the full combination
    # ------------------------------------------------------------------
    print("[3/4] Running systematics ablation on full combination...", flush=True)
    ablation = {}

    def _ablate(key, label, **kw):
        res = combine_regions(full_regs, **kw)
        ablation[key] = _summarize(res, label, sum(r.area_deg2 for r in full_regs))
        base_s8 = combos["full_3x2"]["sigma_S8"]
        base_om = combos["full_3x2"]["sigma_Omega_m"]
        base_fom = combos["full_3x2"]["FoM_S8_Omega_m"]
        ablation[key]["gain_S8_pct"] = round(100.0 * (1.0 - res["sigma_S8"] / base_s8), 2)
        ablation[key]["gain_Om_pct"] = round(100.0 * (1.0 - res["sigma_Omega_m"] / base_om), 2)
        ablation[key]["fom_ratio"] = round(res["FoM_S8_Omega_m"] / base_fom, 3)
        print(
            f"  {key:24s}: s(S8)={res['sigma_S8']:.4f} ({ablation[key]['gain_S8_pct']:+.1f}%), "
            f"s(Om)={res['sigma_Omega_m']:.4f} ({ablation[key]['gain_Om_pct']:+.1f}%), "
            f"FoM x{ablation[key]['fom_ratio']:.2f}",
            flush=True,
        )

    _ablate("baseline", "Baseline (all systematics free)")
    _ablate("fix_baryons", "Fix baryons (log10 T_AGN)", fix_params=["HMCode_logT_AGN"])
    _ablate("fix_ia", "Fix IA (A_IA, eta_IA)", fix_params=["A_IA", "eta_IA"])
    _ablate("fix_source_dz", "Fix source photo-z (Delta z_L)", fix_prefixes=["delta_z_L_"])
    _ablate("fix_m", "Fix shear calibration (m_i)", fix_prefixes=["__m_"])
    _ablate("fix_lens_bias", "Fix lens bias (b_i)", fix_prefixes=["bias_"])
    _ablate("fix_lens_dz_mag", "Fix lens dz + magnification", fix_prefixes=["delta_z_G_", "mag_slope_"])
    _ablate("fix_baryons_and_ia", "Fix baryons + IA", fix_params=["HMCode_logT_AGN", "A_IA", "eta_IA"])
    _ablate(
        "fix_all_sys",
        "Fix all systematics (stat floor)",
        fix_params=["HMCode_logT_AGN", "A_IA", "eta_IA"],
        fix_prefixes=["delta_z_L_", "__m_", "bias_", "delta_z_G_", "mag_slope_"],
    )

    # Extra stress tests: independent per-survey IA, conservative shear lmax=1000, UNIONS first-release cut
    print("[4/4] Running independent-IA and scale-cut stress tests...", flush=True)
    full_indep_ia = [
        compute_region_fisher(
            RegionSpec(
                name="u_lsx_indep_ia", area_deg2=ov["unions_x_lsx"]["area_deg2"],
                sources=unions, lenses=lsx, source_prefix="u", lens_prefix="lsx_n",
                ia_prefix="u_ia", shear_ell_range=(20.0, 2000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="u_out_indep_ia", area_deg2=ov["unions_only_no_lsx"]["area_deg2"],
                sources=unions, lenses=None, source_prefix="u",
                ia_prefix="u_ia", shear_ell_range=(20.0, 2000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="des_indep_ia", area_deg2=ov["des_y6_x_lsx"]["area_deg2"],
                sources=des_src, lenses=des_lsx_maglim, source_prefix="des", lens_prefix="des_lsxml",
                ia_prefix="des_ia", shear_ell_range=(20.0, 2000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="dec_n_indep_ia", area_deg2=ov["decade_ngc_indep"]["area_deg2"],
                sources=dec_ngc, lenses=lsx, source_prefix="dec_n", lens_prefix="lsx_s",
                ia_prefix="dec_ia", shear_ell_range=(20.0, 2000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="dec_s_indep_ia", area_deg2=ov["decade_sgc_indep"]["area_deg2"],
                sources=dec_sgc, lenses=lsx, source_prefix="dec_s", lens_prefix="lsx_s",
                ia_prefix="dec_ia", shear_ell_range=(20.0, 2000.0),
            ), W, l_eff, n_modes,
        ),
    ]
    res_indep_ia = combine_regions(full_indep_ia)
    ablation["indep_survey_ia"] = _summarize(
        res_indep_ia, "Independent per-survey IA (3x NLA)", sum(r.area_deg2 for r in full_indep_ia)
    )
    ablation["indep_survey_ia"]["gain_S8_pct"] = round(
        100.0 * (1.0 - res_indep_ia["sigma_S8"] / combos["full_3x2"]["sigma_S8"]), 2
    )
    ablation["indep_survey_ia"]["gain_Om_pct"] = round(
        100.0 * (1.0 - res_indep_ia["sigma_Omega_m"] / combos["full_3x2"]["sigma_Omega_m"]), 2
    )
    ablation["indep_survey_ia"]["fom_ratio"] = round(
        res_indep_ia["FoM_S8_Omega_m"] / combos["full_3x2"]["FoM_S8_Omega_m"], 3
    )
    print(
        f"  {'indep_survey_ia':24s}: s(S8)={res_indep_ia['sigma_S8']:.4f} "
        f"({ablation['indep_survey_ia']['gain_S8_pct']:+.1f}%), "
        f"s(Om)={res_indep_ia['sigma_Omega_m']:.4f} ({ablation['indep_survey_ia']['gain_Om_pct']:+.1f}%)",
        flush=True,
    )

    # Conservative shear scale cut (ell_max = 1000)
    full_lmax1000 = [
        compute_region_fisher(
            RegionSpec(
                name="u_lsx_l1000", area_deg2=ov["unions_x_lsx"]["area_deg2"],
                sources=unions, lenses=lsx, source_prefix="u", lens_prefix="lsx_n",
                shear_ell_range=(20.0, 1000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="u_out_l1000", area_deg2=ov["unions_only_no_lsx"]["area_deg2"],
                sources=unions, lenses=None, source_prefix="u",
                shear_ell_range=(20.0, 1000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="des_l1000", area_deg2=ov["des_y6_x_lsx"]["area_deg2"],
                sources=des_src, lenses=des_lsx_maglim, source_prefix="des", lens_prefix="des_lsxml",
                shear_ell_range=(20.0, 1000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="dec_n_l1000", area_deg2=ov["decade_ngc_indep"]["area_deg2"],
                sources=dec_ngc, lenses=lsx, source_prefix="dec_n", lens_prefix="lsx_s",
                shear_ell_range=(20.0, 1000.0),
            ), W, l_eff, n_modes,
        ),
        compute_region_fisher(
            RegionSpec(
                name="dec_s_l1000", area_deg2=ov["decade_sgc_indep"]["area_deg2"],
                sources=dec_sgc, lenses=lsx, source_prefix="dec_s", lens_prefix="lsx_s",
                shear_ell_range=(20.0, 1000.0),
            ), W, l_eff, n_modes,
        ),
    ]
    res_l1000 = combine_regions(full_lmax1000)
    ablation["shear_lmax_1000"] = _summarize(
        res_l1000, "Conservative shear cut (ell_max=1000)", sum(r.area_deg2 for r in full_lmax1000)
    )
    ablation["shear_lmax_1000"]["gain_S8_pct"] = round(
        100.0 * (1.0 - res_l1000["sigma_S8"] / combos["full_3x2"]["sigma_S8"]), 2
    )
    ablation["shear_lmax_1000"]["gain_Om_pct"] = round(
        100.0 * (1.0 - res_l1000["sigma_Omega_m"] / combos["full_3x2"]["sigma_Omega_m"]), 2
    )
    ablation["shear_lmax_1000"]["fom_ratio"] = round(
        res_l1000["FoM_S8_Omega_m"] / combos["full_3x2"]["FoM_S8_Omega_m"], 3
    )

    # Save survey assumptions manifest
    assumptions = {
        "fiducial_cosmology": FIDUCIAL_COSMO,
        "cosmo_prior_sigma": COSMO_PRIOR_SIGMA,
        "scale_cuts": {
            "shear_ell_range_baseline": [20, 2000],
            "shear_ell_range_first_release_benchmark": [300, 1600],
            "lens_ell_min": 20,
            "lens_k_max_gg_h_Mpc": 0.20,
            "lens_k_max_gl_h_Mpc": 0.15,
            "lens_source_rule": "<z_lens> < <z_source> - 0.05",
        },
        "overlaps": ov,
        "surveys": {},
    }
    for k in ["unions", "des_sources", "decade_ngc", "decade_sgc"]:
        obj = s[k]
        assumptions["surveys"][k] = {
            "type": "source",
            "area_deg2": obj.area_deg2,
            "n_eff": obj.n_eff.tolist(),
            "n_eff_total": float(obj.n_eff.sum()),
            "sigma_e": obj.sigma_e.tolist(),
            "mean_z": np.round(obj.mean_z, 4).tolist(),
            "sigma_dz": np.round(obj.sigma_dz, 5).tolist(),
            "sigma_m": np.round(obj.sigma_m, 5).tolist(),
            "provenance": obj.provenance,
        }
    for k in ["des_maglim", "lsx"]:
        obj = s[k]
        assumptions["surveys"][k] = {
            "type": "lens",
            "area_deg2": obj.area_deg2,
            "n_gal": obj.n_gal.tolist(),
            "n_gal_total": float(obj.n_gal.sum()),
            "mean_z": np.round(obj.mean_z, 4).tolist(),
            "bias": np.round(obj.bias, 4).tolist(),
            "s_mag": np.round(obj.s_mag, 4).tolist(),
            "sigma_s_mag": np.round(obj.sigma_s_mag, 4).tolist(),
            "sigma_dz": np.round(obj.sigma_dz, 5).tolist(),
            "provenance": obj.provenance,
        }

    (OUT_DIR / "survey_assumptions.json").write_text(json.dumps(assumptions, indent=2))
    (OUT_DIR / "lcdm_forecasts.json").write_text(
        json.dumps(
            {
                "combos": combos,
                "ablation": ablation,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )

    # Save regional matrices needed by camb_w0wa_derivs.py
    save_dict = {}
    for rf in [
        rf_u_lsx, rf_u_outer, rf_des_3x2, rf_des_lsx_3x2,
        rf_dec_ngc_indep_lsx, rf_dec_sgc_indep_lsx, rf_u_shear,
    ]:
        pre = rf.name
        save_dict[f"{pre}__param_names"] = np.array(rf.param_names, dtype=object)
        save_dict[f"{pre}__jacobian"] = rf.jacobian
        save_dict[f"{pre}__cov_tot"] = rf.cov_g + rf.cov_ssc
        save_dict[f"{pre}__pair_meta"] = np.array(rf.pair_meta, dtype=object)
        save_dict[f"{pre}__area"] = np.array([rf.area_deg2])
        save_dict[f"{pre}__cl_fid"] = rf.cl_fid
    save_dict["l_eff"] = l_eff
    save_dict["W_bp"] = W
    save_dict["derived_S8_jac"] = rf_u_lsx.derived_jac["S8"]
    save_dict["derived_Om_jac"] = rf_u_lsx.derived_jac["Omega_m"]
    np.savez_compressed(OUT_DIR / "region_fishers.npz", **save_dict)
    print(f"Done in {time.time() - t0:.1f}s. Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
