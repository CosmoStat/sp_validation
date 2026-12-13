"""UNIONS 3x2pt Intrinsic Alignment self-calibration, sample-splitting, and prior study.

Quantifies:
1. Self-calibration of IA parameters (A1, eta1, A2, eta2, b_TA) and cosmology (S8, Om)
   going from Cosmic Shear alone -> 3x2pt (LSx 5-bin) -> 3x2pt (LSx + overlapping gI pairs)
   -> 3x2pt (frostz DeepOpt 5-bin) -> 3x2pt (LSx + high-z frostz 7-bin), and across
   shear scale cuts (ell_min = 300 vs 100).
2. Extra self-calibration gain from:
   - Colour-splitting UNIONS sources into Red + Blue per bin (8 source bins, informed by
     UNIONS v2.0.0 blue share [0.85, 0.79, 0.88, 0.90] and LSx blue/red IA).
   - Size-splitting UNIONS blue sources at R_e = 4.6 kpc (8 source bins, 50/50 split with
     identical n(z) and Delta A1 ~ 1.5 across bins).
   - Colour-splitting LSx lenses into Red + Blue (10 lens bins with distinct bias b_red, b_blue).
3. Cosmology recovery from external IA priors (e.g., direct LSx w_g+ calibration).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from ia_3x2pt_engine import (
    FIDUCIAL_COSMO,
    UNIONS_DZ_S_CORR,
    UNIONS_DZ_S_SIGMA,
    BinSpec,
    IAParams,
    SurveySpec,
    Theory3x2ptTATT,
    build_default_survey,
    build_fit_model,
    build_layout,
    compute_fisher,
)

F_BLUE = np.array([0.85, 0.79, 0.88, 0.90])
F_RED = 1.0 - F_BLUE


def _extract_summary(sigmas: dict[str, float]) -> dict[str, float]:
    keys = ["S8", "Omega_m", "A1", "eta1", "A2", "eta2", "b_TA"]
    out = {k: sigmas[k] for k in keys if k in sigmas}
    for k, v in sigmas.items():
        if k.startswith("A1_b"):
            out[k] = v
    return out


def _apply_external_priors(
    fisher_res: dict,
    param_names: list[str],
    base_prior_prec: np.ndarray,
    extra_sigmas: dict[str, float],
) -> dict[str, float]:
    """Recompute marginalized sigmas with updated IA priors using cached Fisher_data."""
    prec = base_prior_prec.copy()
    for k, sig in extra_sigmas.items():
        if k in param_names:
            idx = param_names.index(k)
            # Replace diagonal prior variance for this IA parameter
            prec[idx, idx] = 1.0 / (sig**2)
    ftot = fisher_res["fisher_data"] + prec
    diag_s = np.sqrt(np.diag(ftot))
    cov = np.linalg.inv(ftot / np.outer(diag_s, diag_s)) / np.outer(diag_s, diag_s)
    return dict(zip(param_names, np.sqrt(np.diag(cov)).tolist()))


def build_colour_split_source_survey(base: SurveySpec) -> tuple[SurveySpec, IAParams]:
    """Split each of 4 UNIONS source bins into Red (f_red) and Blue (f_blue) bins.

    Both halves share the bin's calibrated n(z) (with correlated dz_s across all 8 bins
    via a 0.85 intra-bin correlation) while carrying distinct red (A1=4.0) and blue
    (A1=[1.06, 0.59, 0.14, -0.27]) IA amplitudes.
    """
    new_sources: list[BinSpec] = []
    a1_bins: list[float] = []
    a1_blue = [1.06, 0.59, 0.14, -0.27]
    for j, b in enumerate(base.sources):
        # Blue sub-bin
        new_sources.append(
            BinSpec(
                name=f"{b.name}_blue",
                z=b.z,
                nz=b.nz,
                n_eff_arcmin2=b.n_eff_arcmin2 * float(F_BLUE[j]),
                z_mean=b.z_mean,
                sigma_e=b.sigma_e,
                dz_sigma=b.dz_sigma,
                m_sigma=b.m_sigma,
            )
        )
        a1_bins.append(a1_blue[j])
        # Red sub-bin
        new_sources.append(
            BinSpec(
                name=f"{b.name}_red",
                z=b.z,
                nz=b.nz,
                n_eff_arcmin2=b.n_eff_arcmin2 * float(F_RED[j]),
                z_mean=b.z_mean,
                sigma_e=b.sigma_e,
                dz_sigma=b.dz_sigma,
                m_sigma=b.m_sigma,
            )
        )
        a1_bins.append(4.0)

    # 8x8 source dz covariance: inherit 4x4 inter-bin correlation, 0.75 intra-bin red-blue corr
    dz_cov = np.zeros((8, 8), dtype=float)
    for a in range(8):
        ba, ta = divmod(a, 2)
        for c in range(8):
            bc, tc = divmod(c, 2)
            r = UNIONS_DZ_S_CORR[ba, bc]
            if ba == bc and ta != tc:
                r = 0.75
            dz_cov[a, c] = r * UNIONS_DZ_S_SIGMA[ba] * UNIONS_DZ_S_SIGMA[bc]

    s = SurveySpec(
        name=f"{base.name}_colsplit_src",
        area_deg2=base.area_deg2,
        lenses=base.lenses,
        sources=new_sources,
        ell_edges=base.ell_edges,
        ell_eff=base.ell_eff,
        shear_ell_range=base.shear_ell_range,
        lens_ell_min=base.lens_ell_min,
        lens_kmax_gg=base.lens_kmax_gg,
        lens_kmax_gl=base.lens_kmax_gl,
        include_overlapping_gl=base.include_overlapping_gl,
        source_dz_cov=dz_cov,
        include_ssc=base.include_ssc,
    )
    ia = IAParams(A1_bins=a1_bins, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0)
    return s, ia


def build_size_split_source_survey(base: SurveySpec) -> tuple[SurveySpec, IAParams]:
    """Split each of 4 UNIONS source bins 50/50 by physical size (R_e <> 4.6 kpc).

    Directly models the Pando finding (unions-blue-sources-straddle-the-crossing):
    identical n(z) for small & large halves (0.95 dz correlation), opposite IA signs
    with Delta A1 ~ 1.5 in every bin!
    """
    new_sources: list[BinSpec] = []
    a1_bins: list[float] = []
    a1_small = [1.31, 1.04, 0.86, 0.72]
    a1_large = [-0.31, -0.48, -0.67, -0.85]
    for j, b in enumerate(base.sources):
        for tag, a1_val in (("small", a1_small[j]), ("large", a1_large[j])):
            new_sources.append(
                BinSpec(
                    name=f"{b.name}_{tag}",
                    z=b.z,
                    nz=b.nz,
                    n_eff_arcmin2=0.5 * b.n_eff_arcmin2,
                    z_mean=b.z_mean,
                    sigma_e=b.sigma_e,
                    dz_sigma=b.dz_sigma,
                    m_sigma=b.m_sigma,
                )
            )
            a1_bins.append(a1_val)

    dz_cov = np.zeros((8, 8), dtype=float)
    for a in range(8):
        ba, ta = divmod(a, 2)
        for c in range(8):
            bc, tc = divmod(c, 2)
            r = UNIONS_DZ_S_CORR[ba, bc]
            if ba == bc and ta != tc:
                r = 0.95  # nearly identical Z_B distribution for small vs large
            dz_cov[a, c] = r * UNIONS_DZ_S_SIGMA[ba] * UNIONS_DZ_S_SIGMA[bc]

    s = SurveySpec(
        name=f"{base.name}_sizesplit_src",
        area_deg2=base.area_deg2,
        lenses=base.lenses,
        sources=new_sources,
        ell_edges=base.ell_edges,
        ell_eff=base.ell_eff,
        shear_ell_range=base.shear_ell_range,
        lens_ell_min=base.lens_ell_min,
        lens_kmax_gg=base.lens_kmax_gg,
        lens_kmax_gl=base.lens_kmax_gl,
        include_overlapping_gl=base.include_overlapping_gl,
        source_dz_cov=dz_cov,
        include_ssc=base.include_ssc,
    )
    ia = IAParams(A1_bins=a1_bins, A2=0.0, b_TA=0.0, eta1=0.0, eta2=0.0)
    return s, ia


def build_colour_split_lens_survey(base: SurveySpec) -> SurveySpec:
    """Split each LSx lens bin 50/50 into Red (b=1.3*b_fid) and Blue (b=0.8*b_fid)."""
    new_lenses: list[BinSpec] = []
    for b in base.lenses:
        for tag, bfac in (("red", 1.3), ("blue", 0.8)):
            new_lenses.append(
                BinSpec(
                    name=f"{b.name}_{tag}",
                    z=b.z,
                    nz=b.nz,
                    n_eff_arcmin2=0.5 * b.n_eff_arcmin2,
                    z_mean=b.z_mean,
                    bias=bfac * b.bias,
                    mag_slope=b.mag_slope,
                    dz_sigma=b.dz_sigma,
                )
            )
    return SurveySpec(
        name=f"{base.name}_colsplit_lens",
        area_deg2=base.area_deg2,
        lenses=new_lenses,
        sources=base.sources,
        ell_edges=base.ell_edges,
        ell_eff=base.ell_eff,
        shear_ell_range=base.shear_ell_range,
        lens_ell_min=base.lens_ell_min,
        lens_kmax_gg=base.lens_kmax_gg,
        lens_kmax_gl=base.lens_kmax_gl,
        include_overlapping_gl=base.include_overlapping_gl,
        source_dz_cov=base.source_dz_cov,
        include_ssc=base.include_ssc,
    )


def run_suite(out_path: Path) -> dict:
    t_start = time.time()
    ia_fid_tatt = IAParams(A1=0.70, eta1=-1.7, A2=-1.0, eta2=-2.0, b_TA=1.0)
    ia_fid_nla = IAParams(A1=0.83, eta1=0.0, A2=0.0, eta2=0.0, b_TA=0.0)

    results = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
        "probe_ladder": {},
        "splits": {},
        "external_priors": {},
    }

    # --- Part 1: Probe & lens-sample self-calibration ladder ---
    ladder_specs = [
        ("shear_first", "lsx", (300.0, 1600.0), False, ("ll",)),
        ("shear_mid", "lsx", (100.0, 1600.0), False, ("ll",)),
        ("3x2pt_lsx_std", "lsx", (300.0, 1600.0), False, ("gg", "gl", "ll")),
        ("3x2pt_lsx_overlap", "lsx", (300.0, 1600.0), True, ("gg", "gl", "ll")),
        ("3x2pt_frostz_std", "frostz", (300.0, 1600.0), False, ("gg", "gl", "ll")),
        (
            "3x2pt_lsx_frostz_std",
            "lsx_frostz",
            (300.0, 1600.0),
            False,
            ("gg", "gl", "ll"),
        ),
        (
            "3x2pt_lsx_frostz_overlap",
            "lsx_frostz",
            (300.0, 1600.0),
            True,
            ("gg", "gl", "ll"),
        ),
    ]

    cached_fishers = {}
    for label, lens_kind, shear_range, overlap, fams in ladder_specs:
        print(f"\n=== Ladder: {label} ===")
        survey = build_default_survey(
            lens_kind,
            shear_ell_range=shear_range,
            include_overlapping_gl=overlap,
        )
        engine = Theory3x2ptTATT(survey)
        layout = build_layout(survey, engine.cosmo_fid, families=fams)
        cls_fid = engine.compute_all_cls(FIDUCIAL_COSMO, ia_fid_tatt)
        cov = engine.compute_covariance(cls_fid, layout)

        entry = {"n_data": layout.n_data, "n_pairs": len(layout.pairs), "models": {}}
        for fm in ("nla", "nla_z", "nla_perbin", "tatt"):
            ia_f = ia_fid_tatt if fm == "tatt" else ia_fid_nla
            m = build_fit_model(survey, fm, families=fams, ia_fid=ia_f)
            f = compute_fisher(engine, layout, m, cov)
            entry["models"][fm] = _extract_summary(f["sigmas"])
            if label in (
                "shear_first",
                "3x2pt_lsx_std",
                "3x2pt_lsx_frostz_std",
            ) and fm in (
                "nla_z",
                "tatt",
            ):
                cached_fishers[(label, fm)] = (f, m)
            s = f["sigmas"]
            print(
                f"  {fm:10s}: S8={s['S8']:.4f}, Om={s['Omega_m']:.4f} | "
                + ", ".join(
                    f"{k}={s[k]:.3f}"
                    for k in ("A1", "eta1", "A2", "eta2", "b_TA")
                    if k in s
                )
            )
        results["probe_ladder"][label] = entry

    # --- Part 2: Colour-splitting & Size-splitting tests ---
    print("\n=== Part 2: Colour & Size Splitting Self-Calibration ===")
    base_lsx = build_default_survey(
        "lsx", shear_ell_range=(300.0, 1600.0), include_overlapping_gl=True
    )

    # 2a. Colour-split sources (4 red + 4 blue) with free per-bin A1 (8 IA params)
    #     vs unsplit 4-bin sources with free per-bin A1 (4 IA params)
    s_col, ia_col = build_colour_split_source_survey(base_lsx)
    eng_col = Theory3x2ptTATT(s_col)
    lay_col = build_layout(s_col, eng_col.cosmo_fid)
    cov_col = eng_col.compute_covariance(
        eng_col.compute_all_cls(FIDUCIAL_COSMO, ia_col), lay_col
    )
    m_col = build_fit_model(s_col, "nla_perbin", ia_fid=ia_col)
    f_col = compute_fisher(eng_col, lay_col, m_col, cov_col)
    results["splits"]["colour_split_sources_3x2pt"] = {
        "n_data": lay_col.n_data,
        "desc": "4 Red + 4 Blue source bins (8 free A1_i, 0.75 intra-bin dz corr) x LSx lenses",
        "sigmas": _extract_summary(f_col["sigmas"]),
    }
    print(
        f"  Colour-split sources (3x2pt, 8 A1_i): S8={f_col['sigmas']['S8']:.4f}, "
        f"Om={f_col['sigmas']['Omega_m']:.4f}"
    )

    # Also test colour-split sources with ONLY 2 population IA params (A1_red, A1_blue) -> via projection!
    # In the 8-bin nla_perbin basis, blue bins are [0,2,4,6] and red bins are [1,3,5,7]
    # Enforce A1_blue_i = A1_blue, A1_red_i = A1_red using Jacobian projection!
    # (Done cleanly via linear subspace mapping P: theta_sub -> theta_full)
    names_8 = m_col.param_names
    idx_blue = [names_8.index(f"A1_b{2 * j}") for j in range(4)]
    idx_red = [names_8.index(f"A1_b{2 * j + 1}") for j in range(4)]
    other_idx = [k for k in range(len(names_8)) if k not in idx_blue + idx_red]
    P = np.zeros((len(names_8), len(other_idx) + 2))
    for col_i, row_i in enumerate(other_idx):
        P[row_i, col_i] = 1.0
    for r in idx_blue:
        P[r, len(other_idx)] = 1.0
    for r in idx_red:
        P[r, len(other_idx) + 1] = 1.0
    sub_names = [names_8[k] for k in other_idx] + ["A1_blue", "A1_red"]
    F_sub_data = P.T @ f_col["fisher_data"] @ P
    # Prior on A1_blue, A1_red = flat [-5, 5]
    sub_prior = np.zeros((len(sub_names), len(sub_names)))
    for c_i, r_i in enumerate(other_idx):
        for c_j, r_j in enumerate(other_idx):
            sub_prior[c_i, c_j] = m_col.prior_prec[r_i, r_j]
    sub_prior[-2, -2] = 3.0 / 25.0
    sub_prior[-1, -1] = 3.0 / 25.0
    F_sub = F_sub_data + sub_prior
    ds = np.sqrt(np.diag(F_sub))
    cov_sub = np.linalg.inv(F_sub / np.outer(ds, ds)) / np.outer(ds, ds)
    sig_sub = dict(zip(sub_names, np.sqrt(np.diag(cov_sub)).tolist()))
    results["splits"]["colour_split_sources_2pop_3x2pt"] = {
        "n_data": lay_col.n_data,
        "desc": "4 Red + 4 Blue source bins with 2 global amplitudes (A1_blue, A1_red)",
        "sigmas": {k: sig_sub[k] for k in ("S8", "Omega_m", "A1_blue", "A1_red")},
    }
    print(
        f"  Colour-split sources (2-pop A1_blue, A1_red): S8={sig_sub['S8']:.4f}, "
        f"Om={sig_sub['Omega_m']:.4f}, sigma(A1_blue)={sig_sub['A1_blue']:.3f}, "
        f"sigma(A1_red)={sig_sub['A1_red']:.3f}"
    )

    # 2b. Size-split sources (4 small + 4 large at R_e = 4.6 kpc, identical n(z))
    s_sz, ia_sz = build_size_split_source_survey(base_lsx)
    eng_sz = Theory3x2ptTATT(s_sz)
    lay_sz = build_layout(s_sz, eng_sz.cosmo_fid)
    cov_sz = eng_sz.compute_covariance(
        eng_sz.compute_all_cls(FIDUCIAL_COSMO, ia_sz), lay_sz
    )
    m_sz = build_fit_model(s_sz, "nla_perbin", ia_fid=ia_sz)
    f_sz = compute_fisher(eng_sz, lay_sz, m_sz, cov_sz)
    # Also compute significance of measuring Delta A1 = A1_small - A1_large per bin!
    delta_a1_snr = []
    for j in range(4):
        i_sm = m_sz.param_names.index(f"A1_b{2 * j}")
        i_lg = m_sz.param_names.index(f"A1_b{2 * j + 1}")
        v = np.zeros(len(m_sz.param_names))
        v[i_sm] = 1.0
        v[i_lg] = -1.0
        sig_diff = float(math.sqrt(v @ f_sz["param_cov"] @ v))
        diff_val = ia_sz.A1_bins[2 * j] - ia_sz.A1_bins[2 * j + 1]
        delta_a1_snr.append(
            {
                "bin": j + 1,
                "delta_A1": round(diff_val, 3),
                "sigma_delta_A1": round(sig_diff, 3),
                "snr": round(diff_val / sig_diff, 2),
            }
        )
    results["splits"]["size_split_sources_3x2pt"] = {
        "n_data": lay_sz.n_data,
        "desc": "4 Small + 4 Large source bins at R_e=4.6 kpc (identical n(z), 0.95 dz corr)",
        "sigmas": _extract_summary(f_sz["sigmas"]),
        "delta_A1_detectability": delta_a1_snr,
    }
    print(
        f"  Size-split sources (3x2pt): S8={f_sz['sigmas']['S8']:.4f}, Om={f_sz['sigmas']['Omega_m']:.4f} | "
        f"Delta A1 SNR/bin = {[x['snr'] for x in delta_a1_snr]}"
    )

    # 2c. Colour-split lenses (5 Red + 5 Blue LSx lenses) with TATT sources
    s_cl = build_colour_split_lens_survey(base_lsx)
    eng_cl = Theory3x2ptTATT(s_cl)
    lay_cl = build_layout(s_cl, eng_cl.cosmo_fid)
    cov_cl = eng_cl.compute_covariance(
        eng_cl.compute_all_cls(FIDUCIAL_COSMO, ia_fid_tatt), lay_cl
    )
    m_cl = build_fit_model(s_cl, "tatt", ia_fid=ia_fid_tatt)
    f_cl = compute_fisher(eng_cl, lay_cl, m_cl, cov_cl)
    results["splits"]["colour_split_lenses_tatt"] = {
        "n_data": lay_cl.n_data,
        "desc": "5 Red + 5 Blue LSx lenses (b_red=1.3b, b_blue=0.8b) x 4 UNIONS sources (TATT)",
        "sigmas": _extract_summary(f_cl["sigmas"]),
    }
    print(
        f"  Colour-split lenses (TATT): S8={f_cl['sigmas']['S8']:.4f}, Om={f_cl['sigmas']['Omega_m']:.4f}, "
        f"A1={f_cl['sigmas']['A1']:.3f}, A2={f_cl['sigmas']['A2']:.3f}, b_TA={f_cl['sigmas']['b_TA']:.3f}"
    )

    # --- Part 3: External IA priors (e.g., from LSx direct w_g+ calibration) ---
    print("\n=== Part 3: External IA Priors ===")
    prior_scenarios = {
        "uninformative": {},
        "des_moderate": {"A1": 0.5, "eta1": 1.5, "A2": 0.5, "eta2": 1.5, "b_TA": 0.5},
        "lsx_direct_cal": {
            "A1": 0.15,
            "eta1": 0.5,
            "A2": 0.25,
            "eta2": 0.8,
            "b_TA": 0.25,
        },
        "fixed_ia": {"A1": 1e-4, "eta1": 1e-4, "A2": 1e-4, "eta2": 1e-4, "b_TA": 1e-4},
    }
    for (label, fm), (f_res, m_spec) in cached_fishers.items():
        key = f"{label}__{fm}"
        results["external_priors"][key] = {}
        for pname, pdict in prior_scenarios.items():
            sigs = _apply_external_priors(
                f_res, m_spec.param_names, m_spec.prior_prec, pdict
            )
            results["external_priors"][key][pname] = _extract_summary(sigs)
        s0 = results["external_priors"][key]["uninformative"]["S8"]
        s_lsx = results["external_priors"][key]["lsx_direct_cal"]["S8"]
        s_fix = results["external_priors"][key]["fixed_ia"]["S8"]
        print(
            f"  {key:30s}: S8 uninf={s0:.4f} -> LSx-prior={s_lsx:.4f} "
            f"({100 * (1 - s_lsx / s0):+.1f}%) -> fixed-IA={s_fix:.4f} ({100 * (1 - s_fix / s0):+.1f}%)"
        )

    results["meta"]["wall_seconds"] = round(time.time() - t_start, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(
        f"\nSaved self-calibration results to {out_path} ({results['meta']['wall_seconds']}s)"
    )
    return results


if __name__ == "__main__":
    out = Path(__file__).parent / "results" / "ia_self_calibration.json"
    run_suite(out)
