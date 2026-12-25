"""Physics decomposition of UNIONS 15 small-scale ratios and synergy with
Murray et al. (2026) A2=0 per-bin IA priors and overlapping lens-source pairs.

Strictly uses ONLY synthetic/noiseless mocks and survey covariances (zero blinded data).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sacc
from test_unions_mocks_and_blinding import (
    _build_unions_model,
    _theta_for_truth,
    fisher_summary,
)

from sp_validation import sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import shear_ratio as sr
from sp_validation.cloe import theory as cloe_theory
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIONS_RECIPE = REPO_ROOT / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
UNIONS_REAL_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/real/vector.sacc"
)
UNIONS_HARM_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/harmonic/vector.sacc"
)
FIVEBAND_DIR = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/fiveband_forecast")
OUT_PATH = Path(
    "/n23data1/cdaley/3x2pt/shear-ratio/out/unions_mocks/physics_and_ia_synergy.json"
)


def _eval_ratios_for_params(s_ref, sv, params, *, magnification=True):
    """Evaluate exact 15 small-scale shear ratios at ``params`` using fixed UNIONS weights."""
    nz_modes, _ = NzModes.load(sv["probe"]["nz_modes"])
    sr_data = sr.build_shear_ratio_data(
        s_ref,
        engine=sv["probe"]["engine"],
        reference=sv.reference,
        fiducial={**sv.truth, "b_TA": 1.0},
        fixed=sv.fixed,
        r_min=2.0,
        r_max=6.0,
        lens_bins=[0, 1, 2, 3, 4],
        ref_source_bin=3,
        xi_operator="angular",
        xi_lmax=25000,
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=magnification,
        n_massive_nu=1,
        nz_modes=nz_modes,
        galaxies_trace="cb",
        nbody_power=True,
        cov_method="analytic",
    )
    fid_full = sr._normalize_fiducial_params(
        sv.reference,
        sv.fixed,
        params,
        gc_bins=sr_data.vector.gc_bins,
        wl_bins=sr_data.vector.wl_bins,
        nz_modes=nz_modes,
        n_massive_nu=1,
        feedback=True,
    )
    th = cloe_theory.CloeTheory(
        sr_data.vector,
        basis=sr.Basis.from_names(fid_full),
        m_nu=fid_full.get("m_nu"),
        correction_reference=sv.reference,
    )
    gt = np.asarray(
        th.predict_vector(
            lambda n, default=0.0: jnp.asarray(fid_full.get(n, default), float)
        )[0],
        dtype=float,
    )
    r = sr._eval_ratios_numpy(gt, sr_data.specs, sr_data.method)
    return sr_data, r


def analyze_ratio_physics(s_real: sacc.Sacc) -> dict:
    """Decompose all 15 UNIONS ratios into pure lensing, magnification, and IA signals."""
    sv = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    base = {k: v for k, v in sv.truth.items() if k not in ("A_IA", "eta_IA")}
    p_zero_ia = {**base, "A_IA_0": 0.0, "A_IA_1": 0.0, "A_IA_2": 0.0, "A_IA_3": 0.0, "b_TA": 0.0}
    p_popmix = {**base, "A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01, "b_TA": 0.0}
    p_m26 = {**base, "A_IA_0": 0.80, "A_IA_1": 0.45, "A_IA_2": 0.00, "A_IA_3": -0.35, "b_TA": -0.30}
    p_m26_bta1 = {**p_m26, "b_TA": 1.0}

    sr_ref, r_lens = _eval_ratios_for_params(s_real, sv, p_zero_ia, magnification=False)
    _, r_lens_mag = _eval_ratios_for_params(s_real, sv, p_zero_ia, magnification=True)
    _, r_popmix = _eval_ratios_for_params(s_real, sv, p_popmix, magnification=True)
    _, r_m26 = _eval_ratios_for_params(s_real, sv, p_m26, magnification=True)
    _, r_m26_bta1 = _eval_ratios_for_params(s_real, sv, p_m26_bta1, magnification=True)

    sig = np.sqrt(np.diag(sr_ref.cov))
    rows = []
    for i, lbl in enumerate(sr_ref.labels):
        rows.append(
            {
                "label": lbl,
                "sigma_R": float(sig[i]),
                "R_lens": float(r_lens[i]),
                "dR_mag_sigma": float((r_lens_mag[i] - r_lens[i]) / sig[i]),
                "dR_popmix_ia_sigma": float((r_popmix[i] - r_lens_mag[i]) / sig[i]),
                "dR_m26_ia_sigma": float((r_m26[i] - r_lens_mag[i]) / sig[i]),
                "dR_bta_shift_sigma": float((r_m26_bta1[i] - r_m26[i]) / sig[i]),
            }
        )
    print("\n=== 15-RATIO PHYSICAL DECOMPOSITION (UNIONS v2.0.1, 2-6 Mpc/h) ===", flush=True)
    print(f"{'Ratio':12s} {'R_lens':>7s} {'sig_R':>7s} {'mag/s':>7s} {'popIA/s':>8s} {'m26IA/s':>8s} {'dbTA/s':>7s}")
    for r in rows:
        print(
            f"{r['label']:12s} {r['R_lens']:7.3f} {r['sigma_R']:7.4f} "
            f"{r['dR_mag_sigma']:+7.2f} {r['dR_popmix_ia_sigma']:+8.2f} "
            f"{r['dR_m26_ia_sigma']:+8.2f} {r['dR_bta_shift_sigma']:+7.2f}"
        )
    return {
        "per_ratio": rows,
        "chi2_mag_total": float((r_lens_mag - r_lens) @ (sr_ref.icov @ (r_lens_mag - r_lens))),
        "chi2_popmix_ia_total": float((r_popmix - r_lens_mag) @ (sr_ref.icov @ (r_popmix - r_lens_mag))),
        "chi2_m26_ia_total": float((r_m26 - r_lens_mag) @ (sr_ref.icov @ (r_m26 - r_lens_mag))),
        "chi2_bta_shift_total": float((r_m26_bta1 - r_m26) @ (sr_ref.icov @ (r_m26_bta1 - r_m26))),
    }


def _configure_m26(sv: Survey, *, fix_a2: bool = True, flat_prior: bool = False) -> Survey:
    """Apply intrinsic-alignment-review's Murray+26 recommendation:
    per-bin A_IA ~ N([0.80, 0.45, 0.00, -0.35], 0.75) (or flat [-3, 3]), free b_TA in [-2, 2],
    with either A2_IA = eta2_IA = 0 (fix_a2=True) or free (A2_IA, eta2_IA).
    """
    cosmo_p = sv.recipe["priors"]["cosmology"]
    cosmo_p["b_TA"] = {"dist": "flat", "min": -2.0, "max": 2.0}
    if flat_prior:
        sv.recipe["priors"]["sources"]["A_IA_{i}"] = {
            "dist": "flat",
            "min": -3.0,
            "max": 3.0,
        }
    else:
        sv.recipe["priors"]["sources"]["A_IA_{i}"] = {
            "dist": "norm",
            "loc": [0.80, 0.45, 0.00, -0.35],
            "scale": 0.75,
        }
    fixed_r = sv.recipe.setdefault("fixed", {})
    fixed_r.pop("b_TA", None)
    if fix_a2:
        cosmo_p.pop("A2_IA", None)
        cosmo_p.pop("eta2_IA", None)
        fixed_r["A2_IA"] = 0.0
        fixed_r["eta2_IA"] = 0.0
        assert "A2_IA" not in sv.priors and "eta2_IA" not in sv.priors
        assert sv.fixed["A2_IA"] == 0.0
    else:
        assert "A2_IA" in sv.priors and "eta2_IA" in sv.priors
    return sv


def analyze_ia_review_synergy(s_real_v2: sacc.Sacc, s_harm_v2: sacc.Sacc) -> dict:
    """Compare 12-pair vs 16-pair (overlapping) x (no-SR vs +SR) under both:
    (a) current baseline (free A2, +-0.50 prior) and
    (b) Murray+26 A2=0, [0.80, 0.45, 0.00, -0.35] +- 0.75 prior,
    on both UNIONS v2.0.1 and 5-band full area (5,700 deg^2, n_eff=13.3).
    """
    pairs_12 = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 1], [1, 2], [1, 3],
                [2, 2], [2, 3], [3, 2], [3, 3], [4, 3]]
    # Add the 4 overlapping pairs (L1xS0, L2xS1, L3xS1, L4xS2) flagged by intrinsic-alignment-review
    pairs_16 = sorted(pairs_12 + [[1, 0], [2, 1], [3, 1], [4, 2]])

    s_real_5b = sacc.Sacc.load_fits(str(FIVEBAND_DIR / "fiveband_real.sacc"))
    s_harm_5b = sacc.Sacc.load_fits(str(FIVEBAND_DIR / "fiveband_harm.sacc"))
    fb_survey = str(FIVEBAND_DIR / "survey_fiveband_5700.json")

    out = {}
    for survey_tag, s_r, s_h, sv_kw in [
        ("v2_0_1", s_real_v2, s_harm_v2, {}),
        ("fiveband_5700", s_real_5b, s_harm_5b, {"survey": fb_survey}),
    ]:
        out[survey_tag] = {}
        for ia_tag, m26_kw, ia_truth in [
            (
                "current_tatt_pm05",
                None,
                {"A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01, "b_TA": 0.0},
            ),
            (
                "m26_freeA2_pm075",
                dict(fix_a2=False, flat_prior=False),
                {"A_IA_0": 0.80, "A_IA_1": 0.45, "A_IA_2": 0.00, "A_IA_3": -0.35, "b_TA": -0.30},
            ),
            (
                "m26_freeA2_flat3",
                dict(fix_a2=False, flat_prior=True),
                {"A_IA_0": 0.80, "A_IA_1": 0.45, "A_IA_2": 0.00, "A_IA_3": -0.35, "b_TA": -0.30},
            ),
            (
                "m26_a2zero_pm075",
                dict(fix_a2=True, flat_prior=False),
                {"A_IA_0": 0.80, "A_IA_1": 0.45, "A_IA_2": 0.00, "A_IA_3": -0.35, "b_TA": -0.30},
            ),
        ]:
            sv = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta", **sv_kw)
            if survey_tag == "fiveband_5700":
                sv.recipe["lenses"]["area_deg2"] = 5700.0
                cov_m = np.full((4, 4), 0.7 * 0.008**2)
                np.fill_diagonal(cov_m, 0.008**2)
                cov_m[3, 3] += 0.005**2
                rel = sv.recipe["sources"]["release"]
                sv.recipe["releases"][rel]["shear_bias"] = {
                    "mean": [0.0, 0.0, 0.0, 0.0],
                    "covariance": cov_m.tolist(),
                }
            if m26_kw is not None:
                _configure_m26(sv, **m26_kw)
            nz_modes, _ = NzModes.load(sv["probe"]["nz_modes"])

            res = {}
            for pair_tag, pair_list in [("12pairs", pairs_12), ("16pairs", pairs_16)]:
                sv.recipe["real_cuts"]["first"]["lens_source_pairs"] = pair_list
                sv.recipe["cuts"]["first"]["lens_source_pairs"] = pair_list
                for cfg_tag, kw in [
                    ("real_no_sr", dict(space="real", families=("GG", "GL", "LL"), with_sr=False)),
                    ("real_sr", dict(space="real", families=("GG", "GL", "LL"), with_sr=True)),
                    ("real_sr_L0123", dict(space="real", families=("GG", "GL", "LL"), with_sr=True, lens_bins=[0, 1, 2, 3])),
                    ("harm_no_sr", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=False)),
                    ("harm_sr", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=True)),
                ]:
                    if pair_tag == "16pairs" and cfg_tag == "real_sr_L0123":
                        continue
                    m = _build_unions_model(sv, s_r, s_harm=s_h, **kw)
                    t0 = _theta_for_truth(sv, m, ia_truth)
                    f = fisher_summary(m, sv.priors, t0, nz_modes)
                    res[f"{pair_tag}_{cfg_tag}"] = {
                        k: f[k]
                        for k in ("S8", "Omega_m", "b_TA", "A_IA_0", "A_IA_1", "A_IA_2", "A_IA_3",
                                  "delta_z_L0", "delta_z_L1", "delta_z_L2", "delta_z_L3")
                        if k in f
                    }
            # Also shear vs shear+SR and SR-only once per (survey, ia)
            for cfg_tag, kw in [
                ("sr_only", dict(space="real", families=("GL",), sr_standalone=True)),
                ("shear_no_sr", dict(space="real", families=("LL",), with_sr=False)),
                ("shear_sr", dict(space="real", families=("LL",), with_sr=True)),
            ]:
                m = _build_unions_model(sv, s_r, s_harm=s_h, **kw)
                t0 = _theta_for_truth(sv, m, ia_truth)
                f = fisher_summary(m, sv.priors, t0, nz_modes)
                res[cfg_tag] = {
                    k: f[k]
                    for k in ("S8", "Omega_m", "b_TA", "A_IA_0", "A_IA_1", "A_IA_2", "A_IA_3",
                              "delta_z_L0", "delta_z_L1", "delta_z_L2", "delta_z_L3")
                    if k in f
                }
            out[survey_tag][ia_tag] = res
            print(f"\n=== [{survey_tag} | {ia_tag}] ===", flush=True)
            for k, v in res.items():
                print(
                    f"  {k:22s}: S8={v['S8']:.4f} Om={v['Omega_m']:.4f} "
                    f"bTA={v['b_TA']:.3f} A0..3={[round(v[f'A_IA_{i}'], 3) for i in range(4)]} "
                    f"dz0..1=({v['delta_z_L0']:.4f},{v['delta_z_L1']:.4f})",
                    flush=True,
                )
    return out


def check_xcov_conditioning(s_real: sacc.Sacc) -> dict:
    """Verify correlation-scaled Cholesky vs raw inv on real UNIONS 3x2pt+SR joint cov."""
    sv = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    m = _build_unions_model(sv, s_real, space="real", with_sr=True, include_cross_cov=True)
    # Build c_joint directly to inspect condition number raw vs correlation-scaled
    sc = dict(sv["real_cuts"]["first"], families=["GG", "GL", "LL"], statistic="xi", reference=sv.reference)
    kept = cloe_data.cut(s_real, **sc)
    rows_main = sr._map_dv_rows_to_sacc(s_real, kept, m.base_vector)
    cov_full = np.asarray(s_real.covariance.dense, float)
    c_mm = np.asarray(m.base_vector.cov, float)
    c_mr = cov_full[np.ix_(rows_main, m.sr_data.sacc_rows)] @ m.sr_data.jacobian.T
    c_rr = np.asarray(m.sr_data.cov, float)
    c_joint = 0.5 * (np.block([[c_mm, c_mr], [c_mr.T, c_rr]]) + np.block([[c_mm, c_mr], [c_mr.T, c_rr]]).T)
    s = np.sqrt(np.diag(c_joint))
    corr = c_joint / np.outer(s, s)
    cond_raw = float(np.linalg.cond(c_joint))
    cond_corr = float(np.linalg.cond(corr))
    # Compare chi2 at fiducial point using raw inv vs cho_solve
    ic_raw = np.linalg.inv(c_joint)
    if m.base_vector.point_mass_templates is not None:
        u_pm = np.vstack([m.base_vector.point_mass_templates, np.zeros((m.sr_data.n_ratios, m.base_vector.point_mass_templates.shape[1]))])
        ic_raw = cloe_data.point_mass_icov(ic_raw, u_pm)
    if m.base_vector.white_templates is not None:
        u_w = np.vstack([m.base_vector.white_templates, np.zeros((m.sr_data.n_ratios, m.base_vector.white_templates.shape[1]))])
        ic_raw = cloe_data.point_mass_icov(ic_raw, u_w)
    rel_diff = float(np.linalg.norm(m.joint_icov - ic_raw) / np.linalg.norm(m.joint_icov))
    print(f"\n=== XCOV CONDITIONING === cond_raw={cond_raw:.3e}, cond_corr={cond_corr:.3e}, rel_icov_diff={rel_diff:.3e}")
    return {"cond_raw": cond_raw, "cond_corr": cond_corr, "rel_icov_diff": rel_diff}


def main():
    s_real = sacc_io.load(str(UNIONS_REAL_SACC), blind="unions")
    s_harm = sacc_io.load(str(UNIONS_HARM_SACC), blind="unions")
    res = {
        "ratio_physics": analyze_ratio_physics(s_real),
        "ia_review_synergy": analyze_ia_review_synergy(s_real, s_harm),
        "xcov_conditioning": check_xcov_conditioning(s_real),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print("Wrote", OUT_PATH)


if __name__ == "__main__":
    main()
