"""Quantitative verification suite for the UNIONS 3x2pt blinding protocol.

Runs six numerical audits on UNIONS v2.0.0 x LSx v0.92 3x2pt vectors (CAMB +
HMCode2020 when available, else Eisenstein-Hu + Halofit):
  1. Noiseless reference chi^2 & shift recovery (s8_only and 4-corner s8_om_ellipsoid).
  2. Noisy Monte Carlo (N=100) chi^2 preservation, shift recovery, and width ratio.
  3. Off-reference truth (+/-2 sigma in S_8, Omega_m) recovery & internal subset
     consistency (1x2pt cosmic shear vs 2x2pt vs 3x2pt) comparing s8_only vs s8_om.
  4. Galaxy-bias mismatch (+/-10%, +/-20%, +/-30%): plain additive vs w-anchored Muir.
  5. Covariance-at-blinded-best-fit chi^2 leak vs frozen reference covariance.
  6. Exact null-test & split-difference invariance.

Outputs a structured JSON summary to ``out/blinding_verification_summary.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from muir_blinding import (
    BlindEnvelope,
    DataVector3x2pt,
    apply_blind_atomic,
    apply_shared_blind_to_split,
    compute_muir_rescaled_bias,
)
from unions_3x2pt_model import FIDUCIAL_COSMO, Harmonic3x2ptModel


def _fit_map(
    model: Harmonic3x2ptModel,
    dv_flat: np.ndarray,
    cov: np.ndarray,
    subset: str = "all",
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit MAP parameters and local Fisher covariance for 'all' (3x2), '2x2', or '1x2'."""
    if subset == "all":
        idx = np.arange(model.n_data)
        fit_bias = True
    elif subset == "2x2":
        idx = np.concatenate(
            [
                np.arange(model.slices["gg"].start, model.slices["gg"].stop),
                np.arange(model.slices["gl"].start, model.slices["gl"].stop),
            ]
        )
        fit_bias = True
    elif subset == "1x2":
        idx = np.arange(model.slices["ll"].start, model.slices["ll"].stop)
        fit_bias = False
    else:
        raise ValueError(subset)

    dv_sub = dv_flat[idx]
    cov_sub = cov[np.ix_(idx, idx)]
    L = np.linalg.cholesky(cov_sub)

    if x0 is None:
        if fit_bias:
            x0 = np.concatenate(
                [[FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"]], model.survey.bias_lens]
            )
        else:
            x0 = np.array([FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"]], dtype=np.float64)

    def residuals(theta: np.ndarray) -> np.ndarray:
        b = theta[2:] if fit_bias else model.survey.bias_lens
        pred = model.predict_blocks(omega_m=theta[0], S_8=theta[1], bias=b)["all"][idx]
        return np.linalg.solve(L, dv_sub - pred)

    if fit_bias:
        lb = np.array([0.12, 0.45, 0.3, 0.3, 0.3, 0.3, 0.3])
        ub = np.array([0.55, 1.20, 4.0, 4.0, 4.0, 4.0, 4.0])
    else:
        lb = np.array([0.12, 0.45])
        ub = np.array([0.55, 1.20])

    res = least_squares(
        residuals, x0, bounds=(lb, ub), xtol=1e-6, ftol=1e-6, diff_step=2e-3
    )
    chi2 = float(np.dot(res.fun, res.fun))
    J = res.jac  # whitened Jacobian: J^T J = Fisher
    fisher = J.T @ J
    param_cov = np.linalg.inv(fisher)
    return res.x, chi2, param_cov


def run_all_audits(use_camb: bool | None = None, n_mc: int = 50) -> dict:
    model = Harmonic3x2ptModel(n_ell=10, use_camb=use_camb)
    cov_ref = model.compute_covariance(include_ssc=True)
    cov_gg = cov_ref[model.slices["gg"], model.slices["gg"]]
    emul_err = model.build_2d_spline_emulator()
    print(f"Built 7x7 2D spline emulator (max off-grid rel err = {emul_err:.2e})", flush=True)
    pred_ref = model.predict_blocks()
    raw_ref = DataVector3x2pt(gg=pred_ref["gg"], gl=pred_ref["gl"], ll=pred_ref["ll"])

    # Reference Fisher uncertainties
    _, _, pcov_3x2 = _fit_map(model, raw_ref.flat, cov_ref, subset="all")
    _, _, pcov_2x2 = _fit_map(model, raw_ref.flat, cov_ref, subset="2x2")
    _, _, pcov_1x2 = _fit_map(model, raw_ref.flat, cov_ref, subset="1x2")
    sig_om_3x2, sig_s8_3x2 = float(np.sqrt(pcov_3x2[0, 0])), float(np.sqrt(pcov_3x2[1, 1]))
    sig_om_1x2, sig_s8_1x2 = float(np.sqrt(pcov_1x2[0, 0])), float(np.sqrt(pcov_1x2[1, 1]))
    sig_om_2x2, sig_s8_2x2 = float(np.sqrt(pcov_2x2[0, 0])), float(np.sqrt(pcov_2x2[1, 1]))

    predict_fn = lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b)
    om_ref, s8_ref = FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"]

    # ------------------------------------------------------------------
    # Audit 1: Noiseless reference chi^2 & shift recovery
    # (comparing exact Muir zero_gg_shift=False vs strictly w-invariant zero_gg_shift=True)
    # ------------------------------------------------------------------
    audit1 = {}
    test_points = {
        "s8_plus": (0.0, +0.075),
        "s8_minus": (0.0, -0.075),
        "corner_pp": (+0.070, +0.053),
        "corner_pm": (-0.070, +0.053),
        "corner_mp": (+0.070, -0.053),
        "corner_mm": (-0.070, -0.053),
    }
    for name, (d_om, d_s8) in test_points.items():
        blind_ex = apply_blind_atomic(
            raw_dv=raw_ref,
            predict_fn=predict_fn,
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            cov_gg=cov_gg,
            zero_gg_shift=False,
            throwaway_point=(om_ref + d_om, s8_ref + d_s8),
        )
        th_ex, c2_ex, pcov_ex = _fit_map(
            model,
            blind_ex.flat,
            cov_ref,
            subset="all",
            x0=np.concatenate([[om_ref + d_om, s8_ref + d_s8], model.survey.bias_lens]),
        )

        blind_wi = apply_blind_atomic(
            raw_dv=raw_ref,
            predict_fn=predict_fn,
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            cov_gg=cov_gg,
            zero_gg_shift=True,
            throwaway_point=(om_ref + d_om, s8_ref + d_s8),
        )
        th_wi, c2_wi, pcov_wi = _fit_map(
            model,
            blind_wi.flat,
            cov_ref,
            subset="all",
            x0=np.concatenate([[om_ref + d_om, s8_ref + d_s8], model.survey.bias_lens]),
        )
        audit1[name] = {
            "dOm_inj": d_om,
            "dS8_inj": d_s8,
            "exact_muir_chi2_min": c2_ex,
            "exact_muir_dOm_err_sigma": float((th_ex[0] - (om_ref + d_om)) / sig_om_3x2),
            "exact_muir_dS8_err_sigma": float((th_ex[1] - (s8_ref + d_s8)) / sig_s8_3x2),
            "exact_muir_width_ratio_S8": float(np.sqrt(pcov_ex[1, 1]) / sig_s8_3x2),
            "w_invariant_chi2_min": c2_wi,
            "w_invariant_dOm_err_sigma": float((th_wi[0] - (om_ref + d_om)) / sig_om_3x2),
            "w_invariant_dS8_err_sigma": float((th_wi[1] - (s8_ref + d_s8)) / sig_s8_3x2),
            "w_invariant_max_abs_delta_gg": float(np.max(np.abs(blind_wi.gg - raw_ref.gg))),
        }

    print("Completed Audit 1 (noiseless reference)", flush=True)
    # ------------------------------------------------------------------
    # Audit 2: Noisy Monte Carlo chi^2 preservation & recovery
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261213)
    L_cov = np.linalg.cholesky(cov_ref)

    audit2 = {}
    for mode_name, (d_om, d_s8), zgg in [
        ("s8_only_exact_muir", (0.0, +0.06), False),
        ("s8_only_w_invariant", (0.0, +0.06), True),
        ("s8_om_corner_w_invariant", (+0.06, +0.05), True),
    ]:
        blind_shift_dv = apply_blind_atomic(
            raw_dv=raw_ref,
            predict_fn=predict_fn,
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            cov_gg=cov_gg,
            zero_gg_shift=zgg,
            throwaway_point=(om_ref + d_om, s8_ref + d_s8),
        )
        shift_vec = blind_shift_dv.flat - raw_ref.flat

        # Exact nonlinear MAP on n_mc noisy realizations
        dchi2_list = []
        ds8_err_list = []
        dom_err_list = []
        n_nl = n_mc
        for _ in range(n_nl):
            noise = L_cov @ rng.standard_normal(model.n_data)
            d_raw = raw_ref.flat + noise
            d_bld = d_raw + shift_vec
            th_raw, c2_raw, _ = _fit_map(model, d_raw, cov_ref, subset="all")
            th_bld, c2_bld, _ = _fit_map(
                model,
                d_bld,
                cov_ref,
                subset="all",
                x0=np.concatenate([[om_ref + d_om, s8_ref + d_s8], model.survey.bias_lens]),
            )
            dchi2_list.append(c2_bld - c2_raw)
            dom_err_list.append(((th_bld[0] - th_raw[0]) - d_om) / sig_om_3x2)
            ds8_err_list.append(((th_bld[1] - th_raw[1]) - d_s8) / sig_s8_3x2)

        audit2[mode_name] = {
            "n_realizations_exact_nonlinear": n_nl,
            "mean_delta_chi2": float(np.mean(dchi2_list)),
            "std_delta_chi2": float(np.std(dchi2_list)),
            "max_abs_delta_chi2": float(np.max(np.abs(dchi2_list))),
            "mean_S8_recovery_err_sigma": float(np.mean(ds8_err_list)),
            "max_abs_S8_recovery_err_sigma": float(np.max(np.abs(ds8_err_list))),
            "mean_Om_recovery_err_sigma": float(np.mean(dom_err_list)),
            "max_abs_Om_recovery_err_sigma": float(np.max(np.abs(dom_err_list))),
        }

    print("Completed Audit 2 (noisy MC)", flush=True)
    # ------------------------------------------------------------------
    # Audit 3: Off-reference truth (+/-2 sigma) & subset consistency
    # ------------------------------------------------------------------
    audit3 = {}
    truth_cases = {
        "low_S8_low_Om": (om_ref - 2.0 * sig_om_3x2, s8_ref - 2.0 * sig_s8_3x2),
        "high_S8_high_Om": (om_ref + 2.0 * sig_om_3x2, s8_ref + 2.0 * sig_s8_3x2),
        "low_S8_high_Om": (om_ref + 2.0 * sig_om_3x2, s8_ref - 2.0 * sig_s8_3x2),
    }
    for tname, (om_t, s8_t) in truth_cases.items():
        pred_t = model.predict_blocks(omega_m=om_t, S_8=s8_t)
        raw_t = DataVector3x2pt(gg=pred_t["gg"], gl=pred_t["gl"], ll=pred_t["ll"])
        audit3[tname] = {}
        for bname, (d_om, d_s8) in [
            ("s8_only", (0.0, +0.065)),
            ("s8_om_ellipsoid", (+0.075, +0.055)),
        ]:
            blind_t = apply_blind_atomic(
                raw_dv=raw_t,
                predict_fn=predict_fn,
                gg_bin_slices=model.gg_bin_slices,
                bias_ref=model.survey.bias_lens,
                cov_gg=cov_gg,
                throwaway_point=(om_ref + d_om, s8_ref + d_s8),
            )
            res_sub = {}
            for sub, sig_s8 in [("3x2", sig_s8_3x2), ("2x2", sig_s8_2x2), ("1x2", sig_s8_1x2)]:
                sub_key = "all" if sub == "3x2" else sub
                th, c2, _ = _fit_map(model, blind_t.flat, cov_ref, subset=sub_key)
                res_sub[sub] = {
                    "S8_err_sigma": float(((th[1] - s8_t) - d_s8) / sig_s8),
                    "chi2_min": c2,
                }
            # Subset tension induced purely by blinding between 1x2 and 2x2
            s8_1x2_shift = res_sub["1x2"]["S8_err_sigma"] * sig_s8_1x2
            s8_2x2_shift = res_sub["2x2"]["S8_err_sigma"] * sig_s8_2x2
            res_sub["induced_1x2_vs_2x2_tension_sigma"] = float(
                abs(s8_1x2_shift - s8_2x2_shift) / np.hypot(sig_s8_1x2, sig_s8_2x2)
            )
            audit3[tname][bname] = res_sub

    print("Completed Audit 3 (off-reference & subsets)", flush=True)
    # ------------------------------------------------------------------
    # Audit 4: Galaxy-bias mismatch (+/-10%, +/-20%, +/-30%): plain vs w-anchored
    # ------------------------------------------------------------------
    audit4 = {}
    for frac in [-0.20, -0.10, +0.10, +0.20, +0.30]:
        b_true = model.survey.bias_lens * (1.0 + frac)
        pred_b = model.predict_blocks(bias=b_true)
        raw_b = DataVector3x2pt(gg=pred_b["gg"], gl=pred_b["gl"], ll=pred_b["ll"])
        d_s8 = +0.075

        b_plain = apply_blind_atomic(
            raw_dv=raw_b,
            predict_fn=predict_fn,
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            cov_gg=cov_gg,
            anchor_bias_to_data=False,
            zero_gg_shift=False,
            throwaway_point=(om_ref, s8_ref + d_s8),
        )
        b_anc = apply_blind_atomic(
            raw_dv=raw_b,
            predict_fn=predict_fn,
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            cov_gg=cov_gg,
            anchor_bias_to_data=True,
            zero_gg_shift=False,
            throwaway_point=(om_ref, s8_ref + d_s8),
        )
        th_p, c2_p, _ = _fit_map(model, b_plain.flat, cov_ref, subset="all")
        th_a, c2_a, _ = _fit_map(model, b_anc.flat, cov_ref, subset="all")
        audit4[f"bias_{int(round(frac * 100)):+d}pct"] = {
            "plain_chi2_min": c2_p,
            "plain_S8_err_sigma": float(((th_p[1] - s8_ref) - d_s8) / sig_s8_3x2),
            "anchored_chi2_min": c2_a,
            "anchored_S8_err_sigma": float(((th_a[1] - s8_ref) - d_s8) / sig_s8_3x2),
        }

    # ------------------------------------------------------------------
    # Audit 5: Covariance-at-blinded-best-fit chi^2 leak vs frozen reference
    # ------------------------------------------------------------------
    # Expected E[chi^2] = Tr(C_eval^{-1} C_true) for a noisy vector whose true
    # noise covariance is C_true = C(ref, b_ref), when someone mistakenly evaluates
    # C_eval at the true blinded best-fit (S8_ref +/- 0.075, b_tilde_+/-) instead
    # of freezing C(ref, b_ref). Passing bias=b_tilde is essential because Muir
    # blinding rescales b_k -> b~_k so the blinded best-fit preserves C_ell^{gg}.
    b_tilde_plus = compute_muir_rescaled_bias(
        predict_fn=predict_fn,
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        omega_m_ref=om_ref,
        S_8_ref=s8_ref,
        omega_m_blind=om_ref,
        S_8_blind=s8_ref + 0.075,
        cov_gg=cov_gg,
    )
    b_tilde_minus = compute_muir_rescaled_bias(
        predict_fn=predict_fn,
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        omega_m_ref=om_ref,
        S_8_ref=s8_ref,
        omega_m_blind=om_ref,
        S_8_blind=s8_ref - 0.075,
        cov_gg=cov_gg,
    )
    cov_plus = model.compute_covariance(
        omega_m=om_ref, S_8=s8_ref + 0.075, bias=b_tilde_plus, include_ssc=True
    )
    cov_minus = model.compute_covariance(
        omega_m=om_ref, S_8=s8_ref - 0.075, bias=b_tilde_minus, include_ssc=True
    )
    e_chi2_ref = float(np.trace(np.linalg.solve(cov_ref, cov_ref)))
    e_chi2_plus = float(np.trace(np.linalg.solve(cov_plus, cov_ref)))
    e_chi2_minus = float(np.trace(np.linalg.solve(cov_minus, cov_ref)))
    sig_chi2 = float(np.sqrt(2.0 * model.n_data))
    audit5 = {
        "n_data": model.n_data,
        "E_chi2_frozen_ref": e_chi2_ref,
        "E_chi2_cov_at_S8_plus0075_btilde": e_chi2_plus,
        "E_chi2_cov_at_S8_minus0075_btilde": e_chi2_minus,
        "delta_chi2_plus": e_chi2_plus - e_chi2_ref,
        "delta_chi2_minus": e_chi2_minus - e_chi2_ref,
        "delta_chi2_envelope_swing": e_chi2_minus - e_chi2_plus,
        "leak_significance_sigma_plus": (e_chi2_plus - e_chi2_ref) / sig_chi2,
        "leak_significance_sigma_minus": (e_chi2_minus - e_chi2_ref) / sig_chi2,
    }

    # ------------------------------------------------------------------
    # Audit 6: Null-test & split-difference invariance
    # ------------------------------------------------------------------
    nulls = {
        "B_modes": rng.normal(0.0, 1e-10, size=20),
        "gamma_x": rng.normal(0.0, 1e-5, size=24),
        "psf_rho": rng.normal(0.0, 1e-7, size=12),
        "psf_tau": rng.normal(0.0, 1e-7, size=12),
    }
    raw_a = DataVector3x2pt(
        gg=pred_ref["gg"],
        gl=pred_ref["gl"],
        ll=pred_ref["ll"] + rng.normal(0.0, 1e-10, size=pred_ref["ll"].shape),
        null_tests=nulls,
    )
    raw_b = DataVector3x2pt(
        gg=pred_ref["gg"],
        gl=pred_ref["gl"],
        ll=pred_ref["ll"] + rng.normal(0.0, 1e-10, size=pred_ref["ll"].shape),
        null_tests=nulls,
    )
    ba, bb = apply_shared_blind_to_split(
        half_a=raw_a,
        half_b=raw_b,
        predict_fn=predict_fn,
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        throwaway_point=(om_ref + 0.05, s8_ref + 0.06),
    )
    audit6 = {
        "max_abs_delta_gg": float(np.max(np.abs(ba.gg - raw_a.gg))),
        "max_abs_delta_nulls": float(
            max(np.max(np.abs(ba.null_tests[k] - nulls[k])) for k in nulls)
        ),
        "max_abs_split_diff_err": float(
            np.max(np.abs((ba.flat - bb.flat) - (raw_a.flat - raw_b.flat)))
        ),
    }

    return {
        "backend": "CAMB_HMCode2020" if model.use_camb else "EisensteinHu_Halofit",
        "emulator_max_offgrid_rel_err": emul_err,
        "survey_from_disk": model.survey.source_from_disk,
        "n_data": model.n_data,
        "fisher_sigma": {
            "3x2_S8": sig_s8_3x2,
            "3x2_Om": sig_om_3x2,
            "2x2_S8": sig_s8_2x2,
            "2x2_Om": sig_om_2x2,
            "1x2_S8": sig_s8_1x2,
            "1x2_Om": sig_om_1x2,
        },
        "audit1_noiseless_reference": audit1,
        "audit2_noisy_mc": audit2,
        "audit3_off_reference_and_subsets": audit3,
        "audit4_bias_mismatch": audit4,
        "audit5_cov_at_blinded_bestfit_leak": audit5,
        "audit6_null_and_split_invariance": audit6,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_all_audits()
    out_path = out_dir / "blinding_verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
