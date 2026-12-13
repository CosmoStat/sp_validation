"""Unit tests for the UNIONS 3x2pt Muir et al. (2020) blinding transformation."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest
from scipy.optimize import least_squares

from muir_blinding import (
    BlindEnvelope,
    BlindingWallError,
    DataVector3x2pt,
    apply_blind_atomic,
    apply_shared_blind_to_split,
    compute_muir_rescaled_bias,
    draw_blind_record,
    require_blind_stamp,
)
from unions_3x2pt_model import FIDUCIAL_COSMO, Harmonic3x2ptModel


@pytest.fixture(scope="module")
def model_and_cov():
    # Fast Eisenstein-Hu + Halofit backend so unit tests run in seconds everywhere
    model = Harmonic3x2ptModel(n_ell=8, use_camb=False)
    cov = model.compute_covariance(include_ssc=True)
    return model, cov


def _fit_map_3x2pt(
    model: Harmonic3x2ptModel,
    dv_flat: np.ndarray,
    cov: np.ndarray,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Nonlinear MAP fit of (omega_m, S_8, b_1..b_5) with Cholesky whitening."""
    L = np.linalg.cholesky(cov)
    if x0 is None:
        x0 = np.concatenate(
            [[FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"]], model.survey.bias_lens]
        )

    def residuals(theta: np.ndarray) -> np.ndarray:
        pred = model.predict_blocks(omega_m=theta[0], S_8=theta[1], bias=theta[2:])["all"]
        return np.linalg.solve(L, dv_flat - pred)

    lb = np.array([0.12, 0.45, 0.3, 0.3, 0.3, 0.3, 0.3])
    ub = np.array([0.55, 1.20, 4.0, 4.0, 4.0, 4.0, 4.0])
    res = least_squares(residuals, x0, bounds=(lb, ub), xtol=1e-10, ftol=1e-10)
    chi2 = float(np.dot(res.fun, res.fun))
    return res.x, chi2


def test_w_and_null_test_exact_invariance(model_and_cov):
    """Galaxy clustering and all null-test blocks must receive identically zero shift."""
    model, cov = model_and_cov
    pred = model.predict_blocks()
    rng = np.random.default_rng(42)
    nulls = {
        "cl_bb": rng.normal(0.0, 1e-10, size=20),
        "cl_eb": rng.normal(0.0, 1e-10, size=20),
        "gamma_x": rng.normal(0.0, 1e-5, size=24),
        "rho_0": rng.normal(0.0, 1e-7, size=12),
        "tau_0": rng.normal(0.0, 1e-7, size=12),
        "boost": np.ones(12) + rng.normal(0.0, 1e-3, size=12),
    }
    raw = DataVector3x2pt(gg=pred["gg"], gl=pred["gl"], ll=pred["ll"], null_tests=nulls)
    cov_gg = cov[model.slices["gg"], model.slices["gg"]]

    blind = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        throwaway_point=(FIDUCIAL_COSMO["omega_m"] + 0.06, FIDUCIAL_COSMO["S_8"] + 0.05),
    )

    assert np.array_equal(blind.gg, raw.gg), "GG clustering must be identically unshifted."
    for key, arr in nulls.items():
        assert np.array_equal(blind.null_tests[key], arr), f"Null test {key} was altered!"
    assert not np.allclose(blind.ll, raw.ll, rtol=1e-3, atol=0.0), "Cosmic shear must be shifted."
    assert not np.allclose(blind.gl, raw.gl, rtol=1e-3, atol=0.0), "GGL must be shifted."


def test_split_difference_exact_invariance(model_and_cov):
    """Shared blind applied to two split halves must preserve (half_A - half_B) exactly."""
    model, cov = model_and_cov
    pred = model.predict_blocks()
    rng = np.random.default_rng(123)
    noise_a = rng.normal(0.0, 1e-10, size=pred["ll"].shape)
    noise_b = rng.normal(0.0, 1e-10, size=pred["ll"].shape)

    half_a = DataVector3x2pt(gg=pred["gg"], gl=pred["gl"], ll=pred["ll"] + noise_a)
    half_b = DataVector3x2pt(gg=pred["gg"], gl=pred["gl"], ll=pred["ll"] + noise_b)
    cov_gg = cov[model.slices["gg"], model.slices["gg"]]

    blind_a, blind_b = apply_shared_blind_to_split(
        half_a=half_a,
        half_b=half_b,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        throwaway_point=(FIDUCIAL_COSMO["omega_m"] - 0.05, FIDUCIAL_COSMO["S_8"] + 0.06),
    )

    raw_diff = half_a.flat - half_b.flat
    blind_diff = blind_a.flat - blind_b.flat
    assert np.max(np.abs(blind_diff - raw_diff)) < 1e-15


def test_noiseless_chi2_and_shift_recovery_s8_only(model_and_cov):
    """Verify exact chi^2=0 for full Muir and tiny nonlinear shape residual for w-invariant."""
    model, cov = model_and_cov
    pred = model.predict_blocks()
    raw = DataVector3x2pt(gg=pred["gg"], gl=pred["gl"], ll=pred["ll"])
    cov_gg = cov[model.slices["gg"], model.slices["gg"]]

    d_s8 = 0.06
    om_b = FIDUCIAL_COSMO["omega_m"]
    s8_b = FIDUCIAL_COSMO["S_8"] + d_s8

    # Exact Muir (includes tiny nonlinear shape adjustment in gg, amplitude matched via b_tilde)
    blind_exact = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        zero_gg_shift=False,
        throwaway_point=(om_b, s8_b),
    )
    theta_ex, chi2_ex = _fit_map_3x2pt(model, blind_exact.flat, cov)
    assert chi2_ex < 1e-8, f"Expected exact zero chi2 for full Muir, got {chi2_ex}"
    assert abs(theta_ex[0] - om_b) < 1e-4
    assert abs(theta_ex[1] - s8_b) < 1e-4

    # Strictly w-invariant Muir (Delta gg == 0 identically; tiny nonlinear shape residual)
    blind_winv = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        zero_gg_shift=True,
        throwaway_point=(om_b, s8_b),
    )
    assert np.array_equal(blind_winv.gg, raw.gg)
    theta_wi, chi2_wi = _fit_map_3x2pt(model, blind_winv.flat, cov)
    assert chi2_wi < 3.0, f"w-invariant nonlinear residual should be small, got {chi2_wi}"
    assert abs(theta_wi[1] - s8_b) < 3e-3


def test_anchored_bias_eliminates_bias_mismatch_chi2_leak(model_and_cov):
    """w-anchored Muir blinding removes the chi2 leak when true bias differs by +25%."""
    model, cov = model_and_cov
    b_true = model.survey.bias_lens * 1.25  # +25% bias mismatch vs fiducial
    pred_true = model.predict_blocks(bias=b_true)
    raw = DataVector3x2pt(gg=pred_true["gg"], gl=pred_true["gl"], ll=pred_true["ll"])
    cov_gg = cov[model.slices["gg"], model.slices["gg"]]

    om_b = FIDUCIAL_COSMO["omega_m"]
    s8_b = FIDUCIAL_COSMO["S_8"] + 0.075

    blind_plain = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        anchor_bias_to_data=False,
        zero_gg_shift=False,
        throwaway_point=(om_b, s8_b),
    )
    blind_anc = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        anchor_bias_to_data=True,
        zero_gg_shift=False,
        throwaway_point=(om_b, s8_b),
    )

    _, chi2_plain = _fit_map_3x2pt(model, blind_plain.flat, cov)
    theta_anc, chi2_anc = _fit_map_3x2pt(model, blind_anc.flat, cov)

    assert chi2_anc < 1e-6, f"Anchored full Muir should have exact chi2=0, got {chi2_anc}"
    assert chi2_anc < chi2_plain * 1e-4, (
        f"Anchored chi2 ({chi2_anc:.4e}) should be << plain ({chi2_plain:.4f})"
    )
    assert abs(theta_anc[1] - s8_b) < 1e-4


def test_custody_and_hard_blinding_wall(tmp_path: Path, model_and_cov):
    """Secret record is 0400, idempotent, deterministic, and enforced by require_blind_stamp."""
    model, cov = model_and_cov
    pred = model.predict_blocks()
    raw = DataVector3x2pt(gg=pred["gg"], gl=pred["gl"], ll=pred["ll"])
    cov_gg = cov[model.slices["gg"], model.slices["gg"]]

    secret = tmp_path / ".blind_secret.json"
    env = BlindEnvelope(draw_mode="s8_only")
    p1 = draw_blind_record(secret, blind_id="unions-test-v2", envelope=env)
    content1 = p1.read_text()
    mode = stat.S_IMODE(os.stat(p1).st_mode)
    assert mode == 0o400, f"Expected 0400 permissions, got {oct(mode)}"

    # Second call must be idempotent (never overwrite)
    p2 = draw_blind_record(secret, blind_id="different-id", envelope=env)
    assert p2.read_text() == content1

    b1 = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        envelope=env,
        cov_gg=cov_gg,
        secret_path=secret,
    )
    b2 = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        envelope=env,
        cov_gg=cov_gg,
        secret_path=secret,
    )
    assert np.array_equal(b1.flat, b2.flat), "Blinding must be deterministic from seed."
    assert "seed_hex" not in str(b1.meta)
    require_blind_stamp(b1.meta, expected_blind_id="unions-test-v2")

    # Wall enforcement checks
    with pytest.raises(BlindingWallError):
        require_blind_stamp({})
    with pytest.raises(BlindingWallError):
        require_blind_stamp({"BLIND_ID": "none", "BLIND_MODE": "muir-3x2pt-s8_only", "COV_POLICY": "frozen-at-reference"})
    with pytest.raises(BlindingWallError):
        bad_meta = dict(b1.meta)
        bad_meta["COV_POLICY"] = "iterated-at-blinded-bestfit"
        require_blind_stamp(bad_meta)

    # Throwaway blind must be rejected by default, accepted only with allow_throwaway=True
    b_throw = apply_blind_atomic(
        raw_dv=raw,
        predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
        gg_bin_slices=model.gg_bin_slices,
        bias_ref=model.survey.bias_lens,
        cov_gg=cov_gg,
        throwaway_point=(FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"] + 0.05),
    )
    with pytest.raises(BlindingWallError):
        require_blind_stamp(b_throw.meta)
    require_blind_stamp(b_throw.meta, allow_throwaway=True)

    # Existing secret record must reject a mismatched BlindEnvelope hash
    mismatched_env = BlindEnvelope(dS8_halfwidth=0.05, draw_mode="s8_only")
    with pytest.raises(BlindingWallError):
        apply_blind_atomic(
            raw_dv=raw,
            predict_fn=lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b),
            gg_bin_slices=model.gg_bin_slices,
            bias_ref=model.survey.bias_lens,
            envelope=mismatched_env,
            cov_gg=cov_gg,
            secret_path=secret,
        )


def test_cov_at_blinded_bestfit_with_btilde_directional_leak(model_and_cov):
    """Evaluating covariance at (S8_blind, b_tilde) preserves GG variance but still leaks Delta S8."""
    model, cov_ref = model_and_cov
    cov_gg = cov_ref[model.slices["gg"], model.slices["gg"]]
    om_ref, s8_ref = FIDUCIAL_COSMO["omega_m"], FIDUCIAL_COSMO["S_8"]
    predict_fn = lambda om, s8, b: model.predict_blocks(omega_m=om, S_8=s8, bias=b)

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
    # b_tilde must move opposite to S_8 to keep C_ell^{gg} unchanged
    assert np.all(b_tilde_plus < model.survey.bias_lens)
    assert np.all(b_tilde_minus > model.survey.bias_lens)

    cov_plus = model.compute_covariance(
        omega_m=om_ref, S_8=s8_ref + 0.075, bias=b_tilde_plus, include_ssc=True
    )
    cov_minus = model.compute_covariance(
        omega_m=om_ref, S_8=s8_ref - 0.075, bias=b_tilde_minus, include_ssc=True
    )
    e_plus = float(np.trace(np.linalg.solve(cov_plus, cov_ref)))
    e_minus = float(np.trace(np.linalg.solve(cov_minus, cov_ref)))
    # Directional leak: higher S_8 lowers E[chi^2], lower S_8 raises E[chi^2],
    # and the swing is modest (order ~5-10 on N_d ~ 124) rather than ~50 from unrescaled GG
    assert e_plus < model.n_data < e_minus
    assert 1.0 < (e_minus - e_plus) < 15.0
