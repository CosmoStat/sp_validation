"""Unit tests for River 4 Wave 16: Blinded Option B1 Baryonic Feedback (A_mod / HMcode / S19),
Scale-Cut Ladder, Spin-2 M_31 PSF Marginalization & w0CDM Extension Closure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave16_baryon_scalecut_m31_wcdm_model import (  # noqa: E402
    FORBIDDEN_W16,
    R1_W22_SUMMARY_JSON,
    S19_BAHAMAS_BENCHMARKS,
    W0_BOUNDS,
    amod_matter_power,
    build_w16_2d_exact_and_table_predictors,
    build_w16_2d_param_spec,
    build_w16_scale_masks_2d,
    compute_fom_3d,
    compute_gratton_challinor_shift,
    load_r1_w22_m31_templates,
    s19_baryon_suppression,
    sanitize_w16_blinded_dict,
)
from theory_3x2pt import load_analysis_config  # noqa: E402
from wave10_preunblinding_budget import EXPECTED_BLIND_SHA256, load_base_5bin_hybrid_2d  # noqa: E402
from wave10_systematics_templates import assemble_keep_2d  # noqa: E402
from wave12_tension_forensics_model import build_w12_subset_masks_2d  # noqa: E402


def test_s19_baryon_suppression_bahamas_calibration_and_monotonicity() -> None:
    """Verify S19 suppression is monotonic in (log10 M_c, theta_ej) and calibrated to BAHAMAS."""
    k = jnp.asarray([0.1, 0.5, 1.0, 3.0, 10.0], dtype=jnp.float64)
    z = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64)

    s_weak = np.asarray(s19_baryon_suppression(k, z, 12.2, 1.6))
    s_76 = np.asarray(s19_baryon_suppression(k, z, *S19_BAHAMAS_BENCHMARKS["BAHAMAS-7.6"]))
    s_78 = np.asarray(s19_baryon_suppression(k, z, *S19_BAHAMAS_BENCHMARKS["BAHAMAS-7.8"]))
    s_80 = np.asarray(s19_baryon_suppression(k, z, *S19_BAHAMAS_BENCHMARKS["BAHAMAS-8.0"]))

    # Weak limit approaches DMO (< 2% suppression at k=1, z=0)
    assert abs(s_weak[0, 2] - 1.0) < 0.02
    # Monotonic deepening at k=1 h/Mpc, z=0 across BAHAMAS-7.6 -> 7.8 -> 8.0
    assert s_weak[0, 2] > s_76[0, 2] > s_78[0, 2] > s_80[0, 2]
    # Reasonable physical BAHAMAS-7.8 depth at k=1 h/Mpc, z=0 (~7-15% suppression)
    assert 0.85 <= s_78[0, 2] <= 0.94
    # Redshift weakening: suppression at z=1 is weaker than at z=0
    assert s_78[2, 2] > s_78[0, 2]
    # All finite and within physical bounds
    for arr in (s_weak, s_76, s_78, s_80):
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.50) & (arr <= 1.08))


def test_amod_exact_dmo_and_linear_limits() -> None:
    """Verify A_mod=1 recovers P_nl identically and A_mod=0 recovers P_lin."""
    pk_lin = jnp.asarray([100.0, 50.0, 10.0], dtype=jnp.float64)
    pk_nl = jnp.asarray([100.0, 80.0, 40.0], dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(amod_matter_power(pk_lin, pk_nl, 1.0)), np.asarray(pk_nl), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(amod_matter_power(pk_lin, pk_nl, 0.0)), np.asarray(pk_lin), rtol=1e-14)
    p_08 = np.asarray(amod_matter_power(pk_lin, pk_nl, 0.8))
    assert np.all(p_08 <= np.asarray(pk_nl) + 1e-12)
    assert np.all(p_08 >= np.asarray(pk_lin) - 1e-12)


def test_r1_w22_m31_templates_load_and_cutoff() -> None:
    """Verify empirical MegaCam M_31 templates load cleanly and vanish above 60 arcmin."""
    assert R1_W22_SUMMARY_JSON.exists()
    th = np.geomspace(2.5, 250.0, 20)
    tpl = load_r1_w22_m31_templates(th)
    for k in ("t1_xip", "t1_xim", "t2_xip", "t2_xim"):
        assert k in tpl
        assert tpl[k].shape == (20,)
        assert np.all(np.isfinite(tpl[k]))
        assert np.all(tpl[k][th > 60.0] == 0.0)
    assert np.max(np.abs(tpl["t1_xip"])) > 0.0
    assert np.max(np.abs(tpl["t2_xip"])) > 0.0


def test_gratton_challinor_and_3d_fom() -> None:
    """Verify Gratton-Challinor sigma_diff and 3D FoM calculations."""
    rng = np.random.default_rng(42)
    s_ref = rng.multivariate_normal([0.0, 0.0, 0.0], np.diag([0.01**2, 0.01**2, 0.10**2]), size=4000)
    s_sub = rng.multivariate_normal([0.005, -0.005, 0.02], np.diag([0.015**2, 0.015**2, 0.15**2]), size=4000)
    res = compute_gratton_challinor_shift(s_sub, s_ref, is_subset=True)
    # Expected sigma_diff = sqrt(0.015^2 - 0.01^2) = 0.01118
    assert abs(res["gc_sigma_diff_om"] - 0.01118) < 0.001
    assert abs(res["gc_sigma_diff_s8"] - 0.01118) < 0.001
    assert 0.0 <= res["gc_pte_2d"] <= 1.0
    assert res["fom_var"] < res["fom_ref"]
    # 3D FoM for diag(0.01, 0.01, 0.10) is 1/(0.01*0.01*0.10) = 100,000
    fom3 = compute_fom_3d(s_ref)
    assert abs(fom3 - 1e5) / 1e5 < 0.05


def test_hard_blinding_wall_forbids_w0_and_cosmo() -> None:
    """Verify sanitize_w16_blinded_dict rejects unshifted w0, w_0, omega_m, S_8, sigma_8."""
    assert "w0" in FORBIDDEN_W16
    assert "w_0" in FORBIDDEN_W16
    for bad_key in ("omega_m", "S_8", "sigma_8", "w0", "w_0"):
        with pytest.raises(RuntimeError, match="HARD BLINDING WALL"):
            sanitize_w16_blinded_dict({"nested": {bad_key: -1.0}})
    # Zero-centered delta keys pass cleanly
    clean = sanitize_w16_blinded_dict({"delta_om": 0.0, "delta_s8": 0.0, "delta_w0": 0.0, "sigma_w0": 0.15})
    assert clean["sigma_w0"] == 0.15


def test_scalecut_ladder_and_exact_predictor_parities() -> None:
    """Verify scale-cut ladder ordering (N_cons < N_fid < N_agg), A_mod=1 == DMO,
    M31(0,0) == baseline, and w0=-1 == LCDM to machine precision."""
    cfg = load_analysis_config()
    base2d = load_base_5bin_hybrid_2d(cfg)
    assert base2d["stamp"]["BLIND_SHA256"] == EXPECTED_BLIND_SHA256
    eng_lsx = base2d["eng_lsx"]
    eng_fr = base2d["eng_fr"]

    counts = {}
    for mode in ("conservative", "fiducial", "aggressive"):
        ml, mf = build_w16_scale_masks_2d(eng_lsx, eng_fr, cfg, scalecut_mode=mode)
        ml_s, mf_s = build_w12_subset_masks_2d(ml, mf, probe_split="3x2pt")
        counts[mode] = int(np.sum(assemble_keep_2d(ml_s, mf_s)))
    assert counts["conservative"] < counts["fiducial"] < counts["aggressive"]

    # Build fiducial mask for parity checks
    ml, mf = build_w16_scale_masks_2d(eng_lsx, eng_fr, cfg, scalecut_mode="fiducial")
    keep = assemble_keep_2d(ml, mf)

    # 1. A_mod = 1.0 matches DMO identically
    pn_dmo, pm_dmo, _, _, _ = build_w16_2d_param_spec(eng_lsx, eng_fr, cfg, baryon_mode="dmo")
    pn_amod, pm_amod, _, _, _ = build_w16_2d_param_spec(eng_lsx, eng_fr, cfg, baryon_mode="amod")
    pred_dmo, _ = build_w16_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep, pn_dmo, cfg, baryon_mode="dmo")
    pred_amod, _ = build_w16_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep, pn_amod, cfg, baryon_mode="amod")
    th_dmo = jnp.asarray([pm_dmo[p] for p in pn_dmo], dtype=jnp.float64)
    th_amod = jnp.asarray([pm_amod[p] for p in pn_amod], dtype=jnp.float64)  # A_mod=1.0
    np.testing.assert_allclose(np.asarray(pred_dmo(th_dmo)), np.asarray(pred_amod(th_amod)), rtol=1e-12, atol=1e-14)

    # 2. M_31(alpha_31=0, beta_31=0) matches HMcode baseline identically
    pn_hm, pm_hm, _, _, _ = build_w16_2d_param_spec(eng_lsx, eng_fr, cfg, baryon_mode="hmcode")
    pn_m31, pm_m31, _, _, _ = build_w16_2d_param_spec(eng_lsx, eng_fr, cfg, baryon_mode="hmcode", use_m31_marg=True)
    pred_hm, _ = build_w16_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep, pn_hm, cfg, baryon_mode="hmcode")
    pred_m31, _ = build_w16_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep, pn_m31, cfg, baryon_mode="hmcode", use_m31_marg=True)
    th_hm = jnp.asarray([pm_hm[p] for p in pn_hm], dtype=jnp.float64)
    th_m31 = jnp.asarray([pm_m31[p] for p in pn_m31], dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(pred_hm(th_hm)), np.asarray(pred_m31(th_m31)), rtol=1e-12, atol=1e-14)

    # 3. w0CDM at w0=-1.0 matches LCDM identically
    pn_w, pm_w, _, _, _ = build_w16_2d_param_spec(eng_lsx, eng_fr, cfg, baryon_mode="hmcode", use_wcdm=True)
    assert pn_w[:3] == ["omega_m", "S_8", "w0"]
    pred_w, _ = build_w16_2d_exact_and_table_predictors(eng_lsx, eng_fr, keep, pn_w, cfg, baryon_mode="hmcode", use_wcdm=True)
    th_w = jnp.asarray([pm_w[p] for p in pn_w], dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(pred_hm(th_hm)), np.asarray(pred_w(th_w)), rtol=1e-12, atol=1e-14)


def test_wave16_summary_json_if_present() -> None:
    """When Wave 16 summary JSON exists, verify blinding, convergence, and exact-NL gates."""
    summary_p = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave16_baryon_scalecut_m31_wcdm_summary.json")
    if not summary_p.exists():
        pytest.skip("Wave 16 summary JSON not yet generated")
    d = json.loads(summary_p.read_text())
    sanitize_w16_blinded_dict(d)
    assert d["unblinded"] is False
    assert d["blind_sha256"] == EXPECTED_BLIND_SHA256
    assert d["ref_zero_center_abs_mean_lcdm"] < 1e-12
    assert d["ref_zero_center_abs_mean_wcdm"] < 1e-12
    assert d["all_rhat_cosmo_lt_1p01"] is True
    assert d["all_nl_dchi2_lt_1e11"] is True
    assert d["n_chains"] == 16
