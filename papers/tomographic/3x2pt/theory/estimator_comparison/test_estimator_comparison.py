"""Pytest suite for Wave 4 UNIONS 3x2pt estimator comparison (E/B purity, COSEBIs, bandpowers, MAP checks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_THEORY_DIR = Path(__file__).resolve().parents[1]
if str(_THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(_THEORY_DIR))

from estimator_comparison.estimators import (  # noqa: E402
    build_log_cosebis,
    cosebis_discrete_binning_leakage,
    cosebis_ell_kernels,
    realspace_bandpower_kernels,
)


def test_cosebis_exact_constraints_and_orthogonality() -> None:
    """Verify COSEBIs T_{+n} satisfy exact integral constraints and orthonormality to < 1e-12."""
    cos = build_log_cosebis(theta_min_arcmin=2.5, theta_max_arcmin=250.0, n_modes=8, n_quad=400)
    th = cos["theta_q_rad"]
    w = cos["w_theta_rad2"]  # theta dtheta
    Tp = cos["T_plus"]

    # Orthonormality: int theta dtheta T_{+m} T_{+n} = delta_{mn}
    gram = (Tp * w[None, :]) @ Tp.T
    assert np.allclose(gram, np.eye(8), atol=1e-11)

    # Integral constraints: int theta T_+ dtheta = 0 and int theta^3 T_+ dtheta = 0
    c1 = Tp @ w
    c2 = Tp @ (w * (th**2))
    assert np.max(np.abs(c1)) < 1e-11
    assert np.max(np.abs(c2)) < 1e-14


def test_cosebis_exact_zero_eb_leakage() -> None:
    """Verify W_n^+(ell) == W_n^-(ell) to < 1e-11 on pure-E cosmic-shear power spectrum."""
    ell = np.geomspace(2.0, 5000.0, 500)
    cl_ee = 1e-7 * (ell / 100.0) ** (-1.2)
    cos = cosebis_ell_kernels(ell, theta_min_arcmin=2.5, theta_max_arcmin=250.0, n_modes=8)
    E = cos["M_E"] @ cl_ee
    B = cos["M_EB"] @ cl_ee
    leak = np.abs(B) / np.abs(E)
    assert np.max(leak) < 1e-11


def test_cosebis_discrete_binning_improves_with_ntheta() -> None:
    """Finer log-theta binning strictly reduces COSEBIs discrete E -> B leakage."""
    ell = np.geomspace(2.0, 4000.0, 400)
    cl_ee = 1e-7 * (ell / 100.0) ** (-1.2)
    disc = cosebis_discrete_binning_leakage(
        ell, cl_ee, 2.5, 250.0, n_modes=5, n_theta_bins_list=(20, 400)
    )
    assert np.median(disc[400]) < 0.05 * np.median(disc[20])


def test_realspace_bandpower_kernels_normalized_and_localized() -> None:
    """Real-space bandpower kernels return unit response to flat C_ell and small E/B leak at ell>=100."""
    ell = np.geomspace(2.0, 5000.0, 500)
    edges = np.geomspace(100.0, 2000.0, 10)
    bp = realspace_bandpower_kernels(
        ell, edges, theta_min_arcmin=0.5, theta_max_arcmin=300.0, delta_ln_theta=0.5
    )
    # Unit response to C_ell = 1
    assert np.allclose(np.sum(bp["M_EE"], axis=1), 1.0, atol=1e-10)
    assert np.allclose(np.sum(bp["M_gg"], axis=1), 1.0, atol=1e-10)
    # Small finite-theta leakage for ell in [150, 1000]
    cl_ee = 1e-7 * (ell / 100.0) ** (-1.2)
    leak = np.abs(bp["M_EB"] @ cl_ee) / np.abs(bp["M_EE"] @ cl_ee)
    mid = (bp["ell_eff"] >= 150.0) & (bp["ell_eff"] <= 1000.0)
    assert np.all(leak[mid] < 0.08)


def test_spin2_mode_coupling_identity_fullsky() -> None:
    """On full sky (W=1, C_0^W = 4*pi), M^+ = I and M^- = 0 identically."""
    try:
        from estimator_comparison.eb_purity_and_masks import (
            compute_binned_spin2_coupling,
            make_bandpower_binning,
        )
    except ImportError:
        pytest.skip("healpy not installed in this environment")

    lmax = 128
    B, _, _ = make_bandpower_binning(10, lmax, n_bands=6)
    cl_w_full = np.zeros(32)
    cl_w_full[0] = 4.0 * np.pi
    coup = compute_binned_spin2_coupling(cl_w_full, B, lmax=lmax)
    assert np.allclose(coup["M_plus_bb"], np.eye(6), atol=1e-11)
    assert np.allclose(coup["M_minus_bb"], 0.0, atol=1e-11)


def test_saved_summary_and_nonlinear_map_consistency() -> None:
    """Verify the produced Wave 4 summary JSON is complete and nonlinear MAP checks converged."""
    summary_path = _THEORY_DIR / "results" / "estimator_comparison_summary.json"
    if not summary_path.exists():
        pytest.skip("Run run_estimator_comparison.py first")
    s = json.loads(summary_path.read_text())
    assert "eb_purity" in s and "estimators" in s and "nonlinear_map_checks" in s
    for fname in ("RS_W1", "PseudoCl_l1500", "RealBP_l1500", "COSEBIs_5_RS"):
        assert fname in s["nonlinear_map_checks"]
        mc = s["nonlinear_map_checks"][fname]
        # Nonlinear MAP on BAHAMAS 8.0 under HMCode2020 must pass 0.3 sigma gate
        assert abs(mc["BAHAMAS_8.0_hmcode"]["bias_S8_sigma"]) < 0.30
        # Nonlinear MAP on FLAMINGO strong under PCA2 must pass 0.3 sigma gate
        assert abs(mc["FLAMINGO_strong_pca2"]["bias_S8_sigma"]) < 0.30
        # Blue-IA Strong under NLA-z is estimator-invariant (~1.0-1.3 sigma) and Cheb-1 reduces it
        assert 0.80 < abs(mc["BlueIA_Strong_nla"]["bias_S8_sigma"]) < 1.50
        assert abs(mc["BlueIA_Strong_cheb1"]["bias_S8_sigma"]) < abs(
            mc["BlueIA_Strong_nla"]["bias_S8_sigma"]
        )
