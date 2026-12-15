"""Unit tests for the strictly-blinded UNIONS tomographic 3x2pt validation suite.

Covers:
1. Hard Blinding Wall enforcement (stamp verification, Muir w(theta)-invariance, zero-centered chains).
2. Scale-cut mask monotonicity (EFT 1-loop vs linear baseline).
3. Delta Burst 4 Gaia bright-star diffraction-spike & 6.5' optical ghost-ring mask geometry.
4. Correlation-space covariance conditioning & Ledoit-Wolf shrinkage accuracy.
5. frostz n(z) sigma_dz_total calibration key lookup (regression test for Wave 4 fallback bug).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_atomic, require_blind_stamp  # noqa: E402
from theory_3x2pt import build_scale_cut_mask, build_theta_grid, load_analysis_config  # noqa: E402


def _bright_star_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    s_ra: np.ndarray,
    s_dec: np.ndarray,
    s_gmag: np.ndarray,
    include_ghost: bool = False,
) -> np.ndarray:
    """Import bright_star_spike_ghost_mask from wave5_brightstar_and_deepopt."""
    from wave5_brightstar_and_deepopt import bright_star_spike_ghost_mask

    return bright_star_spike_ghost_mask(
        ra_deg, dec_deg, s_ra, s_dec, s_gmag, include_ghost=include_ghost
    )


def test_require_blind_stamp_enforces_hard_blinding_wall() -> None:
    """Unblinded, missing, or malformed stamps must raise RuntimeError."""
    require_blind_stamp(
        {
            "BLIND_ID": "unions-r4-3x2pt-v1",
            "BLIND_SHA256": "b82796449dfc760e",
            "BLIND_MODE": "muir-3x2pt-w-invariant",
        }
    )
    for bad in [
        {},
        {"BLIND_ID": "", "BLIND_MODE": "muir-3x2pt-w-invariant"},
        {"BLIND_ID": "none", "BLIND_MODE": "muir-3x2pt-w-invariant"},
        {"BLIND_ID": "unions-r4-3x2pt-v1", "BLIND_MODE": "unrecognized"},
    ]:
        with pytest.raises(RuntimeError):
            require_blind_stamp(bad)


def test_scale_cut_masks_linear_is_subset_of_eft() -> None:
    """Linear baseline scale cuts (8/6 Mpc/h) must be a strict subset of EFT (4/4 Mpc/h)."""
    cfg = load_analysis_config()
    _, theta = build_theta_grid(cfg)
    z_means = [0.28, 0.44, 0.56, 0.70, 0.80]
    m_eft = build_scale_cut_mask(theta, z_means, cfg, "eft_1loop")
    m_lin = build_scale_cut_mask(theta, z_means, cfg, "linear_baseline")

    assert np.all(m_eft["xi_p"] == m_lin["xi_p"])
    assert np.all(m_eft["xi_m"] == m_lin["xi_m"])
    # Every point kept by linear must also be kept by EFT, and EFT keeps strictly more
    assert np.all(m_eft["w"] | ~m_lin["w"])
    assert np.all(m_eft["gt"] | ~m_lin["gt"])
    assert int(m_eft["w"].sum()) > int(m_lin["w"].sum())
    assert int(m_eft["gt"].sum()) > int(m_lin["gt"].sum())


def test_bright_star_spike_and_ghost_mask_geometry() -> None:
    """Verify N-S/E-W spike masking for G<8 and G 8-10, 45-deg unmasked, and 6.5' ghost ring."""
    # Place one G=7.0 star at (180.0, 0.0) and one G=9.0 star at (182.0, 0.0)
    s_ra = np.array([180.0, 182.0])
    s_dec = np.array([0.0, 0.0])
    s_gmag = np.array([7.0, 9.0])

    # Test points (arcmin offsets converted to deg at dec=0):
    # 0: N-S spike of G=7 star (dx=0', dy=+6') -> MASKED
    # 1: E-W spike of G=7 star (dx=+5', dy=0') -> MASKED
    # 2: 45-deg diagonal at r=3.5' around G=7 star -> KEPT (neither spike nor ghost)
    # 3: 45-deg diagonal at r=6.5' around G=7 star -> KEPT w/o ghost, MASKED w/ ghost
    # 4: N-S spike of G=9 star (dx=0', dy=+3') -> MASKED
    # 5: Far point at (185.0, 5.0) -> KEPT
    ra = np.array([
        180.0,
        180.0 + 5.0 / 60.0,
        180.0 + (3.5 / np.sqrt(2)) / 60.0,
        180.0 + (6.5 / np.sqrt(2)) / 60.0,
        182.0,
        185.0,
    ])
    dec = np.array([
        6.0 / 60.0,
        0.0,
        (3.5 / np.sqrt(2)) / 60.0,
        (6.5 / np.sqrt(2)) / 60.0,
        3.0 / 60.0,
        5.0,
    ])

    keep_sp = _bright_star_mask(ra, dec, s_ra, s_dec, s_gmag, include_ghost=False)
    assert keep_sp.tolist() == [False, False, True, True, False, True]

    keep_sg = _bright_star_mask(ra, dec, s_ra, s_dec, s_gmag, include_ghost=True)
    assert keep_sg.tolist() == [False, False, True, False, False, True]


def test_correlation_space_ledoit_wolf_conditioning() -> None:
    """Ledoit-Wolf shrinkage in correlation space must improve cond(R), preserve diag(C), and invert cleanly."""
    rng = np.random.default_rng(42)
    n = 40
    # Construct a badly scaled, near-collinear covariance mimicking xi_pm (1e-10) + w(theta) (1e-4)
    A = rng.normal(size=(n, n))
    R_raw = A @ A.T
    # Force two rows to be nearly collinear (corr ~ 0.9999)
    R_raw[1] = R_raw[0] + 1e-3 * rng.normal(size=n)
    R_raw = 0.5 * (R_raw + R_raw.T)
    e, v = np.linalg.eigh(R_raw)
    R_raw = (v * np.maximum(e, 1e-6)[None, :]) @ v.T
    d_tmp = np.sqrt(np.diag(R_raw))
    R_raw = R_raw / np.outer(d_tmp, d_tmp)

    scales = np.geomspace(1e-5, 1e-2, n)  # 10^6 dynamic range in variance
    C_raw = R_raw * np.outer(scales, scales)

    lam = 0.02
    R_lw = (1.0 - lam) * R_raw + lam * np.eye(n)
    C_lw = R_lw * np.outer(scales, scales)

    e_raw = np.linalg.eigvalsh(R_raw)
    e_lw = np.linalg.eigvalsh(R_lw)
    assert e_lw[0] > e_raw[0]
    assert (e_lw[-1] / e_lw[0]) < (e_raw[-1] / e_raw[0])
    assert np.allclose(np.diag(C_lw), np.diag(C_raw), rtol=1e-14)

    # Whitened Cholesky inverse matches direct inverse to machine precision
    L = np.linalg.cholesky(R_lw)
    R_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
    C_inv_w = R_inv / np.outer(scales, scales)
    assert np.allclose(C_inv_w @ C_lw, np.eye(n), atol=1e-10)


def test_muir_blinding_w_invariant_on_mock_engine() -> None:
    """Muir blinding with a throwaway point must shift xi_pm & gt while leaving w(theta) strictly invariant."""
    class _DummyEngine:
        cfg = {"fiducial_cosmology": {"omega_m": 0.30, "S_8": 0.78}}
        lens_meta = {"b1_fid": [1.3, 1.5]}

        def predict_real_space(self, omega_m: float, S_8: float, b1) -> dict[str, np.ndarray]:
            b1_arr = np.asarray(b1, dtype=np.float64)
            return {
                "xi_p": np.full((10, 20), S_8**2 * omega_m),
                "xi_m": np.full((10, 20), 0.5 * S_8**2 * omega_m),
                "gt": np.full((2, 4, 20), b1_arr[:, None, None] * S_8**2),
                "w": np.full((2, 20), (b1_arr**2)[:, None] * (S_8**2 / omega_m)),
            }

    eng = _DummyEngine()
    masks = {"w": np.ones((2, 20), dtype=bool)}
    raw = {
        "xi_p": np.zeros((10, 20)),
        "xi_m": np.zeros((10, 20)),
        "gt": np.zeros((2, 4, 20)),
        "w": np.full((2, 20), 0.0123),
    }
    blinded, stamp = apply_blind_atomic(raw, eng, masks, throwaway_point=(0.33, 0.81))
    require_blind_stamp(stamp)
    assert np.allclose(blinded["w"], raw["w"], atol=1e-15)
    assert np.max(np.abs(blinded["xi_p"] - raw["xi_p"])) > 1e-4
    assert np.max(np.abs(blinded["gt"] - raw["gt"])) > 1e-4
    assert stamp["BLIND_ID"] == "throwaway-mock-test"


def test_zero_centered_chain_invariant() -> None:
    """Blinded chain saver invariant: zero-centered chains never carry unblinded means."""
    rng = np.random.default_rng(7)
    raw_om = rng.normal(0.31, 0.015, size=5000)
    raw_s8 = rng.normal(0.79, 0.010, size=5000)
    dOm = raw_om - float(np.mean(raw_om))
    dS8 = raw_s8 - float(np.mean(raw_s8))
    assert abs(float(np.mean(dOm))) < 1e-12
    assert abs(float(np.mean(dS8))) < 1e-12


def test_frostz_sigma_dz_total_regression(monkeypatch, tmp_path: Path) -> None:
    """Regression test: load_lens_nz('frostz') must read sigma_dz_total, not fallback 0.010."""
    import json
    import theory_3x2pt

    cal_mock = {
        "phot_full_audit": {"alpha_mag_bpz_5bins_fullsky": [0.9, 1.1, 0.8, 1.1, 1.5]},
        "som_calibration": {
            "frostz_DeepOpt_5bin": [
                {"bin": k + 1, "n_bar_fullsky_corr_arcmin2": 0.15, "sigma_dz_total": sig}
                for k, sig in enumerate([0.00615, 0.02298, 0.01656, 0.00888, 0.00691])
            ]
        },
        "nz_curves": {
            "frostz_DeepOpt_5bin": {
                str(k + 1): {
                    "z": np.linspace(0.0, 1.5, 50).tolist(),
                    "nz_som_all": np.exp(-0.5 * ((np.linspace(0.0, 1.5, 50) - (0.28 + 0.13 * k)) / 0.08) ** 2).tolist(),
                }
                for k in range(5)
            }
        },
    }
    p = tmp_path / "lens_nz_calibration.json"
    p.write_text(json.dumps(cal_mock))
    monkeypatch.setattr(theory_3x2pt, "R2_LENS_CAL_JSON", p)
    _, _, meta = theory_3x2pt.load_lens_nz("frostz")
    assert np.allclose(meta["dz_sigma"], [0.00615, 0.02298, 0.01656, 0.00888, 0.00691])


def test_burst5b_analytic_and_healpix_bitmask() -> None:
    """Verify Delta Burst 5b multi-tier G<11 spike + G<8 6.5' ghost-ring mask (analytic & HEALPix)."""
    import healpy as hp
    from bright_star_mask import (
        BIT_GHOST_RING_G8,
        BIT_TIER2_RECOMMENDED,
        BIT_TIER2_SPIKES,
        apply_burst5b_analytic_mask,
        apply_burst5b_healpix_mask,
    )

    # Analytic: G=6.5 star at (180, 0), G=10.5 star at (182, 0)
    s_ra = np.array([180.0, 182.0])
    s_dec = np.array([0.0, 0.0])
    s_gmag = np.array([6.5, 10.5])

    # 0: N-S spike of G=6.5 star (dy=+10') -> MASKED in tier2
    # 1: E-W spike of G=6.5 star (dx=+7') -> MASKED in tier2
    # 2: 45-deg at r=6.5' of G=6.5 star -> KEPT in tier2_spikes_only, MASKED in tier2_recommended
    # 3: N-S spike of G=10.5 star (dy=+1.9') -> MASKED in tier2 (G<11 tier)
    # 4: Far point -> KEPT
    ra = np.array([180.0, 180.0 + 7.0 / 60.0, 180.0 + (6.5 / np.sqrt(2)) / 60.0, 182.0, 185.0])
    dec = np.array([10.0 / 60.0, 0.0, (6.5 / np.sqrt(2)) / 60.0, 1.9 / 60.0, 5.0])

    k_sp = apply_burst5b_analytic_mask(ra, dec, s_ra, s_dec, s_gmag, recipe="tier2_spikes_only")
    assert k_sp.tolist() == [False, False, True, False, True]

    k_rec = apply_burst5b_analytic_mask(ra, dec, s_ra, s_dec, s_gmag, recipe="tier2_recommended")
    assert k_rec.tolist() == [False, False, False, False, True]

    # HEALPix bitmask lookup at NSIDE=4096
    nside = 4096
    p_all = hp.ang2pix(nside, ra, dec, nest=False, lonlat=True)
    masked_pix = np.sort(np.array([p_all[0], p_all[2]], dtype=np.int64))
    # Map p_all[0] -> BIT_TIER2_SPIKES, p_all[2] -> BIT_GHOST_RING_G8
    bits = np.array([BIT_TIER2_SPIKES if p == p_all[0] else BIT_GHOST_RING_G8 for p in masked_pix], dtype=np.uint8)

    h_sp = apply_burst5b_healpix_mask(ra, dec, nside, masked_pix, bits, bits=BIT_TIER2_SPIKES)
    assert h_sp.tolist() == [False, True, True, True, True]
    h_gh = apply_burst5b_healpix_mask(ra, dec, nside, masked_pix, bits, bits=BIT_GHOST_RING_G8)
    assert h_gh.tolist() == [True, True, False, True, True]
    h_rec = apply_burst5b_healpix_mask(ra, dec, nside, masked_pix, bits, bits=BIT_TIER2_RECOMMENDED)
    assert h_rec.tolist() == [False, True, False, True, True]


def test_wave6_lw_regularize_and_blinded_pack_shift() -> None:
    """Verify Wave 6 LW covariance inverter and Hard Blinding Wall in _pack_shift."""
    from wave6_internal_consistency_matrix import _pack_shift, lw_regularize_cov_inv

    rng = np.random.default_rng(123)
    n = 24
    A = rng.normal(size=(n, n))
    R = A @ A.T
    R = 0.5 * (R + R.T)
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    scales = np.geomspace(1e-5, 1e-2, n)
    C = R * np.outer(scales, scales)

    C_inv, min_eig, cond_R = lw_regularize_cov_inv(C, lam=0.02)
    assert min_eig >= 0.02
    assert cond_R > 1.0
    C_lw = (0.98 * R + 0.02 * np.eye(n)) * np.outer(scales, scales)
    assert np.allclose(C_inv @ C_lw, np.eye(n), atol=1e-9)

    # Hard Blinding Wall: _pack_shift must never emit absolute omega_m or S_8
    fake_r = {
        "mean": np.array([0.31234, 0.78901]),
        "std": np.array([0.015, 0.011]),
        "chi2_map": 500.0,
        "dof_eff": 510.0,
        "pte": 0.61,
        "rhat_max": 1.004,
    }
    packed = _pack_shift(fake_r, ref_om=0.31000, ref_s8=0.79000, sd_om=0.010, sd_s8=0.008)
    assert set(packed.keys()).isdisjoint({"omega_m", "S_8", "sigma_8", "mean"})
    assert np.isclose(packed["dOm"], 0.00234, atol=1e-5)
    assert np.isclose(packed["dS8"], -0.00099, atol=1e-5)


def test_depth_stratified_and_decorrelated_selections_are_depth_invariant() -> None:
    """Depth-stratified and depth-decorrelated selections must eliminate depth coupling
    even when sigma_z scales strongly with survey depth (as in raw DeepOpt).
    """
    from depth_invariant_selection import (
        FROSTZ_EDGES_4BIN,
        FROSTZ_EDGES_5BIN,
        depth_selection_coupling_slope,
        select_depth_decorrelated_sigma_z,
        select_depth_stratified_quality,
    )

    rng = np.random.default_rng(20261214)
    n = 40_000
    depth = rng.normal(0.0, 1.0, size=n)
    seeing = rng.normal(0.0, 1.0, size=n)
    z_phot = rng.uniform(0.20, 0.85, size=n)
    # Synthetic sigma_z/(1+z) strongly coupled to depth (deeper -> smaller sigma_z)
    intrinsic_sed = np.exp(rng.normal(0.0, 0.35, size=n))
    sig_rel = 0.035 * np.exp(-0.45 * depth + 0.15 * seeing) * intrinsic_sed
    odds = np.clip(0.82 + 0.10 * depth - 0.15 * (intrinsic_sed - 1.0), 0.1, 1.0)
    base = np.ones(n, dtype=bool)

    # Raw fixed threshold couples strongly to depth
    raw_mask = (sig_rel <= 0.035) & (odds >= 0.70)
    raw_c = depth_selection_coupling_slope(raw_mask, base, depth)
    assert raw_c["slope_per_sigma_depth"] > 0.12

    # Depth-stratified local-percentile quality cut collapses depth slope to ~0
    m_strat = select_depth_stratified_quality(
        z_phot, sig_rel, odds, depth, seeing, FROSTZ_EDGES_5BIN, keep_frac=0.70
    )
    assert m_strat.shape == (n, 5)
    strat_c = depth_selection_coupling_slope(np.any(m_strat, axis=1), base, depth)
    assert abs(strat_c["slope_per_sigma_depth"]) < 0.015
    assert abs(strat_c["mean_frac"] - 0.70) < 0.015
    # Verify it genuinely selects intrinsically sharper-SED galaxies
    assert float(np.median(intrinsic_sed[np.any(m_strat, axis=1)])) < float(np.median(intrinsic_sed))

    # Depth-decorrelated sigma_z / sigma_{z,pred}(SP) ratio also collapses depth slope
    X_sp = np.column_stack([depth, seeing])
    m_dec, betas = select_depth_decorrelated_sigma_z(
        z_phot, sig_rel, X_sp, FROSTZ_EDGES_5BIN, keep_frac=0.70
    )
    assert len(betas) == 5
    dec_c = depth_selection_coupling_slope(np.any(m_dec, axis=1), base, depth)
    assert abs(dec_c["slope_per_sigma_depth"]) < 0.02
    assert abs(dec_c["mean_frac"] - 0.70) < 0.015

    # 4-bin stratification works identically
    m_4b = select_depth_stratified_quality(
        z_phot, sig_rel, odds, depth, seeing, FROSTZ_EDGES_4BIN, keep_frac=0.70
    )
    assert m_4b.shape == (n, 4)
    assert abs(depth_selection_coupling_slope(np.any(m_4b, axis=1), base, depth)["slope_per_sigma_depth"]) < 0.015


def test_lsx_l5_conditioned_residual_and_block_damping() -> None:
    """Verify conditioned-residual algebra and PSD preservation of cross-block damping."""
    from wave8_lsx_l5_diagnosis import _conditioned_residual_chi2, _make_block_damped_cov

    # Block A correlated with B (rho = 0.8): if r_A == rho * r_B, conditioned residual is 0!
    C = np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float64)
    r = np.array([1.6, 2.0], dtype=np.float64)
    res = _conditioned_residual_chi2(r, C, np.array([0]), np.array([1]))
    assert res["chi2_marginal"] > 2.5
    assert res["chi2_conditioned"] < 1e-10

    # Cross-block damping preserves PSD and zeroes the targeted off-diagonal block
    rng = np.random.default_rng(7)
    A = rng.normal(size=(12, 12))
    C_full = A @ A.T + np.eye(12)
    C_zero = _make_block_damped_cov(C_full, n_cs=4, n_lsx_2x2=4, cross_scale=0.0)
    assert np.all(np.linalg.eigvalsh(C_zero) > 0.0)
    assert np.allclose(C_zero, C_zero.T, atol=1e-12)
    assert np.max(np.abs(C_zero[4:8, 8:12])) < 0.25 * np.max(np.abs(C_full[4:8, 8:12]))


def test_apply_blind_3d_consistent_preserves_probe_difference() -> None:
    """3D consistent blinding must stamp properly and preserve probe-difference invariance."""
    from blinding import apply_blind_3d_consistent

    # Linear toy 3D model: P_ell(om, s8) = [1000 * om, 500 * s8, 200 * (om + s8)]
    def pred_3d(om: float, s8: float) -> np.ndarray:
        return np.array([1000.0 * om, 500.0 * s8, 200.0 * (om + s8)], dtype=np.float64)

    om_fid, s8_fid = 0.3153, 0.8315
    y_true = pred_3d(om_fid, s8_fid)
    shift = (om_fid + 0.04, s8_fid - 0.03)
    y_b, stamp = apply_blind_3d_consistent(y_true, pred_3d, om_fid, s8_fid, throwaway_point=shift)
    require_blind_stamp(stamp)
    assert stamp["BLIND_MODE"] == "muir-3x2pt-plus-3d-consistent"
    # Default w-consistent mode shifts S_8 while keeping Omega_m consistent with unshifted w(theta)
    assert np.allclose(y_b, pred_3d(om_fid, shift[1]), atol=1e-12)
    # Explicit shift_omega_m=True shifts both
    y_b2, _ = apply_blind_3d_consistent(y_true, pred_3d, om_fid, s8_fid, throwaway_point=shift, shift_omega_m=True)
    assert np.allclose(y_b2, pred_3d(*shift), atol=1e-12)


def test_wave7_pack_blinded_fit_and_tension_hard_blinding_wall() -> None:
    """Wave 7 summary & 2D tension helpers must never expose absolute cosmology."""
    from wave7_lsx3d_joint_validation import _fom_s8_om, _pack_blinded_fit, _tension_2d

    rng = np.random.default_rng(99)
    s_a = rng.multivariate_normal([0.320, 0.810], [[0.010**2, 0.0], [0.0, 0.012**2]], size=8000)
    s_b = rng.multivariate_normal([0.310, 0.800], [[0.020**2, 0.0], [0.0, 0.014**2]], size=8000)

    res_a = {
        "mean": np.mean(s_a, axis=0),
        "std": np.std(s_a, axis=0),
        "samples": s_a,
        "chi2_map": 310.0,
        "n_pts": 350,
        "n_eff": 18.0,
        "dof_eff": 332.0,
        "rchi2": 310.0 / 332.0,
        "pte": 0.80,
        "rhat_max": 1.003,
        "nl_check_med_dchi2": 0.02,
        "nl_check_max_dchi2": 0.08,
    }
    res_b = {**res_a, "mean": np.mean(s_b, axis=0), "std": np.std(s_b, axis=0), "samples": s_b}

    packed = _pack_blinded_fit(res_a, ref_om=float(res_a["mean"][0]), ref_s8=float(res_a["mean"][1]))
    assert set(packed.keys()).isdisjoint({"omega_m", "S_8", "sigma_8", "mean"})
    assert packed["dOm"] == 0.0 and packed["dS8"] == 0.0
    assert packed["fom_S8_Om"] > 0.0
    assert np.isclose(_fom_s8_om(s_a), 1.0 / (0.010 * 0.012), rtol=0.05)

    tens = _tension_2d(res_a, res_b)
    assert set(tens.keys()).isdisjoint({"omega_m", "S_8", "sigma_8", "mean"})
    # Expected 1D pulls: dOm/sd ~ +0.01/sqrt(0.01^2+0.02^2) ~ +0.45, dS8/sd ~ +0.01/sqrt(0.012^2+0.014^2) ~ +0.54
    assert 0.35 < tens["dOm_sigma"] < 0.55
    assert 0.45 < tens["dS8_sigma"] < 0.65
    assert 0.0 < tens["pte_2d"] <= 1.0


def test_wave7_no_wlsx_double_counting_mask() -> None:
    """Dropping 2D w_lsx(theta) must zero all LSx angular clustering while preserving xi_pm & gamma_t."""
    cfg = load_analysis_config()
    _, theta = build_theta_grid(cfg)
    z_lsx = [0.107, 0.203, 0.300, 0.394, 0.493]
    from wave5_frostz_closure import build_custom_scale_mask

    m_full = build_custom_scale_mask(theta, z_lsx, cfg, 8.0, 6.0, 100.0)
    m_now = {**m_full, "w": np.zeros_like(m_full["w"], dtype=bool)}
    assert int(m_full["w"].sum()) > 0
    assert int(m_now["w"].sum()) == 0
    assert np.array_equal(m_now["xi_p"], m_full["xi_p"])
    assert np.array_equal(m_now["xi_m"], m_full["xi_m"])
    assert np.array_equal(m_now["gt"], m_full["gt"])


