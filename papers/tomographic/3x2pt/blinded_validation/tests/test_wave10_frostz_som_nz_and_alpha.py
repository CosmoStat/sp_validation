"""Unit tests for River 2 Wave 3: SOM-reweighted nz_som_deep, fixed-stratum
flux-perturbed magnification alpha_mag, and DESI clustering-z w_ur template fitting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from depth_invariant_selection import FROSTZ_EDGES_4BIN, FROSTZ_EDGES_5BIN, select_depth_stratified_quality
from frostz_som_nz_and_alpha import (
    apply_fixed_stratum_selection,
    build_6band_color_features,
    calibrate_stratum_rank_thresholds,
    compute_paired_alpha_mag,
    compute_som_reweighted_nz,
    train_batch_som,
    assign_som_bmu,
)
from wave10_clustering_z_desi import (
    comoving_distance_hmpc,
    fit_clustering_z_template,
    integrate_w_theta,
)


def test_som_reweighting_recovers_color_biased_nz() -> None:
    """SOM reweighting must remove strong color-dependent spectroscopic incompleteness."""
    rng = np.random.default_rng(42)
    # Two distinct color populations: blue (z ~ 0.35) and red (z ~ 0.55)
    # Wide field: 50% blue, 50% red -> true <z> = 0.45
    n_w = 4000
    f_blue_w = np.exp(-0.4 * np.log(10) * (np.array([21.5, 21.2, 20.9, 20.6, 20.4, 20.3]) - 23.9))
    f_red_w = np.exp(-0.4 * np.log(10) * (np.array([23.2, 22.0, 20.8, 20.2, 19.8, 19.7]) - 23.9))
    f_wide = np.vstack([
        f_blue_w * np.exp(rng.normal(0.0, 0.08, (n_w // 2, 6))),
        f_red_w * np.exp(rng.normal(0.0, 0.08, (n_w // 2, 6))),
    ])
    ok_wide = np.ones_like(f_wide, dtype=bool)
    # Inject a few missing u-band detections to test missing-band robustness
    ok_wide[:20, 0] = False

    # Spec sample: 80% blue, 20% red -> naive unweighted <z> = 0.39 (biased by -0.06!)
    n_sb, n_sr = 1600, 400
    f_spec = np.vstack([
        f_blue_w * np.exp(rng.normal(0.0, 0.08, (n_sb, 6))),
        f_red_w * np.exp(rng.normal(0.0, 0.08, (n_sr, 6))),
    ])
    ok_spec = np.ones_like(f_spec, dtype=bool)
    z_spec = np.concatenate([
        rng.normal(0.35, 0.03, n_sb),
        rng.normal(0.55, 0.03, n_sr),
    ])
    jk_ids = rng.integers(0, 12, size=len(z_spec))

    X_w, med, std = build_6band_color_features(f_wide, ok_wide)
    X_s, _, _ = build_6band_color_features(f_spec, ok_spec, med, std)
    assert np.all(np.isfinite(X_w)) and np.all(np.isfinite(X_s))

    W = train_batch_som(X_w, grid_shape=(6, 6), n_epochs=15, seed=7)
    bmu_w = assign_som_bmu(X_w, W)
    bmu_s = assign_som_bmu(X_s, W)

    z_grid = np.linspace(0.0, 1.0, 201)
    res = compute_som_reweighted_nz(z_spec, bmu_s, bmu_w, z_grid, n_cells=36, bw_smooth=0.01, jk_ids=jk_ids)

    naive_mean = float(np.mean(z_spec))
    assert abs(naive_mean - 0.45) > 0.045
    assert abs(res["z_mean"] - 0.45) < 0.008
    assert res["cov_frac"] > 0.98
    assert res["sigma_dz_jk"] > 0.0 and np.isfinite(res["sigma_dz_jk"])
    assert abs(np.trapezoid(res["nz"], z_grid) - 1.0) < 1e-4


def test_fixed_stratum_thresholds_match_selection_and_respond_to_flux_boost() -> None:
    """Calibrated fixed-stratum thresholds reproduce select_depth_stratified_quality at
    kappa=0 and respond monotonically with alpha_mag > 0 when SNR improves under +dkappa.
    """
    rng = np.random.default_rng(123)
    n = 15_000
    z_phot = rng.uniform(0.20, 0.85, n)
    depth = rng.normal(0.0, 1.0, n)
    seeing = rng.normal(0.0, 1.0, n)
    sig_z = np.exp(-3.4 - 0.18 * depth + 0.08 * seeing + rng.normal(0.0, 0.25, n))
    odds = np.clip(0.80 + 0.05 * depth + rng.normal(0.0, 0.08, n), 0.1, 0.999)

    for edges in (FROSTZ_EDGES_5BIN, FROSTZ_EDGES_4BIN):
        m_direct = select_depth_stratified_quality(z_phot, sig_z, odds, depth, seeing, edges, keep_frac=0.70)
        th = calibrate_stratum_rank_thresholds(z_phot, sig_z, odds, depth, seeing, edges, keep_frac=0.70)
        m_fixed, b0 = apply_fixed_stratum_selection(z_phot, sig_z, odds, depth, seeing, th)

        # Agreement at kappa=0 should be >= 99%
        agree = float(np.mean(m_direct == m_fixed))
        assert agree > 0.99

        # Under +dkappa=0.01 flux boost, sig_z drops by 2% and odds increases slightly -> more objects kept
        _, bp = apply_fixed_stratum_selection(z_phot, sig_z * 0.98, np.clip(odds + 0.005, 0.0, 1.0), depth, seeing, th)
        _, bm = apply_fixed_stratum_selection(z_phot, sig_z * 1.02, np.clip(odds - 0.005, 0.0, 1.0), depth, seeing, th)
        alpha_res = compute_paired_alpha_mag(b0, bp, bm, len(edges) - 1, dkappa=0.01, n_boot=100)
        assert alpha_res["total"]["alpha_mag_flux"] > 0.1
        assert alpha_res["total"]["alpha_mag_flux_err"] > 0.0
        for b in alpha_res["bins"]:
            assert abs(b["C_mag_5s_minus_2"] - 2.0 * (b["alpha_mag_flux"] - 1.0)) < 1e-4
            assert abs(b["s_eff"] - 0.4 * b["alpha_mag_flux"]) < 1e-4


def test_clustering_z_template_shift_recovery() -> None:
    """fit_clustering_z_template must accurately recover a known redshift shift dz."""
    chi_05 = float(comoving_distance_hmpc(0.5)[0])
    assert 1250.0 < chi_05 < 1400.0

    # Check integrate_w_theta
    th = np.array([1.0, 2.0, 4.0, 8.0])
    w = np.array([0.4, 0.2, 0.1, 0.05])
    cov = np.diag([0.02**2, 0.01**2, 0.005**2, 0.003**2])
    val, err = integrate_w_theta(th, w, cov, 1.0, 5.0)
    assert val > 0.2 and err > 0.0

    # Synthetic w_ur(z_s) shifted by +0.025 relative to template
    z_grid = np.linspace(0.0, 1.2, 241)
    nz_t = np.exp(-0.5 * ((z_grid - 0.52) / 0.055) ** 2)
    nz_t /= np.trapezoid(nz_t, z_grid)

    z_s = np.arange(0.11, 1.04, 0.03)
    true_dz = 0.025
    rng = np.random.default_rng(99)
    y_true = 0.04 * np.interp(z_s - true_dz, z_grid, nz_t, left=0.0, right=0.0)
    y_err = np.full_like(z_s, 0.005)
    y_obs = y_true + rng.normal(0.0, y_err)

    fit = fit_clustering_z_template(z_s, y_obs, y_err, z_grid, nz_t, z_window=(0.30, 0.78))
    assert abs(fit["dz_wz"] - true_dz) < 3.0 * fit["dz_wz_err"]
    assert abs(fit["dz_wz"] - true_dz) < 0.010
    assert 0.80 < fit["stretch_wz"] < 1.20


def test_reblind_dv_atomic_exact_invariance() -> None:
    """reblind_dv_atomic must match fresh apply_blind_atomic to machine precision (<1e-12)
    while leaving w(theta) strictly unshifted.
    """
    from blinding import apply_blind_atomic, reblind_dv_atomic
    from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config

    cfg = load_analysis_config()
    eng_old = ThreeByTwoEngine.create("frostz", cfg)
    eng_new = ThreeByTwoEngine.create("frostz", cfg)
    eng_new.lens_meta = dict(eng_new.lens_meta)
    eng_new.lens_meta["alpha_mag"] = [0.83, 0.75, 0.88, 1.47, 3.30]

    m_old = build_scale_cut_mask(eng_old.theta_arcmin, eng_old.lens_meta["z_means"], cfg, "eft_1loop")
    m_new = build_scale_cut_mask(eng_new.theta_arcmin, eng_new.lens_meta["z_means"], cfg, "eft_1loop")

    rng = np.random.default_rng(7)
    n_th = len(eng_old.theta_arcmin)
    raw = {
        "xi_p": rng.normal(1e-5, 1e-6, (10, n_th)),
        "xi_m": rng.normal(1e-5, 1e-6, (10, n_th)),
        "gt": rng.normal(1e-4, 1e-5, (5, 4, n_th)),
        "w": rng.normal(1e-2, 1e-3, (5, n_th)),
    }
    throwaway = (0.33, 0.78)
    dv_old, _ = apply_blind_atomic(raw, eng_old, m_old, throwaway_point=throwaway)
    dv_rebl, st = reblind_dv_atomic(dv_old, eng_old, m_old, eng_new, m_new, throwaway_point=throwaway)
    dv_fresh, _ = apply_blind_atomic(raw, eng_new, m_new, throwaway_point=throwaway)

    assert st["BLIND_MODE"] == "muir-3x2pt-w-invariant"
    for k in ("xi_p", "xi_m", "gt", "w"):
        assert np.max(np.abs(dv_rebl[k] - dv_fresh[k])) < 1e-12
    assert np.max(np.abs(dv_rebl["w"] - raw["w"])) == 0.0

