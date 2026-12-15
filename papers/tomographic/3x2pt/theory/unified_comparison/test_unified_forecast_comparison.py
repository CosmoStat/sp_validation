"""Unit and mathematical consistency tests for the unified UNIONS 3x2pt comparison suite."""

from __future__ import annotations

import math
from pathlib import Path

from unified_comparison.unified_forecast_comparison import (
    build_lcdm_catalog,
    build_mg_catalog,
    build_mnu_catalog,
    build_w0wa_catalog,
    cov2x2_from_sigmas_corr,
    fom_from_cov2x2,
    run_all,
)


def test_required_benchmarks_present() -> None:
    lcdm_keys = {x.key for x in build_lcdm_catalog()}
    for required in [
        "planck_pr4_lens",
        "planck_2018_pub",
        "des_y6_pub",
        "des_y6_matched",
        "kids_legacy_matched",
        "unions_3x2pt_lsx",
        "unions_3x2pt_frostz",
        "unions_pca2_lsx",
        "unions_6x2pt_full_lsx",
        "unions_3x2pt_3dfs",
        "unions_3x2pt_clusters",
        "unions_pca2_ho_frostz",
    ]:
        assert required in lcdm_keys, f"Missing required LCDM entry: {required}"


def test_all_2x2_covariances_psd_and_fom_consistent() -> None:
    for item in build_lcdm_catalog():
        cov = cov2x2_from_sigmas_corr(item.sigma_om, item.sigma_s8, item.corr_om_s8)
        fom_calc = fom_from_cov2x2(cov)
        rel_err = abs(fom_calc - item.fom_om_s8) / item.fom_om_s8
        assert rel_err < 0.015, f"FoM mismatch for {item.key}: calc={fom_calc:.1f} vs tab={item.fom_om_s8:.1f}"

    for item in build_w0wa_catalog():
        cov = cov2x2_from_sigmas_corr(item.sigma_w0, item.sigma_wa, item.corr_w0_wa)
        fom_calc = fom_from_cov2x2(cov)
        rel_err = abs(fom_calc - item.fom_w0wa) / item.fom_w0wa
        assert rel_err < 0.015, f"w0wa FoM mismatch for {item.key}: calc={fom_calc:.2f} vs tab={item.fom_w0wa:.2f}"

    for item in build_mg_catalog():
        cov = cov2x2_from_sigmas_corr(item.sigma_mu0, item.sigma_sigma0, item.corr_mu0_sigma0)
        fom_calc = fom_from_cov2x2(cov)
        rel_err = abs(fom_calc - item.fom_mu0_sigma0) / item.fom_mu0_sigma0
        assert rel_err < 0.02, f"MG FoM mismatch for {item.key}: calc={fom_calc:.1f} vs tab={item.fom_mu0_sigma0:.1f}"


def test_physical_ordering_invariants() -> None:
    by_k = {x.key: x for x in build_lcdm_catalog()}
    # frostz beats LSx in 3x2pt
    assert by_k["unions_3x2pt_frostz"].sigma_s8 < by_k["unions_3x2pt_lsx"].sigma_s8
    # 6x2pt beats 3x2pt on both HMCode and PCA2
    assert by_k["unions_6x2pt_frostz"].sigma_s8 < by_k["unions_3x2pt_frostz"].sigma_s8
    assert by_k["unions_pca2_6x2pt_frostz"].sigma_s8 < by_k["unions_pca2_frostz"].sigma_s8
    # Peaks+wavelets recover PCA2 penalty
    assert by_k["unions_pca2_ho_lsx"].sigma_s8 < by_k["unions_pca2_lsx"].sigma_s8
    assert by_k["unions_pca2_ho_frostz"].sigma_s8 < by_k["unions_pca2_frostz"].sigma_s8
    # Planck CMB has positive r(Om, S8), weak lensing 3x2pt has negative r(Om, S8)
    assert by_k["planck_2018_pr4_fisher"].corr_om_s8 > 0.7
    assert by_k["des_y6_matched"].corr_om_s8 < -0.3
    # Neutrino mass catalog has positive uncertainties
    assert all(x.sigma_mnu_mev > 0.0 and math.isfinite(x.sigma_mnu_mev) for x in build_mnu_catalog())


def test_end_to_end_generation_smoke(tmp_path: Path) -> None:
    summary = run_all(tmp_path, verify_sources=False)
    assert (tmp_path / "unified_forecast_comparison.json").exists()
    assert (tmp_path / "unified_forecast_comparison.md").exists()
    for fig in summary["figures"]:
        p = Path(fig)
        assert p.exists() and p.stat().st_size > 20_000
