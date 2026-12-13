"""Lightweight smoke & physics-invariant tests for cmb_6x2pt_forecast.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from cmb_6x2pt_forecast import (
    FOOTPRINTS,
    Theory6x2pt,
    build_survey,
    cmb_lensing_noise_nlkk,
    coadded_nlkk,
    verify_cmb_lensing_snrs,
)


def test_footprint_geometry() -> None:
    """UNIONS v2.0.0 (dec >= +30) has zero overlap with ACT DR6 and SPT-3G."""
    assert FOOTPRINTS["unions_x_act"] == 0.0
    assert FOOTPRINTS["unions_x_spt"] == 0.0
    # Disjoint kk sky patches sum to Planck PR4 total area (no double counting)
    total_kk = (
        FOOTPRINTS["kk_patch_spt_act_pr4"]
        + FOOTPRINTS["kk_patch_act_pr4"]
        + FOOTPRINTS["kk_patch_pr4_only"]
    )
    assert abs(total_kk - FOOTPRINTS["planck_pr4_total"]) < 1e-6


def test_cmb_noise_curves_and_snrs() -> None:
    """Calibrated N_L^{kk} curves are positive, ordered, and match published SNRs."""
    ell = np.geomspace(10.0, 2000.0, 50)
    n_pr4 = cmb_lensing_noise_nlkk(ell, "planck_pr4")
    n_act = cmb_lensing_noise_nlkk(ell, "act_dr6")
    n_spt = cmb_lensing_noise_nlkk(ell, "spt3g_main")
    assert np.all(n_pr4 > n_act)
    assert np.all(n_act > n_spt)
    n_coadd = coadded_nlkk(ell, ["planck_pr4", "act_dr6", "spt3g_main"])
    assert np.all(n_coadd < n_spt)

    th = Theory6x2pt(build_survey("lsx"))
    snrs = verify_cmb_lensing_snrs(th)
    assert 38.0 <= snrs["Planck_PR4"]["snr"] <= 46.0
    assert 39.0 <= snrs["ACT_DR6"]["snr"] <= 48.0
    assert 34.0 <= snrs["SPT3G_Main"]["snr"] <= 45.0
    assert snrs["Combined_PR4_ACT_SPT"]["snr"] > snrs["ACT_DR6"]["snr"]


def test_covariance_pd_and_theory_as_data() -> None:
    """Multi-probe covariance is PD and 6x2pt tightens S8 over 3x2pt."""
    th = Theory6x2pt(build_survey("lsx"))
    exp3 = th.build_experiment("3x2pt", r_min_mpch=6.0)
    exp6 = th.build_experiment("6x2pt", r_min_mpch=6.0)
    assert np.linalg.eigvalsh(exp3["cov"]).min() > 0
    assert np.linalg.eigvalsh(exp6["cov"]).min() > 0

    f3 = th.run_fisher(exp3, model="HMCode_EFT_coev")
    f6 = th.run_fisher(exp6, model="HMCode_EFT_coev")
    assert f6["sig_der"]["S8"] < f3["sig_der"]["S8"]
    assert f6["fom_om_s8"] > f3["fom_om_s8"]

    # Theory-as-data MAP recovery gives chi2 ~ 0
    v_fid = th.data_vector_from_cls(th.fid_cl_dict, exp6)
    m_res = th.run_map_fit(exp6, v_fid, model="HMCode_EFT_coev")
    assert m_res["chi2_data"] < 1e-8
    assert abs(m_res["dS8"]) < 1e-6


def test_saved_results_integrity() -> None:
    res_path = (
        Path(__file__).resolve().parent / "results" / "cmb_6x2pt_forecast_results.json"
    )
    assert res_path.exists()
    data = json.loads(res_path.read_text())
    for s in ("lsx", "frostz"):
        assert s in data
        assert (
            data[s]["ladder"]["HMCode_EFT_R6"]["6x2pt"]["sig_S8"]
            < data[s]["ladder"]["HMCode_EFT_R6"]["3x2pt"]["sig_S8"]
        )
        assert (
            data[s]["ladder"]["PCA2_EFT_R6"]["6x2pt"]["sig_S8"]
            < data[s]["ladder"]["PCA2_EFT_R6"]["3x2pt"]["sig_S8"]
        )


if __name__ == "__main__":
    test_footprint_geometry()
    test_cmb_noise_curves_and_snrs()
    test_covariance_pd_and_theory_as_data()
    test_saved_results_integrity()
    print("All cmb_6x2pt tests PASSED.")
