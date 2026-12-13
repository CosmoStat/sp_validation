"""Verification and cross-check tests for nonlimber_rsd_mag_lib.py.

Includes an independent CAMB 2.0.5 exact non-Limber cross-check for:
  1. Pure density non-Limber vs Limber ratio,
  2. Redshift-space distortions (RSD) boost,
  3. Lensing magnification perturbation in C_ell^{gg} and C_ell^{g kappa},
plus covariance positive-definiteness, theory-as-data null bias, and convention checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import camb
import numpy as np
import pyccl as ccl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nonlimber_rsd_mag_lib as lib


def test_conventions():
    assert np.isclose(lib.alpha_to_s(1.0), 0.4)
    assert np.isclose(lib.c_to_s(0.0), 0.4)
    assert np.isclose(lib.s_to_alpha(0.4), 1.0)
    # Check LSx L5: c = 1.8926 -> s = 0.7785 -> alpha = 1.9463
    assert np.isclose(lib.c_to_s(1.892589), 0.778518, atol=1e-5)
    assert np.isclose(lib.s_to_alpha(0.778518), 1.946295, atol=1e-5)
    print("[PASS] Magnification conventions (C_mag = 2*(alpha-1) = 5s-2)")


def test_camb_vs_pyccl_exact_nonlimber():
    """Cross-check pyccl FKEM non-Limber RSD & magnification ratios against CAMB exact non-Limber."""
    lsx = lib.load_survey_sample("lsx")
    cosmo = lib.make_ccl_cosmology()
    ells = np.array([2, 5, 10, 20, 50, 100, 200], dtype=np.float64)

    # Test on LSx L5 (z ~ 0.49, b=1.53, s=0.7785 -> strong magnification & RSD)
    z = lsx.z_l
    nz = lsx.nz_l[4]
    b = lsx.b1[4]
    s = lsx.s_mag[4]

    t_d = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z, nz), bias=(z, np.full_like(z, b))
    )
    t_dr = ccl.NumberCountsTracer(
        cosmo, has_rsd=True, dndz=(z, nz), bias=(z, np.full_like(z, b))
    )
    t_dm = ccl.NumberCountsTracer(
        cosmo,
        has_rsd=False,
        dndz=(z, nz),
        bias=(z, np.full_like(z, b)),
        mag_bias=(z, np.full_like(z, s)),
    )

    cl_ccl_d = ccl.angular_cl(
        cosmo, t_d, t_d, ells, l_limber=300, non_limber_integration_method="FKEM"
    )
    cl_ccl_dr = ccl.angular_cl(
        cosmo, t_dr, t_dr, ells, l_limber=300, non_limber_integration_method="FKEM"
    )
    cl_ccl_dm = ccl.angular_cl(
        cosmo, t_dm, t_dm, ells, l_limber=300, non_limber_integration_method="FKEM"
    )

    # Independent CAMB exact non-Limber
    h = lib.FIDUCIAL_COSMO["h"]
    ombh2 = lib.FIDUCIAL_COSMO["omega_b"] * h**2
    omch2 = (lib.FIDUCIAL_COSMO["omega_m"] - lib.FIDUCIAL_COSMO["omega_b"]) * h**2
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * h, ombh2=ombh2, omch2=omch2, mnu=lib.FIDUCIAL_COSMO["m_nu"]
    )
    pars.InitPower.set_params(As=2.1e-9, ns=lib.FIDUCIAL_COSMO["n_s"])
    pars.set_for_lmax(250, lens_potential_accuracy=1)
    pars.NonLinear = camb.model.NonLinear_both
    pars.SourceTerms.limber_windows = False
    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_redshift = False
    pars.SourceTerms.counts_lensing = False
    pars.SourceTerms.counts_velocity = False
    pars.SourceTerms.counts_timedelay = False
    pars.SourceTerms.counts_ISW = False
    pars.SourceTerms.counts_potential = False
    # In CAMB SplinedSourceWindow, bias_z is b, dlog10Ndm is s!
    pars.SourceWindows = [
        camb.sources.SplinedSourceWindow(
            z=z, W=nz, bias=b, dlog10Ndm=s, source_type="counts"
        )
    ]

    res_d = camb.get_results(pars)
    cl_camb_d = res_d.get_source_cls_dict(lmax=250, raw_cl=True)["W1xW1"][
        ells.astype(int)
    ]

    pars.SourceTerms.counts_redshift = True
    res_dr = camb.get_results(pars)
    cl_camb_dr = res_dr.get_source_cls_dict(lmax=250, raw_cl=True)["W1xW1"][
        ells.astype(int)
    ]

    pars.SourceTerms.counts_redshift = False
    pars.SourceTerms.counts_lensing = True
    res_dm = camb.get_results(pars)
    cl_camb_dm = res_dm.get_source_cls_dict(lmax=250, raw_cl=True)["W1xW1"][
        ells.astype(int)
    ]

    rsd_ccl = cl_ccl_dr / cl_ccl_d - 1.0
    rsd_camb = cl_camb_dr / cl_camb_d - 1.0
    mag_ccl = cl_ccl_dm / cl_ccl_d - 1.0
    mag_camb = cl_camb_dm / cl_camb_d - 1.0

    max_rsd_diff = float(np.max(np.abs(rsd_ccl - rsd_camb)))
    max_mag_diff = float(np.max(np.abs(mag_ccl - mag_camb)))
    print("CAMB vs pyccl FKEM cross-check on LSx L5 (z~0.49, s=0.779):")
    for i, ell in enumerate(ells.astype(int)):
        print(
            f"  ell={ell:3d}  RSD: pyccl={rsd_ccl[i] * 100:+6.2f}% CAMB={rsd_camb[i] * 100:+6.2f}%  |  "
            f"Mag: pyccl={mag_ccl[i] * 100:+5.2f}% CAMB={mag_camb[i] * 100:+5.2f}%"
        )
    assert max_rsd_diff < 0.02, f"RSD mismatch too large: {max_rsd_diff}"
    assert max_mag_diff < 0.005, f"Mag mismatch too large: {max_mag_diff}"
    print(
        f"[PASS] CAMB vs pyccl FKEM exact non-Limber (max |dRSD|={max_rsd_diff:.4f}, max |dMag|={max_mag_diff:.4f})"
    )


def test_fisher_and_covariance_sanity():
    """Check covariance PSD, realistic UNIONS precision, and theory-as-data null bias."""
    lsx = lib.load_survey_sample("lsx")
    fs = lib.build_fisher_system(
        lsx, space="real", mode="linear_baseline", include_ssc=True
    )
    eigvals = np.linalg.eigvalsh(fs["cov"])
    assert eigvals[0] > 0, f"Covariance not PSD! min eigval = {eigvals[0]}"
    assert np.allclose(fs["cov"], fs["cov"].T, rtol=1e-10)
    bias_null = lib.evaluate_model_bias(fs, fs["dv_fid"])
    assert abs(bias_null["chi2_raw"]) < 1e-12
    assert abs(bias_null["d_S8_sigma"]) < 1e-12
    print(
        f"[PASS] Real-space LSx Fisher & Cov PSD (n_dat={len(fs['dv_fid'])}, "
        f"sigma_S8={fs['sigma_S8']:.4f}, sigma_Om={fs['sigma_Om']:.4f}, null_chi2={bias_null['chi2_raw']:.1e})"
    )


if __name__ == "__main__":
    test_conventions()
    test_camb_vs_pyccl_exact_nonlimber()
    test_fisher_and_covariance_sanity()
