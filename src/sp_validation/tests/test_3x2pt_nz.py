"""Unit tests for the joint 3x2pt SOM + clustering-redshift n(z) calibration package."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
THREEX2PT_DIR = REPO_ROOT / "papers" / "tomographic" / "3x2pt"
if str(THREEX2PT_DIR) not in sys.path:
    sys.path.insert(0, str(THREEX2PT_DIR))

import nz  # noqa: E402


def test_schema_accepts_per_band_dicts_and_npz(tmp_path):
    """Schema adapters accept nz_sim-style per-band dicts and .npz paths cleanly."""
    rng = np.random.default_rng(7)
    n = 40
    src_dict = dict(
        ra=rng.uniform(150, 160, n),
        dec=rng.uniform(30, 40, n),
        w=rng.uniform(0.5, 2.0, n),
        z_phot=rng.uniform(0.15, 1.15, n),
        mag_u=rng.uniform(21, 25, n),
        mag_g=rng.uniform(20, 24, n),
        mag_r=rng.uniform(19, 23, n),
        mag_i=rng.uniform(19, 23, n),
        mag_z=rng.uniform(18.5, 22.5, n),
        err_u=np.full(n, 0.05),
        err_g=np.full(n, 0.04),
        err_r=np.full(n, 0.03),
        err_i=np.full(n, 0.03),
        err_z=np.full(n, 0.04),
        mag_alpha=np.array([0.4, 0.6, 0.65, 0.7]),
    )
    src = nz.SourceCatalog.from_input(src_dict)
    assert src.mag.shape == (n, 5)
    assert src.mag_err.shape == (n, 5)
    np.testing.assert_allclose(src.mag_c, 2.0 * (src_dict["mag_alpha"] - 1.0))

    p = tmp_path / "src.npz"
    np.savez(p, **{k: v for k, v in src_dict.items() if k != "mag_alpha"})
    src2 = nz.SourceCatalog.from_input(p)
    np.testing.assert_allclose(src2.mag, src.mag)

    # LensCatalog with LSx native shell -> 5 bins L1..L5
    lns = nz.LensCatalog.from_input(
        dict(
            ra=rng.uniform(150, 160, 20),
            dec=rng.uniform(30, 40, 20),
            w=np.ones(20),
            z_est=np.linspace(0.06, 0.54, 20),
            shell=np.repeat(np.arange(10), 2),
            z16=np.linspace(0.04, 0.52, 20),
            z84=np.linspace(0.08, 0.56, 20),
        )
    )
    assert lns.bin.min() == 1 and lns.bin.max() == 5
    np.testing.assert_allclose(lns.sigma_z, 0.02, atol=1e-12)


def test_exact_delete_one_patch_jackknife_counts():
    """extract_jackknife_counts equals physically removing patch p for auto and cross."""
    import treecorr

    rng = np.random.default_rng(101)
    n1, n2 = 400, 350
    ra1, dec1, w1 = (
        rng.uniform(150, 155, n1),
        rng.uniform(20, 25, n1),
        rng.uniform(0.5, 1.5, n1),
    )
    ra2, dec2, w2 = (
        rng.uniform(150, 155, n2),
        rng.uniform(20, 25, n2),
        rng.uniform(0.5, 1.5, n2),
    )

    n_patch = 6
    centers = nz.build_patch_centers(ra1, dec1, n_patch, seed=3)
    c1 = treecorr.Catalog(
        ra=ra1, dec=dec1, w=w1, ra_units="deg", dec_units="deg", patch_centers=centers
    )
    c2 = treecorr.Catalog(
        ra=ra2, dec=dec2, w=w2, ra_units="deg", dec_units="deg", patch_centers=centers
    )
    p1, p2 = c1.patch, c2.patch

    kw = dict(
        min_sep=5.0,
        max_sep=60.0,
        nbins=5,
        sep_units="arcmin",
        bin_slop=0.0,
        var_method="jackknife",
        num_threads=1,
    )
    auto = treecorr.NNCorrelation(**kw)
    auto.process(c1)
    _, _, a_w_jk, a_t_jk = nz.extract_jackknife_counts(auto, n_patch, 5)

    cross = treecorr.NNCorrelation(**kw)
    cross.process(c1, c2)
    _, _, x_w_jk, x_t_jk = nz.extract_jackknife_counts(cross, n_patch, 5)

    for p in range(n_patch):
        m1 = p1 != p
        m2 = p2 != p
        c1_sub = treecorr.Catalog(
            ra=ra1[m1], dec=dec1[m1], w=w1[m1], ra_units="deg", dec_units="deg"
        )
        c2_sub = treecorr.Catalog(
            ra=ra2[m2], dec=dec2[m2], w=w2[m2], ra_units="deg", dec_units="deg"
        )
        kw_sub = {k: v for k, v in kw.items() if k != "var_method"}
        a_sub = treecorr.NNCorrelation(**kw_sub)
        a_sub.process(c1_sub)
        np.testing.assert_allclose(a_w_jk[p], a_sub.weight, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(a_t_jk[p], a_sub.tot, rtol=1e-8, atol=1e-9)

        x_sub = treecorr.NNCorrelation(**kw_sub)
        x_sub.process(c1_sub, c2_sub)
        np.testing.assert_allclose(x_w_jk[p], x_sub.weight, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(x_t_jk[p], x_sub.tot, rtol=1e-8, atol=1e-9)


def test_slice_average_matrix_exact():
    """Exact analytical slice average preserves constants and matches trapezoid integration."""
    from nz.clustering import slice_average_matrix

    z_grid = np.linspace(0.0, 2.0, 201)
    z_lo = np.array([0.1, 0.25, 0.52, 0.90])
    z_hi = np.array([0.2, 0.35, 0.67, 1.05])
    R = slice_average_matrix(z_grid, z_lo, z_hi)
    np.testing.assert_allclose(R @ np.ones_like(z_grid), np.ones(len(z_lo)), rtol=1e-12)

    # Check on a smooth Gaussian n(z)
    f = np.exp(-0.5 * ((z_grid - 0.6) / 0.15) ** 2)
    expected = []
    for lo, hi in zip(z_lo, z_hi):
        zz = np.linspace(lo, hi, 2001)
        expected.append(np.trapezoid(np.interp(zz, z_grid, f), zz) / (hi - lo))
    np.testing.assert_allclose(R @ f, expected, rtol=1e-7, atol=1e-8)


def test_magnification_operators_match_pyccl_limber():
    """Exact magnification operators agree with independent PyCCL angular Cl -> w(theta)."""
    import pyccl as ccl
    from nz.clustering import physical_to_angular_rad, radial_bin_weights

    cosmo = nz.make_cosmology(
        dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965)
    )
    z_grid = np.linspace(0.005, 2.5, 250)
    z_lo = np.array([0.20, 0.80])
    z_hi = np.array([0.25, 0.85])
    sub_r = np.geomspace(1.5, 5.0, 7)

    ops = nz.build_wz_operators(
        cosmo, z_lo, z_hi, z_grid, sub_r, scale_unit="Mpc/h", r_power=-1.0, n_k=1024
    )

    # Background Gaussian unknown sample centred at z = 1.0
    n_bg = np.exp(-0.5 * ((z_grid - 1.0) / 0.12) ** 2)
    n_bg /= np.trapezoid(n_bg, z_grid)

    # Foreground Gaussian unknown sample centred at z = 0.25 (lensing reference at z = 0.825!)
    n_fg = np.exp(-0.5 * ((z_grid - 0.25) / 0.05) ** 2)
    n_fg /= np.trapezoid(n_fg, z_grid)

    # Compare M_r_to_u[0] @ n_bg (ref at z=0.225 lensing bg at z=1.0) against PyCCL
    # Note: PyCCL mag_bias s has delta_mag = (5s - 2) kappa, so c = 1 -> s = 0.6
    n_ref0 = np.where((z_grid >= z_lo[0]) & (z_grid <= z_hi[0]), 1.0, 0.0)
    n_ref0 /= np.trapezoid(n_ref0, z_grid)
    tr_ref0_g = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z_grid, n_ref0), bias=(z_grid, np.ones_like(z_grid))
    )
    tr_bg_mag = ccl.NumberCountsTracer(
        cosmo,
        has_rsd=False,
        dndz=(z_grid, n_bg),
        bias=None,
        mag_bias=(z_grid, np.full_like(z_grid, 0.6)),
    )

    ell = np.unique(np.r_[np.arange(2, 200), np.geomspace(200, 15000, 300).astype(int)])
    cl_r_u = ccl.angular_cl(cosmo, tr_ref0_g, tr_bg_mag, ell)
    th_edges_deg = np.degrees(
        physical_to_angular_rad(cosmo, 0.225, sub_r, scale_unit="Mpc/h")
    )
    th_mid_deg = np.sqrt(th_edges_deg[:-1] * th_edges_deg[1:])
    w_ccl_ru = np.sum(
        radial_bin_weights(sub_r, -1.0)
        * ccl.correlation(cosmo, ell=ell, C_ell=cl_r_u, theta=th_mid_deg, type="NN")
    )
    w_ops_ru = float(ops.M_r_to_u[0] @ n_bg)
    assert w_ops_ru > 0
    np.testing.assert_allclose(w_ops_ru, w_ccl_ru, rtol=0.08)

    # Compare M_u_to_r[1] @ n_fg (fg at z=0.25 lensing ref at z=0.825) against PyCCL
    n_ref1 = np.where((z_grid >= z_lo[1]) & (z_grid <= z_hi[1]), 1.0, 0.0)
    n_ref1 /= np.trapezoid(n_ref1, z_grid)
    tr_ref1_mag = ccl.NumberCountsTracer(
        cosmo,
        has_rsd=False,
        dndz=(z_grid, n_ref1),
        bias=None,
        mag_bias=(z_grid, np.full_like(z_grid, 0.6)),
    )
    tr_fg_g = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z_grid, n_fg), bias=(z_grid, np.ones_like(z_grid))
    )
    cl_u_r = ccl.angular_cl(cosmo, tr_ref1_mag, tr_fg_g, ell)
    th1_deg = np.degrees(
        physical_to_angular_rad(cosmo, 0.825, sub_r, scale_unit="Mpc/h")
    )
    th1_mid_deg = np.sqrt(th1_deg[:-1] * th1_deg[1:])
    w_ccl_ur = np.sum(
        radial_bin_weights(sub_r, -1.0)
        * ccl.correlation(cosmo, ell=ell, C_ell=cl_u_r, theta=th1_mid_deg, type="NN")
    )
    w_ops_ur = float(ops.M_u_to_r[1] @ n_fg)
    assert w_ops_ur > 0
    np.testing.assert_allclose(w_ops_ur, w_ccl_ur, rtol=0.08)


def test_som_wz_combination_recovery_and_cloe_export(tmp_path):
    """End-to-end synthetic SOM + synthetic WZ + joint combination recovers truth and exports CLOE inputs."""
    rng = np.random.default_rng(2026)
    cosmo = nz.make_cosmology(
        dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965)
    )

    # 1. Synthetic colour-redshift relation for SOM (fast 8x8 SOM, 32 groups, 2 bins)
    def synth_phot(n, zp_shift=0.0):
        z = rng.uniform(0.15, 1.15, n)
        r = 21.0 + 1.8 * z + rng.normal(0, 0.25, n)
        ug = 0.7 + 0.8 * z + rng.normal(0, 0.08, n)
        gr = 0.4 + 1.2 * z + rng.normal(0, 0.06, n)
        ri = 0.2 + 0.9 * z + rng.normal(0, 0.06, n)
        iz = 0.1 + 0.6 * z + rng.normal(0, 0.07, n)
        g = r + gr
        u = g + ug
        i = r - ri
        zmag = i - iz
        mag = np.column_stack([u, g, r, i, zmag]) + zp_shift
        photoz = np.clip(z + rng.normal(0, 0.05, n), 0.05, 1.5)
        return z, photoz, mag

    cal_z, cal_pz, cal_mag = synth_phot(1200)
    src_z, src_pz, src_mag = synth_phot(4000)

    som_cfg = nz.SomConfig(
        n_bins=2,
        bpz_range=(0.10, 1.20),
        som_side=8,
        som_epochs=15,
        n_groups=32,
        n_draws=200,
        density_field=None,
        colour_sigma=None,
        colour_corr=None,
        z2_offset_sigma=0.0,
        nmad_factor_range=None,
    )
    z_grid = np.round(np.arange(0.005, 2.005, 0.01), 6)
    som_z_grid = np.round(np.arange(0.0, 2.02, 0.02), 6)

    src_cat = nz.SourceCatalog(
        ra=rng.uniform(150, 170, len(src_z)),
        dec=rng.uniform(20, 40, len(src_z)),
        w=np.ones(len(src_z)),
        photoz=src_pz,
        mag=src_mag,
        mag_err=np.full_like(src_mag, 0.03),
        mag_c=np.array([-1.0, -0.7]),
    )
    cal_cat = nz.SpecCalibratorCatalog(mag=cal_mag, z=cal_z, photoz=cal_pz)
    som = nz.run_source_som(
        src_cat, cal_cat, som_cfg, z_grid=z_grid, som_z_grid=som_z_grid, cosmo=cosmo
    )
    assert som.nz.shape == (2, len(z_grid))
    assert som.realisations.shape == (200, 2, len(z_grid))
    # Verify SOM recovers true mean redshifts of binned sources accurately!
    for k in range(2):
        true_mean = src_z[som.tom_bin == k + 1].mean()
        assert abs(som.mean_z[k] - true_mean) < 0.03

    # 2. Synthetic lens photo-z prior (2 bins)
    l_z = rng.uniform(0.10, 0.40, 2000)
    l_cat = nz.LensCatalog.from_input(
        dict(
            ra=rng.uniform(150, 170, len(l_z)),
            dec=rng.uniform(20, 40, len(l_z)),
            w=np.ones(len(l_z)),
            z_phot=l_z,
            bin_edges=np.array([0.10, 0.25, 0.40]),
            sigma_z=np.full(len(l_z), 0.025),
            mag_c=np.array([-0.5, 0.2]),
        )
    )
    lens_prior = nz.build_lens_photoz_prior(l_cat, z_grid, n_draw=400, seed=5)
    assert lens_prior["photoz_nz"].shape == (2, len(z_grid))

    # 3. Synthetic clustering measurement with KNOWN shift + bias + magnification
    z_edges = np.round(np.arange(0.05, 1.351, 0.05), 4)
    z_lo, z_hi = z_edges[:-1], z_edges[1:]
    z_mid = 0.5 * (z_lo + z_hi)
    dz = z_hi - z_lo
    sub_r = np.geomspace(1.5, 5.0, 7)
    ops = nz.build_wz_operators(cosmo, z_lo, z_hi, z_grid, sub_r, n_k=512)
    b_r = np.full(len(z_mid), 1.5)
    ref_c = np.full(len(z_mid), 1.0)
    w_rr = b_r**2 * ops.w_mm / dz

    # True n(z) shifted by +0.02 for g0, -0.015 for g1, and identical to SOM for l0, l1
    true_nzs = [
        np.interp(z_grid - 0.02, z_grid, lens_prior["photoz_nz"][0], left=0, right=0),
        np.interp(z_grid + 0.015, z_grid, lens_prior["photoz_nz"][1], left=0, right=0),
        som.nz[0],
        som.nz[1],
    ]
    true_nzs = [n / np.trapezoid(n, z_grid) for n in true_nzs]
    true_b0 = [1.2, 1.4, 1.0, 1.3]
    true_alpha = [0.0, 0.0, 1.0, 1.0]
    true_c = [-0.5, 0.2, -1.0, -0.7]

    nb_true = np.stack(
        [
            nz.forward_predict_nb(
                n_k,
                ops,
                b_r,
                ref_c,
                b0=b0_k,
                alpha=a_k,
                mag_c_u=c_k,
                use_magnification=True,
            )
            for n_k, b0_k, a_k, c_k in zip(true_nzs, true_b0, true_alpha, true_c)
        ]
    )
    # Build well-conditioned synthetic delete-one-patch jackknife rows (60 patches)
    n_patch = 60
    noise = rng.normal(0.0, 0.05, size=(n_patch, 4, len(z_mid)))
    noise -= noise.mean(axis=0, keepdims=True)
    # Scale so jackknife std is 0.05 per slice: std(rows) * sqrt(n_patch - 1) = 0.05
    nb_jk = nb_true[None, :, :] + noise / np.sqrt(n_patch - 1)
    w_rr_jk = np.broadcast_to(w_rr, (n_patch, len(z_mid))).copy()
    wz_meas = nz.JointClusteringMeasurement(
        annulus=(1.5, 5.0),
        scale_unit="Mpc/h",
        r_power=-1.0,
        samples=["g0", "g1", "l0", "l1"],
        z_lo=z_lo,
        z_hi=z_hi,
        z_mid=z_mid,
        dz=dz,
        tracer=["SYN"] * len(z_mid),
        ref_mag_c=ref_c,
        w_mm=ops.w_mm,
        w_rr=w_rr,
        w_rr_jk=w_rr_jk,
        b_r=b_r,
        b_r_err=np.full_like(b_r, 0.05),
        w_ur=nb_true * np.sqrt(w_rr * dz * ops.w_mm)[None, :],
        w_ur_jk=nb_jk * np.sqrt(w_rr * dz * ops.w_mm)[None, None, :],
        nb=nb_true,
        nb_jk=nb_jk,
        nb_err=np.full_like(nb_true, 0.05),
        joint_cov=nz.jackknife_covariance(nb_jk.reshape(n_patch, -1)),
        operators=ops,
    )

    comb_cfg = nz.CombineConfig(
        lens_prior_draws=400,
        n_joint_draws=500,
        source_mag_c_sigma=0.0,
        lens_mag_c_sigma=0.0,
        ref_mag_c_sigma=0.0,
        seed=11,
    )
    comb = nz.run_joint_combination(
        som,
        lens_prior,
        wz_meas,
        comb_cfg,
        source_mag_c=src_cat.mag_c,
        lens_mag_c=l_cat.mag_c,
        lens_bin_edges=l_cat.bin_edges,
        use_magnification=True,
    )
    # Check exact recovery of the injected +0.02 and -0.015 lens shifts, unit stretch, and high AIS ESS!
    assert abs(comb.lens_bins[0]["delta_z_from_prior"] - 0.02) < 0.005
    assert abs(comb.lens_bins[1]["delta_z_from_prior"] - (-0.015)) < 0.005
    assert abs(comb.lens_bins[0]["wz_only"]["stretch"] - 1.0) < 0.15
    assert abs(comb.lens_bins[1]["wz_only"]["stretch"] - 1.0) < 0.15
    assert comb.lens_bins[0]["ess"] > 100
    assert comb.lens_bins[1]["ess"] > 100
    assert comb.joint_realisations.shape == (500, 4, len(z_grid))
    assert comb.all_fields == ["g0", "g1", "l0", "l1"]

    # Check empirical correlation of joint realisations tracks target correlation
    emp_means, _ = nz.nz_moments(z_grid, comb.joint_realisations)
    np.testing.assert_allclose(emp_means.mean(axis=0), comb.joint_mean_z, atol=0.01)

    # Check CLOE export format & round-trip
    paths = nz.export_cloe_inputs(comb, tmp_path / "cloe_out")
    src_tbl = np.loadtxt(paths["nz_sources"])
    lns_tbl = np.loadtxt(paths["nz_lenses"])
    assert src_tbl.shape == (len(z_grid), 3)
    assert lns_tbl.shape == (len(z_grid), 3)
    # Source columns integrate to retained weight fractions summing to 1
    np.testing.assert_allclose(
        np.trapezoid(src_tbl[:, 1:].sum(axis=1), src_tbl[:, 0]), 1.0, atol=1e-4
    )
    # Each lens column integrates to 1
    for j in range(1, 3):
        np.testing.assert_allclose(
            np.trapezoid(lns_tbl[:, j], lns_tbl[:, 0]), 1.0, atol=1e-4
        )
    priors = json.loads(paths["priors"].read_text())
    assert set(priors["lenses"]) == {"g0", "g1"}
    assert set(priors["sources"]) == {"l0", "l1"}

    # Diagnostics smoke checks
    tbl = nz.som_wz_agreement_table(comb)
    assert len(tbl) == 4
    sens = nz.systematic_prior_sensitivity(
        wz_meas,
        som,
        lens_prior,
        comb_cfg,
        source_mag_c=src_cat.mag_c,
        lens_mag_c=l_cat.mag_c,
        lens_bin_edges=l_cat.bin_edges,
    )
    assert "no_magnification" in sens and "alpha_fixed_0" in sens


def test_correlate_tracer_dp_and_ls_with_shared_randoms():
    """correlate_tracer runs cleanly with shared lens randoms (LS) and source DP on shared patches."""
    rng = np.random.default_rng(77)
    cosmo = nz.make_cosmology(
        dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965)
    )
    n_ref, n_ran, n_u = 300, 1200, 400
    ref = nz.ReferenceTracer(
        name="TEST",
        ra=rng.uniform(150, 160, n_ref),
        dec=rng.uniform(20, 30, n_ref),
        z=rng.uniform(0.20, 0.40, n_ref),
        w=np.ones(n_ref),
        ran_ra=rng.uniform(150, 160, n_ran),
        ran_dec=rng.uniform(20, 30, n_ran),
        ran_z=rng.uniform(0.20, 0.40, n_ran),
        ran_w=np.ones(n_ran),
        z_edges=np.array([0.20, 0.30, 0.40]),
        mag_c=1.0,
    )
    shared_rand = dict(
        ra=rng.uniform(150, 160, 800), dec=rng.uniform(20, 30, 800), w=np.ones(800)
    )
    unknowns = dict(
        g0=dict(
            ra=rng.uniform(150, 160, n_u),
            dec=rng.uniform(20, 30, n_u),
            w=np.ones(n_u),
            randoms=shared_rand,
            randoms_group="l",
        ),
        g1=dict(
            ra=rng.uniform(150, 160, n_u),
            dec=rng.uniform(20, 30, n_u),
            w=np.ones(n_u),
            randoms=shared_rand,
            randoms_group="l",
        ),
        l0=dict(
            ra=rng.uniform(150, 160, n_u), dec=rng.uniform(20, 30, n_u), w=np.ones(n_u)
        ),
    )
    centers = nz.build_patch_centers(ref.ran_ra, ref.ran_dec, 8, seed=1)
    cfg = nz.ClusteringConfig(n_patches=8, n_rad_bins=6, bin_slop=0.1, threads=1)
    raw = nz.correlate_tracer(ref, unknowns, centers, cfg, cosmo=cosmo)
    assert raw.xi.shape == (2, 4, 6)
    assert raw.xi_jk.shape == (8, 2, 4, 6)
    assert raw.estimators == {"auto": "LS", "g0": "LS", "g1": "LS", "l0": "DP"}
    assert np.all(np.isfinite(raw.xi))


def test_run_joint_nz_calibration_end_to_end_and_roundtrip(tmp_path):
    """Top-level run_joint_nz_calibration runs cleanly from dicts, saves raw pairs, and exports CLOE outputs."""
    rng = np.random.default_rng(314)
    n_ref, n_ran, n_src, n_cal, n_lens = 600, 2400, 800, 300, 500

    def _phot(n):
        z = rng.uniform(0.15, 0.95, n)
        r = 21.0 + 1.5 * z + rng.normal(0, 0.2, n)
        g = r + 0.4 + 1.1 * z + rng.normal(0, 0.06, n)
        u = g + 0.6 + 0.7 * z + rng.normal(0, 0.08, n)
        i = r - (0.2 + 0.8 * z + rng.normal(0, 0.06, n))
        zm = i - (0.1 + 0.5 * z + rng.normal(0, 0.06, n))
        pz = np.clip(z + rng.normal(0, 0.04, n), 0.05, 1.3)
        return z, pz, dict(mag_u=u, mag_g=g, mag_r=r, mag_i=i, mag_z=zm)

    # Plant modest angular clustering around 25 cluster centres so w_rr > 0
    c_ra = rng.uniform(151, 159, 25)
    c_dec = rng.uniform(21, 29, 25)
    c_z = rng.uniform(0.20, 0.80, 25)

    def _clustered(n, z_lo, z_hi):
        idx = rng.integers(0, len(c_ra), n)
        ra = c_ra[idx] + rng.normal(0, 0.25, n)
        dec = c_dec[idx] + rng.normal(0, 0.25, n)
        z = np.clip(c_z[idx] + rng.normal(0, 0.08, n), z_lo, z_hi)
        return ra, dec, z

    r_ra, r_dec, r_z = _clustered(n_ref, 0.15, 0.85)
    ref = dict(
        name="SIM",
        ra=r_ra,
        dec=r_dec,
        z=r_z,
        w=np.ones(n_ref),
        ran_ra=rng.uniform(150, 160, n_ran),
        ran_dec=rng.uniform(20, 30, n_ran),
        ran_z=rng.uniform(0.15, 0.85, n_ran),
        ran_w=np.ones(n_ran),
        z_edges=np.array([0.15, 0.30, 0.45, 0.60, 0.75, 0.90]),
        mag_c=0.5,
    )

    _, s_pz, s_mags = _phot(n_src)
    s_ra, s_dec, _ = _clustered(n_src, 0.15, 0.95)
    sources = dict(ra=s_ra, dec=s_dec, w=np.ones(n_src), z_phot=s_pz, **s_mags)

    cal_z, cal_pz, cal_mags = _phot(n_cal)
    calibrators = dict(z_true=cal_z, z_phot=cal_pz, **cal_mags)

    l_ra, l_dec, l_z = _clustered(n_lens, 0.15, 0.55)
    lenses = dict(
        ra=l_ra,
        dec=l_dec,
        w=np.ones(n_lens),
        z_phot=l_z,
        bin_edges=np.array([0.15, 0.35, 0.55]),
        sigma_z=np.full(n_lens, 0.03),
        randoms=dict(
            ra=rng.uniform(150, 160, 1000),
            dec=rng.uniform(20, 30, 1000),
            w=np.ones(1000),
        ),
    )

    cfg = nz.JointNzConfig(
        z_grid_spec=(0.01, 1.50, 0.02),
        som_z_grid_spec=(0.0, 1.50, 0.05),
        cosmology=dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965),
        som=nz.SomConfig(
            n_bins=2,
            bpz_range=(0.15, 0.95),
            som_side=6,
            som_epochs=10,
            n_groups=18,
            n_draws=50,
            density_field=None,
            colour_sigma=None,
            colour_corr=None,
            z2_offset_sigma=0.0,
            nmad_factor_range=None,
        ),
        clustering=nz.ClusteringConfig(
            r_min=0.5,
            r_max=15.0,
            n_rad_bins=6,
            annulus=(1.0, 10.0),
            bin_slop=0.1,
            n_patches=12,
            threads=1,
        ),
        combine=nz.CombineConfig(
            lens_prior_draws=80,
            n_joint_draws=60,
            source_mag_c_sigma=0.0,
            lens_mag_c_sigma=0.0,
            ref_mag_c_sigma=0.0,
            lens_window_pad=0.35,
            source_core_windows=[(0.15, 0.90), (0.15, 0.90)],
        ),
    )

    res = nz.run_joint_nz_calibration(
        sources, calibrators, lenses, [ref], cfg, outdir=tmp_path / "run_out"
    )
    assert res.combination.all_fields == ["g0", "g1", "l0", "l1"]
    assert (tmp_path / "run_out" / "nz_sources.txt").exists()
    assert (tmp_path / "run_out" / "nz_lenses.txt").exists()
    assert (tmp_path / "run_out" / "realisations_joint.npz").exists()
    assert (tmp_path / "run_out" / "priors.json").exists()
    assert (tmp_path / "run_out" / "summary.json").exists()

    # Round-trip raw pairs save/load
    reloaded = nz.RawTracerPairs.load(tmp_path / "run_out" / "raw_pairs_SIM.npz")
    np.testing.assert_allclose(reloaded.xi, res.raw_tracers[0].xi)
    np.testing.assert_allclose(reloaded.xi_jk, res.raw_tracers[0].xi_jk)


def test_jackknife_precision_handles_inactive_patches():
    """Inactive patches (equal to full vector or repeated identically) are excluded from Hartlap n_eff."""
    rng = np.random.default_rng(55)
    for trial in range(20):
        full_vec = rng.normal(1.0, 0.5, size=8)
        active_rows = full_vec[None, :] + rng.normal(0.0, 0.1, size=(80, 8))
        # Empty patches yield delete-one rows equal to the full-sample vector
        padded_20 = np.vstack([active_rows, np.tile(full_vec, (20, 1))])
        padded_1 = np.vstack([active_rows, full_vec[None, :]])
        p_active = nz.jackknife_precision(active_rows, full=full_vec)
        np.testing.assert_allclose(
            nz.jackknife_precision(padded_20, full=full_vec), p_active, rtol=1e-12
        )
        np.testing.assert_allclose(
            nz.jackknife_precision(padded_20), p_active, rtol=1e-12
        )
        np.testing.assert_allclose(
            nz.jackknife_precision(padded_1, full=full_vec), p_active, rtol=1e-12
        )


def test_independent_magnification_gh_product_grid_and_deconvolved_fusion():
    """9-node (c_u, c_r) GH quadrature runs cleanly and gaussian_fusion deconvolves wz_only's shift prior."""
    cosmo = nz.make_cosmology(
        dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965)
    )
    z_grid = np.round(np.arange(0.01, 1.50, 0.01), 4)
    z_edges = np.round(np.arange(0.20, 0.901, 0.05), 4)
    ops = nz.build_wz_operators(
        cosmo, z_edges[:-1], z_edges[1:], z_grid, np.geomspace(1.5, 5.0, 7), n_k=256
    )
    fid = np.exp(-0.5 * ((z_grid - 0.55) / 0.08) ** 2)
    fid /= np.trapezoid(fid, z_grid)
    b_r = np.full(len(ops.z_mid), 1.8)
    ref_c = np.full(len(ops.z_mid), 2.0)
    nb = nz.forward_predict_nb(
        fid, ops, b_r, ref_c, b0=1.2, alpha=0.5, mag_c_u=-0.8, use_magnification=True
    )
    rng = np.random.default_rng(7)
    n_p = 40
    noise = rng.normal(0.0, 0.15, size=(n_p, len(ops.z_mid)))
    noise -= noise.mean(axis=0, keepdims=True)
    nb_jk = nb[None, :] + noise / np.sqrt(n_p - 1)
    prec = nz.jackknife_precision(nb_jk, full=nb)
    draws, _, _ = nz.shift_stretch_draws(
        z_grid, fid, shift_sigma=0.03, ln_stretch_sigma=0.1, n_draw=120, rng=rng
    )
    res_ind = nz.wz_log_likelihood_batch(
        draws,
        nb,
        prec,
        ops,
        b_r,
        ref_c,
        mag_c_u=-0.8,
        mag_c_u_sigma=0.5,
        ref_mag_c_sigma=0.5,
        use_magnification=True,
    )
    assert np.isfinite(res_ind["ess"]) and res_ind["ess"] > 1.0
    # Verify deconvolved pure likelihood std exceeds wz_only posterior std when shift prior is finite
    w_rr = b_r**2 * ops.w_mm / ops.dz
    wz_m = nz.JointClusteringMeasurement(
        annulus=(1.5, 5.0),
        scale_unit="Mpc/h",
        r_power=-1.0,
        samples=["l0"],
        z_lo=ops.z_lo,
        z_hi=ops.z_hi,
        z_mid=ops.z_mid,
        dz=ops.dz,
        tracer=["T"] * len(ops.z_mid),
        ref_mag_c=ref_c,
        w_mm=ops.w_mm,
        w_rr=w_rr,
        w_rr_jk=np.broadcast_to(w_rr, (n_p, len(ops.z_mid))).copy(),
        b_r=b_r,
        b_r_err=np.full_like(b_r, 0.05),
        w_ur=(nb * np.sqrt(w_rr * ops.dz * ops.w_mm))[None, :],
        w_ur_jk=(nb_jk * np.sqrt(w_rr * ops.dz * ops.w_mm)[None, :])[:, None, :],
        nb=nb[None, :],
        nb_jk=nb_jk[:, None, :],
        nb_err=np.full((1, len(ops.z_mid)), 0.15),
        joint_cov=nz.jackknife_covariance(nb_jk),
        operators=ops,
    )
    out = nz.combine_single_bin(
        z_grid,
        draws,
        wz_m,
        "l0",
        fiducial_nz=fid,
        window=(0.20, 0.90),
        mag_c_u=-0.8,
        mag_c_u_sigma=0.5,
        ref_mag_c_sigma=0.5,
        wz_only_shift_sigma=0.05,
        wz_only_draws=600,
    )
    assert out["wz_only"]["lik_mean_z_std"] > out["wz_only"]["mean_z_std"]


def test_per_tracer_annuli_override():
    """assemble_joint_measurement applies tracer_annuli overrides cleanly per tracer."""
    cosmo = nz.make_cosmology(
        dict(h=0.6736, Omega_c=0.264, Omega_b=0.049, sigma8=0.811, n_s=0.965)
    )
    z_grid = np.round(np.arange(0.01, 1.50, 0.02), 4)
    r_edges = np.geomspace(0.45, 50.0 / 3.0, 19)
    rng = np.random.default_rng(19)

    def _make_raw(name, z_edges):
        n_s = len(z_edges) - 1
        xi = np.full((n_s, 2, len(r_edges) - 1), 0.05)
        xi_jk = xi[None, ...] + rng.normal(
            0.0, 1e-3, size=(12, n_s, 2, len(r_edges) - 1)
        )
        return nz.RawTracerPairs(
            tracer=name,
            z_edges=z_edges,
            r_edges=r_edges,
            scale_unit="Mpc/h",
            samples=["auto", "l0"],
            estimators=["LS", "DP"],
            xi=xi,
            xi_jk=xi_jk,
            n_ref_dat=np.full(n_s, 1000, dtype=np.int64),
            n_ref_ran=np.full(n_s, 5000, dtype=np.int64),
            nominal_range=(float(z_edges[0]), float(z_edges[-1])),
            mag_c=np.full(n_s, 0.5),
        )

    rt_a = _make_raw("LRG", np.array([0.4, 0.6, 0.8]))
    rt_b = _make_raw("ELG_LOPnotqso", np.array([0.8, 1.0, 1.2]))

    wz_mix = nz.assemble_joint_measurement(
        [rt_a, rt_b],
        z_grid,
        annulus=(1.5, 5.0),
        tracer_annuli={"ELG_LOPnotqso": (2.5, 10.0)},
        cosmo=cosmo,
    )
    wz_b_only = nz.assemble_joint_measurement(
        [rt_b], z_grid, annulus=(2.5, 10.0), cosmo=cosmo
    )
    np.testing.assert_allclose(wz_mix.w_mm[2:], wz_b_only.w_mm, rtol=1e-10)
    np.testing.assert_allclose(wz_mix.nb[0, 2:], wz_b_only.nb[0], rtol=1e-10)


def _shifted_bins_fit(alpha_true, shared, error=0.05):
    """Mean-z error and width per bin, from clustering whose bias is (1+z)^alpha_true.

    Each bin's prior draws are its true n(z) shifted by N(0, 0.05).
    """
    z = np.arange(0.005, 2.5, 0.01)
    edges = np.arange(0.1, 1.7001, 0.05)
    lo, hi = edges[:-1], edges[1:]
    zero = np.zeros((len(lo), len(z)))
    ops = nz.WzOperators(
        z_grid=z,
        z_lo=lo,
        z_hi=hi,
        z_mid=0.5 * (lo + hi),
        dz=hi - lo,
        w_mm=np.ones(len(lo)),
        R_mat=nz.slice_average_matrix(z, lo, hi),
        M_r_to_u=zero,
        M_u_to_r=zero,
        M_kk=zero,
    )
    alphas = np.round(np.arange(-3.0, 6.001, 0.2), 3)
    shifts = np.random.default_rng(3).normal(0.0, 0.05, 1500)
    bins = []
    for centre, width in [(0.35, 0.10), (0.5, 0.11), (0.7, 0.13), (0.95, 0.18)]:
        gauss = np.exp(-0.5 * ((z - centre - shifts[:, None]) / width) ** 2)
        truth = np.exp(-0.5 * ((z - centre) / width) ** 2)
        truth /= np.trapezoid(truth, z)
        y = ops.R_mat @ (truth * (1.0 + z) ** alpha_true)
        bins.append((gauss / np.trapezoid(gauss, z, axis=1)[:, None], y))

    def fit(k, **kw):
        ones = np.ones(len(lo))
        return nz.wz_log_likelihood_batch(
            *bins[k],
            np.eye(len(lo)) / error**2,
            ops,
            ones,
            0.0 * ones,
            alphas=alphas,
            use_magnification=False,
            **kw,
        )

    fits = [fit(k, alpha_prior=(0.0, 1.0)) for k in range(4)]
    if shared:
        priors = nz.shared_bias_priors(
            fits, alphas, amplitude_scatter=0.1, slope_scatter=0.5
        )
        fits = [fit(k, bias_prior=p) for k, p in enumerate(priors)]
    offset = np.array([f["weights"] @ shifts for f in fits])
    width = np.array(
        [np.sqrt(f["weights"] @ shifts**2 - o**2) for f, o in zip(fits, offset)]
    )
    return offset, width, np.array([f["alpha_mean"] for f in fits])


def test_shared_bias_recovers_mean_z_under_bias_evolution():
    """Steep b(z) shifts every bin when each fits its own slope, and none when shared."""
    alone, _, _ = _shifted_bins_fit(2.8, shared=False)
    shared, width, slope = _shifted_bins_fit(2.8, shared=True)
    assert np.all(alone > 0.005)
    assert np.all(np.abs(shared) < 0.5 * alone)
    assert np.all(np.abs(shared) < 0.7 * width)
    np.testing.assert_allclose(slope, 2.8, atol=0.6)


def test_shared_bias_leaves_a_constant_bias_alone():
    offset, width, _ = _shifted_bins_fit(0.0, shared=True)
    assert np.all(np.abs(offset) < 0.5 * width)


def _posterior_fit(error, outlier_fraction, seed, outliers=None):
    """Mean-z offset, quoted error and fit of a bin whose core has 25% structure."""
    from nz.posterior import fit_nz, populations

    rng = np.random.default_rng(seed)
    z = np.arange(0.005, 2.5, 0.01)
    edges = np.arange(0.05, 1.9001, 0.05)
    lo, hi = edges[:-1], edges[1:]
    zero = np.zeros((len(lo), len(z)))
    ops = nz.WzOperators(
        z_grid=z,
        z_lo=lo,
        z_hi=hi,
        z_mid=0.5 * (lo + hi),
        dz=hi - lo,
        w_mm=np.ones(len(lo)),
        R_mat=nz.slice_average_matrix(z, lo, hi),
        M_r_to_u=zero,
        M_u_to_r=zero,
        M_kk=zero,
    )
    core = np.exp(-0.5 * ((z - 0.5) / 0.12) ** 2)
    structure = np.repeat(rng.normal(size=(2001, 50)), 5, axis=1)[:, : len(z)]
    draws = np.maximum(core * (1 + 0.25 * structure), 0)
    draws /= np.trapezoid(draws, z, axis=1)[:, None]
    far = np.where((z > 0.95) & (z < 1.8), 1.0, 0.0)
    truth = (1 - outlier_fraction) * draws[0]
    truth += outlier_fraction * far / np.trapezoid(far, z)
    prior, mean = draws[1:], draws[1:].mean(axis=0)
    ones = np.ones(len(lo))
    alphas = np.arange(-1.0, 1.01, 0.25)
    pops = None if outliers is None else populations(z, mean, outliers, lo, hi)
    fit = fit_nz(
        z,
        mean[None],
        np.zeros(1),
        prior - mean,
        1.3 * ops.R_mat @ truth + error * rng.normal(size=len(lo)),
        error**2 * np.eye(len(lo)),
        ops,
        ones,
        0 * ones,
        alphas=alphas,
        log_alpha=-0.5 * (alphas / 0.1) ** 2,
        b0_prior=None,
        z_pivot=0.5,
        use_magnification=False,
        pops=pops,
        outliers=outliers,
        n_draw=2000,
        n_posterior=1000,
        seed=seed,
    )
    mean_z = fit["draws"] @ z / fit["draws"].sum(axis=1)
    return mean_z.mean() - truth @ z / truth.sum(), mean_z.std(), fit


def test_core_posterior_is_calibrated_when_clustering_is_precise():
    """No prior realisation resembles the data here, yet the error matches the scatter."""
    fits = [_posterior_fit(0.05, 0.0, s)[:2] for s in range(25)]
    offset, error = np.array(fits).T
    assert 0.7 < np.sqrt(np.mean((offset / error) ** 2)) < 1.4
    assert np.all(error > 5e-4)


def test_outliers_are_found_when_present_and_only_then():
    prior = nz.OutlierPrior()
    offset, _, _ = _posterior_fit(0.05, 0.08, 1)
    assert offset < -0.04  # the core alone cannot place them
    offset, error, fit = _posterior_fit(0.05, 0.08, 1, prior)
    assert abs(offset) < 0.03 and abs(offset) < 2.5 * error
    assert max(fit["outliers"]["snr"]) > 4
    offset, _, fit = _posterior_fit(0.05, 0.0, 1, prior)
    assert abs(offset) < 0.01
    assert fit["outliers"]["total"] < 0.015


def test_modes_file_correlates_shear_bias_with_amplitudes(tmp_path):
    """Draws along one direction the data see and one they do not: one mode, and the m
    that follows it shares its prior."""
    from nz.modes import compress, save_modes

    rng = np.random.default_rng(4)
    z = np.linspace(0, 2, 21)
    seen, unseen = rng.normal(size=(2, 2, 21))
    u = rng.normal(size=(5000, 2))
    draws = 5 + np.tensordot(u, np.stack([seen, unseen]), axes=1)
    probe = seen - unseen * (seen * unseen).sum() / (unseen**2).sum()
    modes = compress(z, draws, np.outer(probe, probe), z)
    assert modes.n_modes == 1
    path = save_modes(
        tmp_path / "modes.npz",
        ["l0", "l1"],
        modes,
        m_mean=[0.0, 0.0],
        m_cov=0.005**2 * np.eye(2),
        amplitudes=modes.encode(draws),
        m_draws=np.c_[0.01 * u[:, 0], 0 * u[:, 0]],
    )
    with np.load(path) as f:
        assert list(f["param_names"]) == ["u_0", "m_0", "m_1"]
        np.testing.assert_allclose(abs(f["prior_cov"][0, 1]), 0.01, rtol=0.05)
        np.testing.assert_allclose(f["prior_cov"][1, 1], 1.25e-4, rtol=0.05)
        np.testing.assert_allclose(f["prior_cov"][2, 2], 0.005**2)


def test_davis_peebles_jackknife_matches_the_scatter():
    """Unclustered points: the jackknife error equals the scatter between draws."""
    import treecorr

    from nz.clustering import (
        build_patch_centers,
        combine_counts_to_xi,
        extract_jackknife_counts,
        jackknife_covariance,
    )

    rng = np.random.default_rng(5)

    def points(n):
        sin_dec = rng.uniform(0.5, 0.95, n)
        return rng.uniform(120, 240, n), np.degrees(np.arcsin(sin_dec))

    centers = build_patch_centers(*points(20_000), 40)

    def catalogue(n):
        ra, dec = points(n)
        return treecorr.Catalog(
            ra=ra, dec=dec, ra_units="deg", dec_units="deg", patch_centers=centers
        )

    xi, var = [], []
    for _ in range(60):
        unknown, ref, randoms = catalogue(20_000), catalogue(1000), catalogue(5000)
        counts = []
        for other in (ref, randoms):
            corr = treecorr.NNCorrelation(
                min_sep=1, max_sep=4, nbins=1, sep_units="deg", num_threads=1
            )
            corr.process(unknown, other)
            counts.append(extract_jackknife_counts(corr, 40, 1, reference_only=True))
        (ud, ud_t, ud_jk, ud_tjk), (ur, ur_t, ur_jk, ur_tjk) = counts
        none = (None,) * 4
        xi.append(combine_counts_to_xi(ud, ud_t, *none, ur, ur_t, "DP")[0])
        rows = combine_counts_to_xi(ud_jk, ud_tjk, *none, ur_jk, ur_tjk, "DP")
        var.append(jackknife_covariance(rows)[0, 0])
    ratio = np.sqrt(np.mean(var)) / np.std(xi, ddof=1)
    assert 0.75 < ratio < 1.3


def test_high_z_tail_has_the_measured_shares():
    """Each source bin gets its measured share above z 1.5; its core keeps its shape."""
    from nz.tail import TAIL_FILE, with_high_z_tail

    t = json.loads(TAIL_FILE.read_text())
    z = np.arange(0.005, 4.0, 0.01)
    n = np.exp(-0.5 * ((z - np.array([0.3, 0.5, 0.6, 0.9])[:, None]) / 0.2) ** 2)
    out = with_high_z_tail(z, np.repeat(n[None], 4000, axis=0))
    np.testing.assert_allclose(np.trapezoid(out, z), 1, rtol=1e-10)
    above = np.trapezoid(out * (z >= 1.5), z)
    np.testing.assert_allclose(above.mean(0), t["share"], rtol=0.03)
    np.testing.assert_allclose(above.std(0), t["share_error"], rtol=0.1)
    core = z < 1.5
    np.testing.assert_allclose(
        out[0][:, core] / out[0][:, core].max(1)[:, None],
        n[:, core] / n[:, core].max(1)[:, None],
    )


def test_second_field_recovers_known_answers(tmp_path):
    """Conditioning on a field drawn from a truth is unbiased, with the errors it claims."""
    from nz.second_field import shares, with_second_field

    rng = np.random.default_rng(3)
    z = np.arange(0.005, 2.0, 0.01)
    means = np.array([0.4, 0.9]) + 0.03 * rng.standard_normal((2000, 2))
    draws = np.exp(-0.5 * ((z - means[..., None]) / 0.15) ** 2)
    draws /= np.trapezoid(draws, z)[..., None]
    edges = np.arange(0, 1.51, 0.1)
    noise = np.zeros((30, 30))
    for k, p in enumerate(shares(z, draws.mean(0), edges)):
        noise[k * 15 :, k * 15 :][:15, :15] = (np.diag(p) - np.outer(p, p)) / 100
    pulls, spread = [], []
    for i in range(60):
        seen = shares(z, draws[i], edges).ravel()
        seen = (seen + rng.multivariate_normal(np.zeros(30), noise)).reshape(2, 15)
        path = tmp_path / "field.json"
        path.write_text(
            json.dumps(
                dict(
                    z_edges=edges.tolist(),
                    shares=seen.tolist(),
                    covariance=noise.tolist(),
                )
            )
        )
        m = np.trapezoid(with_second_field(z, draws, path) * z, z)
        pulls.append((m.mean(0) - means[i]) / m.std(0))
        spread.append(m.std(0))
    assert np.abs(np.mean(pulls)) < 0.25
    assert 0.8 < np.std(pulls) < 1.2
    # 100 galaxies of width 0.15 measure a mean to 0.015, beside the prior's 0.03
    np.testing.assert_allclose(np.mean(spread, 0), 0.0134, rtol=0.1)


def test_lens_error_adds_the_scatter_it_names():
    """Identical lens draws come back with the added scatter in mean and width."""
    from nz.lens_error import widen_lenses

    z = np.arange(0.005, 1.0, 0.005)
    n = np.exp(-0.5 * ((z - np.array([0.3, 0.5])[:, None]) / 0.04) ** 2)
    out = widen_lenses(z, np.repeat(n[None], 3000, axis=0), mean=0.003, width=0.04)
    m = np.trapezoid(out * z, z)
    s = np.sqrt(np.trapezoid(out * (z - m[..., None]) ** 2, z))
    np.testing.assert_allclose(m.std(0), 0.003, rtol=0.1)
    np.testing.assert_allclose(s.std(0) / s.mean(0), 0.04, rtol=0.1)
    np.testing.assert_allclose(m.mean(0), [0.3, 0.5], atol=3e-4)


def test_bias_bend_gives_the_scatter_of_its_covariance():
    """A bend that is small moves a bin's mean by the integral of its covariance."""
    from nz.source_bias import bend_source_bias

    z = np.arange(0.005, 2.0, 0.01)
    n = np.exp(-0.5 * ((z - 0.93) / 0.2) ** 2)
    n /= np.trapezoid(n, z)
    out = bend_source_bias(z, np.tile(n, (4000, 1, 1)), scatter=0.1, length=0.25)
    m = np.trapezoid(out * z, z)
    pull = n * (z - 0.93) * 0.01
    cov = 0.1**2 * np.exp(-0.5 * ((z[:, None] - z) / 0.25) ** 2)
    np.testing.assert_allclose(m.std(), np.sqrt(pull @ cov @ pull), rtol=0.05)
    np.testing.assert_allclose(m.mean(), 0.93, atol=2e-3)


def test_field_structure_keeps_the_mean_and_adds_local_freedom():
    """Identical draws get scatter in neighboring slabs, the same in bins that overlap."""
    from nz.field_structure import with_field_structure

    z = np.arange(0.005, 2.0, 0.01)
    n = np.exp(-0.5 * ((z - np.array([0.6, 0.9])[:, None]) / 0.2) ** 2)
    n /= np.trapezoid(n, z)[:, None]
    draws = np.repeat(n[None], 1500, axis=0)
    field = dict(field=(2.0, 0.25), bias=1.3)
    out = with_field_structure(z, draws, n, nz.make_cosmology(), **field)
    np.testing.assert_allclose(out.mean(0), n, atol=0.05 * n.max())
    slab = (z > 0.7) & (z < 0.8)
    share = np.trapezoid(out * slab, z)
    assert (share.std(0) / share.mean(0) > 0.05).all()
    assert np.corrcoef(share.T)[0, 1] > 0.8
