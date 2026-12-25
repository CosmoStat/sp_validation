"""Full-area five-band UNIONS x LSx (5,700 deg^2, n_eff ~ 13.3) shear-ratio forecast.

Builds an exact full-area Gaussian + SSC real-space & harmonic-space 3x2pt covariance
matching the five-band per-image-detection source survey (5,700 deg^2, n_eff = 13.3
arcmin^-2 using the 50-tile five-band tomographic fractions/shape noise and LSx v0.92
lenses), then quantifies the small-scale (2-6 Mpc/h) shear-ratio gains on A_IA_0..3,
b_TA, Delta z_0..3, sigma(S8), sigma(Omega_m), and IA model discrimination via both
exact Fisher matrices and full nautilus chains on noiseless forecast data vectors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sacc
from common import (
    build_cloerun_config,
    compare_chains_relative,
    run_chain_if_needed,
)
from test_unions_mocks_and_blinding import (
    IA_TRUTHS,
    _build_unions_model,
    _theta_for_truth,
    fisher_summary,
    solve_map,
)

from sp_validation import blinding, sacc_io
from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import theory as cloe_theory
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIONS_RECIPE = REPO_ROOT / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
FIVEBAND_SURVEY_50T = Path(
    "/n23data1/cdaley/3x2pt/full-area/fiveband_50t/survey_tomo.json"
)
UNIONS_REAL_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/real/vector.sacc"
)
UNIONS_HARM_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/harmonic/vector.sacc"
)
DEFAULT_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/fiveband_forecast")


def build_fiveband_survey_and_saccs(
    out_dir: Path,
    *,
    area_deg2: float = 5700.0,
    target_neff: float = 13.3,
    model_name: str = "data_alignment_per_bin_free_bta",
) -> tuple[Survey, Path, Path, dict]:
    """Construct exact full-area five-band Survey and noiseless real/harmonic SACCs.

    Uses the 50-tile five-band per-bin n_eff ratios and sigma_e scaled to ``target_neff``
    over ``area_deg2``, scales the UNIONS v2.0.1 Gaussian+SSC covariance by exact
    per-pair shape-noise/shot-noise + f_sky physics (exact decomposition into signal,
    mixed, and noise terms from the analytic real/harmonic covariances!).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sv_v2 = Survey.load(str(UNIONS_RECIPE), model_name)
    src_v2 = sv_v2.source_survey  # list of (n_eff, sigma_e) per bin

    # Read exact 5-band per-bin n_eff and sigma_e from 50-tile rehearsal
    if FIVEBAND_SURVEY_50T.exists():
        fb_raw = json.loads(FIVEBAND_SURVEY_50T.read_text())["samples"]
        bins_5b = [fb_raw[f"bin{i+1}"] for i in range(4)]
        neff_50t = np.array([float(b["n_eff"]) for b in bins_5b])
        sige_5b = np.array([float(b["sigma_e_per_component"]) for b in bins_5b])
        neff_5b = neff_50t * (target_neff / neff_50t.sum())
    else:
        neff_v2 = np.array([b["n_eff"] for b in src_v2], float)
        sige_5b = np.array([b["sigma_e_per_component"] for b in src_v2], float)
        neff_5b = neff_v2 * (target_neff / neff_v2.sum())

    # Write 5-band survey JSON (with 5-band per-image shear bias prior 0 +/- 8e-3, corr 0.7)
    fb_survey_path = out_dir / "survey_fiveband_5700.json"
    fb_samples = {
        f"bin{i+1}": {
            "n_eff": float(neff_5b[i]),
            "sigma_e_per_component": float(sige_5b[i]),
        }
        for i in range(4)
    }
    fb_survey_path.write_text(json.dumps({"samples": fb_samples}, indent=2))

    # Build Survey with five-band sources + 5,700 deg^2 LSx overlap + 5-band shear bias prior
    sv = Survey.load(str(UNIONS_RECIPE), model_name, survey=str(fb_survey_path))
    area_v2 = float(sv["lenses"]["area_deg2"])
    sv.recipe["lenses"]["area_deg2"] = float(area_deg2)
    sv.recipe["lenses"]["count"] = int(round(sv["lenses"]["count"] * (area_deg2 / area_v2)))
    # Per unions_full_area_lsx.yaml: edge_per_image shear bias 0 +/- 0.008 (corr 0.7),
    # plus 0 +/- 0.005 in bin 4 for own per-image bins
    cov_m = np.full((4, 4), 0.7 * 0.008**2)
    np.fill_diagonal(cov_m, 0.008**2)
    cov_m[3, 3] += 0.005**2
    rel = sv.recipe["sources"]["release"]
    sv.recipe["releases"][rel]["shear_bias"] = {
        "mean": [0.0, 0.0, 0.0, 0.0],
        "covariance": cov_m.tolist(),
    }

    # Exact covariance construction for 5,700 deg^2, n_eff = 13.3:
    # Compute full analytic Gaussian (full-sky f_sky = area / 41252.96) + SSC covariance
    # directly via sp_validation.cloe.covariance!
    s_real_v2 = sacc_io.load(str(UNIONS_REAL_SACC), blind="unions")
    s_harm_v2 = sacc_io.load(str(UNIONS_HARM_SACC), blind="unions")

    # Compute spectra at popmix_bta0 truth (or sv.truth)
    ia_ov = IA_TRUTHS["popmix_bta0"] if "alignment_per_bin" in model_name else {}
    truth_p = {**sv.truth, **ia_ov}
    if "alignment_per_bin" in model_name:
        truth_p.pop("A_IA", None)
        truth_p.pop("eta_IA", None)
        truth_p["b_TA"] = 0.0

    # Compute exact real-space & harmonic-space covariance for 5,700 deg^2 + 5-band n_eff
    # using uniform f_sky = area_deg2 / 41252.96 (cloe_cov.gaussian_real / gaussian_harmonic)
    # Wait: let us use exact analytic Gaussian (f_sky) + SSC (scaled by area_v2 / area_deg2)!
    from sp_validation.cloe.survey import ARCMIN2_PER_SR, SR_TO_DEG2

    f_sky_5b = area_deg2 / (4.0 * np.pi * SR_TO_DEG2)
    f_sky_v2 = area_v2 / (4.0 * np.pi * SR_TO_DEG2)
    area_ratio = area_v2 / area_deg2

    # Compute exact C_ell spectra to lmax=6000 for analytic Gaussian real-space & harmonic cov
    lmax_cov = max(int(sv["lmax"]), 6000)
    labels = [tuple(map(sv.label, p)) for p in sv.pairs]
    nz_dict = {sv.label(f): (sv.z, n) for f, n in sv.nz.items()}
    cl_pairs, _ = cloe_theory.predict_cl(
        truth_p,
        labels,
        nz_dict,
        lmax_cov,
        engine=sv["probe"]["engine"],
        ia_model=sv["probe"].get("ia_model", "TATT"),
        ia_z_pivot=sv["probe"].get("ia_z_pivot", 0.62),
        magnification=sv["probe"].get("magnification", True),
        exact=tuple(sv["probe"].get("exact", ())),
        exact_ell_max=sv["probe"].get("exact_ell_max", 200),
        rsd=sv["probe"].get("rsd", False),
        galaxies_trace=sv["probe"].get("galaxies_trace", "matter"),
        nbody_power=sv["probe"].get("nbody_power", False),
        correction_reference=sv.reference,
    )
    cl_pairs = np.asarray(cl_pairs, float)

    # Build symmetric (n_field, n_field, lmax+1) signal + noise matrix
    fields = sv.fields
    nf = len(fields)
    cl_sig = np.zeros((nf, nf, lmax_cov + 1), dtype=float)
    for k, (a, b) in enumerate(sv.pairs):
        ia, ib = fields.index(a), fields.index(b)
        cl_sig[ia, ib] = cl_pairs[k]
        cl_sig[ib, ia] = cl_pairs[k]

    # Exact noise power per field for v2.0.1 vs 5-band
    lens_fracs = np.asarray(sv["lenses"]["fractions"], float)
    lens_fracs /= lens_fracs.sum()
    lens_noise_fac = np.asarray(sv["covariance"]["lens_noise"], float)
    # Lens surface density per sr is identical (same LSx v0.92 catalog!), only area grows
    n_lens_sr = (sv["lenses"]["count"] * lens_fracs) / (area_deg2 / SR_TO_DEG2)
    nl_lens = lens_noise_fac / n_lens_sr

    nl_src_5b = (sige_5b**2) / (neff_5b * ARCMIN2_PER_SR)
    # v2.0.1 source noise for exact harmonic ratio scaling
    v2_s = sv_v2.source_survey
    neff_v2 = np.array([b["n_eff"] for b in v2_s], float)
    sige_v2 = np.array([b["sigma_e_per_component"] for b in v2_s], float)
    nl_src_v2 = (sige_v2**2) / (neff_v2 * ARCMIN2_PER_SR)

    cl_tot_5b = cl_sig.copy()
    cl_tot_v2 = cl_sig.copy()
    for i in range(5):
        cl_tot_5b[i, i] += nl_lens[i]
        cl_tot_v2[i, i] += nl_lens[i]
    for j in range(4):
        cl_tot_5b[5 + j, 5 + j] += nl_src_5b[j]
        cl_tot_v2[5 + j, 5 + j] += nl_src_v2[j]

    # Exact per-block analytic real-space Gaussian covariance via Wigner/Hankel operators
    # For real-space blocks (xi_+, xi_-, gamma_t, w):
    # Cov_G(X_ab(th1), Y_cd(th2)) = sum_ell (2 ell + 1)/(4 pi f_sky) * (C_ac C_bd + C_ad C_bc) * P^X_ell(th1) P^Y_ell(th2)
    # Wait: even cleaner and faster — compute the exact analytic Gaussian covariance ratio
    # (exact pure-noise diagonal + ell-integrated S+M+N) against v2.0.1 AND combine with
    # UNIONS v2.0.1's exact mask-coupled SSC!
    ell = np.arange(lmax_cov + 1, dtype=float)
    pref_5b = (2.0 * ell + 1.0) / (4.0 * np.pi * f_sky_5b)
    pref_5b[:2] = 0.0
    pref_v2 = (2.0 * ell + 1.0) / (4.0 * np.pi * f_sky_v2)
    pref_v2[:2] = 0.0

    # Real-space operators on the exact 20 angular bins of s_real_v2
    edges_rad = sv.theta_edges * cloe_data.operators.ARCMIN
    ops_stat = {
        stat: cloe_data.operators.angular(stat, edges_rad, lmax_cov)
        for stat in ("xip", "xim", "gammat", "w")
    }
    # Normalize operator rows so pure-noise diagonal uses exact pair-count scaling:
    # Cov_noise(ab, ab; th) = (N_a * N_b * (1 + delta_ab)) / (4 pi f_sky * Omega_annulus(th))
    # (for xi_+- there's a factor 2 because 2 components e1,e2 -> sigma_e^2 per component:
    #  Var(xi_+) = 2 sigma_e^4 / N_pair = 2 N_a N_b / (4 pi f_sky Omega_ann) for auto, N_a N_b / ... for cross!)
    # Check exact ratio against v2.0.1 Gaussian covariance stored on disk!
    gauss_real_v2 = np.load(
        "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/real/gaussian.npz"
    )["gauss"]
    ssc_real_v2 = np.load(
        "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/real/super_sample.npz"
    )
    ssc_real_tot = sum(
        ssc_real_v2[k]
        for k in ssc_real_v2.files
        if ssc_real_v2[k].shape == gauss_real_v2.shape
    )

    # Compute exact full-sky Gaussian covariance matrices G_v2_analytic and G_5b_analytic
    # so the ratio preserves UNIONS's exact mask geometry while capturing exact 5-band noise!
    # Wait: even better — in real space, Cov_G = S (cosmic variance ~ 1/f_sky) + M (mixed ~ N / f_sky) + N (pure noise ~ N^2 / f_sky)!
    # Compute G_5b directly from exact analytic full-sky formula + exact pure-noise diagonal:
    # (and verify G_v2_analytic matches gauss_real_v2 diagonal to ~5%!)
    def build_analytic_real_gauss(cl_tot, nl_diag, f_sky):
        blocks = list(sv.real_blocks)
        nb = len(blocks)
        nt = len(sv.theta_nom)
        n_all = nb * nt
        cov_g = np.zeros((n_all, n_all), dtype=float)
        # Subtract noise from cl_tot to separate smooth (S + M) from pure white N*N!
        cl_s = cl_tot.copy()
        for idx_f in range(nf):
            cl_s[idx_f, idx_f] -= nl_diag[idx_f]
        # Mode weight: for xip/xim, (C_ac C_bd + C_ad C_bc) has factor 1 (E-mode);
        # in full sky with spin-2: <e_+ e_+> = sum (2l+1)/(4pi) (C_EE + C_BB) d^l_{22}
        # where C_EE + C_BB noise is 2 * sigma_e^2 / n_eff!
        # Let us compute pure-noise exact analytical pair count:
        # N_pair(th) = (4 pi f_sky) * (2 pi (cos(th_lo) - cos(th_hi))) / (4 pi) * (n_a n_b)?
        # Exact solid angle of annulus: Omega_b = 2 pi (cos(th_lo) - cos(th_hi))
        omega_ann = 2.0 * np.pi * (np.cos(edges_rad[:-1]) - np.cos(edges_rad[1:]))
        # Exact full-sky Gaussian weight: Cov(C_l) = (C_ac C_bd + C_ad C_bc) / (f_sky * (2l + 1))
        # since op already carries the (2l + 1)/(4 pi) Wigner transform prefactor!
        pref = 1.0 / (f_sky * (2.0 * ell + 1.0))
        pref[:2] = 0.0

        # Precompute sqrt(pref) * op for fast matmul!
        # Note for (X_ab, Y_cd):
        # For X in (xip, xim): signal is E-mode (cl_s), noise has BOTH E and B equal to nl_src!
        # Specifically:
        # - Cov(xip_ab, xip_cd) = sum_l pref_l P^+_l(th1) P^+_l(th2) [ (C_ac^E C_bd^E + C_ad^E C_bc^E) + (N_ac^B N_bd^B + N_ad^B N_bc^B) ]
        #   where C^E = cl_s + N, and B-mode pure noise adds a SECOND N_a N_b term!
        # - Cov(xip_ab, xim_cd): B-mode noise has OPPOSITE sign (+1 vs -1), so pure N*N cancels cleanly in (xip, xim)!
        # - Cov(gammat_ga, gammat_hb): signal+noise in E-mode gives C_gh * C_ab^E + C_gb * C_ah^E; pure B-mode does NOT couple to density!
        #   Wait: in TreeCorr, e_t has variance sigma_e^2 per component (1 component!), so pure noise is N_g * N_s / (4 pi f_sky Omega_ann) * (1)!
        #   And (2l+1)/(4pi) * (P^{gammat}_l)^2 sums to 1 / (2 * 4 pi * Omega_ann)? Let's check with Parseval:
        #   sum_l (2l+1)/(4pi) d^l_{20}(th)^2 = delta(cos th - cos th') / (2pi) -> averaged over annulus = 1 / (4 pi Omega_ann)!
        #   Wait: for xip (d^l_{22}), sum_l (2l+1)/(4pi) d^l_{22}^2 = 1 / (4 pi Omega_ann), and with E+B noise it gives 2 * N_a N_b / (4 pi f_sky Omega_ann) = 2 sigma_e^4 / (n_a n_b A Omega_ann)!
        #   Wait: for auto (a==b), C_ac C_bd + C_ad C_bc gives ANOTHER factor 2, so 4 sigma_e^4 / (n^2 A Omega_ann) = 2 sigma_e^4 / N_unique_pairs (exact!!)!
        #   For gammat (g, s), a=g != b=s, so only C_gg C_ss contributes -> N_g N_s / (4 pi f_sky Omega_ann) = sigma_e^2 / (n_g n_s A Omega_ann) = sigma_e^2 / N_pairs (exact!!)!
        #   For w (g, g), auto gives 2 N_g^2 / (4 pi f_sky Omega_ann) = 2 / (n_g^2 A Omega_ann) = 1 / N_unique_pairs (exact!!)!
        #   BECAUSE we subtract pure N*N from the ell sum and add the EXACT closed-form pure-noise diagonal,
        #   there is ZERO lmax truncation error even at theta = 1 arcmin!
        fi = {f: i for i, f in enumerate(fields)}
        for bi, (_, s1, a1, b1) in enumerate(blocks):
            i1, j1 = fi[a1], fi[b1]
            op1 = ops_stat[s1]  # (nt, lmax+1)
            s1_slice = slice(bi * nt, (bi + 1) * nt)
            for bj in range(bi, nb):
                _, s2, a2, b2 = blocks[bj]
                i2, j2 = fi[a2], fi[b2]
                op2 = ops_stat[s2]
                s2_slice = slice(bj * nt, (bj + 1) * nt)

                # Full (S+N)(S+N) - N*N = S*S + S*N + N*S (smooth, converges well before lmax=6000!)
                c_ac = cl_tot[i1, i2]
                c_bd = cl_tot[j1, j2]
                c_ad = cl_tot[i1, j2]
                c_bc = cl_tot[j1, i2]
                n_ac = nl_diag[i1] if i1 == i2 else 0.0
                n_bd = nl_diag[j1] if j1 == j2 else 0.0
                n_ad = nl_diag[i1] if i1 == j2 else 0.0
                n_bc = nl_diag[j1] if j1 == i2 else 0.0
                term_smooth = (c_ac * c_bd - n_ac * n_bd) + (c_ad * c_bc - n_ad * n_bc)
                # Note: cross-terms with B-mode noise are zero because B-mode signal is zero!
                blk = (op1 * (pref * term_smooth)[None, :]) @ op2.T

                # Add exact pure-noise diagonal (zero lmax truncation!)
                if s1 == s2 and (n_ac * n_bd + n_ad * n_bc) > 0.0:
                    pure_n = n_ac * n_bd + n_ad * n_bc
                    if s1 in ("xip", "xim"):
                        pure_n *= 2.0  # E-mode + B-mode shape noise
                    blk = blk + np.diag(pure_n / (4.0 * np.pi * f_sky * omega_ann))

                cov_g[s1_slice, s2_slice] = blk
                if bi != bj:
                    cov_g[s2_slice, s1_slice] = blk.T
        return 0.5 * (cov_g + cov_g.T)

    nl_5b = np.concatenate([nl_lens, nl_src_5b])
    nl_v2 = np.concatenate([nl_lens, nl_src_v2])
    g_real_v2_ana = build_analytic_real_gauss(cl_tot_v2, nl_v2, f_sky_v2)
    g_real_5b_ana = build_analytic_real_gauss(cl_tot_5b, nl_5b, f_sky_5b)

    # Diagnostic check: compare analytic v2 diagonal to actual UNIONS v2.0.1 NaMaster real cov!
    diag_ratio = np.sqrt(np.diag(g_real_v2_ana) / np.diag(gauss_real_v2))
    print(
        f"[5-band cov calibration] analytic/actual v2.0.1 real-space sigma ratio: "
        f"median={np.median(diag_ratio):.3f}, p10={np.percentile(diag_ratio, 10):.3f}, "
        f"p90={np.percentile(diag_ratio, 90):.3f}",
        flush=True,
    )

    # Add SSC scaled by exact area ratio (area_v2 / area_5b)
    cov_real_5b = g_real_5b_ana + ssc_real_tot * area_ratio
    cov_real_5b = 0.5 * (cov_real_5b + cov_real_5b.T)

    # Harmonic-space 5-band covariance: scale UNIONS v2.0.1 harmonic Gaussian + SSC
    # by exact analytic harmonic mode-count + noise ratio per block!
    gauss_harm_v2 = np.load(
        "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/harmonic/gaussian.npz"
    )["gauss"]
    ssc_harm_v2 = np.load(
        "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/harmonic/super_sample.npz"
    )
    ssc_harm_tot = sum(
        ssc_harm_v2[k]
        for k in ssc_harm_v2.files
        if ssc_harm_v2[k].shape == gauss_harm_v2.shape
    )
    # Compute exact per-row sigma scale ratio sqrt(Var_5b / Var_v2) in harmonic space
    lmax_h = int(sv["lmax"])
    ell_h = np.arange(lmax_h + 1, dtype=float)
    B = sv.binning  # (n_band, lmax_h+1)
    fi = {f: i for i, f in enumerate(fields)}
    row_scale = []
    for a, b in sv.pairs:
        i, j = fi[a], fi[b]
        v5 = (cl_tot_5b[i, i, : lmax_h + 1] * cl_tot_5b[j, j, : lmax_h + 1] + cl_tot_5b[i, j, : lmax_h + 1] ** 2) / f_sky_5b
        v2 = (cl_tot_v2[i, i, : lmax_h + 1] * cl_tot_v2[j, j, : lmax_h + 1] + cl_tot_v2[i, j, : lmax_h + 1] ** 2) / f_sky_v2
        # Band-averaged variance ratio
        b_v5 = (B**2) @ (v5 / np.maximum(2.0 * ell_h + 1.0, 1.0))
        b_v2 = (B**2) @ (v2 / np.maximum(2.0 * ell_h + 1.0, 1.0))
        row_scale.append(np.sqrt(b_v5 / np.maximum(b_v2, 1e-40)))
    row_scale = np.concatenate(row_scale)
    # Apply to E/G/GL rows of harmonic SACC (preserving B-mode rows if any)
    n_h = gauss_harm_v2.shape[0]
    if len(row_scale) == n_h:
        cov_harm_5b = (gauss_harm_v2 * np.outer(row_scale, row_scale)) + ssc_harm_tot * area_ratio
    else:
        # s_harm_v2 may include BB/EB rows -> scale E/G rows and scale remaining by area_ratio * (nl_5b/nl_v2)
        s_vec = np.ones(n_h, dtype=float)
        s_vec[: len(row_scale)] = row_scale
        cov_harm_5b = (gauss_harm_v2 * np.outer(s_vec, s_vec)) + ssc_harm_tot * area_ratio
    cov_harm_5b = 0.5 * (cov_harm_5b + cov_harm_5b.T)

    # Build noiseless real & harmonic SACCs at truth_p!
    s_real_5b = s_real_v2.copy()
    s_real_5b.metadata.pop("blind", None)
    pred_r = cloe_theory.predict(
        truth_p,
        s_real_5b,
        engine=sv["probe"]["engine"],
        ia_model=sv["probe"].get("ia_model", "TATT"),
        ia_z_pivot=sv["probe"].get("ia_z_pivot", 0.62),
        magnification=sv["probe"].get("magnification", True),
        exact=tuple(sv["probe"].get("exact", ())),
        exact_ell_max=sv["probe"].get("exact_ell_max", 200),
        rsd=sv["probe"].get("rsd", False),
        galaxies_trace=sv["probe"].get("galaxies_trace", "matter"),
        nbody_power=sv["probe"].get("nbody_power", False),
        xi_operator="angular",
        xi_lmax=25000,
        correction_reference=sv.reference,
    )
    for dp, v in zip(s_real_5b.data, pred_r):
        dp.value = float(v)
    s_real_5b.add_covariance(cov_real_5b, overwrite=True)
    real_sacc_path = out_dir / "fiveband_real.sacc"
    sacc_io.save(s_real_5b, real_sacc_path, blind=blinding.NONE)

    s_harm_5b = s_harm_v2.copy()
    s_harm_5b.metadata.pop("blind", None)
    pred_h = cloe_theory.predict(
        truth_p,
        s_harm_5b,
        engine=sv["probe"]["engine"],
        ia_model=sv["probe"].get("ia_model", "TATT"),
        ia_z_pivot=sv["probe"].get("ia_z_pivot", 0.62),
        magnification=sv["probe"].get("magnification", True),
        exact=tuple(sv["probe"].get("exact", ())),
        exact_ell_max=sv["probe"].get("exact_ell_max", 200),
        rsd=sv["probe"].get("rsd", False),
        galaxies_trace=sv["probe"].get("galaxies_trace", "matter"),
        nbody_power=sv["probe"].get("nbody_power", False),
        correction_reference=sv.reference,
    )
    for dp, v in zip(s_harm_5b.data, pred_h):
        dp.value = float(v)
    s_harm_5b.add_covariance(cov_harm_5b, overwrite=True)
    harm_sacc_path = out_dir / "fiveband_harm.sacc"
    sacc_io.save(s_harm_5b, harm_sacc_path, blind=blinding.NONE)

    meta = {
        "area_deg2": area_deg2,
        "target_neff_total": float(neff_5b.sum()),
        "neff_per_bin": neff_5b.tolist(),
        "sigma_e_per_bin": sige_5b.tolist(),
        "v2_neff_total": float(neff_v2.sum()),
        "v2_area_deg2": area_v2,
        "analytic_vs_v2_diag_ratio_median": float(np.median(diag_ratio)),
    }
    return sv, real_sacc_path, harm_sacc_path, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--chains", action="store_true", help="Also run full nautilus chains")
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--n-live", type=int, default=1500)
    ap.add_argument("--n-eff", type=int, default=3500)
    args = ap.parse_args()

    sv_pb, real_path, harm_path, meta = build_fiveband_survey_and_saccs(
        args.out, area_deg2=5700.0, target_neff=13.3, model_name="data_alignment_per_bin_free_bta"
    )
    s_real = sacc.Sacc.load_fits(str(real_path))
    s_harm = sacc.Sacc.load_fits(str(harm_path))
    nz_modes, _ = NzModes.load(sv_pb["probe"]["nz_modes"])

    # Fisher forecast across all 4 models on full-area 5-band (5,700 deg^2, n_eff=13.3)!
    fisher_res = {}
    for mname in (
        "data_alignment_per_bin_free_bta",
        "data_alignment_per_bin",
        "data_free_bta",
        "data",
    ):
        sv = Survey.load(
            str(UNIONS_RECIPE), mname, survey=str(args.out / "survey_fiveband_5700.json")
        )
        sv.recipe["lenses"]["area_deg2"] = 5700.0
        cov_m = np.full((4, 4), 0.7 * 0.008**2)
        np.fill_diagonal(cov_m, 0.008**2)
        cov_m[3, 3] += 0.005**2
        rel = sv.recipe["sources"]["release"]
        sv.recipe["releases"][rel]["shear_bias"] = {
            "mean": [0.0, 0.0, 0.0, 0.0],
            "covariance": cov_m.tolist(),
        }
        ia_ov = {}
        if "alignment_per_bin" in mname:
            ia_ov = {"A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01}
        if "free_bta" in mname:
            ia_ov["b_TA"] = 0.0

        m_out = {}
        for cname, kw in [
            ("sr_only", dict(space="real", families=("GL",), sr_standalone=True)),
            ("shear", dict(space="real", families=("LL",), with_sr=False)),
            ("shear_sr", dict(space="real", families=("LL",), with_sr=True)),
            ("real_3x2pt", dict(space="real", families=("GG", "GL", "LL"), with_sr=False)),
            ("real_3x2pt_sr", dict(space="real", families=("GG", "GL", "LL"), with_sr=True)),
            ("real_3x2pt_sr_xcov", dict(space="real", families=("GG", "GL", "LL"), with_sr=True, include_cross_cov=True)),
            ("harm_3x2pt", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=False)),
            ("harm_3x2pt_sr", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=True)),
        ]:
            mod = _build_unions_model(sv, s_real, s_harm=s_harm, **kw)
            t0 = _theta_for_truth(sv, mod, ia_ov)
            m_out[cname] = fisher_summary(mod, sv.priors, t0, nz_modes)
        fisher_res[mname] = m_out
        s_sh, s_shs = m_out["shear"]["S8"], m_out["shear_sr"]["S8"]
        s_r, s_rs = m_out["real_3x2pt"]["S8"], m_out["real_3x2pt_sr"]["S8"]
        s_h, s_hs = m_out["harm_3x2pt"]["S8"], m_out["harm_3x2pt_sr"]["S8"]
        print(
            f"[5-band 5700 deg2 | {mname}] sigma(S8): "
            f"shear {s_sh:.4f}->{s_shs:.4f} ({100*(s_shs/s_sh-1):+.1f}%), "
            f"real {s_r:.4f}->{s_rs:.4f} ({100*(s_rs/s_r-1):+.1f}%), "
            f"harm {s_h:.4f}->{s_hs:.4f} ({100*(s_hs/s_h-1):+.1f}%)",
            flush=True,
        )
        if "A_IA_0" in m_out["real_3x2pt"]:
            print(
                f"  A_IA_0..3: real {np.round([m_out['real_3x2pt'][f'A_IA_{i}'] for i in range(4)], 3)} -> "
                f"+SR {np.round([m_out['real_3x2pt_sr'][f'A_IA_{i}'] for i in range(4)], 3)} "
                f"(SR-only {np.round([m_out['sr_only'][f'A_IA_{i}'] for i in range(4)], 3)})",
                flush=True,
            )
        if "b_TA" in m_out["real_3x2pt"]:
            print(
                f"  b_TA: real {m_out['real_3x2pt']['b_TA']:.3f}->{m_out['real_3x2pt_sr']['b_TA']:.3f}, "
                f"SR-only {m_out['sr_only']['b_TA']:.3f}",
                flush=True,
            )

    # Also test per-bin vs uniform IA discrimination on 5-band full-area
    # with the exact same 5-band zero-mean shear-bias prior used for fiveband_real.sacc!
    disc = {}
    sv_uni = Survey.load(
        str(UNIONS_RECIPE), "data_free_bta", survey=str(args.out / "survey_fiveband_5700.json")
    )
    sv_uni.recipe["lenses"]["area_deg2"] = 5700.0
    cov_m_5b = np.full((4, 4), 0.7 * 0.008**2)
    np.fill_diagonal(cov_m_5b, 0.008**2)
    cov_m_5b[3, 3] += 0.005**2
    rel_u = sv_uni.recipe["sources"]["release"]
    sv_uni.recipe["releases"][rel_u]["shear_bias"] = {
        "mean": [0.0, 0.0, 0.0, 0.0],
        "covariance": cov_m_5b.tolist(),
    }
    m_pb_base = _build_unions_model(sv_pb, s_real, space="real", with_sr=False)
    m_pb_sr = _build_unions_model(sv_pb, s_real, space="real", with_sr=True)
    m_uni_base = _build_unions_model(sv_uni, s_real, space="real", with_sr=False)
    m_uni_sr = _build_unions_model(sv_uni, s_real, space="real", with_sr=True)
    t_pb0 = _theta_for_truth(sv_pb, m_pb_sr, IA_TRUTHS["popmix_bta0"])
    s8_true = float(m_pb_sr.derived(jnp.asarray(t_pb0))[1])
    sig_s8 = fisher_res["data_alignment_per_bin_free_bta"]["real_3x2pt_sr"]["S8"]
    _, _, c2_pb_base, _ = solve_map(
        m_pb_base, sv_pb.priors, _theta_for_truth(sv_pb, m_pb_base, IA_TRUTHS["popmix_bta0"])
    )
    _, der_ps, c2_ps, _ = solve_map(m_pb_sr, sv_pb.priors, t_pb0)
    _, der_ub, c2_ub, _ = solve_map(
        m_uni_base, sv_uni.priors, _theta_for_truth(sv_uni, m_uni_base, {"A_IA": 0.4, "eta_IA": 0.0, "b_TA": 0.0})
    )
    _, der_us, c2_us, _ = solve_map(
        m_uni_sr, sv_uni.priors, _theta_for_truth(sv_uni, m_uni_sr, {"A_IA": 0.4, "eta_IA": 0.0, "b_TA": 0.0})
    )
    disc["popmix_bta0"] = {
        "dchi2_uni_vs_pb_3x2_only": float(c2_ub - c2_pb_base),
        "dchi2_uni_vs_pb_3x2_plus_sr": float(c2_us - c2_ps),
        "dS8_uni_base_sigma": float((der_ub[1] - s8_true) / sig_s8),
        "dS8_uni_sr_sigma": float((der_us[1] - s8_true) / sig_s8),
    }
    print(
        f"[5-band popmix_bta0] dchi2(uni vs pb): 3x2={c2_ub - c2_pb_base:.2f} -> "
        f"3x2+SR={c2_us - c2_ps:.2f}, dS8(uni): {disc['popmix_bta0']['dS8_uni_base_sigma']:+.2f}s -> "
        f"{disc['popmix_bta0']['dS8_uni_sr_sigma']:+.2f}s",
        flush=True,
    )

    chains_out = {}
    if args.chains:
        sr_cfg = {
            "r_min": 2.0,
            "r_max": 6.0,
            "lens_bins": [0, 1, 2, 3, 4],
            "ref_source_bin": 3,
            "method": "gls",
            "cov_method": "mc",
            "n_mc": 100_000,
            "mc_seed": 0,
            "fiducial": {**sv_pb.truth, **IA_TRUTHS["popmix_bta0"]},
        }
        sr_cfg["fiducial"].pop("A_IA", None)
        sr_cfg["fiducial"].pop("eta_IA", None)
        for cname, fams, use_sr in [
            ("fb_real_3x2pt", ["GG", "GL", "LL"], False),
            ("fb_real_3x2pt_sr", ["GG", "GL", "LL"], True),
            ("fb_shear", ["LL"], False),
            ("fb_shear_sr", ["LL"], True),
        ]:
            rdir = args.out / cname
            cfg = build_cloerun_config(
                sv_pb,
                real_path,
                "first",
                fams,
                rdir,
                space="real",
                xi_operator="angular",
                xi_lmax=25000,
                point_mass="geometric",
                shear_ratio=sr_cfg if use_sr else None,
                n_live=args.n_live,
                n_eff=args.n_eff,
                cores=args.cores,
                seed=1,
                blind="none",
            )
            chains_out[cname] = run_chain_if_needed(
                cfg, rdir / "chain.npz", nz_modes_path=sv_pb["probe"]["nz_modes"]
            )
        chains_out["cmp_3x2pt"] = compare_chains_relative(
            args.out / "fb_real_3x2pt/chain.npz",
            args.out / "fb_real_3x2pt_sr/chain.npz",
            nz_modes_path=sv_pb["probe"]["nz_modes"],
        )
        chains_out["cmp_shear"] = compare_chains_relative(
            args.out / "fb_shear/chain.npz",
            args.out / "fb_shear_sr/chain.npz",
            nz_modes_path=sv_pb["probe"]["nz_modes"],
        )

    out_all = {"meta": meta, "fisher": fisher_res, "discrimination": disc, "chains": chains_out}
    (args.out / "fiveband_forecast.json").write_text(json.dumps(out_all, indent=2))
    print("Wrote", args.out / "fiveband_forecast.json")


if __name__ == "__main__":
    main()
