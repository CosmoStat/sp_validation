"""Compute exact CAMB (mead2020_feedback, PPF) w0 and wa derivatives and extend
the CLOE-JAX LCDM Fisher matrices to w0-wa CDM.

Runs in the CAMB environment (/project/6001537/cmurray/des_y6_redo/likelihood/env/venv)
after run_forecasts.py has produced results/region_fishers.npz.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import camb
import numpy as np

from surveys import LensSample, SourceSample, Z_GRID, load_all_surveys

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"

FIDUCIAL_COSMO = {
    "logA": 3.044,
    "omch2": 0.12057,
    "ombh2": 0.0219961,
    "h": 0.67,
    "n_s": 0.96,
    "HMCode_logT_AGN": 7.7,
    "m_nu": 0.06,
    "A_IA": 0.83,
    "eta_IA": 0.0,
    "w0": -1.0,
    "wa": 0.0,
}

# Prior stds matching fisher_engine.py + broad DES/DECADE-like w0-wa priors
PRIOR_SIGMA = {
    "logA": (3.664 - 1.609) / np.sqrt(12.0),
    "omch2": (0.20 - 0.085) / np.sqrt(12.0),
    "ombh2": 0.00055,
    "h": (0.91 - 0.40) / np.sqrt(12.0),
    "n_s": 0.042,
    "HMCode_logT_AGN": (8.5 - 7.3) / np.sqrt(12.0),
    "A_IA": 0.78,
    "eta_IA": (5.0 - (-5.0)) / np.sqrt(12.0),
    "w0": (0.0 - (-2.0)) / np.sqrt(12.0),     # flat [-2, 0]
    "wa": (2.0 - (-2.0)) / np.sqrt(12.0),     # flat [-2, 2]
}

C_KM_S = 299792.458


def _camb_background_and_pk(w0: float, wa: float):
    """Run CAMB mead2020_feedback + PPF at (w0, wa) and return background + P_nl(z, k)."""
    c = FIDUCIAL_COSMO
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * c["h"],
        ombh2=c["ombh2"],
        omch2=c["omch2"],
        mnu=c["m_nu"],
        num_massive_neutrinos=1,
        omk=0.0,
    )
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    pars.InitPower.set_params(As=1e-10 * np.exp(c["logA"]), ns=c["n_s"])
    pars.NonLinear = camb.model.NonLinear_both
    pars.NonLinearModel.set_params(
        halofit_version="mead2020_feedback", HMCode_logT_AGN=c["HMCode_logT_AGN"]
    )
    z_pk = np.linspace(0.0, 2.8, 70)
    pars.set_matter_power(redshifts=list(z_pk[::-1]), kmax=15.0, nonlinear=True)
    res = camb.get_results(pars)
    kh, z_out, pk_nl = res.get_matter_power_spectrum(minkh=1e-4, maxkh=15.0, npoints=300)
    # Convert from (h/Mpc, (Mpc/h)^3) to (1/Mpc, Mpc^3)
    h = c["h"]
    k_mpc = kh * h
    pk_mpc3 = pk_nl / (h**3)
    # Growth factor D(z) from lowest k
    d_z = np.sqrt(pk_mpc3[:, 0] / pk_mpc3[0, 0])
    # Background on Z_GRID
    chi = res.comoving_radial_distance(Z_GRID)  # Mpc
    hz = res.hubble_parameter(Z_GRID)           # km/s/Mpc
    om_m = res.get_Omega("cdm", 0) + res.get_Omega("baryon", 0) + res.get_Omega("nu", 0)
    return {
        "z_pk": z_out,
        "lnk": np.log(k_mpc),
        "lnp": np.log(np.maximum(pk_mpc3, 1e-30)),
        "d_z": np.interp(Z_GRID, z_out, d_z),
        "chi": chi,
        "hz": hz,
        "om_m": om_m,
    }


def _limber_cl_for_region(
    bg: dict,
    sources: SourceSample | None,
    lenses: LensSample | None,
    pair_meta: list[tuple[str, str, int]],
    l_eff: np.ndarray,
) -> np.ndarray:
    """Compute Limber C_ell for the active rows of one region given CAMB background + P_nl."""
    c = FIDUCIAL_COSMO
    z = Z_GRID
    dz = np.gradient(z)
    chi = bg["chi"]
    dchi_dz = C_KM_S / bg["hz"]
    om_m = bg["om_m"]
    pref_lensing = 1.5 * om_m * (100.0 * c["h"] / C_KM_S) ** 2
    # NLA IA amplitude: -A_IA * C1_rho_crit * om_m / D(z) * ((1+z)/(1+z_piv))^eta
    c1_rho = 0.0134  # standard Bridle & King C1 * rho_crit0
    f_ia = -c["A_IA"] * c1_rho * om_m / np.maximum(bg["d_z"], 1e-6) * ((1.0 + z) / 1.62) ** c["eta_IA"]

    kernels: dict[str, np.ndarray] = {}
    if lenses is not None:
        for i in range(len(lenses.n_gal)):
            nz = lenses.nz[i]
            # Galaxy clustering + magnification kernel
            g_mag = np.zeros_like(z)
            for iz in range(len(z)):
                m = z > z[iz]
                if np.any(m):
                    g_mag[iz] = np.trapezoid(nz[m] * (chi[m] - chi[iz]) / np.maximum(chi[m], 1e-6), z[m])
            w_g = lenses.bias[i] * nz / dchi_dz
            w_mag = (5.0 * lenses.s_mag[i] - 2.0) * pref_lensing * (1.0 + z) * chi * g_mag
            kernels[f"G{i}"] = w_g + w_mag

    if sources is not None:
        for i in range(len(sources.n_eff)):
            nz = sources.nz[i]
            g_wl = np.zeros_like(z)
            for iz in range(len(z)):
                m = z > z[iz]
                if np.any(m):
                    g_wl[iz] = np.trapezoid(nz[m] * (chi[m] - chi[iz]) / np.maximum(chi[m], 1e-6), z[m])
            w_wl = pref_lensing * (1.0 + z) * chi * g_wl
            w_ia = f_ia * nz / dchi_dz
            kernels[f"L{i}"] = w_wl + w_ia

    # Interpolate lnp(z, k) onto Z_GRID once (using 120 z-points up to z=2.5 for speed)
    m_z = (z >= 0.01) & (z <= 2.5)
    z_use = z[m_z]
    dz_use = dz[m_z]
    chi_use = chi[m_z]
    dchi_use = dchi_dz[m_z]
    z_pk = bg["z_pk"]
    lnk = bg["lnk"]
    lnp = bg["lnp"]

    p_on_z = np.zeros((len(z_use), len(lnk)), dtype=float)
    for iz, zv in enumerate(z_use):
        ip = int(np.clip(np.searchsorted(z_pk, zv), 1, len(z_pk) - 1))
        t = (zv - z_pk[ip - 1]) / max(z_pk[ip] - z_pk[ip - 1], 1e-12)
        p_on_z[iz] = np.exp((1.0 - t) * lnp[ip - 1] + t * lnp[ip])

    out = np.zeros(len(pair_meta), dtype=float)
    for r_idx, (ta, tb, b_idx) in enumerate(pair_meta):
        ell = float(l_eff[int(b_idx)])
        k_val = (ell + 0.5) / np.maximum(chi_use, 1.0)
        lnk_val = np.log(k_val)
        wa = kernels[ta][m_z]
        wb = kernels[tb][m_z]
        integrand = np.zeros(len(z_use), dtype=float)
        for iz in range(len(z_use)):
            if wa[iz] != 0.0 and wb[iz] != 0.0:
                pv = np.interp(lnk_val[iz], lnk, p_on_z[iz], left=0.0, right=0.0)
                integrand[iz] = (wa[iz] * wb[iz] / chi_use[iz] ** 2) * pv * dchi_use[iz]
        out[r_idx] = float(np.sum(integrand * dz_use))
    return out


def _concat_lenses(a: LensSample, b: LensSample, name: str, area_deg2: float) -> LensSample:
    return LensSample(
        name=name,
        area_deg2=area_deg2,
        n_gal=np.concatenate([a.n_gal, b.n_gal]),
        nz=np.vstack([a.nz, b.nz]),
        bias=np.concatenate([a.bias, b.bias]),
        s_mag=np.concatenate([a.s_mag, b.s_mag]),
        sigma_s_mag=np.concatenate([a.sigma_s_mag, b.sigma_s_mag]),
        sigma_dz=np.concatenate([a.sigma_dz, b.sigma_dz]),
    )


def _slice_lens(L: LensSample, indices: list[int], name: str) -> LensSample:
    idx = np.array(indices, dtype=int)
    return LensSample(
        name=name,
        area_deg2=L.area_deg2,
        n_gal=L.n_gal[idx],
        nz=L.nz[idx],
        bias=L.bias[idx],
        s_mag=L.s_mag[idx],
        sigma_s_mag=L.sigma_s_mag[idx],
        sigma_dz=L.sigma_dz[idx],
    )


def main() -> None:
    t0 = time.time()
    print("[w0-wa] Running 5 CAMB mead2020_feedback evaluations (fid, w0+/-0.03, wa+/-0.08)...", flush=True)
    dw0, dwa = 0.03, 0.08
    bg_fid = _camb_background_and_pk(-1.0, 0.0)
    bg_w0p = _camb_background_and_pk(-1.0 + dw0, 0.0)
    bg_w0m = _camb_background_and_pk(-1.0 - dw0, 0.0)
    bg_wap = _camb_background_and_pk(-1.0, +dwa)
    bg_wam = _camb_background_and_pk(-1.0, -dwa)
    print(f"  CAMB evaluations done in {time.time() - t0:.1f}s.", flush=True)

    s = load_all_surveys()
    des_ml3456 = _slice_lens(s["des_maglim"], [1, 2, 3, 4], "des_ml3456")
    des_lsx_ml = _concat_lenses(s["lsx"], des_ml3456, "des_lsx_ml", s["des_sources"].area_deg2)

    region_tracers = {
        "unions_shear": (s["unions"], None),
        "unions_lsx": (s["unions"], s["lsx"]),
        "unions_outer_shear": (s["unions"], None),
        "des_3x2_maglim": (s["des_sources"], s["des_maglim"]),
        "des_lsx_3x2": (s["des_sources"], des_lsx_ml),
        "dec_ngc_indep_lsx": (s["decade_ngc"], s["lsx"]),
        "dec_sgc_indep_lsx": (s["decade_sgc"], s["lsx"]),
    }

    rf_data = np.load(OUT_DIR / "region_fishers.npz", allow_pickle=True)
    assump = json.loads((OUT_DIR / "survey_assumptions.json").read_text())
    l_eff = rf_data["l_eff"]

    # Build extended regional Fisher matrices with (w0, wa) appended
    ext_regions = {}
    for rname, (src, lens) in region_tracers.items():
        pnames = list(rf_data[f"{rname}__param_names"])
        J_lcdm = rf_data[f"{rname}__jacobian"]
        cov = rf_data[f"{rname}__cov_tot"]
        pmeta = list(rf_data[f"{rname}__pair_meta"])
        cl_cloe = rf_data[f"{rname}__cl_fid"]

        cl_camb_fid = _limber_cl_for_region(bg_fid, src, lens, pmeta, l_eff)
        cl_w0p = _limber_cl_for_region(bg_w0p, src, lens, pmeta, l_eff)
        cl_w0m = _limber_cl_for_region(bg_w0m, src, lens, pmeta, l_eff)
        cl_wap = _limber_cl_for_region(bg_wap, src, lens, pmeta, l_eff)
        cl_wam = _limber_cl_for_region(bg_wam, src, lens, pmeta, l_eff)

        # Match normalization via fractional derivative * cl_cloe to eliminate any tiny CAMB/CLOE offset
        dcl_dw0 = ((cl_w0p - cl_w0m) / (2.0 * dw0)) * np.where(
            np.abs(cl_camb_fid) > 1e-30, cl_cloe / np.where(np.abs(cl_camb_fid) > 1e-30, cl_camb_fid, 1.0), 1.0
        )
        dcl_dwa = ((cl_wap - cl_wam) / (2.0 * dwa)) * np.where(
            np.abs(cl_camb_fid) > 1e-30, cl_cloe / np.where(np.abs(cl_camb_fid) > 1e-30, cl_camb_fid, 1.0), 1.0
        )

        J_ext = np.column_stack([J_lcdm, dcl_dw0, dcl_dwa])
        L_chol = np.linalg.cholesky(cov)
        wJ = np.linalg.solve(L_chol, J_ext)
        F_ext = 0.5 * (wJ.T @ wJ + (wJ.T @ wJ).T)
        ext_regions[rname] = {
            "param_names": pnames + ["w0", "wa"],
            "fisher": F_ext,
            "area_deg2": float(rf_data[f"{rname}__area"][0]),
        }

    # Reconstruct nuisance priors from survey_assumptions.json
    def _nuisance_prior(pname: str) -> float | None:
        if pname in PRIOR_SIGMA:
            return PRIOR_SIGMA[pname]
        if "__bias_" in pname:
            return (3.0 - 0.5) / np.sqrt(12.0)
        if "__delta_z_G_" in pname:
            if pname.startswith("des_ml__"):
                return 0.007
            if pname.startswith("des_lsxml__"):
                idx = int(pname.split("_")[-1])
                return 0.008 if idx < 5 else 0.007
            return 0.008
        if "__mag_slope_" in pname:
            if pname.startswith("des_ml__"):
                idx = int(pname.split("_")[-1])
                return float(assump["surveys"]["des_maglim"]["sigma_s_mag"][idx])
            if pname.startswith("des_lsxml__"):
                idx = int(pname.split("_")[-1])
                if idx < 5:
                    return 0.2
                return float(assump["surveys"]["des_maglim"]["sigma_s_mag"][idx - 4])
            return 0.2
        if "__delta_z_L_" in pname or "__m_" in pname:
            pre, rest = pname.split("__", 1)
            idx = int(rest.split("_")[-1])
            smap = {"u": "unions", "des": "des_sources", "dec_n": "decade_ngc", "dec_s": "decade_sgc"}
            field = "sigma_dz" if rest.startswith("delta_z_L_") else "sigma_m"
            return float(assump["surveys"][smap[pre]][field][idx])
        return None

    def _combine(rnames: list[str], label: str, extra_priors: dict[str, float] | None = None) -> dict:
        all_p = []
        seen = set()
        for rn in rnames:
            for p in ext_regions[rn]["param_names"]:
                if p not in seen:
                    all_p.append(p)
                    seen.add(p)
        pidx = {p: i for i, p in enumerate(all_p)}
        F = np.zeros((len(all_p), len(all_p)), dtype=float)
        for rn in rnames:
            idx = [pidx[p] for p in ext_regions[rn]["param_names"]]
            F[np.ix_(idx, idx)] += ext_regions[rn]["fisher"]
        for p in all_p:
            sig = _nuisance_prior(p)
            if sig is not None and sig > 0:
                F[pidx[p], pidx[p]] += 1.0 / (sig**2)
        if extra_priors:
            for p, sig in extra_priors.items():
                if p in pidx:
                    F[pidx[p], pidx[p]] += 1.0 / (sig**2)

        cov = np.linalg.inv(F)
        cov = 0.5 * (cov + cov.T)
        iw0, iwa = pidx["w0"], pidx["wa"]
        cov_w = cov[np.ix_([iw0, iwa], [iw0, iwa])]
        fom_de = float(1.0 / np.sqrt(np.linalg.det(cov_w)))
        # Pivot w_p uncertainty
        sig_w0 = float(np.sqrt(cov_w[0, 0]))
        sig_wa = float(np.sqrt(cov_w[1, 1]))
        cov_w0wa = float(cov_w[0, 1])
        a_p = 1.0 + cov_w0wa / max(cov_w[1, 1], 1e-12)
        z_p = (1.0 / a_p - 1.0) if a_p > 0.1 else 0.0
        sig_wp = float(np.sqrt(max(cov_w[0, 0] - cov_w0wa**2 / cov_w[1, 1], 1e-12)))
        return {
            "label": label,
            "area_deg2": round(sum(ext_regions[rn]["area_deg2"] for rn in rnames), 1),
            "sigma_w0": round(sig_w0, 4),
            "sigma_wa": round(sig_wa, 4),
            "sigma_wp": round(sig_wp, 4),
            "z_pivot": round(float(z_p), 3),
            "corr_w0_wa": round(cov_w0wa / (sig_w0 * sig_wa), 4),
            "cov_w0_wa": cov_w.tolist(),
            "FoM_DETF": round(fom_de, 2),
        }

    # Also evaluate with a modest Planck-like (omch2, h, n_s, logA) external prior for context
    # (representative Planck 2018 compressed widths on early-universe parameters)
    planck_prior = {"omch2": 0.0012, "ombh2": 0.00015, "n_s": 0.0042, "logA": 0.014}

    results = {
        "standalone": {
            "unions_lsx": _combine(["unions_lsx", "unions_outer_shear"], "UNIONS v2 + LSx 3x2pt"),
            "des_3x2": _combine(["des_3x2_maglim"], "DES Y6 3x2pt (MagLim++)"),
            "des_lsx": _combine(["des_lsx_3x2"], "DES Y6 + LSx 3x2pt"),
            "unions_des_lsx": _combine(["unions_lsx", "unions_outer_shear", "des_lsx_3x2"], "UNIONS + DES + LSx"),
            "full_3x2": _combine(
                ["unions_lsx", "unions_outer_shear", "des_lsx_3x2", "dec_ngc_indep_lsx", "dec_sgc_indep_lsx"],
                "UNIONS + DES + DECADE + LSx",
            ),
        },
        "with_planck_early_prior": {
            "unions_lsx": _combine(["unions_lsx", "unions_outer_shear"], "UNIONS v2 + LSx + CMB prior", planck_prior),
            "des_3x2": _combine(["des_3x2_maglim"], "DES Y6 3x2pt + CMB prior", planck_prior),
            "des_lsx": _combine(["des_lsx_3x2"], "DES Y6 + LSx + CMB prior", planck_prior),
            "unions_des_lsx": _combine(["unions_lsx", "unions_outer_shear", "des_lsx_3x2"], "UNIONS + DES + LSx + CMB prior", planck_prior),
            "full_3x2": _combine(
                ["unions_lsx", "unions_outer_shear", "des_lsx_3x2", "dec_ngc_indep_lsx", "dec_sgc_indep_lsx"],
                "UNIONS + DES + DECADE + LSx + CMB prior",
                planck_prior,
            ),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    for mode in ("standalone", "with_planck_early_prior"):
        print(f"\n=== w0-wa ({mode}) ===", flush=True)
        for k, v in results[mode].items():
            print(
                f"  {k:18s}: s(w0)={v['sigma_w0']:.3f}, s(wa)={v['sigma_wa']:.3f}, "
                f"s(wp)={v['sigma_wp']:.3f} (zp={v['z_pivot']:.2f}), DETF FoM={v['FoM_DETF']:.1f}",
                flush=True,
            )

    (OUT_DIR / "w0wa_forecasts.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_DIR / 'w0wa_forecasts.json'} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
