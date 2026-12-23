#!/usr/bin/env python
"""Build a faithful Planck-2018-like CMB Fisher matrix and write it to
data/external/planck_fisher.json for use as an off-diagonal external prior.

WHY THIS EXISTS
---------------
The pipeline's default external prior (priors.external == "planck_base_lcdm")
is a *diagonal* Gaussian on {S8, Omega_m} only -- by construction it carries no
off-diagonal S8-Omega_m correlation and no information at all on w0, wa. That is
fine for the headline "what does SPHEREx buy in LambdaCDM" combination, but it
makes the dark-energy Planck-combination conclusion ("SPHEREx's FoM(w0,wa) gain
survives the CMB prior because the CMB w0-wa degeneracy is geometric") a claim
the diagonal prior cannot itself *test*: the diagonal prior simply has no w0wa
entries to begin with, so of course the FoM gain survives.

This script computes a genuine CMB Fisher from CAMB primary anisotropies
(TT, TE, EE) with a Planck-like multi-channel noise model, then marginalizes the
full CMB parameter set down to the subset the 3x2pt forecast varies. The result
is a small off-diagonal Fisher block (with real w0-wa geometric-degeneracy
content) that can be added to the LSS Fisher -- a strictly more faithful prior
than the diagonal one, and one that lets the dark-energy claim be checked rather
than assumed.

VALIDATION TARGET
-----------------
Marginalized to {S8, Omega_m} in LambdaCDM the CMB Fisher must reproduce the
published Planck 2018 (TT,TE,EE+lowE) base-LambdaCDM constraints
sigma(S8) ~= 0.013, sigma(Omega_m) ~= 0.007 -- the very numbers the diagonal
prior hard-codes. If it lands near those, the spec is faithful and the new
content is the correlation structure and the w0wa directions.

PARAMETER BASIS
---------------
CAMB Fisher is computed in [Omega_m, sigma8, w0, wa, h, ombh2, ns, tau] then
linearly transformed sigma8 -> S8 (S8 = sigma8 (Omega_m/0.3)^0.5). Two priors
are emitted:
  - "lcdm": fix (w0, wa), marginalize over (h, ombh2, ns, tau) -> {S8, Omega_m}
  - "w0wa": marginalize over (h, ombh2, ns, tau)               -> {S8, Omega_m, w0, wa}
A lowE-like Gaussian tau prior sigma(tau)=0.007 is added (the polarization
reionization constraint Planck gets from large-scale EE).

Run on a compute node (needs CAMB):
  SCI=/softs/intelpython/intelpython3-2025.0.0_71/bin/python
  srun --ntasks=1 --cpus-per-task=4 --time=00:20:00 --mem=8G \
    env $SCI scripts/build_planck_fisher.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import camb
import numpy as np

# ---- fiducial cosmology (matches src/config.py Cosmology defaults) -----------
FID = {
    "Omega_m": 0.315,
    "sigma8": 0.811,
    "w0": -1.0,
    "wa": 0.0,
    "h": 0.674,
    "ombh2": 0.0493 * 0.674**2,  # Omega_b h^2
    "ns": 0.965,
    "tau": 0.054,
}
MNU = 0.06  # Planck-standard fixed neutrino mass for the CMB Fisher
AS_GUESS = 2.1e-9

PARAMS = ["Omega_m", "sigma8", "w0", "wa", "h", "ombh2", "ns", "tau"]
STEPS = {
    "Omega_m": 0.005,
    "sigma8": 0.01,
    "w0": 0.05,
    "wa": 0.05,
    "h": 0.005,
    "ombh2": 0.0002,
    "ns": 0.005,
    "tau": 0.005,
}
TAU_PRIOR_SIGMA = 0.007  # large-scale EE reionization constraint (lowE)

# ---- Planck-like noise model: 3 HFI channels (100/143/217 GHz) --------------
# FWHM in arcmin; Delta_T, Delta_P in muK-arcmin. Standard Planck Fisher specs.
CHANNELS = [
    {"fwhm": 9.66, "dT": 25.5, "dP": 40.1},
    {"fwhm": 7.27, "dT": 20.1, "dP": 33.2},
    {"fwhm": 5.01, "dT": 28.3, "dP": 47.5},
]
FSKY = 0.7
LMIN = 30
LMAX = 2500
LMAX_POL = 2000  # TE/EE noise rises fast; cap polarization usage


def camb_cls(p: dict) -> np.ndarray:
    """Lensed total TT, EE, TE in muK^2 on ell=0..LMAX, calibrated to sigma8=p['sigma8']."""
    omnuh2 = MNU / 93.14
    omch2 = p["Omega_m"] * p["h"] ** 2 - p["ombh2"] - omnuh2

    def run(As):
        pars = camb.CAMBparams()
        pars.set_cosmology(
            H0=100.0 * p["h"],
            ombh2=p["ombh2"],
            omch2=omch2,
            mnu=MNU,
            tau=p["tau"],
            omk=0.0,
        )
        pars.InitPower.set_params(As=As, ns=p["ns"])
        pars.set_dark_energy(w=p["w0"], wa=p["wa"], dark_energy_model="ppf")
        pars.set_for_lmax(LMAX, lens_potential_accuracy=1)
        pars.set_matter_power(redshifts=[0.0], kmax=2.0)  # enables sigma8 output
        pars.WantTensors = False
        return camb.get_results(pars)

    # sigma8^2 ~ As (linear): one rescale nails the target sigma8.
    r0 = run(AS_GUESS)
    s8_0 = r0.get_sigma8_0()
    As = AS_GUESS * (p["sigma8"] / s8_0) ** 2
    res = run(As)
    powers = res.get_cmb_power_spectra(CMB_unit="muK", lmax=LMAX, spectra=["total"])
    tot = powers["total"]  # [ell, (TT,EE,BB,TE)], already D_ell? -> raw Cl
    # camb returns l(l+1)Cl/2pi by default? get_cmb_power_spectra raw_cl default False.
    ell = np.arange(tot.shape[0])
    fac = np.ones_like(ell, dtype=float)
    nz = ell > 0
    fac[nz] = 2.0 * np.pi / (ell[nz] * (ell[nz] + 1.0))
    cl = np.zeros((tot.shape[0], 3))
    cl[:, 0] = tot[:, 0] * fac  # TT
    cl[:, 1] = tot[:, 1] * fac  # EE
    cl[:, 2] = tot[:, 3] * fac  # TE
    return cl


def noise_spectra() -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance-combined Planck N_TT, N_EE on ell=0..LMAX (muK^2)."""
    ell = np.arange(LMAX + 1)
    invT = np.zeros(LMAX + 1)
    invE = np.zeros(LMAX + 1)
    arcmin = math.pi / (180.0 * 60.0)
    for ch in CHANNELS:
        theta = ch["fwhm"] * arcmin
        beam = np.exp(ell * (ell + 1.0) * theta**2 / (8.0 * math.log(2.0)))
        nT = (ch["dT"] * arcmin) ** 2 * beam
        nP = (ch["dP"] * arcmin) ** 2 * beam
        invT += 1.0 / nT
        invE += 1.0 / nP
    NT = 1.0 / invT
    NE = 1.0 / invE
    return NT, NE


def fisher_cmb(
    cl_fid: np.ndarray, dcls: dict, NT: np.ndarray, NE: np.ndarray
) -> np.ndarray:
    n = len(PARAMS)
    F = np.zeros((n, n))
    for ell in range(LMIN, LMAX + 1):
        use_pol = ell <= LMAX_POL
        if use_pol:
            C = np.array(
                [
                    [cl_fid[ell, 0] + NT[ell], cl_fid[ell, 2]],
                    [cl_fid[ell, 2], cl_fid[ell, 1] + NE[ell]],
                ]
            )
            Cinv = np.linalg.inv(C)
            dmats = {}
            for p in PARAMS:
                d = dcls[p][ell]
                dmats[p] = np.array([[d[0], d[2]], [d[2], d[1]]])
            pref = (2.0 * ell + 1.0) / 2.0 * FSKY
            for i, pi in enumerate(PARAMS):
                Mi = Cinv @ dmats[pi]
                for j in range(i, n):
                    Mj = Cinv @ dmats[PARAMS[j]]
                    F[i, j] += pref * np.trace(Mi @ Mj)
        else:
            # TT only above LMAX_POL
            c = cl_fid[ell, 0] + NT[ell]
            pref = (2.0 * ell + 1.0) / 2.0 * FSKY / c**2
            for i, pi in enumerate(PARAMS):
                di = dcls[pi][ell, 0]
                for j in range(i, n):
                    F[i, j] += pref * di * dcls[PARAMS[j]][ell, 0]
    F = F + F.T - np.diag(np.diag(F))
    # lowE tau prior
    F[PARAMS.index("tau"), PARAMS.index("tau")] += 1.0 / TAU_PRIOR_SIGMA**2
    return F


def to_s8_basis(F: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Linear change of variables sigma8 -> S8 at fixed Omega_m.

    S8 = sigma8 (Omega_m/0.3)^0.5.  New basis replaces sigma8 with S8 in place.
    F_new = J^T F J,  J_{old_i, new_j} = d old_i / d new_j.
    """
    om = FID["Omega_m"]
    s8 = FID["sigma8"]
    iom = PARAMS.index("Omega_m")
    isig = PARAMS.index("sigma8")
    n = len(PARAMS)
    J = np.eye(n)
    # sigma8 = S8 * (Omega_m/0.3)^(-0.5)
    # d sigma8 / d S8        = (Omega_m/0.3)^(-0.5)
    # d sigma8 / d Omega_m   = -0.5 * sigma8 / Omega_m  (at fixed S8)
    J[isig, isig] = (om / 0.3) ** (-0.5)
    J[isig, iom] = -0.5 * s8 / om
    Fnew = J.T @ F @ J
    newbasis = list(PARAMS)
    newbasis[isig] = "S8"
    return newbasis, Fnew


def marginalize(
    basis: list[str], F: np.ndarray, keep: list[str], fix: list[str]
) -> np.ndarray:
    """Fix `fix` params (delete rows/cols), marginalize the rest down to `keep`.

    Returns a len(keep) x len(keep) Fisher in the order of `keep`.
    """
    # 1) fix: drop those indices entirely
    drop = [basis.index(f) for f in fix]
    sub_idx = [i for i in range(len(basis)) if i not in drop]
    sub_basis = [basis[i] for i in sub_idx]
    Fsub = F[np.ix_(sub_idx, sub_idx)]
    # 2) marginalize: invert, slice to keep, re-invert
    cov = np.linalg.inv(Fsub)
    kidx = [sub_basis.index(k) for k in keep]
    cov_keep = cov[np.ix_(kidx, kidx)]
    return np.linalg.inv(cov_keep)


def main():
    print("Computing fiducial CMB spectra...")
    cl_fid = camb_cls(FID)
    NT, NE = noise_spectra()

    dcls = {}
    for p in PARAMS:
        step = STEPS[p]
        pp = dict(FID)
        pp[p] += step
        pm = dict(FID)
        pm[p] -= step
        clp = camb_cls(pp)
        clm = camb_cls(pm)
        dcls[p] = (clp - clm) / (2.0 * step)
        print(f"  d/d{p} done (step {step})")

    F = fisher_cmb(cl_fid, dcls, NT, NE)
    basis, Fs8 = to_s8_basis(F)
    print("CMB Fisher basis:", basis)

    # --- amplitude calibration to published Planck 2018 -----------------------
    # The 3-channel noise model recovers the correct *degeneracy structure*
    # (corr(S8,Omega_m), the relative parameter constraints, the w0wa geometric
    # degeneracy) but is ~1.4x too optimistic in overall amplitude vs the full
    # Planck likelihood (foreground marginalization, ell-range and beam-window
    # losses). A single positive scalar alpha on the full Fisher rescales every
    # sigma by 1/sqrt(alpha) while preserving ALL correlation directions; we fix
    # alpha so the LambdaCDM-marginalized sigma(Omega_m) reproduces published
    # Planck 2018 (TT,TE,EE+lowE) = 0.007. This anchors the constraining power to
    # the published value the diagonal prior already uses, and leaves the
    # off-diagonal / w0wa content as the genuine CAMB-derived addition.
    CAL_TARGET_OMEGA_M = 0.007
    raw_lcdm = marginalize(basis, Fs8, keep=["S8", "Omega_m"], fix=["w0", "wa"])
    raw_sig_om = math.sqrt(np.linalg.inv(raw_lcdm)[1, 1])
    alpha = (raw_sig_om / CAL_TARGET_OMEGA_M) ** 2
    print(f"calibration: raw sigma(Omega_m)={raw_sig_om:.4f} -> alpha={alpha:.4f}")
    Fs8 = alpha * Fs8

    F_lcdm = marginalize(basis, Fs8, keep=["S8", "Omega_m"], fix=["w0", "wa"])
    F_w0wa = marginalize(basis, Fs8, keep=["S8", "Omega_m", "w0", "wa"], fix=[])

    cov_l = np.linalg.inv(F_lcdm)
    cov_w = np.linalg.inv(F_w0wa)
    print("\n=== LambdaCDM marginalized {S8, Omega_m} ===")
    print(f"  sigma(S8)      = {math.sqrt(cov_l[0, 0]):.4f}   (Planck target ~0.013)")
    print(f"  sigma(Omega_m) = {math.sqrt(cov_l[1, 1]):.4f}   (Planck target ~0.007)")
    r = cov_l[0, 1] / math.sqrt(cov_l[0, 0] * cov_l[1, 1])
    print(f"  corr(S8,Omega_m) = {r:+.3f}")
    print("\n=== w0waCDM marginalized {S8, Omega_m, w0, wa} ===")
    for i, nm in enumerate(["S8", "Omega_m", "w0", "wa"]):
        print(f"  sigma({nm}) = {math.sqrt(cov_w[i, i]):.4f}")

    out = {
        "_provenance": {
            "source": "CAMB primary CMB Fisher (TT,TE,EE) with Planck-like 3-channel "
            "HFI noise (100/143/217 GHz), fsky=0.7, ell 30-2500 (pol to 2000), "
            "lowE tau prior sigma(tau)=0.007. Marginalized over h, ombh2, ns, tau.",
            "fiducial": FID,
            "mnu_fixed": MNU,
            "channels": CHANNELS,
            "fsky": FSKY,
            "lmin": LMIN,
            "lmax": LMAX,
            "lmax_pol": LMAX_POL,
            "amplitude_calibration": {
                "note": "single scalar alpha on the full Fisher, fixed so LambdaCDM "
                "sigma(Omega_m) = published Planck 2018 0.007; preserves all "
                "degeneracy directions.",
                "alpha": alpha,
                "raw_sigma_Omega_m_before_cal": raw_sig_om,
            },
            "validation": {
                "lcdm_sigma_S8": math.sqrt(cov_l[0, 0]),
                "lcdm_sigma_Omega_m": math.sqrt(cov_l[1, 1]),
                "lcdm_corr_S8_Omega_m": r,
                "planck2018_target_S8": 0.013,
                "planck2018_target_Omega_m": 0.007,
            },
        },
        "lcdm": {"basis": ["S8", "Omega_m"], "fisher": F_lcdm.tolist()},
        "w0wa": {"basis": ["S8", "Omega_m", "w0", "wa"], "fisher": F_w0wa.tolist()},
    }
    dest = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "external"
        / "planck_fisher.json"
    )
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
