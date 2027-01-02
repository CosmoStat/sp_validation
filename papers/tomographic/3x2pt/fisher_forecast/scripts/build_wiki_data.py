#!/usr/bin/env python3
"""Generate documentation/assets/wiki_data.js for the project wiki.

Reads the committed tomographic n(z) tables (data/nz/*.json) and the
materialized config-driven forecast results (results/baseline/*/forecast.json),
and emits a compact JS data object the wiki's Plotly charts consume. Pure stdlib.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NZ = ROOT / "data" / "nz"
RES = ROOT / "results" / "baseline"
OUT = ROOT / "documentation" / "assets" / "wiki_data.js"


def load(path):
    return json.loads(Path(path).read_text())


def thin(values, nd=5):
    return [round(v, nd) for v in values]


def nz_group(table):
    return {
        "z": thin(table["z"]),
        "label": table["label"],
        "n_eff": table["n_eff_total_arcmin2"],
        "sigma_e": table.get("sigma_e_total"),
        "curves": [
            {
                "name": b["name"],
                "nz": thin(b["nz"]),
                "frac": b["frac"],
                "mean_z": b["mean_z"],
                "sigma_e": b.get("sigma_e"),
                "bias": b.get("bias"),
            }
            for b in table["bins"]
        ],
    }


source = load(NZ / "source_unions_desy6_4bin.json")
lens4 = load(NZ / "lens_spherex_unions_r205_4bin.json")
lens6 = load(NZ / "lens_spherex_unions_r205_6bin.json")

# stacked source mean z (sanity / display)
zs, stack = source["z"], [0.0] * len(source["z"])
for b in source["bins"]:
    stack = [s + b["frac"] * v for s, v in zip(stack, b["nz"])]
area = sum(
    0.5 * (stack[i] + stack[i + 1]) * (zs[i + 1] - zs[i]) for i in range(len(zs) - 1)
)
mean_stacked = (
    sum(
        0.5 * (zs[i] * stack[i] + zs[i + 1] * stack[i + 1]) * (zs[i + 1] - zs[i])
        for i in range(len(zs) - 1)
    )
    / area
)

# ---- forecast comparison ----
# Two tables, same four rows. The UNIONS rows are read from our own Fisher runs
# (no external prior); the DES-Y6 and KiDS-Legacy rows are published constraints
# quoted verbatim. None of the four uses a Planck prior. A "cell" carries a
# forecast 1sigma error (sig only) or a published central value with its 1sigma
# error (val + sig, or asymmetric hi/lo); a null cell means the survey did not
# constrain that parameter and renders as "—".


def forecast_cells(key, params):
    """1sigma errors from one of our forecast.json runs, keyed by parameter."""
    d = load(RES / key / "forecast.json")
    cells = {p: {"sig": round(d["sigmas"][p], 5)} for p in params if p in d["sigmas"]}
    return cells, (round(d["fom_w0_wa"], 2) if d.get("fom_w0_wa") else None)


def forecast_row(label, key, params, tag=None):
    """A row produced by our own pipeline. `tag` overrides the source note."""
    cells, fom = forecast_cells(key, params)
    note = tag
    if fom:
        note = f"{tag} · w₀–wₐ FoM = {fom}" if tag else f"w₀–wₐ FoM = {fom}"
    return {"label": label, "kind": "forecast", "cells": cells, "note": note}


# Published comparison rows (no external prior on any).
#
# Provenance / verification (checked against the paper abstracts, 2026-06-05):
#   DES-Y6 3x2pt (arXiv:2601.14559) abstract quotes, LCDM:
#       S8 = 0.789 +/- 0.012,  Omega_m = 0.333 +0.023/-0.028.
#     The dark-energy extension the abstract reports is *single-w* wCDM (not
#     w0waCDM): S8 = 0.782 +0.021/-0.020, Omega_m = 0.325 +0.032/-0.035,
#     w = -1.12 +0.26/-0.20.  Hence the w0wa table flags this row "single-w
#     wCDM (no wa)" and leaves wa null.
#   KiDS-Legacy cosmic shear (arXiv:2503.19441, Wright+2025) abstract quotes:
#       S8 = 0.815 +0.016/-0.021,  with S8 == sigma8 * sqrt(Omega_m/0.3).
#     (Their secondary Sigma8 = 0.821 +0.014/-0.016 uses a fitted alpha=0.58;
#      we compare against the standard-alpha S8 only.)  Cosmic shear gives no
#     dark-energy constraint -> w0wa row flagged "LCDM only".
#   Our forecasts use the SAME S8 definition (alpha=0.5): forecast.py:58 sets
#   sigma8 = S8 / sqrt(Omega_m/0.30), so our sigma(S8) is directly comparable
#   to both published values with no rescaling.
#   KiDS background marginalization (apples-to-apples, arXiv:2503.19441 Table 3):
#     KiDS-Legacy samples FIVE flat-prior cosmological params -- S8[0.5,1.0],
#     Omega_c h^2[0.051,0.255], Omega_b h^2[0.019,0.026], n_s[0.84,1.10],
#     h[0.64,0.82] -- and FIXES Omega_K=0, w0=-1, wa=0, Sum m_nu=0.06 eV. So
#     kidslike_lcdm now floats [S8, Omega_m, h, n_s, Omega_b] (NOT m_nu -- the
#     key difference from DES-Y6, which floats it) with the omega_c/omega_b
#     ranges translated to our Omega_m/Omega_b at fiducial h=0.674. For
#     shear-only this is largely prior-dominated (sigma(h),sigma(Omega_b) ~ their
#     prior widths), so sigma(S8) only loosens 0.0184 -> 0.0197 (still in band).
#
# FULL-COSMOLOGY MARGINALIZATION (the Omega_m fidelity fix):
#   DES-Y6 Table III (arXiv:2601.14559) samples the background/shape parameters
#   over flat priors: Omega_m[0.1,0.6], As*1e9[0.5,5], h[0.58,0.8], ns[0.93,1.00],
#   Omega_b[0.03,0.07], m_nu[eV][0.06,0.6] (and w[-2,-1/3] in wCDM). Table IV
#   shows the 3x2pt data leaves h, ns, m_nu UNCONSTRAINED (dashes) and Omega_b
#   only mildly (4.58 +0.75/-0.93 x1e-2). A faithful reproduction must FLOAT them:
#   desy6like_lcdm now varies [S8, Omega_m, h, ns, Omega_b, m_nu] with those flat
#   priors (forecast.py applies sigma=(max-min)/sqrt(12), the top-hat variance).
#   This is the Omega_m fix -- fixing the background collapsed sigma(Omega_m) to
#   0.0074 (~3.4x too tight) while S8 (insulated) still matched; floating it opens
#   sigma(Omega_m) to ~0.0167 (harmonic); the faithful real-space + full-cov run
#   lands 0.0220 (~12% below published 0.025). The Fisher-vs-MCMC part of that
#   residual is now MEASURED, not asserted (src/mcmc_crosscheck.py): an emcee
#   cross-check gives sigma_MCMC/sigma_Fisher = 1.10 (S8) / 1.04 (Omega_m) in the
#   cosmology subspace -- a modest few-to-ten-percent term that helps Omega_m but
#   points the wrong way for the already-high S8 (so S8's overshoot is the simpler
#   systematics/cut freedom). See DATA["fisher_vs_mcmc"].
#
# DES-Y6 survey setup traced to the paper BODY (arXiv:2601.14559, 2026-06-05):
#   - Table II source sample: 4 METADETECTION bins, mean-z [0.414,0.538,0.846,
#     1.157], n_eff [2.05,2.10,2.14,2.32] arcmin^-2, sigma_e [0.265,0.287,0.282,
#     0.347]; union n_eff=8.29, union sigma_e=0.289 (encoded in build_nz.py
#     DES_Y6, per-bin values verbatim).
#   - Table II lens sample: 6 disjoint MagLim++ zDNF bins, mean-z [0.306,0.435,
#     0.624,0.778,0.903,1.011], n_gal [0.128,0.092,0.097,0.123,0.096,0.097]
#     arcmin^-2 (all-bin 0.633). The FIDUCIAL 3x2pt EXCLUDES bin 2 (z~0.435) for
#     internal consistency (Section IV H), leaving 602 data points and retained
#     n_gal=0.541 -> build_nz.py MAGLIM keeps bins 1,3,4,5,6.
#   - Area: "roughly 4,300 deg^2" for the 3x2pt (summary); Y6 Gold spans 4,923
#     deg^2 before the common lens/source mask -> configs use 4300 deg^2.
#   - Scale cuts (Section IV C): for the LINEAR galaxy-bias case the published
#     cuts are 9 Mpc/h for w(theta) and 6 Mpc/h for gamma_t(theta) -- matched
#     verbatim by config rmin_pp=9.0, rmin_ps=6.0. For xi_pm the cut is NOT a
#     physical R_min but a [Delta chi^2]max=5 baryon/nonlinear criterion that
#     "maps into concrete theta_min values per bin-pair (with smallest theta_min
#     ~ 3' in our case)", distinct for xi_+ vs xi_-. The real-space path now
#     captures the dominant +/- ASYMMETRY via the DES-Y3 first-Bessel-zero scale
#     cut (arXiv:2203.07128): xi_+ keeps theta_min = rmin_ss/chi (rmin_ss=2.8
#     Mpc/h) and xi_- is cut at theta_min larger by j_{4,1}/j_{0,1}=3.1555
#     (scale_cuts.xim_theta_min_ratio), because xi_- carries higher-ell
#     information than xi_+ at the same angle. The paper notes the nonlinear-bias
#     FIDUCIAL pushes w/gamma_t down to 4 Mpc/h yet reaches "nearly equal final
#     precision" to the linear-bias 9/6 case -- so our linear-bias 9/6 forecast
#     is a fair comparison to the published fiducial sigma(S8).
#   - Remaining DES-Y6 approximations (documented): Gaussian n(z) shapes (the
#     true MagLim++/source n(z) are not reproduced), a linear bias 1.2+0.6 z,
#     and the per-bin-pair DETAIL of the xi_pm Delta-chi^2 theta_min (the +/-
#     split is now applied; the literal per-pair table lives in [Y6MODEL]).
DES_Y6 = "https://arxiv.org/abs/2601.14559"  # DES Y6 3x2pt cosmology
KIDS_LEGACY = "https://arxiv.org/abs/2503.19441"  # KiDS-Legacy cosmic shear

comparison = {
    # LCDM: S8 errors here are directly comparable across all rows.
    "lcdm": {
        "params": ["S8", "Omega_m"],
        "rows": [
            forecast_row(
                "UNIONS 3×2pt — 1 lens bin", "unions1bin_lcdm", ["S8", "Omega_m"]
            ),
            forecast_row(
                "UNIONS 3×2pt — 4 lens bins", "lcdm_no_prior", ["S8", "Omega_m"]
            ),
            forecast_row(
                "UNIONS 3×2pt — 6 lens bins", "lcdm_lens6_no_prior", ["S8", "Omega_m"]
            ),
            forecast_row(
                "DES-Y6-like 3×2pt",
                "desy6like_lcdm",
                ["S8", "Omega_m"],
                tag="this work · approx.",
            ),
            {
                "label": "DES-Y6 3×2pt (published)",
                "kind": "published",
                "ref": "arXiv:2601.14559",
                "url": DES_Y6,
                "cells": {
                    "S8": {"val": 0.789, "sig": 0.012},
                    "Omega_m": {"val": 0.333, "hi": 0.023, "lo": 0.028},
                },
            },
            forecast_row(
                "KiDS-Legacy-like cosmic shear",
                "kidslike_lcdm",
                ["S8", "Omega_m"],
                tag="this work · approx.",
            ),
            {
                "label": "KiDS-Legacy cosmic shear (published)",
                "kind": "published",
                "ref": "arXiv:2503.19441",
                "url": KIDS_LEGACY,
                "note": "shear only",
                "cells": {
                    "S8": {"val": 0.815, "hi": 0.016, "lo": 0.021},
                    "Omega_m": None,
                },
            },
        ],
    },
    # w0waCDM: only our UNIONS runs marginalize w0 and wa; the published rows are
    # quoted in the parameter space each survey actually used (flagged per row).
    "w0wa": {
        "params": ["S8", "Omega_m", "w0", "wa"],
        "rows": [
            forecast_row(
                "UNIONS 3×2pt — 1 lens bin",
                "unions1bin_w0wa",
                ["S8", "Omega_m", "w0", "wa"],
            ),
            forecast_row(
                "UNIONS 3×2pt — 4 lens bins",
                "fiducial_no_prior",
                ["S8", "Omega_m", "w0", "wa"],
            ),
            forecast_row(
                "UNIONS 3×2pt — 6 lens bins",
                "w0wa_lens6_no_prior",
                ["S8", "Omega_m", "w0", "wa"],
            ),
            forecast_row(
                "DES-Y6-like 3×2pt",
                "desy6like_wcdm",
                ["S8", "Omega_m", "w0"],
                tag="this work · approx.",
            ),
            {
                "label": "DES-Y6 3×2pt (published)",
                "kind": "published",
                "ref": "arXiv:2601.14559",
                "url": DES_Y6,
                "note": "single-w wCDM (no wₐ)",
                "cells": {
                    "S8": {"val": 0.782, "hi": 0.021, "lo": 0.020},
                    "Omega_m": {"val": 0.325, "hi": 0.032, "lo": 0.035},
                    "w0": {"val": -1.12, "hi": 0.26, "lo": 0.20},
                    "wa": None,
                },
            },
            forecast_row(
                "KiDS-Legacy-like cosmic shear",
                "kidslike_w0wa",
                ["S8", "Omega_m", "w0", "wa"],
                tag="this work · approx.",
            ),
            {
                "label": "KiDS-Legacy cosmic shear (published)",
                "kind": "published",
                "ref": "arXiv:2503.19441",
                "url": KIDS_LEGACY,
                "note": "ΛCDM only — no dark-energy constraint",
                "cells": {
                    "S8": {"val": 0.815, "hi": 0.016, "lo": 0.021},
                    "Omega_m": None,
                    "w0": None,
                    "wa": None,
                },
            },
        ],
    },
}


# ---- Fisher-vs-MCMC cross-check (the DES-Y6 residual's non-Gaussian term, MEASURED) ----
# src/mcmc_crosscheck.py samples the full fixed-fiducial-covariance Gaussian
# likelihood over the cosmological parameters with emcee (nuisances held at
# fiducial), and compares the marginalized sigma to a Fisher built the SAME way.
# The ratio sigma_MCMC/sigma_Fisher is the Fisher-linearization (non-Gaussian)
# correction in the cosmology subspace -- converting the long-asserted
# "Fisher-vs-MCMC offset" term of the DES-Y6 residual into a number. Reads the
# (gitignored) mcmc_crosscheck.json; the emitted block is the committed record.
def fisher_vs_mcmc_block():
    out = {}
    for cfgname in ("desy6like_lcdm", "desy6like_wcdm"):
        p = RES / cfgname / "mcmc" / "mcmc_crosscheck.json"
        if not p.exists():
            continue
        d = load(p)
        out[cfgname] = {
            "params": d["params"],
            "fisher_sigma": {k: round(v, 5) for k, v in d["fisher_sigma"].items()},
            "mcmc_sigma": {k: round(v, 5) for k, v in d["mcmc_sigma"].items()},
            "ratio": {
                k: (round(v, 3) if v is not None else None)
                for k, v in d["ratio_mcmc_over_fisher"].items()
            },
            "n_data_points": d["n_data_points"],
            "covariance_model": d["covariance_model"],
            "walkers": d["sampler"]["walkers"],
            "steps": d["sampler"]["steps"],
            "n_samples": d["sampler"]["n_samples"],
            "acceptance": round(d["sampler"]["acceptance_fraction"], 3),
            "autocorr_max": (
                round(max(d["sampler"]["autocorr_time"]), 1)
                if d["sampler"].get("autocorr_time")
                else None
            ),
        }
    return out


fisher_vs_mcmc = fisher_vs_mcmc_block()

# ---- UNIONS survey-design exploration: source-density (n_eff) sweep ----
# Once the reproductions are faithful, the frontier is "what can UNIONS reach if
# the survey were specified differently?". The lens-binning lever (1/4/6 bins)
# already lives in the comparison tables; this sweep varies the SOURCE effective
# density n_eff — UNIONS's defining weak-lensing depth choice — holding everything
# else at the no-prior LCDM baseline (4 SPHEREx lens bins, full 26-param
# systematics, full Gaussian+SSC+cNG covariance, no external prior). Each point
# reads sigma(S8) from its own forecast.json; the fiducial n_eff=4.96 point is the
# headline lcdm_no_prior run (UNIONS-3500 measured density).
NEFF_SWEEP = [
    (3.0, "unions_neff3_lcdm"),
    (4.96, "lcdm_no_prior"),  # fiducial UNIONS-3500 density
    (7.0, "unions_neff7_lcdm"),
    (10.0, "unions_neff10_lcdm"),
]


def neff_sweep_points():
    pts = []
    for n_eff, key in NEFF_SWEEP:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        pts.append(
            {
                "n_eff": n_eff,
                "S8": round(d["sigmas"]["S8"], 5),
                "Omega_m": round(d["sigmas"]["Omega_m"], 5),
                "fiducial": abs(n_eff - 4.96) < 1e-6,
            }
        )
    return pts


# ---- UNIONS SOURCE tomographic-binning sweep ----
# The lens-binning lever (1/4/6 SPHEREx bins) asks how finely to split the LENS
# sample; the symmetric question is how finely to split the UNIONS SOURCE (weak-
# lensing) sample that drives cosmic shear, and hence S8. This sweep splits the
# SAME stacked source n(z) into N equal-n_eff bins (total n_eff/sigma_e fixed),
# isolating the NUMBER of source bins; the N=4 member is the in-family reference
# (sharp equal-area cuts, overlap-free) — NOT the DES-Y6-overlap 4-bin baseline,
# so this family is internally consistent. LCDM points give the S8 story; the
# w0wa endpoints give the dark-energy trend. More tomographic bins resolve the
# lensing kernel's redshift evolution -> tighter S8 with diminishing returns.
SRCBIN_SWEEP_LCDM = [
    (2, "unions_src2bin_lcdm"),
    (3, "unions_src3bin_lcdm"),
    (4, "unions_src4bin_lcdm"),
    (6, "unions_src6bin_lcdm"),
]
SRCBIN_SWEEP_W0WA = {
    2: "unions_src2bin_w0wa",
    4: "unions_src4bin_w0wa",
    6: "unions_src6bin_w0wa",
}


def srcbin_sweep_points():
    pts = []
    for nb, key in SRCBIN_SWEEP_LCDM:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        wf = RES / SRCBIN_SWEEP_W0WA.get(nb, "") / "forecast.json"
        fom = None
        if wf.exists():
            fom = load(wf).get("fom_w0_wa")
        pts.append(
            {
                "n_bins": nb,
                "S8": round(d["sigmas"]["S8"], 5),
                "Omega_m": round(d["sigmas"]["Omega_m"], 5),
                "fom_s8_omega_m": round(d.get("fom_s8_omega_m", 0), 0),
                "fom_w0_wa": round(fom, 3) if fom else None,
                "reference": nb == 4,
            }
        )
    return pts


# ---- UNIONS survey-design exploration: survey-area (footprint) sweep ----
# The source-density sweep flattened fast (sigma(S8) is not shape-noise-limited
# past fiducial depth), which points at footprint as the higher-leverage knob.
# This sweep grows/shrinks the survey AREA at clean multiples of the fiducial
# 4900 deg^2, holding everything else at the no-prior LCDM baseline. The science
# question: in the Gaussian-covariance limit sigma scales as 1/sqrt(area), but
# the super-sample (SSC) term carries its own area dependence, so the realized
# gain is sub-sqrt(area). Each point reads its own forecast.json; the fiducial
# 4900 deg^2 point is the headline lcdm_no_prior run.
AREA_SWEEP = [
    (2450.0, "unions_area2450_lcdm"),  # 0.5x fiducial
    (4900.0, "lcdm_no_prior"),  # fiducial UNIONS footprint
    (7350.0, "unions_area7350_lcdm"),  # 1.5x fiducial
    (9800.0, "unions_area9800_lcdm"),  # 2x fiducial
]


def area_sweep_points():
    pts = []
    for area, key in AREA_SWEEP:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        pts.append(
            {
                "area": area,
                "S8": round(d["sigmas"]["S8"], 5),
                "Omega_m": round(d["sigmas"]["Omega_m"], 5),
                "fiducial": abs(area - 4900.0) < 1e-6,
            }
        )
    return pts


# ---- UNIONS area x depth interaction: do the two levers compete? ----
# The single-lever sweeps answer "how much does footprint buy?" and "how much
# does depth buy?" separately. The open question they leave is whether the two
# levers are INDEPENDENT (joint gain = product of single-lever gains) or COMPETE
# against a shared floor (e.g. both fighting the same SSC / systematics limit, so
# pushing both buys less than the product). This is the 2x2 corner study: the
# four (area, n_eff) corners {4900,9800} x {4.96,10}. Three corners already exist
# (baseline lcdm_no_prior, area-only unions_area9800_lcdm, depth-only
# unions_neff10_lcdm); the fourth pushes both at once. The "independent"
# prediction is base x area_factor x depth_factor; comparing it to the measured
# both-corner is the interaction test. Full Gaussian+SSC+cNG covariance on all four.
AREADEPTH_CORNERS = [
    # (area, n_eff, key, label)
    (4900.0, 4.96, "lcdm_no_prior", "baseline"),
    (9800.0, 4.96, "unions_area9800_lcdm", "2x area"),
    (4900.0, 10.0, "unions_neff10_lcdm", "2x depth"),
    (9800.0, 10.0, "unions_area9800_neff10_lcdm", "2x area x 2x depth"),
]


def areadepth_corners():
    base = None
    raw = []
    for area, n_eff, key, label in AREADEPTH_CORNERS:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        s8 = d["sigmas"]["S8"]
        raw.append(
            {
                "area": area,
                "n_eff": n_eff,
                "label": label,
                "S8": round(s8, 5),
                "Omega_m": round(d["sigmas"]["Omega_m"], 5),
                "fom": round(d["fom_s8_omega_m"], 0),
            }
        )
        if abs(area - 4900.0) < 1e-6 and abs(n_eff - 4.96) < 1e-6:
            base = s8
    if base is None or len(raw) < 4:
        return {"corners": raw}
    s8 = {(p["area"], p["n_eff"]): p["S8"] for p in raw}
    area_factor = s8[(9800.0, 4.96)] / base
    depth_factor = s8[(4900.0, 10.0)] / base
    both = s8[(9800.0, 10.0)]
    predicted = base * area_factor * depth_factor
    return {
        "corners": raw,
        "base_S8": round(base, 5),
        "area_factor": round(area_factor, 4),
        "depth_factor": round(depth_factor, 4),
        "both_factor": round(both / base, 4),
        "independent_prediction_S8": round(predicted, 5),
        "measured_both_S8": round(both, 5),
        # ~1.0 means the levers are separable (product rule holds exactly).
        "interaction_ratio": round(both / predicted, 4),
    }


# ---- UNIONS WL-calibration separability: are the two top S8 levers independent? ----
# The capstone lever-map ranks shear-m calibration (#1) and source-z calibration
# (#3) as the two binding S8 systematics — both WL-side, both swept singly. The
# open question, exactly parallel to the area x depth corner study, is whether
# they are SEPARABLE (joint damage = product of single-lever damage, as area and
# depth turned out to be) or REDUNDANT (both act as a coherent shear-amplitude
# rescaling degenerate with S8, so degrading both costs LESS than the product —
# once one amplitude calibration is loose, the other has little left to spoil).
# The 2x2 over {sigma(m)=0.006,0.05} x {sigma(dz_source)=0.005,0.05}: tight-tight
# = unions_srcz005 (default m, uniform dz=0.005), source-z-loose = unions_srcz05,
# and two new shear-loose corners. Reported for both S8 (LCDM) and FoM(w0,wa)
# (w0waCDM), using the same multiplicative null as the area x depth study (sigma
# factors for S8; FoM gain factors for w0wa). Full Gaussian+SSC+cNG throughout.
CALIB_CORNERS_LCDM = [
    # (sigma_m, sigma_dz, key, label)
    (0.006, 0.005, "unions_srcz005_lcdm", "both tight"),
    (0.05, 0.005, "unions_shearcal05_srcz005_lcdm", "shear-m loose"),
    (0.006, 0.05, "unions_srcz05_lcdm", "source-z loose"),
    (0.05, 0.05, "unions_shearcal05_srcz05_lcdm", "both loose"),
]
CALIB_CORNERS_W0WA = [
    (0.006, 0.005, "unions_srcz005_w0wa", "both tight"),
    (0.05, 0.005, "unions_shearcal05_srcz005_w0wa", "shear-m loose"),
    (0.006, 0.05, "unions_srcz05_w0wa", "source-z loose"),
    (0.05, 0.05, "unions_shearcal05_srcz05_w0wa", "both loose"),
]


def calib_separability():
    def collect(corners, metric):
        raw, vals = [], {}
        for sm, sz, key, label in corners:
            f = RES / key / "forecast.json"
            if not f.exists():
                continue
            d = load(f)
            row = {
                "sigma_m": sm,
                "sigma_dz": sz,
                "label": label,
                "S8": round(d["sigmas"]["S8"], 5),
            }
            if d.get("fom_w0_wa") is not None:
                row["fom_w0_wa"] = round(d["fom_w0_wa"], 3)
            raw.append(row)
            vals[(sm, sz)] = d["fom_w0_wa"] if metric == "fom" else d["sigmas"]["S8"]
        out = {"corners": raw}
        {(sm, sz) for sm, sz, _, _ in corners}
        need = {(0.006, 0.005), (0.05, 0.005), (0.006, 0.05), (0.05, 0.05)}
        if not need <= set(vals):
            return out
        base = vals[(0.006, 0.005)]
        shear_f = vals[(0.05, 0.005)] / base  # shear-m loosened alone
        srcz_f = vals[(0.006, 0.05)] / base  # source-z loosened alone
        both = vals[(0.05, 0.05)]
        predicted = base * shear_f * srcz_f
        out.update(
            {
                "metric": metric,
                "base": round(base, 5 if metric != "fom" else 3),
                "shear_factor": round(shear_f, 4),
                "srcz_factor": round(srcz_f, 4),
                "both_factor": round(both / base, 4),
                "independent_prediction": round(predicted, 5 if metric != "fom" else 3),
                "measured_both": round(both, 5 if metric != "fom" else 3),
                # For S8 (a damage), <1 means degrading both costs LESS than the
                # product -> the two calibrations are redundant, not separable.
                "interaction_ratio": round(both / predicted, 4),
            }
        )
        return out

    return {
        "s8": collect(CALIB_CORNERS_LCDM, "s8"),
        "fom": collect(CALIB_CORNERS_W0WA, "fom"),
    }


# ---- Does the amplitude-floor redundancy generalize to a THIRD lever? ----
# The calib_separability study found the two PURE shear-amplitude calibrations
# (shear-m, source-z) are strongly redundant (interaction x0.75): both rescale
# the shear amplitude degenerate with S8, so once one is loose the other has
# little left to spoil. Baryon feedback is the THIRD lever often described the
# same way ("a coherent shear-amplitude suppression nearly indistinguishable
# from S8") -- but it carries a distinctive SCALE dependence the two pure
# calibrations do not. Does the baryon tax therefore share their amplitude floor
# (redundant) or sit closer to a separate line item (separable)? A baryon x
# shear-m 2x2: {baryon fixed/marginalized} x {sigma(m)=0.006/0.05}. The baryon
# axis is marginalize-vs-fix (the "tax"); the shear axis is the prior width.
# base = both off (baryon-fix, shear-tight); predicted both = base x baryon_f x
# shear_f; interaction = measured/predicted (<1 => redundant, shares the floor).
# A 2x2 amplitude-floor corner set: corners is a list of (a_on, b_on, key);
# (False,False) is the base, (True,False)/(False,True) the single-lever corners,
# (True,True) both. interaction = measured_both / (base x a_f x b_f); <1 means the
# two levers share an amplitude floor (sub-multiplicative, redundant), ~1 means
# they act on separate channels (separable).
def _amplitude_2x2(corners, a_name, b_name):
    vals, got = {}, []
    for a_on, b_on, key in corners:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        got.append({a_name: a_on, b_name: b_on, "S8": round(d["sigmas"]["S8"], 5)})
        vals[(a_on, b_on)] = d["sigmas"]["S8"]
    out = {"corners": got}
    if not {(False, False), (True, False), (False, True), (True, True)} <= set(vals):
        return out
    base = vals[(False, False)]
    a_f = vals[(True, False)] / base
    b_f = vals[(False, True)] / base
    both = vals[(True, True)]
    predicted = base * a_f * b_f
    out.update(
        {
            "base": round(base, 5),
            f"{a_name}_factor": round(a_f, 4),
            f"{b_name}_factor": round(b_f, 4),
            "both_factor": round(both / base, 4),
            "independent_prediction": round(predicted, 5),
            "measured_both": round(both, 5),
            "interaction_ratio": round(both / predicted, 4),
        }
    )
    return out


# The amplitude-floor TRIANGLE: three pairwise 2x2s over the three levers most
# often described as a "coherent shear-amplitude rescaling degenerate with S8" --
# the multiplicative shear bias m, the source photo-z shift, and baryon feedback.
# The pure-calibration edge (shear-m x source-z) was found strongly redundant
# (interaction ~0.75); the baryon edges test whether baryon's distinctive SCALE
# dependence lets it sit as a near-separate line item against EITHER pure
# calibration (~0.90+) rather than sharing their flat-amplitude floor.
#   each edge: (a_on, b_on, key); (False,False)=base both off.
# Note the base differs per edge: the two pure-calibration corners use the
# fully-systematics base (lcdm_no_prior all tight), while the baryon edges use the
# baryons-fixed base, since marginalize-vs-fix is the baryon axis.
BARYON_SHEAR_CORNERS = [  # baryon (marg) x shear-m (loose)
    (False, False, "unions_rminss28_nobaryon_lcdm"),  # base: both off
    (True, False, "lcdm_no_prior"),  # baryon tax alone
    (False, True, "unions_nobaryon_shearcal05_lcdm"),  # shear-loose alone
    (True, True, "unions_shearcal05_lcdm"),  # both on
]
BARYON_SRCZ_CORNERS = [  # baryon (marg) x source-z (loose)
    (False, False, "unions_rminss28_nobaryon_lcdm"),  # base: both off
    (True, False, "lcdm_no_prior"),  # baryon tax alone
    (False, True, "unions_nobaryon_srcz05_lcdm"),  # source-z-loose alone
    (True, True, "unions_srcz05_lcdm"),  # both on
]


def amplitude_floor_redundancy():
    return _amplitude_2x2(BARYON_SHEAR_CORNERS, "baryon", "shear")


def amplitude_floor_triangle():
    """All three pairwise edges of the shear-amplitude-floor triangle, ranked by
    redundancy (lowest interaction = most redundant)."""
    edges = [
        ("shear-m x source-z", "shear", "srcz", calib_separability()["s8"]),
        (
            "baryon x shear-m",
            "baryon",
            "shear",
            _amplitude_2x2(BARYON_SHEAR_CORNERS, "baryon", "shear"),
        ),
        (
            "baryon x source-z",
            "baryon",
            "srcz",
            _amplitude_2x2(BARYON_SRCZ_CORNERS, "baryon", "srcz"),
        ),
    ]
    rows = []
    for label, _a, _b, e in edges:
        if "interaction_ratio" not in e:
            continue
        rows.append(
            {
                "edge": label,
                "interaction_ratio": e["interaction_ratio"],
                "independent_prediction": e["independent_prediction"],
                "measured_both": e["measured_both"],
            }
        )
    rows.sort(key=lambda r: r["interaction_ratio"])
    return {"edges": rows}


# ---- The survey-design CAPSTONE FORECAST: design-optimized UNIONS x SPHEREx ----
# Every lever above is measured in isolation; the pairwise/cube separability
# studies show the NOISE-CHANNEL design knobs (area, depth, lens tomography) stack
# near-multiplicatively. This pulls the three AFFORDABLE, separable design levers
# together into a single best-case forecast and asks: where does UNIONS land if it
# pushes them all, and do they still stack at the optimized corner? To keep the
# stacking apples-to-apples the whole family lives in the sharp-cut source-binning
# tomography (the n=4 member, unions_src4bin, is the baseline; the source lever is
# 4->6 sharp bins, so it cannot share the DES-overlap baseline). Each single lever
# is re-measured off that SAME baseline (area: unions_optarea = +9800 deg^2; source:
# unions_src6bin = 6 source bins; lens: unions_optlens = 6 SPHEREx lens bins), and
# the all-on corner is unions_optall. Source DENSITY is held fiducial (a near-flat
# lever that competes weakly with area). interaction = measured_all / (base x prod
# of single-lever factors); ~1 => the design knobs stack, <1 => they share a floor.
# Caveat: sharp equal-area source cuts run tighter in ABSOLUTE sigma than the
# DES-overlap photo-z bins, so read the STACKING (relative), not the absolute floor.
DESIGN_LEVERS = [  # (label, config, knob description)
    ("Survey area", "unions_optarea_lcdm", "4900 -> 9800 deg²"),
    ("Source tomography", "unions_src6bin_lcdm", "4 -> 6 source bins"),
    ("Lens tomography", "unions_optlens_lcdm", "4 -> 6 SPHEREx lens bins"),
]
DESIGN_BASE = "unions_src4bin_lcdm"
DESIGN_ALL = "unions_optall_lcdm"


def design_optimized():
    bf = RES / DESIGN_BASE / "forecast.json"
    af = RES / DESIGN_ALL / "forecast.json"
    if not (bf.exists() and af.exists()):
        return {}
    b = load(bf)
    a = load(af)
    base_s8 = b["sigmas"]["S8"]
    base_fom = b["fom_s8_omega_m"]
    all_s8 = a["sigmas"]["S8"]
    all_fom = a["fom_s8_omega_m"]
    levers, s8_pred, fom_pred = [], base_s8, base_fom
    for label, cfg, knob in DESIGN_LEVERS:
        f = RES / cfg / "forecast.json"
        if not f.exists():
            return {}
        d = load(f)
        s8_f = d["sigmas"]["S8"] / base_s8
        fom_f = d["fom_s8_omega_m"] / base_fom
        s8_pred *= s8_f
        fom_pred *= fom_f
        levers.append(
            {
                "label": label,
                "knob": knob,
                "S8": round(d["sigmas"]["S8"], 5),
                "s8_factor": round(s8_f, 4),
                "fom": round(d["fom_s8_omega_m"], 1),
                "fom_factor": round(fom_f, 4),
            }
        )
    return {
        "base": {
            "config": DESIGN_BASE,
            "S8": round(base_s8, 5),
            "fom": round(base_fom, 1),
        },
        "levers": levers,
        "all_on": {
            "config": DESIGN_ALL,
            "S8": round(all_s8, 5),
            "fom": round(all_fom, 1),
        },
        "s8_prediction": round(s8_pred, 5),
        "s8_interaction": round(all_s8 / s8_pred, 4),
        "s8_total_factor": round(all_s8 / base_s8, 4),
        "fom_prediction": round(fom_pred, 1),
        "fom_interaction": round(all_fom / fom_pred, 4),
        "fom_total_factor": round(all_fom / base_fom, 4),
    }


# ---- UNIONS survey-design synthesis: the DESIGN-OPTIMIZED corner in w0waCDM ----
# The w0wa counterpart of design_optimized() above. The LCDM capstone showed the
# three separable DESIGN levers (area, source tomography, lens tomography) stack
# near-multiplicatively for sigma(S8) (interaction x0.986). This asks the same of
# the DARK-ENERGY figure of merit FoM(w0,wa): off the same sharp-cut source family
# baseline (unions_src4bin_w0wa, 4 source / 4 lens / 4900 deg^2) marginalized in
# w0waCDM, do area + 6 source bins + 6 lens bins stack on the DE ellipse, or does
# the shared SSC floor (which already pulled the area x depth x lens FoM cube to
# x0.964) make them sub-multiplicative? FoM is a gain (higher=better), so the
# product rule is base_fom x area_gain x source_gain x lens_gain. We also carry
# sigma(S8) so the headline tightening can be compared to the LCDM capstone.
DESIGN_LEVERS_W0WA = [  # (label, config, knob description)
    ("Survey area", "unions_optarea_w0wa", "4900 -> 9800 deg²"),
    ("Source tomography", "unions_src6bin_w0wa", "4 -> 6 source bins"),
    ("Lens tomography", "unions_optlens_w0wa", "4 -> 6 SPHEREx lens bins"),
]
DESIGN_BASE_W0WA = "unions_src4bin_w0wa"
DESIGN_ALL_W0WA = "unions_optall_w0wa"


def design_optimized_w0wa():
    bf = RES / DESIGN_BASE_W0WA / "forecast.json"
    af = RES / DESIGN_ALL_W0WA / "forecast.json"
    if not (bf.exists() and af.exists()):
        return {}
    b = load(bf)
    a = load(af)
    base_s8 = b["sigmas"]["S8"]
    base_fom = b["fom_w0_wa"]
    all_s8 = a["sigmas"]["S8"]
    all_fom = a["fom_w0_wa"]
    levers, s8_pred, fom_pred = [], base_s8, base_fom
    for label, cfg, knob in DESIGN_LEVERS_W0WA:
        f = RES / cfg / "forecast.json"
        if not f.exists():
            return {}
        d = load(f)
        s8_f = d["sigmas"]["S8"] / base_s8
        fom_f = d["fom_w0_wa"] / base_fom
        s8_pred *= s8_f
        fom_pred *= fom_f
        levers.append(
            {
                "label": label,
                "knob": knob,
                "S8": round(d["sigmas"]["S8"], 5),
                "s8_factor": round(s8_f, 4),
                "fom_w0_wa": round(d["fom_w0_wa"], 3),
                "fom_factor": round(fom_f, 4),
            }
        )
    return {
        "base": {
            "config": DESIGN_BASE_W0WA,
            "S8": round(base_s8, 5),
            "fom_w0_wa": round(base_fom, 3),
        },
        "levers": levers,
        "all_on": {
            "config": DESIGN_ALL_W0WA,
            "S8": round(all_s8, 5),
            "fom_w0_wa": round(all_fom, 3),
        },
        "s8_prediction": round(s8_pred, 5),
        "s8_interaction": round(all_s8 / s8_pred, 4),
        "s8_total_factor": round(all_s8 / base_s8, 4),
        "fom_prediction": round(fom_pred, 3),
        "fom_interaction": round(all_fom / fom_pred, 4),
        "fom_total_factor": round(all_fom / base_fom, 4),
    }


def design_planck_apex_w0wa():
    """The apex synthesis: combine the two capstone lines for dark energy. The
    survey-design capstone (design_optimized_w0wa) pushes the three affordable
    survey knobs (9800 deg^2 + 6 source + 6 SPHEREx lens bins); the Planck-Fisher
    study (planck_fisher_combination) combines the fiducial survey with the genuine
    off-diagonal CMB Fisher. Neither was ever run together. This builds the fourth
    corner of the {fiducial, design-optimized} x {no prior, +Planck-Fisher} 2x2 and
    asks the most decision-relevant dark-energy question for the actual proposal:
    what FoM(w0,wa) does the best-case affordable UNIONS x SPHEREx survey reach once
    combined with the CMB, and do the survey-design gain and the CMB-combination gain
    STACK multiplicatively or partly substitute?

    Corners (all w0waCDM, full Gaussian+SSC+cNG):
      base    = fiducial_no_prior            (fiducial survey, no prior)
      design  = unions_optall_w0wa           (design-optimized, no prior)
      planck  = unions_planckf_w0wa          (fiducial survey, +Planck Fisher)
      both    = unions_optall_planckf_w0wa   (design-optimized, +Planck Fisher)
    Factors are taken off the shared `base`; the both-on prediction is
    base x design_factor x planck_factor (the same multiplicative-stacking test the
    area x depth and design-optimized capstones use). NB the design corners use the
    sharp-cut 6-bin source family while base/planck use the DES-Y6-overlap 4-bin
    source -- the same caveat the design_optimized capstone carries: read the
    STACKING (the interaction ratio), not the absolute floor."""
    corners = {
        "base": "fiducial_no_prior",
        "design": "unions_optall_w0wa",
        "planck": "unions_planckf_w0wa",
        "both": "unions_optall_planckf_w0wa",
    }
    paths = {k: RES / v / "forecast.json" for k, v in corners.items()}
    if not all(p.exists() for p in paths.values()):
        return {}
    d = {k: load(p) for k, p in paths.items()}
    fom = {k: d[k]["fom_w0_wa"] for k in corners}
    s8 = {k: d[k]["sigmas"]["S8"] for k in corners}
    design_f = fom["design"] / fom["base"]
    planck_f = fom["planck"] / fom["base"]
    pred = fom["base"] * design_f * planck_f
    out = {"corners": {}}
    for k, cfg in corners.items():
        out["corners"][k] = {
            "config": cfg,
            "fom_w0_wa": round(fom[k], 3),
            "S8": round(s8[k], 5),
        }
    out.update(
        {
            "design_factor": round(design_f, 4),  # design gain at no prior
            "planck_factor": round(planck_f, 4),  # CMB gain at fiducial survey
            "fom_prediction": round(pred, 3),
            "fom_interaction": round(fom["both"] / pred, 4),
            "fom_both": round(fom["both"], 3),
            # marginal value of each lever GIVEN the other is already on:
            "design_given_planck": round(fom["both"] / fom["planck"], 4),
            "planck_given_design": round(fom["both"] / fom["design"], 4),
            "total_factor": round(
                fom["both"] / fom["base"], 4
            ),  # both-on vs fiducial standalone
        }
    )
    return out


# ---- UNIONS survey-design exploration: dark-energy (w0,wa) area sweep ----
# The survey_area sweep above answers "how much does footprint buy for sigma(S8)?".
# This companion asks the same of the DARK-ENERGY figure of merit: re-run the
# identical footprint ladder marginalized in w0waCDM (fisher params S8,Om,w0,wa)
# and report FoM(w0,wa) = 1/sqrt(det Cov[w0,wa]). The science question: does the
# "area beats depth, with diminishing returns" S8 conclusion carry over to dark
# energy, or does the SSC floor bend the DE levers differently? In the pure
# Gaussian limit each sigma ~ area^-0.5, so FoM(w0,wa) ~ area^+1.0; the realized
# exponent measures how far the SSC floor pulls it sub-linear. Baseline 4900 is
# fiducial_no_prior (already w0waCDM); 2450/7350/9800 are the area companions.
AREA_SWEEP_W0WA = [
    (2450.0, "unions_area2450_w0wa"),  # 0.5x fiducial
    (4900.0, "fiducial_no_prior"),  # fiducial UNIONS footprint (w0waCDM)
    (7350.0, "unions_area7350_w0wa"),  # 1.5x fiducial
    (9800.0, "unions_area9800_w0wa"),  # 2x fiducial
]


def darkenergy_area_points():
    import math

    pts = []
    for area, key in AREA_SWEEP_W0WA:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        s = d["sigmas"]
        pts.append(
            {
                "area": area,
                "w0": round(s["w0"], 4),
                "wa": round(s["wa"], 4),
                "S8": round(s["S8"], 5),
                "Omega_m": round(s["Omega_m"], 5),
                "fom_w0_wa": round(d["fom_w0_wa"], 3),
                "fiducial": abs(area - 4900.0) < 1e-6,
            }
        )
    out = {"fiducial_area": 4900.0, "points": pts}
    # Power-law exponents over the full 4x area range (smallest -> largest point).
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        r = hi["area"] / lo["area"]
        out["exponents"] = {
            "fom_w0_wa": round(
                math.log(hi["fom_w0_wa"] / lo["fom_w0_wa"]) / math.log(r), 3
            ),
            "sigma_w0": round(math.log(hi["w0"] / lo["w0"]) / math.log(r), 3),
            "sigma_wa": round(math.log(hi["wa"] / lo["wa"]) / math.log(r), 3),
            "area_range": [lo["area"], hi["area"]],
        }
    return out


# ---- UNIONS survey-design exploration: dark-energy area x depth corner ----
# The S8 area_depth corner above found area (sample variance) and depth (shape
# noise) act on different noise channels and don't compete (interaction ratio
# ~1.00). This companion asks whether that separability survives for the
# DARK-ENERGY figure of merit FoM(w0,wa) — the relevant metric being a gain
# (larger FoM = better), so the product rule is base x area_gain x depth_gain on
# the FoM itself. The same four {4900,9800} x {4.96,10} corners, marginalized in
# w0waCDM, full Gaussian+SSC+cNG covariance throughout. Baseline 4900/4.96 is
# fiducial_no_prior; the area lever is unions_area9800_w0wa.
AREADEPTH_CORNERS_W0WA = [
    # (area, n_eff, key, label)
    (4900.0, 4.96, "fiducial_no_prior", "baseline"),
    (9800.0, 4.96, "unions_area9800_w0wa", "2x area"),
    (4900.0, 10.0, "unions_neff10_w0wa", "2x depth"),
    (9800.0, 10.0, "unions_area9800_neff10_w0wa", "2x area x 2x depth"),
]


def darkenergy_areadepth_corners():
    base = None
    raw = []
    for area, n_eff, key, label in AREADEPTH_CORNERS_W0WA:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        fom = d["fom_w0_wa"]
        raw.append(
            {
                "area": area,
                "n_eff": n_eff,
                "label": label,
                "fom_w0_wa": round(fom, 3),
                "w0": round(d["sigmas"]["w0"], 4),
                "wa": round(d["sigmas"]["wa"], 4),
                "S8": round(d["sigmas"]["S8"], 5),
            }
        )
        if abs(area - 4900.0) < 1e-6 and abs(n_eff - 4.96) < 1e-6:
            base = fom
    if base is None or len(raw) < 4:
        return {"corners": raw}
    fom = {(p["area"], p["n_eff"]): p["fom_w0_wa"] for p in raw}
    area_gain = fom[(9800.0, 4.96)] / base
    depth_gain = fom[(4900.0, 10.0)] / base
    both = fom[(9800.0, 10.0)]
    predicted = base * area_gain * depth_gain
    return {
        "corners": raw,
        "base_fom": round(base, 3),
        "area_gain": round(area_gain, 4),
        "depth_gain": round(depth_gain, 4),
        "both_gain": round(both / base, 4),
        "independent_prediction_fom": round(predicted, 3),
        "measured_both_fom": round(both, 3),
        # ~1.0 means the levers are separable for the DE FoM too.
        "interaction_ratio": round(both / predicted, 4),
    }


# ---- UNIONS survey-design exploration: dark-energy area x depth x LENS-BINNING cube ----
# The area x depth corner (Table 7) found those two levers near-separable for the
# DE FoM (interaction ~0.977). This adds a THIRD lever — lens tomographic depth
# (4 -> 6 SPHEREx bins) — and asks whether all three act as independent knobs.
# Eight corners of the {4900,9800} deg^2 x {4.96,10} arcmin^-2 x {4,6 lens bins}
# cube, full Gaussian+SSC+cNG covariance, NO external prior, marginalized in
# w0waCDM throughout. The 4-bin face reuses Table 7's four configs; the 6-bin
# face is w0wa_lens6_no_prior + three new corners. The 3-way prediction takes
# the three single-lever gains off the all-off baseline (4900/4.96/4) and
# multiplies; the interaction ratio = measured-top-corner / that product.
AREADEPTHLENS_CUBE_W0WA = [
    # (area, n_eff, n_lens_bins, key)
    (4900.0, 4.96, 4, "fiducial_no_prior"),
    (9800.0, 4.96, 4, "unions_area9800_w0wa"),
    (4900.0, 10.0, 4, "unions_neff10_w0wa"),
    (9800.0, 10.0, 4, "unions_area9800_neff10_w0wa"),
    (4900.0, 4.96, 6, "w0wa_lens6_no_prior"),
    (9800.0, 4.96, 6, "unions_area9800_lens6_w0wa"),
    (4900.0, 10.0, 6, "unions_neff10_lens6_w0wa"),
    (9800.0, 10.0, 6, "unions_area9800_neff10_lens6_w0wa"),
]


def darkenergy_areadepth_lens_cube():
    raw = []
    fom = {}
    for area, n_eff, nbins, key in AREADEPTHLENS_CUBE_W0WA:
        f = RES / key / "forecast.json"
        if not f.exists():
            continue
        d = load(f)
        fo = d["fom_w0_wa"]
        fom[(area, n_eff, nbins)] = round(fo, 3)
        raw.append(
            {
                "area": area,
                "n_eff": n_eff,
                "n_lens_bins": nbins,
                "fom_w0_wa": round(fo, 3),
                "w0": round(d["sigmas"]["w0"], 4),
                "wa": round(d["sigmas"]["wa"], 4),
                "S8": round(d["sigmas"]["S8"], 5),
            }
        )
    out = {"corners": raw}
    base_key = (4900.0, 4.96, 4)
    top_key = (9800.0, 10.0, 6)
    needed = [
        base_key,
        (9800.0, 4.96, 4),
        (4900.0, 10.0, 4),
        (4900.0, 4.96, 6),
        top_key,
    ]
    if all(k in fom for k in needed):
        base = fom[base_key]
        area_gain = fom[(9800.0, 4.96, 4)] / base
        depth_gain = fom[(4900.0, 10.0, 4)] / base
        lens_gain = fom[(4900.0, 4.96, 6)] / base
        predicted = base * area_gain * depth_gain * lens_gain
        both = fom[top_key]
        out.update(
            {
                "base_fom": round(base, 3),
                "area_gain": round(area_gain, 4),
                "depth_gain": round(depth_gain, 4),
                "lens_gain": round(lens_gain, 4),
                "independent_prediction_fom": round(predicted, 3),
                "measured_all_fom": round(both, 3),
                # ~1.0 means area, depth and lens-binning are 3 separable DE knobs.
                "interaction_ratio": round(both / predicted, 4),
            }
        )
    return out


# ---- UNIONS survey-design exploration: SPHEREx lens-redshift-precision lever ----
# This is the project's headline question stated directly: what do SPHEREx's
# precise lens redshifts BUY for a UNIONS 3x2pt analysis? Every other lever
# (area, depth, lens binning) is a UNIONS survey choice; this one is the SPHEREx
# contribution itself. We sweep the lens photo-z SHIFT prior sigma(dz) — the
# marginalized uncertainty on each lens bin's mean redshift — from the fiducial
# SPHEREx-precise 0.005 up to photometric-quality 0.05, holding everything else
# at the no-prior baseline (4900 deg2, 4 SPHEREx lens bins, full systematics,
# full Gaussian+SSC+cNG covariance). The 0.005 point is the headline run
# (lcdm_no_prior for S8, fiducial_no_prior for the w0wa FoM); the degraded points
# override systematics.lens_photoz_shift.prior_sigma only. Reported for both
# cosmologies so the lever is visible in S8 and in the dark-energy FoM. A flat
# response means UNIONS 3x2pt S8/DE is not limited by lens-redshift calibration
# (SPHEREx's headroom is large); a steep one means SPHEREx precision is load-
# bearing. Either way the number is the answer to "what does SPHEREx buy?".
LENSZ_SWEEP = [
    (0.005, "lcdm_no_prior", "fiducial_no_prior"),  # SPHEREx-precise (fiducial)
    (0.01, "unions_lensz01_lcdm", "unions_lensz01_w0wa"),
    (0.02, "unions_lensz02_lcdm", "unions_lensz02_w0wa"),
    (0.05, "unions_lensz05_lcdm", "unions_lensz05_w0wa"),  # photometric-quality
]


def lensz_sweep_points():
    pts = []
    for sigma_z, lcdm_key, w0wa_key in LENSZ_SWEEP:
        fl = RES / lcdm_key / "forecast.json"
        fw = RES / w0wa_key / "forecast.json"
        if not fl.exists() or not fw.exists():
            continue
        dl, dw = load(fl), load(fw)
        pts.append(
            {
                "sigma_z": sigma_z,
                "S8": round(dl["sigmas"]["S8"], 5),
                "Omega_m": round(dl["sigmas"]["Omega_m"], 5),
                "fom_w0_wa": round(dw["fom_w0_wa"], 3),
                "sigma_w0": round(dw["sigmas"]["w0"], 4),
                "sigma_wa": round(dw["sigmas"]["wa"], 4),
                "fiducial": abs(sigma_z - 0.005) < 1e-9,
            }
        )
    out = {"fiducial_sigma_z": 0.005, "points": pts}
    # Degradation from SPHEREx-precise (first point) to photometric (last point).
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        out["degradation"] = {
            "sigma_z_range": [lo["sigma_z"], hi["sigma_z"]],
            "S8_ratio": round(hi["S8"] / lo["S8"], 4),
            "fom_w0_wa_ratio": round(hi["fom_w0_wa"] / lo["fom_w0_wa"], 4),
        }
    return out


# ---- UNIONS exploration: SPHEREx lens-redshift-precision, the WIDTH channel ----
# The lensz sweep above degrades the lens mean-z SHIFT prior (where each bin sits).
# This sweep degrades the orthogonal channel: the lens n(z) WIDTH / per-object
# scatter (how spread each bin is). SPHEREx's R~40 spectrophotometry gives narrow
# lens bins; a ground photometric estimate broadens them. We rebuild the 4-bin
# SPHEREx lens n(z) convolved with a Gaussian sigma_z=s_z*(1+z) (s_z = added
# sigma_z/(1+z); see build_nz.build_lens_broadened) for s_z=0.02, 0.05, holding
# everything else at the no-prior baseline (4900 deg2, 4 lens bins, full
# systematics, full Gaussian+SSC+cNG cov). Reported for both cosmologies, against
# the SPHEREx-narrow baseline (lcdm_no_prior / fiducial_no_prior). Together with
# the SHIFT sweep this separates the two ways degraded lens redshifts can hurt:
# moving the centroid vs broadening the bin.
LENSWIDTH_SWEEP = [
    (0.0, "lcdm_no_prior", "fiducial_no_prior"),  # SPHEREx-narrow (fiducial)
    (0.02, "unions_lenswidth02_lcdm", "unions_lenswidth02_w0wa"),
    (0.05, "unions_lenswidth05_lcdm", "unions_lenswidth05_w0wa"),  # photometric-broad
]


def lenswidth_sweep_points():
    pts = []
    for s_z, lcdm_key, w0wa_key in LENSWIDTH_SWEEP:
        fl = RES / lcdm_key / "forecast.json"
        fw = RES / w0wa_key / "forecast.json"
        if not fl.exists() or not fw.exists():
            continue
        dl, dw = load(fl), load(fw)
        pts.append(
            {
                "s_z": s_z,
                "S8": round(dl["sigmas"]["S8"], 5),
                "Omega_m": round(dl["sigmas"]["Omega_m"], 5),
                "fom_w0_wa": round(dw["fom_w0_wa"], 3),
                "fiducial": s_z == 0.0,
            }
        )
    out = {"points": pts}
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        out["degradation"] = {
            "s_z_range": [lo["s_z"], hi["s_z"]],
            "S8_ratio": round(hi["S8"] / lo["S8"], 4),
            "Omega_m_ratio": round(hi["Omega_m"] / lo["Omega_m"], 4),
            "fom_w0_wa_ratio": round(hi["fom_w0_wa"] / lo["fom_w0_wa"], 4),
        }
    return out


# ---- UNIONS exploration: SOURCE redshift precision (the UNIONS-side photo-z) ----
# The lensz/lenswidth sweeps above probe the LENS redshifts SPHEREx supplies. This
# one probes the orthogonal, UNIONS-side concern: the SOURCE (weak-lensing galaxy)
# photo-z calibration. The constitution's working claim is that 3x2pt S8 rides on
# cosmic shear, so where the lens bins sit was free for S8 (Fig 6) -- but the shear
# signal is read straight off the SOURCE n(z), so SOURCE-redshift calibration should
# be the load-bearing one for S8. We test it directly: set a uniform source photo-z
# SHIFT prior sigma(dz) on all four source bins and sweep it 0.005 -> 0.05 (the same
# 10x range as the lens sweep), holding everything else at the no-prior baseline
# (4900 deg2, 4 lens bins, full systematics, full Gaussian+SSC+cNG cov). Reported for
# both cosmologies. A steep S8 response (in contrast to the flat lens response) is
# the signature that UNIONS source-z calibration, not SPHEREx lens-z, sets the S8 floor.
SRCZ_SWEEP = [
    (0.005, "unions_srcz005_lcdm", "unions_srcz005_w0wa"),  # optimistic
    (0.01, "unions_srcz01_lcdm", "unions_srcz01_w0wa"),  # DES-Y6-like
    (0.02, "unions_srcz02_lcdm", "unions_srcz02_w0wa"),
    (0.05, "unions_srcz05_lcdm", "unions_srcz05_w0wa"),  # photometric-quality
]


def srcz_sweep_points():
    pts = []
    for sigma_z, lcdm_key, w0wa_key in SRCZ_SWEEP:
        fl = RES / lcdm_key / "forecast.json"
        fw = RES / w0wa_key / "forecast.json"
        if not fl.exists() or not fw.exists():
            continue
        dl, dw = load(fl), load(fw)
        pts.append(
            {
                "sigma_z": sigma_z,
                "S8": round(dl["sigmas"]["S8"], 5),
                "Omega_m": round(dl["sigmas"]["Omega_m"], 5),
                "fom_w0_wa": round(dw["fom_w0_wa"], 3),
                "fiducial": abs(sigma_z - 0.005) < 1e-9,
            }
        )
    out = {"points": pts}
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        out["degradation"] = {
            "sigma_z_range": [lo["sigma_z"], hi["sigma_z"]],
            "S8_ratio": round(hi["S8"] / lo["S8"], 4),
            "Omega_m_ratio": round(hi["Omega_m"] / lo["Omega_m"], 4),
            "fom_w0_wa_ratio": round(hi["fom_w0_wa"] / lo["fom_w0_wa"], 4),
        }
    return out


# ---- UNIONS exploration: SOURCE redshift precision, the WIDTH channel ----
# The srcz sweep above degrades the source mean-z SHIFT prior (where each source
# bin sits) and finds it sets the S8 floor (+50% over a 10x degradation). This
# sweep degrades the orthogonal source channel: the source n(z) WIDTH / per-object
# scatter (how spread each bin is), the SOURCE-side mirror of the lens WIDTH sweep.
# We rebuild the 4-bin UNIONS source n(z) convolved with a Gaussian sigma_z=s_z*(1+z)
# (see build_nz.build_source_broadened) for s_z=0.02, 0.05, holding everything else
# at the no-prior baseline (4900 deg2, 4 lens bins, full systematics, full
# Gaussian+SSC+cNG cov). Reported for both cosmologies against the narrow-source
# baseline (lcdm_no_prior / fiducial_no_prior). This completes the 2x2 redshift-
# precision map {lens,source} x {shift,width}: the source SHIFT is the steep one,
# so the question is whether the source WIDTH is steep too or (like the lens width)
# a near-null lever.
SRCWIDTH_SWEEP = [
    (0.0, "lcdm_no_prior", "fiducial_no_prior"),  # narrow source (fiducial)
    (0.02, "unions_srcwidth02_lcdm", "unions_srcwidth02_w0wa"),
    (0.05, "unions_srcwidth05_lcdm", "unions_srcwidth05_w0wa"),  # photometric-broad
]


def srcwidth_sweep_points():
    pts = []
    for s_z, lcdm_key, w0wa_key in SRCWIDTH_SWEEP:
        fl = RES / lcdm_key / "forecast.json"
        fw = RES / w0wa_key / "forecast.json"
        if not fl.exists() or not fw.exists():
            continue
        dl, dw = load(fl), load(fw)
        pts.append(
            {
                "s_z": s_z,
                "S8": round(dl["sigmas"]["S8"], 5),
                "Omega_m": round(dl["sigmas"]["Omega_m"], 5),
                "fom_w0_wa": round(dw["fom_w0_wa"], 3),
                "fiducial": s_z == 0.0,
            }
        )
    out = {"points": pts}
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        out["degradation"] = {
            "s_z_range": [lo["s_z"], hi["s_z"]],
            "S8_ratio": round(hi["S8"] / lo["S8"], 4),
            "Omega_m_ratio": round(hi["Omega_m"] / lo["Omega_m"], 4),
            "fom_w0_wa_ratio": round(hi["fom_w0_wa"] / lo["fom_w0_wa"], 4),
        }
    return out


# ---- UNIONS exploration: SHEAR-CALIBRATION requirement (multiplicative m) ----
# The srcz sweep finds the source mean-z SHIFT is the load-bearing WL calibration
# for S8. Multiplicative shear bias (m) is the OTHER WL-calibration requirement:
# both scale the shear amplitude and bite S8, but one is a photo-z concern and the
# other a shear-measurement concern. We sweep the per-bin sigma(m) prior from the
# DES-Y6-like 0.006 to 0.02 and 0.05, holding everything else at the no-prior
# baseline (4900 deg2, 4 lens bins, full systematics, full Gaussian+SSC+cNG cov).
# The DECISION question for UNIONS: which calibration -- source redshifts or shear
# multiplicative bias -- sets the binding requirement on S8? The baseline sigma(m)=
# 0.006 is already nearly perfect knowledge, so the floor sits at the baseline and
# the sweep shows how fast precision is lost as m-calibration degrades.
SHEARCAL_SWEEP = [
    (0.006, "lcdm_no_prior", "fiducial_no_prior"),  # DES-Y6-like (baseline)
    (0.02, "unions_shearcal02_lcdm", "unions_shearcal02_w0wa"),
    (0.05, "unions_shearcal05_lcdm", "unions_shearcal05_w0wa"),  # badly-calibrated
]


def shearcal_sweep_points():
    pts = []
    for sigma_m, lcdm_key, w0wa_key in SHEARCAL_SWEEP:
        fl = RES / lcdm_key / "forecast.json"
        fw = RES / w0wa_key / "forecast.json"
        if not fl.exists() or not fw.exists():
            continue
        dl, dw = load(fl), load(fw)
        pts.append(
            {
                "sigma_m": sigma_m,
                "S8": round(dl["sigmas"]["S8"], 5),
                "Omega_m": round(dl["sigmas"]["Omega_m"], 5),
                "fom_w0_wa": round(dw["fom_w0_wa"], 3),
                "fiducial": abs(sigma_m - 0.006) < 1e-9,
            }
        )
    out = {"points": pts}
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]
        out["degradation"] = {
            "sigma_m_range": [lo["sigma_m"], hi["sigma_m"]],
            "S8_ratio": round(hi["S8"] / lo["S8"], 4),
            "Omega_m_ratio": round(hi["Omega_m"] / lo["Omega_m"], 4),
            "fom_w0_wa_ratio": round(hi["fom_w0_wa"] / lo["fom_w0_wa"], 4),
        }
    return out


# ---- UNIONS exploration: cosmic-shear SMALL-SCALE CUT & the BARYON TAX ----
# Every redshift/area/depth lever above holds the scale cuts fixed. This sweep
# moves the cosmic-shear physical cut scale_cuts.rmin_ss_mpc_h (which maps to a
# per-pair shear ell_max via the Limber relation, ell_max = pi*chi/R_min capped at
# the 3000 envelope), asking how much UNIONS S8 gains by trusting smaller shear
# scales. The catch is baryons: the baryon-feedback response template grows with
# ell, so smaller R_min pulls in baryon-contaminated modes. We therefore run each
# point twice -- baryons MARGINALIZED (prior_sigma=1.0, the default) and baryons
# FIXED (enabled:false, perfect knowledge) -- and the gap at fixed R_min is the
# baryon-marginalization TAX on the small-scale shear information. rmin_ss=2.8 is
# the fiducial (lcdm_no_prior). No external prior, LCDM, full OTHER systematics,
# full Gaussian+SSC+cNG cov throughout. The decision question for UNIONS: is the
# S8 frontier set by how small a scale you trust, or by how well you know baryons?
SHEARCUT_SWEEP = [
    # (rmin_ss_mpc_h, baryon-marginalized key, baryon-fixed key or None)
    (5.6, "unions_rminss56_lcdm", None),  # 2x conservative
    (2.8, "lcdm_no_prior", "unions_rminss28_nobaryon_lcdm"),  # fiducial
    (1.4, "unions_rminss14_lcdm", None),  # 2x aggressive
    (0.7, "unions_rminss07_lcdm", "unions_rminss07_nobaryon_lcdm"),  # envelope-limited
]


def shearcut_sweep_points():
    pts = []
    for rmin_ss, marg_key, fixed_key in SHEARCUT_SWEEP:
        fm = RES / marg_key / "forecast.json"
        if not fm.exists():
            continue
        dm = load(fm)
        p = {
            "rmin_ss_mpc_h": rmin_ss,
            "S8_baryon_marg": round(dm["sigmas"]["S8"], 5),
            "Omega_m": round(dm["sigmas"]["Omega_m"], 5),
            "fiducial": abs(rmin_ss - 2.8) < 1e-9,
        }
        if fixed_key:
            ff = RES / fixed_key / "forecast.json"
            if ff.exists():
                df = load(ff)
                p["S8_baryon_fixed"] = round(df["sigmas"]["S8"], 5)
                p["baryon_tax_pct"] = round(
                    100.0 * (p["S8_baryon_marg"] / df["sigmas"]["S8"] - 1.0), 1
                )
        pts.append(p)
    out = {"fiducial_rmin_ss": 2.8, "points": pts}
    if len(pts) >= 2:
        lo, hi = pts[0], pts[-1]  # 5.6 (conservative) -> 0.7 (aggressive)
        out["scale_gain_pct"] = round(
            100.0 * (1.0 - hi["S8_baryon_marg"] / lo["S8_baryon_marg"]), 1
        )
    return out


# ---- UNIONS exploration: the INTRINSIC-ALIGNMENT TAX (companion to baryons) ----
# Baryons and intrinsic alignments (IA) are the two dominant ASTROPHYSICAL
# systematics of a cosmic-shear analysis. The baryon-tax sweep above isolates
# one; this isolates the other the same way. We compare the IA-marginalized
# baseline (single NLA amplitude with an uninformed prior, the default) against
# an IA-FIXED control (enabled:false, perfect knowledge). The IA fiducial
# amplitude is 0.0 either way, so the data vector is unchanged and the gap is a
# pure marginalization cost -- directly comparable to the baryon tax. We report
# it in both LCDM (S8) and w0waCDM (the dark-energy FoM). No external prior,
# full OTHER systematics, full Gaussian+SSC+cNG cov throughout. The question:
# of the two cosmic-shear astrophysical systematics, which actually limits S8?
def ia_tax_points():
    out = {}
    # LCDM: S8 tax
    lm = RES / "lcdm_no_prior" / "forecast.json"
    lf = RES / "unions_noia_lcdm" / "forecast.json"
    if lm.exists() and lf.exists():
        dm, df = load(lm), load(lf)
        out["lcdm"] = {
            "S8_ia_marg": round(dm["sigmas"]["S8"], 5),
            "S8_ia_fixed": round(df["sigmas"]["S8"], 5),
            "ia_tax_s8_pct": round(
                100.0 * (dm["sigmas"]["S8"] / df["sigmas"]["S8"] - 1.0), 1
            ),
            "Om_ia_marg": round(dm["sigmas"]["Omega_m"], 5),
            "Om_ia_fixed": round(df["sigmas"]["Omega_m"], 5),
        }
    # w0waCDM: S8 + dark-energy FoM tax
    wm = RES / "fiducial_no_prior" / "forecast.json"
    wf = RES / "unions_noia_w0wa" / "forecast.json"
    if wm.exists() and wf.exists():
        dm, df = load(wm), load(wf)
        fom_m, fom_f = dm.get("fom_w0_wa"), df.get("fom_w0_wa")
        w = {
            "S8_ia_marg": round(dm["sigmas"]["S8"], 5),
            "S8_ia_fixed": round(df["sigmas"]["S8"], 5),
            "ia_tax_s8_pct": round(
                100.0 * (dm["sigmas"]["S8"] / df["sigmas"]["S8"] - 1.0), 1
            ),
        }
        if fom_m and fom_f:
            w["fom_ia_marg"] = round(fom_m, 3)
            w["fom_ia_fixed"] = round(fom_f, 3)
            w["ia_tax_fom_pct"] = round(100.0 * (1.0 - fom_m / fom_f), 1)
        out["w0wa"] = w
    return out


# ---- probe decomposition: what the SPHEREx-enabled 3x2pt buys over shear alone ----
# The project's headline question. SPHEREx's precise per-object redshifts are what
# make the UNIONS lens sample usable for clustering (w) and galaxy-galaxy lensing
# (gamma_t) at all; without them UNIONS is a cosmic-shear-only survey. So the
# value of SPHEREx, in its most fundamental form, is the gap between shear-only and
# the full 3x2pt -- BEFORE asking how precise the lens redshifts must be (the
# precision sweeps below). We isolate it cleanly: the shear-only configs are
# identical to the 3x2pt baselines in every respect (same cosmology, systematics,
# scale cuts, full Gaussian+SSC+cNG covariance, no external prior) EXCEPT the probe
# set, so the difference is purely the clustering+GGL information SPHEREx unlocks.
# Reported in both LCDM (S8, Omega_m) and w0waCDM (the dark-energy FoM).
def probe_decomposition():
    out = {}
    pairs = {
        "lcdm": ("unions_shearonly_lcdm", "lcdm_no_prior"),
        "w0wa": ("unions_shearonly_w0wa", "fiducial_no_prior"),
    }
    for key, (so_name, full_name) in pairs.items():
        so_f, full_f = (
            RES / so_name / "forecast.json",
            RES / full_name / "forecast.json",
        )
        if not (so_f.exists() and full_f.exists()):
            continue
        so, full = load(so_f), load(full_f)
        blk = {
            "shear_only": {p: round(v, 5) for p, v in so["sigmas"].items()},
            "full_3x2pt": {p: round(v, 5) for p, v in full["sigmas"].items()},
            # ratio < 1 means the 3x2pt tightens the error by that factor
            "ratio": {
                p: round(full["sigmas"][p] / so["sigmas"][p], 3)
                for p in full["sigmas"]
                if so["sigmas"].get(p)
            },
        }
        if so.get("fom_s8_omega_m") and full.get("fom_s8_omega_m"):
            blk["fom_s8_omega_m"] = {
                "shear_only": round(so["fom_s8_omega_m"], 1),
                "full_3x2pt": round(full["fom_s8_omega_m"], 1),
                "gain": round(full["fom_s8_omega_m"] / so["fom_s8_omega_m"], 2),
            }
        if so.get("fom_w0_wa") and full.get("fom_w0_wa"):
            blk["fom_w0_wa"] = {
                "shear_only": round(so["fom_w0_wa"], 3),
                "full_3x2pt": round(full["fom_w0_wa"], 3),
                "gain": round(full["fom_w0_wa"] / so["fom_w0_wa"], 2),
            }
        out[key] = blk
    return out


def planck_combination():
    """What a CMB (Planck) prior adds to the standalone UNIONS 3x2pt -- and,
    crucially, whether SPHEREx's clustering+GGL value survives it. Four corners:
    (3x2pt / shear-only) x (no prior / +Planck), all else identical (LCDM
    [S8,Omega_m], full systematics, full Gaussian+SSC+cNG cov). The Planck prior
    is the 2018 base-LCDM diagonal sigma(S8)=0.013, sigma(Omega_m)=0.007
    (TT,TE,EE+lowE). The SPHEREx gain (shear-only -> 3x2pt) is computed BOTH with
    and without the prior: the standalone gain is the headline probe-decomposition
    number, but the marginal value of SPHEREx's clustering is whatever it adds ON
    TOP of a CMB prior, since the biggest thing the lens clustering buys (Omega_m,
    via breaking sigma8-Omega_m) is also exactly what Planck pins down."""
    names = {
        "full_noprior": "lcdm_no_prior",
        "full_planck": "unions_planck_lcdm",
        "shear_noprior": "unions_shearonly_lcdm",
        "shear_planck": "unions_planck_shearonly_lcdm",
    }
    fs = {k: RES / v / "forecast.json" for k, v in names.items()}
    if not all(f.exists() for f in fs.values()):
        return None
    d = {k: load(f) for k, f in fs.items()}

    def corner(k):
        b = {p: round(v, 5) for p, v in d[k]["sigmas"].items()}
        if d[k].get("fom_s8_omega_m"):
            b["fom_s8_omega_m"] = round(d[k]["fom_s8_omega_m"], 1)
        return b

    out = {
        "planck_sigmas": {"S8": 0.013, "Omega_m": 0.007},
        "corners": {k: corner(k) for k in names},
    }
    # SPHEREx gain (shear-only -> 3x2pt) with and without the Planck prior.
    for tag, (so, full) in {
        "no_prior": ("shear_noprior", "full_noprior"),
        "planck": ("shear_planck", "full_planck"),
    }.items():
        g = {
            p: round(d[full]["sigmas"][p] / d[so]["sigmas"][p], 3)
            for p in d[full]["sigmas"]
            if d[so]["sigmas"].get(p)
        }
        if d[so].get("fom_s8_omega_m") and d[full].get("fom_s8_omega_m"):
            g["fom_s8_omega_m"] = round(
                d[full]["fom_s8_omega_m"] / d[so]["fom_s8_omega_m"], 2
            )
        out.setdefault("spherex_gain", {})[tag] = g
    # What Planck adds to the standalone 3x2pt.
    out["planck_gain_on_3x2pt"] = {
        p: round(d["full_planck"]["sigmas"][p] / d["full_noprior"]["sigmas"][p], 3)
        for p in d["full_planck"]["sigmas"]
        if d["full_noprior"]["sigmas"].get(p)
    }
    if d["full_planck"].get("fom_s8_omega_m") and d["full_noprior"].get(
        "fom_s8_omega_m"
    ):
        out["planck_gain_on_3x2pt"]["fom_s8_omega_m"] = round(
            d["full_planck"]["fom_s8_omega_m"] / d["full_noprior"]["fom_s8_omega_m"], 2
        )
    return out


def planck_combination_w0wa():
    """The dark-energy counterpart of planck_combination(): does SPHEREx's
    FoM(w0,wa) gain SURVIVE a CMB prior, where the LCDM Omega_m gain collapsed?
    Same four corners (3x2pt / shear-only) x (no prior / +Planck), marginalized
    in w0waCDM, all else identical (full systematics, full Gaussian+SSC+cNG cov).
    The Planck prior is the SAME 2018 base-LCDM diagonal sigma(S8)=0.013,
    sigma(Omega_m)=0.007 -- applied ONLY to {S8,Omega_m}, because Planck has a
    geometric degeneracy in w0-wa and does not pin the equation of state. So the
    prediction is the opposite of LCDM: Planck cannot pre-empt the w0-wa
    directions SPHEREx's clustering+GGL geometry constrains, so the dark-energy
    FoM gain should largely survive the prior."""
    names = {
        "full_noprior": "fiducial_no_prior",
        "full_planck": "unions_planck_w0wa",
        "shear_noprior": "unions_shearonly_w0wa",
        "shear_planck": "unions_planck_shearonly_w0wa",
    }
    fs = {k: RES / v / "forecast.json" for k, v in names.items()}
    if not all(f.exists() for f in fs.values()):
        return None
    d = {k: load(f) for k, f in fs.items()}

    def corner(k):
        b = {p: round(v, 5) for p, v in d[k]["sigmas"].items()}
        if d[k].get("fom_w0_wa"):
            b["fom_w0_wa"] = round(d[k]["fom_w0_wa"], 3)
        return b

    out = {
        "planck_sigmas": {"S8": 0.013, "Omega_m": 0.007},
        "corners": {k: corner(k) for k in names},
    }
    # SPHEREx gain (shear-only -> 3x2pt) on FoM(w0,wa), with and without Planck.
    for tag, (so, full) in {
        "no_prior": ("shear_noprior", "full_noprior"),
        "planck": ("shear_planck", "full_planck"),
    }.items():
        g = {
            p: round(d[full]["sigmas"][p] / d[so]["sigmas"][p], 3)
            for p in d[full]["sigmas"]
            if d[so]["sigmas"].get(p)
        }
        if d[so].get("fom_w0_wa") and d[full].get("fom_w0_wa"):
            g["fom_w0_wa"] = round(d[full]["fom_w0_wa"] / d[so]["fom_w0_wa"], 2)
        out.setdefault("spherex_gain", {})[tag] = g
    # What Planck adds to the standalone 3x2pt FoM(w0,wa).
    out["planck_gain_on_3x2pt"] = {
        p: round(d["full_planck"]["sigmas"][p] / d["full_noprior"]["sigmas"][p], 3)
        for p in d["full_planck"]["sigmas"]
        if d["full_noprior"]["sigmas"].get(p)
    }
    if d["full_planck"].get("fom_w0_wa") and d["full_noprior"].get("fom_w0_wa"):
        out["planck_gain_on_3x2pt"]["fom_w0_wa"] = round(
            d["full_planck"]["fom_w0_wa"] / d["full_noprior"]["fom_w0_wa"], 2
        )
    return out


def planck_fisher_combination():
    """The faithful upgrade of the two diagonal-prior Planck studies: replace the
    diagonal {S8,Omega_m} Gaussian with a genuine off-diagonal CMB Fisher from
    CAMB primary anisotropies (data/external/planck_fisher.json,
    scripts/build_planck_fisher.py), calibrated so its LambdaCDM {S8,Omega_m}
    block reproduces published Planck sigma's (0.0138, 0.0070) with the real +0.86
    correlation. The point is the w0waCDM case: the diagonal prior carries LITERALLY
    ZERO information on w0,wa, so its "+Planck" baseline cannot represent the CMB's
    geometric w0-wa leg. The full Fisher does -- so it both (a) tests the claim that
    SPHEREx's FoM(w0,wa) gain survives a CMB prior, with a prior that actually
    constrains w0wa, and (b) reveals how much the diagonal prior understated the
    absolute reach of the UNIONS x SPHEREx + Planck combination.

    Same eight corners as the two diagonal studies, with priors.external=planck_fisher:
    (3x2pt / shear-only) x LCDM/w0wa. Reports the full-Fisher SPHEREx marginal gains
    and the diagonal->full-Fisher contrast on the headline FoMs."""
    groups = {
        "lcdm": {
            "fom_key": "fom_s8_omega_m",
            "full": "unions_planckf_lcdm",
            "shear": "unions_planckf_shearonly_lcdm",
            "full_noprior": "lcdm_no_prior",
            "shear_noprior": "unions_shearonly_lcdm",
            "diag_full": "unions_planck_lcdm",
            "diag_shear": "unions_planck_shearonly_lcdm",
        },
        "w0wa": {
            "fom_key": "fom_w0_wa",
            "full": "unions_planckf_w0wa",
            "shear": "unions_planckf_shearonly_w0wa",
            "full_noprior": "fiducial_no_prior",
            "shear_noprior": "unions_shearonly_w0wa",
            "diag_full": "unions_planck_w0wa",
            "diag_shear": "unions_planck_shearonly_w0wa",
        },
    }
    # load the calibrated CMB Fisher validation block for provenance
    pf = ROOT / "data" / "external" / "planck_fisher.json"
    cmb_val = load(pf)["_provenance"]["validation"] if pf.exists() else {}
    out = {"cmb_fisher_validation": cmb_val, "groups": {}}
    for gname, g in groups.items():
        fk = g["fom_key"]
        paths = {k: RES / v / "forecast.json" for k, v in g.items() if k != "fom_key"}
        if not all(p.exists() for p in paths.values()):
            return None
        d = {k: load(p) for k, p in paths.items()}

        def fom(k):
            return d[k].get(fk)

        def gain(full, shear):
            r = {
                p: round(d[full]["sigmas"][p] / d[shear]["sigmas"][p], 3)
                for p in d[full]["sigmas"]
                if d[shear]["sigmas"].get(p)
            }
            if fom(full) and fom(shear):
                r["fom"] = round(fom(full) / fom(shear), 2)
            return r

        blk = {
            "corners": {
                k: {
                    **{p: round(v, 5) for p, v in d[k]["sigmas"].items()},
                    "fom": round(fom(k), 2) if fom(k) else None,
                }
                for k in [
                    "full",
                    "shear",
                    "full_noprior",
                    "shear_noprior",
                    "diag_full",
                    "diag_shear",
                ]
            },
            # SPHEREx marginal gain (shear-only -> 3x2pt) at three prior levels.
            "spherex_gain": {
                "no_prior": gain("full_noprior", "shear_noprior"),
                "planck_diag": gain("diag_full", "diag_shear"),
                "planck_fisher": gain("full", "shear"),
            },
            # What the CMB adds to the standalone 3x2pt: diagonal vs full Fisher.
            "planck_gain_on_3x2pt": {
                "diag": round(fom("diag_full") / fom("full_noprior"), 2),
                "fisher": round(fom("full") / fom("full_noprior"), 2),
            },
        }
        out["groups"][gname] = blk
    return out


def modified_gravity():
    """mu-Sigma modified gravity: 3x2pt vs shear-only. mu_0 scales the growth /
    Poisson source (clustering + GGL), sigma_0 the lensing / Weyl source (shear +
    GGL). Cosmic shear feels only the lensing combination, so it cannot separate
    mu from sigma; the clustering + GGL that SPHEREx's lens redshifts enable break
    the degeneracy. Both configs share cosmology, the full 26-param systematics,
    scale cuts and full Gaussian+SSC+cNG covariance -- the only difference is the
    probe set, so the gap is exactly what SPHEREx buys for testing gravity.
    (halofit, GR-calibrated, is kept as the nonlinear prescription -- a deliberate
    small-scale approximation standard in mu-Sigma Fisher forecasts.)"""
    so_f = RES / "unions_musigma_shearonly_lcdm" / "forecast.json"
    full_f = RES / "unions_musigma_lcdm" / "forecast.json"
    if not (so_f.exists() and full_f.exists()):
        return None
    so, full = load(so_f), load(full_f)
    blk = {
        "shear_only": {p: round(v, 5) for p, v in so["sigmas"].items()},
        "full_3x2pt": {p: round(v, 5) for p, v in full["sigmas"].items()},
        "ratio": {
            p: round(full["sigmas"][p] / so["sigmas"][p], 3)
            for p in full["sigmas"]
            if so["sigmas"].get(p)
        },
    }
    for fk in ("fom_mu0_sigma0", "fom_s8_omega_m"):
        if so.get(fk) and full.get(fk):
            blk[fk] = {
                "shear_only": round(so[fk], 3),
                "full_3x2pt": round(full[fk], 3),
                "gain": round(full[fk] / so[fk], 2),
            }
    return blk


def neutrino_mass():
    """Total neutrino mass m_nu as a cosmology axis: 3x2pt vs shear-only.
    Massive neutrinos free-stream and suppress small-scale growth -- the same
    growth signal the 3x2pt measures -- so m_nu is degenerate with S8 and is a
    natural Stage-IV 3x2pt target. Lens clustering + GGL (which SPHEREx's lens
    redshifts enable) add growth information at the scales where free-streaming
    bites, beyond what cosmic shear alone carries. Both configs share cosmology
    (fiducial m_nu=0.06 eV, three degenerate species), the full 26-param
    systematics, scale cuts and full Gaussian+SSC+cNG covariance -- only the
    probe set differs, so the gap is what SPHEREx buys for the neutrino mass.
    (The EH98 transfer function, which models neutrino free-streaming, is kept
    for pipeline consistency -- a deliberate approximation vs a Boltzmann
    transfer, parallel to the halofit choice for mu-Sigma.)"""
    so_f = RES / "unions_mnu_shearonly_lcdm" / "forecast.json"
    full_f = RES / "unions_mnu_lcdm" / "forecast.json"
    if not (so_f.exists() and full_f.exists()):
        return None
    so, full = load(so_f), load(full_f)
    blk = {
        "m_nu_fid": 0.06,
        "shear_only": {p: round(v, 5) for p, v in so["sigmas"].items()},
        "full_3x2pt": {p: round(v, 5) for p, v in full["sigmas"].items()},
        "ratio": {
            p: round(full["sigmas"][p] / so["sigmas"][p], 3)
            for p in full["sigmas"]
            if so["sigmas"].get(p)
        },
    }
    # S8 inflation from marginalizing m_nu vs the m_nu-fixed LCDM baseline.
    base_f = RES / "lcdm_no_prior" / "forecast.json"
    if base_f.exists():
        base = load(base_f)
        if base["sigmas"].get("S8"):
            blk["s8_fixed_mnu"] = round(base["sigmas"]["S8"], 5)
            blk["s8_marg_mnu"] = round(full["sigmas"]["S8"], 5)
            blk["s8_inflation"] = round(full["sigmas"]["S8"] / base["sigmas"]["S8"], 3)
    return blk


def design_optimized_cosmology():
    """Connect the two capstones: does the design-optimized survey lift the
    MODIFIED-GRAVITY and NEUTRINO-MASS reach the way it lifts S8 and the
    dark-energy FoM? The design capstone (design_optimized / _w0wa) pushed the
    three separable noise-channel knobs -- 9800 deg^2 + 6 source bins + 6 SPHEREx
    lens bins -- and won x2.0 on FoM(S8,Om) and x2.16 on FoM(w0,wa). The science
    capstone (science_reach) measured what SPHEREx buys per axis, but only at the
    FIDUCIAL 4900 deg^2 / 4-bin survey. This block runs the two non-LCDM/-w0wa
    cosmology axes -- mu-Sigma and m_nu -- at the same design-optimized corner
    (unions_optall_musigma_lcdm, unions_optall_mnu_lcdm) and reports the gain over
    the fiducial-survey runs (unions_musigma_lcdm, unions_mnu_lcdm), all else
    identical (full 26-param systematics, full Gaussian+SSC+cNG, no prior). The
    question: do the survey-design knobs carry over to the growth-vs-geometry
    cosmology targets, and by how much vs the +100% they buy the S8/DE FoMs?"""
    pairs = {
        "musigma": (
            "unions_musigma_lcdm",
            "unions_optall_musigma_lcdm",
            "fom_mu0_sigma0",
        ),
        "mnu": ("unions_mnu_lcdm", "unions_optall_mnu_lcdm", None),
    }
    out = {}
    for key, (fid_c, opt_c, fom_k) in pairs.items():
        ff = RES / fid_c / "forecast.json"
        of = RES / opt_c / "forecast.json"
        if not (ff.exists() and of.exists()):
            return None
        fid, opt = load(ff), load(of)
        blk = {
            "fiducial": {p: round(v, 5) for p, v in fid["sigmas"].items()},
            "optimized": {p: round(v, 5) for p, v in opt["sigmas"].items()},
            # sigma ratio fid/opt > 1 means the optimized survey is tighter.
            "sigma_gain": {
                p: round(fid["sigmas"][p] / opt["sigmas"][p], 3)
                for p in opt["sigmas"]
                if fid["sigmas"].get(p)
            },
        }
        if fom_k and fid.get(fom_k) and opt.get(fom_k):
            blk["fom_key"] = fom_k
            blk["fom"] = {
                "fiducial": round(fid[fom_k], 3),
                "optimized": round(opt[fom_k], 3),
                "gain": round(opt[fom_k] / fid[fom_k], 2),
            }
        out[key] = blk
    return out


def darkenergy_neutrino():
    """Joint dark-energy + neutrino-mass cross-tax. Every cosmology axis above is
    run in isolation (w0wa against an LCDM-mnu-fixed background; m_nu against an
    LCDM dark-energy-fixed background). But the equation of state (w0,wa) and the
    neutrino mass both act on late-time growth/geometry -- dark energy sets the
    expansion the lensing kernel rides on, massive neutrinos suppress small-scale
    growth -- so the two are mutually degenerate. This block measures the cross-tax
    by comparing the joint run (S8,Omega_m,w0,wa,m_nu marginalized together) against
    the two single-axis runs, all sharing cosmology, the full 26-param systematics,
    scale cuts and full Gaussian+SSC+cNG covariance, no external prior:
      - mnu_tax_from_de:  sigma(m_nu)_joint / sigma(m_nu) at fixed (w0,wa) -- how
        much opening dark energy loosens the neutrino-mass reach.
      - fom_tax_from_mnu: FoM(w0,wa)_joint / FoM(w0,wa) at fixed m_nu -- how much
        marginalizing the neutrino mass loosens the dark-energy ellipse.
    A ratio far from 1 / 1 means the two Stage-IV targets compete for the same
    growth information; near 1 means they are separable line items."""
    joint_f = RES / "unions_w0wa_mnu_lcdm" / "forecast.json"
    mnu_f = RES / "unions_mnu_lcdm" / "forecast.json"  # w0,wa fixed
    w0wa_f = RES / "fiducial_no_prior" / "forecast.json"  # m_nu fixed
    if not (joint_f.exists() and mnu_f.exists() and w0wa_f.exists()):
        return None
    joint, mnu, w0wa = load(joint_f), load(mnu_f), load(w0wa_f)
    blk = {
        "m_nu_fid": 0.06,
        "joint": {p: round(v, 5) for p, v in joint["sigmas"].items()},
        "mnu_only": {p: round(v, 5) for p, v in mnu["sigmas"].items()},
        "w0wa_only": {p: round(v, 5) for p, v in w0wa["sigmas"].items()},
    }
    blk["mnu_tax_from_de"] = round(joint["sigmas"]["m_nu"] / mnu["sigmas"]["m_nu"], 3)
    if joint.get("fom_w0_wa") and w0wa.get("fom_w0_wa"):
        blk["fom_w0_wa_joint"] = round(joint["fom_w0_wa"], 3)
        blk["fom_w0_wa_only"] = round(w0wa["fom_w0_wa"], 3)
        blk["fom_tax_from_mnu"] = round(joint["fom_w0_wa"] / w0wa["fom_w0_wa"], 3)
    # S8 cross-tax: marginalizing both vs the LCDM (both fixed) baseline.
    base_f = RES / "lcdm_no_prior" / "forecast.json"
    if base_f.exists():
        base = load(base_f)
        if base["sigmas"].get("S8"):
            blk["s8_base"] = round(base["sigmas"]["S8"], 5)
            blk["s8_joint"] = round(joint["sigmas"]["S8"], 5)
            blk["s8_inflation"] = round(joint["sigmas"]["S8"] / base["sigmas"]["S8"], 3)
    return blk


def darkenergy_modgrav():
    """Joint modified-gravity + dark-energy cross-tax -- the canonical Stage-IV
    degeneracy. The w0wa x m_nu study found two late-time growth axes compete
    mildly (~20% mutual tax); this pair is the strongest expected: a modified
    gravitational law (mu0 growth, sigma0 lensing) and an evolving equation of
    state (w0,wa) both reshape late-time growth AND the expansion the lensing
    kernel rides on, so they are far more degenerate than dark energy and
    neutrinos. This block compares the joint run (S8,Omega_m,mu0,sigma0,w0,wa
    marginalized together) against the two single-axis runs -- all sharing
    cosmology, the full 26-param systematics, scale cuts and full Gaussian+SSC+cNG
    covariance, no external prior:
      - mg_tax_from_de:  FoM(mu0,sigma0)_joint / FoM(mu0,sigma0) at fixed (w0,wa)
        -- how much opening dark energy loosens the modified-gravity ellipse.
      - fom_tax_from_mg: FoM(w0,wa)_joint / FoM(w0,wa) at fixed (mu0,sigma0)
        -- how much opening modified gravity loosens the dark-energy ellipse.
    A near-symmetric collapse far below 1 means the two targets cannibalize the
    same late-time information -- the opposite end of the spectrum from the
    near-separable noise-channel design knobs."""
    joint_f = RES / "unions_musigma_w0wa_lcdm" / "forecast.json"
    mg_f = RES / "unions_musigma_lcdm" / "forecast.json"  # w0,wa fixed
    de_f = RES / "fiducial_no_prior" / "forecast.json"  # mu0,sigma0 fixed
    if not (joint_f.exists() and mg_f.exists() and de_f.exists()):
        return None
    joint, mg, de = load(joint_f), load(mg_f), load(de_f)
    blk = {
        "joint": {p: round(v, 5) for p, v in joint["sigmas"].items()},
        "mg_only": {p: round(v, 5) for p, v in mg["sigmas"].items()},
        "de_only": {p: round(v, 5) for p, v in de["sigmas"].items()},
        "fom_mu0_sigma0_joint": round(joint["fom_mu0_sigma0"], 4),
        "fom_mu0_sigma0_only": round(mg["fom_mu0_sigma0"], 4),
        "fom_w0_wa_joint": round(joint["fom_w0_wa"], 4),
        "fom_w0_wa_only": round(de["fom_w0_wa"], 4),
    }
    blk["mg_tax_from_de"] = round(joint["fom_mu0_sigma0"] / mg["fom_mu0_sigma0"], 3)
    blk["fom_tax_from_mg"] = round(joint["fom_w0_wa"] / de["fom_w0_wa"], 3)
    # S8 cross-tax: marginalizing both axes vs the LCDM (both fixed) baseline,
    # and whether the two inflations stack multiplicatively.
    base_f = RES / "lcdm_no_prior" / "forecast.json"
    if base_f.exists():
        base = load(base_f)
        if base["sigmas"].get("S8"):
            b, j = base["sigmas"]["S8"], joint["sigmas"]["S8"]
            mg_infl = mg["sigmas"]["S8"] / b
            de_infl = de["sigmas"]["S8"] / b
            blk["s8_base"] = round(b, 5)
            blk["s8_joint"] = round(j, 5)
            blk["s8_inflation"] = round(j / b, 3)
            blk["s8_mg_inflation"] = round(mg_infl, 3)
            blk["s8_de_inflation"] = round(de_infl, 3)
            blk["s8_prediction"] = round(b * mg_infl * de_infl, 5)
            blk["s8_interaction"] = round((j / b) / (mg_infl * de_infl), 3)
    return blk


def modgrav_neutrino():
    """Joint modified-gravity + neutrino-mass cross-tax -- the third edge of the
    cosmology cross-axis triangle (w0wa x m_nu and mu-Sigma x w0wa being the
    others). Both the growth modification mu0 and massive-neutrino free-streaming
    suppress SMALL-SCALE GROWTH, so (mu0,sigma0) and m_nu should compete on the
    growth direction. Compares the joint run (S8,Omega_m,mu0,sigma0,m_nu
    marginalized together) against the two single-axis runs, all sharing
    cosmology, full 26-param systematics, scale cuts and full Gaussian+SSC+cNG
    covariance, no external prior:
      - mg_tax_from_mnu: FoM(mu0,sigma0)_joint / FoM(mu0,sigma0) at fixed m_nu --
        how much opening the neutrino mass loosens the modified-gravity ellipse.
      - mnu_tax_from_mg: sigma(m_nu)_joint / sigma(m_nu) at fixed (mu0,sigma0) --
        how much opening modified gravity loosens the neutrino-mass reach."""
    joint_f = RES / "unions_musigma_mnu_lcdm" / "forecast.json"
    mg_f = RES / "unions_musigma_lcdm" / "forecast.json"  # m_nu fixed
    nu_f = RES / "unions_mnu_lcdm" / "forecast.json"  # mu0,sigma0 fixed
    if not (joint_f.exists() and mg_f.exists() and nu_f.exists()):
        return None
    joint, mg, nu = load(joint_f), load(mg_f), load(nu_f)
    blk = {
        "m_nu_fid": 0.06,
        "joint": {p: round(v, 5) for p, v in joint["sigmas"].items()},
        "mg_only": {p: round(v, 5) for p, v in mg["sigmas"].items()},
        "mnu_only": {p: round(v, 5) for p, v in nu["sigmas"].items()},
        "fom_mu0_sigma0_joint": round(joint["fom_mu0_sigma0"], 4),
        "fom_mu0_sigma0_only": round(mg["fom_mu0_sigma0"], 4),
    }
    blk["mg_tax_from_mnu"] = round(joint["fom_mu0_sigma0"] / mg["fom_mu0_sigma0"], 3)
    blk["mnu_tax_from_mg"] = round(joint["sigmas"]["m_nu"] / nu["sigmas"]["m_nu"], 3)
    base_f = RES / "lcdm_no_prior" / "forecast.json"
    if base_f.exists():
        base = load(base_f)
        if base["sigmas"].get("S8"):
            b, j = base["sigmas"]["S8"], joint["sigmas"]["S8"]
            mg_infl = mg["sigmas"]["S8"] / b
            nu_infl = nu["sigmas"]["S8"] / b
            blk["s8_base"] = round(b, 5)
            blk["s8_joint"] = round(j, 5)
            blk["s8_inflation"] = round(j / b, 3)
            blk["s8_prediction"] = round(b * mg_infl * nu_infl, 5)
            blk["s8_interaction"] = round((j / b) / (mg_infl * nu_infl), 3)
    return blk


def planck_fisher_cosmology_axes():
    """Extends the full-Fisher Planck combination from LCDM/w0wa to the two
    remaining cosmology axes -- modified gravity (mu-Sigma) and neutrino mass.
    The CMB primary-anisotropy Fisher constrains {S8,Omega_m} only; late-time
    mu0/sigma0 and m_nu get NO direct CMB prior (the calibrated Fisher is a
    GR+w0wa basis), exactly as _planck_fisher_block in forecast.py applies it.
    So this asks the per-axis "what does SPHEREx buy, standalone vs +Planck"
    question for the two axes the LCDM/w0wa study left out:

      - mu-Sigma is a growth-vs-geometry test the CMB cannot pin (late-time
        phenomenology), so by the same logic that made the w0wa FoM gain SURVIVE
        the prior, the FoM(mu0,sigma0) SPHEREx gain should survive too -- the
        opposite of the LCDM Omega_m collapse.
      - m_nu shares the S8 degeneracy the CMB DOES pin, so the prior should
        partly buy back sigma(m_nu) and shrink (but not erase) the SPHEREx gain,
        intermediate between the Omega_m collapse and the w0wa survival.

    Four corners per axis: (3x2pt / shear-only) x (no prior / +Planck Fisher),
    all else identical to the standalone musigma/mnu runs. Reports the SPHEREx
    marginal gain (shear-only -> 3x2pt) at both prior levels on the axis FoM /
    sigma, plus what Planck adds to the standalone 3x2pt."""
    axes = {
        "musigma": {
            "metric": "fom_mu0_sigma0",
            "metric_kind": "fom",
            "full": "unions_planckf_musigma_lcdm",
            "shear": "unions_planckf_musigma_shearonly_lcdm",
            "full_noprior": "unions_musigma_lcdm",
            "shear_noprior": "unions_musigma_shearonly_lcdm",
        },
        "mnu": {
            "metric": "m_nu",
            "metric_kind": "sigma",
            "full": "unions_planckf_mnu_lcdm",
            "shear": "unions_planckf_mnu_shearonly_lcdm",
            "full_noprior": "unions_mnu_lcdm",
            "shear_noprior": "unions_mnu_shearonly_lcdm",
        },
    }
    out = {}
    for aname, a in axes.items():
        paths = {
            k: RES / v / "forecast.json"
            for k, v in a.items()
            if k not in ("metric", "metric_kind")
        }
        if not all(p.exists() for p in paths.values()):
            return None
        d = {k: load(p) for k, p in paths.items()}
        mk, kind = a["metric"], a["metric_kind"]

        def metric(k):
            return d[k][mk] if kind == "fom" else d[k]["sigmas"][mk]

        def gain(full, shear):
            # normalize so >1 always means SPHEREx tightens: FoM full/shear,
            # sigma shear/full.
            m_full, m_shear = metric(full), metric(shear)
            g = (m_full / m_shear) if kind == "fom" else (m_shear / m_full)
            r = {"metric": round(g, 3)}
            r["sigmas"] = {
                p: round(d[full]["sigmas"][p] / d[shear]["sigmas"][p], 3)
                for p in d[full]["sigmas"]
                if d[shear]["sigmas"].get(p)
            }
            return r

        out[aname] = {
            "metric_name": mk,
            "metric_kind": kind,
            "corners": {
                k: {
                    **{p: round(v, 5) for p, v in d[k]["sigmas"].items()},
                    mk: round(metric(k), 4),
                }
                for k in ("full", "shear", "full_noprior", "shear_noprior")
            },
            "spherex_gain": {
                "no_prior": gain("full_noprior", "shear_noprior"),
                "planck_fisher": gain("full", "shear"),
            },
            # what Planck adds to the standalone 3x2pt on the axis metric
            "planck_on_3x2pt": round(
                (metric("full") / metric("full_noprior"))
                if kind == "fom"
                else (metric("full_noprior") / metric("full")),
                3,
            ),
        }
    return out


def agnostic_cosmology():
    """The fully cosmology-AGNOSTIC Stage-IV forecast -- the closure of the
    cross-axis triangle. The triangle (darkenergy_modgrav / darkenergy_neutrino /
    modgrav_neutrino) measured the three beyond-LCDM extensions PAIRWISE; this
    opens ALL THREE at once: marginalize w0, wa, mu0, sigma0, m_nu jointly with
    S8, Omega_m (7 cosmology params), full 26-param systematics, full
    Gaussian+SSC+cNG covariance. Three corners:
      - standalone 3x2pt (unions_agnostic_lcdm) -- the conservative floor on
        every axis when nothing is assumed;
      - shear-only control (unions_agnostic_shearonly_lcdm) -- the agnostic
        member of the probe decomposition: what SPHEREx's lens clustering+GGL
        buys in the hardest case;
      - +Planck full off-diagonal CMB Fisher (unions_agnostic_planckf_lcdm) --
        does the CMB rescue a forecast the standalone 3x2pt cannot constrain?
    Also reports the cost of agnosticism: each metric for the triple vs the
    single-axis run that opens only that one extension (S8 LCDM lcdm_no_prior,
    FoM(w0,wa) fiducial_no_prior, FoM(mu0,sigma0) unions_musigma_lcdm, sigma(m_nu)
    unions_mnu_lcdm)."""
    f3 = RES / "unions_agnostic_lcdm" / "forecast.json"
    fsh = RES / "unions_agnostic_shearonly_lcdm" / "forecast.json"
    fpl = RES / "unions_agnostic_planckf_lcdm" / "forecast.json"
    if not (f3.exists() and fsh.exists() and fpl.exists()):
        return None
    d3, dsh, dpl = load(f3), load(fsh), load(fpl)

    def pack(d):
        return {
            **{p: round(v, 5) for p, v in d["sigmas"].items()},
            "fom_s8_omega_m": round(d["fom_s8_omega_m"], 2),
            "fom_w0_wa": round(d["fom_w0_wa"], 4),
            "fom_mu0_sigma0": round(d.get("fom_mu0_sigma0", float("nan")), 4),
        }

    blk = {
        "m_nu_fid": 0.06,
        "standalone": pack(d3),
        "shear_only": pack(dsh),
        "planck_fisher": pack(dpl),
    }
    # SPHEREx marginal gain in the agnostic case (shear-only -> 3x2pt), normalized
    # so >1 always means SPHEREx tightens.
    blk["spherex_gain"] = {
        "S8": round(dsh["sigmas"]["S8"] / d3["sigmas"]["S8"], 3),
        "fom_s8_omega_m": round(d3["fom_s8_omega_m"] / dsh["fom_s8_omega_m"], 3),
        "fom_w0_wa": round(d3["fom_w0_wa"] / dsh["fom_w0_wa"], 3),
        "fom_mu0_sigma0": round(d3["fom_mu0_sigma0"] / dsh["fom_mu0_sigma0"], 3),
        "m_nu": round(dsh["sigmas"]["m_nu"] / d3["sigmas"]["m_nu"], 3),
    }
    # Planck rescue: +Planck vs standalone 3x2pt.
    blk["planck_rescue"] = {
        "S8": round(d3["sigmas"]["S8"] / dpl["sigmas"]["S8"], 3),
        "fom_s8_omega_m": round(dpl["fom_s8_omega_m"] / d3["fom_s8_omega_m"], 3),
        "fom_w0_wa": round(dpl["fom_w0_wa"] / d3["fom_w0_wa"], 3),
        "fom_mu0_sigma0": round(dpl["fom_mu0_sigma0"] / d3["fom_mu0_sigma0"], 3),
        "m_nu": round(d3["sigmas"]["m_nu"] / dpl["sigmas"]["m_nu"], 3),
    }
    # Cost of agnosticism: triple standalone vs the single-axis run that opens
    # only that extension (normalized so >1 = the triple is worse / looser).
    single = {
        "S8": (RES / "lcdm_no_prior" / "forecast.json", "S8", "sigma"),
        "fom_w0_wa": (RES / "fiducial_no_prior" / "forecast.json", "fom_w0_wa", "fom"),
        "fom_mu0_sigma0": (
            RES / "unions_musigma_lcdm" / "forecast.json",
            "fom_mu0_sigma0",
            "fom",
        ),
        "m_nu": (RES / "unions_mnu_lcdm" / "forecast.json", "m_nu", "sigma"),
    }
    cost = {}
    for label, (path, key, kind) in single.items():
        if not path.exists():
            continue
        ds = load(path)
        if kind == "sigma":
            s_single = ds["sigmas"][key]
            s_triple = d3["sigmas"][key]
            cost[label] = {
                "single": round(s_single, 5),
                "triple": round(s_triple, 5),
                "ratio": round(s_triple / s_single, 2),
            }
        else:
            m_single = ds[key]
            m_triple = d3[key]
            cost[label] = {
                "single": round(m_single, 4),
                "triple": round(m_triple, 4),
                "ratio": round(m_single / m_triple, 2),
            }
    blk["cost_of_agnosticism"] = cost
    return blk


exploration = {
    "agnostic_cosmology": agnostic_cosmology(),
    "probe_decomposition": probe_decomposition(),
    "planck_combination": planck_combination(),
    "planck_combination_w0wa": planck_combination_w0wa(),
    "planck_fisher_combination": planck_fisher_combination(),
    "planck_fisher_cosmology_axes": planck_fisher_cosmology_axes(),
    "modified_gravity": modified_gravity(),
    "neutrino_mass": neutrino_mass(),
    "darkenergy_neutrino": darkenergy_neutrino(),
    "darkenergy_modgrav": darkenergy_modgrav(),
    "modgrav_neutrino": modgrav_neutrino(),
    "design_optimized_cosmology": design_optimized_cosmology(),
    "source_neff": {
        "fiducial_neff": 4.96,
        "sigma_e": 0.27,
        "points": neff_sweep_points(),
    },
    "source_binning": {"points": srcbin_sweep_points()},
    "lensz_precision": lensz_sweep_points(),
    "lenswidth_precision": lenswidth_sweep_points(),
    "sourcez_precision": srcz_sweep_points(),
    "srcwidth_precision": srcwidth_sweep_points(),
    "shearcal_requirement": shearcal_sweep_points(),
    "calib_separability": calib_separability(),
    "amplitude_floor_redundancy": amplitude_floor_redundancy(),
    "amplitude_floor_triangle": amplitude_floor_triangle(),
    "design_optimized": design_optimized(),
    "design_optimized_w0wa": design_optimized_w0wa(),
    "design_planck_apex_w0wa": design_planck_apex_w0wa(),
    "shearcut_baryon": shearcut_sweep_points(),
    "ia_tax": ia_tax_points(),
    "survey_area": {"fiducial_area": 4900.0, "points": area_sweep_points()},
    "area_depth": areadepth_corners(),
    "darkenergy_area": darkenergy_area_points(),
    "darkenergy_area_depth": darkenergy_areadepth_corners(),
    "darkenergy_area_depth_lens": darkenergy_areadepth_lens_cube(),
}


# ---- harmonic vs real-space cut translation (constitution #5) ----
# DES-Y6 3x2pt is a real-space analysis (w, gamma_t, xi_pm with theta_min cuts);
# our default pipeline is harmonic and maps DES-Y6's physical R_min to a per-pair
# ell_max. src/realspace.py builds the SAME forecast in configuration space via a
# discrete Hankel transform used for both the data vector and the covariance
# (Gaussian Knox plus, under gaussian_ssc_cng, the SSC/cNG blocks projected
# through the same W), so the two paths share everything except the space the cut
# lives in (ell_max vs theta_min, both from the same R_min). The ratio is
# therefore the pure cut-translation cost. Each forecast_realspace.json carries
# its own same-grid harmonic reference at the SAME covariance model; the
# convergence artifact (Gaussian, separate study) shows the ratio vs
# theta-binning (reliable only while the dense real-space covariance stays
# well-conditioned, cov_cond < ~1e11).
def realspace_block(key):
    f = RES / key / "forecast_realspace.json"
    if not f.exists():
        return None
    d = load(f)
    hr = d["harmonic_reference"]
    blk = {
        "theta_min_arcmin": round(d["min_theta_arcmin"], 2),
        "theta_max_arcmin": round(d["max_theta_arcmin"], 1),
        "n_data_points": d["n_data_points"],
        "covariance_model": d.get("covariance_model", "gaussian"),
        "real": {p: round(v, 5) for p, v in d["sigmas"].items()},
        "harmonic": {p: round(v, 5) for p, v in hr["sigmas"].items()},
        "ratio": {p: round(r, 3) for p, r in d["real_over_harmonic"].items() if r},
    }
    conv = RES / key / "realspace_convergence.json"
    if conv.exists():
        cd = load(conv)
        blk["convergence"] = {
            "harmonic_S8": cd["harmonic_S8_gaussian_finegrid"],
            "headline": cd["headline"],
            "reliable_regime": cd["reliable_regime"],
            "points": cd["points"],
        }
    return blk


realspace = {k: realspace_block(k) for k in ("desy6like_lcdm", "kidslike_lcdm")}
realspace = {k: v for k, v in realspace.items() if v}


# ---- does a UNIONS survey-design lever survive the faithful real-space cut? ----
# The harmonic UNIONS area sweep (exploration["survey_area"]) found sub-sqrt(area)
# gains (SSC floor). The real-space cut keeps materially LESS small-scale info
# than the harmonic ell_max (the DES/KiDS comparison: ~30-46% looser). Re-running
# the area lever through src/realspace.py tests whether (a) the cut-translation
# cost is roughly area-independent and (b) the area-scaling CONCLUSION survives.
# Covariance is the FULL gaussian_ssc_cng on BOTH columns (src/realspace.py now
# projects the SSC/cNG blocks through the same Hankel weights as the data vector),
# so the SSC floor that flattens the harmonic area sweep is present here too and
# the ratio is the pure cut cost under the same covariance model.
def realspace_area_sweep():
    families = [
        (2450.0, "unions_area2450_lcdm"),
        (4900.0, "lcdm_no_prior"),
        (9800.0, "unions_area9800_lcdm"),
    ]
    pts = []
    for area, key in families:
        f = RES / key / "forecast_realspace.json"
        if not f.exists():
            continue
        d = load(f)
        hr = d["harmonic_reference"]
        pts.append(
            {
                "area": area,
                "covariance_model": d.get("covariance_model", "gaussian"),
                "real_S8": round(d["sigmas"]["S8"], 5),
                "harmonic_S8": round(hr["sigmas"]["S8"], 5),
                "ratio_S8": round(d["real_over_harmonic"].get("S8") or 0.0, 3),
                "n_data_points": d["n_data_points"],
                "fiducial": abs(area - 4900.0) < 1e-6,
            }
        )
    return pts


realspace_area = realspace_area_sweep()


# ---- does the lens-binning lever survive the faithful real-space cut? ----
# Harmonic full-cov found most S8 gain is 1->4 lens bins, with FoM(S8,Om) still
# rising to 6 bins (exploration tables). The lens binning enters the real-space
# data vector through w(theta) (lens x lens) and gamma_t(theta) (lens x source):
# more bins -> more pair entries and finer radial leverage, but each w/gamma_t
# pair also carries its own theta_min = R_min/chi(z_eff). Re-running the lever
# through src/realspace.py tests whether the 1->4->6 ordering survives the
# real-space theta_min cut (vs the harmonic ell_max). Full gaussian_ssc_cng
# covariance on both columns (same as the area sweep), so this is the faithful
# cut + full-covariance lens-binning lever, not the Gaussian limit.
def realspace_lens_sweep():
    families = [
        (1, "unions1bin_lcdm"),
        (4, "lcdm_no_prior"),
        (6, "lcdm_lens6_no_prior"),
    ]
    pts = []
    for n_bins, key in families:
        f = RES / key / "forecast_realspace.json"
        if not f.exists():
            continue
        d = load(f)
        hr = d["harmonic_reference"]
        pts.append(
            {
                "n_lens_bins": n_bins,
                "covariance_model": d.get("covariance_model", "gaussian"),
                "real_S8": round(d["sigmas"]["S8"], 5),
                "harmonic_S8": round(hr["sigmas"]["S8"], 5),
                "ratio_S8": round(d["real_over_harmonic"].get("S8") or 0.0, 3),
                "real_fom": round(d["fom_s8_omega_m"], 1)
                if d.get("fom_s8_omega_m")
                else None,
                "harmonic_fom": round(hr["fom_s8_omega_m"], 1)
                if hr.get("fom_s8_omega_m")
                else None,
                "n_data_points": d["n_data_points"],
                "fiducial": n_bins == 4,
            }
        )
    return pts


realspace_lens = realspace_lens_sweep()


# ---- the capstone: one ranked lever map synthesizing every sweep above ----
# Every section above isolates ONE knob; a reader who wants the survey-design
# punchline -- "of everything UNIONS and SPHEREx can choose, what moves the
# answer most?" -- has to read 13 tables. This block distills them into a single
# ranked view. Two classes:
#   * DESIGN  knobs UNIONS/SPHEREx invest in (area, depth, lens binning, source-
#             redshift calibration, SPHEREx lens-redshift calibration). The
#             "effect" is the change going from the LEAST- to the MOST-invested
#             end of the range each section actually swept.
#   * TAX     the cost of MARGINALIZING an astrophysical nuisance (baryons, IA)
#             or of an aggressive vs conservative shear scale cut. The "effect"
#             is fixed/conservative -> marginalized/aggressive.
# s8_pct is the signed % change in sigma(S8) (negative = tighter); fom_pct the
# signed % change in FoM(w0,wa) (positive = better). Numbers are pulled live from
# forecast.json so the map can never drift from the per-section tables. Sorted by
# |s8_pct| within each class so the binding levers float to the top.
def _sig(key, par="S8"):
    f = RES / key / "forecast.json"
    if not f.exists():
        return None
    return load(f)["sigmas"].get(par)


def _fom(key):
    f = RES / key / "forecast.json"
    if not f.exists():
        return None
    return load(f).get("fom_w0_wa")


def _pct(lo, hi):
    """% change going lo -> hi (the swept direction); None if either missing."""
    if lo is None or hi is None or lo == 0:
        return None
    return round(100.0 * (hi / lo - 1.0), 1)


def lever_summary():
    # (label, kind, range_text, s8_lo_key, s8_hi_key, fom_lo_key, fom_hi_key, verdict)
    # "lo"->"hi" is least- to most-invested for DESIGN, fixed->marg for TAX.
    specs = [
        (
            "UNIONS source-z calibration",
            "design",
            "δz prior 0.05 → 0.005 (10×)",
            "unions_srcz05_lcdm",
            "unions_srcz005_lcdm",
            "unions_srcz05_w0wa",
            "unions_srcz005_w0wa",
            "The S₈ floor. Sets cosmic shear directly; the single biggest lever on both S₈ and dark energy.",
        ),
        (
            "UNIONS shear-m calibration",
            "design",
            "σ(m) prior 0.05 → 0.006 (8×)",
            "unions_shearcal05_lcdm",
            "lcdm_no_prior",
            "unions_shearcal05_w0wa",
            "fiducial_no_prior",
            "Co-binding WL requirement with source-z: a pure shear-amplitude lever on S₈ (Ω_m untouched).",
        ),
        (
            "Survey area",
            "design",
            "2450 → 9800 deg² (4×)",
            "unions_area2450_lcdm",
            "unions_area9800_lcdm",
            "unions_area2450_w0wa",
            "unions_area9800_w0wa",
            "Top survey-design knob. Sub-√area (SSC floor) but still the biggest geometry lever.",
        ),
        (
            "Lens tomographic binning",
            "design",
            "1 → 6 SPHEREx bins",
            "unions1bin_lcdm",
            "lcdm_lens6_no_prior",
            "unions1bin_w0wa",
            "w0wa_lens6_no_prior",
            "Modest for S₈; a major dark-energy lever — radial leverage on the w₀–wₐ split.",
        ),
        (
            "Source density (depth)",
            "design",
            "n_eff 3 → 10 arcmin⁻²",
            "unions_neff3_lcdm",
            "unions_neff10_lcdm",
            None,
            None,
            "Shape-noise channel. Flattens fast past fiducial; separable from area.",
        ),
        (
            "Source tomographic binning",
            "design",
            "2 → 6 source bins",
            "unions_src2bin_lcdm",
            "unions_src6bin_lcdm",
            "unions_src2bin_w0wa",
            "unions_src6bin_w0wa",
            "Resolves the lensing kernel's z-evolution: a strong S₈ lever (diminishing past ~4 bins).",
        ),
        (
            "SPHEREx lens-z calibration",
            "design",
            "δz prior 0.05 → 0.005 (10×)",
            "unions_lensz05_lcdm",
            "lcdm_no_prior",
            "unions_lensz05_w0wa",
            "fiducial_no_prior",
            "Near-free for S₈ — SPHEREx's headroom — but ~14% of the dark-energy FoM.",
        ),
        (
            "Baryon feedback",
            "tax",
            "marginalize vs fix amplitude",
            "unions_rminss28_nobaryon_lcdm",
            "lcdm_no_prior",
            None,
            None,
            "The binding cosmic-shear systematic for S₈: small-scale shear info IS baryon-degenerate.",
        ),
        (
            "Cosmic-shear scale cut",
            "tax",
            "R_min 5.6 → 0.7 Mpc/h",
            "unions_rminss56_lcdm",
            "unions_rminss07_lcdm",
            None,
            None,
            "Trusting smaller scales barely helps — S₈ is baryon-limited, not scale-limited.",
        ),
        (
            "Intrinsic alignments",
            "tax",
            "marginalize vs fix amplitude",
            "unions_noia_lcdm",
            "lcdm_no_prior",
            "unions_noia_w0wa",
            "fiducial_no_prior",
            "Nearly free: the NLA redshift signature self-calibrates across shear bins.",
        ),
        (
            "Source n(z) width",
            "design",
            "broaden s_z 0 → 0.05",
            "lcdm_no_prior",
            "unions_srcwidth05_lcdm",
            "fiducial_no_prior",
            "unions_srcwidth05_w0wa",
            "Near-null. 3×2pt needs the source-bin centroid, not its width.",
        ),
        (
            "Lens n(z) width",
            "design",
            "broaden s_z 0 → 0.05",
            "lcdm_no_prior",
            "unions_lenswidth05_lcdm",
            "fiducial_no_prior",
            "unions_lenswidth05_w0wa",
            "Near-null for S₈ & FoM; the one lever that moves σ(Ω_m) (+17%) via lens clustering.",
        ),
    ]
    rows = []
    for label, kind, rng, s8lo, s8hi, fomlo, fomhi, verdict in specs:
        s8_pct = _pct(_sig(s8lo), _sig(s8hi))
        fom_pct = _pct(_fom(fomlo), _fom(fomhi)) if fomlo and fomhi else None
        if s8_pct is None:
            continue
        rows.append(
            {
                "lever": label,
                "kind": kind,
                "range": rng,
                "s8_pct": s8_pct,
                "fom_pct": fom_pct,
                "verdict": verdict,
            }
        )
    rows.sort(key=lambda r: -abs(r["s8_pct"]))
    return rows


lever_map = lever_summary()


def science_reach():
    """Capstone synthesis across every cosmology axis: for each science target,
    what the SPHEREx-enabled 3x2pt reaches and how much SPHEREx's lens redshifts
    (which unlock the clustering + GGL legs) buy over UNIONS shear-only. Pulled
    live from the same probe-decomposition / modified-gravity / neutrino-mass
    blocks as the per-axis tables, so it can never drift. Each row's `gain` is the
    factor by which the 3x2pt improves the target over shear-only, normalized so
    >1 always means "better" (full/shear for a FoM, shear/full for a sigma)."""
    pd = exploration.get("probe_decomposition") or {}
    mg = exploration.get("modified_gravity")
    nu = exploration.get("neutrino_mass")
    rows = []

    def add(target, cosmo, metric, shear, full, gain, verdict):
        if shear is None or full is None or not gain:
            return
        rows.append(
            {
                "target": target,
                "cosmology": cosmo,
                "metric": metric,
                "shear_only": shear,
                "full_3x2pt": full,
                "gain": round(gain, 2),
                "verdict": verdict,
            }
        )

    lc = pd.get("lcdm") or {}
    if lc.get("fom_s8_omega_m"):
        f = lc["fom_s8_omega_m"]
        add(
            "FoM(S₈, Ω<sub>m</sub>)",
            "ΛCDM",
            "fom",
            f["shear_only"],
            f["full_3x2pt"],
            f["gain"],
            "Lens clustering breaks the σ₈–Ω<sub>m</sub> degeneracy cosmic shear cannot.",
        )
    if lc.get("full_3x2pt", {}).get("Omega_m") and lc.get("ratio", {}).get("Omega_m"):
        r = lc["ratio"]["Omega_m"]
        add(
            "σ(Ω<sub>m</sub>)",
            "ΛCDM",
            "sigma",
            lc["shear_only"]["Omega_m"],
            lc["full_3x2pt"]["Omega_m"],
            1.0 / r if r else None,
            "The 3×2pt's biggest single-parameter win — Ω<sub>m</sub> rides on lens clustering.",
        )
    w = pd.get("w0wa") or {}
    if w.get("fom_w0_wa"):
        f = w["fom_w0_wa"]
        add(
            "FoM(w₀, wₐ)",
            "w₀wₐCDM",
            "fom",
            f["shear_only"],
            f["full_3x2pt"],
            f["gain"],
            "Dark energy rides on geometry; clustering + GGL pin what the EoS leans on.",
        )
    if mg and mg.get("fom_mu0_sigma0"):
        f = mg["fom_mu0_sigma0"]
        add(
            "FoM(μ₀, Σ₀)",
            "μ–Σ MG",
            "fom",
            f["shear_only"],
            f["full_3x2pt"],
            f["gain"],
            "Splits μ (growth) from Σ (lensing) — but only Σ is pinned; μ stays loose.",
        )
    if nu and nu.get("ratio", {}).get("m_nu"):
        r = nu["ratio"]["m_nu"]
        add(
            "σ(Σm<sub>ν</sub>) [eV]",
            "ΛCDM+m<sub>ν</sub>",
            "sigma",
            nu["shear_only"]["m_nu"],
            nu["full_3x2pt"]["m_nu"],
            1.0 / r if r else None,
            "Lens growth halves the error, but ~1 eV alone is no detection — a joint-probe leg.",
        )
    if lc.get("ratio", {}).get("S8"):
        r = lc["ratio"]["S8"]
        add(
            "σ(S₈)",
            "ΛCDM",
            "sigma",
            lc["shear_only"]["S8"],
            lc["full_3x2pt"]["S8"],
            1.0 / r if r else None,
            "Smallest gain: cosmic shear already pins S₈, so the 3×2pt adds least here.",
        )
    rows.sort(key=lambda r: -r["gain"])
    return rows


science_map = science_reach()

# Fiducial 3x2pt data vectors + scale cuts (data/data_vectors.json), produced on
# a compute node by scripts/build_data_vectors.py. Optional: the wiki's data-
# vector page hides itself if the file is absent, so a stdlib-only rebuild that
# hasn't refreshed the vectors still succeeds.
_dv_path = ROOT / "data" / "data_vectors.json"
data_vectors = load(_dv_path) if _dv_path.exists() else None

DATA = {
    "exploration": exploration,
    "lever_map": lever_map,
    "science_map": science_map,
    "realspace": realspace,
    "realspace_area": realspace_area,
    "realspace_lens": realspace_lens,
    "source": nz_group(source),
    "source_mean_stacked": round(mean_stacked, 4),
    "source_rescale": source.get("z_axis_rescale"),
    "lens": {"4_bins": nz_group(lens4), "6_bins": nz_group(lens6)},
    "lens_field_deg2": lens4.get("field_deg2"),
    "comparison": comparison,
    "fisher_vs_mcmc": fisher_vs_mcmc,
    "data_vectors": data_vectors,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("window.WIKI_DATA = " + json.dumps(DATA, separators=(",", ":")) + ";\n")
print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
print(
    f"source stacked mean_z = {mean_stacked:.4f}; tables: {list(comparison)} "
    f"({sum(len(t['rows']) for t in comparison.values())} rows)"
)
print(
    f"n_eff sweep points: {[(p['n_eff'], p['S8']) for p in exploration['source_neff']['points']]}"
)
_lz = exploration["lensz_precision"]
print(
    f"lens-z precision sweep: {[(p['sigma_z'], p['S8'], p['fom_w0_wa']) for p in _lz['points']]} "
    f"degradation 0.005->0.05: S8 x{_lz.get('degradation', {}).get('S8_ratio')}, "
    f"FoM x{_lz.get('degradation', {}).get('fom_w0_wa_ratio')}"
)
_sw = exploration["srcwidth_precision"]
print(
    f"src-width precision sweep: {[(p['s_z'], p['S8'], p['Omega_m'], p['fom_w0_wa']) for p in _sw['points']]} "
    f"degradation 0->0.05: S8 x{_sw.get('degradation', {}).get('S8_ratio')}, "
    f"Om x{_sw.get('degradation', {}).get('Omega_m_ratio')}, "
    f"FoM x{_sw.get('degradation', {}).get('fom_w0_wa_ratio')}"
)
_scb = exploration["shearcut_baryon"]
print(
    f"shear-cut/baryon sweep: {[(p['rmin_ss_mpc_h'], p['S8_baryon_marg'], p.get('S8_baryon_fixed'), p.get('baryon_tax_pct')) for p in _scb['points']]} "
    f"scale_gain 5.6->0.7 (baryon-marg): {_scb.get('scale_gain_pct')}%"
)
_ia = exploration["ia_tax"]
print(
    f"IA tax: LCDM S8 marg/fixed {_ia.get('lcdm', {}).get('S8_ia_marg')}/{_ia.get('lcdm', {}).get('S8_ia_fixed')} (+{_ia.get('lcdm', {}).get('ia_tax_s8_pct')}%); "
    f"w0wa FoM marg/fixed {_ia.get('w0wa', {}).get('fom_ia_marg')}/{_ia.get('w0wa', {}).get('fom_ia_fixed')} (cost {_ia.get('w0wa', {}).get('ia_tax_fom_pct')}%) "
    f"-- vs baryon tax 28.4%"
)
_ag = exploration.get("agnostic_cosmology")
if _ag:
    sa, pl = _ag["standalone"], _ag["planck_fisher"]
    print(
        f"agnostic cosmology (7 params open): standalone S8={sa['S8']} FoM(w0,wa)={sa['fom_w0_wa']} "
        f"FoM(mu0,sig0)={sa['fom_mu0_sigma0']} sig(mnu)={sa['m_nu']}"
    )
    print(
        "  cost of agnosticism (triple/single): "
        + ", ".join(f"{k} x{v['ratio']}" for k, v in _ag["cost_of_agnosticism"].items())
    )
    print(
        f"  SPHEREx gain (shear->3x2pt): S8 x{_ag['spherex_gain']['S8']} "
        f"FoM(w0,wa) x{_ag['spherex_gain']['fom_w0_wa']} FoM(mu0,sig0) x{_ag['spherex_gain']['fom_mu0_sigma0']}"
    )
    print(
        f"  Planck rescue: S8 {sa['S8']}->{pl['S8']} (x{_ag['planck_rescue']['S8']}), "
        f"FoM(w0,wa) {sa['fom_w0_wa']}->{pl['fom_w0_wa']} (x{_ag['planck_rescue']['fom_w0_wa']}), "
        f"FoM(mu0,sig0) {sa['fom_mu0_sigma0']}->{pl['fom_mu0_sigma0']} (x{_ag['planck_rescue']['fom_mu0_sigma0']})"
    )
_pd = exploration["probe_decomposition"]
if _pd.get("lcdm"):
    print(
        f"probe decomposition LCDM: shear-only S8={_pd['lcdm']['shear_only']['S8']} -> 3x2pt "
        f"{_pd['lcdm']['full_3x2pt']['S8']} (x{_pd['lcdm']['ratio']['S8']}); "
        f"Om x{_pd['lcdm']['ratio']['Omega_m']}; FoM(S8,Om) gain x{_pd['lcdm'].get('fom_s8_omega_m', {}).get('gain')}"
    )
if _pd.get("w0wa"):
    print(
        f"probe decomposition w0wa: shear-only S8={_pd['w0wa']['shear_only']['S8']} -> 3x2pt "
        f"{_pd['w0wa']['full_3x2pt']['S8']} (x{_pd['w0wa']['ratio']['S8']}); "
        f"FoM(w0,wa) {_pd['w0wa'].get('fom_w0_wa', {}).get('shear_only')} -> "
        f"{_pd['w0wa'].get('fom_w0_wa', {}).get('full_3x2pt')} (gain x{_pd['w0wa'].get('fom_w0_wa', {}).get('gain')})"
    )
_pc = exploration.get("planck_combination")
if _pc:
    g0, gp = _pc["spherex_gain"]["no_prior"], _pc["spherex_gain"]["planck"]
    print(
        f"Planck combination: SPHEREx FoM(S8,Om) gain x{g0.get('fom_s8_omega_m')} (no prior) -> "
        f"x{gp.get('fom_s8_omega_m')} (+Planck); Om gain x{g0.get('Omega_m')} -> x{gp.get('Omega_m')}; "
        f"Planck-on-3x2pt FoM x{_pc['planck_gain_on_3x2pt'].get('fom_s8_omega_m')}"
    )
_pcw = exploration.get("planck_combination_w0wa")
if _pcw:
    g0, gp = _pcw["spherex_gain"]["no_prior"], _pcw["spherex_gain"]["planck"]
    print(
        f"Planck combination w0wa: SPHEREx FoM(w0,wa) gain x{g0.get('fom_w0_wa')} (no prior) -> "
        f"x{gp.get('fom_w0_wa')} (+Planck); 3x2pt FoM(w0,wa) no-prior={_pcw['corners']['full_noprior'].get('fom_w0_wa')} "
        f"+Planck={_pcw['corners']['full_planck'].get('fom_w0_wa')} "
        f"(Planck-on-3x2pt x{_pcw['planck_gain_on_3x2pt'].get('fom_w0_wa')})"
    )
_pca = exploration.get("planck_fisher_cosmology_axes")
if _pca:
    _m, _n = _pca["musigma"], _pca["mnu"]
    print(
        f"Planck Fisher, mu-Sigma: SPHEREx FoM(mu0,sig0) gain x{_m['spherex_gain']['no_prior']['metric']} "
        f"(no prior) -> x{_m['spherex_gain']['planck_fisher']['metric']} (+PlanckF), Planck-on-3x2pt "
        f"x{_m['planck_on_3x2pt']}  [survives, like w0wa]"
    )
    print(
        f"Planck Fisher, m_nu:     SPHEREx sigma(m_nu) gain x{_n['spherex_gain']['no_prior']['metric']} "
        f"(no prior) -> x{_n['spherex_gain']['planck_fisher']['metric']} (+PlanckF), Planck-on-3x2pt "
        f"x{_n['planck_on_3x2pt']}  [partly bought back]"
    )
_mg = exploration.get("modified_gravity")
if _mg:
    print(
        f"modified gravity (mu-Sigma): shear-only -> 3x2pt  "
        f"sigma(mu0) {_mg['shear_only']['mu0']}->{_mg['full_3x2pt']['mu0']} (x{_mg['ratio']['mu0']}); "
        f"sigma(sigma0) {_mg['shear_only']['sigma0']}->{_mg['full_3x2pt']['sigma0']} (x{_mg['ratio']['sigma0']}); "
        f"FoM(mu0,sigma0) {_mg['fom_mu0_sigma0']['shear_only']}->{_mg['fom_mu0_sigma0']['full_3x2pt']} "
        f"(gain x{_mg['fom_mu0_sigma0']['gain']})"
    )
_nu = exploration.get("neutrino_mass")
if _nu:
    print(
        f"neutrino mass (fid {_nu['m_nu_fid']} eV): shear-only -> 3x2pt  "
        f"sigma(m_nu) {_nu['shear_only']['m_nu']}->{_nu['full_3x2pt']['m_nu']} (x{_nu['ratio']['m_nu']}); "
        f"S8 fixed/marg m_nu {_nu.get('s8_fixed_mnu')}->{_nu.get('s8_marg_mnu')} "
        f"(inflation x{_nu.get('s8_inflation')})"
    )
_den = exploration.get("darkenergy_neutrino")
if _den:
    print(
        f"w0wa x m_nu cross-tax (fid {_den['m_nu_fid']} eV): "
        f"sigma(m_nu) {_den['mnu_only']['m_nu']} (w0wa fixed) -> {_den['joint']['m_nu']} (joint) "
        f"= mnu_tax_from_de x{_den['mnu_tax_from_de']}; "
        f"FoM(w0,wa) {_den.get('fom_w0_wa_only')} (m_nu fixed) -> {_den.get('fom_w0_wa_joint')} (joint) "
        f"= fom_tax_from_mnu x{_den.get('fom_tax_from_mnu')}; "
        f"S8 inflation (both marg vs neither) x{_den.get('s8_inflation')}"
    )
_dmg = exploration.get("darkenergy_modgrav")
if _dmg:
    print(
        f"mu-Sigma x w0wa cross-tax: "
        f"FoM(mu0,sigma0) {_dmg['fom_mu0_sigma0_only']} (w0wa fixed) -> {_dmg['fom_mu0_sigma0_joint']} (joint) "
        f"= mg_tax_from_de x{_dmg['mg_tax_from_de']}; "
        f"FoM(w0,wa) {_dmg['fom_w0_wa_only']} (mu-Sigma fixed) -> {_dmg['fom_w0_wa_joint']} (joint) "
        f"= fom_tax_from_mg x{_dmg['fom_tax_from_mg']}; "
        f"S8 inflation x{_dmg.get('s8_inflation')} (predicted x{round(_dmg.get('s8_prediction', 0) / _dmg.get('s8_base', 1), 3) if _dmg.get('s8_base') else '?'}, "
        f"interaction x{_dmg.get('s8_interaction')})"
    )
_mgn = exploration.get("modgrav_neutrino")
if _mgn:
    print(
        f"mu-Sigma x m_nu cross-tax: "
        f"FoM(mu0,sigma0) {_mgn['fom_mu0_sigma0_only']} (m_nu fixed) -> {_mgn['fom_mu0_sigma0_joint']} (joint) "
        f"= mg_tax_from_mnu x{_mgn['mg_tax_from_mnu']}; "
        f"sigma(m_nu) {_mgn['mnu_only']['m_nu']} (mu-Sigma fixed) -> {_mgn['joint']['m_nu']} (joint) "
        f"= mnu_tax_from_mg x{_mgn['mnu_tax_from_mg']}; "
        f"S8 inflation x{_mgn.get('s8_inflation')} (interaction x{_mgn.get('s8_interaction')})"
    )
_doc = exploration.get("design_optimized_cosmology")
if _doc:
    _m, _n = _doc["musigma"], _doc["mnu"]
    print(
        f"design-optimized cosmology: mu-Sigma FoM {_m['fom']['fiducial']}->{_m['fom']['optimized']} "
        f"(x{_m['fom']['gain']}); sigma(sigma0) gain x{_m['sigma_gain']['sigma0']}, "
        f"sigma(mu0) gain x{_m['sigma_gain']['mu0']}; "
        f"m_nu {_n['fiducial']['m_nu']}->{_n['optimized']['m_nu']} (gain x{_n['sigma_gain']['m_nu']})"
    )
print("science-reach capstone (SPHEREx gain per target, sorted):")
for r in science_map:
    print(
        f"  [{r['cosmology']:>9}] {r['target']:<16} {r['shear_only']} -> {r['full_3x2pt']}  x{r['gain']} better"
    )
for k, v in realspace.items():
    print(
        f"real-space {k}: real sigma(S8)={v['real'].get('S8')} vs harmonic {v['harmonic'].get('S8')} "
        f"(ratio {v['ratio'].get('S8')}) at {v['n_data_points']} theta-points"
    )
print(
    f"area sweep points: {[(p['area'], p['S8']) for p in exploration['survey_area']['points']]}"
)
_ad = exploration["area_depth"]
if "interaction_ratio" in _ad:
    print(
        f"area x depth corners: base={_ad['base_S8']} area_f={_ad['area_factor']} "
        f"depth_f={_ad['depth_factor']} predicted={_ad['independent_prediction_S8']} "
        f"measured={_ad['measured_both_S8']} interaction={_ad['interaction_ratio']}"
    )
_cs = exploration["calib_separability"]
for _k, _lab in (("s8", "S8"), ("fom", "FoM")):
    _b = _cs[_k]
    if "interaction_ratio" in _b:
        print(
            f"calib separability [{_lab}]: base={_b['base']} shear_f={_b['shear_factor']} "
            f"srcz_f={_b['srcz_factor']} predicted={_b['independent_prediction']} "
            f"measured={_b['measured_both']} interaction={_b['interaction_ratio']}"
        )
_afr = exploration["amplitude_floor_redundancy"]
if "interaction_ratio" in _afr:
    print(
        f"amplitude-floor redundancy [baryon x shear-m]: base={_afr['base']} "
        f"baryon_f={_afr['baryon_factor']} shear_f={_afr['shear_factor']} "
        f"predicted={_afr['independent_prediction']} measured={_afr['measured_both']} "
        f"interaction={_afr['interaction_ratio']}"
    )
_aft = exploration["amplitude_floor_triangle"]
for _e in _aft.get("edges", []):
    print(
        f"amplitude-floor triangle: {_e['edge']:22s} interaction={_e['interaction_ratio']}"
    )
_do = exploration["design_optimized"]
if _do:
    print(
        f"design-optimized UNIONS: base S8={_do['base']['S8']} -> all-on S8={_do['all_on']['S8']} "
        f"(x{_do['s8_total_factor']}); predicted={_do['s8_prediction']} S8-interaction={_do['s8_interaction']}; "
        f"FoM {_do['base']['fom']} -> {_do['all_on']['fom']} (x{_do['fom_total_factor']}) FoM-interaction={_do['fom_interaction']}"
    )
_de = exploration["darkenergy_area"]
print(
    f"dark-energy area sweep: {[(p['area'], p['fom_w0_wa']) for p in _de['points']]} "
    f"exponents={_de.get('exponents')}"
)
_dad = exploration["darkenergy_area_depth"]
if "interaction_ratio" in _dad:
    print(
        f"dark-energy area x depth corners: base_fom={_dad['base_fom']} area_g={_dad['area_gain']} "
        f"depth_g={_dad['depth_gain']} predicted={_dad['independent_prediction_fom']} "
        f"measured={_dad['measured_both_fom']} interaction={_dad['interaction_ratio']}"
    )
_dadl = exploration["darkenergy_area_depth_lens"]
if "interaction_ratio" in _dadl:
    print(
        f"dark-energy area x depth x lens cube: base_fom={_dadl['base_fom']} area_g={_dadl['area_gain']} "
        f"depth_g={_dadl['depth_gain']} lens_g={_dadl['lens_gain']} "
        f"predicted={_dadl['independent_prediction_fom']} measured={_dadl['measured_all_fom']} "
        f"interaction={_dadl['interaction_ratio']}"
    )
print("lever map (sorted by |S8 effect|):")
for r in lever_map:
    _f = f"{r['fom_pct']:+.1f}%" if r["fom_pct"] is not None else "  --  "
    print(
        f"  [{r['kind']:6s}] {r['lever']:32s} S8 {r['s8_pct']:+6.1f}%  FoM {_f}  ({r['range']})"
    )
print(
    f"real-space area sweep: {[(p['area'], p['real_S8'], p['ratio_S8']) for p in realspace_area]}"
)
print(
    f"real-space lens sweep: {[(p['n_lens_bins'], p['real_S8'], p['ratio_S8']) for p in realspace_lens]}"
)
