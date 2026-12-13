#!/usr/bin/env python3
"""Build committed tomographic n(z) tables under data/nz/.

Pure-stdlib (math.erf only) so it runs in the lightcone-cli venv, which has no
numpy/scipy. Two products:

  * LENS  n(z)  — copied/reformatted from the SPHEREx project's calibrated true
    n(z) of the UNIONS r-band-selected (16<r<20.5) lens sample with SPHEREx+ugri
    redshifts, validated against DESI BGS_ANY. Source file vendored under
    data/external/. This is a real, low-z (z<=0.5) BGS-like 4-bin product.

  * SOURCE n(z) — four DES-Y6-shaped tomographic bins (core Gaussian + redward
    tail), with the z-axis rescaled so the stacked distribution has the UNIONS
    weak-lensing source mean redshift (~0.65; CFHTLenS-matched CFIS/UNIONS
    r-band sample, Guinot+2022 / UNIONS-3500 2605.13547) and reaches z~1.4. The
    total n_eff=4.96 arcmin^-2 and sigma_e=0.27 are the measured UNIONS-3500
    values; per-bin density and shape-noise *ratios* follow DES-Y6.

Common output schema (one JSON per sample):
  {kind, label, provenance, n_eff_total_arcmin2, [sigma_e_total], z:[...],
   bins:[{name, nz:[...unit-area...], frac, mean_z,
          (source:) sigma_e, mean_z_prior_sigma,
          (lens:)   bias, dz_prior_sigma}]}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "nz"
OUT.mkdir(parents=True, exist_ok=True)


def trapz(y, x):
    return sum(0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]) for i in range(len(x) - 1))


def normalize(z, nz):
    nz = [max(v, 0.0) for v in nz]
    a = trapz(nz, z)
    return [v / a for v in nz] if a > 0 else nz


def mean_z(z, nz):
    return trapz([zi * v for zi, v in zip(z, nz)], z)


def broaden(z, nz, sigma):
    """Convolve n(z) with a Gaussian kernel of RMS `sigma` (in z), on the
    (uniform) grid `z`. Models extra lens-redshift scatter on top of the
    intrinsic per-bin spread. Renormalized to unit area afterwards (mass that
    would fall below z=0 is dropped, slightly raising the mean of low-z bins —
    physical, since z<0 is unobservable)."""
    if sigma <= 0:
        return list(nz)
    n = len(z)
    out = [0.0] * n
    for j in range(n):
        wj = nz[j]
        if wj == 0.0:
            continue
        for i in range(n):
            d = z[i] - z[j]
            out[i] += wj * math.exp(-0.5 * (d / sigma) ** 2)
    return normalize(z, out)


# ---------------------------------------------------------------- LENS
def build_lens(src_path: Path, out_path: Path, n_bins_label: str) -> dict:
    cal = json.loads(src_path.read_text())
    z = cal["summary"]["grid"]
    # Sky density of the SPHEREx x UNIONS x DESI validation field (RA 222, +34;
    # ~13.5 deg^2). Use the binnable (z<=0.5) count for a clean per-bin split.
    field_deg2 = 13.5
    n_binned = sum(b["n"] for b in cal["bins"])
    n_eff_total = n_binned / (field_deg2 * 3600.0)

    frac_sum = sum(b["frac"] for b in cal["bins"])
    bins = []
    for b in cal["bins"]:
        nz = normalize(z, b["nz"])
        mz = b["mean_ztrue"]
        # Provisional BGS-like linear galaxy bias, mildly increasing with z.
        bias = round(1.0 + 0.84 * mz, 3)
        bins.append(
            {
                "name": f"lens_{b['index'] + 1}",
                "z_est_range": [b["z_est_lo"], b["z_est_hi"]],
                "nz": [round(v, 6) for v in nz],
                "frac": round(b["frac"] / frac_sum, 5),
                "mean_z": round(mz, 4),
                "bias": bias,
                # SPHEREx-calibrated lens mean-z is good to ~1-2% (DES MagLim target);
                # adopt a 0.005 Gaussian prior on the per-bin shift.
                "dz_prior_sigma": 0.005,
            }
        )
    table = {
        "kind": "lens",
        "label": f"SPHEREx-calibrated UNIONS r<20.5 lenses ({n_bins_label})",
        "provenance": (
            "Vendored from the SPHEREx project: results/redshift/unions_r205/"
            f"{src_path.name.replace('spherex_unions_r205_calibration_nz_', 'calibration_nz_').replace('_4bin', '').replace('.json', '.json')}"
            "; true n(z) per z_est bin = DIR estimate from matched DESI BGS_ANY spec-z, "
            "Gaussian-KDE smoothed to unit area. Bias and dz prior are provisional."
        ),
        "n_eff_total_arcmin2": round(n_eff_total, 4),
        "field_deg2": field_deg2,
        "z": [round(v, 6) for v in z],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


def build_lens_broadened(base_table: dict, out_path: Path, s_z: float) -> dict:
    """SPHEREx-calibrated 4-bin lens sample with DEGRADED redshift precision:
    each bin's true n(z) is convolved with a Gaussian of width sigma=s_z*(1+z_b)
    to mimic a coarser (photometric) lens-redshift estimate replacing SPHEREx's
    R~40 spectrophotometry. Models the *per-object scatter / bin width* lever —
    complementary to the mean-z *shift* prior already swept (unions_lensz*). Bias,
    frac, n_eff and the dz_prior carry over unchanged; only the n(z) shape
    broadens. s_z is the added sigma_z/(1+z)."""
    z = base_table["z"]
    bins = []
    for b in base_table["bins"]:
        sigma = s_z * (1.0 + b["mean_z"])
        nz = broaden(z, b["nz"], sigma)
        nb = dict(b)
        nb["nz"] = [round(v, 6) for v in nz]
        nb["mean_z"] = round(mean_z(z, nz), 4)
        bins.append(nb)
    table = dict(base_table)
    table["label"] = base_table["label"] + f" — broadened sigma_z/(1+z)+={s_z}"
    table["provenance"] = (
        base_table["provenance"]
        + f" BROADENED: each bin convolved with a Gaussian sigma=s_z*(1+z_b), "
        f"s_z={s_z}, modelling degraded (photometric) lens-redshift precision "
        "replacing SPHEREx spectrophotometry."
    )
    table["bins"] = bins
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ---------------------------------------------------------------- SOURCE
# DES-Y6 source tomography (arXiv:2601.14559, Table II): four METADETECTION bins
# with per-bin mean-z [0.414,0.538,0.846,1.157], n_eff [2.05,2.10,2.14,2.32]
# arcmin^-2 and shape noise sigma_e [0.265,0.287,0.282,0.347]. The per-bin
# n_eff/sigma_e enter the forecast shot noise verbatim; their sum is 8.61 while
# Table II quotes the UNION effective density n_eff=8.29 and union sigma_e=0.289
# (different effective-density weighting). Widths/tails are stand-in shapes.
DES_Y6 = [
    {
        "mean_z": 0.414,
        "width": 0.135,
        "tail_fraction": 0.10,
        "tail_shift": 0.12,
        "n_eff": 2.05,
        "sigma_e": 0.265,
        "prior": 0.012,
    },
    {
        "mean_z": 0.538,
        "width": 0.150,
        "tail_fraction": 0.12,
        "tail_shift": 0.15,
        "n_eff": 2.10,
        "sigma_e": 0.287,
        "prior": 0.008,
    },
    {
        "mean_z": 0.846,
        "width": 0.190,
        "tail_fraction": 0.14,
        "tail_shift": 0.18,
        "n_eff": 2.14,
        "sigma_e": 0.282,
        "prior": 0.009,
    },
    {
        "mean_z": 1.157,
        "width": 0.260,
        "tail_fraction": 0.18,
        "tail_shift": 0.24,
        "n_eff": 2.32,
        "sigma_e": 0.347,
        "prior": 0.024,
    },
]
UNIONS_N_EFF = 4.96
UNIONS_SIGMA_E = 0.27
UNIONS_SOURCE_MEAN_Z = 0.65  # CFIS/UNIONS r-band lensing sources (CFHTLenS-matched)

ZS = [0.0 + 2.0 * i / 399 for i in range(400)]


def gaussian(mean, sigma):
    return [math.exp(-0.5 * ((z - mean) / sigma) ** 2) for z in ZS]


def desy6_nz(mean, width, tail_fraction, tail_shift):
    core = gaussian(mean, width)
    tail = gaussian(mean + tail_shift, width * 1.8)
    nz = [(1 - tail_fraction) * c + tail_fraction * t for c, t in zip(core, tail)]
    return normalize(ZS, nz)


def build_source(out_path: Path) -> dict:
    # 1) DES-Y6-shaped stacked n(z); measure its effective mean redshift.
    n_eff_sum = sum(b["n_eff"] for b in DES_Y6)
    stacked = [0.0] * len(ZS)
    for b in DES_Y6:
        nz = desy6_nz(b["mean_z"], b["width"], b["tail_fraction"], b["tail_shift"])
        w = b["n_eff"] / n_eff_sum
        stacked = [s + w * v for s, v in zip(stacked, nz)]
    stacked = normalize(ZS, stacked)
    desy6_mean = mean_z(ZS, stacked)
    s = UNIONS_SOURCE_MEAN_Z / desy6_mean  # z-axis rescale to the UNIONS anchor

    # 2) per-bin shape-noise rescale so the n_eff-weighted RMS sigma_e = 0.27
    rms = math.sqrt(sum(b["n_eff"] * b["sigma_e"] ** 2 for b in DES_Y6) / n_eff_sum)
    sig_scale = UNIONS_SIGMA_E / rms

    bins = []
    for i, b in enumerate(DES_Y6, start=1):
        nz = desy6_nz(
            b["mean_z"] * s, b["width"] * s, b["tail_fraction"], b["tail_shift"] * s
        )
        bins.append(
            {
                "name": f"source_{i}",
                "nz": [round(v, 6) for v in nz],
                "frac": round(b["n_eff"] / n_eff_sum, 5),
                "mean_z": round(mean_z(ZS, nz), 4),
                "sigma_e": round(b["sigma_e"] * sig_scale, 4),
                "mean_z_prior_sigma": b["prior"],
            }
        )
    table = {
        "kind": "source",
        "label": "UNIONS weak-lensing sources, DES-Y6-shaped 4-bin tomography",
        "provenance": (
            "Four DES-Y6-shaped bins (core Gaussian + redward tail; "
            "arXiv:2510.23566) with the z-axis rescaled by "
            f"{round(s, 4)} so the stacked mean redshift = {UNIONS_SOURCE_MEAN_Z} "
            "(UNIONS/CFIS r-band lensing sources, CFHTLenS-matched n(z), "
            "Guinot+2022 / UNIONS-3500 arXiv:2605.13547). Total n_eff and sigma_e "
            "are the measured UNIONS-3500 values (arXiv:2605.13549); per-bin "
            "density and shape-noise ratios follow DES-Y6."
        ),
        "n_eff_total_arcmin2": UNIONS_N_EFF,
        "sigma_e_total": UNIONS_SIGMA_E,
        "target_mean_z": UNIONS_SOURCE_MEAN_Z,
        "z_axis_rescale": round(s, 4),
        "z": [round(v, 6) for v in ZS],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


def build_source_broadened(base_table: dict, out_path: Path, s_z: float) -> dict:
    """UNIONS WL source sample with DEGRADED redshift precision: each source bin's
    true n(z) is convolved with a Gaussian of width sigma=s_z*(1+z_b), modelling
    coarser source photo-z scatter (extra per-object width / bin broadening). This
    is the SOURCE-side mirror of build_lens_broadened: complementary to the source
    mean-z *shift* prior already swept (unions_srcz*), which moves where each bin
    sits, not how wide it is. frac, sigma_e and mean_z_prior_sigma carry over
    unchanged; only the n(z) shape broadens. s_z is the added sigma_z/(1+z)."""
    z = base_table["z"]
    bins = []
    for b in base_table["bins"]:
        sigma = s_z * (1.0 + b["mean_z"])
        nz = broaden(z, b["nz"], sigma)
        nb = dict(b)
        nb["nz"] = [round(v, 6) for v in nz]
        nb["mean_z"] = round(mean_z(z, nz), 4)
        bins.append(nb)
    table = dict(base_table)
    table["label"] = base_table["label"] + f" — broadened sigma_z/(1+z)+={s_z}"
    table["provenance"] = (
        base_table["provenance"]
        + f" BROADENED: each source bin convolved with a Gaussian sigma=s_z*(1+z_b), "
        f"s_z={s_z}, modelling degraded UNIONS source photo-z precision (extra "
        "per-object scatter / bin width)."
    )
    table["bins"] = bins
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


def _unions_source_stacked():
    """Stacked UNIONS source n(z): the DES-Y6-shaped per-bin shapes rescaled to the
    UNIONS source anchor (z~0.65), n_eff-weighted and normalized. Returns (s, stacked)
    where s is the z-axis rescale factor build_source() applies."""
    n_eff_sum = sum(b["n_eff"] for b in DES_Y6)
    stacked0 = [0.0] * len(ZS)
    for b in DES_Y6:
        nz = desy6_nz(b["mean_z"], b["width"], b["tail_fraction"], b["tail_shift"])
        w = b["n_eff"] / n_eff_sum
        stacked0 = [acc + w * v for acc, v in zip(stacked0, nz)]
    stacked0 = normalize(ZS, stacked0)
    s = UNIONS_SOURCE_MEAN_Z / mean_z(ZS, stacked0)
    stacked = [0.0] * len(ZS)
    for b in DES_Y6:
        nz = desy6_nz(
            b["mean_z"] * s, b["width"] * s, b["tail_fraction"], b["tail_shift"] * s
        )
        w = b["n_eff"] / n_eff_sum
        stacked = [acc + w * v for acc, v in zip(stacked, nz)]
    return s, normalize(ZS, stacked)


def build_source_nbin(out_path: Path, n_bins: int) -> dict:
    """UNIONS WL sources split into n_bins EQUAL-n_eff tomographic bins by sharp cuts
    of the SAME stacked source n(z) (see _unions_source_stacked). Total n_eff (4.96)
    and sigma_e (0.27) are held fixed and split equally; only the NUMBER of source bins
    varies, isolating source tomographic binning as a UNIONS design knob — the
    source-side analogue of the lens-binning sweep (lens 1/4/6). The bin edges are
    placed at equal cumulative n_eff (equal area) of the stacked n(z), so every bin
    carries the same density. NOTE: the per-bin n(z) are sharp slices of the smooth
    stacked shape (no photo-z overlap) — a deliberate stand-in that makes the binning
    family internally consistent (the n_bins=4 member here is the in-family reference,
    NOT the DES-Y6-overlap source_unions_desy6_4bin table)."""
    s, stacked = _unions_source_stacked()
    cum = [0.0] * len(ZS)
    for i in range(1, len(ZS)):
        cum[i] = cum[i - 1] + 0.5 * (stacked[i] + stacked[i - 1]) * (ZS[i] - ZS[i - 1])
    total = cum[-1]
    targets = [total * k / n_bins for k in range(n_bins + 1)]
    edge_idx = [0]
    j = 1
    for i in range(len(ZS)):
        while j < n_bins and cum[i] >= targets[j]:
            edge_idx.append(i)
            j += 1
    edge_idx.append(len(ZS) - 1)
    bins = []
    for k in range(n_bins):
        lo, hi = edge_idx[k], edge_idx[k + 1]
        nz = [stacked[i] if lo <= i <= hi else 0.0 for i in range(len(ZS))]
        nz = normalize(ZS, nz)
        bins.append(
            {
                "name": f"source_{k + 1}",
                "nz": [round(v, 6) for v in nz],
                "frac": round(1.0 / n_bins, 5),
                "mean_z": round(mean_z(ZS, nz), 4),
                "sigma_e": UNIONS_SIGMA_E,
                "mean_z_prior_sigma": 0.01,
            }
        )
    table = {
        "kind": "source",
        "label": f"UNIONS weak-lensing sources, {n_bins} equal-n_eff tomographic bins",
        "provenance": (
            f"The stacked UNIONS source n(z) (DES-Y6-shaped, z-axis rescale {round(s, 4)} "
            f"to mean z={UNIONS_SOURCE_MEAN_Z}) split into {n_bins} equal-cumulative-n_eff "
            "bins by sharp redshift cuts. Total n_eff and sigma_e are the UNIONS-3500 "
            "values, split equally across bins. A binning-family member for the source "
            "tomography sweep (cf. lens 1/4/6); per-bin n(z) are sharp slices of the "
            "stacked shape, deliberately overlap-free for internal consistency."
        ),
        "n_eff_total_arcmin2": UNIONS_N_EFF,
        "sigma_e_total": UNIONS_SIGMA_E,
        "target_mean_z": UNIONS_SOURCE_MEAN_Z,
        "z_axis_rescale": round(s, 4),
        "z": [round(v, 6) for v in ZS],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ============================================================================
# "-like" survey reproductions, built with the SAME forecasting tools so that
# our pipeline can be compared against the published DES-Y6 / KiDS-Legacy
# constraints. These use approximate, documented survey specs (area, n_eff,
# tomographic bins) — they are NOT the official survey n(z), only stand-ins.
# ============================================================================
ZS_HI = [2.5 * i / 499 for i in range(500)]  # extended grid for high-z sources


def gaussian_on(grid, mean, sigma):
    return [math.exp(-0.5 * ((z - mean) / sigma) ** 2) for z in grid]


# ---- DES-Y6-like sources: the DES_Y6 bin shapes at their NATIVE redshifts
# (no UNIONS rescale), with the DES-Y6 per-bin n_eff and sigma_e.
def build_desy6_source(out_path: Path) -> dict:
    n_eff_sum = sum(b["n_eff"] for b in DES_Y6)
    rms = math.sqrt(sum(b["n_eff"] * b["sigma_e"] ** 2 for b in DES_Y6) / n_eff_sum)
    bins = []
    for i, b in enumerate(DES_Y6, start=1):
        nz = desy6_nz(b["mean_z"], b["width"], b["tail_fraction"], b["tail_shift"])
        bins.append(
            {
                "name": f"source_{i}",
                "nz": [round(v, 6) for v in nz],
                "frac": round(b["n_eff"] / n_eff_sum, 5),
                "mean_z": round(mean_z(ZS, nz), 4),
                "sigma_e": b["sigma_e"],
                "mean_z_prior_sigma": b["prior"],
            }
        )
    table = {
        "kind": "source",
        "label": "DES-Y6-like weak-lensing sources (native n(z), 4 bins)",
        "provenance": (
            "DES-Y6-shaped 4-bin source n(z) (core Gaussian + redward tail, "
            "arXiv:2510.23566) at their native redshifts (NOT rescaled to UNIONS). "
            "Per-bin n_eff and sigma_e as in DES-Y6; total n_eff and sigma_e_total "
            "derived from the bins. Approximate stand-in for a DES-Y6-like forecast."
        ),
        "n_eff_total_arcmin2": round(n_eff_sum, 3),
        "sigma_e_total": round(rms, 4),
        "z": [round(v, 6) for v in ZS],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ---- DES-Y6-like MagLim++ lenses (arXiv:2601.14559, Table II).
# The DES-Y6 lens sample is six disjoint MagLim++ zDNF bins; the FIDUCIAL 3x2pt
# analysis EXCLUDES lens bin 2 (z~0.435) for internal-consistency reasons (its
# WZ-vs-SOMPZ photo-z tension, Section IV H / Fig 15), leaving 602 data points.
# We follow that and retain bins 1,3,4,5,6. Per-bin mean redshift <z_l> and
# number density n_gal [gals/arcmin^2] are verbatim from Table II:
#   bin 1: <z>=0.306, n_gal=0.128 ; bin 2 (EXCLUDED): <z>=0.435, n_gal=0.092
#   bin 3: <z>=0.624, n_gal=0.097 ; bin 4: <z>=0.778, n_gal=0.123
#   bin 5: <z>=0.903, n_gal=0.096 ; bin 6: <z>=1.011, n_gal=0.097
# Retained total n_gal = 0.541/arcmin^2 (Table II "All" is 0.633 over all six).
# The Gaussian SHAPES below are stand-ins for the true (unreproduced) MagLim++
# n(z); the mean-z and densities trace to Table II.
MAGLIM = [
    {"name": "lens_1", "mean": 0.306, "width": 0.045, "n_gal": 0.128},
    {"name": "lens_3", "mean": 0.624, "width": 0.065, "n_gal": 0.097},
    {"name": "lens_4", "mean": 0.778, "width": 0.075, "n_gal": 0.123},
    {"name": "lens_5", "mean": 0.903, "width": 0.085, "n_gal": 0.096},
    {"name": "lens_6", "mean": 1.011, "width": 0.095, "n_gal": 0.097},
]


def build_desy6_lens(out_path: Path) -> dict:
    n_eff_total = sum(b["n_gal"] for b in MAGLIM)  # 0.541, Table II bins 1,3,4,5,6
    bins = []
    for b in MAGLIM:
        nz = normalize(ZS, gaussian_on(ZS, b["mean"], b["width"]))
        bins.append(
            {
                "name": b["name"],
                "nz": [round(v, 6) for v in nz],
                "frac": round(b["n_gal"] / n_eff_total, 5),
                "mean_z": round(mean_z(ZS, nz), 4),
                "bias": round(1.2 + 0.6 * b["mean"], 3),  # MagLim-like linear bias
                "dz_prior_sigma": 0.005,
            }
        )
    table = {
        "kind": "lens",
        "label": "DES-Y6-like MagLim++ lenses (5 bins; fiducial excludes bin 2)",
        "provenance": (
            "DES-Y6 MagLim++ lens sample (arXiv:2601.14559, Table II): six disjoint "
            "zDNF bins, with the FIDUCIAL 3x2pt analysis excluding bin 2 (z~0.435) "
            "for internal consistency (Section IV H). Retained bins 1,3,4,5,6 with "
            "Table II mean-z [0.306,0.624,0.778,0.903,1.011] and number densities "
            "[0.128,0.097,0.123,0.096,0.097] arcmin^-2 (total 0.541; Table II 'All' "
            "is 0.633 over all six). Gaussian n(z) shapes are stand-ins for the true "
            "(unreproduced) n(z); linear bias 1.2+0.6 z is an approximation."
        ),
        "n_eff_total_arcmin2": round(n_eff_total, 4),
        "z": [round(v, 6) for v in ZS],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ---- KiDS-Legacy-like sources: six photo-z bins to z_B=2, n_eff=8.79.
# Per-bin n_eff (used as the fraction weight), sigma_e, and the mean-z prior are
# taken verbatim from Table 1 of Wright+2025 (arXiv:2503.19441): the six
# z_B-selected gold bins 0.10/0.42/0.58/0.71/0.90/1.14/2.00, n_eff,gold
# [1.77,1.65,1.50,1.46,1.35,1.07] arcmin^-2 (total 8.79), sigma_e averaged over
# both components, and delta_z (stat (+) sys ~= 0.010) as the mean-z prior. The
# Gaussian `mean`/`width` are stand-ins for the TRUE n(z) (Table 1 lists photo-z
# <z>_est, not the true mean, and the official n(z) is not reproduced here).
KIDS = [
    {"mean": 0.23, "width": 0.11, "frac": 1.77, "sigma_e": 0.28, "prior": 0.010},
    {"mean": 0.38, "width": 0.13, "frac": 1.65, "sigma_e": 0.27, "prior": 0.010},
    {"mean": 0.53, "width": 0.15, "frac": 1.50, "sigma_e": 0.29, "prior": 0.010},
    {"mean": 0.70, "width": 0.18, "frac": 1.46, "sigma_e": 0.26, "prior": 0.010},
    {"mean": 0.92, "width": 0.24, "frac": 1.35, "sigma_e": 0.28, "prior": 0.010},
    {"mean": 1.25, "width": 0.32, "frac": 1.07, "sigma_e": 0.30, "prior": 0.011},
]


def build_kids_source(out_path: Path) -> dict:
    fsum = sum(b["frac"] for b in KIDS)
    n_eff_total = 8.79
    rms = math.sqrt(sum(b["frac"] * b["sigma_e"] ** 2 for b in KIDS) / fsum)
    bins = []
    for i, b in enumerate(KIDS, start=1):
        nz = normalize(ZS_HI, gaussian_on(ZS_HI, b["mean"], b["width"]))
        bins.append(
            {
                "name": f"source_{i}",
                "nz": [round(v, 6) for v in nz],
                "frac": round(b["frac"] / fsum, 5),
                "mean_z": round(mean_z(ZS_HI, nz), 4),
                "sigma_e": b["sigma_e"],
                "mean_z_prior_sigma": b["prior"],
            }
        )
    table = {
        "kind": "source",
        "label": "KiDS-Legacy-like cosmic-shear sources (6 bins)",
        "provenance": (
            "KiDS-Legacy-like source sample (Wright+2025, arXiv:2503.19441, "
            "Table 1): six z_B-selected gold bins (0.10/0.42/0.58/0.71/0.90/"
            "1.14/2.00), per-bin n_eff [1.77,1.65,1.50,1.46,1.35,1.07] arcmin^-2 "
            "(total 8.79) and sigma_e [0.28,0.27,0.29,0.26,0.28,0.30] (both "
            "components) over an effective 967.4 deg^2. n_eff, sigma_e and the "
            "mean-z priors trace to Table 1; the Gaussian n(z) SHAPES are "
            "stand-ins for the true (here unreproduced) n(z). Shear only, no lens."
        ),
        "n_eff_total_arcmin2": n_eff_total,
        "sigma_e_total": round(rms, 4),
        "z": [round(v, 6) for v in ZS_HI],
        "bins": bins,
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ---- UNIONS 1-bin lens: the 4-bin SPHEREx lens stacked into a single bin.
def build_unions_1bin_lens(src4_path: Path, out_path: Path) -> dict:
    t = json.loads(src4_path.read_text())
    z = t["z"]
    stack = [0.0] * len(z)
    bias_w = 0.0
    for b in t["bins"]:
        stack = [s + b["frac"] * v for s, v in zip(stack, b["nz"])]
        bias_w += b["frac"] * b["bias"]
    nz = normalize(z, stack)
    table = {
        "kind": "lens",
        "label": "SPHEREx-calibrated UNIONS r<20.5 lenses (1 bin, stacked)",
        "provenance": (
            "The 4-bin SPHEREx-calibrated UNIONS lens n(z) (lens_spherex_unions_"
            "r205_4bin.json) collapsed to a single tomographic bin (frac-weighted "
            "stack); frac-weighted linear bias, same total n_eff."
        ),
        "n_eff_total_arcmin2": t["n_eff_total_arcmin2"],
        "field_deg2": t.get("field_deg2"),
        "z": z,
        "bins": [
            {
                "name": "lens_1",
                "nz": [round(v, 6) for v in nz],
                "frac": 1.0,
                "mean_z": round(mean_z(z, nz), 4),
                "bias": round(bias_w, 3),
                "dz_prior_sigma": 0.005,
            }
        ],
    }
    out_path.write_text(json.dumps(table, separators=(",", ":")))
    return table


# ---------------------------------------------------------------- main
lens4 = build_lens(
    EXT / "spherex_unions_r205_calibration_nz_4bin.json",
    OUT / "lens_spherex_unions_r205_4bin.json",
    "4 bins",
)
lens6 = build_lens(
    EXT / "spherex_unions_r205_calibration_nz_6bin.json",
    OUT / "lens_spherex_unions_r205_6bin.json",
    "6 bins",
)
src = build_source(OUT / "source_unions_desy6_4bin.json")

# "-like" survey reproductions and the stacked 1-bin UNIONS lens.
des_src = build_desy6_source(OUT / "source_desy6_4bin.json")
des_lens = build_desy6_lens(OUT / "lens_desy6_maglim_5bin.json")
kids_src = build_kids_source(OUT / "source_kids_legacy_6bin.json")
lens1 = build_unions_1bin_lens(
    OUT / "lens_spherex_unions_r205_4bin.json", OUT / "lens_unions_1bin.json"
)

# Lens-redshift-PRECISION (n(z) width / per-object scatter) sweep: degrade the
# SPHEREx lens n(z) toward photometric precision by adding sigma_z/(1+z).
lens_broad = {
    s: build_lens_broadened(
        lens4, OUT / f"lens_spherex_unions_r205_4bin_broad{int(s * 1000):03d}.json", s
    )
    for s in (0.02, 0.05)
}

# SOURCE-redshift-PRECISION (n(z) width / per-object scatter) sweep: degrade the
# UNIONS source n(z) by adding sigma_z/(1+z) — the source-side mirror of lens_broad.
src_broad = {
    s: build_source_broadened(
        src, OUT / f"source_unions_desy6_4bin_broad{int(s * 1000):03d}.json", s
    )
    for s in (0.02, 0.05)
}

# SOURCE tomographic-BINNING sweep: split the same stacked UNIONS source n(z) into
# N equal-n_eff bins (total n_eff/sigma_e fixed), the source-side analogue of the
# lens 1/4/6 binning sweep. The N=4 member is the in-family reference.
src_nbin = {
    n: build_source_nbin(OUT / f"source_unions_nbin{n}.json", n) for n in (2, 3, 4, 6)
}

print(
    "LENS (4-bin):  n_eff=%.4f /arcmin^2  bins=%d"
    % (lens4["n_eff_total_arcmin2"], len(lens4["bins"]))
)
for b in lens4["bins"]:
    print(
        "   %-7s mean_z=%.3f frac=%.3f bias=%.2f"
        % (b["name"], b["mean_z"], b["frac"], b["bias"])
    )
print(
    "LENS (6-bin):  n_eff=%.4f /arcmin^2  bins=%d"
    % (lens6["n_eff_total_arcmin2"], len(lens6["bins"]))
)
for s, t in lens_broad.items():
    ws = [
        round(
            (
                (sum(zi * zi * ni for zi, ni in zip(t["z"], b["nz"])) / sum(b["nz"]))
                - (sum(zi * ni for zi, ni in zip(t["z"], b["nz"])) / sum(b["nz"])) ** 2
            )
            ** 0.5,
            4,
        )
        for b in t["bins"]
    ]
    print(
        "LENS broad s_z=%.3f: bin rms-widths %s (vs SPHEREx %s)"
        % (
            s,
            ws,
            [
                round(
                    (
                        (
                            sum(zi * zi * ni for zi, ni in zip(lens4["z"], b["nz"]))
                            / sum(b["nz"])
                        )
                        - (
                            sum(zi * ni for zi, ni in zip(lens4["z"], b["nz"]))
                            / sum(b["nz"])
                        )
                        ** 2
                    )
                    ** 0.5,
                    4,
                )
                for b in lens4["bins"]
            ],
        )
    )
for s, t in src_broad.items():
    ws = [
        round(
            (
                (sum(zi * zi * ni for zi, ni in zip(t["z"], b["nz"])) / sum(b["nz"]))
                - (sum(zi * ni for zi, ni in zip(t["z"], b["nz"])) / sum(b["nz"])) ** 2
            )
            ** 0.5,
            4,
        )
        for b in t["bins"]
    ]
    print(
        "SOURCE broad s_z=%.3f: bin rms-widths %s (vs base %s)"
        % (
            s,
            ws,
            [
                round(
                    (
                        (
                            sum(zi * zi * ni for zi, ni in zip(src["z"], b["nz"]))
                            / sum(b["nz"])
                        )
                        - (
                            sum(zi * ni for zi, ni in zip(src["z"], b["nz"]))
                            / sum(b["nz"])
                        )
                        ** 2
                    )
                    ** 0.5,
                    4,
                )
                for b in src["bins"]
            ],
        )
    )
print(
    "SOURCE:        n_eff=%.2f sigma_e=%.2f  rescale=%.4f"
    % (src["n_eff_total_arcmin2"], src["sigma_e_total"], src["z_axis_rescale"])
)
stacked_mean = None
for b in src["bins"]:
    print(
        "   %-9s mean_z=%.3f frac=%.3f sigma_e=%.3f"
        % (b["name"], b["mean_z"], b["frac"], b["sigma_e"])
    )
# verify stacked source mean ~ target
zs = src["z"]
stack = [0.0] * len(zs)
for b in src["bins"]:
    stack = [s + b["frac"] * v for s, v in zip(stack, b["nz"])]
print(
    "SOURCE stacked mean_z = %.4f (target %.2f)"
    % (mean_z(zs, normalize(zs, stack)), UNIONS_SOURCE_MEAN_Z)
)
print("--- '-like' reproductions ---")
print(
    "DES-Y6 SRC:    n_eff=%.2f sigma_e=%.3f  bins=%d  means=%s"
    % (
        des_src["n_eff_total_arcmin2"],
        des_src["sigma_e_total"],
        len(des_src["bins"]),
        [b["mean_z"] for b in des_src["bins"]],
    )
)
print(
    "DES-Y6 LENS:   n_eff=%.2f  bins=%d  means=%s  bias=%s"
    % (
        des_lens["n_eff_total_arcmin2"],
        len(des_lens["bins"]),
        [b["mean_z"] for b in des_lens["bins"]],
        [b["bias"] for b in des_lens["bins"]],
    )
)
print(
    "KiDS SRC:      n_eff=%.2f sigma_e=%.3f  bins=%d  means=%s"
    % (
        kids_src["n_eff_total_arcmin2"],
        kids_src["sigma_e_total"],
        len(kids_src["bins"]),
        [b["mean_z"] for b in kids_src["bins"]],
    )
)
print(
    "UNIONS 1-bin:  n_eff=%.4f  mean_z=%.3f  bias=%.2f"
    % (
        lens1["n_eff_total_arcmin2"],
        lens1["bins"][0]["mean_z"],
        lens1["bins"][0]["bias"],
    )
)
