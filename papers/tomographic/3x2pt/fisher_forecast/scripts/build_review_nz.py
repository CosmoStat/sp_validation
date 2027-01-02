#!/usr/bin/env python3
"""n(z) tables for the November 2026 review (stdlib + numpy).

source_unions_v2_4bin   Cail's slide 22: n_eff, sigma_e and mean z per bin of UNIONS v2 (published
                        bin numbers). SHAPES are an assumption: DES-Y6-like core+tail scaled to the mean.
lens_lsx_cail_5bin      Cail's slide 22: top-hat z_est bins x Gaussian 0.012(1+z), densities and biases as listed.
lens_lsx_v092_5bin      LSx v0.92's own n(z) (results/selcmp/LSx_v0.92_nz_r1.csv), galaxy counts per shell and
                        w_p biases (spherex-allsky docs/paper/figures), normalised to 8.53M on 4,099 deg2.
lens_lsx_v092_10bin     the same in the ten native 0.05 shells.
source_desy6_4bin_fixed / *_w125 / *_w080   DES Y6 sources with the Table II means imposed on the stacked n(z).
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "nz"
SP = Path.home() / "Documents/work/spherex-allsky"
Z = np.arange(0.0, 3.0001, 0.005)


def gauss(m, s):
    return np.exp(-0.5 * ((Z - m) / s) ** 2)


def norm(n):
    return n / np.trapz(n, Z)


def mean(n):
    return float(np.trapz(Z * n, Z))


def shape(target, width, tf, tshift):
    """core+tail, core placed so that the MEAN of the truncated n(z) equals target."""
    m = target
    for _ in range(60):
        n = norm((1 - tf) * gauss(m, width) + tf * gauss(m + tshift, 1.8 * width))
        m += target - mean(n)
    return n


DES = [
    (0.414, 0.135, 0.10, 0.12, 2.05, 0.265, 0.012),
    (0.538, 0.150, 0.12, 0.15, 2.10, 0.287, 0.008),
    (0.846, 0.190, 0.14, 0.18, 2.14, 0.282, 0.009),
    (1.157, 0.260, 0.18, 0.24, 2.32, 0.347, 0.024),
]


def write(name, kind, label, prov, bins, n_eff, sige=None):
    t = {
        "kind": kind,
        "label": label,
        "provenance": prov,
        "n_eff_total_arcmin2": n_eff,
        "z": [round(float(v), 6) for v in Z],
        "bins": bins,
    }
    if sige:
        t["sigma_e_total"] = sige
    (OUT / f"{name}.json").write_text(json.dumps(t, separators=(",", ":")))
    print(name, [(b["name"], round(b["mean_z"], 3)) for b in bins])


def source(name, specs, label, prov, dz, n_total_label, scale=1.0):
    ntot = sum(s[1] for s in specs)
    bins = []
    for i, (mz, ne, se, w, tf, ts) in enumerate(specs, 1):
        n = shape(mz, w * scale, tf, ts)
        bins.append(
            {
                "name": f"source_{i}",
                "nz": [round(float(v), 6) for v in n],
                "frac": ne / ntot,
                "mean_z": round(mean(n), 4),
                "sigma_e": se,
                "mean_z_prior_sigma": dz if not isinstance(dz, list) else dz[i - 1],
            }
        )
    write(
        name,
        "source",
        label,
        prov,
        bins,
        ntot,
        float(np.sqrt(sum(s[1] * s[2] ** 2 for s in specs) / ntot)),
    )


# UNIONS v2: means, n_eff, sigma_e from slide 22
um, un, us = (
    [0.29, 0.46, 0.61, 0.92],
    [0.825, 0.866, 0.942, 1.446],
    [0.265, 0.262, 0.273, 0.277],
)
spec = [
    (
        um[i],
        un[i],
        us[i],
        DES[i][1] / DES[i][0] * um[i],
        DES[i][2],
        DES[i][3] / DES[i][0] * um[i],
    )
    for i in range(4)
]
PROV = (
    "Cail Daley, 2611_ICE_Barcelona slide 22 (n_eff, sigma_e, mean z of UNIONS v2.0.0). n(z) SHAPE assumed: "
    "DES-Y6-like core + tail, width scaled to the mean, mean imposed."
)
for nm, sc in (
    ("source_unions_v2_4bin", 1.0),
    ("source_unions_v2_4bin_w125", 1.25),
    ("source_unions_v2_4bin_w080", 0.8),
):
    source(nm, spec, "UNIONS v2 sources, 4 bins (slide 22 numbers)", PROV, 0.024, 0, sc)
desspec = [(d[0], d[4], d[5], d[1], d[2], d[3]) for d in DES]
for nm, sc in (
    ("source_desy6_4bin_fixed", 1.0),
    ("source_desy6_4bin_fixed_w125", 1.25),
):
    source(
        nm,
        desspec,
        "DES Y6 sources, Table II means imposed",
        "arXiv:2601.14559 Table II means, n_eff, sigma_e. The June table kept these as the CORE means: the tail raised "
        "the stacked mean by 0.02-0.04.",
        [d[6] for d in DES],
        0,
        sc,
    )


def lens(name, nzs, dens, bias, dz, label, prov):
    ntot = float(sum(dens))
    bins = [
        {
            "name": f"lens_{i + 1}",
            "nz": [round(float(v), 6) for v in norm(n)],
            "frac": float(dens[i] / ntot),
            "mean_z": round(mean(norm(n)), 4),
            "bias": float(bias[i]),
            "dz_prior_sigma": dz,
        }
        for i, n in enumerate(nzs)
    ]
    write(name, "lens", label, prov, bins, ntot)


# Cail's 5 bins
edges = [0.05 + 0.1 * i for i in range(6)]
erf = np.vectorize(math.erf)


def tophat(lo, hi, s0):
    s = s0 * (1 + 0.5 * (lo + hi))
    return 0.5 * (erf((Z - lo) / (s * 2**0.5)) - erf((Z - hi) / (s * 2**0.5))).clip(0)


cd, cb = [0.121, 0.203, 0.154, 0.074, 0.027], [1.05, 1.19, 1.37, 1.35, 1.53]
lens(
    "lens_lsx_cail_5bin",
    [tophat(edges[i], edges[i + 1], 0.012) for i in range(5)],
    cd,
    cb,
    0.008,
    "LSx v0.92 lenses as on Cail's slide 22",
    "Slide 22: densities estimated (dN/dz guess), scatter 0.012(1+z), biases from w(theta).",
)

# LSx v0.92's own
d = np.genfromtxt(SP / "results/selcmp/LSx_v0.92_nz_r1.csv", delimiter=",", names=True)
zc = 0.5 * (d["z_lo"] + d["z_hi"])
cnt = [
    s["n_gal"]
    for s in json.load(open(SP / "docs/paper/figures/wtheta_fullsky/meta.json"))[
        "shells"
    ]
]
b10 = [
    s["fit"]["b"]
    for s in json.load(open(SP / "docs/paper/figures/wp_shells/meta.json"))["shells"]
]
tot = 8.53e6 / (4099 * 3600)
dens10 = np.array(cnt) / sum(cnt) * tot
nz10 = [np.interp(Z, zc, d[f"shell{i}"], left=0, right=0) for i in range(10)]
nz10 = [norm(n) for n in nz10]
prov = (
    "LSx v0.92 r1 n(z) per 0.05 shell (spherex-allsky results/selcmp), galaxy counts per shell 39.2M, w_p biases; "
    "total 8.53M on 4,099 deg2 (slide 22)."
)
lens(
    "lens_lsx_v092_10bin", nz10, dens10, b10, 0.008, "LSx v0.92, ten 0.05 shells", prov
)
nz5 = [
    dens10[2 * i] * nz10[2 * i] + dens10[2 * i + 1] * nz10[2 * i + 1] for i in range(5)
]
b5 = [
    (dens10[2 * i] * b10[2 * i] + dens10[2 * i + 1] * b10[2 * i + 1])
    / (dens10[2 * i] + dens10[2 * i + 1])
    for i in range(5)
]
lens(
    "lens_lsx_v092_5bin",
    nz5,
    [dens10[2 * i] + dens10[2 * i + 1] for i in range(5)],
    b5,
    0.008,
    "LSx v0.92, five 0.1 bins (own n(z), counts, bias)",
    prov,
)


# ---------------- DES lens variants (MagLim++ Table II; Gaussian widths as in June; bias 1.2+0.6z)
ML = [
    (0.306, 0.045, 0.128),
    (0.435, 0.050, 0.092),
    (0.624, 0.065, 0.097),
    (0.778, 0.075, 0.123),
    (0.903, 0.085, 0.096),
    (1.011, 0.095, 0.097),
]


def maglim(name, idx, label, wscale=1.0):
    nzs = [gauss(ML[i][0], ML[i][1] * wscale) for i in idx]
    lens(
        name,
        nzs,
        [ML[i][2] for i in idx],
        [1.2 + 0.6 * ML[i][0] for i in idx],
        0.005,
        label,
        "arXiv:2601.14559 Table II means and densities; Gaussian widths and bias 1.2+0.6z are stand-ins (June).",
    )


maglim("lens_des_maglim_zlt055", [0, 1], "DES MagLim++ bins 1,2 only (z<0.55)")
maglim("lens_des_maglim_hi", [2, 3, 4, 5], "DES MagLim++ bins 3-6 only (z>0.55)")
maglim("lens_des_maglim_5fid", [0, 2, 3, 4, 5], "DES MagLim++ fiducial (bins 1,3-6)")


# LSx with photo-z-like smearing and MagLim density
def smear(n, s0):
    out = np.zeros_like(n)
    for j in np.nonzero(n > 0)[0]:
        s = s0 * (1 + Z[j])
        out += n[j] * np.exp(-0.5 * ((Z - Z[j]) / s) ** 2) / s
    return out


lens(
    "lens_lsx_v092_5bin_smear05",
    [smear(n, 0.05) for n in nz5],
    [dens10[2 * i] + dens10[2 * i + 1] for i in range(5)],
    b5,
    0.008,
    "LSx 5 bins, smeared by 0.05(1+z)",
    "LSx n(z) convolved with sigma=0.05(1+z): a photo-z-like lens sample of the same galaxies.",
)
d22 = np.array([dens10[2 * i] + dens10[2 * i + 1] for i in range(5)]) * (0.220 / tot)
lens(
    "lens_lsx_v092_5bin_lowdens",
    nz5,
    d22,
    b5,
    0.008,
    "LSx 5 bins at MagLim z<0.55 density (0.22)",
    "as LSx, density scaled.",
)
# Combined: LSx 5 + DES bins 3-6
cmb_n = nz5 + [gauss(ML[i][0], ML[i][1]) for i in (2, 3, 4, 5)]
cmb_d = [dens10[2 * i] + dens10[2 * i + 1] for i in range(5)] + [
    ML[i][2] for i in (2, 3, 4, 5)
]
cmb_b = b5 + [1.2 + 0.6 * ML[i][0] for i in (2, 3, 4, 5)]
lens(
    "lens_lsx_plus_des_hi",
    cmb_n,
    cmb_d,
    cmb_b,
    0.008,
    "LSx 5 bins + DES MagLim++ bins 3-6",
    "combination; independent shot noise.",
)
# Combined: LSx ten shells + DES bins 3-6
lens(
    "lens_lsx_v092_10bin_plus_des_hi",
    nz10 + [gauss(ML[i][0], ML[i][1]) for i in (2, 3, 4, 5)],
    list(dens10) + [ML[i][2] for i in (2, 3, 4, 5)],
    list(b10) + [1.2 + 0.6 * ML[i][0] for i in (2, 3, 4, 5)],
    0.008,
    "LSx 10 shells + DES MagLim++ bins 3-6",
    "combination; independent shot noise.",
)


# ---------------- what higher-z lenses could bring UNIONS: LSx 5 + stand-ins
def box(lo, hi, s=0.0005):
    return 0.5 * (erf((Z - lo) / (s * 2**0.5)) - erf((Z - hi) / (s * 2**0.5))).clip(0)


DLRG = [
    (0.6, 0.8, 0.065, 2.4),
    (0.8, 1.1, 0.045, 2.7),
]  # DESI-LRG-like: 0.6<z<1.1, 0.11 per arcmin2 in all, b = 1.7/D; assumed
lens(
    "lens_lsx5_plus_lrg_hi",
    nz5 + [box(a, b) for a, b, _, _ in DLRG],
    [dens10[2 * i] + dens10[2 * i + 1] for i in range(5)] + [d for *_, d, _ in DLRG],
    b5 + [x for *_, x in DLRG],
    0.008,
    "LSx 5 bins + DESI-LRG-like 0.6-1.1",
    "Stand-in: 0.11 per arcmin2 in two bins, top-hat (spectroscopic), b=1.7/D. Not a measured sample.",
)
