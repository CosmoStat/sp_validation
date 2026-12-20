"""Populations, IA truths, sample partitions and analysis models for the PAH x IA forecast.

Every number here is an input assumption traced to a Pando finding:
  * optical red fraction of UNIONS v2 sources per bin: 1 - f_blue, f_blue = [0.85, 0.79, 0.88, 0.90]
    (intrinsic_alignments/size-alignment-paper/unions-blue-sources-straddle-the-crossing)
  * blue small-half (R_e < 4.6 kpc) weight fraction per bin [0.845, 0.692, 0.513, 0.351], and the
    measured size-split Delta A1 = +1.50 +/- 0.18 on real UNIONS x LSx
    (unions-3x2pt-theory/unions-3x2pt-real-data-blue-ia-size-split-check)
  * dusty PAH-strong fraction of the optical red sequence 17-21% in DESI BGS, with w_g+ consistent
    with zero (+0.006 +/- 0.012 vs +0.060 +/- 0.005 for PAH-purified ellipticals), 85.7% PAH recovery
    (spherex/spherex-allsky/pah-3p3um-fastspecfit-galaxy-classification)
  * PAH-strong *large* discs align tangentially (A1 ~ -4) and PAH-strong red spheroids at +0.6 +/- 1.1
    (intrinsic_alignments/blue-alignments-paper/pah-vs-colour-and-morphology-for-ia), which is why the
    dusty population is "zero on average", not zero by construction: truth T1 tests that.
"""

from __future__ import annotations

import numpy as np

from pahia_engine import (IAModel, LensSample, SourceSample, Config, nla_z, cheb1)

F_RED = np.array([0.15, 0.21, 0.12, 0.10])
S_SMALL = np.array([0.845, 0.692, 0.513, 0.351])
Z_MEAN_SRC = np.array([0.293, 0.456, 0.609, 0.916])


def s_small_of_z(z):
    """Blue small-half fraction as a continuous function of z (R_e cut ~ D_A(z) inside a bin)."""
    return np.interp(z, Z_MEAN_SRC, S_SMALL)  # flat beyond the end bins


# ----------------------------------------------------------------------------- truths
TRUTHS = {
    "T0_fiducial": dict(A_E=4.0, eta_E=0.0, A_D=0.0, A_s=0.6, A_l=-0.9, d=[0.25] * 4,
                        label="Fiducial: red ellipticals +4, dusty discs 0, blue crosses at 5 kpc"),
    "T1_dusty_tangential": dict(A_E=4.0, eta_E=0.0, A_D=-1.5, A_s=0.6, A_l=-0.9, d=[0.25] * 4,
                                label="Dusty discs tangential (A1 = -1.5, large-disc share of -4)"),
    "T2_dusty_evolving": dict(A_E=4.0, eta_E=0.0, A_D=0.0, A_s=0.6, A_l=-0.9, d=[0.15, 0.22, 0.30, 0.40],
                              label="Dusty fraction of the red sequence rises 15% -> 40% with z"),
    "T3_strong_red": dict(A_E=6.0, eta_E=0.0, A_D=0.0, A_s=0.6, A_l=-0.9, d=[0.25] * 4,
                          label="Strong red ellipticals (A1 = +6)"),
    "T4_red_evolving": dict(A_E=4.0, eta_E=-1.5, A_D=0.0, A_s=0.6, A_l=-0.9, d=[0.25] * 4,
                            label="Red A1 falls with z (luminosity dimming, eta = -1.5)"),
    "C0_closure_nla": dict(A_E=0.5, eta_E=0.0, A_D=0.5, A_s=0.5, A_l=0.5, d=[0.25] * 4,
                           label="Closure: every population A1 = +0.5"),
}


def pop_amp_true(pop, z, T):
    if pop == "E":
        return nla_z(T["A_E"], T["eta_E"], z)
    if pop == "D":
        return np.full_like(z, T["A_D"], dtype=float)
    if pop == "Bs":
        return np.full_like(z, T["A_s"], dtype=float)
    if pop == "Bl":
        return np.full_like(z, T["A_l"], dtype=float)
    raise ValueError(pop)


def comp_of(sample, z, T):
    """Composition weights as functions of z (blue size mix varies continuously within a bin)."""
    j = sample.bin
    d = T["d"][j]
    c = sample.comp
    out = {}
    # red part: 'R' means optical red with the truth's dusty fraction; labelled red samples carry explicit E/D
    for p, w in c.items():
        if p == "R":
            out["E"] = out.get("E", 0) + w * (1 - d)
            out["D"] = out.get("D", 0) + w * d
        elif p in ("RE", "RD"):
            r, q = w
            nE = (1 - d) * (1 - q) + d * (1 - r)
            nD = (1 - d) * q + d * r
            wE = ((1 - d) * (1 - q) / nE) if p == "RE" else ((1 - d) * q / nD)
            out["E"] = out.get("E", 0) + wE
            out["D"] = out.get("D", 0) + (1 - wE)
        elif p == "B":
            ss = s_small_of_z(z)
            out["Bs"] = out.get("Bs", 0) + w * ss
            out["Bl"] = out.get("Bl", 0) + w * (1 - ss)
        else:
            out[p] = out.get(p, 0) + w
    return out


def truth_amp(T):
    def amp(sample, z):
        tot = np.zeros_like(z, dtype=float)
        for p, w in comp_of(sample, z, T).items():
            tot = tot + w * pop_amp_true(p, z, T)
        return tot
    return amp


# ----------------------------------------------------------------------------- partitions
PAH_REALISTIC = dict(cover=[0.40, 0.10, 0.0, 0.0], recov=0.75, fpr=0.08)
PAH_IDEAL = dict(cover=[1.0, 1.0, 1.0, 1.0], recov=0.857, fpr=0.05)


def lenses_default():
    return [LensSample(f"L{i+1}", i, 1.0) for i in range(5)]


def lenses_split():
    """Each LSx bin split 40/60 into PAH-weak red (higher bias) and the rest; independent biases."""
    out = []
    for i in range(5):
        out.append(LensSample(f"L{i+1}r", i, 0.4, 1.12))
        out.append(LensSample(f"L{i+1}x", i, 0.6, 0.92))
    return out


def part_pooled():
    return [SourceSample(f"S{j+1}", j, 1.0, {"R": F_RED[j], "B": 1 - F_RED[j]}, "pooled") for j in range(4)]


def part_colour(size_split=False):
    out = []
    for j in range(4):
        out.append(SourceSample(f"S{j+1}R", j, F_RED[j], {"R": 1.0}, "R"))
        out += _blue(j, size_split)
    return out


def _blue(j, size_split):
    fb = 1 - F_RED[j]
    if not size_split:
        return [SourceSample(f"S{j+1}B", j, fb, {"B": 1.0}, "B")]
    return [SourceSample(f"S{j+1}Bs", j, fb * S_SMALL[j], {"Bs": 1.0}, "Bs"),
            SourceSample(f"S{j+1}Bl", j, fb * (1 - S_SMALL[j]), {"Bl": 1.0}, "Bl")]


def part_pah(pah, d_fid=0.25, size_split=False):
    """Optical red split by PAH where labels exist.

    Labelled red galaxies go to an E-like sample (PAH-weak) or a D-like sample (PAH-strong),
    with recovery `recov` of true dusty discs and false-positive rate `fpr` of ellipticals;
    the rest of the red sequence stays an unlabelled mixture.  Sample *fractions* (shape noise)
    use the fiducial dusty fraction; *compositions* follow each truth's own dusty fraction.
    """
    out = []
    for j in range(4):
        fr, c = F_RED[j], pah["cover"][j]
        r, q = pah["recov"], pah["fpr"]
        if c > 0:
            nE = (1 - d_fid) * (1 - q) + d_fid * (1 - r)   # labelled PAH-weak
            nD = (1 - d_fid) * q + d_fid * r               # labelled PAH-strong
            out.append(SourceSample(f"S{j+1}E", j, fr * c * nE, {"RE": (r, q)}, "E"))
            out.append(SourceSample(f"S{j+1}D", j, fr * c * nD, {"RD": (r, q)}, "D"))
        if c < 1:
            out.append(SourceSample(f"S{j+1}R", j, fr * (1 - c), {"R": 1.0}, "R"))
        out += _blue(j, size_split)
    return out


# ----------------------------------------------------------------------------- models
def _wide(x):
    return None


def model_pooled_nla():
    return IAModel("NLA (1p)", [("A", 0.5, None)], lambda s, z, t: np.full_like(z, t["A"]))


def model_pooled_nlaz():
    return IAModel("NLA-z (2p)", [("A", 0.5, None), ("eta", 0.0, None)],
                   lambda s, z, t: nla_z(t["A"], t["eta"], z))


def model_pooled_cheb1():
    return IAModel("Cheb-1 (2p)", [("c0", 0.5, None), ("c1", 0.0, None)],
                   lambda s, z, t: cheb1(t["c0"], t["c1"], z))


def model_pooled_perbin():
    def amp(s, z, t):
        return np.full_like(z, t[f"A{s.bin}"])
    return IAModel("NLA per-bin (4p)", [(f"A{j}", 0.5, None) for j in range(4)], amp)


def _blue_part(s, z, t, blue_model):
    if s.label == "B":
        if blue_model == "nlaz":
            return nla_z(t["A_B"], t["eta_B"], z)
        return cheb1(t["cB0"], t["cB1"], z)
    if s.label == "Bs":
        return nla_z(t["A_s"], t["eta_s"], z)
    if s.label == "Bl":
        return nla_z(t["A_l"], t["eta_l"], z)
    return None


def _blue_params(blue_model, size_split):
    if size_split:
        return [("A_s", 0.6, None), ("eta_s", 0.0, None), ("A_l", -0.9, None), ("eta_l", 0.0, None)]
    if blue_model == "nlaz":
        return [("A_B", 0.0, None), ("eta_B", 0.0, None)]
    return [("cB0", 0.0, None), ("cB1", 0.0, None)]


def model_colour(blue_model="cheb", size_split=False, red_prior=None):
    """Optical red / blue.  red_prior=(centre, sigma) on A_R: a BGS-calibrated red amplitude that
    necessarily folds in the BGS dusty fraction."""
    pr = [("A_R", red_prior[0] if red_prior else 3.0, red_prior[1] if red_prior else None), ("eta_R", 0.0, None)]

    def amp(s, z, t):
        if s.label == "R":
            return nla_z(t["A_R"], t["eta_R"], z)
        return _blue_part(s, z, t, blue_model)
    nm = "2-pop colour" + (" + 5 kpc split" if size_split else "") + (" + BGS red prior" if red_prior else "")
    return IAModel(nm, pr + _blue_params(blue_model, size_split), amp)


def model_pah(pah, d_fid=0.25, blue_model="cheb", size_split=False, E_prior=None, D_prior=(0.0, 0.8),
              d_prior=(0.20, 0.10)):
    """Three populations.  Labelled samples' compositions use the known recovery / FPR; the
    unlabelled red mixture is (1-d) A_E(z) + d A_D with d a nuisance (prior from BGS, 17-21%)."""
    r, q = pah["recov"], pah["fpr"]
    ps = [("A_E", E_prior[0] if E_prior else 4.0, E_prior[1] if E_prior else None), ("eta_E", 0.0, None),
          ("A_D", D_prior[0], D_prior[1]), ("d", d_prior[0], d_prior[1])]

    def amp(s, z, t):
        aE = nla_z(t["A_E"], t["eta_E"], z)
        aD = np.full_like(z, t["A_D"])
        d = t["d"]
        if s.label in ("E", "D"):
            nE = (1 - d) * (1 - q) + d * (1 - r)
            nD = (1 - d) * q + d * r
            if s.label == "E":
                return ((1 - d) * (1 - q) * aE + d * (1 - r) * aD) / nE
            return ((1 - d) * q * aE + d * r * aD) / nD
        if s.label == "R":
            return (1 - d) * aE + d * aD
        return _blue_part(s, z, t, blue_model)
    nm = "3-pop PAH" + (" + 5 kpc split" if size_split else "") + (" + BGS ellip. prior" if E_prior else "")
    return IAModel(nm, ps + _blue_params(blue_model, size_split), amp)
