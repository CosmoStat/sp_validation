"""The mean of 200 release-matched mocks against the old and new windows.

Reads windows.npz and the mock pack; writes windows.png and prints the
amplitude and chi^2 of C_ell^EE and the chi^2 of C_ell^BB for 300 < l < 1600,
with the release covariance over the number of mocks, and how the power the
windows gain depends on the baryon feedback of the theory.
"""

import matplotlib.pyplot as plt
import numpy as np
import sacc
from settings import MOCKS, OUT, PAIRS

from sp_validation import theory

template = sacc.Sacc.load_fits(str(MOCKS / "pack/RELEASE_MOCK_00001_tomo.sacc"))
mocks = np.load(MOCKS / "pack/means_200.npz")["mean"]
covariance = template.covariance.dense / len(mocks)
w = np.load(OUT / "windows.npz")
cl = np.load(OUT / "mock_theory.npz")["cl_ee"]


def predict(windows, cl):
    """(pair, band) bandpowers of a (bin, bin, l) spectrum."""
    return np.array(
        [W.T @ cl[a - 1, b - 1][: len(W)] for W, (a, b) in zip(windows, PAIRS)]
    )


def rows(spectrum):
    return np.array(
        [
            template.indices(
                f"galaxy_shear_cl_{spectrum}", (f"source_{a - 1}", f"source_{b - 1}")
            )
            for a, b in PAIRS
        ]
    )


ell = np.array([template.data[i].tags["ell"] for i in rows("ee")[0]])
cut = (ell > 300) & (ell < 1600)
data = {s: mocks.mean(0)[rows(s)] for s in ("ee", "bb")}
ee = {"old": predict(w["old"], cl), "new": predict(w["new"], cl)}
# SACC holds one window per bandpower, so it predicts no BB from EE.
bb = {"old": 0 * ee["old"], "new": w["coupled"][:, 3]}
COLORS = {"old": "#c44e24", "new": "#2c6fbb"}
LABELS = {"old": "windows to ℓ = 2047", "new": "windows to ℓ = 8191"}


def chi2(residual, r):
    return residual @ np.linalg.solve(covariance[np.ix_(r, r)], residual)


def fit(d, t, r):
    """Amplitude of t in d, its error, and chi^2 of d - t."""
    weighted = np.linalg.solve(covariance[np.ix_(r, r)], t)
    norm = t @ weighted
    return weighted @ d / norm, norm**-0.5, chi2(d - t, r)


def flat(x):
    return x[:, cut].ravel()


pairwise = {}
for key in ("old", "new"):
    A, error, chi2_ee = fit(flat(data["ee"]), flat(ee[key]), flat(rows("ee")))
    chi2_bb = chi2(flat(data["bb"] - bb[key]), flat(rows("bb")))
    print(
        f"{key}: EE amplitude {A:.4f} ± {error:.4f}, "
        f"chi2 EE {chi2_ee:.1f}, BB {chi2_bb:.1f} of {cut.sum() * len(PAIRS)}"
    )
    pairwise[key] = np.array(
        [
            fit(d[cut], t[cut], r[cut])
            for d, t, r in zip(data["ee"], ee[key], rows("ee"))
        ]
    )
    for pair, (A, error, c) in zip(PAIRS, pairwise[key]):
        pull = (A - 1) / error
        print(f"  {pair}: {A:.4f} ± {error:.4f} ({pull:+.1f} sigma), chi2 {c:.1f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
ax = axes[0, 0]
p = PAIRS.index((2, 3))
for band in (12, 20, 27):
    for key in ("new", "old"):
        W = np.abs(w[key][p][2:, band])
        ax.loglog(np.arange(2, 2 + len(W)), W, color=COLORS[key], lw=1)
ax.axvline(2048, color="0.5", lw=0.8, ls=":")
ax.set(
    xlabel="ℓ",
    ylabel="|window|",
    ylim=(1e-8, 0.1),
    title=f"Windows of three bandpowers (ℓ = {ell[12]:.0f}, {ell[20]:.0f}, {ell[27]:.0f}), bins 2×3",
)
ax.legend(
    [plt.Line2D([], [], color=COLORS[k]) for k in ("old", "new")],
    [LABELS[k] for k in ("old", "new")],
    fontsize=9,
)

diagonal = {s: covariance[rows(s), rows(s)] for s in ("ee", "bb")}
for ax, s, model in ((axes[0, 1], "ee", ee), (axes[1, 0], "bb", bb)):
    weight = ee["new"] / diagonal[s]
    norm = (ee["new"] * weight).sum(0)
    for key, dx in (("old", 0.985), ("new", 1.015)):
        y = ((data[s] - model[key]) * weight).sum(0) / norm
        ax.errorbar(
            ell * dx,
            100 * y,
            100 * norm**-0.5,
            fmt="o",
            ms=4,
            color=COLORS[key],
            label=LABELS[key],
        )
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvspan(300, 1600, color="0.94", zorder=0)
    ax.set(
        xlabel="ℓ",
        ylabel="mock mean − prediction  [% of $C_ℓ^{EE}$]",
        xlim=(100, 2100),
        ylim=(-4, 8),
        title={"ee": "EE, ten bin pairs combined", "bb": "BB, ten bin pairs combined"}[
            s
        ],
    )
ax = axes[1, 1]
for key, dx in (("old", -0.12), ("new", 0.12)):
    A, error, _ = pairwise[key].T
    ax.errorbar(np.arange(10) + dx, A, error, fmt="o", ms=5, color=COLORS[key])
ax.axhline(1, color="0.5", lw=0.8)
ax.set_xticks(range(10), [f"{a}×{b}" for a, b in PAIRS])
ax.set(xlabel="bin pair", title="EE amplitude, mock mean / prediction, 300 < ℓ < 1600")
fig.savefig(OUT / "windows.png", dpi=150)

z, *nz = np.loadtxt("/scratch/cdaley/unions/data/v2.x/v2.0.0/nz/nz_tomo.txt").T
analysis = theory.load_analysis_cosmology().to_params()
grid = np.arange(1, 8192)
for log_t in (7.3, 7.8, 8.0):
    spectra = theory.c_ell(analysis | {"logT_AGN": log_t}, z, np.array(nz).T, grid)
    cl = np.zeros((4, 4, 8192))
    for a, b in PAIRS:
        cl[a - 1, b - 1, 1:] = spectra[f"W{a}xW{b}"]
    old, new = predict(w["old"], cl), predict(w["new"], cl)
    inside, half = (predict(w["new"][:, :n], cl) for n in (2048, 4096))
    total, mask, middle = (
        100 * (fit(flat(x), flat(old), flat(rows("ee")))[0] - 1)
        for x in (new, inside, half)
    )
    print(
        f"logT_AGN {log_t}: the new windows add {total:.2f}% to C_ell^EE: "
        f"{mask:.2f}% from mask multipoles above 2047, {middle - mask:.2f}% from "
        f"shear at 2047 < l < 4096, {total - middle:.2f}% from shear above"
    )
