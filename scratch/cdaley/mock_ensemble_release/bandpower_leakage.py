"""Shear power above the workspaces' lmax, scattered into the bandpowers.

    python bandpower_leakage.py [lmax ...]

The release's pseudo-Cl workspaces hold multipoles up to 2047, of the shear and
of the mask. Here the theory is coupled with a matrix reaching lmax (and the mask
to 2 lmax), its pseudo-Cl below 2048 are decoupled with the release workspace,
and the result is compared with the mocks' mean bandpowers. Writes
pack/bandpower_leakage.{npz,png}.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pymaster as nmt
from settings import BINS, PAIRS, ROOT, glass_config, namaster_bins

from sp_validation.mocks.painted import prepare_lensing_spectra

lmaxes = [int(x) for x in sys.argv[1:]] or [4095, 8191]
spectra = prepare_lensing_spectra(glass_config(), ROOT / "cache")[2]["cl_ee"]
mocks = np.array(
    [np.load(p)["cl"] for p in sorted((ROOT / "vectors").glob("[0-9]*.npz"))]
)
ell = namaster_bins().get_effective_ells()
n = namaster_bins().lmax + 1


def field(b, lmax):
    cat = np.load(ROOT / f"geometry/bin{b}.npy")
    return nmt.NmtFieldCatalog(
        positions=[cat["ra"], cat["dec"]],
        weights=cat["w"],
        field=np.zeros((2, len(cat))),
        lmax=lmax,
        lmax_mask=2 * lmax,
        spin=2,
        lonlat=True,
    )


theory = np.zeros((1 + len(lmaxes), *mocks.shape[1:]))
release = {}
for p, (a, b) in enumerate(PAIRS):
    release[p] = nmt.NmtWorkspace.from_file(
        str(ROOT / f"geometry/workspace_{a}_{b}.fits")
    )
    full = np.zeros((4, n))
    full[0] = spectra[a - 1, b - 1][:n]
    theory[0, p] = release[p].decouple_cell(release[p].couple_cell(full))
for k, lmax in enumerate(lmaxes, 1):
    fields = {b: field(b, lmax) for b in BINS}
    bins = nmt.NmtBin.from_lmax_linear(lmax, 50)
    for p, (a, b) in enumerate(PAIRS):
        wide = nmt.NmtWorkspace.from_fields(fields[a], fields[b], bins)
        full = np.zeros((4, lmax + 1))
        full[0] = spectra[a - 1, b - 1][: lmax + 1]
        theory[k, p] = release[p].decouple_cell(wide.couple_cell(full)[:, :n])
        print(lmax, a, b, flush=True)
        del wide

mean, error = mocks.mean(0), mocks.std(0, ddof=1) / len(mocks) ** 0.5
np.savez(
    ROOT / "pack/bandpower_leakage.npz",
    ell=ell,
    theory=theory,
    mean=mean,
    error=error,
    lmax=[n - 1, *lmaxes],
)
weight = theory[0, :, :1] / error[:, [0, 3]] ** 2  # (pair, [EE, BB], band)
norm = (theory[0, :, :1] * weight).sum(0)
cut = (ell > 300) & (ell < 1600)


def combine(x):
    """Excess over the release-window theory, in units of the EE theory."""
    return ((x - theory[0])[:, [0, 3]] * weight).sum(0) / norm


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
for i, ax in enumerate(axes):
    ax.errorbar(
        ell,
        100 * combine(mean)[i],
        100 * norm[i] ** -0.5,
        fmt="ko",
        ms=4,
        label=f"mean of {len(mocks)} mocks",
    )
    for k, (lmax, color) in enumerate(zip(lmaxes, ("#e08e0b", "#2c6fbb")), 1):
        ax.plot(
            ell,
            100 * combine(theory[k])[i],
            color=color,
            label=f"theory with power to ℓ = {lmax}",
        )
    ax.axvspan(300, 1600, color="0.93", zorder=0)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set(xlabel="ℓ", title=("EE", "BB")[i])
axes[0].set_ylabel("excess over the release windows' prediction\n[% of C_ℓ^EE]")
axes[0].legend(fontsize=8)
fig.savefig(ROOT / "pack/bandpower_leakage.png", dpi=150)

for k, label in enumerate([n - 1, *lmaxes]):
    t = theory[k][:, 0][:, cut]
    w = t / error[:, 0][:, cut] ** 2
    amplitude = (mean[:, 0][:, cut] * w).sum() / (t * w).sum()
    chi2 = [
        (((mean - theory[k])[:, j][:, cut] / error[:, j][:, cut]) ** 2).sum()
        for j in (0, 3)
    ]
    print(
        f"lmax {label}: EE amplitude {amplitude:.4f} ± {(t * w).sum() ** -0.5:.4f}, diagonal chi2 EE, BB = {chi2[0]:.1f}, {chi2[1]:.1f} of {t.size}"
    )
for i in range(len(ell)):
    print(
        f"{ell[i]:7.1f} "
        + "  ".join(
            f"{100 * combine(x)[j][i]:+6.2f}"
            for j in (0, 1)
            for x in (mean, *theory[1:])
        )
    )
