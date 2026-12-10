"""The packed ensemble against the release covariance and against its input theory.

s = <chi2>/dof about the ensemble mean, times N/(N-1): 1 if the covariance
describes the mocks' scatter. The theory is the sky's own shell-ensemble C_ell,
pushed through the same bandpowers, pair-weighted bins and COSEBIs operators.
Writes pack/checks.json and pack/{s,mean,variance}.png.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pymaster as nmt
import sacc
from scipy.special import eval_jacobi
from settings import GRIDS, PAIRS, ROOT, glass_config

from sp_validation.mocks.painted import prepare_lensing_spectra

pack = ROOT / "pack"
(means,) = [max(pack.glob("means_*.npz"), key=lambda p: int(p.stem.split("_")[1]))]
mocks = np.load(means)["mean"]
template = sacc.Sacc.load_fits(str(next(pack.glob("*_tomo.sacc"))))
cov = template.covariance.dense
N = len(mocks)
P = "galaxy_shear_"


def rows(types, tag=None, low=-np.inf, high=np.inf):
    return np.array(
        [
            i
            for i, d in enumerate(template.data)
            if d.data_type[len(P) :] in types
            and (tag is None or low <= d.tags[tag] <= high)
        ]
    )


ANGLE, ELL, MODE = ("theta", 12, 83), ("ell", 300, 1600), ("n", 1, 6)
PROBES = {
    "ξ± 12–83′": ("E", rows(("xi_plus", "xi_minus"), *ANGLE)),
    "ξ+ 12–83′": ("E", rows(("xi_plus",), *ANGLE)),
    "ξ− 12–83′": ("E", rows(("xi_minus",), *ANGLE)),
    "COSEBI EE 1–6": ("E", rows(("cosebi_ee",), *MODE)),
    "C_ℓ^EE 300–1600": ("E", rows(("cl_ee",), *ELL)),
    "ξ_B± 12–83′": ("B", rows(("xiPureB_plus", "xiPureB_minus"), *ANGLE)),
    "COSEBI BB 1–6": ("B", rows(("cosebi_bb",), *MODE)),
    "C_ℓ^BB 300–1600": ("B", rows(("cl_bb",), *ELL)),
}
rng = np.random.default_rng(1)
delta = mocks - mocks.mean(0)
result = {"n_mocks": N, "s": {}}
for name, (kind, r) in PROBES.items():
    chi2 = np.einsum(
        "mi,ij,mj->m", delta[:, r], np.linalg.inv(cov[np.ix_(r, r)]), delta[:, r]
    ) * (N / (N - 1))
    s = chi2 / len(r)
    error = np.std([rng.choice(s, N).mean() for _ in range(2000)])
    result["s"][name] = dict(kind=kind, dof=len(r), s=s.mean(), error=error)
    print(f"{name:18s} dof {len(r):3d}  s = {s.mean():.3f} ± {error:.3f}")

# Theory in every row the mocks fill, from the sky's C_ell.
spectra = prepare_lensing_spectra(glass_config(), ROOT / "cache")[2]
ell = spectra["ell"][2:]
first = np.load(next((ROOT / "vectors").glob("[0-9]*.npz")))
theta = np.radians(first["integration_meanr"] / 60)
operators = np.load(ROOT / "geometry/operators.npz")
report = GRIDS["reporting"][2]
theory = np.zeros(len(template.data))
# The wide grid is smooth in theta: evaluate on 400 nodes and interpolate.
node = np.geomspace(theta.min() * 0.999, theta.max() * 1.001, 400)
kernel = [np.zeros((len(node), len(ell))) for _ in range(2)]
for k, t in enumerate(node):
    kernel[0][k] = np.cos(t / 2) ** 4 * eval_jacobi(ell - 2, 0, 4, np.cos(t))
    kernel[1][k] = np.sin(t / 2) ** 4 * eval_jacobi(ell - 2, 4, 0, np.cos(t))
for p, (a, b) in enumerate(PAIRS):
    tracers = (f"source_{a - 1}", f"source_{b - 1}")
    ee = spectra["cl_ee"][a - 1, b - 1]
    power = (2 * ell + 1) / (4 * np.pi) * ee[2:]
    fine = [
        np.interp(np.log(theta[p]), np.log(node), matrix @ power) for matrix in kernel
    ]
    binned = [operators["binning"][p] @ x for x in fine]
    modes = operators["cosebis"][p] @ np.concatenate(fine)
    pure = operators["pure_eb"][p] @ np.concatenate(fine)
    workspace = nmt.NmtWorkspace.from_file(
        str(ROOT / f"geometry/workspace_{a}_{b}.fits")
    )
    nell = workspace.get_coupling_matrix().shape[0] // 4
    full = np.zeros((4, nell))
    full[0] = ee[:nell]
    bands = workspace.decouple_cell(workspace.couple_cell(full))
    n = len(modes) // 2
    products = {
        "xi_plus": binned[0],
        "xi_minus": binned[1],
        "cosebi_ee": modes[:n],
        "cosebi_bb": modes[n:],
        "cl_ee": bands[0],
        "cl_eb": bands[1],
        "cl_bb": bands[3],
    }
    for i, mode in enumerate(("E", "B", "Amb")):
        for j, sign in enumerate(("plus", "minus")):
            start = (2 * i + j) * report
            products[f"xiPure{mode}_{sign}"] = pure[start : start + report]
    for name, value in products.items():
        theory[template.indices(P + name, tracers)] = value

pull = (mocks.mean(0) - theory) / np.sqrt(np.diag(cov) / N)
result["mean"] = {}
for name, (_, r) in PROBES.items():
    d = mocks.mean(0)[r] - theory[r]
    inverse = np.linalg.inv(cov[np.ix_(r, r)] / N)
    entry = dict(chi2=d @ inverse @ d, dof=len(r))
    if np.any(theory[r]):
        # Amplitude of the theory in the ensemble mean.
        norm = theory[r] @ inverse @ theory[r]
        entry.update(
            amplitude=theory[r] @ inverse @ mocks.mean(0)[r] / norm,
            error=norm**-0.5,
        )
    result["mean"][name] = entry
    print(name, {k: round(float(v), 4) for k, v in entry.items()})
(pack / "checks.json").write_text(json.dumps(result, indent=1, default=float))

BLUE, RED = "#2c6fbb", "#c0392b"
fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
for y, (name, v) in enumerate(result["s"].items()):
    color = BLUE if v["kind"] == "E" else RED
    ax.errorbar(v["s"], -y, xerr=v["error"], fmt="o", color=color, capsize=3)
    ax.text(1.115, -y, f"{v['s']:.3f} ± {v['error']:.3f}", va="center", fontsize=9)
ax.axvspan(0.98, 1.02, color="0.9", zorder=0)
ax.axvline(1, color="0.4", lw=0.8)
ax.set(
    yticks=-np.arange(len(PROBES)),
    yticklabels=list(PROBES),
    xlim=(0.9, 1.17),
    xlabel="s = ⟨χ²⟩/dof against the release covariance (band: ±2%)",
    title=f"Scatter of {N} release-matched mocks: E modes blue, B modes red",
)
fig.savefig(pack / "s.png", dpi=160)

PANELS = [
    ("xi_plus", "theta", "ξ+"),
    ("xi_minus", "theta", "ξ−"),
    ("cl_ee", "ell", "C_ℓ^EE"),
    ("cosebi_ee", "n", "COSEBI E_n"),
    ("cl_bb", "ell", "C_ℓ^BB"),
    ("cosebi_bb", "n", "COSEBI B_n"),
]
variance = mocks.var(0, ddof=1) / np.diag(cov)
for file, label, quantity in (
    ("mean", "(mean − theory) / error on the mean", pull),
    ("variance", "mock variance / covariance diagonal", variance),
):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    for ax, (name, tag, title) in zip(axes.flat, PANELS):
        values = []
        for p, (a, b) in enumerate(PAIRS):
            r = template.indices(P + name, (f"source_{a - 1}", f"source_{b - 1}"))
            x = [template.data[i].tags[tag] for i in r]
            values.append(quantity[r])
            ax.plot(x, quantity[r], color=plt.cm.viridis(p / 10), lw=0.9, alpha=0.7)
        ax.plot(x, np.mean(values, 0), "k", lw=2, label="mean of the ten bin pairs")
        ax.axhline(file == "variance", color="0.5", lw=0.8)
        if tag != "n":
            ax.set_xscale("log")
        ax.set(title=title, xlabel={"theta": "θ [arcmin]", "ell": "ℓ"}.get(tag, "n"))
    axes[0, 0].set_ylabel(label)
    axes[1, 0].set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{label}, {N} mocks; thin lines are bin pairs 11 (dark) to 44")
    fig.savefig(pack / f"{file}.png", dpi=150)
