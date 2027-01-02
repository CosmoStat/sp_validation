#!/usr/bin/env python3
"""Figures for the November 2026 review, from data/review/*.json. -> data/review/fig/*.png"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "data/review"
FIG = R / "fig"
FIG.mkdir(exist_ok=True)


def J(f):
    return json.loads((R / f).read_text())


# dataviz reference palette (light), fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)

# Cail's chain and Fisher; the correlation of S8 with Omega_m follows from the published figure of merit and sigma8 width
CHAIN = {"shear": (0.0275, 0.0986), "3x2pt": (0.0219, 0.0387)}
FISHER = {"3x2pt": (0.0196, 0.034)}
SHORT = {
    "fix": "scaled matrix inverse",
    "sources": "UNIONS v2 sources",
    "lenses": "LSx v0.92 lenses (slide 22)",
    "nuisance": "nuisance priors",
    "no nonlinear": "no nonlinear bias",
    "floated": "float h, n_s, Ω_b",
    "scale cuts": "scale cuts",
    "fiducial": "fiducial cosmology, HMcode",
    "baryons": "baryons: T_AGN free",
    "covariance": "no cNG",
    "SSC": "SSC for counts",
    "June": "June 2026 code",
}


def short(s):
    return next((v for k, v in SHORT.items() if s.startswith(k)), s)


def ladder():
    fig, axs = plt.subplots(
        2, 2, figsize=(12.5, 9.2), gridspec_kw=dict(hspace=0.42, wspace=0.08)
    )
    for row, probe in enumerate(("shear", "3x2pt")):
        st = J(f"ladder_{probe}.json")
        for ax, key, lab, i in (
            (axs[row, 0], "S8", r"$\sigma(S_8)$", 0),
            (axs[row, 1], "Omega_m", r"$\sigma(\Omega_m)$", 1),
        ):
            v = [o[key] for o in st]
            y = np.arange(len(v))[::-1]
            ax.barh(
                y,
                v,
                height=0.62,
                color=[BLUE if j else "#9c9c9c" for j in range(len(v))],
            )
            for yy, x in zip(y, v):
                ax.text(
                    x + max(v) * 0.012,
                    yy,
                    f"{x:.4f}",
                    va="center",
                    fontsize=9,
                    color=INK2,
                    bbox=dict(fc="white", ec="none", pad=0.6),
                )
            c = CHAIN[probe][i]
            ax.axvline(c, color=ORANGE, lw=2)
            ax.text(
                c,
                len(v) - 0.35,
                " Cail chain",
                color=INK2,
                fontsize=9,
                ha="left",
                va="bottom",
            )
            if probe in FISHER:
                f = FISHER[probe][i]
                ax.axvline(f, color=VIOLET, lw=2, ls="--")
                ax.text(
                    f,
                    len(v) - 0.35,
                    "Cail Fisher ",
                    color=INK2,
                    fontsize=9,
                    ha="right",
                    va="bottom",
                )
            ax.set_yticks(y)
            ax.set_yticklabels([short(o["step"]) for o in st] if i == 0 else [])
            ax.set_xlim(0, max(max(v), c) * 1.22)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(lab)
            ax.set_title(
                f"{'Shear only' if probe == 'shear' else '3×2pt'}: {lab}, one change at a time",
                fontsize=11,
                loc="left",
                color=INK,
                pad=22,
            )
    fig.savefig(FIG / "ladder.png")
    plt.close(fig)


def ell(ax, c2, cen, color, ls="-", nsig=(1.515, 2.486), lw=2, label=None, fill=False):
    w, V = np.linalg.eigh(np.array(c2))
    t = np.linspace(0, 2 * np.pi, 240)
    for k, n in enumerate(nsig):
        p = V @ (np.sqrt(w)[:, None] * n * np.array([np.cos(t), np.sin(t)]))
        # cov2 order is (S8, Om); x-axis is Omega_m
        ax.plot(
            cen[1] + p[1],
            cen[0] + p[0],
            color=color,
            ls=ls,
            lw=lw if k == 0 else lw * 0.6,
            label=label if k == 0 else None,
        )
        if fill and k == 0:
            ax.fill(cen[1] + p[1], cen[0] + p[0], color=color, alpha=0.12, lw=0)


def contours():
    lad, lsx, des = (
        J("ladder_3x2pt.json"),
        {o["name"]: o for o in J("lsx_unions.json")},
        J("des_lenses.json"),
    )
    fid = (0.8387, 0.319)  # shown around one point: widths only, no data
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw=dict(wspace=0.22))
    ax = axs[0]
    ell(ax, lad[0]["cov2"], fid, "#9c9c9c", label="June 2026 code, as was")
    ell(
        ax,
        next(o["cov2"] for o in lad if o["step"].startswith("fix")),
        fid,
        BLUE,
        "--",
        label="June, inverse fixed",
    )
    rho = -0.33
    a = (0.0219, 0.0387)
    ell(
        ax,
        [[a[0] ** 2, rho * a[0] * a[1]], [rho * a[0] * a[1], a[1] ** 2]],
        fid,
        ORANGE,
        label="Cail, chain (widths published)",
    )
    ell(ax, lad[-1]["cov2"], fid, VIOLET, label="this code, Cail's inputs")
    o = lsx.get("LSx v0.92 own n(z), counts, bias: 5 bins")
    if o:
        ell(
            ax,
            o["cov2"],
            fid,
            GREEN,
            label="UNIONS + LSx v0.92 (own inputs)",
            fill=True,
        )
    ax.set_title("UNIONS", loc="left")
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    ax = axs[1]
    pick = [
        ("DES sources + DES lenses (5 fid.)", ORANGE, "-"),
        ("DES + LSx v0.92, 5 bins", GREEN, "-"),
        ("DES + LSx 5 bins + DES lenses z>0.55", BLUE, "-"),
        ("DES + LSx 10 shells + DES lenses z>0.55", VIOLET, "--"),
        ("DES + DES lenses z<0.55 (bins 1,2)", "#9c9c9c", "--"),
    ]
    for n, c, ls in pick:
        ell(
            ax,
            next(o["cov2"] for o in des if o["name"] == n and o["cuts"] == "kcut"),
            fid,
            c,
            ls,
            label=n,
        )
    sh = next(o for o in des if o["name"] == "DES shear only" and o["cuts"] == "kcut")
    ell(ax, sh["cov2"], fid, MAGENTA, ":", label="DES shear only")
    ax.set_title("DES Y6 sources", loc="left")
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    for ax in axs:
        ax.set_xlabel(r"$\Omega_m$")
        ax.set_ylabel(r"$S_8$")
    fig.savefig(FIG / "contours.png")
    plt.close(fig)


def variants():
    v = J("variants.json")
    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = np.arange(len(v))[::-1]
    ax.axvline(1, color=INK2, lw=1)
    ax.axvspan(0.9, 1.1, color="#efefef", lw=0)
    ax.plot(
        [o["S8"] / o["cail"][0] for o in v],
        y,
        "o",
        ms=8,
        color=BLUE,
        mec="white",
        mew=1.2,
        label=r"$\sigma(S_8)$",
    )
    ax.plot(
        [o["Omega_m"] / o["cail"][1] for o in v],
        y,
        "s",
        ms=8,
        color=ORANGE,
        mec="white",
        mew=1.2,
        label=r"$\sigma(\Omega_m)$",
    )
    ax.set_yticks(y)
    ax.set_yticklabels([o["name"].replace("_", " ") for o in v])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("this code (Fisher) / Cail's chain")
    ax.set_xlim(0.55, 1.3)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "variants.png")
    plt.close(fig)


def deslens():
    d = J("des_lenses.json")
    fig, axs = plt.subplots(
        1, 2, figsize=(12.5, 5), sharey=True, gridspec_kw=dict(wspace=0.08)
    )
    rows = [o for o in d if o["cuts"] == "kcut"]
    y = np.arange(len(rows))[::-1]
    R2 = {o["name"]: o for o in d if o["cuts"] == "desR"}
    for ax, k, lab in (
        (axs[0], "S8", r"$\sigma(S_8)$"),
        (axs[1], "Omega_m", r"$\sigma(\Omega_m)$"),
    ):
        ax.barh(
            y, [o[k] for o in rows], height=0.6, color=BLUE, label="k cuts (0.2, 0.15)"
        )
        ax.plot(
            [R2[o["name"]][k] for o in rows if o["name"] in R2],
            [yy for yy, o in zip(y, rows) if o["name"] in R2],
            "o",
            ms=8,
            color=ORANGE,
            mec="white",
            mew=1.2,
            label="DES R_min cuts",
        )
        ax.set_yticks(y)
        ax.set_yticklabels([o["name"] for o in rows])
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axs[0].legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
    )
    fig.savefig(FIG / "des_lenses.png")
    plt.close(fig)


def combine():
    d = J("combine.json")
    fid = (0.8387, 0.319)
    pick = [
        ("UNIONS + LSx", "#9c9c9c", "-"),
        ("DES + its own lenses", ORANGE, "-"),
        ("DES + LSx + DES z>0.55", AQUA, "-"),
        ("UNIONS+LSx + DES+LSx", GREEN, "-"),
        ("UNIONS+LSx + DES+LSx+DES z>0.55", VIOLET, "-"),
    ]
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12.5, 5.6),
        sharex=True,
        sharey=True,
        gridspec_kw=dict(wspace=0.1),
    )
    for ax, m, t in (
        (axs[0], False, "Our cuts"),
        (axs[1], True, "DES cuts set to DES's published S/N"),
    ):
        for n, c, ls in pick:
            o = next(x for x in d if x["name"] == n and x["matched"] == m)
            ell(
                ax,
                o["cov2"],
                fid,
                c,
                ls,
                label=f"{n}: {o['S8']:.4f} / {o['Omega_m']:.4f}",
            )
        ax.set_title(t, loc="left")
        ax.set_xlabel(r"$\Omega_m$")
        ax.legend(
            frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13)
        )
    axs[0].set_ylabel(r"$S_8$")
    fig.savefig(FIG / "combine.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    todo = sys.argv[1:] or ["ladder", "contours", "variants", "deslens"]
    for t in todo:
        globals()[t]()
        print("wrote", t)
