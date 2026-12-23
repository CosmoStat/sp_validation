#!/usr/bin/env python
"""Sampled posteriors of S8, Omega_m, A_f (importance-weighted NUTS, sample3d.py) against the truth and the
Laplace approximation at the MAP, one row per run.

  python fig_post.py OUT.png TAG:truth[:label] ...      (reads post/<TAG>.json and post/<TAG>_<truth>.npz)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).parent / "local" / "post"
KEYS = [("S8", "$S_8$"), ("Omega_m", r"$\Omega_m$"), ("A_f", "$A_f$")]


def main(out, runs):
    fig, axes = plt.subplots(
        len(runs), 3, figsize=(10, 1.9 * len(runs) + 0.6), squeeze=False
    )
    for row, spec in zip(axes, runs):
        tag, lab, *name = spec.split(":")
        r = json.loads((D / f"{tag}.json").read_text())["shells20"]["post"]
        o = r[lab]
        c = np.load(D / f"{tag}_{lab}.npz")
        X, D3 = c["X"], c["D3"]
        names = list(c["names"])
        vals = dict(
            S8=D3[..., 1].ravel(),
            Omega_m=D3[..., 2].ravel(),
            A_f=X[..., names.index("A_f")].ravel(),
        )
        for ax, (k, tex) in zip(row, KEYS):
            p, t, lap, m = (
                o["post"][k],
                r["truth"][k],
                o["laplace_sigma"][k],
                o["map"][k],
            )
            ax.hist(
                vals[k],
                bins=50,
                density=True,
                color="#9db4d0",
                alpha=0.8,
                label="NUTS (Taylor)",
            )
            xs = np.linspace(*ax.get_xlim(), 300)
            ax.plot(
                xs,
                np.exp(-0.5 * ((xs - m) / lap) ** 2) / (lap * np.sqrt(2 * np.pi)),
                color="#555",
                lw=1.2,
                label="Laplace at MAP",
            )
            ax.axvline(t, color="k", lw=1.5, label="truth")
            ax.axvline(
                p["mean"],
                color="#c0392b",
                lw=1.5,
                ls="--",
                label="posterior mean (exact)",
            )
            ax.set_title(
                f"{tex}: mean {p['mean_shift']:+.2f}$\\sigma$, MAP {o['map_shift'][k]:+.2f}$\\sigma$",
                fontsize=9,
            )
            ax.set_yticks([])
        row[0].set_ylabel(name[0] if name else f"{tag}\n{lab}", fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=140)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
