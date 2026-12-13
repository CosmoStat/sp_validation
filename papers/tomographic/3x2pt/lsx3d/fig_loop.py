"""Figure: one-loop vs linear template under the baccoemu truths, A_f free (loopshift_*.json)."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "local"
C = {"loop": "#257de0", "linear": "#f47230"}
fig, ax = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
for r, cfg in enumerate(("bins5", "shells20")):
    nl = json.load(open(f"{d}/loopshift_{cfg}.json"))[cfg]["nl"]
    ks = sorted(nl, key=float)
    k = np.array([float(x) for x in ks])
    for t in ("loop", "linear"):
        for tr, ls in (("fid", "-"), ("strong", "--")):

            def g(key):
                return np.array([nl[x][tr]["Af_free"][t].get(key, np.nan) for x in ks])

            lab = f"{t}, {tr} truth"
            ax[r, 0].plot(
                k, g("shift_Omega_m"), ls, color=C[t], lw=2, marker="o", ms=4, label=lab
            )
            ax[r, 1].plot(
                k, g("shift_A_f"), ls, color=C[t], lw=2, marker="o", ms=4, label=lab
            )
            if tr == "fid":
                ax[r, 2].plot(
                    k, g("Omega_m"), "-", color=C[t], lw=2, marker="o", ms=4, label=t
                )
                ax[r, 3].plot(
                    k, g("A_f"), "-", color=C[t], lw=2, marker="o", ms=4, label=t
                )
    for c in (0, 1):
        ax[r, c].axhspan(-0.3, 0.3, color="0.9", zorder=0)
        ax[r, c].axhline(0, color="0.6", lw=0.8)
    ax[r, 0].set_ylabel(f"{cfg}\nshift / sigma")
    ax[r, 2].set_ylim(0, None)
    ax[r, 3].set_ylim(0, None)
for c, t in enumerate(("Omega_m shift", "A_f shift", "sigma(Omega_m)", "sigma(A_f)")):
    ax[0, c].set_title(t)
    ax[1, c].set_xlabel("GG k_max [h/Mpc] (GL at 0.75 k_max)")
ax[0, 0].legend(fontsize=8, frameon=False)
ax[0, 2].legend(fontsize=8, frameon=False)
for a in ax.flat:
    a.grid(alpha=0.25)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "LSx in the UNIONS 3x2pt: one-loop REPT template vs linear, against baccoemu (N-body) redshift-space truths; A_f free",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "local/fig_loop.png", dpi=130)
