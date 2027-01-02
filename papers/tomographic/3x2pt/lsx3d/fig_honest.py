"""Posterior-mean shifts and widths of the sampled 3x2pt across prior configurations (honest-configuration test)."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

D = os.path.join(os.path.dirname(__file__), "local", "post")
TRUTHS = ["self", "fid", "strong"]
COL = {"self": "#257de0", "fid": "#f47230", "strong": "#00b894"}
MRK = {"self": "o", "fid": "s", "strong": "D"}


def post(tag):
    """{truth: post block} for every truth sampled in post/<tag>.json"""
    p = os.path.join(D, tag + ".json")
    if not os.path.exists(p):
        return {}
    out = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if (
                    isinstance(v, dict)
                    and isinstance(v.get("post"), dict)
                    and "S8" in v["post"]
                ):
                    out[k] = v["post"]
                else:
                    walk(v)

    walk(json.load(open(p)))
    return out


CONFIGS = [  # label, [tags whose truths are pooled]
    ("shells  old priors (5 / 25 / 1)", ["p2_fid", "p2_strong"], ""),
    ("shells  old priors, physical basis", ["p4_self_phys", "p4_fid_phys"], ""),
    ("shells  lit", ["p5_self_lit", "p5_fid_lit"], ""),
    ("shells  lit + h", ["p5_self_lit_h"], ""),
    ("shells  lit + b1σ8", ["p6_self_litb"], ""),
    ("shells  hod", ["p5_self_hod", "p5_fid_hod"], ""),
    ("shells  hod + h", ["p5_self_hod_h"], ""),
    ("shells  hod + b1σ8", ["p6_self_hodb"], ""),
    (
        "shells  hod + h + b1σ8",
        ["p6_self_hodhb", "p6_fid_hodhb", "p6_strong_hodhb"],
        "",
    ),
    ("5 bins  one-loop, lit", ["p5b5_self_lit"], ""),
    ("5 bins  one-loop, hod + h + b1σ8", ["p6b5_hodhb"], ""),
    ("5 bins  linear k 0.2", ["p5l5_k0.2"], ""),
    ("5 bins  linear k 0.2, h + b1σ8", ["p6l5_k0.2_hb"], ""),
    ("5 bins  linear, safe cuts", ["p5l5_kcut"], ""),
]

PARS = [("S8", "S$_8$"), ("Omega_m", r"$\Omega_m$"), ("A_f", "$A_f$")]

fig, axs = plt.subplots(
    1, 4, figsize=(13, 6.2), sharey=True, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15])
)
y = np.arange(len(CONFIGS))[::-1]
for (lab, tags, _), yy in zip(CONFIGS, y):
    got = {}
    for t in tags:
        got.update(post(t))
    for j, tr in enumerate(TRUTHS):
        if tr not in got:
            continue
        dy = (j - 1) * 0.22
        for a, (k, _) in enumerate(PARS):
            axs[a].plot(
                got[tr][k]["mean_shift"],
                yy + dy,
                MRK[tr],
                color=COL[tr],
                ms=6,
                mec="white",
                mew=1,
            )
    # widths: self if present, else fid
    ref = got.get("self") or got.get("fid")
    if ref:
        axs[3].text(
            0.02,
            yy,
            f"{ref['S8']['std']:.4f}   {ref['Omega_m']['std']:.4f}   {ref['A_f']['std']:.3f}",
            va="center",
            fontsize=8.5,
            family="monospace",
            color="#333",
        )
for a, (k, name) in enumerate(PARS):
    ax = axs[a]
    ax.axvspan(-0.3, 0.3, color="#e8e8e8", zorder=0)
    ax.axvline(0, color="#999", lw=0.8, zorder=0)
    ax.set_xlabel(f"{name}: (posterior mean - truth) / σ")
    ax.set_xlim(-2, 2.7)
    ax.grid(axis="x", color="#eee", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_yticks(y)
axs[0].set_yticklabels([c[0] for c in CONFIGS], fontsize=8.5)
[axs[a].axhline(y[8] - 0.5, color="#bbb", lw=0.8) for a in range(3)]
axs[3].set_xlim(0, 1)
axs[3].set_xticks([])
axs[3].set_title("posterior σ  (S8, Ωm, A_f)\nself, or fid where no self", fontsize=9)
for s in ("top", "right", "bottom"):
    axs[3].spines[s].set_visible(False)
for tr in TRUTHS:
    axs[0].plot(
        [],
        [],
        MRK[tr],
        color=COL[tr],
        label={
            "self": "self (no misfit)",
            "fid": "baccoemu fid",
            "strong": "baccoemu strong",
        }[tr],
    )
fig.legend(
    loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, fontsize=9
)
fig.suptitle(
    "Sampled 3x2pt, noiseless: shifts of the posterior mean under each prior configuration (grey: ±0.3σ)",
    y=0.995,
    fontsize=10.5,
)
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(os.path.join(os.path.dirname(__file__), "local", "fig_honest.png"), dpi=150)
