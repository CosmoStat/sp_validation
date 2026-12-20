import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import scenarios as S
from scenarios import TRUTHS, pop_amp_true, s_small_of_z
from pahia_engine import nla_z, ZF
INK, Q, ACC = "#1d2733", "#6b675f", "#8b4a2a"
C = {"E": "#8b4a2a", "D": "#c9a227", "Bs": "#7fa3c4", "Bl": "#2c5d8a"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
M = json.load(open("results/matrix.json")); SC = json.load(open("results/scans.json"))
rows = M["rows"]
def get(probe, setup, truth): return next(r for r in rows if r["probe"] == probe and r["setup"] == setup and r["truth"] == truth)
T0 = TRUTHS["T0_fiducial"]

# ---- Fig 1: populations
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
x = np.arange(4); d = 0.25; bot = np.zeros(4)
parts = {"E": S.F_RED*(1-d), "D": S.F_RED*d, "Bs": (1-S.F_RED)*S.S_SMALL, "Bl": (1-S.F_RED)*(1-S.S_SMALL)}
lab = {"E": "red ellipticals (PAH-weak)", "D": "dusty red discs (PAH-strong)", "Bs": "blue, $R_e<4.6$ kpc", "Bl": "blue, $R_e>4.6$ kpc"}
for p, v in parts.items():
    ax[0].bar(x, v, bottom=bot, color=C[p], width=0.62, label=lab[p]); bot += v
ax[0].set_xticks(x, [f"S{j+1}\n$\\bar z$={z:.2f}" for j, z in enumerate(S.Z_MEAN_SRC)])
ax[0].set_ylabel("share of shear weight"); ax[0].set_ylim(0, 1)
ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax[0].set_title("Who the UNIONS sources are", loc="left", fontsize=10)
z = np.linspace(0.15, 1.2, 200)
for p in ["E", "D", "Bs", "Bl"]:
    ax[1].plot(z, pop_amp_true(p, z, T0) * (1 if p != "E" else 0.25), color=C[p], lw=1.6, ls="--" if p == "E" else "-",
               label=lab[p] + (" ($\\times$¼)" if p == "E" else ""))
# pooled truth as each bin would see it (bin-weighted mixture, continuous blue size mix)
fr = np.interp(z, S.Z_MEAN_SRC, S.F_RED); ss = s_small_of_z(z)
pooled = fr*(1-d)*T0["A_E"] + fr*d*T0["A_D"] + (1-fr)*(ss*T0["A_s"] + (1-ss)*T0["A_l"])
ax[1].plot(z, pooled, color=INK, lw=2.6, label="population mix (truth)")
th = get("3x2pt", "pooled_nlaz", "T0_fiducial")["theta_ia"]
ax[1].plot(z, nla_z(th["A"], th["eta"], z), color=Q, lw=1.4, ls=":", label="best single NLA-$z$ fit")
ax[1].axhline(0, color=Q, lw=0.6); ax[1].set_xlabel("z"); ax[1].set_ylabel("$A_1$")
ax[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2); ax[1].set_ylim(-1.2, 1.2)
ax[1].set_title("Intrinsic-alignment amplitude by population", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig1_populations.png"); plt.close(fig)

# ---- Fig 2: degeneracy
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for setup, col, nm in [("pooled_nlaz", Q, "single NLA-$z$ (baseline)"), ("colour_5kpc", "#2c5d8a", "colour + 5 kpc split"),
                       ("pahI_5kpc", ACC, "PAH (all sources) + 5 kpc")]:
    r = get("3x2pt", setup, "T0_fiducial"); cv = np.array(r["cov_S8_Om"])
    w, v = np.linalg.eigh(cv); ang = np.degrees(np.arctan2(v[0, 1], v[1, 1]))  # cov order (S8, Om); x-axis is Om
    cx, cy = r["shift_Om"], r["shift_S8"]
    ax[0].add_patch(Ellipse((cx, cy), 2*1.515*np.sqrt(w[1]), 2*1.515*np.sqrt(w[0]), angle=ang, fill=False, ec=col, lw=1.8, label=nm))
    ax[0].plot(cx, cy, "o", color=col, ms=4)
ax[0].plot(0, 0, "*", color=INK, ms=11, label="truth")
ax[0].set_xlim(-0.06, 0.06); ax[0].set_ylim(-0.03, 0.03)
ax[0].set_xlabel("$\\Delta\\Omega_m$"); ax[0].set_ylabel("$\\Delta S_8$"); ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax[0].set_title("3×2pt, 68% contours, fiducial truth", loc="left", fontsize=10)
cs = SC["coverage_scan"]; base = get("3x2pt", "pooled_nlaz", "T0_fiducial")["sigma_S8"]
for k, ls in zip(cs["D_prior"], ["-", "--", "-.", ":"]):
    ax[1].plot(np.array(cs["cover"])*100, [g[0]*1e3 for g in cs["grid"][str(k)]], color=ACC, ls=ls, lw=1.6, label=f"dusty-disc prior $\\sigma(A_D)$ = {k}")
ax[1].axhline(base*1e3, color=Q, lw=1); ax[1].text(2, base*1e3+0.004, "single NLA-$z$ (biased +0.26σ)", color=Q, fontsize=8)
ax[1].axvspan(0, 12, color=Q, alpha=0.08); ax[1].text(1, 11.79, "realistic\nSPHEREx", color=Q, fontsize=7.5)
ax[1].set_xlabel("fraction of red sources with a PAH label (%)"); ax[1].set_ylabel("$\\sigma(S_8)\\times10^3$")
ax[1].set_ylim(11.25, 11.85); ax[1].legend(frameon=False, fontsize=8, loc="upper right")
ax[1].set_title("A zero-IA anchor barely moves σ(S₈)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig2_degeneracy.png"); plt.close(fig)

# ---- Fig 3: sigma & bias comparison
order = [("pooled_nla", "NLA (1p)"), ("pooled_nlaz", "NLA-z (2p) — baseline"), ("pooled_cheb1", "Chebyshev-1 A(z)"),
         ("pooled_perbin", "NLA per bin (4p)"), ("colour", "2-pop colour"), ("colour_5kpc", "2-pop colour + 5 kpc"),
         ("colour_5kpc_redprior", "  + BGS red prior"), ("pahR", "3-pop PAH, realistic"), ("pahR_5kpc_Eprior", "  + 5 kpc + ellip. prior"),
         ("pahI", "3-pop PAH, all sources"), ("pahI_5kpc", "  + 5 kpc"), ("pahI_5kpc_Eprior", "  + 5 kpc + ellip. prior")]
truths = ["T0_fiducial", "T1_dusty_tangential", "T2_dusty_evolving", "T3_strong_red", "T4_red_evolving"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for i, (s, nm) in enumerate(order):
    y = len(order) - i
    col = Q if s.startswith("pooled") else ("#2c5d8a" if s.startswith("colour") else ACC)
    for probe, mk, off in [("3x2pt", "o", 0.12), ("shear", "s", -0.12)]:
        rs = [get(probe, s, t) for t in truths]
        sg = rs[0]["sigma_S8"]*1e3; b = [r["bias_S8"] for r in rs]
        ax[0].plot(sg, y+off, mk, color=col, mfc=col if probe == "3x2pt" else "white", ms=5)
        ax[1].plot([min(b), max(b)], [y+off]*2, color=col, lw=1.6); ax[1].plot(b[0], y+off, mk, color=col, mfc=col if probe == "3x2pt" else "white", ms=5)
ax[0].set_yticks(range(len(order), 0, -1), [n for _, n in order], fontsize=8.5)
ax[0].set_xscale("log"); ax[0].set_xticks([10, 15, 20, 30, 40], ["10", "15", "20", "30", "40"])
ax[0].set_xlabel("$\\sigma(S_8)\\times10^3$  (● 3×2pt, ○ shear alone)")
ax[1].axvline(0, color=Q, lw=0.6); ax[1].axvspan(-0.1, 0.1, color=Q, alpha=0.08)
ax[1].set_xlabel("$\\Delta S_8/\\sigma$ (marker: fiducial truth; bar: range over 5 truths)")
fig.tight_layout(); fig.savefig("figs/fig3_models.png"); plt.close(fig)

# ---- Fig 4: transferability
ds = SC["dusty_fraction_scan"]
fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.9))
for k, col, ls, nm in [("colour_redprior", "#2c5d8a", "-", "colour split + red prior calibrated on BGS"),
                       ("pah_ideal_Eprior", ACC, "-", "PAH split + purified-elliptical prior"),
                       ("colour_free", "#2c5d8a", ":", "colour split, red amplitude free"),
                       ("pah_ideal_free", ACC, ":", "PAH split, amplitudes free")]:
    ax.plot(np.array(ds["d"])*100, [v[1] for v in ds[k]], color=col, ls=ls, lw=1.8, marker="o", ms=3, label=nm)
ax.axvspan(17, 21, color=Q, alpha=0.12); ax.text(17.3, -0.07, "DESI BGS\nmeasured", fontsize=7.5, color=Q)
ax.axhline(0, color=Q, lw=0.6); ax.set_xlabel("true dusty-disc share of the UNIONS red sequence (%)")
ax.set_ylabel("$\\Delta S_8/\\sigma$ (3×2pt)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("figs/fig4_transfer.png"); plt.close(fig)
print("ok")
