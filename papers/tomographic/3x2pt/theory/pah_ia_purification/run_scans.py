"""Where could PAH matter?  (i) sigma(S8) vs PAH coverage and dusty-anchor prior width,
(ii) S8 bias vs the true dusty fraction for a BGS-calibrated optical-red prior vs a purified-elliptical prior,
(iii) a red-rich source sample (red fraction x3) as an upper bound on purification leverage."""
import json
import numpy as np
from pahia_engine import Basis, Config, Forecast, Survey, load_inputs
import scenarios as S
from scenarios import TRUTHS, truth_amp, part_pah, model_pah, part_colour, model_colour, lenses_default

inp = load_inputs(); B = Basis(inp)
T0 = TRUTHS["T0_fiducial"]
out = {}

def go(part, model, T):
    sv = Survey(inp, B, Config("x", part, lenses_default())); fc = Forecast(inp, B, sv)
    r = fc.run(model, sv.ia_coeffs(truth_amp(T)))
    return r["sigma_S8"], r["bias_S8_sigma"]

base = go(part_colour(True), model_colour(size_split=True), T0)
out["colour_5kpc_T0"] = base
# (i) coverage x anchor prior
covs = [0.0, 0.25, 0.5, 0.75, 1.0]; dps = [0.05, 0.2, 0.8, 3.0]
grid = {}
for dp in dps:
    row = []
    for c in covs:
        pah = dict(cover=[c] * 4, recov=0.857, fpr=0.05)
        if c == 0.0:
            row.append(base); continue
        row.append(go(part_pah(pah, size_split=True), model_pah(pah, size_split=True, D_prior=(0.0, dp)), T0))
    grid[str(dp)] = row
    print("D prior", dp, [f"{x[0]:.5f}" for x in row], flush=True)
out["coverage_scan"] = dict(cover=covs, D_prior=dps, grid=grid)
# (ii) transferability of red priors vs true dusty fraction
ds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
tr = {"colour_redprior": [], "pah_ideal_Eprior": [], "colour_free": [], "pah_ideal_free": []}
for d in ds:
    T = dict(T0); T["d"] = [d] * 4
    tr["colour_redprior"].append(go(part_colour(True), model_colour(size_split=True, red_prior=(3.2, 0.4)), T))
    tr["pah_ideal_Eprior"].append(go(part_pah(S.PAH_IDEAL, d_fid=d, size_split=True),
                                     model_pah(S.PAH_IDEAL, size_split=True, E_prior=(4.0, 0.4)), T))
    tr["colour_free"].append(go(part_colour(True), model_colour(size_split=True), T))
    tr["pah_ideal_free"].append(go(part_pah(S.PAH_IDEAL, d_fid=d, size_split=True), model_pah(S.PAH_IDEAL, size_split=True), T))
    print("d", d, {k: f"{v[-1][1]:+.3f}" for k, v in tr.items()}, flush=True)
out["dusty_fraction_scan"] = dict(d=ds, **tr)
# (iii) red-rich upper bound: red fraction x3
saved = S.F_RED.copy()
S.F_RED[:] = np.minimum(saved * 3, 0.6)
rr = {}
for k, (p, m) in {"pooled_nlaz": (S.part_pooled(), S.model_pooled_nlaz()),
                  "colour_5kpc": (part_colour(True), model_colour(size_split=True)),
                  "pahI_5kpc": (part_pah(S.PAH_IDEAL, size_split=True), model_pah(S.PAH_IDEAL, size_split=True)),
                  "pahI_5kpc_Dtight": (part_pah(S.PAH_IDEAL, size_split=True),
                                       model_pah(S.PAH_IDEAL, size_split=True, D_prior=(0.0, 0.05)))}.items():
    rr[k] = {tk: go(p, m, TRUTHS[tk]) for tk in ["T0_fiducial", "T1_dusty_tangential", "T2_dusty_evolving"]}
    print("red-rich", k, rr[k], flush=True)
S.F_RED[:] = saved
out["red_rich_x3"] = dict(f_red=list(np.minimum(saved * 3, 0.6)), rows=rr)
json.dump(out, open("results/scans.json", "w"), indent=1)
