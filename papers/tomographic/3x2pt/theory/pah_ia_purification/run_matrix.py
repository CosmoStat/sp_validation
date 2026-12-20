"""Truth x model matrix: sigma(S8), S8 / Omega_m bias, chi2 for UNIONS v2 x LSx 3x2pt and shear alone."""
import json
import time

import numpy as np

from pahia_engine import Basis, Config, Forecast, Survey, load_inputs
from scenarios import (PAH_IDEAL, PAH_REALISTIC, TRUTHS, lenses_default, lenses_split, model_colour,
                       model_pah, model_pooled_cheb1, model_pooled_nla, model_pooled_nlaz,
                       model_pooled_perbin, part_colour, part_pah, part_pooled, truth_amp)

BGS_RED_PRIOR = (3.2, 0.4)    # (1 - 0.20) x 4.0: BGS-calibrated optical-red amplitude (dusty fraction folded in)
BGS_ELLIP_PRIOR = (4.0, 0.4)  # PAH-purified ellipticals, transferable

SETUPS = [
    # key, group, partition builder, model builder, lens builder
    ("pooled_nla", "single", part_pooled, model_pooled_nla, lenses_default),
    ("pooled_nlaz", "single", part_pooled, model_pooled_nlaz, lenses_default),
    ("pooled_cheb1", "single", part_pooled, model_pooled_cheb1, lenses_default),
    ("pooled_perbin", "single", part_pooled, model_pooled_perbin, lenses_default),
    ("colour", "2-pop", part_colour, lambda: model_colour("cheb"), lenses_default),
    ("colour_redprior", "2-pop", part_colour, lambda: model_colour("cheb", red_prior=BGS_RED_PRIOR), lenses_default),
    ("colour_5kpc", "2-pop", lambda: part_colour(True), lambda: model_colour(size_split=True), lenses_default),
    ("colour_5kpc_redprior", "2-pop", lambda: part_colour(True),
     lambda: model_colour(size_split=True, red_prior=BGS_RED_PRIOR), lenses_default),
    ("pahR", "3-pop realistic", lambda: part_pah(PAH_REALISTIC), lambda: model_pah(PAH_REALISTIC), lenses_default),
    ("pahR_Eprior", "3-pop realistic", lambda: part_pah(PAH_REALISTIC),
     lambda: model_pah(PAH_REALISTIC, E_prior=BGS_ELLIP_PRIOR), lenses_default),
    ("pahR_5kpc_Eprior", "3-pop realistic", lambda: part_pah(PAH_REALISTIC, size_split=True),
     lambda: model_pah(PAH_REALISTIC, size_split=True, E_prior=BGS_ELLIP_PRIOR), lenses_default),
    ("pahI", "3-pop ideal", lambda: part_pah(PAH_IDEAL), lambda: model_pah(PAH_IDEAL), lenses_default),
    ("pahI_Eprior", "3-pop ideal", lambda: part_pah(PAH_IDEAL),
     lambda: model_pah(PAH_IDEAL, E_prior=BGS_ELLIP_PRIOR), lenses_default),
    ("pahI_5kpc", "3-pop ideal", lambda: part_pah(PAH_IDEAL, size_split=True),
     lambda: model_pah(PAH_IDEAL, size_split=True), lenses_default),
    ("pahI_5kpc_Eprior", "3-pop ideal", lambda: part_pah(PAH_IDEAL, size_split=True),
     lambda: model_pah(PAH_IDEAL, size_split=True, E_prior=BGS_ELLIP_PRIOR), lenses_default),
    ("pahI_5kpc_Eprior_lenssplit", "3-pop ideal", lambda: part_pah(PAH_IDEAL, size_split=True),
     lambda: model_pah(PAH_IDEAL, size_split=True, E_prior=BGS_ELLIP_PRIOR), lenses_split),
]


def main():
    inp = load_inputs()
    B = Basis(inp)
    res = {"truths": {k: v["label"] for k, v in TRUTHS.items()}, "rows": []}
    for fam, fname in [(("gg", "gl", "ll"), "3x2pt"), (("ll",), "shear")]:
        for key, group, part, mdl, lens in SETUPS:
            if fname == "shear" and key.endswith("lenssplit"):
                continue
            cfg = Config(key, part(), lens(), families=fam)
            sv = Survey(inp, B, cfg)
            fc = Forecast(inp, B, sv)
            model = mdl()
            for tk, T in TRUTHS.items():
                t0 = time.time()
                r = fc.run(model, sv.ia_coeffs(truth_amp(T)))
                names = r["names"]
                iS, iO = names.index("S8"), names.index("Omega_m")
                ia_names = [p[0] for p in model.params]
                row = dict(probe=fname, setup=key, group=group, model=model.name, truth=tk,
                           n_samples=len(cfg.sources), n_data=sv.n,
                           sigma_S8=r["sigma_S8"], sigma_Om=r["sigma"]["Omega_m"],
                           bias_S8=r["bias_S8_sigma"], bias_Om=r["bias_Om_sigma"], chi2=r["chi2"],
                           theta_ia=r["theta_ia"], sigma_ia={n: r["sigma"][n] for n in ia_names},
                           cov_S8_Om=r["Finv"][np.ix_([iS, iO], [iS, iO])].tolist(),
                           corr_S8_ia={n: float(r["Finv"][iS, names.index(n)] /
                                                np.sqrt(r["Finv"][iS, iS] * r["Finv"][names.index(n), names.index(n)]))
                                       for n in ia_names},
                           shift_S8=r["shift"]["S8"], shift_Om=r["shift"]["Omega_m"])
                res["rows"].append(row)
                print(f"{fname:6s} {key:28s} {tk:20s} sS8={row['sigma_S8']:.5f} "
                      f"bias={row['bias_S8']:+.2f}s chi2={row['chi2']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    json.dump(res, open("results/matrix.json", "w"), indent=1)


if __name__ == "__main__":
    main()
