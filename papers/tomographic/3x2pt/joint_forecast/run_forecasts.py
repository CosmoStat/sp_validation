"""Run the UNIONS + DES Y6 + DECADE + LSx + MagLim-type joint 3x2pt Fisher forecasts.

Produces:
  results/lcdm_forecasts.json       survey combinations (``combos``), lens-sample comparison
                                    (``lens_samples``), the same without cosmic shear (``lens_samples_2x2``),
                                    the bias from wrongly assuming X = 1 (``x_deficit``), systematics
                                    ablation and sensitivities
  results/survey_assumptions.json   provenance-tagged survey and overlap table
  results/region_fishers.npz        Jacobians, covariances and priors for camb_w0wa_derivs.py

Lens options, per shear survey:
  lsx       LSx L1-L5 (0.05 < z < 0.55)
  ml        MagLim-type bins alone (DES: without bin 2, its fiducial choice)
  ml6       all six MagLim-type bins alone
  lsx_mlhi  LSx L1-L5 + MagLim-type M3-M6 (z > 0.55): no sky-and-redshift overlap worth counting
  lsx_ml6   LSx L1-L5 + all six MagLim-type bins, shared galaxies and cross-covariance included
Each is evaluated with the lensing amplitude X fixed, free per MagLim-type bin, and free per lens bin.
The UNIONS sample is ``parent=UNIONS_LENS_SAMPLE``, measured on every UNIONS detection with stars removed and i on DES's scale.
Other values of ``parent`` are the other samples of results/unions_lens_samples.json ("shape_const" is this forecast's first
UNIONS sample, from the shape catalogue); ``parent="des"`` gives UNIONS the DES Y6 densities, as a reference.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from fisher_engine import (
    COSMO_PRIOR_SIGMA,
    FIDUCIAL_COSMO,
    RegionSpec,
    combine_regions,
    compute_region_fisher,
    make_bandpowers,
)
from surveys import UNIONS_LENS_SAMPLE, join_lenses, load_all_surveys, load_unions_lens, select_bins, shared_density

OUT_DIR = Path(__file__).resolve().parent / "results"
MHI = ("M3", "M4", "M5", "M6")
M6 = ("M1", "M2", "M3", "M4", "M5", "M6")
NOB2 = ("M1", "M3", "M4", "M5", "M6")
X_MODES = {"X=1": (), "X free on MagLim": ("M",), "X free on all lenses": ("L", "M")}

S = load_all_surveys()
OV = S["overlaps"]
BP = make_bandpowers()
AREA = {
    "u_in": OV["unions_x_lsx"]["area_deg2"],
    "u_out": OV["unions_only_no_lsx"]["area_deg2"],
    "des": OV["des_y6_x_lsx"]["area_deg2"],
    "dn": OV["decade_ngc_full"]["area_deg2"],
    "ds": OV["decade_sgc_full"]["area_deg2"],
    "dn_ind": OV["decade_ngc_indep"]["area_deg2"],
    "ds_ind": OV["decade_sgc_indep"]["area_deg2"],
}
#        sources, LSx, MagLim-type, overlap table, source prefix, lens prefix
PIECE = {
    "u": ("unions", "lsx", "unions_maglim", "unions", "u", "u_lens"),
    "des": ("des_sources", "lsx_south", "des_maglim", "des", "des", "des_lens"),
    "dn": ("decade_ngc", "lsx_south", "decade_maglim", "des", "dec_n", "dec_lens"),
    "ds": ("decade_sgc", "lsx_south", "decade_maglim", "des", "dec_s", "dec_lens"),
}


def lenses(piece: str, opt: str, *, share: bool = True, old_s: bool = False, parent: str = UNIONS_LENS_SAMPLE):
    lsx, ml = S[PIECE[piece][1]], S[PIECE[piece][2]]
    overlap = PIECE[piece][3]
    if piece == "u" and parent == "des":
        ml, overlap = replace(ml, n_gal=S["des_maglim"].n_gal.copy()), "des"
    elif piece == "u":
        ml = load_unions_lens(S["des_maglim"], parent)
    sh = (shared_density("unions", parent) if overlap == "unions" else shared_density("des")) * (1.0 if share else 0.0)
    have = lambda want: tuple(m for m in want if m in ml.labels)
    out = {
        "shear": lambda: None,
        "lsx": lambda: lsx,
        "ml": lambda: select_bins(ml, have(NOB2 if piece == "des" else M6)),
        "ml6": lambda: select_bins(ml, have(M6)),
        "mlhi": lambda: select_bins(ml, have(MHI)),
        "lsx_mlhi": lambda: join_lenses(lsx, select_bins(ml, have(MHI)), sh),
        "lsx_ml6": lambda: join_lenses(lsx, ml, sh),
    }[opt]()
    if old_s and out is not None:  # round one's slope conversion, s = (alpha + 2) / 5
        out = replace(out, s_mag=(2.5 * out.s_mag + 2.0) / 5.0)
    return out


@lru_cache(maxsize=None)
def region(area_key: str, opt: str, ell=(20.0, 2000.0), ia: bool = False, share: bool = True, old_s: bool = False,
           parent: str = UNIONS_LENS_SAMPLE):
    piece = {"u_in": "u", "u_out": "u", "des": "des"}.get(area_key, area_key[:2])
    src, _, _, _, sp, lp = PIECE[piece]
    t = time.time()
    rf = compute_region_fisher(
        RegionSpec(
            name=f"{area_key}__{opt}",
            area_deg2=AREA[area_key],
            sources=S[src],
            lenses=lenses(piece, opt, share=share, old_s=old_s, parent=parent),
            source_prefix=sp,
            lens_prefix=lp,
            ia_prefix=f"{piece[0] if piece in ('dn', 'ds') else piece}_ia" if ia else "",
            shear_ell_range=ell,
        ),
        *BP,
    )
    print(f"    region {area_key:7s} {opt:9s} n_data={rf.n_data:5d} {time.time() - t:5.1f}s", flush=True)
    return rf


OUTER = {"shear": "shear", "lsx": "shear", "ml": "ml", "ml6": "ml6", "lsx_mlhi": "mlhi", "lsx_ml6": "ml6"}


def unions(opt, **k):
    return [region("u_in", opt, **k), region("u_out", OUTER[opt], **k)]


def des(opt, **k):
    return [region("des", opt, **k)]


def decade(opt, indep=False, **k):
    sfx = "_ind" if indep else ""
    return [region(f"dn{sfx}", opt, **k), region(f"ds{sfx}", opt, **k)]


def everything(u, d, c, **k):
    return unions(u, **k) + des(d, **k) + decade(c, indep=True, **k)


def summarize(res, label, regs, notes=""):
    return {
        "label": label,
        "area_deg2": round(float(sum(r.area_deg2 for r in regs)), 1),
        "n_data": res["n_data"],
        "n_params_free": res["n_params_free"],
        "S8_fid": round(res["S8_fid"], 5),
        "Omega_m_fid": round(res["Omega_m_fid"], 5),
        "sigma_S8": round(res["sigma_S8"], 5),
        "sigma_Omega_m": round(res["sigma_Omega_m"], 5),
        "sigma_sigma8": round(res["sigma_sigma8"], 5),
        "rel_S8_pct": round(100.0 * res["sigma_S8"] / res["S8_fid"], 3),
        "rel_Om_pct": round(100.0 * res["sigma_Omega_m"] / res["Omega_m_fid"], 3),
        "corr_S8_Omega_m": round(res["corr_S8_Omega_m"], 4),
        "cov_S8_Omega_m": res["cov_S8_Omega_m"],
        "FoM_S8_Omega_m": round(res["FoM_S8_Omega_m"], 1),
        "notes": notes,
    }


def show(key, c):
    print(
        f"  {key:44s}: s(S8)={c['sigma_S8']:.4f} ({c['rel_S8_pct']:.2f}%), s(Om)={c['sigma_Omega_m']:.4f}, "
        f"FoM={c['FoM_S8_Omega_m']:7.0f}  [A={c['area_deg2']:.0f}]",
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    combos, lens, ablation, sens = {}, {}, {}, {}

    def add(key, label, regs, notes="", **kw):
        combos[key] = summarize(combine_regions(regs, **kw), label, regs, notes)
        show(key, combos[key])

    print("[1/5] Survey combinations", flush=True)
    first = dict(ell=(300.0, 1600.0))
    add("bench_unions_shear_first", "UNIONS v2 shear (300<l<1600)", unions("shear", **first))
    add("bench_unions_lsx_first", "UNIONS v2 + LSx (300<l<1600)", unions("lsx", **first), "Against unions-3x2pt-forecast: 0.0196, 0.034")
    add("unions_shear", "UNIONS v2 shear", unions("shear"))
    add("unions_lsx", "UNIONS v2 + LSx", unions("lsx"), "4099 deg2 3x2pt + 483 deg2 shear")
    add("des_shear", "DES Y6 shear", des("shear"))
    add("des_3x2", "DES Y6 3x2pt (MagLim++)", des("ml"), "bin 2 dropped, as DES does")
    add("des_lsx", "DES Y6 + LSx + MagLim z>0.55", des("lsx_mlhi"), "LSx L1-L5 + MagLim++ 3-6")
    add("decade_ngc_shear", "DECADE NGC shear", [region("dn", "shear")])
    add("decade_shear", "DECADE (NGC+SGC) shear", decade("shear"))
    add("decade_lsx", "DECADE + LSx", decade("lsx"))
    add("unions_des_3x2", "UNIONS shear + DES Y6 3x2pt", unions("shear") + des("ml"))
    add("unions_des_lsx", "UNIONS + DES Y6 + LSx", unions("lsx") + des("lsx_mlhi"))
    add("unions_decade_shear", "UNIONS + DECADE (shear)", unions("shear") + decade("shear", True), "949 deg2 overlap taken from DECADE")
    add("unions_decade_lsx", "UNIONS + DECADE + LSx", unions("lsx") + decade("lsx", True), "949 deg2 overlap taken from DECADE")
    add("des_decade_shear", "DES Y6 + DECADE (shear)", des("shear") + decade("shear"))
    add("des_decade_3x2", "DES Y6 (3x2pt) + DECADE (shear)", des("ml") + decade("shear"))
    add("des_decade_lsx", "DES Y6 + DECADE + LSx", des("lsx_mlhi") + decade("lsx"))
    add("all_shear", "UNIONS + DES + DECADE (shear)", everything("shear", "shear", "shear"))
    full = everything("lsx", "lsx_mlhi", "lsx")
    add("full_3x2", "UNIONS + DES + DECADE + LSx", full, "round one's headline combination")
    add("full_3x2_no_ov_sub", "Full (UNIONS-DECADE overlap not removed)", unions("lsx") + des("lsx_mlhi") + decade("lsx"))

    print("[2/5] What each lens sample is worth", flush=True)
    sets = {
        "unions": ("UNIONS v2", unions, ("shear", "lsx", "ml6", "lsx_mlhi", "lsx_ml6")),
        "des": ("DES Y6", des, ("shear", "lsx", "ml", "ml6", "lsx_mlhi", "lsx_ml6")),
        "decade": ("DECADE", decade, ("shear", "lsx", "ml6", "lsx_mlhi", "lsx_ml6")),
        "all": ("UNIONS + DES + DECADE", lambda o: everything(o, o, o), ("shear", "lsx", "ml6", "lsx_mlhi", "lsx_ml6")),
    }
    other = ("ml6", "lsx_mlhi", "lsx_ml6")
    for p, label in (("shape_const", "shape catalogue, constant shift (first version)"), ("maglim", "cut on UNIONS's own i"), ("deepopt", "DeepOpt"), ("des", "DES Y6 densities")):
        sets[f"unions_{p}"] = (f"UNIONS v2, {label}", lambda o, p=p: unions(o, parent=p), other)
        sets[f"all_{p}"] = (f"UNIONS ({label}) + DES + DECADE", lambda o, p=p: unions(o, parent=p) + des(o) + decade(o, indep=True), other)
    for sk, (name, fn, opts) in sets.items():
        lens[sk] = {}
        for o in opts:
            regs = fn(o)
            lens[sk][o] = {}
            for xk, fx in X_MODES.items():
                if o == "shear" and fx:
                    continue
                r = combine_regions(regs, free_x=fx)
                lens[sk][o][xk] = summarize(r, f"{name} {o}", regs)
                show(f"{sk} {o} {xk}", lens[sk][o][xk])
                if fx:
                    lens[sk][o][xk]["sigma_X"] = {p: v for p, v in r["param_sigmas"].items() if "__Xlens_" in p}

    print("[3/5] Systematics ablation", flush=True)
    best = everything("lsx_mlhi", "lsx_mlhi", "lsx_mlhi")

    def ablate(store, key, label, regs, base, **kw):
        c = summarize(combine_regions(regs, **kw), label, regs)
        c["gain_S8_pct"] = round(100.0 * (1.0 - c["sigma_S8"] / base["sigma_S8"]), 2)
        c["gain_Om_pct"] = round(100.0 * (1.0 - c["sigma_Omega_m"] / base["sigma_Omega_m"]), 2)
        c["fom_ratio"] = round(c["FoM_S8_Omega_m"] / base["FoM_S8_Omega_m"], 3)
        store[key] = c
        print(f"  {key:30s}: S8 {c['sigma_S8']:.4f} ({c['gain_S8_pct']:+.1f}%), Om {c['sigma_Omega_m']:.4f} ({c['gain_Om_pct']:+.1f}%), FoM x{c['fom_ratio']:.2f}", flush=True)

    baryons, ia = ["HMCode_logT_AGN"], ["A_IA", "eta_IA"]
    nzl = ["delta_z_G_", "stretch_G_", "mag_slope_"]
    for tag, regs, base in (("", full, combos["full_3x2"]), ("ml__", best, lens["all"]["lsx_mlhi"]["X=1"])):
        ablate(ablation, tag + "baseline", "Baseline", regs, base)
        ablate(ablation, tag + "fix_baryons", "Fix baryons", regs, base, fix_params=baryons)
        ablate(ablation, tag + "fix_ia", "Fix IA", regs, base, fix_params=ia)
        ablate(ablation, tag + "fix_source_dz", "Fix source photo-z", regs, base, fix_prefixes=["delta_z_L_"])
        ablate(ablation, tag + "fix_m", "Fix shear calibration", regs, base, fix_prefixes=["__m_"])
        ablate(ablation, tag + "fix_lens_bias", "Fix lens bias", regs, base, fix_prefixes=["bias_"])
        ablate(ablation, tag + "fix_lens_dz_mag", "Fix lens n(z) and magnification", regs, base, fix_prefixes=nzl)
        ablate(ablation, tag + "fix_baryons_and_ia", "Fix baryons + IA", regs, base, fix_params=baryons + ia)
        ablate(ablation, tag + "fix_all_sys", "Fix all systematics", regs, base, fix_params=baryons + ia,
               fix_prefixes=["delta_z_L_", "__m_", "bias_", *nzl])
        args = ("lsx_mlhi",) * 3 if tag else ("lsx", "lsx_mlhi", "lsx")
        ablate(ablation, tag + "indep_survey_ia", "Independent IA per survey", everything(*args, ia=True), base)
        ablate(ablation, tag + "shear_lmax_1000", "Shear l_max = 1000", everything(*args, ell=(20.0, 1000.0)), base)

    print("[4/5] Sensitivities", flush=True)
    ablate(sens, "old_mag_slope", "Round one's magnification slopes", everything("lsx", "lsx_mlhi", "lsx", old_s=True), combos["full_3x2"])
    ablate(sens, "fix_lens_width", "Lens n(z) widths fixed (as in round one)", full, combos["full_3x2"], fix_prefixes=["stretch_G_"])
    for sk, fn in (("unions", unions), ("des", des), ("decade", decade)):
        b = lens[sk]["lsx_ml6"]["X=1"]
        ablate(sens, f"{sk}_ignore_shared", f"{sk}: shared galaxies' shot noise ignored", fn("lsx_ml6", share=False), b)
        lp = PIECE["u" if sk == "unions" else "des" if sk == "des" else "dn"][5]
        spec = {f"{lp}__delta_z_G_L{i}": 0.0015 for i in range(1, 6)}
        ablate(sens, f"{sk}_lsx_spec_prior", f"{sk}: LSx mean z to 0.0015", fn("lsx"), lens[sk]["lsx"]["X=1"], extra_priors=spec)
        loose = {f"{lp}__{p}_{m}": v for m in M6 for p, v in (("delta_z_G", 0.03), ("stretch_G", 0.2))}
        ablate(sens, f"{sk}_ml_loose_nz", f"{sk}: MagLim-type n(z) priors 0.03, 20%", fn("lsx_mlhi"), lens[sk]["lsx_mlhi"]["X=1"], extra_priors=loose)
        x10 = {f"{lp}__Xlens_{m}": 0.1 for m in M6}
        ablate(sens, f"{sk}_x10pct", f"{sk}: X known to 10% per MagLim bin", fn("lsx_mlhi"), lens[sk]["lsx_mlhi"]["X=1"], free_x=("M",), extra_priors=x10)

    print("[5/5] Lensing-clustering consistency", flush=True)
    no_shear = dict(ell=(1e5, 2e5))  # no bandpower there: galaxy-galaxy lensing + clustering only
    two = {
        "unions": lambda o: [region("u_in", o, **no_shear)] + ([] if o == "lsx" else [region("u_out", OUTER[o], **no_shear)]),
        "des": lambda o: des(o, **no_shear),
        "decade": lambda o: decade(o, **no_shear),
    }
    two_by_two, deficit = {}, {}
    for sk, fn in two.items():
        two_by_two[sk] = {}
        for o in ("lsx", "ml6", "lsx_mlhi"):
            regs = fn(o)
            two_by_two[sk][o] = {xk: summarize(combine_regions(regs, free_x=fx), f"{sets[sk][0]} {o}, no shear", regs)
                                 for xk, fx in X_MODES.items()}
            for xk in X_MODES:
                show(f"2x2pt {sk} {o} {xk}", two_by_two[sk][o][xk])
    for sk in ("unions", "des", "decade", "all"):
        deficit[sk] = {}
        for o, case, x in (
            ("lsx", "LSx L1-L5", {f"L{i}": 0.9 for i in range(1, 6)}),
            ("ml6", "MagLim M1-M6", {m: 0.9 for m in M6}),
            ("ml6", "MagLim M2 alone", {"M2": 0.9}),
            ("lsx_mlhi", "MagLim M3-M6", {m: 0.9 for m in MHI}),
        ):
            r = combine_regions(sets[sk][1](o), x_true=x)
            q = dict(lenses=o, X_true=0.9, bins=case, shift_S8=r["shift_S8"], shift_Omega_m=r["shift_Omega_m"],
                     shift_S8_sigma=r["shift_S8"] / r["sigma_S8"], shift_Omega_m_sigma=r["shift_Omega_m"] / r["sigma_Omega_m"],
                     chi2=r["chi2_x_true"])
            deficit[sk][f"{o}: {case}"] = q
            print(f"  X=0.9 taken as 1, {sk:7s} {o:9s} {case:16s}: dS8 {q['shift_S8']:+.4f} ({q['shift_S8_sigma']:+.2f} sigma), "
                  f"dOm {q['shift_Omega_m']:+.4f} ({q['shift_Omega_m_sigma']:+.2f} sigma), chi2 {q['chi2']:.1f}", flush=True)

    assumptions = {
        "fiducial_cosmology": FIDUCIAL_COSMO,
        "cosmo_prior_sigma": COSMO_PRIOR_SIGMA,
        "scale_cuts": {
            "shear_ell_range_baseline": [20, 2000],
            "shear_ell_range_first_release_benchmark": [300, 1600],
            "lens_ell_min": 20,
            "lens_k_max_gg_h_Mpc": 0.20,
            "lens_k_max_gl_h_Mpc": 0.15,
            "lens_source_rule": "<z_lens> < <z_source> - 0.05",
        },
        "overlaps": OV,
        "shared_galaxies_arcmin2": {k: shared_density(k).tolist() for k in ("unions", "des")},
        "surveys": {},
    }
    r = lambda x: np.round(x, 5).tolist()
    for k in ("unions", "des_sources", "decade_ngc", "decade_sgc"):
        o = S[k]
        assumptions["surveys"][k] = dict(
            type="source", area_deg2=o.area_deg2, n_eff=r(o.n_eff), n_eff_total=float(o.n_eff.sum()), sigma_e=r(o.sigma_e),
            mean_z=r(o.mean_z), sigma_dz=r(o.sigma_dz), sigma_m=r(o.sigma_m), provenance=o.provenance)
    for k in ("lsx", "lsx_south", "des_maglim", "unions_maglim", "decade_maglim"):
        o = S[k]
        assumptions["surveys"][k] = dict(
            type="lens", area_deg2=o.area_deg2, labels=o.labels, n_gal=r(o.n_gal), n_gal_total=float(o.n_gal.sum()),
            mean_z=r(o.mean_z), bias=r(o.bias), s_mag=r(o.s_mag), sigma_s_mag=r(o.sigma_s_mag), sigma_dz=r(o.sigma_dz),
            sigma_width=r(o.sigma_width), provenance=o.provenance)
    (OUT_DIR / "survey_assumptions.json").write_text(json.dumps(assumptions, indent=2))
    (OUT_DIR / "lcdm_forecasts.json").write_text(json.dumps(
        dict(combos=combos, lens_samples=lens, lens_samples_2x2=two_by_two, x_deficit=deficit, ablation=ablation, sensitivity=sens, elapsed_sec=round(time.time() - t0, 1)), indent=2))

    # For camb_w0wa_derivs.py
    save, priors = {}, {}
    for rf in {id(q): q for q in full + best + des("ml") + unions("shear")}.values():
        keep = [i for i, p in enumerate(rf.param_names) if "__Xlens_" not in p]
        priors.update(rf.param_priors)
        save[f"{rf.name}__param_names"] = np.array([rf.param_names[i] for i in keep], dtype=object)
        save[f"{rf.name}__jacobian"] = rf.jacobian[:, keep]
        save[f"{rf.name}__cov_tot"] = rf.cov_g + rf.cov_ssc
        save[f"{rf.name}__pair_meta"] = np.array(rf.pair_meta, dtype=object)
        save[f"{rf.name}__area"] = np.array([rf.area_deg2])
        save[f"{rf.name}__cl_fid"] = rf.cl_fid
    (OUT_DIR / "nuisance_priors.json").write_text(json.dumps(priors, indent=1))
    np.savez_compressed(OUT_DIR / "region_fishers.npz", l_eff=BP[1], W_bp=BP[0], **save)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
