"""What the dense UNIONS frostz lens sample's usable bins add, as it now stands: Fisher, no chains.

The sample is the MagLim-type cut on every UNIONS detection (``maglim_des`` of results/unions_lens_samples.json), but with what has
since been measured on it in zsed_unions (calumhrmurray/spherex-allsky, src/zsed_unions/lens_*.py):
  n(z)       measured: the frostz stack shifted and stretched to the clustering-redshift best fit (SYS/nz_calibrated.npz)
  priors     measured: sigma(delta z) and sigma(stretch) are that fit's errors, not round two's assumed 0.015 and 0.10
  n_gal      measured: SYS/sample_rows.json counts over the 4,582.4 deg2 footprint (the definition of round two)
  s_mag      measured: round two's flux-limit response (unions_lens_samples.json)
  bias       assumed: DES Y6 MagLim++ in the same bins (the measured b from w(theta) is blind-sensitive and is not used)
SYS is ZU/catalogue/lens_sample{_TAG}/sys, TAG from the command line ("" for the original photometry, "slr" for the stellar-locus
recalibration).  The bins used are 1-4, and 1-6 where asked for.

UNIONS options (u_in, the 4,099 deg2 with LSx; u_out, the 483 deg2 without, takes the same lenses minus LSx):
  shear      shear alone
  lsx        LSx L1-L5
  d14        dense bins M1-M4
  lsx_d14    LSx + M1-M4, with the galaxies they share (93 % of M1 is in LSx) in the covariance
  lsx_d34    LSx + M3-M4, the bins above LSx's reach
  d16, lsx_d16, lsx_d36: the same with M5-M6
Each with X (lensing / clustering amplitude) fixed and free per dense bin.  The joint rows add DES Y6 (LSx + MagLim++ z > 0.55) and
DECADE (LSx) as in round one's headline.

  python dense_lens_worth.py [TAG]        -> results/dense_lens_worth[_TAG].json
"""

from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import run_forecasts as rf
from fisher_engine import RegionSpec, combine_regions, compute_region_fisher
from surveys import UNIONS_LENS_JSON, Z_GRID, LensSample, _interp_nz, alpha_to_s, join_lenses, select_bins, shared_density

TAG = sys.argv[1] if len(sys.argv) > 1 else ""
SYS = Path(f"/project/6001537/cmurray/zsed_unions/catalogue/lens_sample{'_' + TAG if TAG else ''}/sys")
AREA = 4582.4
S, BP = rf.S, rf.BP


def dense() -> LensSample:
    cal = np.load(SYS / "nz_calibrated.npz")
    rows = json.loads((SYS / "sample_rows.json").read_text())
    ref = json.loads(UNIONS_LENS_JSON.read_text())
    alpha = np.array([b["alpha_fluxlimit"] for b in ref["samples"]["maglim_des"]["bins"]])
    des = S["des_maglim"]
    return LensSample(
        name=f"unions_dense{'_' + TAG if TAG else ''}", area_deg2=AREA,
        n_gal=np.array([rows["per_bin"][str(b)] for b in range(1, 7)], float) / (AREA * 3600.0),
        nz=np.array([_interp_nz(cal["zg"], cal[f"nz{b}"], Z_GRID) for b in range(1, 7)]),
        bias=des.bias.copy(), s_mag=alpha_to_s(alpha), sigma_s_mag=np.full(6, 0.08),
        sigma_dz=np.array([cal[f"shift{b}"][1] for b in range(1, 7)]),
        sigma_width=np.array([cal[f"stretch{b}"][1] for b in range(1, 7)]),
        labels=tuple(f"M{b}" for b in range(1, 7)),
        provenance=dict(n_gal=f"measured ({SYS}/sample_rows.json)", nz=f"measured ({SYS}/nz_calibrated.npz)",
                        sigma_dz="measured (clustering-z shift error)", sigma_width="measured (clustering-z stretch error)",
                        s_mag="measured (unions_lens_samples.json maglim_des)", bias="assumed (DES Y6 MagLim++)"),
    )


D = dense()
SH = shared_density("unions", "maglim_des")
BINS = {"d14": ("M1", "M2", "M3", "M4"), "d34": ("M3", "M4"), "d16": tuple(f"M{b}" for b in range(1, 7)), "d36": ("M3", "M4", "M5", "M6")}


def lens_for(opt: str, with_lsx: bool):
    if opt == "shear":
        return None
    if opt == "lsx":
        return S["lsx"] if with_lsx else None
    if opt.startswith("lsx_"):
        d = select_bins(D, BINS[opt[4:]])
        return join_lenses(S["lsx"], d, SH) if with_lsx else d
    return select_bins(D, BINS[opt])


@lru_cache(maxsize=None)
def uregion(key: str, opt: str):
    lens = lens_for(opt, key == "u_in")
    t = time.time()
    r = compute_region_fisher(RegionSpec(name=f"{key}__dense_{opt}", area_deg2=rf.AREA[key], sources=S["unions"], lenses=lens,
                                         source_prefix="u", lens_prefix="u_lens", shear_ell_range=(20.0, 2000.0)), *BP)
    print(f"    region {key} {opt:8s} n_data={r.n_data} {time.time() - t:.1f}s", flush=True)
    return r


def unions(opt):
    return [uregion("u_in", opt), uregion("u_out", opt)]


OTHERS = {"round one (DES: LSx + MagLim z>0.55, DECADE: LSx)": lambda: rf.des("lsx_mlhi") + rf.decade("lsx", indep=True),
          "with DECADE MagLim z>0.55 (assumed)": lambda: rf.des("lsx_mlhi") + rf.decade("lsx_mlhi", indep=True)}
X = {"X=1": (), "X free per dense bin": ("M",)}


def main():
    t0 = time.time()
    out = dict(definition=__doc__, tag=TAG, sys=str(SYS), inputs=dict(
        n_gal=D.n_gal.round(5).tolist(), mean_z=D.mean_z.round(4).tolist(), sigma_dz=D.sigma_dz.round(4).tolist(),
        sigma_width=D.sigma_width.round(4).tolist(), bias=D.bias.round(3).tolist(), s_mag=D.s_mag.round(3).tolist(), provenance=D.provenance),
        unions={}, joint={})
    opts = ("shear", "lsx", "d14", "lsx_d14", "lsx_d34", "d16", "lsx_d16", "lsx_d36")
    for o in opts:
        out["unions"][o] = {}
        for xk, fx in X.items():
            if fx and o in ("shear", "lsx"):
                continue
            regs = unions(o)
            r = combine_regions(regs, free_x=fx)
            s = rf.summarize(r, f"UNIONS {o} {xk}", regs)
            if fx:
                s["sigma_X"] = {p: v for p, v in r["param_sigmas"].items() if "__Xlens_" in p}
            out["unions"][o][xk] = s
            rf.show(f"UNIONS {o} {xk}", s)
    for name, other in OTHERS.items():
        out["joint"][name] = {}
        for o in ("lsx", "lsx_d14", "lsx_d34", "lsx_d16"):
            out["joint"][name][o] = {}
            for xk, fx in X.items():
                if fx and o == "lsx":
                    continue
                regs = unions(o) + other()
                s = rf.summarize(combine_regions(regs, free_x=fx), f"joint {o} {xk}", regs)
                out["joint"][name][o][xk] = s
                rf.show(f"{name[:12]} {o} {xk}", s)
    # what each piece of the dense bins' model costs: their n(z) priors at round two's assumed values, and fixed
    base = unions("lsx_d14")
    lp = "u_lens__"
    loose = {f"{lp}{p}_{m}": v for m in BINS["d14"] for p, v in (("delta_z_G", 0.015), ("stretch_G", 0.10))}
    out["sensitivity"] = {
        "round_two_priors": rf.summarize(combine_regions(base, extra_priors=loose), "lsx_d14, n(z) priors 0.015 and 0.10", base),
        "nz_fixed": rf.summarize(combine_regions(base, fix_prefixes=["u_lens__delta_z_G_M", "u_lens__stretch_G_M"]), "lsx_d14, dense n(z) fixed", base),
        "bias_fixed": rf.summarize(combine_regions(base, fix_prefixes=["u_lens__bias_"]), "lsx_d14, lens bias fixed", base),
    }
    for k, v in out["sensitivity"].items():
        rf.show(k, v)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    p = Path(__file__).parent / "results" / f"dense_lens_worth{'_' + TAG if TAG else ''}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
