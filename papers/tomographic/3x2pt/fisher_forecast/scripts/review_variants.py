#!/usr/bin/env python3
"""End-of-ladder config (Gaussian + SSC, scaled inverse) against every one of Cail's published chain
variants (unions_forecast.json, names kept; `_hi` re-runs at higher sampler settings are skipped).
-> data/review/variants.json. Usage: review_variants.py [name-substring ...]"""

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_ladder as L

# name -> chain (sigma S8, sigma Omega_m), from Cail's unions_forecast.json, 25 Nov 2026
CAIL = {
    "first_LL": (0.0278, 0.0998),
    "first_LL_nossc": (0.0271, 0.0979),
    "mid_LL": (0.0274, 0.0698),
    "wide_LL": (0.0234, 0.0537),
    "wide_LL_fixT": (0.0166, 0.0523),
    "wide_LL_noia": (0.0233, 0.0555),
    "wide_LL_nonuis": (0.0171, 0.0471),
    "wide_LL_dzrel": (0.0211, 0.0498),
    "first_2x2": (0.0402, 0.0566),
    "first_3x2": (0.0217, 0.0385),
    "first_3x2_nossc": (0.0217, 0.0391),
    "first_3x2_fixT": (0.0161, 0.0371),
    "first_3x2_nonuis": (0.0161, 0.0376),
    "first_3x2_dzrel": (0.0191, 0.0377),
    "first_3x2_m005": (0.0213, 0.0388),
    "first_3x2_ns": (0.0219, 0.0386),
    "mid_3x2": (0.0214, 0.0354),
    "wide_3x2": (0.0211, 0.0337),
    "wide_3x2_dzrel": (0.0182, 0.0326),
    "wide_3x2_m005": (0.0208, 0.0334),
    "wide_3x2_ns": (0.0209, 0.0333),
}


def config(name):
    cut, probe, *tag = name.split("_")
    tag = tag[0] if tag else ""
    # 2x2pt and 3x2pt share one config with probe switches, so shear-only uses the same code path
    c = L.base("3x2pt")
    for _, f in L.STEPS:
        f(c)
    c.covariance.model = "gaussian" if tag == "nossc" else "gaussian_ssc"
    if probe == "LL":
        c.probes.clustering = c.probes.ggl = False
    if probe == "2x2":
        c.probes.cosmic_shear = False
    c.scale_cuts.ss_ell_min, c.scale_cuts.ss_ell_max = {
        "first": (300.0, 1600.0),
        "mid": (100.0, 1600.0),
        "wide": (20.0, 2000.0),
    }[cut]
    s = c.systematics
    if tag == "fixT":
        c.priors.gaussian_priors["logT_AGN"] = 1e-3
    if tag in ("noia", "nonuis"):
        s.intrinsic_alignment.prior_sigma = s.ia_eta.prior_sigma = 1e-3
    if tag == "nonuis":
        s.shear_calibration.prior_sigma = 1e-5
        s.source_photoz_shift.prior_sigma = s.lens_photoz_shift.prior_sigma = 1e-4
        s.magnification.prior_sigma = 1e-3
    if tag == "dzrel":
        s.source_photoz_shift.prior_sigma = 0.009
    if tag == "m005":
        s.shear_calibration.prior_sigma = 0.005
    if tag == "ns":
        c.priors.gaussian_priors["n_s"] = 0.0042
    return c


if __name__ == "__main__":
    fn = L.ROOT / "data/review/variants.json"
    out = json.loads(fn.read_text()) if fn.exists() else []
    done = {o["name"] for o in out}
    for name, cail in CAIL.items():
        if name in done or (sys.argv[1:] and not any(a in name for a in sys.argv[1:])):
            continue
        r = L.run(config(name))
        out.append(
            dict(
                name=name,
                S8=r["S8"],
                Omega_m=r["Omega_m"],
                fom=r["fom"],
                n=r["n_data"],
                cail=cail,
                cov2=r["cov2"],
            )
        )
        print(
            f"{name:20s} S8 {r['S8']:.4f} ({cail[0]}) Om {r['Omega_m']:.4f} ({cail[1]}) {r['sec']}s",
            flush=True,
        )
        fn.write_text(json.dumps(out, indent=1))
