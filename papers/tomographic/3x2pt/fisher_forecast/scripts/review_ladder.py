#!/usr/bin/env python3
"""June -> Cail ladder: one change at a time, cumulative. Writes data/review/ladder_<probe>.json.
Usage: review_ladder.py shear|3x2pt"""

import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import forecast as F
import numpy as np

from config import load_config


def nz(f):
    return str(ROOT / "data/nz" / f)


COSMO_TRUTH = dict(
    Omega_m=0.319,
    h=0.67,
    n_s=0.96,
    Omega_b=0.049,
    sigma8=0.8387 / (0.319 / 0.3) ** 0.5,
    m_nu=0.06,
)
S = F  # noqa


def base(probe):
    cfg = load_config(
        ROOT
        / f"configs/{'unions_shearonly_lcdm' if probe == 'shear' else 'lcdm_no_prior'}.yaml"
    )
    return cfg


def step_sources(c):
    c.samples.source.nz_file = nz("source_unions_v2_4bin.json")
    c.area_deg2 = 4582.0
    c.area_lens_deg2 = 4068.0


def step_lenses(c):
    c.samples.lens.nz_file = nz("lens_lsx_cail_5bin.json")


def step_nuisance(c):
    s = c.systematics
    s.shear_calibration.prior_sigma = 0.01
    s.source_photoz_shift.prior_sigma = 0.024
    s.lens_photoz_shift.prior_sigma = 0.008
    s.intrinsic_alignment.amplitude = 0.83
    s.intrinsic_alignment.prior_sigma = 0.78
    s.ia_eta.enabled = True
    s.ia_eta.prior_sigma = 10 / np.sqrt(12)
    s.lens_galaxy_bias.prior_sigma = 0.55  # U(0.5,3) on b ~ free
    s.magnification.prior_sigma = 1.0  # N(0.4,0.2) on s


def step_nlbias(c):
    c.systematics.lens_nonlinear_bias.enabled = False


def step_cosmo(c):
    c.fisher.parameters = ["S8", "Omega_m", "h", "n_s", "Omega_b"]
    c.priors.gaussian_priors = {"n_s": 0.042, "h": 0.51 / np.sqrt(12)}
    c.priors.derived_priors = {
        "Omega_b_h2": 0.00055,
        "Omega_c_h2": 0.115 / np.sqrt(12),
        "ln1e10As": 2.055 / np.sqrt(12),
    }


def step_cuts(c):
    c.scale_cuts.model = "k_cut"
    c.scale_cuts.ell_min, c.scale_cuts.ell_max = 20.0, 2000.0
    c.fisher.n_ell_bins = 36
    c.probes.clustering_cross = False


def step_fiducial(c):
    for k, v in COSMO_TRUTH.items():
        setattr(c.cosmology, k, v)
    c.cosmology.pk = "camb_hmcode"


def step_baryons(c):
    c.systematics.baryons.enabled = False
    c.fisher.parameters = c.fisher.parameters + ["logT_AGN"]
    c.priors.gaussian_priors = {
        **c.priors.gaussian_priors,
        "logT_AGN": 1.2 / np.sqrt(12),
    }


def step_cov(c):
    c.covariance.model = "gaussian_ssc"


def step_ssc(c):
    c.covariance.ssc_number_counts = True


def step_inverse(c):
    c.covariance.scaled_inverse = True


STEPS = [
    ("fix: scaled covariance inverse (June pinv drops modes)", step_inverse),
    ("sources: v2 n(z), n_eff, sigma_e, area", step_sources),
    ("lenses: LSx v0.92 as on slide 22", step_lenses),
    ("nuisance priors (m, dz, IA eta, bias, mag.)", step_nuisance),
    ("no nonlinear-bias nuisance", step_nlbias),
    ("floated h, n_s, Omega_b + priors", step_cosmo),
    ("scale cuts (and lens cross-clustering off)", step_cuts),
    ("fiducial cosmology, CAMB/HMcode", step_fiducial),
    ("baryons: HMcode T_AGN", step_baryons),
    ("covariance: no cNG", step_cov),
    ("SSC: galaxies as number counts", step_ssc),
]


def run(c):
    t = time.time()
    r = F.run_forecast(c)
    return {
        "S8": r["sigmas"]["S8"],
        "Omega_m": r["sigmas"]["Omega_m"],
        "sigmas": r["sigmas"],
        "n_data": r["n_data_points"],
        "fom": r["fom_s8_omega_m"],
        "cov2": np.array(r["param_cov"])[:2, :2].tolist(),
        "sec": round(time.time() - t),
    }


if __name__ == "__main__":
    probe = sys.argv[1]
    cfg = base(probe)
    fn_out = ROOT / f"data/review/ladder_{probe}.json"
    prev = (
        {o["step"]: o for o in json.loads(fn_out.read_text())}
        if fn_out.exists()
        else {}
    )
    out = [prev.get("June") or {"step": "June", **run(copy.deepcopy(cfg))}]
    print(out[-1]["step"], out[-1]["S8"], out[-1]["Omega_m"], flush=True)
    for name, fn in STEPS:
        if probe == "shear" and fn is step_lenses:
            continue
        fn(cfg)
        out.append(prev.get(name) or {"step": name, **run(copy.deepcopy(cfg))})
        o = out[-1]
        print(
            f"{name:50s} S8 {o['S8']:.4f} Om {o['Omega_m']:.4f} n={o['n_data']} {o['sec']}s",
            flush=True,
        )
        (ROOT / f"data/review/ladder_{probe}.json").write_text(
            json.dumps(out, indent=1)
        )
