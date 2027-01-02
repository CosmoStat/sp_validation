#!/usr/bin/env python3
"""Re-run the DES Y6 and KiDS-Legacy 'reproductions' before/after each fix (real and harmonic).
Writes data/review/validation.json. Published: DES Y6 3x2pt 0.012 / 0.0255 (S8 / Omega_m); KiDS-Legacy S8 ~0.018."""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import forecast as F
import realspace as R

from config import load_config

out = []


def des():
    return load_config(ROOT / "configs/desy6like_lcdm.yaml")


def go(label, c, real):
    t = time.time()
    r = (
        R.run_realspace_forecast(c, harmonic_reference=False)
        if real
        else F.run_forecast(c)
    )
    out.append(
        dict(
            label=label,
            space="real" if real else "harmonic",
            S8=r["sigmas"]["S8"],
            Omega_m=r["sigmas"]["Omega_m"],
            n=r["n_data_points"],
            sec=round(time.time() - t),
        )
    )
    o = out[-1]
    print(
        f"{o['space']:8s} {label:48s} S8 {o['S8']:.4f} Om {o['Omega_m']:.4f} n={o['n']} {o['sec']}s",
        flush=True,
    )
    (ROOT / "data/review/validation.json").write_text(json.dumps(out, indent=1))


def binned(c):
    c.scale_cuts.realspace_bin_average = True
    c.scale_cuts.realspace_n_theta = 20
    return c


def means(c):
    c.samples.source.nz_file = str(ROOT / "data/nz/source_desy6_4bin_fixed.json")
    return c


def autos(c):
    c.probes.clustering_cross = False
    return c


def inv(c):
    c.covariance.scaled_inverse = True
    return c


def mpri(c):
    c.systematics.shear_calibration.prior_sigma = [0.0058, 0.0066, 0.0059, 0.0122]
    return c


for label, fns, real in [
    ("DES June as was", [], True),
    ("DES + scaled inverse", [inv], True),
    ("DES + theta-bin averaging", [inv, binned], True),
    ("DES + averaging + Table II means", [inv, binned, means], True),
    ("DES + averaging + means + autos only", [inv, binned, means, autos], True),
    (
        "DES + averaging + means + autos + m priors",
        [inv, binned, means, autos, mpri],
        True,
    ),
    ("DES June as was", [], False),
    ("DES + scaled inverse", [inv], False),
    ("DES + Table II means", [inv, means], False),
    ("DES + means + autos only", [inv, means, autos], False),
    ("DES + means + autos + m priors", [inv, means, autos, mpri], False),
]:
    c = des()
    for f in fns:
        c = f(c)
    go(label, c, real)


def k():
    return load_config(ROOT / "configs/kidslike_lcdm.yaml")


go("KiDS June as was", k(), False)
go("KiDS + scaled inverse", inv(k()), False)
go("KiDS June as was", k(), True)
go("KiDS + scaled inverse + averaging", binned(inv(k())), True)
