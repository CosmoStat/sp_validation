#!/usr/bin/env python3
"""UNIONS v2 shapes with LSx v0.92 lenses: the end of the ladder with LSx's own inputs, plus variants.
Writes data/review/lsx_unions.json."""

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_ladder as L

out = []


def final(probe="3x2pt"):
    c = L.base(probe)
    for name, fn in L.STEPS:
        fn(c)
    return c


def add(name, c):
    r = L.run(c)
    out.append({"name": name, **r})
    print(
        f"{name:52s} S8 {r['S8']:.4f} Om {r['Omega_m']:.4f} FoM {r['fom']:.0f} {r['sec']}s",
        flush=True,
    )
    (L.ROOT / "data/review/lsx_unions.json").write_text(json.dumps(out, indent=1))


def lens(c, f):
    c.samples.lens.nz_file = L.nz(f)
    return c


add("Cail-like lenses (end of ladder)", final())
add("shear only (end of ladder)", final("shear"))
add(
    "LSx v0.92 own n(z), counts, bias: 5 bins", lens(final(), "lens_lsx_v092_5bin.json")
)
add("LSx v0.92: 10 bins", lens(final(), "lens_lsx_v092_10bin.json"))
c = lens(final(), "lens_lsx_v092_5bin.json")
c.systematics.magnification.prior_sigma = 0.2
add("  magnification slope known to 0.04", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.systematics.lens_photoz_shift.prior_sigma = 0.003
add("  lens dz prior 0.003", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.systematics.source_photoz_shift.prior_sigma = 0.01
add("  source dz prior 0.010", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.priors.gaussian_priors = {**c.priors.gaussian_priors, "logT_AGN": 1e-3}
add("  T_AGN fixed", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.samples.source.nz_file = L.nz("source_unions_v2_4bin_w125.json")
add("  source n(z) 25% wider", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.samples.source.nz_file = L.nz("source_unions_v2_4bin_w080.json")
add("  source n(z) 20% narrower", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.scale_cuts.ss_ell_min = 20.0
add("  shear l 20-1600", c)
# LSx density tables are exact, halve them
c = lens(final(), "lens_lsx_v092_5bin.json")
c.samples.lens.n_eff_total_arcmin2 = 0.578 / 2
add("  half the lens density", c)
c = lens(final(), "lens_lsx_v092_5bin.json")
c.probes.clustering = False
add("  shear + GGL only", c)
