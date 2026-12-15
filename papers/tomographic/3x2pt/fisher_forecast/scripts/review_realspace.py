#!/usr/bin/env python3
"""Does the June real-space covariance (point-sampled Bessel) overestimate the noise?"""

import sys

sys.path.insert(0, "src")
import json
import warnings

import realspace as R

from config import load_config

warnings.filterwarnings("ignore")
out = []
for c in ["desy6like_lcdm", "lcdm_no_prior"]:
    for label, avg, nt, lm, cov in [
        ("June point-sampled, lmax 20000", False, 24, 20000, "gaussian"),
        ("point, lmax 5000", False, 24, 5000, "gaussian"),
        ("point, lmax 60000", False, 24, 60000, "gaussian"),
        ("bin-averaged", True, 20, 20000, "gaussian"),
        ("bin-averaged, lmax 60000", True, 20, 60000, "gaussian"),
        ("bin-averaged 40 bins", True, 40, 20000, "gaussian"),
    ]:
        cfg = load_config(f"configs/{c}.yaml")
        cfg.covariance.model = cov
        cfg.covariance.scaled_inverse = True
        sc = cfg.scale_cuts
        sc.realspace_n_theta = nt
        sc.realspace_ell_max = lm
        sc.realspace_bin_average = avg
        sc.realspace_n_ell = 2048 if lm > 20000 else 1024
        r = R.run_realspace_forecast(cfg, harmonic_reference=False)
        out.append(
            dict(
                config=c,
                label=label,
                S8=r["sigmas"]["S8"],
                Om=r["sigmas"]["Omega_m"],
                cond=r["cov_cond"],
                n=r["n_data_points"],
            )
        )
        print(out[-1], flush=True)
        json.dump(out, open("data/review/realspace_kernels.json", "w"), indent=1)
