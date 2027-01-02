#!/usr/bin/env python3
"""Regenerate the real-space cut-shape convergence study (wiki Fig 6).

Sweeps the number of log-theta bins for the DES-Y6-like setup and records the
real-space sigma(S8), its same-grid harmonic-Gaussian reference ratio, the data
-vector size, and the covariance condition number at each binning. This is the
"cleanest isolation of the pure cut cost": GAUSSIAN covariance only (the SSC/cNG
blocks are switched off so what is measured is purely the ell_max-vs-theta_min
cut shape, not the covariance). The per-component theta_min cut — including the
xi_-/xi_+ Bessel-zero split (scale_cuts.xim_theta_min_ratio) — is whatever the
config carries, so this artifact is split-consistent with the headline Table 3.

Replaces a lost one-off scratch script: committing it keeps Fig 6 reproducible
from code, as the constitution's wiki-truth requirement asks.

Run on a compute node (needs pyccl):
  SCI=/softs/intelpython/intelpython3-2025.0.0_71/bin/python
  srun --ntasks=1 --cpus-per-task=4 --time=01:00:00 --mem=16G \
    env PYTHONPATH=src $SCI scripts/run_realspace_convergence.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from realspace import run_realspace_forecast

from config import load_config

REPO = Path(__file__).resolve().parent.parent
CONFIG = "desy6like_lcdm"
N_THETA = [16, 24, 40, 60]  # beyond ~60 the dense real-space cov is ill-conditioned


def write_doc(out, harmonic_ref, points) -> None:
    doc = {
        "config": CONFIG,
        "covariance": "gaussian",
        "split": "xi_-/xi_+ Bessel-zero theta_min split applied (config default)",
        "harmonic_S8_gaussian_finegrid": round(harmonic_ref, 6),
        "reliable_regime": (
            "cov_cond < ~1e11 (n_theta <= ~60); beyond that the dense, highly-"
            "correlated real-space covariance is ill-conditioned for float64 and "
            "the inversion is unreliable (ratio drifts unphysically below 1)."
        ),
        "headline": (
            "At DES-Y6-like ~24 log-theta bins per correlation, the faithful real-"
            "space theta_min analysis (with the xi_-/xi_+ Bessel-zero split) is "
            "looser on sigma(S8) than the harmonic ell_max analysis at matched "
            "Gaussian covariance; refining toward the finest well-conditioned "
            "binning recovers most of it, leaving a residual cut-shape cost."
        ),
        "note": (
            "real-space sigma(S8) vs n_theta at matched Gaussian covariance, "
            "per-pair/per-component theta_min from the same R_min the harmonic "
            "ell_max uses; harmonic reference is the same fine ell grid cut in "
            "ell_max. Both share cosmology, n(z), systematics, covariance, ell grid."
        ),
        "points": points,
    }
    out.write_text(json.dumps(doc, indent=4))


def main() -> None:
    # Optional CLI: n_theta values to compute (default N_THETA). Resumable —
    # points already in the on-disk JSON are kept and skipped, so a walltime kill
    # part-way through can be finished with a short follow-up job. Each point
    # recomputes the CCL Cls + derivatives (the ~15-min cost), so a single large
    # n_theta is one job's worth.
    todo = [int(a) for a in sys.argv[1:]] or N_THETA
    out = REPO / "results" / "baseline" / CONFIG / "realspace_convergence.json"
    points = []
    harmonic_ref = None
    if out.exists():
        prev = json.loads(out.read_text())
        points = prev.get("points", [])
        harmonic_ref = prev.get("harmonic_S8_gaussian_finegrid")
    done = {p["n_theta"] for p in points}
    for n_theta in todo:
        if n_theta in done:
            print(f"n_theta={n_theta:3d}  (already present, skipping)", flush=True)
            continue
        cfg = load_config(REPO / "configs" / f"{CONFIG}.yaml")
        # Gaussian-only isolation of the pure cut-shape cost.
        cfg.covariance.model = "gaussian"
        cfg.scale_cuts.realspace_n_theta = n_theta
        res = run_realspace_forecast(cfg)
        harmonic_ref = res["harmonic_reference"]["sigmas"][
            "S8"
        ]  # ~const (same ell grid)
        points.append(
            {
                "n_theta": n_theta,
                "n_data_points": res["n_data_points"],
                "S8_real": round(res["sigmas"]["S8"], 6),
                "ratio": round(res["real_over_harmonic"]["S8"], 4),
                "cov_cond": res["cov_cond"],
                "components": res["components"],
            }
        )
        print(
            f"n_theta={n_theta:3d}  S8_real={res['sigmas']['S8']:.6f}  "
            f"ratio={res['real_over_harmonic']['S8']:.4f}  "
            f"cond={res['cov_cond']:.3g}  comps={res['components']}",
            flush=True,
        )
        # Write after every point so a walltime kill still leaves a usable artifact.
        points.sort(key=lambda p: p["n_theta"])
        write_doc(out, harmonic_ref, points)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
