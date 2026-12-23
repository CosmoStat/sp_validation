#!/usr/bin/env python3
"""Compute the fiducial 3x2pt data vectors (and their scale cuts) for the wiki.

For a curated set of forecasts (the comparison-table rows) this evaluates the
fiducial angular power spectra C_ell for every tracer pair the forecast uses,
on a wide *display* ell grid, and records the per-pair scale cut (the global
ell_min and the per-pair ell_max the Fisher core actually applies). The output
is a single committed JSON (data/data_vectors.json) the wiki's "Data vectors"
page renders with Plotly — the kept window in colour, the cut tails greyed.

This is the ONLY data-vector producer that needs the science stack (pyccl); it
reuses forecast.py's tracer/Cl/scale-cut machinery so the curves and cuts are
bit-for-bit the ones the forecasts fit. Run it on a compute node like main.py:

  SCI=/softs/intelpython/intelpython3-2025.0.0_71/bin/python
  srun --ntasks=1 --cpus-per-task=4 --time=00:15:00 --mem=8G \
    env PYTHONPATH=src $SCI scripts/build_data_vectors.py

Then regenerate the wiki data: python3 scripts/build_wiki_data.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import forecast as fc
import numpy as np
from nz import load_nz

from config import load_config

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "data_vectors.json"

# Curated forecasts — the comparison-table rows. The fiducial data vector depends
# only on the cosmology, n(z), enabled probes and scale cuts (not on the Fisher
# parameter set, systematics priors or covariance), so the LCDM configs stand in
# for their w0waCDM twins. (key, config, label).
FORECASTS = [
    ("unions_4lens", "configs/lcdm_no_prior.yaml", "UNIONS 3×2pt — 4 lens bins"),
    ("unions_1lens", "configs/unions1bin_lcdm.yaml", "UNIONS 3×2pt — 1 lens bin"),
    ("unions_6lens", "configs/lcdm_lens6_no_prior.yaml", "UNIONS 3×2pt — 6 lens bins"),
    ("desy6like", "configs/desy6like_lcdm.yaml", "DES-Y6-like 3×2pt"),
    ("kidslike", "configs/kidslike_lcdm.yaml", "KiDS-Legacy-like cosmic shear"),
]

# Wide display ell grid (independent of the per-forecast analysis bands) so the
# greyed scale-cut tails are visible on both sides of each pair's kept window.
DISPLAY_ELL = np.geomspace(2.0, 1.0e4, 160)

FAMILY_NAME = {"pp": "clustering", "ps": "ggl", "ss": "cosmic_shear"}


def sigfig(x: float, n: int = 5) -> float:
    """Round to n significant figures (C_ell span many orders of magnitude)."""
    if x == 0 or not math.isfinite(x):
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (n - 1))


def bin_label(tracers, ordinals, idx: int) -> str:
    tag = "L" if tracers[idx].kind == "lens" else "S"
    return f"{tag}{ordinals[idx] + 1}"


def data_vectors_for(config_path: str) -> dict:
    cfg = load_config(config_path)
    z = np.linspace(0.001, 2.5, cfg.fisher.z_samples)
    src_table = load_nz(cfg.source.nz_file)
    lens_table = load_nz(cfg.lens.nz_file)
    lens_nz0 = fc.interp_bins(lens_table, z)
    src_nz0 = fc.interp_bins(src_table, z)

    ia_fid = (
        cfg.systematics.intrinsic_alignment.amplitude
        if cfg.systematics.intrinsic_alignment.enabled
        else 0.0
    )
    fid = fc.build_cosmology(cfg)
    tracers = fc.make_tracers(
        fid, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
    )
    pairs = fc.data_pairs(tracers, cfg)
    ordinals = fc.tracer_ordinals(tracers)

    ells = DISPLAY_ELL
    cls = fc.compute_cls(fid, tracers, ells)

    out_pairs = []
    for i, j in pairs:
        family = fc.pair_probe_type(tracers, (i, j))
        ell_max = fc.pair_ell_max(fid, cfg, tracers, (i, j))
        cl = cls[(i, j)] if i <= j else cls[(j, i)]
        # lens always listed first for GGL labels (lens x source)
        a, b = (i, j)
        if family == "ps" and tracers[a].kind != "lens":
            a, b = b, a
        out_pairs.append(
            {
                "family": FAMILY_NAME[family],
                "label": f"{bin_label(tracers, ordinals, a)}×{bin_label(tracers, ordinals, b)}",
                "cl": [sigfig(float(v)) for v in cl],
                "ell_max": round(float(ell_max), 1),
            }
        )

    return {
        "config": config_path,
        "name": cfg.name,
        "ell_min": float(cfg.scale_cuts.ell_min),
        "ell_max_global": float(cfg.scale_cuts.ell_max),
        "scale_cut_model": cfg.scale_cuts.model,
        "probes": {
            "clustering": cfg.probes.clustering,
            "ggl": cfg.probes.ggl,
            "cosmic_shear": cfg.probes.cosmic_shear,
        },
        "n_source_bins": len(src_table.bins),
        "n_lens_bins": len(lens_table.bins),
        "rmin": {
            "pp": cfg.scale_cuts.rmin_pp_mpc_h,
            "ps": cfg.scale_cuts.rmin_ps_mpc_h,
            "ss": cfg.scale_cuts.rmin_ss_mpc_h,
        },
        "pairs": out_pairs,
    }


def main() -> None:
    forecasts = []
    for key, config, label in FORECASTS:
        path = ROOT / config
        if not path.exists():
            print(f"skip {key}: missing {config}")
            continue
        dv = data_vectors_for(str(path))
        dv["key"] = key
        dv["label"] = label
        forecasts.append(dv)
        print(
            f"{key}: {len(dv['pairs'])} pairs, ell_min={dv['ell_min']:.0f}, "
            f"probes={[k for k, v in dv['probes'].items() if v]}"
        )

    payload = {"ell": [round(float(v), 2) for v in DISPLAY_ELL], "forecasts": forecasts}
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
