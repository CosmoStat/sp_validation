#!/usr/bin/env python3
"""DES Y6 sources with different lens samples. Same sources, priors, covariance recipe, cuts, area.
Writes data/review/des_lenses.json."""

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import forecast as F
import numpy as np

from config import load_config


def nz(f):
    return str(ROOT / "data/nz" / f)


# Lens-redshift priors. DES: shift and stretch per MagLim bin, DES Y3 (arXiv:2105.13546 Table 2); Y6 uses
# three modes per bin with no published widths here, so Y3 stands in. LSx: none (Calum, 25 Nov 2026).
SHIFT = [0.007, 0.011, 0.006, 0.006, 0.007, 0.008]
STRETCH = [0.062, 0.093, 0.054, 0.051, 0.067, 0.073]
# per lens file: number of LSx bins, then which MagLim bins follow
MAKEUP = {
    "lens_des_maglim_5fid.json": (0, [0, 2, 3, 4, 5]),
    "lens_des_maglim_zlt055.json": (0, [0, 1]),
    "lens_des_maglim_hi.json": (0, [2, 3, 4, 5]),
    "lens_lsx_plus_des_hi.json": (5, [2, 3, 4, 5]),
    "lens_lsx_v092_5bin.json": (5, []),
    "lens_lsx_v092_10bin.json": (10, []),
    "lens_lsx_v092_10bin_plus_des_hi.json": (10, [2, 3, 4, 5]),
    "lens_lsx_v092_5bin_smear05.json": (5, []),
    "lens_lsx_v092_5bin_lowdens.json": (5, []),
}


def lens_priors(lens, mode):
    """(dz, stretch, magnification) priors per lens bin. mode: 'fair' (DES-like priors on MagLim bins only),
    'none' (no lens-redshift uncertainty anywhere), 'same' (DES-like on every bin)."""
    n, idx = MAKEUP[lens]
    dz = [0.0] * n + [SHIFT[i] for i in idx]
    st = [0.0] * n + [STRETCH[i] for i in idx]
    if mode == "none":
        dz = st = [0.0] * (n + len(idx))
    if mode == "same":
        dz = [0.008] * n + [SHIFT[i] for i in idx]
        st = [0.06] * n + [STRETCH[i] for i in idx]
    return dz, st, [1.0] * n + [0.25] * len(idx)


NG_NODES = 14


def des_cfg(lens, src="source_desy6_4bin_fixed.json", area=3650.0, cuts="kcut"):
    c = load_config(ROOT / "configs/desy6like_lcdm.yaml")
    c.area_deg2 = area
    c.samples.source.nz_file, c.samples.lens.nz_file = nz(src), nz(lens)
    c.cosmology.pk = "camb_hmcode"
    c.cosmology.logT_AGN = 7.7
    c.cosmology.Omega_m, c.cosmology.sigma8 = 0.319, 0.8387 / (0.319 / 0.3) ** 0.5
    c.cosmology.h, c.cosmology.n_s, c.cosmology.Omega_b = 0.67, 0.96, 0.049
    c.probes.clustering_cross = False
    s = c.systematics
    s.shear_calibration.prior_sigma = [0.0058, 0.0066, 0.0059, 0.0122]
    s.intrinsic_alignment.amplitude, s.intrinsic_alignment.prior_sigma = (
        0.5,
        4 / np.sqrt(12),
    )
    s.ia_eta.enabled, s.ia_eta.prior_sigma = True, 3.0
    s.lens_galaxy_bias.prior_sigma = 0.5
    s.lens_nonlinear_bias.enabled = False
    s.baryons.enabled = False
    (
        s.lens_photoz_shift.prior_sigma,
        s.lens_photoz_stretch.prior_sigma,
        s.magnification.prior_sigma,
    ) = lens_priors(lens, "same")
    s.lens_photoz_stretch.enabled = (
        True  # every lens bin carries both here; the prior set is chosen afterwards
    )
    c.covariance.model = "gaussian_ssc"
    c.covariance.ng_n_ell = NG_NODES
    c.covariance.ssc_number_counts = True
    c.covariance.scaled_inverse = True
    if cuts == "kcut":
        c.scale_cuts.model = "k_cut"
        c.scale_cuts.ell_min, c.scale_cuts.ell_max, c.fisher.n_ell_bins = (
            20.0,
            2000.0,
            36,
        )
        c.scale_cuts.ss_ell_min, c.scale_cuts.ss_ell_max = 30.0, 1500.0
        c.scale_cuts.kmax_pp, c.scale_cuts.kmax_ps = 0.2, 0.15
    else:
        c.fisher.n_ell_bins = 36
    return c


CASES = [
    ("DES sources + DES lenses (5 fid.)", "lens_des_maglim_5fid.json"),
    ("DES + DES lenses z<0.55 (bins 1,2)", "lens_des_maglim_zlt055.json"),
    ("DES + DES lenses z>0.55 (bins 3-6)", "lens_des_maglim_hi.json"),
    ("DES + LSx v0.92, 5 bins", "lens_lsx_v092_5bin.json"),
    ("DES + LSx v0.92, 10 shells", "lens_lsx_v092_10bin.json"),
    ("DES + LSx smeared 0.05(1+z)", "lens_lsx_v092_5bin_smear05.json"),
    ("DES + LSx at MagLim z<0.55 density", "lens_lsx_v092_5bin_lowdens.json"),
    ("DES + LSx 5 bins + DES lenses z>0.55", "lens_lsx_plus_des_hi.json"),
    ("DES + LSx 10 shells + DES lenses z>0.55", "lens_lsx_v092_10bin_plus_des_hi.json"),
    ("DES shear only", None),
]


def marg(o, lens, mode):
    """(sigma S8, sigma Om, cov2) from a saved case under a lens-redshift prior mode."""
    P = np.array(o["data_fisher"])
    names = o["all_params"]
    nc = len(o["cosmo_prior_fisher"])
    P[:nc, :nc] += np.array(o["cosmo_prior_fisher"])
    ns = dict(o["nuisance_prior_sigma"])
    if lens:
        dz, st, mag = lens_priors(lens, mode)
        for k, (a, b) in enumerate(zip(dz, st), 1):
            ns[f"lens_dz_{k}"], ns[f"lens_stretch_{k}"] = a, b
    keep = [i for i, n in enumerate(names) if i < nc or ns[n] > 0]
    for i in keep:
        if i >= nc:
            P[i, i] += 1 / ns[names[i]] ** 2
    C = np.linalg.inv(P[np.ix_(keep, keep)])
    return float(C[0, 0] ** 0.5), float(C[1, 1] ** 0.5), C[:2, :2]


def summarise():
    out = []
    for p in sorted((ROOT / "data/review").glob("des_case_*.json")):
        o = json.loads(p.read_text())
        row = dict(i=o["i"], name=o["name"], cuts=o["cuts"], n=o["n"])
        for mode in ("fair", "none", "same"):
            a, b, C = marg(o, o["lens"], mode)
            row[mode] = dict(
                S8=a,
                Omega_m=b,
                fom=float(1 / np.sqrt(np.linalg.det(C))),
                cov2=C.tolist(),
            )
        row.update(
            S8=row["fair"]["S8"],
            Omega_m=row["fair"]["Omega_m"],
            cov2=row["fair"]["cov2"],
            fom=row["fair"]["fom"],
        )
        out.append(row)
    out.sort(key=lambda r: (r["cuts"] != "kcut", r["i"]))
    (ROOT / "data/review/des_lenses.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    # usage: review_des.py <cuts> <case index> ...; one file per case, summary rebuilt after each
    cuts = sys.argv[1]
    for i in map(int, sys.argv[2:]):
        name, lens = CASES[i]
        c = des_cfg(lens or "lens_des_maglim_5fid.json", cuts=cuts)
        if lens is None:
            c.probes.clustering = c.probes.ggl = False
        t = time.time()
        r = F.run_forecast(c)
        keep = (
            "data_fisher",
            "cosmo_prior_fisher",
            "nuisance_prior_sigma",
            "all_params",
        )
        (ROOT / f"data/review/des_case_{cuts}_{i}.json").write_text(
            json.dumps(
                dict(
                    i=i,
                    name=name,
                    lens=lens,
                    cuts=cuts,
                    n=r["n_data_points"],
                    sec=round(time.time() - t),
                    **{k: r[k] for k in keep},
                )
            )
        )
        row = next(x for x in summarise() if x["i"] == i and x["cuts"] == cuts)
        print(
            f"{cuts:5s} {name:42s} "
            + " | ".join(
                f"{m} {row[m]['S8']:.4f}/{row[m]['Omega_m']:.4f}"
                for m in ("fair", "none", "same")
            )
            + f" {round(time.time() - t)}s",
            flush=True,
        )
