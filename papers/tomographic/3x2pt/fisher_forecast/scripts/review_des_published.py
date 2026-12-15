#!/usr/bin/env python3
"""DES Y6-like set-up (DES lenses, 4,300 deg2) against the published Y6 results, arXiv:2601.14559 Table 4 and Appendix D:
widths for xi+-, 2x2pt, 3x2pt and the S/N after scale cuts (43 shear, 39 GGL, 86 clustering, 95 3x2pt, lens bin 2 out).
-> data/review/des_published.json"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_des as D

F = D.F
PUB = {
    "shear": (0.017, 0.0415, 43.0),
    "2x2pt": (0.023, 0.0245, None),
    "3x2pt": (0.012, 0.0255, 95.0),
    "ggl": (None, None, 39.0),
    "clustering": (None, None, 86.0),
}
orig_inv, orig_build = F.invert_cov, F.build_fisher_nongaussian
grab = {}


def inv(cov, scaled, rc):
    grab["inv"] = orig_inv(cov, scaled, rc)
    return grab["inv"]


def build(cosmo, cfg, fid_cls, tracers, pairs, masks, ells, *a, **k):
    out = orig_build(cosmo, cfg, fid_cls, tracers, pairs, masks, ells, *a, **k)
    d = np.array(
        [fid_cls[p][j] for p in pairs for j in range(len(ells)) if masks[p][j]]
    )
    grab["sn"] = float(np.sqrt(d @ grab["inv"] @ d))
    return out


F.invert_cov, F.build_fisher_nongaussian = inv, build
out = []
for cuts in ("desR", "kcut"):
    for probe in ("shear", "2x2pt", "3x2pt", "ggl", "clustering"):
        c = D.des_cfg("lens_des_maglim_5fid.json", cuts=cuts)
        c.area_deg2 = 4300.0
        p = c.probes
        p.cosmic_shear = probe in ("shear", "3x2pt")
        p.ggl = probe in ("2x2pt", "3x2pt", "ggl")
        p.clustering = probe in ("2x2pt", "3x2pt", "clustering")
        r = F.run_forecast(c)
        o = dict(
            **{
                k: r[k]
                for k in (
                    "data_fisher",
                    "cosmo_prior_fisher",
                    "nuisance_prior_sigma",
                    "all_params",
                )
            }
        )
        a, b, _ = D.marg(
            o, "lens_des_maglim_5fid.json" if p.clustering or p.ggl else None, "fair"
        )
        out.append(
            dict(
                cuts=cuts,
                probe=probe,
                S8=a,
                Omega_m=b,
                sn=grab["sn"],
                n=r["n_data_points"],
                published=PUB[probe],
            )
        )
        print(
            f"{cuts} {probe:10s} S8 {a:.4f} Om {b:.4f} S/N {grab['sn']:.0f}  published {PUB[probe]}",
            flush=True,
        )
        (D.ROOT / "data/review/des_published.json").write_text(
            json.dumps(out, indent=1)
        )
