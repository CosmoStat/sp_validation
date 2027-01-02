#!/usr/bin/env python3
"""UNIONS + DES Y6 shapes, both with LSx v0.92 lenses (no lens-redshift parameters), disjoint sky.
usage: review_combine.py tune | run <case> | sum      -> data/review/comb_*.json
One cosmology for both: S8, Omega_m, h, n_s, Omega_b, logT_AGN free (Cail's priors), m_nu = 0.06 fixed.
IA, shear m, source dz are separate per survey; lens bias and magnification separate, or shared (same galaxies) as a variant."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_des as D
import review_ladder as L

F = L.F
ROOT = L.ROOT
OUT = ROOT / "data/review"
COSMO = ["S8", "Omega_m", "h", "n_s", "Omega_b", "logT_AGN"]


def same_cosmology(c):
    for k, v in L.COSMO_TRUTH.items():
        setattr(c.cosmology, k, v)
    c.cosmology.pk, c.cosmology.logT_AGN = "camb_hmcode", 7.8
    c.fisher.parameters = list(COSMO)
    c.systematics.baryons.enabled = False
    c.covariance.ng_n_ell, c.covariance.scaled_inverse = 14, True
    c.systematics.lens_photoz_shift.enabled = (
        c.systematics.lens_photoz_stretch.enabled
    ) = False
    return c


def unions(lens="lens_lsx_v092_5bin.json", probe="3x2pt"):
    c = L.base("3x2pt")
    for _, f in L.STEPS:
        f(c)
    c.samples.lens.nz_file = L.nz(lens)
    if probe == "shear":
        c.probes.clustering = c.probes.ggl = False
    return same_cosmology(c)


def cuts_matched():
    return json.loads((OUT / "comb_cuts.json").read_text())


def des(lens, probe="3x2pt", matched=False, area=3650.0):
    c = D.des_cfg(lens)
    c.area_deg2 = area
    s = c.systematics
    s.lens_photoz_shift.enabled = s.lens_photoz_stretch.enabled = False
    if probe == "shear":
        c.probes.clustering = c.probes.ggl = False
    c = same_cosmology(c)
    if matched:
        for k, v in cuts_matched().items():
            setattr(c.scale_cuts, k, v)
    return c


def sn(c, probe):
    p = c.probes
    p.cosmic_shear, p.ggl, p.clustering = (
        probe == "shear",
        probe == "ggl",
        probe == "clustering",
    )
    c.fisher.parameters = ["S8"]
    grab = {}
    oi, ob = F.invert_cov, F.build_fisher_nongaussian

    def inv(cov, sc, rc):
        grab["inv"] = oi(cov, sc, rc)
        return grab["inv"]

    def build(cosmo, cfg, fid, tr, pairs, masks, ells, *a, **k):
        out = ob(cosmo, cfg, fid, tr, pairs, masks, ells, *a, **k)
        d = np.array(
            [fid[q][j] for q in pairs for j in range(len(ells)) if masks[q][j]]
        )
        grab["sn"] = float(np.sqrt(d @ grab["inv"] @ d))
        return out

    F.invert_cov, F.build_fisher_nongaussian = inv, build
    try:
        F.run_forecast(c)
    finally:
        F.invert_cov, F.build_fisher_nongaussian = oi, ob
    return grab["sn"]


def tune():
    """Set DES's cuts to its published S/N after cuts (43 shear, 86 clustering, 39 GGL), 4,300 deg2, DES lenses."""

    def base():
        return des("lens_des_maglim_5fid.json", area=4300.0)

    out = {}
    for probe, key, target, lo, hi in (
        ("shear", "ss_ell_max", 43.0, 200.0, 1500.0),
        ("clustering", "kmax_pp", 86.0, 0.03, 0.2),
        ("ggl", "kmax_ps", 39.0, 0.03, 0.15),
    ):
        for _ in range(9):
            mid = np.sqrt(lo * hi)
            c = base()
            setattr(c.scale_cuts, key, mid)
            v = sn(c, probe)
            lo, hi = (mid, hi) if v < target else (lo, mid)
        out[key] = float(np.sqrt(lo * hi))
        print(probe, key, out[key], "S/N", v, flush=True)
    (OUT / "comb_cuts.json").write_text(json.dumps(out, indent=1))


CASES = {
    "U_lsx": lambda: unions(),
    "U_lsxhi": lambda: unions("lens_lsx_plus_des_hi.json"),
    "U_lsxlrg": lambda: unions("lens_lsx5_plus_lrg_hi.json"),
    "U_shear": lambda: unions(probe="shear"),
    "D_lsx": lambda: des("lens_lsx_v092_5bin.json"),
    "D_lsx_m": lambda: des("lens_lsx_v092_5bin.json", matched=True),
    "D_lsxhi": lambda: des("lens_lsx_plus_des_hi.json"),
    "D_lsxhi_m": lambda: des("lens_lsx_plus_des_hi.json", matched=True),
    "D_des": lambda: des("lens_des_maglim_5fid.json"),
    "D_des_m": lambda: des("lens_des_maglim_5fid.json", matched=True),
    "D_shear": lambda: des("lens_lsx_v092_5bin.json", probe="shear"),
    "D_shear_m": lambda: des("lens_lsx_v092_5bin.json", probe="shear", matched=True),
}


def run(case):
    t = time.time()
    r = F.run_forecast(CASES[case]())
    keep = ("data_fisher", "nuisance_prior_sigma", "all_params", "n_data_points")
    (OUT / f"comb_{case}.json").write_text(
        json.dumps({k: r[k] for k in keep} | {"sec": round(time.time() - t)})
    )
    print(case, round(time.time() - t), "s", flush=True)


def combine(cases, shared_lens=False):
    """Add data Fishers; cosmology shared, nuisances per survey (or the LSx bias/magnification shared)."""
    names, blocks, pri = list(COSMO), [], {}
    for c in cases:
        o = json.loads((OUT / f"comb_{c}.json").read_text())
        tag = c[0]
        lab = [
            n
            if n in COSMO
            else (
                f"LSx_{n}"
                if shared_lens
                and n[:9] in ("lens_bias", "lens_mag_")
                and int(n.split("_")[-1]) <= 5
                else f"{tag}_{n}"
            )
            for n in o["all_params"]
        ]
        for n, lbl in zip(o["all_params"], lab):
            if lbl not in names:
                names.append(lbl)
            if n not in COSMO:
                pri[lbl] = o["nuisance_prior_sigma"][n]
        blocks.append((lab, np.array(o["data_fisher"])))
    M = np.zeros((len(names),) * 2)
    for lab, P in blocks:
        ix = [names.index(lbl) for lbl in lab]
        M[np.ix_(ix, ix)] += P
    cfg = unions()
    cp = F.prior_fisher(cfg, COSMO)
    M[: len(COSMO), : len(COSMO)] += cp
    for lbl, s in pri.items():
        M[names.index(lbl), names.index(lbl)] += 1 / s**2
    d = np.sqrt(np.diag(M))
    C = np.linalg.inv(M / np.outer(d, d)) / np.outer(d, d)
    return float(C[0, 0] ** 0.5), float(C[1, 1] ** 0.5), C[:2, :2].tolist()


SETS = [
    ("UNIONS shear only", ["U_shear"]),
    ("UNIONS + LSx", ["U_lsx"]),
    ("UNIONS + LSx + DES-like z>0.55", ["U_lsxhi"]),
    ("UNIONS + LSx + LRG-like z 0.6-1.1", ["U_lsxlrg"]),
    ("DES shear only", ["D_shear"]),
    ("DES + its own lenses", ["D_des"]),
    ("DES + LSx", ["D_lsx"]),
    ("DES + LSx + DES z>0.55", ["D_lsxhi"]),
    ("UNIONS shear + DES shear", ["U_shear", "D_shear"]),
    ("UNIONS+LSx + DES+LSx", ["U_lsx", "D_lsx"]),
    ("UNIONS+LSx + DES own lenses", ["U_lsx", "D_des"]),
    ("UNIONS+LSx + DES+LSx+DES z>0.55", ["U_lsx", "D_lsxhi"]),
]
# Tying the LSx bias between the surveys changes the widths by 0.2% at most (exact constraint), so it is not run.


def summ():
    out = []
    for m in ("", "_m"):
        for name, cs, *sh in SETS:
            cs = (
                [c + m if (c[0] == "D" and c != "D_des" + m) else c for c in cs]
                if m
                else cs
            )
            if any(not (OUT / f"comb_{c}.json").exists() for c in cs):
                print("missing", cs)
                continue
            a, b, C = combine(cs, bool(sh))
            out.append(dict(name=name, matched=bool(m), S8=a, Omega_m=b, cov2=C))
            print(
                f"{'matched' if m else 'our cuts':9s} {name:52s} {a:.4f} / {b:.4f}",
                flush=True,
            )
    (OUT / "combine.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"tune": tune, "sum": summ, "run": lambda: [run(c) for c in sys.argv[2:]]}[
        sys.argv[1]
    ]()
