"""One release-matched GLASS mock: draw the sky, shear the release's galaxies, measure.

    python mock.py <seed> [--noise-only] [--threads N] [--catalogue out.h5]

The sky is sp_validation.mocks.painted's lognormal GLASS sky for the release's
four n(z). Its shear is evaluated at each galaxy's position (no pixel window)
and composed with the galaxy's calibrated |e| at a random angle; weights are the
release's. Each bin's weighted mean shear is subtracted, as cosmo_val does, and
ξ± on both angular grids and the pseudo-Cl of all ten pairs go to
vectors/<seed>.npz. COSEBIs and pure E/B are fixed linear maps of the fine ξ±
and are applied by pack.py.
"""

import argparse
import time

import numpy as np
from settings import (
    BINS,
    GRIDS,
    PAIRS,
    ROOT,
    glass_config,
    namaster_field,
    treecorr_config,
)

parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int)
parser.add_argument("--noise-only", action="store_true")
parser.add_argument("--threads", type=int, default=192)
parser.add_argument("--catalogue", help="also write the mock catalogue (HDF5)")
args = parser.parse_args()

import healpy as hp  # noqa: E402
import pymaster as nmt  # noqa: E402
import treecorr  # noqa: E402

from sp_validation.correlation import process_gg  # noqa: E402
from sp_validation.mocks.painted import (  # noqa: E402
    draw_convergence,
    evaluate_alm,
    paint_shear,
    prepare_lensing_spectra,
    shear_alm,
)

start = time.perf_counter()


def log(message):
    print(f"[{time.perf_counter() - start:7.1f}s] {message}", flush=True)


result = {}
if not args.noise_only:
    config = glass_config(args.seed)
    pars, shells, spectra, _ = prepare_lensing_spectra(config, ROOT / "cache")
    log("spectra")
    kappa = draw_convergence(config, pars, shells, spectra)
    log("sky")
    alms = [hp.map2alm(k, lmax=config.lmax, pol=False, iter=3) for k in kappa]
    del kappa
    result["sky_cl_kk"] = [hp.alm2cl(alms[a - 1], alms[b - 1]) for a, b in PAIRS]
    log("alm")

rng = np.random.default_rng(np.random.SeedSequence(args.seed, spawn_key=(1,)))
cats, shear, trees = {}, {}, {}
for b in BINS:
    cat = cats[b] = np.load(ROOT / f"geometry/bin{b}.npy")
    if args.noise_only:
        signal = np.zeros((3, len(cat)))
    else:
        alm = alms[b - 1]
        elm = shear_alm(alm)
        gamma = evaluate_alm(
            [elm, np.zeros_like(elm)], cat["ra"], cat["dec"], nthreads=args.threads
        )
        signal = np.vstack([np.zeros(len(cat)), gamma])
    painted = paint_shear(cat["abs_e"], np.zeros(len(cat)), signal, rng)
    e = np.array([painted["e1"], painted["e2"]])
    del painted, signal
    shear[b] = e - np.average(e, axis=1, weights=cat["w"])[:, None]
    trees[b] = treecorr.Catalog(
        ra=cat["ra"],
        dec=cat["dec"],
        w=cat["w"],
        g1=shear[b][0],
        g2=shear[b][1],
        ra_units="degrees",
        dec_units="degrees",
    )
    log(f"painted bin {b}: {len(cat)} galaxies")

if args.catalogue:
    import h5py

    columns = {"RA": "ra", "Dec": "dec", "w_des": "w"}
    with h5py.File(args.catalogue, "w") as dst:
        for name, key in columns.items():
            dst[f"data/{name}"] = np.concatenate([cats[b][key] for b in BINS])
        for i in (0, 1):
            values = np.concatenate([shear[b][i] for b in BINS])
            dst[f"data/e{i + 1}"] = values
            dst[f"data/e{i + 1}_PSF"] = np.zeros_like(values)
        dst["data/TOM_BIN_ID"] = np.repeat(BINS, [len(cats[b]) for b in BINS])
    log("catalogue written")

fields = {b: namaster_field(cats[b], *shear[b]) for b in BINS}
cls = []
for a, b in PAIRS:
    workspace = nmt.NmtWorkspace.from_file(
        str(ROOT / f"geometry/workspace_{a}_{b}.fits")
    )
    cls.append(workspace.decouple_cell(nmt.compute_coupled_cell(fields[a], fields[b])))
result["cl"] = cls
del fields, cats, shear
log("pseudo-Cl")

for grid in GRIDS:
    measured = []
    for a, b in PAIRS:
        gg = process_gg(
            treecorr_config(grid, args.threads), trees[a], trees[b] if a != b else None
        )
        measured.append(gg)
        log(f"{grid} xi {a}{b}")
    for key in ("xip", "xim", "meanr", "weight", "npairs"):
        result[f"{grid}_{key}"] = [getattr(gg, key) for gg in measured]

out = ROOT / ("noise" if args.noise_only else "vectors")
out.mkdir(exist_ok=True)
temporary = out / f".{args.seed:05d}.npz"
np.savez(temporary, **result)
temporary.replace(out / f"{args.seed:05d}.npz")
log("done")
