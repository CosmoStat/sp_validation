"""Mock twins of a patch catalogue: GLASS shear on its real galaxies.

A twin keeps everything about a patch catalogue
(:mod:`sp_validation.scorecard.catalogues`) except the shear: positions,
weights, PSF columns, tomographic bins and stars are the real ones; each real
calibrated shape is turned by a random angle and
a lognormal GLASS shear is composed onto it. Twins are pure E mode and carry no
PSF leakage, by construction.

One sky serves many twins. :func:`sky` draws a full-sky convergence alm for
each column of an n(z) file (four tomographic bins, then the whole sample).
:func:`paint` reads that sky at the patch's positions moved by ``n`` rotations
whose images lie far apart on the sphere (:func:`placements`), turning each
shear back into the galaxy's own frame, so each placement is an independent
stretch of the same isotropic sky seen through the patch. Each placement draws
its own noise angles and carries a pure-B Gaussian field for the B-injected
variant. :func:`compose` turns one placement into the catalogue the scorecard
measures, optionally with ``alpha * e_PSF`` and a scaled B field added.

    python -m sp_validation.mocks.twins sky --seed S --nz RELEASE/nz --cache DIR --out sky.npz
    python -m sp_validation.mocks.twins paint --patch DIR --sky sky.npz --seed S \
        --placements N --out twins.npz
    python -m sp_validation.mocks.twins paint --patch DIR --partner twins.npz --sky sky.npz \
        --seed S --out paired.npz

:func:`paint_partner` paints a second catalogue of the same tiles in step with
the first, for the paired (new − old) statistics.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

LMAX = 8192
NSIDE = 4096
POL_FACTOR = -1  # cosmo_val's: HEALPix (Q, U) = (-e1, e2), the data's convention
B_AMPLITUDE = 1e-9


def glass_config(seed, nz_path):
    """A sky at the analysis cosmology in 120 Mpc shells, one row per n(z) column."""
    from sp_validation.mocks.glass import GlassMockConfig

    return GlassMockConfig(
        nside=NSIDE,
        harmonic_lmax=LMAX,
        seed=seed,
        dx=120.0,
        zmax=3.0,
        limber=True,
        nbins=5,
        nz_path=str(nz_path),
    )


def sky_nz(nz_dir, path):
    """A release ``nz/`` directory as one file: z, bins 1-4, the whole sample."""
    tomo = np.loadtxt(Path(nz_dir) / "nz_tomo.txt")
    allz = np.loadtxt(Path(nz_dir) / "nz_nontomo.txt")
    np.savetxt(path, np.column_stack([tomo, allz[:, 1]]))
    return path


def sky(seed, nz_dir, cache, out, threads):
    """Convergence alm of the four bins and the whole sample of a release
    n(z) for one seed, saved as ``alm`` (5, nalm)."""
    import healpy as hp

    from sp_validation.mocks.painted import draw_convergence, prepare_lensing_spectra

    start = time.perf_counter()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = glass_config(seed, sky_nz(nz_dir, out.with_suffix(".nz.txt")))
    pars, shells, spectra, cache_file = prepare_lensing_spectra(
        config, Path(cache), workers=threads
    )
    kappa = draw_convergence(config, pars, shells, spectra)
    alm = np.array([hp.map2alm(k, lmax=LMAX, pol=False, iter=3) for k in kappa])
    del kappa
    temporary = out.with_name(f".{out.name}")
    np.savez(
        temporary,
        alm=alm,
        realization_kk=np.array([hp.alm2cl(a) for a in alm]),
        theory_kk=np.array([spectra["cl_kk"][i, i] for i in range(len(alm))]),
    )
    temporary.replace(out)
    meta = dict(
        seed=seed,
        cache=str(cache_file),
        solver_residual=float(spectra["solver_residual"]),
        seconds=time.perf_counter() - start,
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)


def placements(ra, dec, n, seed, gap=10.0):
    """``n`` rotations whose images of the patch are at least ``gap`` degrees apart.

    The patch is the cap around its mean direction that holds every galaxy;
    rotations are drawn uniformly and kept when the rotated cap clears every
    cap kept before it. Returns the rotations and the cap radius in degrees.
    """
    from scipy.spatial.transform import Rotation

    from sp_validation.mocks.painted import _unit_vectors

    vec, _, _ = _unit_vectors(ra, dec)
    centre = vec.mean(0)
    centre /= np.linalg.norm(centre)
    radius = np.degrees(np.arccos(np.clip(vec @ centre, -1, 1)).max())
    min_sep = np.radians(2 * radius + gap)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(7,)))
    kept, centres = [], []
    for _ in range(100_000):
        rotation = Rotation.random(random_state=rng).as_matrix()
        c = rotation @ centre
        if all(np.arccos(np.clip(c @ o, -1, 1)) >= min_sep for o in centres):
            kept.append(rotation)
            centres.append(c)
            if len(kept) == n:
                return np.array(kept), radius
    raise ValueError(f"Only {len(kept)} placements of radius {radius:.1f} deg fit")


def rotated(ra, dec, rotations):
    """Positions moved by each rotation, concatenated, with the spin-2 factor
    ``exp(-2iψ)`` that turns a shear there back into each galaxy's frame."""
    from sp_validation.mocks.painted import rotate_positions

    moved = [rotate_positions(ra, dec, r) for r in rotations]
    return (
        np.concatenate([m[0] for m in moved]),
        np.concatenate([m[1] for m in moved]),
        np.exp(-2j * np.concatenate([m[2] for m in moved])),
    )


def shear_at(alm, rows, ra, dec, turn, threads):
    """Complex shear (HEALPix convention, galaxy frame) of sky row ``rows[i]``
    at each rotated position: one synthesis per row."""
    from sp_validation.mocks.painted import evaluate_alm, shear_alm

    gamma = np.zeros(len(rows), complex)
    for r in np.unique(rows):
        pick = rows == r
        elm = shear_alm(alm[r])
        g = evaluate_alm(
            np.stack([elm, np.zeros_like(elm)]), ra[pick], dec[pick], nthreads=threads
        )
        gamma[pick] = (g[0] + 1j * g[1]) * turn[pick]
    return gamma


def sky_rows(tom):
    """Row of the sky each galaxy reads: its bin's, or the whole sample's (row 4)
    for galaxies without a bin (0)."""
    return np.where(tom > 0, tom - 1, 4)


def load_patch(patch):
    import pandas as pd

    return pd.read_parquet(Path(patch) / "galaxies.parquet")


def painted(gal, rotations, sky_file, seed, threads):
    """The sky's shear and the B field of sky ``seed`` at the galaxies of
    ``gal`` moved by each rotation, in each galaxy's frame and catalogue
    convention, as complex ``(placement, galaxy)`` arrays."""
    from sp_validation.mocks.painted import evaluate_alm

    n, size = len(rotations), len(gal)
    ra_r, dec_r, turn = rotated(
        gal["RA"].to_numpy(float), gal["Dec"].to_numpy(float), rotations
    )
    with np.load(sky_file) as saved:
        alm = saved["alm"]
    gamma = shear_at(
        alm,
        np.tile(sky_rows(gal["TOM_BIN_ID"].to_numpy(int)), n),
        ra_r,
        dec_r,
        turn,
        threads,
    )
    del alm
    b_alm = draw_b(seed)
    b = evaluate_alm(
        np.stack([np.zeros_like(b_alm), b_alm]), ra_r, dec_r, nthreads=threads
    )
    b = (b[0] + 1j * b[1]) * turn

    def convention(z):
        return -(z.real + 1j * POL_FACTOR * z.imag).reshape(n, size)

    return convention(gamma), convention(b)


def save_twins(out, shear, b, phi, rotations, patch):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}")
    np.savez(
        temporary,
        s1=shear.real.astype(np.float32),
        s2=shear.imag.astype(np.float32),
        b1=b.real.astype(np.float32),
        b2=b.imag.astype(np.float32),
        phi=phi.astype(np.float32),
        rotations=rotations,
        b_amplitude=B_AMPLITUDE,
        patch=str(patch),
    )
    temporary.replace(out)


def paint(patch, sky_file, seed, n, out, threads):
    """Shear, noise angles and a B field of ``n`` placements on one sky.

    Saves float32 ``(placement, galaxy)`` arrays: the sky's shear ``s1, s2``
    and the B field ``b1, b2`` in catalogue convention, and the noise angle
    ``phi`` that turns each galaxy's real calibrated shape (:func:`compose`).
    """
    start = time.perf_counter()
    gal = load_patch(patch)
    rotations, radius = placements(
        gal["RA"].to_numpy(float), gal["Dec"].to_numpy(float), n, seed
    )
    shear, b = painted(gal, rotations, sky_file, seed, threads)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    save_twins(out, shear, b, rng.uniform(0, np.pi, (n, len(gal))), rotations, patch)
    print(
        f"[{time.perf_counter() - start:6.0f}s] {n} twins of {len(gal)} galaxies, "
        f"patch radius {radius:.2f} deg",
        flush=True,
    )


def paint_partner(patch, partner, sky_file, seed, out, threads):
    """Twins of catalogue ``patch`` paired with the painted twins ``partner``
    of another catalogue of the same tiles, for paired statistics.

    The placements are the partner's. A galaxy both catalogues hold (same
    ``OBJECT_ID``) takes the partner's shear, B field and noise angle, so its
    two shapes are turned together and see one sky, and their difference
    keeps the noise correlation the data have; the others are painted at
    their own positions and turned by their own angles.
    """
    start = time.perf_counter()
    gal = load_patch(patch)
    with np.load(partner) as saved:
        rotations, other = saved["rotations"], str(saved["patch"])
        tw = {k: saved[k] for k in ("s1", "s2", "b1", "b2", "phi")}
    n = len(rotations)
    shear, b = painted(gal, rotations, sky_file, seed, threads)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    phi = rng.uniform(0, np.pi, (n, len(gal)))
    ids = load_patch(other)["OBJECT_ID"].to_numpy()
    own = gal["OBJECT_ID"].to_numpy()
    order = np.argsort(ids)
    pos = np.clip(np.searchsorted(ids, own, sorter=order), 0, len(ids) - 1)
    j = order[pos]
    hit = (own >= 0) & (ids[j] == own)
    j = j[hit]
    shear[:, hit] = tw["s1"][:, j] + 1j * tw["s2"][:, j]
    b[:, hit] = tw["b1"][:, j] + 1j * tw["b2"][:, j]
    phi[:, hit] = tw["phi"][:, j]
    save_twins(out, shear, b, phi, rotations, patch)
    print(
        f"[{time.perf_counter() - start:6.0f}s] {n} twins of {len(gal)} galaxies paired with "
        f"{partner} on {hit.sum()} shared",
        flush=True,
    )


def draw_b(seed):
    """The pure-B field's alm for sky ``seed``: ``B_AMPLITUDE exp[-(l/2000)^2]``."""
    from sp_validation.mocks.painted import b_mode_cl, draw_b_mode_alm

    return draw_b_mode_alm(b_mode_cl(LMAX, B_AMPLITUDE), seed + 100_000)


def compose(gal, twin, k, alpha=0.0, b_scale=0.0):
    """The patch catalogue of placement ``k``, shapes replaced by its twin's.

    Each galaxy's real calibrated ``e`` and ``g`` are turned by the same
    angle and composed with the sky's shear, ``(s + n) / (1 + conj(s) n)``; then
    ``alpha * e_PSF`` and ``b_scale`` times the B field are added (``b_scale``
    scales the amplitude, C_BB its square). ``g`` keeps the catalogue's
    convention: each bin's weighted mean removed.
    """
    s = twin["s1"][k] + 1j * twin["s2"][k].astype(float)
    turn = np.exp(2j * twin["phi"][k].astype(float))
    added = alpha * (gal["e1_PSF"].to_numpy() + 1j * gal["e2_PSF"].to_numpy())
    added = added + b_scale * (twin["b1"][k] + 1j * twin["b2"][k].astype(float))
    out = gal.copy()
    w, tom = gal["w"].to_numpy(), gal["TOM_BIN_ID"].to_numpy()
    for name in ("e", "g"):
        noise = (gal[f"{name}1"].to_numpy() + 1j * gal[f"{name}2"].to_numpy()) * turn
        shape = (s + noise) / (1 + np.conj(s) * noise) + added
        if name == "g":
            for b in np.unique(tom):
                sel = tom == b
                shape[sel] -= np.average(shape[sel], weights=w[sel])
        out[f"{name}1"], out[f"{name}2"] = shape.real, shape.imag
    return out


def load_twin(path):
    with np.load(path) as saved:
        return {k: saved[k] for k in ("s1", "s2", "b1", "b2", "phi")}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sky")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--nz", required=True, help="release nz/ directory")
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("paint")
    p.add_argument("--patch", required=True)
    p.add_argument("--sky", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--placements", type=int, default=40)
    p.add_argument(
        "--partner",
        help="painted twins of another catalogue of the same tiles to pair with",
    )
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    if args.command == "sky":
        sky(args.seed, args.nz, args.cache, args.out, threads)
    elif args.partner:
        paint_partner(args.patch, args.partner, args.sky, args.seed, args.out, threads)
    else:
        paint(args.patch, args.sky, args.seed, args.placements, args.out, threads)


if __name__ == "__main__":
    main()
