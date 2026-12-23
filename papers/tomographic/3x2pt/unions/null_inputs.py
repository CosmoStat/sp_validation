"""The star catalogue and the source properties that the UNIONS null tests read
(:mod:`sp_validation.null_tests_3x2pt`), from a v2 release.

    python null_inputs.py stars RELEASE --sources S --out stars.npz
    python null_inputs.py rows RELEASE --snapshot SNAP --out ROWS [--workers N]
    python null_inputs.py properties RELEASE --sources S --rows ROWS --out properties.npz

``S`` is the release's tomographic sample as ``python -m
sp_validation.mocks.threextwopt sources`` writes it; every output is in its row
order. Nothing here correlates two galaxies' shears: the outputs are tables, and
their checks are means and counts.

``stars`` keeps the reserve stars with both shape fits good, outside the manual
mask, with star and PSF sizes within 30% of each other (the rest are cosmic
rays), in the sources' footprint, off the CCDs whose PSF model is not used
(``psf_ccds_run1.csv``) and off exposures sharper than 0.55 arcsec, whose stars
share a PSF residual that the galaxies hardly carry. Their weight is the sources' weight
over the number of stars in each pixel of nside 128, so that the stars sample the
sky as the sources do.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
SELECTION = ROOT / "config/calibration/mask_v2.0.yaml"
SHARP = 0.55  # arcsec, the FWHM of an exposure's mean PSF
SIZE_RESIDUAL = 0.3


def fwhm(T):
    """FWHM of a Gaussian of area ``T = 2 sigma^2``."""
    return np.sqrt(4 * np.log(2) * np.maximum(T, 0))


def stars(release, sources, out):
    from shear_psf_leakage.rho_tau_cov import star_sky_weights

    from sp_validation import ccds, io, masks

    s = io.read_catalogue(
        release / "catalogs/stars",
        columns=["RA", "DEC", "EXPOSURE", "CCD_NB"]
        + [f"HSM_{k}_{o}" for k in ("G1", "G2", "T", "FLAG") for o in ("PSF", "STAR")],
    )
    flow = [("all", len(s))]

    def cut(name, keep):
        nonlocal s
        s = s[np.asarray(keep)]
        flow.append((name, len(s)))

    cut("both fits good", (s["HSM_FLAG_PSF"] == 0) & (s["HSM_FLAG_STAR"] == 0))
    selection = yaml.safe_load(SELECTION.read_text())
    cut(
        "outside the manual mask",
        masks.catalogue_selection(
            selection, s, cuts=["MASK_8_Manual"], ra_col="RA", dec_col="DEC"
        ),
    )
    # an exposure's seeing is that of all its stars, before the cuts below
    _, exposure = np.unique(s["EXPOSURE"], return_inverse=True)
    seeing = fwhm(
        np.bincount(exposure, s["HSM_T_PSF"]) / np.bincount(exposure)
    )[exposure]
    sharp = np.unique(s["EXPOSURE"][seeing < SHARP])
    cut("exposure not sharper than 0.55 arcsec", seeing >= SHARP)
    cut("PSF model used", ~ccds.on_list(s, ccds.read(ccds.RUN1)))
    residual = np.abs(1 - s["HSM_T_PSF"] / s["HSM_T_STAR"])
    cut("star and PSF sizes agree", residual < SIZE_RESIDUAL)
    footprint = hp.read_map(release / "masks/footprint-tomo-nside4096-ring.fits")
    pix = hp.ang2pix(hp.npix2nside(len(footprint)), s["RA"], s["DEC"], lonlat=True)
    cut("in the sources' footprint", footprint[pix] > 0)
    w = star_sky_weights(
        sources["ra"], sources["dec"], sources["w"], s["RA"], s["DEC"], nside=128
    )
    np.savez(
        out,
        ra=s["RA"],
        dec=s["DEC"],
        e1=s["HSM_G1_PSF"],
        e2=s["HSM_G2_PSF"],
        de1=s["HSM_G1_STAR"] - s["HSM_G1_PSF"],
        de2=s["HSM_G2_STAR"] - s["HSM_G2_PSF"],
        w=w,
    )
    report = dict(
        cut_flow=dict(flow),
        sharp_exposures=len(sharp),
        effective_stars=float(w.sum() ** 2 / (w**2).sum()),
        weight_quantiles=np.quantile(w, [0, 0.01, 0.5, 0.99, 1]).tolist(),
        **{
            f"mean_{k}": float(np.average(v, weights=w))
            for k, v in np.load(out).items()
            if k[-2:] in ("e1", "e2")
        },
    )
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return sharp


# ---- one pass over the release: every galaxy any metacal image selects -------- #
_state = {}


def _start(release, tiles):
    from sp_validation import io, masks, response

    # v2.0.0 keeps the galaxies of the CCDs whose PSF model is not used
    selection = masks.without_cut(
        yaml.safe_load(SELECTION.read_text()), "MASK_PSF_CCD"
    )
    arrays = np.load(release / "provenance/nz_calibration_arrays.npz")
    recipe = yaml.safe_load((release / "provenance/nz_recipe.yaml").read_text())
    _state.update(
        catalogue=io.Catalogue(release / "catalogs/comprehensive"),
        calibrated=io.Catalogue(release / "catalogs/calibrated"),
        selection=selection,
        weighting=response.Weighting.from_config(selection["metacal"]),
        table=response.read_table(release / "catalogs/des_weights.fits"),
        tiles=tiles,
        model=dict(np.load(release / "provenance/nz_som_model.npz")),
        gold=arrays["gold"],
        offset=recipe["z2_offset"],
        spectra=np.sort(np.load(release / "provenance/nz_calibrators.npz")["object_id"]),
    )


def _object(rows):
    from sp_validation.sample.pipeline import tile_key

    return tile_key(rows["TILE_ID"]) * 1_000_000 + np.asarray(rows["NUMBER"])


def _pixel(job):
    """The rows of one pixel: the galaxies in a tomographic bin that any metacal
    image selects, the calibration spectra's objects, and where the release's
    sources are among the former."""
    from sp_validation import response
    from sp_validation.assembly.object_id import object_ids
    from sp_validation.nz import calibration as nz
    from sp_validation.nz.inputs import photometry_columns, row_photometry
    from sp_validation.sample import pipeline

    pixel, out = job
    names = _state["catalogue"].whole.dtype.names
    data = _state["catalogue"].chunks[pixel].to_structured(
        sorted(
            {
                *pipeline.source_columns(_state["selection"], names),
                *photometry_columns(names),
                "NGMIX_T_PSF_ORIG_NOSHEAR",
                "MAG_LIM_r",
            }
        )
    )
    keep = pipeline.preselect(data, _state["selection"], _state["tiles"])[1][-1]
    mag, photoz = row_photometry(data)
    prelim, cell, _ = nz.source_groups(
        mag, photoz, np.ones(len(photoz)), _state["model"], offset=_state["offset"]
    )
    group = np.where(cell >= 0, _state["model"]["group_map"][np.maximum(cell, 0)], -1)
    tom = nz.tom_bin_ids(prelim, group, _state["gold"])

    weighting, table = _state["weighting"], _state["table"]
    branches = [weighting.branch(data, b) for b in response.BRANCHES]
    chosen = np.array([keep & response.select(c, weighting.cuts) for c in branches])

    def columns(rows):
        c = {
            k: np.array([b[k][rows] for b in branches], np.float32)
            for k in ("g1", "g2", "snr", "size")
        }
        c["w"] = np.array(
            [
                np.where(s[rows], table.evaluate(b["snr"][rows], b["size"][rows]), 0)
                for b, s in zip(branches, chosen)
            ],
            np.float32,
        )
        return c | dict(
            ra=data["XWIN_WORLD"][rows],
            dec=data["YWIN_WORLD"][rows],
            bin=(tom[rows] - 1).astype(np.int8),
            cell=cell[rows].astype(np.int32),
            photoz=photoz[rows].astype(np.float32),
            psf_fwhm=fwhm(data["NGMIX_T_PSF_ORIG_NOSHEAR"][rows]).astype(np.float32),
            psf_e1=data["NGMIX_G1_PSF_ORIG_NOSHEAR"][rows].astype(np.float32),
            psf_e2=data["NGMIX_G2_PSF_ORIG_NOSHEAR"][rows].astype(np.float32),
            n_epoch=data["N_EPOCH"][rows].astype(np.float32),
            r_mag=data["MAG_AUTO"][rows].astype(np.float32),
            r_depth=data["MAG_LIM_r"][rows].astype(np.float32),
        )

    rows = np.flatnonzero((tom > 0) & chosen.any(0))
    galaxies = columns(rows)
    index = np.empty(0, np.int64)
    if pixel in _state["calibrated"].chunks:
        theirs = (
            _state["calibrated"]
            .chunks[pixel]
            .to_structured(["TILE_ID", "NUMBER", "TOM_BIN_ID"])
        )
        theirs = theirs[theirs["TOM_BIN_ID"] > 0]
        mine = _object({k: data[k][rows] for k in ("TILE_ID", "NUMBER")})
        order = np.argsort(mine)
        index = order[np.searchsorted(mine, _object(theirs), sorter=order)]
        if not (
            np.array_equal(mine[index], _object(theirs))
            and np.array_equal(galaxies["bin"][index] + 1, theirs["TOM_BIN_ID"])
        ):
            raise ValueError(f"{pixel}: the release's sources are not found")
    np.savez(out, index=index, **galaxies)

    ids = np.asarray(object_ids(data).fill_null(-1))
    spectra = np.flatnonzero(np.isin(ids, _state["spectra"]))
    return dict(columns(spectra), object_id=ids[spectra])


def rows(release, snap, out, workers):
    """Write one file per pixel and ``spectra.npz``, the calibration spectra's
    objects with the same columns."""
    from sp_validation import io
    from sp_validation.sample import snapshot

    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted(snapshot.read(snap)["objects"])
    with io.Catalogue(release / "catalogs/comprehensive") as c:
        pixels = list(c.chunks)
    with io.Catalogue(release / "catalogs/calibrated") as c:
        ordered = [p for p in c.chunks]
    # the release's own order of pixels, then those it has no galaxy in
    pixels = ordered + [p for p in pixels if p not in set(ordered)]
    jobs = [(p, out / f"{k:05d}.npz") for k, p in enumerate(pixels)]
    spectra = []
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(release, tiles)) as x:
        for done, part in enumerate(x.map(_pixel, jobs), 1):
            spectra.append(part)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} pixels", flush=True)
    np.savez(
        out / "spectra.npz",
        **{k: np.concatenate([s[k] for s in spectra], axis=-1) for k in spectra[0]},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("stars", "rows"))
    ap.add_argument("release", type=Path)
    ap.add_argument("--sources", type=Path)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.step == "rows":
        rows(a.release, a.snapshot, a.out, a.workers)
    if a.step == "stars":
        with np.load(a.sources) as d:
            stars(a.release, {k: d[k] for k in ("ra", "dec", "w")}, a.out)


if __name__ == "__main__":
    main()
