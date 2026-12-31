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

``rows`` keeps, of the comprehensive catalogue, every galaxy of a tomographic bin
that any of the five metacal images selects: shapes, signal to noise, size and
weight on each image, the color cell and the properties.

``properties`` has a column per property and ``cell``; ``<property>_calibration``,
the bin's response (which the sources' shears carry) over that of the galaxy's half,
matched in color cell (:func:`sp_validation.null_tests_3x2pt.halves_response`), times
what fading adds to it (``inputs/fading.json``: a galaxy pointing along the shear loses
aperture flux and slides to a fainter cell, which the metacal images don't show). ``r_depth``
is a map, the median limiting magnitude of the galaxies around (:func:`sky_depth`). The
report beside it (``.json``) holds, per split and bin:

- the response of each half, and its jackknife error;
- ``dz_spec``, how far apart the matched halves' mean redshifts are among the
  calibration spectra of the same colors (:func:`spectra_split`); ``dz_photo``, the
  same for the sources' own photometric redshifts, inside one color cell;
- ``dz_response``: halves of equal weight in every color cell still weigh the
  cells' shears by each cell's response, so their effective redshifts differ.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[4]
SELECTION = ROOT / "config/calibration/mask_v2.0.yaml"
SHARP = 0.55  # arcsec, the median PSF FWHM of an exposure's stars
SIZE_RESIDUAL = 0.3
ZERO_POINT = 30.0  # of the ngmix fluxes
FADING = ROOT / "papers/tomographic/3x2pt/inputs/fading.json"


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
    # an exposure's seeing is the median of all its stars', before the cuts below
    T = pd.Series(s["HSM_T_PSF"]).groupby(s["EXPOSURE"]).transform("median")
    seeing = fwhm(T.to_numpy())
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
    has_subaru_z = (
        "NGMIX_T_PSF_RECONV_Z" in names and "NGMIX_SNR_Z_NOSHEAR" in names
    )
    want_cols = {
        *pipeline.source_columns(_state["selection"], names),
        *photometry_columns(names),
        "NGMIX_T_PSF_ORIG_NOSHEAR",
        "MAG_LIM_r",
    }
    if has_subaru_z:
        want_cols.update({"NGMIX_T_PSF_RECONV_Z", "NGMIX_SNR_Z_NOSHEAR"})
    data = _state["catalogue"].chunks[pixel].to_structured(sorted(want_cols))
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
        with np.errstate(divide="ignore", invalid="ignore"):
            c["mag"] = np.array(
                [
                    ZERO_POINT - 2.5 * np.log10(data[f"NGMIX_FLUX_{s}"][rows])
                    for s in map(response.SUFFIX.get, response.BRANCHES)
                ],
                np.float32,
            )
        c["w"] = np.array(
            [
                np.where(s[rows], table.evaluate(b["snr"][rows], b["size"][rows]), 0)
                for b, s in zip(branches, chosen)
            ],
            np.float32,
        )
        extra = {}
        if has_subaru_z:
            _, _, z_fit = response.joint_psf(data, "ns", selection=rows)
            extra["z_depth"] = z_fit.astype(np.float32)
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
            r_depth=data["MAG_LIM_r"][rows].astype(np.float32),
            **extra,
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


def rows(release, snap, out, workers, part):
    """Write one file per pixel of the ``part`` "k/n" of the sky and
    ``spectra-k.npz``, the calibration spectra's objects with the same columns."""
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
    k, n = map(int, part.split("/"))
    jobs = [(p, out / f"{i:05d}.npz") for i, p in enumerate(pixels)][k::n]
    spectra = []
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(release, tiles)) as x:
        for done, part in enumerate(x.map(_pixel, jobs), 1):
            spectra.append(part)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} pixels", flush=True)
    np.savez(
        out / f"spectra-{k}.npz",
        **{k: np.concatenate([s[k] for s in spectra], axis=-1) for k in spectra[0]},
    )


# ---- the properties, and the response of the halves they make ----------------- #
#: Property: its column in the rows. Signal to noise, size and
#: magnitude are measured on each metacal image, so their cuts' response is too.
PROPERTIES = dict(
    snr="snr",
    size_ratio="size",
    psf_fwhm="psf_fwhm",
    psf_e1="psf_e1",
    psf_e2="psf_e2",
    n_epoch="n_epoch",
    r_mag="mag",
    r_depth="r_depth",
    z_depth="z_depth",
)


def read_rows(directory):
    """The rows of every pixel, ``index`` pointing at the release's sources."""
    files = sorted(directory.glob("[0-9]*.npz"))
    parts = [np.load(f) for f in files]
    start = np.cumsum([0] + [p["bin"].size for p in parts])
    out = {
        k: np.concatenate([p[k] for p in parts], axis=-1)
        for k in parts[0].files
        if k != "index"
    }
    out["index"] = np.concatenate([p["index"] + s for p, s in zip(parts, start)])
    out["r_depth"][~(out["r_depth"] > 0)] = np.nan
    return out


def sky_depth(rows):
    """The median ``r_depth`` of the galaxies in each pixel of 7 arcmin, NaN where fewer
    than 20 have one. PhotoPipe's limiting magnitude is that of the galaxy's own aperture:
    of two neighbors on the same exposures the fainter and smaller has the deeper one
    (rank correlation 0.87 with its r magnitude), so that by itself it splits galaxies by
    brightness."""
    known = np.isfinite(rows["r_depth"])
    pix = hp.ang2pix(512, rows["ra"][known], rows["dec"][known], lonlat=True)
    groups = pd.Series(rows["r_depth"][known]).groupby(pix)
    median = groups.median()[groups.size() >= 20]
    out = np.full(hp.nside2npix(512), np.nan, np.float32)
    out[median.index] = median
    return out


def sky_z_depth(rows):
    """Binary sky map at nside 512 (7 arcmin) of Subaru z coverage: 1.0 where at least
    half of the pixel's galaxies have Subaru z fitted (r+g+z), 0.0 where Pan-STARRS z
    alone (r+g), NaN where fewer than 20 galaxies lie in the pixel. Classifying by sky
    pixel rather than per-galaxy z S/N prevents HSC chip gaps or faint z dropouts from
    coupling the split to galaxy brightness."""
    known = np.isfinite(rows["z_depth"])
    pix = hp.ang2pix(512, rows["ra"][known], rows["dec"][known], lonlat=True)
    groups = pd.Series((rows["z_depth"][known] > 0.5).astype(np.float32)).groupby(pix)
    frac = groups.mean()[groups.size() >= 20]
    out = np.full(hp.nside2npix(512), np.nan, np.float32)
    out[frac.index] = (frac >= 0.5).astype(np.float32)
    return out


def spectra_split(half, z, color, weight, patch, rng, neighbours=100, draws=500):
    """``(shift, error)``: how much higher the redshifts ``z`` of the upper half's
    spectra are than the lower's at the same ``color``, and its error from drawing
    sky patches (``patch``), since galaxies cluster and the images' properties follow the sky.

    Redshift and half are each predicted from the colors of the nearest spectra (a
    linear fit that leaves out the spectrum itself); the slope of one residual on the
    other is the shift, and weighs the colors as the matched halves do, by the
    product of the shares of both halves."""
    near = cKDTree(color).query(color, neighbours + 1)[1][:, 1:]
    x = color[near] - color[:, None]
    x = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
    square = np.einsum("nki,nkj->nij", x, x) + 1e-3 * np.eye(x.shape[2])
    left = []
    for y in (z, half.astype(float)):
        fit = np.linalg.solve(square, np.einsum("nki,nk->ni", x, y[near])[..., None])
        left.append(y - fit[:, 0, 0])

    def slope(pick):
        dz, dh = left[0][pick], left[1][pick]
        return np.sum(weight[pick] * dz * dh) / np.sum(weight[pick] * dh**2)

    members = [np.flatnonzero(patch == p) for p in np.unique(patch)]
    boot = [
        slope(np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]))
        for _ in range(draws)
    ]
    return float(slope(np.arange(len(z)))), float(np.std(boot))


def bin_responses(rows, n_bin):
    """(n_bin, 2) diagonal response of every bin's rows, unsplit."""

    def mean(x, b):
        w = rows["w"][b].astype(float)
        return np.bincount(rows["bin"], w * x, n_bin) / np.bincount(rows["bin"], w, n_bin)

    out = []
    for g, p, m in (("g1", 1, 2), ("g2", 3, 4)):
        own = (rows[g][p].astype(float) - rows[g][m]) / 0.02
        out.append(mean(own, 0) + (mean(rows[g][0], p) - mean(rows[g][0], m)) / 0.02)
    return np.array(out).T


def properties(release, sources, directory, out):
    from sp_validation import null_tests_3x2pt as nt
    from sp_validation import response
    from sp_validation.nz import calibration as nz

    rows = read_rows(directory)
    index = rows.pop("index")
    for k in ("ra", "dec", "bin"):
        if not np.array_equal(rows[k][index], sources[k]):
            raise ValueError(f"the rows are not the sources' in {k}")
    if not np.array_equal(rows["w"][0][index], sources["w"]):
        raise ValueError("the rows' weights are not the sources'")
    print(f"{len(index)} sources among {len(rows['bin'])} galaxies", flush=True)
    depth = sky_depth(rows)
    rows["r_depth"] = depth[hp.ang2pix(512, rows["ra"], rows["dec"], lonlat=True)]
    z_map = sky_z_depth(rows) if "z_depth" in rows else None
    if z_map is not None:
        mapped_z = z_map[hp.ang2pix(512, rows["ra"], rows["dec"], lonlat=True)]
        # Only include z_depth when both Subaru-z (1) and Pan-STARRS-z (0) regions are present
        src_z = mapped_z[index]
        has_both = all(
            np.any(src_z[sources["bin"] == b] < 0.5)
            and np.any(src_z[sources["bin"] == b] > 0.5)
            for b in np.unique(sources["bin"])
        )
        if has_both:
            rows["z_depth"] = mapped_z
        else:
            rows.pop("z_depth", None)
            z_map = None
    record = json.loads((release / "catalogs/response.json").read_text())
    n_bin = int(sources["bin"].max()) + 1
    applied = np.array(
        [
            np.diag(response.sample_response(record, "TOM_BIN_ID", b + 1))
            for b in range(n_bin)
        ]
    )
    found = bin_responses(rows, n_bin)
    print("responses of the bins, here less the release's", (found - applied).tolist())
    if not np.allclose(found, applied, atol=3e-4):
        raise ValueError("the rows do not give the release's responses")
    region = np.unique(hp.ang2pix(8, rows["ra"], rows["dec"], lonlat=True), return_inverse=True)[1]
    n_region = region.max() + 1
    sample = dict(bin=sources["bin"], cell=rows["cell"][index], w=sources["w"])

    model = np.load(release / "provenance/nz_som_model.npz")
    arrays = np.load(release / "provenance/nz_calibration_arrays.npz")
    group_map, n_group = model["group_map"], arrays["gold"].shape[1]
    group = group_map[rows["cell"]]
    calibrators = np.load(release / "provenance/nz_calibrators.npz")
    parts = [np.load(f) for f in sorted(directory.glob("spectra-*.npz"))]
    spectra = {k: np.concatenate([p[k] for p in parts], axis=-1) for k in parts[0].files}
    spectra["r_depth"] = depth[hp.ang2pix(512, spectra["ra"], spectra["dec"], lonlat=True)]
    if z_map is not None and "z_depth" in spectra:
        spectra["z_depth"] = z_map[hp.ang2pix(512, spectra["ra"], spectra["dec"], lonlat=True)]
    order = np.argsort(calibrators["object_id"])
    at = order[np.searchsorted(calibrators["object_id"], spectra["object_id"], sorter=order)]
    z = calibrators["z"][at]
    # of about 0.23 degrees, a pointing of the images' CCDs or two
    patch = hp.ang2pix(256, calibrators["ra"][at], calibrators["dec"][at], lonlat=True)
    color = (nz.features(calibrators["mag"][at]) - model["center"]) / model["scale"]
    rng = np.random.default_rng(1)

    def of(table, name, rows_=slice(None)):
        c = table[PROPERTIES[name]]
        return c[0][rows_] if c.ndim == 2 else c[rows_]

    # mean redshift of the spectra of each bin and group, and the sources' weight there
    count, total = (
        np.array(
            [np.bincount(arrays["cal_group"], (w > 0) * x, n_group) for w in arrays["cal_weights"]]
        )
        for x in (1.0, arrays["z"])
    )
    z_group = total / np.maximum(count, 1)

    table = dict(cell=sample["cell"].astype(np.int32))
    report = {}
    fading = json.loads(FADING.read_text())
    active_props = [name for name, col in PROPERTIES.items() if col in rows]
    for name in active_props:
        column = of(rows, name, index).astype(np.float32)
        half, factor = nt.halves(column, sample["w"].astype(float), sample["bin"], sample["cell"])
        edges = nt.medians(column, sample["w"].astype(float), sample["bin"])
        prop = rows[PROPERTIES[name]]
        sums = nt.halves_response(
            rows, prop, sample, column,
            labels=rows["bin"].astype(np.int64) * n_region + region,
        )  # fmt: skip
        by_group = nt.halves_response(
            rows, prop, sample, column,
            labels=rows["bin"].astype(np.int64) * n_group + group,
        )  # fmt: skip
        calibration = np.ones(len(index), np.float32)
        report[name] = []
        weight = sample["w"] * factor
        for b in range(n_bin):
            labels = np.arange(b * n_region, min((b + 1) * n_region, sums["weight"].shape[1]))
            labels = labels[sums["weight"][:, labels].sum((0, 2)) > 0]
            R = nt.mean_response(sums, labels)
            missed = 1 + np.array(fading[name][b] if name in fading else [0.0, 0.0])
            drawn = np.array(
                [nt.mean_response(sums, np.delete(labels, k)).mean(1) for k in range(len(labels))]
            )
            drawn = np.column_stack([drawn, np.log(drawn[:, 1] / drawn[:, 0])])
            error = np.sqrt((len(drawn) - 1) * drawn.var(0))
            here = sample["bin"] == b
            for s in (0, 1):
                calibration[here & (half == s)] = applied[b].mean() / (R[s].mean() * missed[s])
            sel = R - (sums["rg"][:, labels].sum(1) / sums["weight"][:, labels, 0].sum(1)[:, None])

            # cells' responses, from the groups of colors
            g = slice(b * n_group, (b + 1) * n_group)
            wg, eg, rg = (np.zeros((2, n_bin * n_group) + x.shape[2:]) for x in (by_group["weight"], by_group["e"], by_group["rg"]))
            for full, x in ((wg, by_group["weight"]), (eg, by_group["e"]), (rg, by_group["rg"])):
                full[:, : x.shape[1]] = x
            wg, eg, rg = wg[:, g], eg[:, g], rg[:, g]
            den = wg.sum(1)
            # each group's part of a half's response: the terms of the weighted mean
            part = rg.sum(-1) / 2 / den[:, None, 0]
            for i, (p, m) in enumerate(((1, 2), (3, 4))):
                part += (eg[..., p, i] / den[:, None, p] - eg[..., m, i] / den[:, None, m]) / 0.04
            share = part / part.sum(1, keepdims=True)
            known = count[b] > 0
            dz_response = float(((share[1] - share[0]) * z_group[b])[known].sum())

            # the bin's spectra that the shape cuts select too
            side = nt.sides(of(spectra, name).astype(np.float32), spectra["bin"], edges)
            k = np.flatnonzero((spectra["w"][0] > 0) & (spectra["bin"] == b) & (side >= 0))
            dz, dz_error = spectra_split(
                side[k], z[k], color[k], arrays["cal_weights"][b][at][k], patch[k], rng
            )
            photoz = rows["photoz"][index]
            means = [
                np.average(photoz[here & (half == s)], weights=weight[here & (half == s)])
                for s in (0, 1)
            ]
            report[name].append(
                dict(
                    median=float(edges[b]),
                    share_known=float(sample["w"][here & (half >= 0)].sum(dtype=float) / sample["w"][here].sum(dtype=float)),
                    share_upper=float(sample["w"][here & (half == 1)].sum(dtype=float) / sample["w"][here].sum(dtype=float)),
                    matched_share=float(4 * weight[here & (half == 0)].sum() / sample["w"][here].sum(dtype=float)),
                    response=R.mean(1).tolist(),
                    response_error=error[:2].tolist(),
                    selection=sel.mean(1).tolist(),
                    log_ratio=float(np.log(R[1].mean() / R[0].mean())),
                    log_ratio_error=float(error[2]),
                    component_split=(R[:, 0] - R[:, 1]).tolist(),
                    calibration=(applied[b].mean() / (R.mean(1) * missed)).tolist(),
                    spectra=len(k), dz_spec=dz, dz_spec_error=dz_error,
                    dz_photo=float(means[1] - means[0]),
                    dz_response=dz_response,
                )
            )  # fmt: skip
            print(name, b + 1, json.dumps(report[name][-1]), flush=True)
        table[name] = column
        table[f"{name}_calibration"] = calibration
    np.savez(out, **table)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("stars", "rows", "properties"))
    ap.add_argument("release", type=Path)
    ap.add_argument("--sources", type=Path)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--part", default="0/1", help="rows: k/n of the pixels")
    a = ap.parse_args()
    if a.step == "rows":
        rows(a.release, a.snapshot, a.out, a.workers, a.part)
        return
    with np.load(a.sources) as d:
        sources = {k: d[k] for k in ("ra", "dec", "w", "bin")}
    if a.step == "stars":
        stars(a.release, sources, a.out)
    else:
        properties(a.release, sources, a.rows, a.out)


if __name__ == "__main__":
    main()
