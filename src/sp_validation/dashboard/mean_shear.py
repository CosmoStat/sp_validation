"""Mean shear against galaxy and survey properties, read against mock skies.

Cosmic shear and shape noise both give the mean shear of a patch of sky a
random trend with anything that varies across it. These entry points measure
the trends of the catalogue and of mock skies seen through the same galaxies,
so a slope's significance is its place in the mock distribution.

``mocks``
    Narcissus lognormal skies averaged over the real galaxies. A mean shear is linear in the
    shear, so each sky needs only the weight the galaxies put in each pixel:
    the mean shear of every nside-256 pixel and of every property bin of
    ``catalogue_diagnostics shear-vs-mcal``, per tomographic bin.
``shear-vs-sys``
    Regressions of the pixels' mean shear on the survey-property maps (DECADE
    Fig. 13) for the full sample and each tomographic bin, and the joint
    regression on star density and what varies with it across the sky.
``shear-vs-mcal``
    The slopes and shapes of the mean shear in property bins (DECADE Fig. 8)
    against the same mocks.

Galaxies in no tomographic bin carry the full-sample n(z). ``full_bin4_tail``
repeats the full sample with those galaxies sheared as bin 4, an upper bracket
on their signal.
"""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.stats import chi2 as chi2_dist

from ..io import weight_column
from . import catalogue_diagnostics as diag

NSIDE = 1024  # the mock skies
NSIDE_MAP = 256  # the pixels of the regressions
HATS_ORDER = 5  # partition order of the catalogues
BLOCK = (NSIDE >> HATS_ORDER) ** 2  # sky pixels per partition
PER_MAP = (NSIDE // NSIDE_MAP) ** 2  # sky pixels per map pixel
QUANTITIES = [q for q, _, _ in diag.MCAL_QUANTITIES]
NBIN = 20
POL_FACTOR = -1  # catalogue e2 is -1 times HEALPix gamma2
SAMPLES = ("full", "full_bin4_tail", "bin1", "bin2", "bin3", "bin4")


# --------------------------------------------------------------------------- #
# The ensemble
# --------------------------------------------------------------------------- #
def _weights_worker(args):
    """One partition's weight per (sample, property bin, sky pixel), its weight
    per (sample, sky pixel) and the shape-noise sums of its property bins."""
    cal_path, comp_path, edges, weight = args
    key = diag.row_key(cal_path)
    cal = pq.read_table(
        cal_path,
        columns=key
        + ["RA", "Dec", "e1", "e2", weight, "TOM_BIN_ID"]
        + ["e1_PSF", "e2_PSF", "SNR", "SIZE_RATIO"],
    ).to_pandas()
    comp = pq.read_table(
        comp_path,
        columns=[*key, "NGMIX_T_PSF_ORIG_NOSHEAR", "MAG_GAAP_r", "MAG_GAAP_i"],
    ).to_pandas()
    # Rows of v2.0.0 without a tile identity (NUMBER -1) keep T_psf and r - i NaN.
    d = cal.merge(comp, on=key, how="left", validate="many_to_one", indicator=True)
    lost = (d["_merge"] == "left_only") & (d["NUMBER"] >= 0)
    if lost.any():
        raise ValueError(f"{lost.sum()} galaxies of {cal_path} have no match")
    w = d[weight].to_numpy(float)
    w2e2 = w**2 * (d["e1"].to_numpy(float) ** 2 + d["e2"].to_numpy(float) ** 2)
    sample = d["TOM_BIN_ID"].to_numpy(int)
    partition = int(Path(cal_path).stem.split("=")[1])
    pix = hp.ang2pix(NSIDE, d["RA"], d["Dec"], lonlat=True, nest=True)
    pix = pix - partition * BLOCK

    n = diag.N_SAMPLES
    per_pixel = np.bincount(sample * BLOCK + pix, weights=w, minlength=n * BLOCK)
    columns = {
        "e1_psf": d["e1_PSF"],
        "e2_psf": d["e2_PSF"],
        "r_minus_i": diag.r_minus_i(d["MAG_GAAP_r"], d["MAG_GAAP_i"]),
        "snr": d["SNR"],
        "T_psf": d["NGMIX_T_PSF_ORIG_NOSHEAR"],
        "size_ratio": d["SIZE_RATIO"],
    }
    binned = np.empty((n, len(QUANTITIES), NBIN, BLOCK), dtype=np.float32)
    noise = np.empty((len(QUANTITIES), NBIN))
    for q, name in enumerate(QUANTITIES):
        x = np.asarray(columns[name], dtype=float)
        ok = np.isfinite(x)
        b = np.searchsorted(edges[q], x[ok], side="right")
        cell = (sample[ok] * NBIN + b) * BLOCK + pix[ok]
        binned[:, q] = np.bincount(
            cell, weights=w[ok], minlength=n * NBIN * BLOCK
        ).reshape(n, NBIN, BLOCK)
        noise[q] = np.bincount(b, weights=w2e2[ok], minlength=NBIN)
    return partition, per_pixel.reshape(n, BLOCK), binned, noise


_SKY = {}


def _sky_init(config, cache, binned_path, pixels, per_pixel, response):
    from sp_validation.mocks.painted import prepare_lensing_spectra

    with contextlib.redirect_stdout(io.StringIO()):
        _SKY["spectra"] = prepare_lensing_spectra(config, cache)[2]
    _SKY.update(
        config=config,
        ring=hp.nest2ring(NSIDE, pixels),
        per_pixel=per_pixel,
        binned=np.load(binned_path, mmap_mode="r"),
        response=response,
    )


def _sky_worker(seed):
    """One sky's mean shears: ``(pixel_shear, property_shear, variance)``."""
    from dataclasses import replace

    from sp_validation.mocks.painted import draw_convergence_alms, shear_alm

    config = replace(_SKY["config"], seed=seed)
    ring, per_pixel = _SKY["ring"], _SKY["per_pixel"]
    with contextlib.redirect_stdout(io.StringIO()):
        kappa = draw_convergence_alms(config, _SKY["spectra"])
    gamma = np.empty((len(kappa), 2, len(ring)), dtype=np.float32)
    variance = np.empty(len(kappa))
    for s, k in enumerate(kappa):
        elm = shear_alm(k)
        g = np.array(
            hp.alm2map_spin([elm, np.zeros_like(elm)], config.nside, 2, config.lmax)
        )
        variance[s] = np.mean(g[0] ** 2 + g[1] ** 2)
        gamma[s, 0] = g[0, ring]
        gamma[s, 1] = POL_FACTOR * g[1, ring]
    del kappa

    # Row 5 is the galaxies in no tomographic bin again, sheared as bin 4.
    sources = [(s, gamma[s]) for s in range(len(gamma))] + [(0, gamma[4])]
    pixel_shear = []
    for s, g in sources:
        total = per_pixel[s].reshape(-1, PER_MAP).sum(axis=1)
        signal = (per_pixel[s] * g).reshape(2, -1, PER_MAP).sum(axis=2)
        pixel_shear.append(np.divide(signal, total, where=total > 0, out=0 * signal))

    shape = (len(QUANTITIES), NBIN, 2)
    signal = [
        (_SKY["binned"][s] @ g.T).astype(float).reshape(shape) * _SKY["response"][s]
        for s, g in sources
    ]
    tomographic = sum(signal[1:5])
    property_shear = np.stack([signal[0] + tomographic, signal[5] + tomographic])
    return np.array(pixel_shear, dtype=np.float32), property_shear, variance


def _responses(path):
    """Diagonal response of the whole sample and, per ``TOM_BIN_ID``, of each
    part of it; that of the galaxies in no bin closes the weighted sum."""
    r = json.loads(Path(path).read_text())
    records = [r["bins"]["records"][str(b)] for b in (1, 2, 3, 4)]
    whole = np.diag(r["R"])
    bins = np.array([np.diag(rec["R"]) for rec in records])
    w = np.array([rec["branch_weight_sums"]["ns"] for rec in records])
    total = r["branch_weight_sums"]["ns"]
    rest = (whole * total - w @ bins) / (total - w.sum())
    return whole, np.vstack([rest, bins])


def run_mocks(
    calibrated,
    comprehensive,
    mcal_path,
    bin_responses,
    nz_tomo,
    nz_full,
    out,
    *,
    seeds=500,
    workers=None,
    threads=4,
):
    from sp_validation.mocks.lightcone import MockConfig
    from sp_validation.mocks.painted import prepare_lensing_spectra

    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"mean-shear-{os.getpid()}"
    scratch.mkdir()
    cpus = diag._workers(workers)
    quantities = json.loads(Path(mcal_path).read_text())["quantities"]
    edges = [quantities[q]["inner_edges"] for q in QUANTITIES]
    _, response = _responses(bin_responses)

    with (
        diag._hats_dir(calibrated) as cal_dir,
        diag._hats_dir(comprehensive) as comp_dir,
    ):
        cal, comp = diag._partition_map(cal_dir), diag._partition_map(comp_dir)
        n, nq = diag.N_SAMPLES, len(QUANTITIES)
        binned_path = scratch / "binned.npy"
        binned = np.lib.format.open_memmap(
            binned_path,
            mode="w+",
            dtype=np.float32,
            shape=(n, nq * NBIN, len(cal) * BLOCK),
        )
        per_pixel = np.empty((n, len(cal) * BLOCK), dtype=np.float32)
        pixels = np.empty(len(cal) * BLOCK, dtype=np.int64)
        noise = np.zeros((nq, NBIN))
        weight = weight_column(cal_dir)
        tasks = [(cal[name], comp[name], edges, weight) for name in cal]
        with ProcessPoolExecutor(cpus, mp_context=mp.get_context("spawn")) as pool:
            for i, (partition, pp, bb, nn) in enumerate(
                pool.map(_weights_worker, tasks)
            ):
                at = slice(i * BLOCK, (i + 1) * BLOCK)
                pixels[at] = partition * BLOCK + np.arange(BLOCK)
                per_pixel[:, at] = pp
                binned[:, :, at] = bb.reshape(n, nq * NBIN, BLOCK)
                noise += nn
    binned.flush()
    weight = binned.sum(axis=2, dtype=np.float64).reshape(n, nq, NBIN)
    print(f"weights of {per_pixel.sum():.4g} in {len(pixels)} sky pixels", flush=True)

    # One n(z) column per TOM_BIN_ID, the galaxies in no bin on the full n(z).
    tomo, full = np.loadtxt(nz_tomo), np.loadtxt(nz_full)
    np.testing.assert_array_equal(tomo[:, 0], full[:, 0])
    nz_path = scratch / "nz.txt"
    np.savetxt(nz_path, np.column_stack([full[:, :2], tomo[:, 1:]]))
    config = MockConfig(
        nside=NSIDE,
        harmonic_lmax=2 * NSIDE,
        dx=120.0,
        zmax=3.0,
        limber=True,
        nbins=n,
        nz_path=str(nz_path),
    )
    spectra = prepare_lensing_spectra(config, scratch, workers=cpus)[2]
    ell = np.arange(config.lmax + 1)
    theory = np.array(
        [np.sum((2 * ell + 1) * spectra["cl_ee"][s, s]) for s in range(n)]
    ) / (4 * np.pi)

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    setup = (config, scratch, binned_path, pixels, per_pixel, response)
    pixel_shear = property_shear = variance = None
    with ProcessPoolExecutor(
        max(1, cpus // threads),
        mp_context=mp.get_context("spawn"),
        initializer=_sky_init,
        initargs=setup,
    ) as pool:
        for i, (ps, qs, var) in enumerate(pool.map(_sky_worker, range(1, seeds + 1))):
            if i == 0:
                pixel_shear = np.empty((seeds, *ps.shape), dtype=np.float32)
                property_shear = np.empty((seeds, *qs.shape))
                variance = np.empty((seeds, n))
            pixel_shear[i], property_shear[i], variance[i] = ps, qs, var
            if (i + 1) % 20 == 0:
                print(f"sky {i + 1}/{seeds}", flush=True)

    total = np.einsum("sqb,sc->qbc", weight, response)
    ratio = variance.mean(axis=0) / theory
    print(f"shear variance of the skies over theory: {ratio.round(4)}", flush=True)
    np.savez(
        out,
        pixels=hp.nest2ring(NSIDE_MAP, pixels[::PER_MAP] // PER_MAP),
        pixel_shear=pixel_shear,
        property_shear=property_shear / total,
        property_weight=weight.sum(axis=0),
        property_w2e2=noise,
        shear_variance=variance,
        shear_variance_theory=theory,
    )


# --------------------------------------------------------------------------- #
# Regressions
# --------------------------------------------------------------------------- #
def regress(templates, y, w, patch, npatch):
    """Weighted regression of each row of ``y`` on ``templates`` and a constant.

    Returns the coefficients ``(ntemplate, nrow)`` and their delete-one-patch
    jackknife errors. ``templates`` is ``(ntemplate, npix)``.
    """
    design = np.vstack([np.ones(len(w)), templates])
    at = np.arange(len(w))
    by_patch = [
        csr_matrix((w * t, (patch, at)), shape=(npatch, len(w))) for t in design
    ]
    normal = np.array([s @ design.T for s in by_patch]).transpose(1, 0, 2)
    moment = np.array([s @ y.T for s in by_patch]).transpose(1, 0, 2)
    total_n, total_m = normal.sum(axis=0), moment.sum(axis=0)
    best = np.linalg.solve(total_n, total_m)[1:]
    used = normal[:, 0, 0] > 0
    left = np.linalg.solve(total_n - normal[used], total_m - moment[used])[:, 1:]
    k = used.sum()
    return best, np.sqrt((k - 1) * left.var(axis=0))


def two_sided_pte(value, draws):
    """Fraction of ``draws`` at least as far from zero, the data counted once."""
    return float((1 + np.sum(np.abs(draws) >= abs(value))) / (1 + len(draws)))


def against_mocks(value, jackknife, signal, noise, mock_jackknife):
    """A slope of the data beside the same slope in the mocks."""
    total = signal + noise
    scatter = float(np.sqrt(np.mean(total**2)))
    return {
        "slope": float(value),
        "jackknife_err": float(jackknife),
        "jackknife_sigma": float(value / jackknife),
        "mock_signal_scatter": float(np.sqrt(np.mean(signal**2))),
        "mock_noise_scatter": float(np.sqrt(np.mean(noise**2))),
        "mock_scatter": scatter,
        "mock_sigma": float(value / scatter),
        "mock_pte": two_sided_pte(value, total),
        "mock_jackknife_pull_scatter": float(np.std(total / mock_jackknife)),
    }


def _pixel_samples(d, at, mocks, responses, rng):
    """Yield ``(name, weight, data, signal, noise)`` of each sample's pixels.

    Shears are ``(..., 2, npix)``. The noise has the variance of randomly
    rotated galaxies, drawn independently per tomographic bin.
    """
    whole, parts = responses
    w = d["sample_w"][:, at]
    sums = d["sample_we"][:, :, at]
    noise = rng.normal(size=(len(mocks), *sums.shape)).astype(np.float32)
    noise *= np.sqrt(d["sample_w2e2"][:, None, at] / 2).astype(np.float32)

    def mean(total, weight):
        return np.divide(total, weight, where=weight > 0, out=np.zeros(total.shape))

    scale = (parts / whole)[:, :, None] * w[:, None]
    tomographic = sum(mocks[:, b] * scale[b] for b in (1, 2, 3, 4))
    for name, rest in (("full", 0), ("full_bin4_tail", 5)):
        signal = mean(mocks[:, rest] * scale[0] + tomographic, w.sum(axis=0))
        yield (
            name,
            w.sum(axis=0),
            mean(sums.sum(axis=0), w.sum(axis=0)),
            signal,
            mean(noise.sum(axis=1), w.sum(axis=0)),
        )
    for b in (1, 2, 3, 4):
        own = (whole / parts[b])[:, None]
        yield (
            f"bin{b}",
            w[b],
            own * mean(sums[b], w[b]),
            mocks[:, b].astype(float),
            own * mean(noise[:, b], w[b]),
        )


def run_shear_vs_sys(sky_maps, mocks_path, bin_responses, out, *, npatch=150):
    d = np.load(sky_maps)
    sample_w = d["sample_w"]
    pix = np.flatnonzero((d["f_sky"] > 0.2) & (sample_w.sum(axis=0) > 0))
    lon, lat = hp.pix2ang(NSIDE_MAP, pix, lonlat=True)
    centers = diag._make_patch_centers(lon, lat, npatch=npatch, seed=42)
    patch, npatch = diag._assign_patches(lon, lat, centers), len(centers)

    with np.load(mocks_path) as saved:
        index = np.full(hp.nside2npix(NSIDE_MAP), -1)
        index[saved["pixels"]] = np.arange(len(saved["pixels"]))
        mocks = saved["pixel_shear"][..., index[pix]]

    maps = [
        (f"maglim_{b}", f"maglim ({b})", d["maglim"][i, pix])
        for i, b in enumerate(d["maglim_bands"])
    ] + [
        (key, label, d[key][pix])
        for key, label in (
            ("fwhm", "PSF FWHM"),
            ("n_epoch", r"$N_{\rm epoch}$"),
            ("nexp", r"$n_{\rm exp}$ (map)"),
            ("nflagged", r"$n_{\rm flagged}$"),
            ("extinction", r"$E(B-V)$"),
            ("star_density", "star density"),
        )
    ]
    maps = [m for m in maps if np.isfinite(m[2]).any()]
    _, b_gal = hp.Rotator(coord=["C", "G"])(lon, lat, lonlat=True)
    position = {
        "star_density": d["star_density"][pix],
        "abs_b": np.abs(b_gal),
        "dec": lat,
    }
    responses = _responses(bin_responses)
    conditions = [{"key": k, "label": v, "samples": {}} for k, v, _ in maps]
    joint, largest = {}, {}

    def fit(templates, w, data, signal, noise, component):
        """Slopes per unit standard deviation of each template, data and mocks."""
        x = np.asarray(templates, dtype=float)
        ok = np.isfinite(x).all(axis=0) & (w > 0)
        x, weight = x[:, ok], w[ok]
        x = x - np.average(x, axis=1, weights=weight)[:, None]
        x /= np.sqrt(np.average(x**2, axis=1, weights=weight))[:, None]
        s, n = signal[:, component][:, ok], noise[:, component][:, ok]
        rows = np.vstack([data[component, ok], s, n, s + n])
        slope, err = regress(x, rows, weight, patch[ok], npatch)
        ns = len(s)
        draws = slope[:, 1 : ns + 1], slope[:, ns + 1 : 2 * ns + 1]
        entry = [
            against_mocks(
                slope[t, 0], err[t, 0], draws[0][t], draws[1][t], err[t, 2 * ns + 1 :]
            )
            for t in range(len(x))
        ]
        return entry, slope[:, 2 * ns + 1 :]

    rng = np.random.default_rng(20251)
    for name, w, data, signal, noise in _pixel_samples(d, pix, mocks, responses, rng):
        pulls = []
        for condition, (_, _, values) in zip(conditions, maps, strict=True):
            result = condition["samples"][name] = {}
            for c in (0, 1):
                (entry,), total = fit([values], w, data, signal, noise, c)
                result[f"gamma{c + 1}"] = entry
                scatter = entry["mock_scatter"]
                pulls.append(np.append(entry["slope"], total[0]) / scatter)
        strongest = np.abs(pulls).max(axis=0)
        largest[name] = {
            "max_abs_mock_sigma": float(strongest[0]),
            "pte": two_sided_pte(strongest[0], strongest[1:]),
        }

        joint[name] = {}
        for c in (0, 1):
            templates = position | {
                "e_psf": d["e_psf"][c, pix],
                "star_residual": d["star_residual"][c, pix],
            }
            args = (w, data, signal, noise, c)
            together = fit(list(templates.values()), *args)[0]
            joint[name][f"gamma{c + 1}"] = {
                "alone": {k: fit([v], *args)[0][0] for k, v in templates.items()},
                "together": dict(zip(templates, together, strict=True)),
                "star_density_given": {
                    k: fit([templates["star_density"], v], *args)[0][0]
                    for k, v in templates.items()
                    if k != "star_density"
                },
            }

    payload = {
        "nside": NSIDE_MAP,
        "npatch": npatch,
        "n_pixels": len(pix),
        "n_mocks": len(mocks),
        "slope_unit": "shear per weighted standard deviation of the map",
        "unavailable_in_release": [
            "airmass",
            "dcr_e1",
            "dcr_e2",
            "dcr_dra",
            "dcr_ddec",
            "exptime",
            "skysigma",
            "skybrite",
        ],
        "observing_conditions": conditions,
        "largest_trend": largest,
        "joint": joint,
    }
    Path(out).write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def run_shear_vs_mcal(mcal_path, mocks_path, bin_responses, out):
    quantities = json.loads(Path(mcal_path).read_text())["quantities"]
    whole, _ = _responses(bin_responses)
    with np.load(mocks_path) as saved:
        shear, weight = saved["property_shear"], saved["property_weight"]
        variance = saved["property_w2e2"] / 2 / weight**2
    rng = np.random.default_rng(20252)
    results = {}
    for q, name in enumerate(QUANTITIES):
        record = quantities[name]
        x, w = np.array(record["x_mean"]), weight[q]
        results[name] = {}
        for c in (0, 1):
            key = f"gamma{c + 1}"
            data = np.array(record[key])
            own = whole[c] / np.array(record[f"R{c + 1}"])
            noise = rng.normal(size=(len(shear), NBIN)) * np.sqrt(variance[q]) * own
            fit_w = 1 / np.array(record[f"{key}_err"]) ** 2
            dx = x - np.average(x, weights=fit_w)
            slope = fit_w * dx / np.sum(fit_w * dx**2)

            def centred(y):
                return y - np.average(y, axis=-1, weights=w)[..., None]

            results[name][key] = {}
            for v, version in enumerate(SAMPLES[:2]):
                signal = centred(shear[:, v, q, :, c])
                total = signal + centred(noise)
                draws = total @ slope
                scatter = np.sqrt(np.mean(draws**2))
                # The weighted mean is removed, so 19 of the 20 bins are free.
                cov = np.atleast_2d(np.cov(total[:, :-1].T))
                n, p = len(total), NBIN - 1
                hartlap = (n - p - 2) / (n - 1)
                chi2 = hartlap * data[:-1] @ np.linalg.solve(cov, data[:-1])
                value = float(data @ slope)
                results[name][key][version] = {
                    "slope": value,
                    "jackknife_sigma": record[f"alpha{c + 1}_sigma"],
                    "mock_signal_scatter": float(np.std(signal @ slope)),
                    "mock_noise_scatter": float(np.std(noise @ slope)),
                    "mock_scatter": float(scatter),
                    "mock_sigma": float(value / scatter),
                    "mock_pte": two_sided_pte(value, draws),
                    "band": total.std(axis=0).tolist(),
                    "chi2": float(chi2),
                    "dof": p,
                    "chi2_pte": float(chi2_dist.sf(chi2, p)),
                }
    payload = {"n_mocks": len(shear), "quantities": results}
    Path(out).write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("mocks")
    s.add_argument("--calibrated", required=True, help="with TOM_BIN_ID")
    s.add_argument("--comprehensive", required=True)
    s.add_argument("--shear-vs-mcal", required=True, help="for the property-bin edges")
    s.add_argument("--bin-responses", required=True)
    s.add_argument("--nz-tomo", required=True)
    s.add_argument("--nz-full", required=True)
    s.add_argument("--seeds", type=int, default=500)
    s.add_argument("--workers", type=int, default=None, help="CPUs")
    s.add_argument("--out", required=True)

    s = sub.add_parser("shear-vs-sys")
    s.add_argument("--sky-maps", required=True)
    s.add_argument("--mocks", required=True)
    s.add_argument("--bin-responses", required=True)
    s.add_argument("--npatch", type=int, default=150)
    s.add_argument("--out", required=True)

    s = sub.add_parser("shear-vs-mcal")
    s.add_argument("--shear-vs-mcal", required=True)
    s.add_argument("--mocks", required=True)
    s.add_argument("--bin-responses", required=True)
    s.add_argument("--out", required=True)

    a = p.parse_args(argv)
    if a.cmd == "mocks":
        run_mocks(
            a.calibrated,
            a.comprehensive,
            a.shear_vs_mcal,
            a.bin_responses,
            a.nz_tomo,
            a.nz_full,
            a.out,
            seeds=a.seeds,
            workers=a.workers,
        )
    elif a.cmd == "shear-vs-sys":
        run_shear_vs_sys(a.sky_maps, a.mocks, a.bin_responses, a.out, npatch=a.npatch)
    else:
        run_shear_vs_mcal(a.shear_vs_mcal, a.mocks, a.bin_responses, a.out)


if __name__ == "__main__":
    main()
