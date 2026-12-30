"""Real-sky Balrog injection for UNIONS image simulations (``bg: real``).

Injects sheared SKiLLS galaxies directly onto real CFIS single exposures using
each exposure's real PSFEx model, WCS, zero point, weight and flag maps, and
coadds the injected exposures with SWarp (``sky="mesh"``) into ShapePipe's
standard ``image_sims`` layout so ``sp run`` and ``sp_validation.image_sims.score``
measure and calibrate them identically to synthetic simulations.

Noise ordering follows ``narcissus.images.injection``:
1. Render sheared injected galaxies onto a zero buffer with ``ChipDrawer``.
2. Add zero-mean Poisson source shot noise (CRN across paired arms).
3. Add the real CCD science image last, clip injected pixels at ``CEILING``,
   and update the inverse-variance weight plane for injected source variance
   while leaving uninjected pixels bit-identical to the real exposure.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .stage import _trim_ccd_array

DEFAULT_SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")
SHEAR_VECTORS = {
    "1p2z": (1.0, 0.0),
    "1m2z": (-1.0, 0.0),
    "1z2p": (0.0, 1.0),
    "1z2m": (0.0, -1.0),
}
GAIN = 1.6  # MegaCam e-/ADU
CEILING = 65535.0
CCD_NX, CCD_NY = 2048, 4612


def _tangent_plane(ra: float, dec: float) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [1, 1]
    w.wcs.cdelt = [-1, 1]
    return w


def _compose_ellipticity(
    e1: np.ndarray, e2: np.ndarray, g1: float, g2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reduced-shear composition ``(e + g) / (1 + g* e)``."""
    e = e1 + 1j * e2
    g = complex(g1, g2)
    out = (e + g) / (1.0 + np.conj(g) * e)
    return out.real.astype(np.float32), out.imag.astype(np.float32)


def _locate_real_exposure(real_dir: Path, exp: str) -> tuple[Path, Path, Path]:
    """Find ``{exp}p{,.weight,.flag}.fits.fz`` under ``real_dir`` or ``real_dir/exposures``."""
    for base in (real_dir, real_dir / "exposures"):
        img = base / f"{exp}p.fits.fz"
        wgt = base / f"{exp}p.weight.fits.fz"
        flg = base / f"{exp}p.flag.fits.fz"
        if img.is_file() and wgt.is_file() and flg.is_file():
            return img, wgt, flg
    raise FileNotFoundError(
        f"Real exposure {exp}p{{,.weight,.flag}}.fits.fz not found under {real_dir}"
    )


def _lattice_positions(
    tile_centres: Sequence[Sequence[float]],
    plane: WCS,
    *,
    spacing_arcsec: float,
    jitter_arcsec: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Jittered grid of injection positions [arcsec on ``plane``] covering every tile."""
    half = 0.255  # slightly past 0.25 deg tile edge
    step_deg = spacing_arcsec / 3600.0
    xs, ys = [], []
    for ra_c, dec_c in tile_centres:
        n_side = max(1, int(np.floor(2 * half / step_deg)))
        grid_1d = (np.arange(n_side) - 0.5 * (n_side - 1)) * step_deg
        gx, gy = np.meshgrid(grid_1d, grid_1d)
        gx, gy = gx.ravel(), gy.ravel()
        # Convert tile-local tangent offsets to RA/Dec then onto block plane.
        t_plane = _tangent_plane(float(ra_c), float(dec_c))
        sky = t_plane.all_pix2world(np.column_stack([gx, gy]), 0)
        bx, by = plane.all_world2pix(sky, 0).T * 3600.0
        xs.append(bx)
        ys.append(by)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if jitter_arcsec > 0:
        x = x + rng.uniform(-jitter_arcsec, jitter_arcsec, len(x))
        y = y + rng.uniform(-jitter_arcsec, jitter_arcsec, len(y))
    return x.astype(np.float64), y.astype(np.float64)


def build_balrog_truth(
    cfg: dict[str, Any],
    out_path: Path,
    *,
    arms: Sequence[str] = DEFAULT_SHEARS,
    shear_amplitude: float = 0.025,
    spacing_arcsec: float = 18.0,
    jitter_arcsec: float = 4.0,
    mag_range: tuple[float, float] = (19.0, 25.0),
) -> dict[str, np.ndarray]:
    """Generate a sparse jittered-lattice Balrog truth ``.npz`` sampled from SKiLLS."""
    from narcissus.images.five_band.truth import read_skills

    seed = int(cfg.get("seed", 2000)) + 777
    rng = np.random.default_rng(seed)
    centres = np.asarray(cfg["tile_centres"], dtype=float)
    centre = centres.mean(axis=0)
    plane = _tangent_plane(float(centre[0]), float(centre[1]))

    x, y = _lattice_positions(
        centres,
        plane,
        spacing_arcsec=spacing_arcsec,
        jitter_arcsec=jitter_arcsec,
        rng=rng,
    )
    n_gal = len(x)

    skills = read_skills(cfg["skills"], cfg.get("patch_centre", [215.3, -2.95]), half=1.2)
    m_lo, m_hi = mag_range
    ok = (skills["MAG"] >= m_lo) & (skills["MAG"] <= m_hi) & np.isfinite(skills["RE"]) & (skills["RE"] > 0)
    pool = {k: v[ok] for k, v in skills.items()}
    if not len(pool["MAG"]):
        raise RuntimeError(f"No SKiLLS galaxies found in mag_range={mag_range}")
    pick = rng.integers(0, len(pool["MAG"]), size=n_gal)

    mag = pool["MAG"][pick].astype(np.float32)
    z = pool["Z"][pick].astype(np.float32)
    q = np.clip(pool["Q"][pick], 0.05, 1.0)
    hlr = (pool["RE"][pick] * np.sqrt(q)).astype(np.float32)
    sersic_n = np.clip(pool["N"][pick], 0.3, 6.2).astype(np.float32)
    pa = rng.uniform(0.0, 180.0, size=n_gal)
    e = (1.0 - q) / (1.0 + q)
    e1_0 = (e * np.cos(np.radians(2.0 * pa))).astype(np.float32)
    e2_0 = (e * np.sin(np.radians(2.0 * pa))).astype(np.float32)

    truth: dict[str, Any] = {
        "centre": centre.astype(np.float64),
        "gal_X0": x.astype(np.float32),
        "gal_Y0": y.astype(np.float32),
        "gal_MAG": mag,
        "gal_Z": z,
        "gal_HLR": hlr,
        "gal_N": sersic_n,
        "gal_G1": e1_0,
        "gal_G2": e2_0,
        # Empty star arrays: real stars are already present on the real exposures.
        "star_X": np.array([], dtype=np.float32),
        "star_Y": np.array([], dtype=np.float32),
        "star_MAG": np.array([], dtype=np.float32),
    }
    for arm in arms:
        s1, s2 = SHEAR_VECTORS[arm]
        g1, g2 = _compose_ellipticity(
            e1_0, e2_0, s1 * shear_amplitude, s2 * shear_amplitude
        )
        truth[f"gal_X_{arm}"] = x.astype(np.float32)
        truth[f"gal_Y_{arm}"] = y.astype(np.float32)
        truth[f"gal_G1_{arm}"] = g1
        truth[f"gal_G2_{arm}"] = g2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **truth)
    return truth


def inject_ccd_arrays(
    real_img: np.ndarray,
    real_wgt: np.ndarray,
    light: np.ndarray,
    unit_noise: np.ndarray,
    *,
    gain: float = GAIN,
    ceiling: float = CEILING,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply strict Balrog noise ordering on one CCD array.

    Uninjected pixels (``light <= 0``) stay bit-identical to ``real_img`` and
    ``real_wgt``. Injected pixels receive zero-mean source Poisson noise
    ``sqrt(light / gain) * unit_noise`` before adding ``real_img``, saturation
    clipping at ``ceiling``, and inverse-variance update for source shot noise.
    """
    pos = light > 0.0
    if not np.any(pos):
        return real_img.astype(np.float32, copy=True), real_wgt.astype(np.float32, copy=True)
    pos_light = np.maximum(light, np.float32(0.0))
    shot = np.sqrt(pos_light / np.float32(gain)) * unit_noise.astype(np.float32)
    out_img = np.where(
        pos,
        np.minimum(real_img.astype(np.float32) + light + shot, np.float32(ceiling)),
        real_img.astype(np.float32),
    ).astype(np.float32)
    out_wgt = real_wgt.astype(np.float32, copy=True)
    # Binary 0/1 CFIS weight masks stay untouched so SWarp weights injected
    # galaxies identically to real sky galaxies; inverse-variance weights get
    # injected source variance added in quadrature.
    is_binary_mask = bool(np.all((real_wgt == 0.0) | (real_wgt == 1.0)))
    if not is_binary_mask:
        valid_w = pos & (real_wgt > 0.0)
        if np.any(valid_w):
            out_wgt[valid_w] = (
                1.0 / (1.0 / real_wgt[valid_w].astype(np.float64) + pos_light[valid_w] / gain)
            ).astype(np.float32)
    return out_img, out_wgt


def _inject_one_exposure(task: tuple) -> tuple[str, int]:
    """Inject all arms into one real exposure (40 CCDs) and write SP_exp FITS files."""
    exp, cfg, truth_path, real_dir_s, kit_dir_s, out_s, arms, link_rays = task
    from narcissus.images.chip import ChipDrawer, pin_worker, stamp_index
    from narcissus.images.five_band.draw_r import chip_header, on_chip
    from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

    pin_worker()
    real_dir, kit_dir, out = Path(real_dir_s), Path(kit_dir_s), Path(out_s)
    truth = dict(np.load(truth_path))
    plane = _tangent_plane(float(truth["centre"][0]), float(truth["centre"][1]))

    img_p, wgt_p, flg_p = _locate_real_exposure(real_dir, exp)
    kit = np.load(kit_dir / "kit" / "exp" / f"{exp}.npz")
    prim_hdr = fits.Header.fromstring(str(kit["heads"][0]))
    heads = [chip_header(str(t)) for t in kit["heads"][1:]]

    models = {
        c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()))
        for c in range(40)
        if f"psf{c}" in kit.files and kit[f"psf{c}"].size
    }
    good = usable_chips(models)
    wcs_list = [WCS(h) for h in heads]
    centres = np.array([w.all_pix2world([[CCD_NX / 2, CCD_NY / 2]], 1)[0] for w in wcs_list])
    fp_plane = _tangent_plane(*centres.mean(0))
    at = fp_plane.all_world2pix(centres, 0)
    source = [good[int(np.argmin(np.hypot(*(at[good] - at[c]).T)))] for c in range(40)]

    arm_imgs: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
    arm_wgts: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
    flag_planes: list[np.ndarray] = []
    all_binary_wgt = True
    n_injected = 0

    with fits.open(img_p) as f_img, fits.open(wgt_p) as f_wgt, fits.open(flg_p) as f_flg:
        for ccd in range(40):
            hdr = heads[ccd]
            wcs = wcs_list[ccd]
            zp = float(hdr["PHOTZP"])
            real_img = _trim_ccd_array(np.asarray(f_img[ccd + 1].data, dtype=np.float32))
            real_wgt = _trim_ccd_array(np.asarray(f_wgt[ccd + 1].data, dtype=np.float32))
            real_flg = _trim_ccd_array(np.asarray(f_flg[ccd + 1].data)).astype(np.int16)
            flag_planes.append(real_flg)
            if not np.all((real_wgt == 0.0) | (real_wgt == 1.0)):
                all_binary_wgt = False

            m_psf = models[source[ccd]]
            drawer = ChipDrawer(hdr, m_psf.basis.astype(np.float32), m_psf.frame)
            rng = np.random.default_rng([int(cfg.get("seed", 2000)), int(exp), ccd, 91])
            unit = rng.standard_normal(size=real_img.shape, dtype=np.float32)

            idx, px, py = on_chip(wcs, plane, truth["gal_X0"], truth["gal_Y0"])
            if len(idx):
                n_injected += len(idx)
                mag = truth["gal_MAG"][idx]
                hlr = truth["gal_HLR"][idx]
                sersic_n = truth["gal_N"][idx]
                flux = (10.0 ** (-0.4 * (mag.astype(np.float64) - zp))).astype(np.float32)
                s_idx = stamp_index(mag, hlr)

            for arm in arms:
                light = np.zeros(real_img.shape, dtype=np.float32)
                if len(idx):
                    g1 = truth[f"gal_G1_{arm}"][idx]
                    g2 = truth[f"gal_G2_{arm}"][idx]
                    drawer.add(light, px, py, flux, s_idx, (hlr, sersic_n, g1, g2))
                out_i, out_w = inject_ccd_arrays(real_img, real_wgt, light, unit)
                arm_imgs[arm].append(out_i)
                if not all_binary_wgt or arm == arms[0]:
                    arm_wgts[arm].append(out_w)

    def _write_mef(planes: list[np.ndarray], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        hdus = [fits.PrimaryHDU(header=prim_hdr)] + [
            fits.ImageHDU(d, header=h) for d, h in zip(planes, heads)
        ]
        fits.HDUList(hdus).writeto(tmp, overwrite=True)
        os.replace(tmp, path)

    shared_flg = out / "shared" / f"simu_flag-{exp}.fits"
    _write_mef(flag_planes, shared_flg)
    shared_wgt = None
    if all_binary_wgt:
        shared_wgt = out / "shared" / f"simu_weight-{exp}.fits"
        _write_mef(arm_wgts[arms[0]], shared_wgt)

    for arm in arms:
        img_out = out / arm / "images" / "SP_exp" / f"simu_image-{exp}.fits"
        wgt_out = out / arm / "images" / "SP_exp" / f"simu_weight-{exp}.fits"
        flg_out = out / arm / "images" / "SP_exp" / f"simu_flag-{exp}.fits"
        _write_mef(arm_imgs[arm], img_out)
        if shared_wgt is not None:
            wgt_out.parent.mkdir(parents=True, exist_ok=True)
            wgt_out.unlink(missing_ok=True)
            os.link(shared_wgt, wgt_out)
        else:
            _write_mef(arm_wgts[arm], wgt_out)
        flg_out.unlink(missing_ok=True)
        os.link(shared_flg, flg_out)
        if link_rays:
            rays_dir = out / f"{arm}-rays" / "images" / "SP_exp"
            rays_dir.mkdir(parents=True, exist_ok=True)
            for src in (img_out, wgt_out, flg_out):
                dst = rays_dir / src.name
                dst.unlink(missing_ok=True)
                os.link(src, dst)
    return exp, n_injected


def _coadd_real_arm(task: tuple) -> None:
    """SWarp-coadd injected real exposures for one tile and arm with ``sky='mesh'``."""
    tile, arm, out_s, kit_dir_s, swarp_bin, threads, link_rays = task
    from narcissus.images.five_band.draw_r import tile_header
    from narcissus.images.swarp import run_swarp

    out, kit_dir = Path(out_s), Path(kit_dir_s)
    header, exps = tile_header(tile, kit_dir=kit_dir)
    name = tile.replace(".", "-")
    tmp = out / "tmp" / f"swarp-{name}-{arm}"
    sp = out / arm / "images"
    tmp.mkdir(parents=True, exist_ok=True)
    (sp / "SP_tiles").mkdir(parents=True, exist_ok=True)
    image = tmp / f"CFIS_simu_image-{name}.fits"
    weight = tmp / f"CFIS_simu_weight-{name}.fits"
    imgs = [sp / "SP_exp" / f"simu_image-{e}.fits" for e in exps]
    wgts = [sp / "SP_exp" / f"simu_weight-{e}.fits" for e in exps]
    run_swarp(
        imgs,
        wgts,
        image,
        weight,
        header,
        sky="mesh",
        threads=threads,
        swarp=swarp_bin,
        libraries=kit_dir / "lib",
    )
    with fits.open(image, mode="update") as f:
        h = f[0].header
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for line in header["HISTORY"]:
            h.add_history(re.sub(r"(\d{7})p\.fits", r"simu_image-\1.fits", str(line).strip()))
    for src in (weight, image):
        dst = sp / "SP_tiles" / src.name
        shutil.move(src, dst)
        if link_rays:
            rdst = out / f"{arm}-rays" / "images" / "SP_tiles" / src.name
            rdst.parent.mkdir(parents=True, exist_ok=True)
            rdst.unlink(missing_ok=True)
            os.link(dst, rdst)
    shutil.rmtree(tmp, ignore_errors=True)


def _write_real_gaia_slice(
    cfg: dict[str, Any],
    gaia_cat: str | Path | None,
    gaia_dir: Path,
) -> tuple[Path, Path]:
    """Slice real Gaia DR3 stars covering the block's exposures into ``gaia/{pair}/``."""
    gaia_dir.mkdir(parents=True, exist_ok=True)
    star_out = gaia_dir / "gaia_stars.npz"
    bin_out = gaia_dir / "gaia_binaries.npz"
    if not gaia_cat or not Path(gaia_cat).is_file():
        raise FileNotFoundError(
            f"Real-sky Balrog needs a real Gaia star catalogue (gaia_cat={gaia_cat!r}) "
            "so ShapePipe fits the PSF to real stars."
        )
    corners = np.concatenate(
        [np.asarray(c, dtype=float) for c in cfg["exposure_corners"].values()], axis=0
    )
    ra_min, ra_max = float(corners[:, 0].min() - 0.5), float(corners[:, 0].max() + 0.5)
    dec_min, dec_max = float(corners[:, 1].min() - 0.5), float(corners[:, 1].max() + 0.5)

    with h5py.File(gaia_cat, "r") as f:
        ra = f["ra"][:]
        dec = f["dec"][:]
        m = (ra >= ra_min) & (ra <= ra_max) & (dec >= dec_min) & (dec <= dec_max)
        s_ra = ra[m].astype(np.float64)
        s_dec = dec[m].astype(np.float64)
        s_mag = f["phot_g_mean_mag"][m].astype(np.float64)
        s_col = f["bp_rp"][m].astype(np.float64)

    np.savez(star_out, ra=s_ra, dec=s_dec, phot_g_mean_mag=s_mag, bp_rp=s_col)
    np.savez(
        bin_out,
        ra=np.array([], dtype=np.float64),
        dec=np.array([], dtype=np.float64),
        single_ra=s_ra,
        single_dec=s_dec,
    )
    return star_out, bin_out


def draw_real_sky_block(
    block_path: str | Path,
    set_dir: str | Path,
    pair: str,
    *,
    real_dir: str | Path,
    kit_dir: str | Path | None = None,
    arms: Sequence[str] | None = None,
    shear_amplitude: float = 0.025,
    spacing_arcsec: float = 18.0,
    jitter_arcsec: float = 4.0,
    mag_range: tuple[float, float] = (19.0, 25.0),
    gaia_cat: str | Path | None = None,
    swarp: str = "",
    workers: int | None = None,
    work_dir: str | Path | None = None,
    link_rays: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run real-sky Balrog injection for one block pair into ``set_dir``."""
    from narcissus.images.five_band.pipeline import write_constant_dust_map

    set_root = Path(set_dir).resolve()
    cfg = json.loads(Path(block_path).read_text())
    kit_root = Path(kit_dir).resolve() if kit_dir else (set_root / "kit")
    real_root = Path(real_dir).resolve()
    arm_list = list(arms or DEFAULT_SHEARS)

    truth_path = set_root / "truth" / f"{pair}.npz"
    if overwrite or not truth_path.is_file():
        build_balrog_truth(
            cfg,
            truth_path,
            arms=arm_list,
            shear_amplitude=shear_amplitude,
            spacing_arcsec=spacing_arcsec,
            jitter_arcsec=jitter_arcsec,
            mag_range=mag_range,
        )

    images_out = Path(work_dir) if work_dir is not None else (set_root / "images" / pair)
    images_out.mkdir(parents=True, exist_ok=True)
    all_exps = sorted({e for exps in cfg["tile_exposures"].values() for e in exps})
    n_workers = max(1, int(workers or 1))

    exp_tasks = [
        (exp, cfg, str(truth_path), str(real_root), str(kit_root), str(images_out), arm_list, link_rays)
        for exp in all_exps
    ]
    if n_workers > 1 and len(exp_tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(exp_tasks)), mp_context=get_context("spawn")
        ) as pool:
            list(pool.map(_inject_one_exposure, exp_tasks))
    else:
        for t in exp_tasks:
            _inject_one_exposure(t)

    coadd_tasks = [
        (tile, arm, str(images_out), str(kit_root), swarp, max(1, n_workers // max(1, len(arm_list))), link_rays)
        for tile in cfg["tiles"]
        for arm in arm_list
    ]
    if n_workers > 1 and len(coadd_tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(coadd_tasks)), mp_context=get_context("spawn")
        ) as pool:
            list(pool.map(_coadd_real_arm, coadd_tasks))
    else:
        for t in coadd_tasks:
            _coadd_real_arm(t)

    drawn_arms = list(arm_list) + ([f"{a}-rays" for a in arm_list] if link_rays else [])
    (images_out / "arms.txt").write_text("\n".join(drawn_arms) + "\n")

    star_cat, bin_cat = _write_real_gaia_slice(cfg, gaia_cat, set_root / "gaia" / pair)
    dust_path = set_root / "dust" / f"{pair}.fits"
    if overwrite or not dust_path.is_file():
        write_constant_dust_map(dust_path, float(cfg.get("ebv", 0.0)))

    return {
        "pair": pair,
        "tiles": list(cfg["tiles"]),
        "arms": drawn_arms,
        "bg": "real",
        "truth": truth_path,
        "images_dir": images_out,
        "gaia_stars": star_cat,
        "gaia_binaries": bin_cat,
        "dust_map": dust_path,
    }
