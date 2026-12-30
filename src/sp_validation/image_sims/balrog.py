"""Real-sky Balrog injection (``bg: real``) and matched simulated twin (``bg: twin``).

Real-sky Balrog (``bg: real``, ``as_data=True`` by default) modifies ONLY the
science pixels of real UNIONS images so ShapePipe runs with ``input_type: data``
— executing every real-survey step identically to production (Gaia DR4 binary
vetting, serial CTI correction, Gaia DR4 exposure WCS refinement and per-tile
zero points, master-flat bad pixels, all 11 sky masks, and real SFD dust):

- Real CFIS ``r`` exposures stay untrimmed ``(4644, 2112)`` ``int16`` MEFs
  clipped at ``CEILING = 32760`` (preserving overscan, dead ``<= 0``, and
  saturated ``>= 32760`` pixels bit-identical), written lossless ``RICE_1``
  as ``{exp}p.fits.fz`` with original ``weight`` and ``flag`` files symlinked,
  and SWarp-coadded into ``CFIS.{tile}.r.fits`` + ``.r.weight.fits.fz``.
  Injected ``r`` galaxies use ShapePipe's fitted ``stack5`` PSF with full
  ``WING_SIZE = 101`` wings evaluated directly in untrimmed CCD coordinates.
- Real Subaru HSC ``g`` (``calexp-CFIS_{x}_{y}.fits``) and ``z``
  (``WISHES.{x}.{y:03d}.z.fits``) coadds are injected with ShapePipe's own
  ``HscCoadd`` visit-gated PSF (applying ``_VISIT_BOX``, ``_KNOWN_DEAD_AMPS``,
  ``PSF_RUNOFF``, ``PSF_CHANGE``, and ``REJECTED/CLIPPED``), ``missing_light``
  outer wings (``with_missing_light(..., 101)``), chromatic Subaru growth,
  per-tile ``gaia_zp`` flux anchoring, and ``prepare_hsc`` astrometric
  alignment (``galaxy_astrometric_offset`` on bright resolved ``r`` galaxies),
  preserving HDUs 0 and 4+ verbatim.
- Real CFIS ``u`` and Pan-STARRS ``i`` coadds use empirical ``StackedPsf``
  from Gaia stars on the tile with ``gaia_zp`` flux anchoring.

In ``bg: twin`` mode, draws an unsheared simulated five-band sky of the same
tile (``int16`` clipped at ``32760``, same ``stack5`` ``r`` PSF, real tile as
donor on ``g, z, u, i``) and injects the exact same Balrog galaxies, positions,
shears, PSFs, and deterministic shot-noise draws so ``m_real - m_twin``
isolates what the simulations lack of the real sky while cancelling
unsheared-neighbour dilution.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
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
GAIN = 1.585  # Real MegaCam e-/ADU (overridden per CCD by header GAIN when present)
CEILING = 32760.0  # Real MegaCam int16 saturation ceiling (serial_cti / weightmask)
WING_SIZE = 101  # Full r^-3.9 / missing_light PSF wing stamp side [px]
CCD_NX, CCD_NY = 2048, 4612
OVERSCAN_X = 32
DEFAULT_DATASEC = (OVERSCAN_X, OVERSCAN_X + CCD_NX, 0, CCD_NY)  # (x0, x1, y0, y1)
HSC_BANDS = ("g", "z")
BAND_ZP_FALLBACK = {"u": 30.0, "g": 27.0, "r": 30.0, "i": 30.0, "z": 27.0, "z2": 30.0}
SATURATION = {"u": 32760.0, "g": 1500.0, "i": 500000.0, "z": 1500.0, "z2": 500000.0}
# Pan-STARRS z (z2) is drawn with the magnitudes and bulge fraction of Subaru z.
TRUTH_BAND = {"z2": "z"}
COADD_NOISE_COEFF = {
    "z": (-0.0592, 0.0449, -0.0271, 0.0107, -0.0031, 0.0010),
    "g": (-0.0519, 0.0398, -0.0229, 0.0097, -0.0022, 0.0010),
}
_COMPRESSION_KEYS = (
    "ZIMAGE", "ZTENSION", "ZBITPIX", "ZNAXIS", "ZNAXIS1", "ZNAXIS2", "ZTILE1", "ZTILE2",
    "ZCMPTYPE", "ZNAME1", "ZVAL1", "ZNAME2", "ZVAL2", "PCOUNT", "GCOUNT", "BZERO", "BSCALE",
)
_PSF_CCD_RE = re.compile(r"-(\d+)\.psf$")
_DATASEC_RE = re.compile(r"\[(\d+):(\d+),\s*(\d+):(\d+)\]")


def _stable_seed(name: str) -> int:
    """Deterministic 31-bit integer seed from a tile or band name (independent of PYTHONHASHSEED)."""
    return int(hashlib.blake2b(name.encode("utf-8"), digest_size=4).hexdigest(), 16) & 0x7FFFFFFF


def _pin_if_worker() -> None:
    """Pin to one CPU core inside a ProcessPoolExecutor worker (no-op in MainProcess)."""
    from multiprocessing import current_process

    from narcissus.images.chip import pin_worker

    if current_process()._identity:
        pin_worker()


def _parse_datasec(header: fits.Header, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return 0-based ``(x0, x1, y0, y1)`` science bounds for a CCD array."""
    ny, nx = shape
    raw = str(header.get("DATASEC", "") or "")
    m = _DATASEC_RE.search(raw)
    if m:
        x0, x1, y0, y1 = (int(v) for v in m.groups())
        # FITS DATASEC is 1-based inclusive.
        x0_z, x1_z = max(0, x0 - 1), min(nx, x1)
        y0_z, y1_z = max(0, y0 - 1), min(ny, y1)
        if x1_z > x0_z and y1_z > y0_z:
            return x0_z, x1_z, y0_z, y1_z
    if nx >= OVERSCAN_X + CCD_NX and ny >= CCD_NY:
        return OVERSCAN_X, OVERSCAN_X + CCD_NX, 0, CCD_NY
    return 0, nx, 0, ny


def _resolve_kit_root(kit_dir: str | Path | None, set_root: Path) -> Path:
    """Return the parent directory that contains ``kit/`` (matching Narcissus)."""
    if kit_dir is None:
        return set_root
    p = Path(kit_dir).resolve()
    if (p / "kit").is_dir():
        return p
    if p.name == "kit" and ((p / "exp").is_dir() or (p / "dark").is_dir()):
        return p.parent
    return p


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


def _band_zp() -> dict[str, float]:
    try:
        from shapepipe.modules.tractor_package.constants import BAND_ZP

        return dict(BAND_ZP)
    except ImportError:
        return dict(BAND_ZP_FALLBACK)


def _locate_real_exposure(real_dir: Path, exp: str) -> tuple[Path, Path, Path]:
    """Find ``{exp}p{,.weight,.flag}.fits.fz`` or ``simu_{image,weight,flag}-{exp}.fits``."""
    for base in (real_dir, real_dir / "exposures", real_dir / "SP_exp"):
        img = base / f"{exp}p.fits.fz"
        wgt = base / f"{exp}p.weight.fits.fz"
        flg = base / f"{exp}p.flag.fits.fz"
        if img.is_file() and wgt.is_file() and flg.is_file():
            return img, wgt, flg
        s_img = base / f"simu_image-{exp}.fits"
        s_wgt = base / f"simu_weight-{exp}.fits"
        s_flg = base / f"simu_flag-{exp}.fits"
        if s_img.is_file() and s_wgt.is_file() and s_flg.is_file():
            return s_img, s_wgt, s_flg
    raise FileNotFoundError(f"Base exposure {exp} not found under {real_dir}")


def _coadd_filenames(tile: str, band: str) -> list[str]:
    """Survey coadd filenames for ``tile`` and ``band`` (in priority order)."""
    x, y = (int(v) for v in tile.split("."))
    if band == "g":
        return [
            f"calexp-CFIS_{x}_{y}.fits",
            f"calexp-CFIS_{x:03d}_{y:03d}.fits",
        ]
    if band == "z":
        return [
            f"WISHES.{x}.{y:03d}.z.fits",
            f"WISHES.{x:03d}.{y:03d}.z.fits",
        ]
    if band == "u":
        return [f"CFIS.{x:03d}.{y:03d}.u.fits"]
    if band in ("i", "z2"):
        return [f"PSS.DR4gold.{x:03d}.{y:03d}.{band[0]}.fits"]
    if band == "r":
        return [f"CFIS.{x:03d}.{y:03d}.r.fits"]
    raise ValueError(f"Unsupported coadd band: {band!r}")


def _locate_coadd_band(real_dir: Path, tile: str, band: str) -> tuple[Path, Path | None] | None:
    """Locate ``(image_path, weight_path_or_None)`` for ``tile`` and ``band``."""
    names = _coadd_filenames(tile, band)
    for base in (real_dir / "tiles", real_dir / "bands", real_dir):
        for name in names:
            img = base / name
            if not img.is_file():
                continue
            if band in HSC_BANDS:
                return img, None
            for suf in (".weight.fits.fz", ".weight.fits"):
                wgt = img.with_name(img.stem + suf)
                if wgt.is_file():
                    return img, wgt
            return img, None
    return None


def _locate_stack5_psf_source(psf_dir: Path, exp: str) -> Path | None:
    """Find a ShapePipe ``stack5`` PSF tar or unpacked directory for exposure ``exp``."""
    prefix = exp[:2]
    candidates = [
        psf_dir / f"{exp}.tar",
        psf_dir / "exp" / prefix / exp / "psf" / f"{exp}.tar",
        psf_dir / "products" / "exp" / prefix / exp / "psf" / f"{exp}.tar",
        psf_dir / exp / f"{exp}.tar",
        psf_dir / exp,
    ]
    for cand in candidates:
        if cand.is_file() or cand.is_dir():
            return cand
    if list(psf_dir.glob(f"*-{exp}-*.psf")):
        return psf_dir
    return None


def _extract_psf_files(source: Path, exp: str, work_dir: Path) -> dict[int, Path]:
    """Return ``{ccd: psf_path}`` from a tar archive or directory of ``.psf`` files."""
    out: dict[int, Path] = {}
    if source.is_file():
        dst = work_dir / f"psf-{exp}"
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(source, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                m = _PSF_CCD_RE.search(member.name)
                if not m:
                    continue
                ccd = int(m.group(1))
                extracted = tf.extractfile(member)
                if extracted is not None:
                    p = dst / Path(member.name).name
                    p.write_bytes(extracted.read())
                    out[ccd] = p
        return out
    for p in sorted(source.glob(f"*-{exp}-*.psf")):
        m = _PSF_CCD_RE.search(p.name)
        if m:
            out[int(m.group(1))] = p
    return out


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


def _find_color_table(
    cfg: dict[str, Any],
    *,
    kit_root: Path | None = None,
    colors: str | Path | None = None,
) -> Path | None:
    """Locate the COSMOS2020 five-band color & spectral-moment table if available."""
    if colors:
        p = Path(colors)
        if p.is_file():
            return p
    candidates: list[Path] = []
    if kit_root is not None:
        candidates.extend([
            kit_root / "kit" / "deep_counts_and_colors.npz",
            kit_root / "kit" / "cosmos2020_candels_colors.npz",
            kit_root / "deep_counts_and_colors.npz",
            kit_root / "cosmos2020_candels_colors.npz",
        ])
    if cfg.get("counts"):
        candidates.append(Path(cfg["counts"]))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def build_balrog_truth(
    cfg: dict[str, Any],
    out_path: Path,
    *,
    dust_map: str | Path,
    arms: Sequence[str] = DEFAULT_SHEARS,
    shear_amplitude: float = 0.025,
    spacing_arcsec: float = 18.0,
    jitter_arcsec: float = 4.0,
    mag_range: tuple[float, float] = (19.0, 25.0),
    bulge_disk: bool = True,
    kit_dir: str | Path | None = None,
    colors: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Generate a sparse jittered-lattice five-band Balrog truth ``.npz``."""
    from narcissus.images.five_band.truth import (
        dust_changes,
        like_deep_colors,
        read_skills,
    )
    from narcissus.images.morphology import bulge_disk_parameters
    from shapepipe.modules.tractor_package.tile import lookup_ebv

    if not dust_map or not Path(dust_map).is_file():
        raise FileNotFoundError(
            f"build_balrog_truth requires the survey SFD dust map, got {dust_map!r}"
        )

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
    ok = (
        (skills["MAG"] >= m_lo)
        & (skills["MAG"] <= m_hi)
        & np.isfinite(skills["RE"])
        & (skills["RE"] > 0)
    )
    pool = {k: v[ok] for k, v in skills.items()}
    if not len(pool["MAG"]):
        raise RuntimeError(f"No SKiLLS galaxies found in mag_range={mag_range}")
    pick = rng.integers(0, len(pool["MAG"]), size=n_gal)

    mag = pool["MAG"][pick].astype(np.float64)
    z = pool["Z"][pick].astype(np.float64)
    q = np.clip(pool["Q"][pick], 0.05, 1.0)
    hlr = (pool["RE"][pick] * np.sqrt(q)).astype(np.float64)
    sersic_n = np.clip(pool["N"][pick], 0.3, 6.2).astype(np.float64)
    pa = rng.uniform(0.0, 180.0, size=n_gal)
    e = (1.0 - q) / (1.0 + q)
    e1_0 = (e * np.cos(np.radians(2.0 * pa))).astype(np.float32)
    e2_0 = (e * np.sin(np.radians(2.0 * pa))).astype(np.float32)

    gal: dict[str, np.ndarray] = {
        "X0": x.astype(np.float32),
        "Y0": y.astype(np.float32),
        "MAG": mag.astype(np.float32),
        "Z": z.astype(np.float32),
        "HLR": hlr.astype(np.float32),
        "N": sersic_n.astype(np.float32),
        "G1": e1_0,
        "G2": e2_0,
    }
    if "SKILLS_INDEX" in pool:
        gal["SKILLS_INDEX"] = pool["SKILLS_INDEX"][pick].astype(np.int32)

    bd = None
    if bulge_disk:
        bd = bulge_disk_parameters(hlr, sersic_n, q, pa)
        gal |= {
            "BULGE_FRAC": bd["bulge_frac_r"].astype(np.float32),
            "BULGE_HLR": bd["bulge_hlr"].astype(np.float32),
            "DISK_HLR": bd["disk_hlr"].astype(np.float32),
            "BULGE_N": bd["bulge_n"].astype(np.float32),
            "DISK_N": bd["disk_n"].astype(np.float32),
            "DISK_G1": bd["disk_e1"].astype(np.float32),
            "DISK_G2": bd["disk_e2"].astype(np.float32),
            "BG1": bd["bulge_e1"].astype(np.float32),
            "BG2": bd["bulge_e2"].astype(np.float32),
        }

    kit_root = _resolve_kit_root(kit_dir, out_path.parent.parent)
    color_path = _find_color_table(cfg, kit_root=kit_root, colors=colors)
    if color_path is not None:
        color_table = np.load(color_path)
        if "col_r" in color_table.files:
            gal |= like_deep_colors(
                mag, z, sersic_n, color_table, np.random.default_rng([seed, 4]), hlr
            )

    sky_radec = plane.all_pix2world(np.column_stack([x, y]) / 3600.0, 0)
    ebv_arr = lookup_ebv(sky_radec[:, 0], sky_radec[:, 1], dust_map).astype(np.float64)
    if not np.isfinite(ebv_arr).all():
        raise ValueError(f"Dust map {dust_map} has non-finite E(B-V) at injected positions")
    gal["EBV"] = ebv_arr.astype(np.float32)
    shift = dust_changes(ebv_arr)
    for k, v in shift.items():
        if k in gal:
            gal[k] = (gal[k].astype(np.float64) + v).astype(np.float32)
    ebv = float(np.median(ebv_arr))

    layers: dict[str, Any] = {}
    arms_spec: dict[str, Any] = {}
    for arm in arms:
        s1, s2 = SHEAR_VECTORS[arm]
        g1, g2 = _compose_ellipticity(
            e1_0, e2_0, s1 * shear_amplitude, s2 * shear_amplitude
        )
        gal[f"X_{arm}"] = x.astype(np.float32)
        gal[f"Y_{arm}"] = y.astype(np.float32)
        gal[f"G1_{arm}"] = g1
        gal[f"G2_{arm}"] = g2
        if bd is not None:
            dg1, dg2 = _compose_ellipticity(
                bd["disk_e1"], bd["disk_e2"], s1 * shear_amplitude, s2 * shear_amplitude
            )
            bg1, bg2 = _compose_ellipticity(
                bd["bulge_e1"], bd["bulge_e2"], s1 * shear_amplitude, s2 * shear_amplitude
            )
            gal[f"DISK_G1_{arm}"] = dg1
            gal[f"DISK_G2_{arm}"] = dg2
            gal[f"BG1_{arm}"] = bg1
            gal[f"BG2_{arm}"] = bg2
        layers[arm] = ([f"X_{arm}", f"Y_{arm}", f"G1_{arm}", f"G2_{arm}"], None)
        arms_spec[arm] = ([arm], 1)

    truth: dict[str, Any] = {
        "centre": centre.astype(np.float64),
        "ebv": np.float64(ebv),
        "arms": json.dumps({"layers": layers, "arms": arms_spec}),
        **{f"gal_{k}": v for k, v in gal.items()},
        # Empty star arrays: base sky already carries its own stars.
        "star_X": np.array([], dtype=np.float32),
        "star_Y": np.array([], dtype=np.float32),
        "star_MAG": np.array([], dtype=np.float32),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **truth)
    return truth


def _through_serial_traps(
    real_img: np.ndarray, light: np.ndarray, trap_density: tuple[float, float]
) -> np.ndarray:
    """What ``light`` adds to an untrimmed MegaCam chip once it is read out.

    ShapePipe undoes serial charge transfer inefficiency on every real exposure.
    The traps trail an object's charge by an amount that depends on the sky
    and the objects before it in its row, so the light is added to the chip as
    ShapePipe corrects it, and both are read out through ShapePipe's own
    forward transfer: the result is their difference.
    """
    from shapepipe.modules.split_exp_package import serial_cti as cti

    out = np.zeros_like(light, dtype=np.float32)
    x = cti.OVERSCAN_X
    view = np.s_[: cti.ACTIVE_ROWS, x:-x]
    chip, new, res = real_img[view], light[view], out[view]
    middle = chip.shape[1] // 2
    for half, rho in zip((np.s_[:, :middle], np.s_[:, : middle - 1 : -1]), trap_density):
        raw, add, delta = chip[half], new[half], res[half]
        if rho <= 0:
            delta[:] = add
            continue
        sky, rms = cti._sky(raw)
        slices = cti._slices(float(sky) - 4.0 * float(rms))
        clean = np.array(raw, dtype=np.int16, order="C")
        cti._correct_half(clean, rho, 1)
        before, after = np.empty((2, raw.shape[1]), dtype=np.float32)
        for y in np.flatnonzero((add != 0).any(axis=1)):
            row = np.where(raw[y] <= cti.DEAD, sky, np.minimum(clean[y], cti.SATURATED)).astype(np.float32)
            cti._transfer_row(row, before, sky, np.float32(rho), *slices)
            cti._transfer_row(row + add[y], after, sky, np.float32(rho), *slices)
            delta[y] = after - before
    return out


def inject_ccd_arrays(
    real_img: np.ndarray,
    real_wgt: np.ndarray,
    light: np.ndarray,
    unit_noise: np.ndarray,
    *,
    gain: float = GAIN,
    ceiling: float = CEILING,
    as_int16: bool = True,
    datasec: tuple[int, int, int, int] | None = None,
    dither: np.ndarray | None = None,
    trap_density: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply strict Balrog noise ordering on one CCD array.

    When ``as_int16=True`` (the real MegaCam format, required for ``weightmask``
    saturation/bleed detection and ``serial_cti``):
    - Only science pixels inside ``datasec`` with ``light > 0``, ``real_img > 0``
      (not dead), and ``real_img < ceiling`` (not already saturated) are modified.
    - Modified pixels receive zero-mean source Poisson noise
      ``sqrt(light / gain) * unit_noise`` before adding ``real_img``, and are
      clipped to ``[1, int(ceiling)]`` (``32760``) as ``int16``. They are rounded
      up or down at random with the fraction as probability (``dither``, uniform
      in [0, 1)): rounding to the nearest count would drop the light below 0.1
      ADU per pixel, 2 to 4% of a galaxy of r = 24 to 25.
    - With ``trap_density`` (one per half chip) the light is read out through the
      serial register's traps, so that ShapePipe's inverse correction gives back
      what was drawn.
    - Overscan, uninjected sky, dead (``<= 0``), and saturated (``>= 32760``)
      pixels remain bit-identical to ``real_img``.
    """
    pos = light > 0.0
    if datasec is not None:
        x0, x1, y0, y1 = datasec
        in_sci = np.zeros(light.shape, dtype=bool)
        in_sci[y0:y1, x0:x1] = True
        pos = pos & in_sci

    if as_int16:
        base_i16 = np.asarray(real_img, dtype=np.int16)
        ceil_i16 = int(round(ceiling))
        pos_light = np.where(pos, light, np.float32(0.0)).astype(np.float32)
        added = pos_light + np.sqrt(pos_light / np.float32(gain)) * unit_noise.astype(np.float32)
        if trap_density is not None and np.any(pos):
            added = _through_serial_traps(base_i16, added, trap_density)
        active = (added != 0) & (base_i16 > 0) & (base_i16 < ceil_i16)
        if not np.any(active):
            return base_i16.copy(), np.asarray(real_wgt, dtype=np.float32).copy()
        out_img = base_i16.copy()
        up = np.float32(0.5) if dither is None else dither[active]
        out_img[active] = np.clip(
            np.floor(base_i16[active] + added[active] + up), 1.0, float(ceil_i16)
        ).astype(np.int16)
    else:
        if not np.any(pos):
            return (
                np.asarray(real_img, dtype=np.float32).copy(),
                np.asarray(real_wgt, dtype=np.float32).copy(),
            )
        pos_light = np.maximum(light, np.float32(0.0))
        shot = np.sqrt(pos_light / np.float32(gain)) * unit_noise.astype(np.float32)
        out_img = np.where(
            pos,
            np.minimum(np.asarray(real_img, dtype=np.float32) + light + shot, np.float32(ceiling)),
            np.asarray(real_img, dtype=np.float32),
        ).astype(np.float32)
        active = pos

    out_wgt = np.asarray(real_wgt, dtype=np.float32).copy()
    is_binary_mask = bool(np.all((out_wgt == 0.0) | (out_wgt == 1.0)))
    if not is_binary_mask:
        valid_w = active & (out_wgt > 0.0)
        if np.any(valid_w):
            out_wgt[valid_w] = (
                1.0
                / (
                    1.0 / out_wgt[valid_w].astype(np.float64)
                    + np.maximum(light[valid_w], 0.0) / float(gain)
                )
            ).astype(np.float32)
    return out_img, out_wgt


def inject_coadd_arrays(
    base_img: np.ndarray,
    base_var_or_wgt: np.ndarray,
    light: np.ndarray,
    unit_noise: np.ndarray,
    *,
    per_count: float,
    saturation: float,
    is_variance: bool,
    base_mask: np.ndarray | None = None,
    sat_bit: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply strict Balrog noise ordering on a coadd plane."""
    pos = light > 0.0
    if not np.any(pos):
        mask_copy = None if base_mask is None else base_mask.copy()
        return (
            base_img.astype(np.float32, copy=True),
            base_var_or_wgt.astype(np.float32, copy=True),
            mask_copy,
        )
    pos_light = np.maximum(light, np.float32(0.0))
    pc = np.float32(max(float(per_count), 0.0))
    shot = np.sqrt(pos_light * pc) * unit_noise.astype(np.float32)
    base_f = base_img.astype(np.float32)
    sat_f = np.float32(saturation)
    # Leave already-saturated real pixels untouched so bright stars are never clipped downward.
    active = pos & np.isfinite(base_f) & (base_f < sat_f)
    added = base_f + light + shot
    out_img = np.where(active, np.minimum(added, sat_f), base_f).astype(np.float32)
    out_vw = base_var_or_wgt.astype(np.float32, copy=True)
    if is_variance:
        valid = active & np.isfinite(out_vw) & (out_vw > 0.0)
        if np.any(valid):
            out_vw[valid] = (out_vw[valid] + pos_light[valid] * pc).astype(np.float32)
    else:
        valid = active & np.isfinite(out_vw) & (out_vw > 0.0)
        if np.any(valid):
            out_vw[valid] = (
                1.0 / (1.0 / out_vw[valid].astype(np.float64) + pos_light[valid] * float(pc))
            ).astype(np.float32)
    out_mask = None
    if base_mask is not None:
        out_mask = base_mask.copy()
        newly_sat = active & (added >= sat_f)
        if np.any(newly_sat):
            out_mask[newly_sat] |= np.asarray(1 << int(sat_bit), dtype=out_mask.dtype)
    return out_img, out_vw, out_mask


def _correlated_coadd_unit_noise(
    shape: tuple[int, int],
    band: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unit-variance Gaussian noise field with Subaru coadd pixel correlation (or white)."""
    white = rng.standard_normal(size=shape, dtype=np.float32)
    coeffs = COADD_NOISE_COEFF.get(band)
    if not coeffs:
        return white
    ny, nx = shape
    lag = np.arange(1, len(coeffs) + 1)
    c = np.asarray(coeffs, dtype=np.float64)
    ky = np.fft.fftfreq(ny)
    kx = np.fft.rfftfreq(nx)
    ay = 2.0 * np.cos(2.0 * np.pi * ky[:, None] * lag) @ c
    ax = 2.0 * np.cos(2.0 * np.pi * kx[:, None] * lag) @ c
    power = np.maximum(1.0 + ay[:, None] + ax[None, :], 0.0)
    filt = np.sqrt(power).astype(np.float32)
    corr = np.fft.irfft2(np.fft.rfft2(white) * filt, s=shape).astype(np.float32)
    std = float(np.std(corr))
    return corr / np.float32(std) if std > 0 else white


def _measure_coadd_per_count(
    image: np.ndarray,
    variance: np.ndarray,
    bad: np.ndarray,
    band: str,
    header: fits.Header,
) -> float:
    """Estimate photon-noise variance per ADU (``per_count``) from a coadd."""
    if band == "u":
        gain = float(header.get("GAIN", GAIN) or GAIN)
        return 1.0 / gain
    good = (~bad) & np.isfinite(image) & np.isfinite(variance) & (variance > 0.0)
    if not np.any(good):
        return 0.01 if band in HSC_BANDS else 1.0 / GAIN
    step = max(1, image.size // 400_000)
    im_s = image.ravel()[::step]
    va_s = variance.ravel()[::step]
    ok_s = good.ravel()[::step]
    im_g, va_g = im_s[ok_s], va_s[ok_s]
    if im_g.size < 100:
        return 0.01 if band in HSC_BANDS else 1.0 / GAIN
    sky_var = float(np.median(va_g))
    sigma = float(np.sqrt(max(sky_var, 1e-12)))
    bright = (im_g > 10.0 * sigma) & (im_g < 1000.0 * sigma) & (va_g > sky_var)
    if np.count_nonzero(bright) >= 50:
        slope = float(np.median((va_g[bright] - sky_var) / im_g[bright]))
        if np.isfinite(slope) and 1e-6 < slope < 10.0:
            return slope
    return 0.01 if band in HSC_BANDS else 1.0 / GAIN


def _wcs_jacobians(
    header: fits.Header,
    x1: np.ndarray,
    y1: np.ndarray,
) -> np.ndarray:
    """Local 2x2 WCS Jacobian [arcsec/px] at 1-based pixel coordinates ``(x1, y1)``."""
    import galsim
    from narcissus.survey.surveys.unions_conditions import psfex_terms

    nx = int(header.get("NAXIS1", CCD_NX))
    ny = int(header.get("NAXIS2", CCD_NY))
    gwcs = galsim.GSFitsWCS(header=header)
    half = (nx / 2.0, nx / 2.0, ny / 2.0, ny / 2.0)
    gx, gy = (g.ravel() for g in np.meshgrid([1.0, nx / 2.0, float(nx)], [1.0, ny / 2.0, float(ny)]))
    fit = np.linalg.lstsq(
        psfex_terms(half, gx, gy, 6),
        [gwcs.local(galsim.PositionD(float(a), float(b))).getMatrix().ravel() for a, b in zip(gx, gy)],
        rcond=None,
    )[0]
    return (psfex_terms(half, x1, y1, 6) @ fit).reshape(-1, 2, 2).astype(np.float32)


def _stamp_and_fft_for_psf(base_side: int, base_fft: int, psf_side: int) -> tuple[int, int]:
    """Ensure rendered stamp side >= ``psf_side`` and FFT size avoids wraparound."""
    side = max(base_side, psf_side)
    if side % 2 == 0:
        side += 1
    fft = base_fft
    while fft < side + psf_side:
        fft *= 2
    return side, fft


def _render_stamps_on_canvas(
    canvas: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    size: np.ndarray,
    psfs: np.ndarray,
    jac: np.ndarray,
    sersic: tuple | None,
    *,
    one_based: bool,
    growth: np.ndarray | None = None,
    batch: int = 64,
) -> None:
    """Render objects convolved with per-object native-pixel PSF stamps onto ``canvas``."""
    from narcissus.images.chip import STAMPS
    from narcissus.images.fast_jax import (
        _psf_kspace_numpy,
        growth_kspace,
        render_batch_psf_k,
    )

    ny, nx = canvas.shape
    psf_side = int(psfs.shape[-1])
    ix = np.rint(x).astype(int)
    iy = np.rint(y).astype(int)
    dx = (x - ix).astype(np.float32)
    dy = (y - iy).astype(np.float32)
    flux32 = np.asarray(flux, dtype=np.float32)
    jac32 = np.asarray(jac, dtype=np.float32)
    multi = sersic is not None and isinstance(sersic[0], tuple)
    if sersic is None:
        sersic32 = None
    elif multi:
        sersic32 = tuple(tuple(np.asarray(v, np.float32) for v in comp) for comp in sersic)
    else:
        sersic32 = tuple(np.asarray(v, np.float32) for v in sersic)

    origin = 1 if one_based else 0
    for s, (base_side, base_fft) in enumerate(STAMPS):
        side, fft = _stamp_and_fft_for_psf(base_side, base_fft, psf_side)
        half = side // 2
        reaches = (
            (ix - origin > -half)
            & (ix - origin < nx + half)
            & (iy - origin > -half)
            & (iy - origin < ny + half)
        )
        todo = np.flatnonzero((size == s) & (flux32 > 0) & reaches)
        if not len(todo):
            continue
        psf_sub = np.asarray(psfs[todo], dtype=np.float32)
        psf_k_all = _psf_kspace_numpy(psf_sub, fft)
        if growth is not None:
            psf_k_all = psf_k_all + growth[todo, None, None] * growth_kspace(psf_sub, fft)
        nb = min(batch, max(batch >> (2 * s), 8 if fft >= 256 else 16))
        for k0 in range(0, len(todo), nb):
            sub = np.arange(k0, min(k0 + nb, len(todo)))
            i = todo[sub]
            if len(sub) == nb:
                sub_p = sub
                j = i
            else:
                sub_p = np.resize(sub, nb)
                j = todo[sub_p]
            if sersic32 is None:
                s_batch = None
            elif multi:
                s_batch = tuple(tuple(v[j] for v in comp) for comp in sersic32)
            else:
                s_batch = tuple(v[j] for v in sersic32)
            drawn = np.asarray(
                render_batch_psf_k(
                    flux32[j],
                    dx[j],
                    dy[j],
                    psf_k_all[sub_p],
                    s_batch,
                    jac32[j],
                    nx=side,
                    ny=side,
                    fft_size=fft,
                    lanczos=False,
                )
            )[: len(i)]
            x0s = (ix[i] - origin - half).tolist()
            y0s = (iy[i] - origin - half).tolist()
            for x0, y0, stamp in zip(x0s, y0s, drawn):
                if 0 <= x0 and x0 + side <= nx and 0 <= y0 and y0 + side <= ny:
                    canvas[y0 : y0 + side, x0 : x0 + side] += stamp
                else:
                    xl, xh = max(x0, 0), min(x0 + side, nx)
                    yl, yh = max(y0, 0), min(y0 + side, ny)
                    if xl < xh and yl < yh:
                        canvas[yl:yh, xl:xh] += stamp[yl - y0 : yh - y0, xl - x0 : xh - x0]


def _evaluate_stack5_chip_psfs(
    psf_path: Path,
    px: np.ndarray,
    py: np.ndarray,
    *,
    b_ln: np.ndarray | None = None,
    v_dcr: np.ndarray | None = None,
    add_wing: bool = True,
    wing_size: int = WING_SIZE,
    x_shift: float = 0.0,
) -> np.ndarray | None:
    """Evaluate ShapePipe's fitted ``stack5`` PSF stamps at 1-based CCD pixels.

    Note: ShapePipe ``pipeline.py`` always writes ``POLZERO1 = 1024.5`` even on
    untrimmed real exposures, and ``exposures.py:278`` passes raw 1-based
    exposure coordinates directly to ``evaluate_psfex``. On untrimmed real
    exposures (``as_data=True``), ``(px, py)`` are already in that frame
    (``x_shift=0.0``). When evaluating a real-data ``stack5`` model on trimmed
    twin CCDs, pass ``x_shift=OVERSCAN_X``.
    """
    from shapepipe.modules.ngmix_package.exposures import with_wing
    from shapepipe.modules.psfex_interp_package.psfex_interp import (
        GALAXY_SLOT,
        evaluate_psfex,
    )

    with fits.open(psf_path) as hdul:
        hdr = hdul[1].header
        chrom_mode = str(hdr.get("JPSF_CM", "") or "").strip().lower()
        has_chrom = chrom_mode not in ("", "none") and ("STAR_FIELD_STAMPS" in hdul)

    pos = np.column_stack([px + x_shift, py]).astype(np.float64)
    chrom_sed = None
    if has_chrom and b_ln is not None and v_dcr is not None:
        valid = np.isfinite(b_ln) & np.isfinite(v_dcr)
        chrom_sed = (
            np.where(valid, b_ln, 0.0).astype(np.float64),
            np.where(valid, v_dcr, 0.0).astype(np.float64),
            valid,
        )
    stamps = evaluate_psfex(
        str(psf_path),
        pos,
        star_thresh=10,
        chi2_thresh=2.0,
        offsets=None,
        star_field_slot=GALAXY_SLOT,
        chrom_sed=chrom_sed,
    )
    if isinstance(stamps, str):
        return None
    stamps = np.asarray(stamps, dtype=np.float64)
    if add_wing and stamps.shape[-1] >= 41:
        stamps = with_wing(stamps, None, max(int(wing_size), stamps.shape[-1]))
    s = stamps.sum(axis=(1, 2), keepdims=True)
    stamps = np.where(s > 0, stamps / np.where(s > 0, s, 1.0), stamps)
    return stamps.astype(np.float32)


def _galaxy_sersic_for_arm(
    truth: dict[str, np.ndarray],
    idx: np.ndarray,
    arm: str,
    band: str,
    *,
    single_component: bool = False,
) -> tuple:
    """Return bulge+disk or single-Sérsic parameter tuple for ``idx`` in ``arm`` and ``band``."""
    use_bd = (not single_component) and ("gal_BULGE_FRAC" in truth)
    if use_bd:
        from narcissus.images.morphology import band_bulge_fraction

        bf = band_bulge_fraction(truth["gal_BULGE_FRAC"][idx], band).astype(np.float32)
        w_d = (1.0 - bf).astype(np.float32)
        w_b = bf
        d_hlr = truth["gal_DISK_HLR"][idx]
        b_hlr = truth["gal_BULGE_HLR"][idx]
        d_n = truth["gal_DISK_N"][idx]
        b_n = truth["gal_BULGE_N"][idx]
        dg1 = truth[f"gal_DISK_G1_{arm}"][idx]
        dg2 = truth[f"gal_DISK_G2_{arm}"][idx]
        bg1 = truth[f"gal_BG1_{arm}"][idx]
        bg2 = truth[f"gal_BG2_{arm}"][idx]
        return ((w_d, d_hlr, d_n, dg1, dg2), (w_b, b_hlr, b_n, bg1, bg2))
    return (
        truth["gal_HLR"][idx],
        truth["gal_N"][idx],
        truth[f"gal_G1_{arm}"][idx],
        truth[f"gal_G2_{arm}"][idx],
    )


def _on_chip_bounds(
    wcs: WCS,
    plane: WCS,
    gal_x: np.ndarray,
    gal_y: np.ndarray,
    nx: int,
    ny: int,
    margin: float = 130.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project tangent-plane arcsec ``(gal_x, gal_y)`` to 1-based CCD pixels inside ``(nx, ny)``."""
    sky = plane.all_pix2world(np.column_stack([gal_x, gal_y]).astype(np.float64) / 3600.0, 0)
    px, py = wcs.all_world2pix(sky, 1).T
    ok = (px >= 1.0 - margin) & (px <= nx + margin) & (py >= 1.0 - margin) & (py <= ny + margin)
    idx = np.flatnonzero(ok)
    return idx, px[idx].astype(np.float64), py[idx].astype(np.float64)


def _write_mef_compressed_int16(
    prim_hdr: fits.Header,
    planes: list[np.ndarray],
    heads: list[fits.Header],
    path: Path,
) -> None:
    """Write lossless Rice-compressed ``int16`` MEF matching real CFIS ``{exp}p.fits.fz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    hdus: list[Any] = [fits.PrimaryHDU(header=prim_hdr)]
    for data, hdr in zip(planes, heads):
        h = hdr.copy()
        for k in _COMPRESSION_KEYS:
            h.remove(k, ignore_missing=True, remove_all=True)
        hdus.append(
            fits.CompImageHDU(
                np.asarray(data, dtype=np.int16), header=h, compression_type="RICE_1"
            )
        )
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)


def _refined_ccd_headers(path: str | Path) -> list[fits.Header]:
    """CCD headers with the WCS that ShapePipe refined on Gaia (its ``headers-<exp>.npy``)."""
    return [
        fits.Header.fromstring(h.decode("ascii", "ignore") if isinstance(h, bytes) else h)
        for h in (entry["header"] for entry in np.load(path, allow_pickle=True))
    ]


def _inject_one_exposure(task: tuple) -> tuple[str, int, str]:
    """Inject all arms into one base ``r`` exposure (40 CCDs).

    When ``as_data=True``: keeps untrimmed ``(4644, 2112)`` ``int16`` geometry,
    original headers, overscan, dead/saturated pixels, and writes lossless
    ``{arm}/exposures/{exp}p.fits.fz`` + symlinks to original weights/flags.
    When ``as_data=False``: writes trimmed ``int16`` ``image_sims`` layout under
    ``{arm}/images/SP_exp/simu_image-{exp}.fits``.
    """
    (
        exp,
        cfg,
        truth_path,
        real_dir_s,
        kit_root_s,
        out_s,
        arms,
        link_rays,
        psf_dir_s,
        single_component,
        achromatic,
        as_data,
        stack5_x_shift,
        refined_headers,
    ) = task
    from narcissus.images.chip import ChipDrawer, stamp_index
    from narcissus.images.five_band.draw_r import chip_header
    from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

    _pin_if_worker()
    real_dir = Path(real_dir_s)
    kit_root = Path(kit_root_s)
    out = Path(out_s)
    truth = dict(np.load(truth_path))
    plane = _tangent_plane(float(truth["centre"][0]), float(truth["centre"][1]))

    img_p, wgt_p, flg_p = _locate_real_exposure(real_dir, exp)
    kit_path = kit_root / "kit" / "exp" / f"{exp}.npz"
    kit = np.load(kit_path) if kit_path.is_file() else None

    stack5_src = _locate_stack5_psf_source(Path(psf_dir_s), exp) if psf_dir_s else None
    if (as_data or psf_dir_s) and stack5_src is None:
        raise FileNotFoundError(
            f"Missing fitted stack5 PSF for exposure {exp} under {psf_dir_s!r} "
            "(refusing to fall back to PSFEx)"
        )
    psf_mode = "stack5" if stack5_src is not None else "psfex"

    if as_data:
        from shapepipe.modules.split_exp_package.serial_cti import (
            RHO_BY_AMP as trap_density,
        )

    arm_imgs: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
    arm_wgts: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
    flag_planes: list[np.ndarray] = []
    heads: list[fits.Header] = []
    all_binary_wgt = True
    n_injected = 0

    with fits.open(img_p) as f_img:
        prim_hdr = f_img[0].header.copy()
        n_ccds = min(40, len(f_img) - 1)
        if as_data:
            heads = [f_img[c + 1].header.copy() for c in range(n_ccds)]
        elif kit is not None:
            prim_hdr = fits.Header.fromstring(str(kit["heads"][0]))
            heads = [chip_header(str(t)) for t in kit["heads"][1 : n_ccds + 1]]
        else:
            heads = [chip_header(f_img[c + 1].header.tostring()) for c in range(n_ccds)]

    # Galaxies go where ShapePipe will look for them: on the WCS that it refines on
    # Gaia stars. The images keep their delivered headers.
    sky_heads = _refined_ccd_headers(refined_headers) if refined_headers else heads
    wcs_list = [WCS(h) for h in sky_heads]
    centres = np.array(
        [
            w.all_pix2world([[float(h.get("NAXIS1", CCD_NX)) / 2, float(h.get("NAXIS2", CCD_NY)) / 2]], 1)[0]
            for w, h in zip(wcs_list, heads)
        ]
    )
    fp_plane = _tangent_plane(*centres.mean(0))
    at = fp_plane.all_world2pix(centres, 0)

    with tempfile.TemporaryDirectory(prefix=f"balrog-psf-{exp}-") as psf_td:
        stack5_files: dict[int, Path] = {}
        valid_stack5_ccds: list[int] = []
        if stack5_src is not None:
            stack5_files = _extract_psf_files(stack5_src, exp, Path(psf_td))
            probe = np.array([[CCD_NX / 2.0 + OVERSCAN_X, CCD_NY / 2.0]])
            for ccd, p in sorted(stack5_files.items()):
                if _evaluate_stack5_chip_psfs(p, probe[:, 0], probe[:, 1], add_wing=False) is not None:
                    valid_stack5_ccds.append(ccd)
            if not valid_stack5_ccds:
                raise RuntimeError(
                    f"No usable fitted stack5 PSF CCDs for exposure {exp} in {stack5_src} "
                    "(refusing to fall back to PSFEx)"
                )

        psfex_models: dict[int, Any] = {}
        psfex_source: list[int] = []
        if psf_mode == "psfex":
            if kit is None:
                raise FileNotFoundError(
                    f"No stack5 PSF in {psf_dir_s!r} and no fallback kit/exp/{exp}.npz"
                )
            psfex_models = {
                c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()))
                for c in range(n_ccds)
                if f"psf{c}" in kit.files and kit[f"psf{c}"].size
            }
            good = usable_chips(psfex_models)
            psfex_source = [good[int(np.argmin(np.hypot(*(at[good] - at[c]).T)))] for c in range(n_ccds)]

        has_r_chrom = (not achromatic) and ("gal_B_LN" in truth) and ("gal_V_DCR" in truth)

        with fits.open(img_p) as f_img, fits.open(wgt_p) as f_wgt, fits.open(flg_p) as f_flg:
            for ccd in range(n_ccds):
                hdr = heads[ccd]
                wcs = wcs_list[ccd]
                zp = float(hdr["PHOTZP"])
                gain_ccd = float(hdr.get("GAIN", GAIN) or GAIN)

                raw_img = np.asarray(f_img[ccd + 1].data)
                raw_wgt = np.asarray(f_wgt[ccd + 1].data, dtype=np.float32)
                raw_flg = np.asarray(f_flg[ccd + 1].data, dtype=np.int16)
                if as_data:
                    real_img = np.asarray(raw_img, dtype=np.int16)
                    real_wgt = raw_wgt
                    real_flg = raw_flg
                    datasec = _parse_datasec(hdr, real_img.shape)
                else:
                    real_img = np.asarray(_trim_ccd_array(raw_img), dtype=np.int16)
                    real_wgt = _trim_ccd_array(raw_wgt)
                    real_flg = _trim_ccd_array(raw_flg).astype(np.int16)
                    datasec = None
                flag_planes.append(real_flg)
                if not np.all((real_wgt == 0.0) | (real_wgt == 1.0)):
                    all_binary_wgt = False

                ny_c, nx_c = real_img.shape
                rng = np.random.default_rng([int(cfg.get("seed", 2000)), int(exp), ccd, 91])
                unit = rng.standard_normal(size=real_img.shape, dtype=np.float32)
                dither = rng.random(size=real_img.shape, dtype=np.float32)

                idx, px, py = _on_chip_bounds(
                    wcs, plane, truth["gal_X0"], truth["gal_Y0"], nx_c, ny_c
                )
                psf_stamps = None
                if len(idx):
                    n_injected += len(idx)
                    mag = truth["gal_MAG"][idx]
                    hlr = truth["gal_HLR"][idx]
                    if (not single_component) and ("gal_DISK_HLR" in truth):
                        s_idx = stamp_index(
                            mag, np.maximum(truth["gal_DISK_HLR"][idx], truth["gal_BULGE_HLR"][idx])
                        )
                    else:
                        s_idx = stamp_index(mag, hlr)
                    flux = (10.0 ** (-0.4 * (mag.astype(np.float64) - zp))).astype(np.float32)

                    if psf_mode == "stack5":
                        use_ccd = (
                            ccd
                            if ccd in valid_stack5_ccds
                            else valid_stack5_ccds[
                                int(np.argmin(np.hypot(*(at[valid_stack5_ccds] - at[ccd]).T)))
                            ]
                        )
                        psf_stamps = _evaluate_stack5_chip_psfs(
                            stack5_files[use_ccd],
                            px,
                            py,
                            b_ln=truth["gal_B_LN"][idx] if has_r_chrom else None,
                            v_dcr=truth["gal_V_DCR"][idx] if has_r_chrom else None,
                            add_wing=True,
                            wing_size=WING_SIZE,
                            x_shift=stack5_x_shift,
                        )
                        jac = _wcs_jacobians(sky_heads[ccd], px, py)
                    else:
                        m_psf = psfex_models[psfex_source[ccd]]
                        drawer = ChipDrawer(hdr, m_psf.basis.astype(np.float32), m_psf.frame)

                for arm in arms:
                    light = np.zeros(real_img.shape, dtype=np.float32)
                    if len(idx):
                        sersic = _galaxy_sersic_for_arm(
                            truth, idx, arm, "r", single_component=single_component
                        )
                        if psf_mode == "stack5" and psf_stamps is not None:
                            _render_stamps_on_canvas(
                                light, px, py, flux, s_idx, psf_stamps, jac, sersic, one_based=True
                            )
                        else:
                            drawer.add(light, px, py, flux, s_idx, sersic)
                    out_i, out_w = inject_ccd_arrays(
                        real_img,
                        real_wgt,
                        light,
                        unit,
                        gain=gain_ccd,
                        ceiling=CEILING,
                        as_int16=True,
                        datasec=datasec,
                        dither=dither,
                        trap_density=trap_density[ccd] if as_data else None,
                    )
                    arm_imgs[arm].append(out_i)
                    if not as_data and (not all_binary_wgt or arm == arms[0]):
                        arm_wgts[arm].append(out_w)

    if as_data:
        for arm in arms:
            exp_dir = out / arm / "exposures"
            exp_dir.mkdir(parents=True, exist_ok=True)
            _write_mef_compressed_int16(
                prim_hdr, arm_imgs[arm], heads, exp_dir / f"{exp}p.fits.fz"
            )
            for src, name in ((wgt_p, f"{exp}p.weight.fits.fz"), (flg_p, f"{exp}p.flag.fits.fz")):
                dst = exp_dir / name
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(src.resolve(), dst)
        return exp, n_injected, psf_mode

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
    return exp, n_injected, psf_mode


def _coadd_real_arm(task: tuple) -> None:
    """Write one tile's ``r`` coadd for one arm.

    On real images (``as_data``) it is the survey's delivered coadd plus what the
    injected light changes: SWarp of the injected exposures minus SWarp of the
    real ones, both with SWarp's own sky map. Without injected light it is the
    delivered coadd. The simulated twin is coadded from its exposures.
    """
    tile, arm, out_s, kit_root_s, real_dir_s, swarp_bin, threads, link_rays, as_data = task
    from narcissus.images.swarp import run_swarp

    out, kit_root, real_dir = Path(out_s), Path(kit_root_s), Path(real_dir_s)
    # Read tile r header from real coadd (preferred for as_data) or kit header.
    r_loc = _locate_coadd_band(real_dir, tile, "r")
    if r_loc is not None:
        with fits.open(r_loc[0]) as fh:
            h_idx = 1 if len(fh) > 1 and fh[0].data is None else 0
            header = fh[h_idx].header.copy()
        exps = sorted(set(re.findall(r"\b(\d{7})p\.fits\b", "\n".join(str(x) for x in header.get("HISTORY", [])))))
    else:
        from narcissus.images.five_band.draw_r import tile_header

        header, exps = tile_header(tile, kit_dir=kit_root)

    name = tile.replace(".", "-")
    tmp = out / "tmp" / f"swarp-{name}-{arm}"
    tmp.mkdir(parents=True, exist_ok=True)

    if as_data:
        # Decompressed copies: SWarp reads uncompressed MEFs.
        def swarp_of(exposures: Path) -> np.ndarray:
            imgs, wgts = [], []
            for e in exps:
                for kind, paths in (("p", imgs), ("p.weight", wgts)):
                    paths.append(tmp / f"{e}{kind}.fits")
                    with fits.open(exposures / f"{e}{kind}.fits.fz") as fi:
                        fits.HDUList(
                            [fits.PrimaryHDU(header=fi[0].header)]
                            + [fits.ImageHDU(h.data, header=h.header) for h in fi[1:]]
                        ).writeto(paths[-1], overwrite=True)
            run_swarp(
                imgs, wgts, tmp / "r.fits", tmp / "r.weight.fits", header, sky="mesh",
                threads=threads, swarp=swarp_bin, libraries=kit_root / "lib",
            )
            return fits.getdata(tmp / "r.fits").astype(np.float32)

        real_exps = _locate_real_exposure(real_dir, exps[0])[0].parent
        added = swarp_of(out / arm / "exposures") - swarp_of(real_exps)
        tiles_dir = out / arm / "tiles"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        real_coadd, real_weight = r_loc
        for k in _COMPRESSION_KEYS:
            header.remove(k, ignore_missing=True, remove_all=True)
        fits.PrimaryHDU(
            fits.getdata(real_coadd, h_idx).astype(np.float32) + added, header=header
        ).writeto(tiles_dir / real_coadd.name, overwrite=True)
        link = tiles_dir / real_weight.name
        link.unlink(missing_ok=True)
        os.symlink(real_weight.resolve(), link)
        shutil.rmtree(tmp, ignore_errors=True)
        return

    sp = out / arm / "images"
    (sp / "SP_tiles").mkdir(parents=True, exist_ok=True)
    image = tmp / f"CFIS_simu_image-{name}.fits"
    weight = tmp / f"CFIS_simu_weight-{name}.fits"
    imgs = [sp / "SP_exp" / f"simu_image-{e}.fits" for e in exps]
    wgts = [sp / "SP_exp" / f"simu_weight-{e}.fits" for e in exps]
    run_swarp(
        imgs, wgts, image, weight, header, sky="mesh", threads=threads,
        swarp=swarp_bin, libraries=kit_root / "lib",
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


class Uninjected:
    """What ShapePipe measured on the real images before anything was injected.

    ``root`` holds the products of a ShapePipe run of the block's tiles with
    ``shards.publish_exp`` (PSF models, photometry), and in ``kept/`` the files
    that ShapePipe deletes at its end: ``headers-<exp>.npy``, the exposures' WCS
    refined on Gaia, and ``<tile>/hsc_{g,z}.pkl``, the Subaru coadds with their
    offset from ``r`` and the light that their PSF misses.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def headers(self, exp: str) -> Path:
        return self.root / "kept" / f"headers-{exp}.npy"

    def zero_points(self, tile: str) -> dict[str, float]:
        """Magnitude of one count of drawn light, such that ShapePipe reads it back.

        ShapePipe multiplies its fluxes by the tie to Gaia's stars (``gaia_zp``) and by the
        light that the stars have beyond its PSF stamp (``psf_wing_corr``). The stacked PSF
        that ``u``, ``i`` and ``z2`` are drawn with ends at that stamp, so its zero point
        leaves out both. The Subaru PSF is drawn with that light in it.
        """
        import pyarrow.parquet as pq

        rel = Path("tiles") / tile[:2] / tile / f"tractor_phot-{tile}.parquet"
        path = next(
            (p for p in (self.root / "products" / rel, self.root / rel) if p.is_file()),
            self.root / "products" / rel,
        )
        metadata = pq.read_schema(path).metadata
        found = next(
            record
            for value in metadata.values()
            if value.startswith(b"{") and "gaia_zp" in (record := json.loads(value))
        )
        zero_points = {}
        for b, zp in _band_zp().items():
            zp -= float(found["gaia_zp"].get(b, {}).get("d_mag", 0.0))
            if b != "r" and b not in HSC_BANDS and b in found["band_info"]:
                zp -= 2.5 * np.log10(found["band_info"][b]["psf_wing_corr"])
            zero_points[b] = float(zp)
        return zero_points

    def subaru(self, tile: str, band: str) -> tuple[tuple[float, float], np.ndarray]:
        """The coadd's offset from ``r`` [arcsec] and the light that its PSF misses."""
        from shapepipe.utilities.hsc import HscCoadd

        coadd = HscCoadd.load_prepared(self.root / "kept" / tile / f"hsc_{band}.pkl")
        return (
            (float(coadd.offset.dra_arcsec), float(coadd.offset.ddec_arcsec)),
            np.asarray(coadd.missing_light, dtype=np.float64),
        )


def _measure_hsc_offset_and_missing_light(
    coadd_path: Path,
    donor_catalogue: Path | None,
) -> tuple[tuple[float, float] | None, np.ndarray | None]:
    """Compute exact ``prepare_hsc`` astrometric ``r_offset`` and ``missing_light`` curve."""
    if donor_catalogue is None or not donor_catalogue.is_file():
        return None, None
    from shapepipe.utilities.hsc import (
        HscCoadd,
        galaxy_astrometric_offset,
        missing_light,
    )

    with h5py.File(donor_catalogue, "r") as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        cat = {
            k: f[k][:][first]
            for k in ("XWIN_WORLD", "YWIN_WORLD", "FLAGS", "SNR_WIN", "FLUX_RADIUS")
            if k in f
        }
    if not {"XWIN_WORLD", "YWIN_WORLD", "FLAGS", "SNR_WIN", "FLUX_RADIUS"}.issubset(cat):
        return None, None
    bright = (cat["FLAGS"] == 0) & (cat["SNR_WIN"] > 50)
    if np.count_nonzero(bright) < 20:
        return None, None
    radius = cat["FLUX_RADIUS"]
    counts, edges = np.histogram(radius[bright], bins=np.arange(0.5, 6.0, 0.05))
    locus = edges[int(np.argmax(counts))] + 0.025
    ref = bright & (radius > 1.3 * locus)
    star = bright & (cat["SNR_WIN"] > 500) & (np.abs(radius / locus - 1.0) < 0.1)

    coadd = HscCoadd(coadd_path)
    off = galaxy_astrometric_offset(coadd, cat["XWIN_WORLD"][ref], cat["YWIN_WORLD"][ref])
    offset_as = (float(off.dra_arcsec), float(off.ddec_arcsec))
    if np.count_nonzero(star) < 5:
        raise RuntimeError(
            f"Too few clean stars ({int(np.count_nonzero(star))}) in {donor_catalogue} "
            f"to measure HSC missing_light on {coadd_path}"
        )
    ml_curve = np.asarray(
        missing_light(
            coadd,
            cat["XWIN_WORLD"][star],
            cat["YWIN_WORLD"][star],
            cat["XWIN_WORLD"],
            cat["YWIN_WORLD"],
        ),
        dtype=np.float64,
    )
    return offset_as, ml_curve


def _evaluate_hsc_coadd_psfs(
    coadd_path: Path,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    missing_light_curve: np.ndarray | None = None,
    wing_size: int = WING_SIZE,
    whole_of_unit_sum: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ShapePipe's visit-gated ``HscCoadd`` PSF (+ ``missing_light`` wings).

    On a real coadd the whole PSF has unit sum, because ShapePipe ties to Gaia the fluxes
    that it fits with the wings in its PSF. On a simulated one the core has unit sum and the
    wings come on top, as Narcissus draws the stars that ShapePipe ties to there.
    """
    from shapepipe.utilities.hsc import HscCoadd, with_missing_light

    coadd = HscCoadd(coadd_path)
    bundle = coadd.extract_stamps(ra_deg, dec_deg, stamp_size=51, eval_psf=True)
    valid = np.asarray(bundle.valid, dtype=bool)
    n = len(ra_deg)
    use_ml = missing_light_curve is not None and np.any(np.isfinite(missing_light_curve))
    out_side = max(int(wing_size), 51) if use_ml else 51
    out = np.zeros((n, out_side, out_side), dtype=np.float32)
    for i in np.flatnonzero(valid):
        psf = np.asarray(bundle.psf[i], dtype=np.float64)
        s = psf.sum()
        if not (np.isfinite(s) and s > 0):
            valid[i] = False
            continue
        psf = psf / s
        if use_ml:
            psf = with_missing_light(psf, missing_light_curve, out_side)
            if whole_of_unit_sum:
                psf = psf / psf.sum()
        out[i] = psf.astype(np.float32)
    return out, valid


def _inject_one_coadd_band(task: tuple) -> tuple[str, str, int]:
    """Inject all shear arms into one base multi-band coadd (``g, z, u, i``).

    - HSC ``g`` and ``z``: uses ShapePipe's own ``HscCoadd`` visit-gated PSF +
      ``missing_light`` wings (``101 x 101``) + chromatic Subaru growth +
      ``prepare_hsc`` astrometric alignment + ``gaia_zp`` flux anchoring,
      preserving HDUs 0 and 4+ verbatim.
    - ``u`` and ``i``: stacks ``StackedPsf`` from Gaia stars with ``gaia_zp``
      flux anchoring.
    """
    (
        tile,
        band,
        cfg,
        truth_path,
        base_img_s,
        base_wgt_s,
        out_s,
        arms,
        gaia_star_s,
        single_component,
        achromatic,
        coadd_offset_arcsec,
        missing_light_curve,
        zp,
        as_data,
    ) = task
    from narcissus.images.chip import stamp_index
    from narcissus.images.five_band.draw_coadd import StackedPsf
    from narcissus.images.psf.chromatic import chip_psf_moments, subaru_growth

    _pin_if_worker()
    base_img_p = Path(base_img_s)
    base_wgt_p = Path(base_wgt_s) if base_wgt_s else None
    out = Path(out_s)
    truth = dict(np.load(truth_path))
    plane = _tangent_plane(float(truth["centre"][0]), float(truth["centre"][1]))

    truth_band = TRUTH_BAND.get(band, band)
    mag_key = f"gal_MAG_{truth_band}"
    if mag_key not in truth:
        raise KeyError(
            f"Balrog truth {truth_path} lacks {mag_key!r}; ensure kit/deep_counts_and_colors.npz is staged."
        )

    is_hsc = band in HSC_BANDS
    if is_hsc:
        with fits.open(base_img_p) as hdul:
            img_hdr = hdul[1].header.copy()
            mask_hdr = hdul[2].header.copy()
            var_hdr = hdul[3].header.copy()
            base_img = np.asarray(hdul[1].data, dtype=np.float32)
            base_mask = np.asarray(hdul[2].data)
            base_var = np.asarray(hdul[3].data, dtype=np.float32)
            sat_bit = int(mask_hdr.get("MP_SAT", 1))
            bad_bit = int(mask_hdr.get("MP_BAD", 0))
            nodata_bit = int(mask_hdr.get("MP_NO_DATA", 8))
            bad = ((base_mask & ((1 << bad_bit) | (1 << nodata_bit))) != 0) | (~np.isfinite(base_var)) | (base_var <= 0)
        wcs = WCS(img_hdr, naxis=2)
        per_count = _measure_coadd_per_count(base_img, base_var, bad, band, img_hdr)
    else:
        with fits.open(base_img_p) as hdul:
            h_idx = 1 if len(hdul) > 1 and hdul[0].data is None else 0
            img_hdr = hdul[h_idx].header.copy()
            base_img = np.asarray(hdul[h_idx].data, dtype=np.float32)
        if base_wgt_p is not None and base_wgt_p.is_file():
            with fits.open(base_wgt_p) as wh:
                w_idx = 1 if len(wh) > 1 and wh[0].data is None else 0
                base_wgt = np.asarray(wh[w_idx].data, dtype=np.float32)
        else:
            base_wgt = np.ones_like(base_img, dtype=np.float32)
        wcs = WCS(img_hdr, naxis=2)
        bad = (~np.isfinite(base_wgt)) | (base_wgt <= 0.0)
        var_est = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, base_wgt)).astype(np.float32)
        per_count = _measure_coadd_per_count(base_img, var_est, bad, band, img_hdr)

    ny, nx = base_img.shape
    sky_radec = plane.all_pix2world(
        np.column_stack([truth["gal_X0"], truth["gal_Y0"]]).astype(np.float64) / 3600.0, 0
    )
    if coadd_offset_arcsec is not None:
        dra_as, ddec_as = coadd_offset_arcsec
        # galaxy_astrometric_offset returns HSC - reference, so adding it
        # places injected galaxies in the coadd's frame where prepare_hsc
        # aligns them back onto r.
        cosd = np.cos(np.radians(sky_radec[:, 1]))
        sky_radec[:, 0] = (sky_radec[:, 0] + dra_as / (3600.0 * np.maximum(cosd, 1e-6))) % 360.0
        sky_radec[:, 1] = sky_radec[:, 1] + ddec_as / 3600.0

    qx_all, qy_all = wcs.all_world2pix(sky_radec, 0).T
    margin = 130.0
    on = (qx_all >= -margin) & (qx_all < nx + margin) & (qy_all >= -margin) & (qy_all < ny + margin)
    idx = np.flatnonzero(on)
    qx = qx_all[idx].astype(np.float64)
    qy = qy_all[idx].astype(np.float64)

    mag_b = truth[mag_key][idx].astype(np.float64)
    if band == "z2" and "gal_MAG_i" in truth:
        # Pan-STARRS z2 - HSC z color term (Narcissus draw_coadd.Z2_COLOR[0] = 0.15).
        mag_b = mag_b + 0.15 * (truth["gal_MAG_i"][idx].astype(np.float64) - mag_b)
    mag_r = truth["gal_MAG"][idx].astype(np.float64)
    if (not single_component) and ("gal_DISK_HLR" in truth):
        hlr_s = np.maximum(truth["gal_DISK_HLR"][idx], truth["gal_BULGE_HLR"][idx])
    else:
        hlr_s = truth["gal_HLR"][idx]
    s_idx = stamp_index(np.minimum(mag_r, mag_b), hlr_s)
    flux = (10.0 ** (-0.4 * (mag_b - zp))).astype(np.float32)

    growth = None
    if len(idx):
        jac = _wcs_jacobians(img_hdr, qx + 1.0, qy + 1.0)
        pixel_scale = float(np.median(np.abs(np.linalg.det(jac)) ** 0.5))
        if is_hsc:
            psf_stamps, psf_valid = _evaluate_hsc_coadd_psfs(
                base_img_p,
                sky_radec[idx, 0],
                sky_radec[idx, 1],
                missing_light_curve=missing_light_curve,
                wing_size=WING_SIZE,
                whole_of_unit_sum=as_data,
            )
            flux = np.where(psf_valid, flux, np.float32(0.0)).astype(np.float32)
            mom_key = f"gal_B_LN_HSC_{band.upper()}"
            if (not achromatic) and (mom_key in truth):
                b_ln = truth[mom_key][idx].astype(np.float64)
                c = psf_stamps.shape[-1] // 2
                core = psf_stamps[:, c - 25 : c + 26, c - 25 : c + 26]
                area = np.array(
                    [
                        chip_psf_moments(p, pixel_scale=pixel_scale)[2] if v else 1.0
                        for p, v in zip(core, psf_valid)
                    ],
                    dtype=np.float64,
                )
                growth = subaru_growth(band, b_ln, area).astype(np.float32)
        else:
            # Build empirical StackedPsf from Gaia stars on this coadd.
            if str(gaia_star_s).endswith((".h5", ".hdf5")):
                with h5py.File(gaia_star_s, "r") as gf:
                    ra_s, dec_s, gmag = gf["ra"][:], gf["dec"][:], gf["phot_g_mean_mag"][:]
                ra0, dec0 = float(truth["centre"][0]), float(truth["centre"][1])
                cosd = max(float(np.cos(np.radians(dec0))), 1e-6)
                near_s = (
                    (np.abs(dec_s - dec0) < 0.35)
                    & (np.abs((ra_s - ra0 + 180.0) % 360.0 - 180.0) * cosd < 0.35)
                    & (gmag >= 17.0)
                    & (gmag <= 21.5)
                )
                sx, sy = wcs.all_world2pix(np.column_stack([ra_s[near_s], dec_s[near_s]]), 0).T
                ok_s = (sx >= 30) & (sx < nx - 30) & (sy >= 30) & (sy < ny - 30)
                sx, sy = sx[ok_s], sy[ok_s]
            else:
                gcat = np.load(gaia_star_s)
                sx, sy = wcs.all_world2pix(np.column_stack([gcat["ra"], gcat["dec"]]), 0).T
                gmag = gcat["phot_g_mean_mag"]
                ok_s = (
                    (sx >= 30) & (sx < nx - 30) & (sy >= 30) & (sy < ny - 30)
                    & (gmag >= 17.0) & (gmag <= 21.5)
                )
                sx, sy = sx[ok_s], sy[ok_s]
            # Subtract coadd sky pedestal before stacking empirical PSF stars
            # (matches narcissus.images.five_band.draw_coadd.read_donor).
            from shapepipe.modules.tractor_package import tile as _survey_tile

            img_cal, ivar_cal, _ = _survey_tile.calibrate_band(
                base_img.copy(),
                np.where(bad, 0.0, base_wgt).astype(np.float32),
                ~bad,
                cell=min(200, ny, nx),
                inplace=True,
            )
            s_psf = StackedPsf(img_cal, ivar_cal, sx, sy)
            psf_stamps = np.stack(
                [
                    s_psf.evaluate(
                        float(np.clip(a, 0.0, nx - 1.0)), float(np.clip(b, 0.0, ny - 1.0))
                    )
                    for a, b in zip(qx, qy)
                ]
            ).astype(np.float32)
    else:
        jac = np.empty((0, 2, 2), dtype=np.float32)
        psf_stamps = np.empty((0, 51, 51), dtype=np.float32)

    # Deterministic seed across processes (no randomized Python hash()).
    rng = np.random.default_rng([int(cfg.get("seed", 2000)), _stable_seed(tile), _stable_seed(band), 93])
    unit_corr = _correlated_coadd_unit_noise(base_img.shape, band, rng)

    out_name = _coadd_filenames(tile, band)[0]
    sub_dir = "tiles" if as_data else "bands"
    n_active = int(np.count_nonzero(flux > 0))

    if is_hsc:
        # Keep the base HSC FITS open while writing each arm so variable-length
        # array (VLA) columns in the LSST PSF/SkyWcs archive HDUs (4+) keep
        # their heap backing intact.
        with fits.open(base_img_p) as base_hdul:
            extra_hdus = list(base_hdul[4:])
            for arm in arms:
                light = np.zeros(base_img.shape, dtype=np.float32)
                if n_active > 0:
                    sersic = _galaxy_sersic_for_arm(
                        truth, idx, arm, truth_band, single_component=single_component
                    )
                    _render_stamps_on_canvas(
                        light, qx, qy, flux, s_idx, psf_stamps, jac, sersic,
                        one_based=False, growth=growth,
                    )
                out_i, out_v, out_m = inject_coadd_arrays(
                    base_img,
                    base_var,
                    light,
                    unit_corr,
                    per_count=per_count,
                    saturation=SATURATION[band],
                    is_variance=True,
                    base_mask=base_mask,
                    sat_bit=sat_bit,
                )
                dst_dir = out / arm / sub_dir
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / out_name
                tmp = dst.with_suffix(".tmp")
                out_hdul = fits.HDUList([
                    base_hdul[0],
                    fits.ImageHDU(out_i, header=img_hdr),
                    fits.ImageHDU(out_m, header=mask_hdr),
                    fits.ImageHDU(out_v, header=var_hdr),
                    *extra_hdus,
                ])
                out_hdul.writeto(tmp, overwrite=True)
                os.replace(tmp, dst)
    else:
        for arm in arms:
            light = np.zeros(base_img.shape, dtype=np.float32)
            if n_active > 0:
                sersic = _galaxy_sersic_for_arm(
                    truth, idx, arm, truth_band, single_component=single_component
                )
                _render_stamps_on_canvas(
                    light, qx, qy, flux, s_idx, psf_stamps, jac, sersic,
                    one_based=False,
                )
            out_i, out_w, _ = inject_coadd_arrays(
                base_img,
                base_wgt,
                light,
                unit_corr,
                per_count=per_count,
                saturation=SATURATION[band],
                is_variance=False,
            )
            dst_dir = out / arm / sub_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / out_name
            tmp_i = dst.with_suffix(".tmp")
            fits.PrimaryHDU(out_i, header=img_hdr).writeto(tmp_i, overwrite=True)
            os.replace(tmp_i, dst)
            w_dst = dst.with_name(dst.stem + ".weight.fits")
            tmp_w = w_dst.with_suffix(".tmp")
            fits.PrimaryHDU(out_w, header=img_hdr).writeto(tmp_w, overwrite=True)
            os.replace(tmp_w, w_dst)

    return tile, band, n_active


def _draw_twin_unsheared_r_exposure(task: tuple) -> str:
    """Render one unsheared simulated background ``r`` exposure (``int16``, ceiling 32760)."""
    (
        exp,
        cfg,
        bg_truth_path,
        bright_path_s,
        kit_root_s,
        bg_out_s,
        delivered_s,
        psf_dir_s,
        achromatic,
        single_component,
        stack5_x_shift,
    ) = task
    from narcissus.images.bright_stars import add_stars, bleed
    from narcissus.images.chip import ChipDrawer, stamp_index
    from narcissus.images.delivered import CEILING as DELIV_CEIL
    from narcissus.images.delivered import cosmic_rays, sky_level, sky_photon_noise
    from narcissus.images.five_band.draw_r import (
        DEAD_PIXEL,
        FAINT_LIGHT,
        chip_header,
    )
    from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

    _pin_if_worker()
    kit_root = Path(kit_root_s)
    bg_out = Path(bg_out_s)
    truth = dict(np.load(bg_truth_path))
    bright = dict(np.load(bright_path_s)) if bright_path_s else None
    rays_table = dict(np.load(delivered_s)) if delivered_s else None
    plane = _tangent_plane(float(truth["centre"][0]), float(truth["centre"][1]))

    kit = np.load(kit_root / "kit" / "exp" / f"{exp}.npz")
    prim_hdr = fits.Header.fromstring(str(kit["heads"][0]))
    heads = [chip_header(str(t)) for t in kit["heads"][1:]]
    n_ccds = min(40, len(heads))
    heads = heads[:n_ccds]
    wcs_list = [WCS(h) for h in heads]
    centres = np.array(
        [
            w.all_pix2world(
                [[float(h.get("NAXIS1", CCD_NX)) / 2, float(h.get("NAXIS2", CCD_NY)) / 2]], 1
            )[0]
            for w, h in zip(wcs_list, heads)
        ]
    )
    fp_plane = _tangent_plane(*centres.mean(0))
    at = fp_plane.all_world2pix(centres, 0)
    rms_list = [float(r) / FAINT_LIGHT for r in cfg["rms"][exp][:n_ccds]]
    # Output is int16 clipped at [0, DELIV_CEIL], so always add the physical sky
    # pedestal matching rms (otherwise negative sky noise clips to 0).
    level = sky_level(float(np.median(rms_list)))

    # Always load PSFEx models so bright_stars.add_stars has a valid ChipDrawer.
    psfex_models = {
        c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()))
        for c in range(n_ccds)
        if f"psf{c}" in kit.files and kit[f"psf{c}"].size
    }
    good_psfex = usable_chips(psfex_models)
    psfex_source = [good_psfex[int(np.argmin(np.hypot(*(at[good_psfex] - at[c]).T)))] for c in range(n_ccds)]

    stack5_src = _locate_stack5_psf_source(Path(psf_dir_s), exp) if psf_dir_s else None
    if psf_dir_s and stack5_src is None:
        raise FileNotFoundError(
            f"Missing fitted stack5 PSF for exposure {exp} under {psf_dir_s!r} "
            "(refusing to fall back to PSFEx)"
        )
    psf_mode = "stack5" if stack5_src is not None else "psfex"

    imgs: list[np.ndarray] = []
    wgts: list[np.ndarray] = []
    flgs: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix=f"twin-psf-{exp}-") as psf_td:
        stack5_files: dict[int, Path] = {}
        valid_ccds: list[int] = []
        if stack5_src is not None:
            stack5_files = _extract_psf_files(stack5_src, exp, Path(psf_td))
            probe = np.array([[CCD_NX / 2.0 + stack5_x_shift, CCD_NY / 2.0]])
            for ccd, p in sorted(stack5_files.items()):
                if _evaluate_stack5_chip_psfs(p, probe[:, 0], probe[:, 1], add_wing=False) is not None:
                    valid_ccds.append(ccd)
            if not valid_ccds:
                raise RuntimeError(
                    f"No usable fitted stack5 PSF CCDs for exposure {exp} in {stack5_src} "
                    "(refusing to fall back to PSFEx)"
                )

        has_g_chrom = (not achromatic) and ("gal_B_LN" in truth) and ("gal_V_DCR" in truth)
        has_s_chrom = (not achromatic) and ("star_B_LN" in truth) and ("star_V_DCR" in truth)
        bright_exp_idx = None
        if bright is not None and "exposure" in bright:
            matches = np.flatnonzero(bright["exposure"] == exp)
            if len(matches):
                bright_exp_idx = int(matches[0])

        for ccd in range(n_ccds):
            hdr = heads[ccd]
            wcs = wcs_list[ccd]
            zp = float(hdr["PHOTZP"])
            gain_ccd = float(hdr.get("GAIN", GAIN) or GAIN)
            rms = rms_list[ccd]
            flag = np.asarray(kit["flag"][ccd], dtype=np.int16)
            ny_c, nx_c = flag.shape
            light = np.zeros((ny_c, nx_c), dtype=np.float32)

            m_psf = psfex_models[psfex_source[ccd]]
            drawer = ChipDrawer(hdr, m_psf.basis.astype(np.float32), m_psf.frame)

            if psf_mode == "stack5":
                use_ccd = (
                    ccd
                    if ccd in valid_ccds
                    else valid_ccds[int(np.argmin(np.hypot(*(at[valid_ccds] - at[ccd]).T)))]
                )
                psf_path = stack5_files[use_ccd]

            # 1. Background stars (unsheared).
            si, spx, spy = _on_chip_bounds(wcs, plane, truth["star_X"], truth["star_Y"], nx_c, ny_c)
            if len(si):
                smag = truth["star_MAG"][si]
                sflux = (10.0 ** (-0.4 * (smag.astype(np.float64) - zp))).astype(np.float32)
                ssz = np.zeros(len(si), dtype=int)
                if psf_mode == "stack5":
                    s_psfs = _evaluate_stack5_chip_psfs(
                        psf_path,
                        spx,
                        spy,
                        b_ln=truth["star_B_LN"][si] if has_s_chrom else None,
                        v_dcr=truth["star_V_DCR"][si] if has_s_chrom else None,
                        add_wing=True,
                        wing_size=WING_SIZE,
                        x_shift=stack5_x_shift,
                    )
                    if s_psfs is not None:
                        _render_stamps_on_canvas(
                            light, spx, spy, sflux, ssz, s_psfs, _wcs_jacobians(hdr, spx, spy),
                            None, one_based=True,
                        )
                else:
                    drawer.add(light, spx, spy, sflux, ssz, None)

            # 2. Offline bright stars (exact draw_r.py signature).
            if bright is not None and bright_exp_idx is not None:
                bx, by = wcs.all_world2pix(
                    np.column_stack([bright["ra"], bright["dec"]]), 1
                ).T
                near_b = (
                    (bx > -3000) & (bx < nx_c + 3000) & (by > -3000) & (by < ny_c + 3000)
                )
                if np.any(near_b):
                    bflux = (10.0 ** (-0.4 * (bright["star_r"][near_b] - zp))).astype(np.float32)
                    wing_p, halo_p = bright["light"][bright_exp_idx]
                    center = tuple(
                        float(v)
                        for v in wcs.all_world2pix([[hdr["CRVAL1"], hdr["CRVAL2"]]], 1)[0]
                    )
                    add_stars(
                        light,
                        drawer,
                        bx[near_b],
                        by[near_b],
                        bflux,
                        float(wing_p),
                        float(halo_p),
                        center,
                    )

            # 3. Unsheared background galaxies (all SKiLLS+COSMOS2020 r < 27).
            gi, gpx, gpy = _on_chip_bounds(wcs, plane, truth["gal_X0"], truth["gal_Y0"], nx_c, ny_c)
            if len(gi):
                gmag = truth["gal_MAG"][gi]
                gflux = (10.0 ** (-0.4 * (gmag.astype(np.float64) - zp))).astype(np.float32)
                use_bd = (not single_component) and ("gal_BULGE_FRAC" in truth)
                if use_bd:
                    from narcissus.images.morphology import band_bulge_fraction

                    bf = band_bulge_fraction(truth["gal_BULGE_FRAC"][gi], "r").astype(np.float32)
                    gsz = stamp_index(
                        gmag, np.maximum(truth["gal_DISK_HLR"][gi], truth["gal_BULGE_HLR"][gi])
                    )
                    sersic: tuple = (
                        ((1.0 - bf), truth["gal_DISK_HLR"][gi], truth["gal_DISK_N"][gi],
                         truth["gal_DISK_G1"][gi], truth["gal_DISK_G2"][gi]),
                        (bf, truth["gal_BULGE_HLR"][gi], truth["gal_BULGE_N"][gi],
                         truth["gal_BG1"][gi], truth["gal_BG2"][gi]),
                    )
                else:
                    gsz = stamp_index(gmag, truth["gal_HLR"][gi])
                    sersic = (
                        truth["gal_HLR"][gi], truth["gal_N"][gi],
                        truth["gal_G1"][gi], truth["gal_G2"][gi],
                    )
                if psf_mode == "stack5":
                    g_psfs = _evaluate_stack5_chip_psfs(
                        psf_path,
                        gpx,
                        gpy,
                        b_ln=truth["gal_B_LN"][gi] if has_g_chrom else None,
                        v_dcr=truth["gal_V_DCR"][gi] if has_g_chrom else None,
                        add_wing=True,
                        wing_size=WING_SIZE,
                        x_shift=stack5_x_shift,
                    )
                    if g_psfs is not None:
                        _render_stamps_on_canvas(
                            light, gpx, gpy, gflux, gsz, g_psfs, _wcs_jacobians(hdr, gpx, gpy),
                            sersic, one_based=True,
                        )
                else:
                    drawer.add(light, gpx, gpy, gflux, gsz, sersic)

            if bright is not None:
                light = bleed(light + level) - level

            rng = np.random.default_rng([int(cfg.get("seed", 2000)), int(exp), ccd, 0])
            sky_noise = sky_photon_noise(rms, rng, light.shape)
            src_noise = np.sqrt(np.maximum(light, np.float32(0.0)) / np.float32(gain_ccd)) * rng.standard_normal(
                light.shape, dtype=np.float32
            )
            base = light + np.float32(level) + sky_noise + src_noise
            if rays_table is not None:
                rays = rms * cosmic_rays(
                    rays_table,
                    np.random.default_rng([int(cfg.get("seed", 2000)), int(exp), ccd, 1]),
                    shape=light.shape,
                )
                img = np.clip(np.rint(base + rays), 0, DELIV_CEIL).astype(np.int16)
            else:
                img = np.clip(np.rint(base), 0, DELIV_CEIL).astype(np.int16)
            img[(flag & DEAD_PIXEL) != 0] = 0
            wgt = np.where(flag == 0, np.float32(1.0), np.float32(0.0))
            imgs.append(img)
            wgts.append(wgt)
            flgs.append(flag)

    def _write_mef(planes: list[np.ndarray], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        hdus = [fits.PrimaryHDU(header=prim_hdr)] + [
            fits.ImageHDU(d, header=h) for d, h in zip(planes, heads)
        ]
        fits.HDUList(hdus).writeto(tmp, overwrite=True)
        os.replace(tmp, path)

    _write_mef(imgs, bg_out / "exposures" / f"simu_image-{exp}.fits")
    _write_mef(wgts, bg_out / "exposures" / f"simu_weight-{exp}.fits")
    _write_mef(flgs, bg_out / "exposures" / f"simu_flag-{exp}.fits")
    return exp


def _inject_into_base_sky(
    cfg: dict[str, Any],
    truth_path: Path,
    base_dir: Path,
    kit_root: Path,
    images_out: Path,
    arm_list: list[str],
    *,
    bands: Sequence[str] = (),
    psf_dir: str | Path | None = None,
    gaia_stars_path: Path,
    donor_catalogue: str | Path | None = None,
    donor_hsc_paths: dict[str, str] | None = None,
    uninjected: Uninjected | None = None,
    swarp: str = "",
    workers: int = 1,
    link_rays: bool = True,
    single_component: bool = False,
    achromatic: bool = False,
    stack5_x_shift: float = 0.0,
) -> dict[str, Any]:
    """Shared injection driver onto either real sky or unsheared simulated twin sky."""
    as_data = uninjected is not None
    images_out.mkdir(parents=True, exist_ok=True)
    all_exps = sorted({e for exps in cfg["tile_exposures"].values() for e in exps})
    n_workers = max(1, int(workers or 1))
    psf_dir_s = str(Path(psf_dir).resolve()) if psf_dir else ""

    exp_tasks = [
        (
            exp,
            cfg,
            str(truth_path),
            str(base_dir),
            str(kit_root),
            str(images_out),
            arm_list,
            link_rays,
            psf_dir_s,
            single_component,
            achromatic,
            as_data,
            stack5_x_shift,
            str(uninjected.headers(exp)) if as_data else "",
        )
        for exp in all_exps
    ]
    if n_workers > 1 and len(exp_tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(exp_tasks)), mp_context=get_context("spawn")
        ) as pool:
            exp_results = list(pool.map(_inject_one_exposure, exp_tasks))
    else:
        exp_results = [_inject_one_exposure(t) for t in exp_tasks]

    coadd_tasks = [
        (
            tile,
            arm,
            str(images_out),
            str(kit_root),
            str(base_dir),
            swarp,
            max(1, n_workers // max(1, len(arm_list))),
            link_rays,
            as_data,
        )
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

    extra_bands = [b for b in bands if b != "r"]
    donor_cat_p = Path(donor_catalogue) if donor_catalogue else None
    band_tasks = []
    injected_bands: dict[str, list[str]] = {t: ["r"] for t in cfg["tiles"]}
    for tile in cfg["tiles"]:
        zp_map = uninjected.zero_points(tile) if as_data else _band_zp()
        for band in extra_bands:
            located = _locate_coadd_band(base_dir, tile, band)
            if located is None:
                continue
            b_img, b_wgt = located
            offset_as: tuple[float, float] | None = None
            ml_curve: np.ndarray | None = None
            if band in HSC_BANDS and as_data:
                offset_as, ml_curve = uninjected.subaru(tile, band)
            elif band in HSC_BANDS:
                # For twin mode, reuse the baseline's prepared missing_light if
                # available, else measure on the real donor coadd (never the
                # simulated coadd, whose stars do not match donor_catalogue).
                kept_pkl = (Path(psf_dir_s) / "kept" / tile / f"hsc_{band}.pkl") if psf_dir_s else None
                if kept_pkl is not None and kept_pkl.is_file():
                    ml_curve = Uninjected(psf_dir_s).subaru(tile, band)[1]
                else:
                    ml_src = (
                        Path(donor_hsc_paths[band])
                        if (donor_hsc_paths and band in donor_hsc_paths)
                        else b_img
                    )
                    ml_curve = _measure_hsc_offset_and_missing_light(ml_src, donor_cat_p)[1]
            band_tasks.append((
                tile,
                band,
                cfg,
                str(truth_path),
                str(b_img),
                str(b_wgt) if b_wgt is not None else "",
                str(images_out),
                arm_list,
                str(gaia_stars_path),
                single_component,
                achromatic,
                offset_as,
                ml_curve,
                float(zp_map[band]),
                as_data,
            ))
            injected_bands[tile].append(band)

    if band_tasks:
        if n_workers > 1 and len(band_tasks) > 1:
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(band_tasks), 4), mp_context=get_context("spawn")
            ) as pool:
                list(pool.map(_inject_one_coadd_band, band_tasks))
        else:
            for t in band_tasks:
                _inject_one_coadd_band(t)

    drawn_arms = (
        list(arm_list)
        if as_data
        else list(arm_list) + ([f"{a}-rays" for a in arm_list] if link_rays else [])
    )
    (images_out / "arms.txt").write_text("\n".join(drawn_arms) + "\n")
    return {
        "arms": drawn_arms,
        "psf_modes": {e: m for e, _, m in exp_results},
        "injected_bands": injected_bands,
    }


def draw_real_sky_block(
    block_path: str | Path,
    set_dir: str | Path,
    pair: str,
    *,
    real_dir: str | Path,
    uninjected: str | Path,
    dust_map: str | Path,
    kit_dir: str | Path | None = None,
    arms: Sequence[str] | None = None,
    bands: Sequence[str] = ("u", "g", "i", "z", "z2"),
    shear_amplitude: float = 0.025,
    spacing_arcsec: float = 18.0,
    jitter_arcsec: float = 4.0,
    mag_range: tuple[float, float] = (19.0, 25.0),
    bulge_disk: bool = True,
    achromatic: bool = False,
    gaia_cat: str | Path,
    swarp: str = "",
    workers: int | None = None,
    work_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run multi-band real-sky Balrog injection for one block pair into ``set_dir``.

    ``uninjected`` is a ShapePipe run of the same tiles without injected galaxies
    (:class:`Uninjected`), ``dust_map`` the survey's SFD E(B-V) HEALPix map,
    and ``gaia_cat`` Gaia's stars (HDF5).
    """
    set_root = Path(set_dir).resolve()
    cfg = json.loads(Path(block_path).read_text())
    kit_root = _resolve_kit_root(kit_dir, set_root)
    real_root = Path(real_dir).resolve()
    arm_list = list(arms or DEFAULT_SHEARS)

    truth_path = set_root / "truth" / f"{pair}.npz"
    if overwrite or not truth_path.is_file():
        build_balrog_truth(
            cfg,
            truth_path,
            dust_map=dust_map,
            arms=arm_list,
            shear_amplitude=shear_amplitude,
            spacing_arcsec=spacing_arcsec,
            jitter_arcsec=jitter_arcsec,
            mag_range=mag_range,
            bulge_disk=bulge_disk,
            kit_dir=kit_root,
        )

    images_out = Path(work_dir) if work_dir is not None else (set_root / "images" / pair)

    inj = _inject_into_base_sky(
        cfg,
        truth_path,
        real_root,
        kit_root,
        images_out,
        arm_list,
        bands=bands,
        psf_dir=uninjected,
        gaia_stars_path=Path(gaia_cat),
        uninjected=Uninjected(uninjected),
        swarp=swarp,
        workers=workers or 1,
        single_component=not bulge_disk,
        achromatic=achromatic,
    )

    return {
        "pair": pair,
        "tiles": list(cfg["tiles"]),
        "arms": inj["arms"],
        "bg": "real",
        "psf_modes": inj["psf_modes"],
        "injected_bands": inj["injected_bands"],
        "truth": truth_path,
        "images_dir": images_out,
    }


def draw_twin_sky_block(
    block_path: str | Path,
    set_dir: str | Path,
    pair: str,
    *,
    real_dir: str | Path,
    dust_map: str | Path,
    donor_catalogue: str | Path | None = None,
    truth_source: str | Path | None = None,
    kit_dir: str | Path | None = None,
    delivered: str | Path = "",
    arms: Sequence[str] | None = None,
    bands: Sequence[str] = ("u", "g", "i", "z", "z2"),
    psf_dir: str | Path | None = None,
    stack5_from_data: bool = True,
    shear_amplitude: float = 0.025,
    spacing_arcsec: float = 18.0,
    jitter_arcsec: float = 4.0,
    mag_range: tuple[float, float] = (19.0, 25.0),
    bulge_disk: bool = True,
    bright_stars: bool = True,
    achromatic: bool = False,
    gaia_cat: str | Path | None = None,
    swarp: str = "",
    workers: int | None = None,
    work_dir: str | Path | None = None,
    link_rays: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Draw the matched simulated twin of a real-sky Balrog block (``bg: twin``).

    Draws an unsheared five-band simulated sky for the exact same tile (using
    the same ``stack5`` PSF on ``r`` and the real tile as donor for ``g, z, u, i, z2``
    with its exact embedded HSC PSF archives and real SFD dust map) and injects
    the exact same Balrog truth galaxies, positions, shears, PSFs, and
    deterministic shot-noise seeds.
    """
    from narcissus.images.five_band.bright_stars import build_bright_stars
    from narcissus.images.five_band.draw_coadd import draw_coadd_bands
    from narcissus.images.five_band.hsc_psf import attach_hsc_psf_in_place
    from narcissus.images.five_band.pipeline import dust_of_donor
    from narcissus.images.five_band.truth import build_truth, resolve_counts_path
    from narcissus.survey.surveys.stars import write_gaia_from_truth

    set_root = Path(set_dir).resolve()
    cfg = json.loads(Path(block_path).read_text())
    kit_root = _resolve_kit_root(kit_dir, set_root)
    real_root = Path(real_dir).resolve()
    arm_list = list(arms or DEFAULT_SHEARS)
    n_workers = max(1, int(workers or 1))
    donor_tile = str(cfg.get("donor") or cfg["tiles"][0])
    # Twin exposures are trimmed (2048x4612), so shift +OVERSCAN_X when evaluating
    # stack5 PSFs fitted on untrimmed real-data (2112x4644) exposures.
    stack5_x_shift = float(OVERSCAN_X) if stack5_from_data else 0.0

    # 0. Real SFD dust map of this tile (for both background truth and ShapePipe).
    dust_path = set_root / "dust" / f"{pair}.fits"
    if overwrite or not dust_path.is_file():
        dust_of_donor(dust_map, donor_tile, np.mean(cfg["tile_centres"], 0), dust_path)

    # 1. Exact same Balrog truth as the real-sky run (reuse truth_source if provided).
    truth_path = set_root / "truth" / f"{pair}.npz"
    if truth_source is not None and Path(truth_source).is_file():
        if Path(truth_source).resolve() != truth_path.resolve():
            truth_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(truth_source, truth_path)
    elif overwrite or not truth_path.is_file():
        build_balrog_truth(
            cfg,
            truth_path,
            dust_map=dust_path,
            arms=arm_list,
            shear_amplitude=shear_amplitude,
            spacing_arcsec=spacing_arcsec,
            jitter_arcsec=jitter_arcsec,
            mag_range=mag_range,
            bulge_disk=bulge_disk,
            kit_dir=kit_root,
        )

    # 2. Unsheared simulated background population (SKiLLS + COSMOS2020 r < 27 + stars).
    bg_truth_path = set_root / "truth" / f"{pair}_twin_bg.npz"
    if overwrite or not bg_truth_path.is_file():
        def _unsheared_arm(x, y, e1, e2, flux, mag, z, disk=None, bulge=None):
            group = np.arange(len(x), dtype=np.int32)
            cols: dict[str, np.ndarray] = {}
            layers = {"0": (["X0", "Y0", "G1", "G2"], None)}
            return group, cols, layers, {"bg0": (["0"], 1)}

        counts_path = resolve_counts_path(cfg, kit_dir=kit_root)
        build_truth(
            cfg,
            bg_truth_path,
            dust_map=dust_path,
            make_arms=_unsheared_arm,
            counts=counts_path,
            bulge_disk=bulge_disk,
            binaries=True,
        )

    bright_path: Path | str = ""
    if bright_stars:
        bright_path = set_root / "bright_stars" / f"{pair}.npz"
        if overwrite or not bright_path.is_file():
            build_bright_stars(cfg, bright_path, gaia=gaia_cat, kit_dir=kit_root)

    gaia_dir = set_root / "gaia" / pair
    seed = int(pair) if pair.isdigit() else int(cfg.get("seed", 0))
    star_cat, bin_cat = write_gaia_from_truth(
        [bg_truth_path],
        gaia_dir,
        seed=seed,
        bright_stars_paths=[bright_path] if bright_path else None,
    )

    # 3. Render unsheared simulated background exposures & coadds into a work dir.
    images_out = Path(work_dir) if work_dir is not None else (set_root / "images" / pair)
    bg_root = images_out / "_twin_bg"
    bg_root.mkdir(parents=True, exist_ok=True)
    psf_dir_s = str(Path(psf_dir).resolve()) if psf_dir else ""
    all_exps = sorted({e for exps in cfg["tile_exposures"].values() for e in exps})
    bg_exp_tasks = [
        (
            exp,
            cfg,
            str(bg_truth_path),
            str(bright_path) if bright_path else "",
            str(kit_root),
            str(bg_root),
            str(delivered) if delivered else "",
            psf_dir_s,
            achromatic,
            not bulge_disk,
            stack5_x_shift,
        )
        for exp in all_exps
    ]
    if n_workers > 1 and len(bg_exp_tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(bg_exp_tasks)), mp_context=get_context("spawn")
        ) as pool:
            list(pool.map(_draw_twin_unsheared_r_exposure, bg_exp_tasks))
    else:
        for t in bg_exp_tasks:
            _draw_twin_unsheared_r_exposure(t)

    donor_paths: dict[str, str] = {}
    extra_bands = [b for b in bands if b != "r"]
    if extra_bands:
        real_tiles_dir = (real_root / "tiles") if (real_root / "tiles").is_dir() else real_root
        if not donor_catalogue:
            raise ValueError(
                "bg='twin' with extra bands requires donor_catalogue (real tile final_cat) "
                "so draw_coadd_bands can read the tile's depth, noise correlation, and PSF wings."
            )
        donor_paths = draw_coadd_bands(
            cfg,
            bg_truth_path,
            bg_root,
            donor=donor_tile,
            real_dir=real_tiles_dir,
            catalogue=donor_catalogue,
            bands=extra_bands,
            arms=["bg0"],
            bright_stars=bright_path,
            single_component=not bulge_disk,
            achromatic=achromatic,
            workers=n_workers,
            kit_dir=kit_root,
            skills_glob=cfg.get("skills"),
        )
        bg_bands_dir = bg_root / "bg0" / "bands"
        if "g" in donor_paths:
            g_files = sorted(bg_bands_dir.glob("calexp-CFIS_*.fits"))
            if g_files:
                attach_hsc_psf_in_place(donor_paths["g"], g_files)
        if "z" in donor_paths:
            z_files = sorted(bg_bands_dir.glob("WISHES.*.z.fits"))
            if z_files:
                attach_hsc_psf_in_place(donor_paths["z"], z_files)
        tiles_link = bg_root / "tiles"
        if tiles_link.exists() or tiles_link.is_symlink():
            if tiles_link.is_symlink():
                tiles_link.unlink()
            else:
                shutil.rmtree(tiles_link)
        os.symlink(bg_bands_dir, tiles_link)

    # 4. Inject the exact same Balrog galaxies into the unsheared simulated sky.
    inj = _inject_into_base_sky(
        cfg,
        truth_path,
        bg_root,
        kit_root,
        images_out,
        arm_list,
        bands=bands,
        psf_dir=psf_dir,
        gaia_stars_path=star_cat,
        donor_catalogue=donor_catalogue,
        donor_hsc_paths=donor_paths,
        swarp=swarp,
        workers=n_workers,
        link_rays=link_rays,
        single_component=not bulge_disk,
        achromatic=achromatic,
        stack5_x_shift=stack5_x_shift,
    )

    shutil.rmtree(bg_root, ignore_errors=True)

    return {
        "pair": pair,
        "tiles": list(cfg["tiles"]),
        "arms": inj["arms"],
        "bg": "twin",
        "psf_modes": inj["psf_modes"],
        "injected_bands": inj["injected_bands"],
        "truth": truth_path,
        "bg_truth": bg_truth_path,
        "images_dir": images_out,
        "gaia_stars": star_cat,
        "gaia_binaries": bin_cat,
        "dust_map": dust_path,
    }
