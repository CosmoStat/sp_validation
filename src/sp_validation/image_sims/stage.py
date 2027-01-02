"""Self-staging of UNIONS image-simulation inputs from public and CADC archive sources.

Fetches or builds every input that ``workflow/rules/image_sims.smk`` and
``sp_validation.image_sims.generate`` need on a cluster that has none of our
files, mirroring how ShapePipe's ``stage_cadc.py`` stages real survey data:

- Shared five-band kit tables (``residual_prior.npz``, ``cosmic_rays.npz``,
  ``cosmos2020_candels_colors.npz``, ``deep_counts_and_colors.npz``,
  ``trial/stars_r.npz``, ``trial/val.npz``) from CADC VOSpace
  (``vos:cfis/weak_lensing/ShapePipe/image-sims/kit/``).
- SKiLLS galaxy feathers from ``${unions_imsim}/skills`` (CADC VOSpace fallback).
- Public auxiliary products: photo-z weights from GitHub releases, SFD dust map
  from Zenodo, and Gaia DR3 colours from CADC VOSpace (when ``bright_stars``).
- Real CFIS r-band tile headers (HTTP range fetch of FITS header blocks from
  ``tiles_DR6/``), real exposure headers/flags/RMS (``pitcairn/`` + ``flags/``)
  and exposure PSFEx models (``exp_psf/<exp>.tar``) assembled into
  ``kit/exp/<exp>.npz`` and ``blocks/<pair>.json``.
- Optionally keeps full real exposures (image, weight, flag) under
  ``real/exposures/`` for real-sky Balrog injection (``bg: real``), and
  optional donor ``u, g, i, z`` coadds under ``real/``.

Usage::

    python -m sp_validation.image_sims.stage stage_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import re
import ssl
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from .. import data_roots

VAULT = "https://ws-cadc.canfar.net/vault/files/cfis"
IMSIM_VAULT = f"{VAULT}/weak_lensing/ShapePipe/image-sims"
AUX_VAULT = f"{VAULT}/weak_lensing/ShapePipe/aux"
def _default_cert() -> Path:
    """Locate the CADC client certificate even when apptainer overrides ``$HOME``."""
    if env := os.environ.get("CADC_CERT"):
        return Path(env).expanduser()
    home_cert = Path.home() / ".ssl" / "cadcproxy.pem"
    if home_cert.is_file():
        return home_cert
    try:
        pw = pwd.getpwuid(os.getuid())
        for base in (Path(pw.pw_dir), Path("/home") / pw.pw_name):
            cand = base / ".ssl" / "cadcproxy.pem"
            if cand.is_file():
                return cand
    except KeyError:
        pass
    return home_cert


DEFAULT_CERT = _default_cert()

# Shared public / archive files (same sources as ShapePipe's stage_cadc.py).
PUBLIC_AUX: dict[str, tuple[str, str | None]] = {
    "frostz_bundle-v4-own.npz": (
        "https://github.com/CosmoStat/shapepipe/releases/download/"
        "frostz-weights-v4/frostz_bundle-v4-own.npz",
        "635541816311b5fa947ceb47dccdae29",
    ),
    "sfd_ebv.fits": (
        "https://zenodo.org/api/records/8207175/files/sfd_ebv.fits/content",
        "37b0464c01a692a86f1714564f011432",
    ),
    "gaia_dr3_colours_unions.h5": (
        f"{AUX_VAULT}/gaia_dr3_unions.h5",
        "282642630bfe4a2dc6984d32fa0c84ec",
    ),
}

# Five-band Narcissus kit files on CADC VOSpace: relpath under kit/ -> (vault name, md5).
KIT_FILES: dict[str, tuple[str, str]] = {
    "residual_prior.npz": ("residual_prior.npz", "c90cc85038e082506ccfff69d9bee521"),
    "cosmic_rays.npz": (
        "cosmic_rays_uncapped_202701.npz",
        "81001f159cfd69c55a29b30cf2266eb6",
    ),
    "cosmos2020_candels_colors.npz": (
        "cosmos2020_candels_colors.npz",
        "e69cbc1cf8062340c28fe5e411e0c400",
    ),
    "deep_counts_and_colors.npz": (
        "deep_counts_and_colors.npz",
        "6756cf7a8939be9c3fcd15834153007d",
    ),
    "trial/stars_r.npz": ("stars_r.npz", "a4e1609239d66ee1eca203c91d895c16"),
    "trial/val.npz": ("val.npz", "79c4a7c63b1defedb94d5ae1ffa4e97c"),
}

SKILLS_PARTS = [f"skills_v07Ds_input_part{i}.feather" for i in range(6)]
TRILEGAL_STARS = [
    "trilegal_9band_-25.0_-31.0_10deg2_default.feather",
    "trilegal_9band_10.0_-31.0_10deg2_default.feather",
    "trilegal_9band_45.0_-31.0_10deg2_default.feather",
    "trilegal_9band_135.0_0.0_10deg2_default.feather",
    "trilegal_9band_180.0_0.0_10deg2_default.feather",
    "trilegal_9band_230.0_0.0_10deg2_default.feather",
]

_PANSTARRS = "panstarrs/DR4gold/resamp/PSS.DR4gold.{x:03d}.{y:03d}"
BAND_FILES = {
    "u": (
        "tiles_DR6/CFIS.{x:03d}.{y:03d}.u.fits",
        "tiles_DR6/CFIS.{x:03d}.{y:03d}.u.weight.fits.fz",
    ),
    "g": ("whigs/stack_images_CFIS_scheme/calexp-CFIS_{x}_{y}.fits",),
    "r": (
        "tiles_DR6/CFIS.{x:03d}.{y:03d}.r.fits",
        "tiles_DR6/CFIS.{x:03d}.{y:03d}.r.weight.fits.fz",
    ),
    "i": (_PANSTARRS + ".i.fits", _PANSTARRS + ".i.weight.fits"),
    "z": ("wishes_1/coadd_gold/WISHES.{x}.{y:03d}.z.fits",),
    "z2": (_PANSTARRS + ".z.fits", _PANSTARRS + ".z.weight.fits"),
}
DEFAULT_STAGE_BANDS = ("u", "g", "i", "z", "z2")

_HISTORY_EXP_RE = re.compile(r"\b(\d{7})p\.fits\b")
_PSF_CCD_RE = re.compile(r"-(\d+)\.psf$")
CCD_NX, CCD_NY, OVERSCAN_X = 2048, 4612, 32
SKILLS_RA, SKILLS_DEC = (211.5, 223.5), (-4.5, 4.5)


def _ssl_context(url: str, cert: Path | None) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if cert and cert.is_file() and ("canfar.net" in url or "cadc" in url):
        ctx.load_cert_chain(str(cert))
    return ctx


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    cert: Path | None = DEFAULT_CERT,
    expected_md5: str | None = None,
    timeout: int = 120,
) -> Path:
    """Download ``url`` atomically to ``dest``, skipping if already valid."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        if not expected_md5 or _md5_file(dest) == expected_md5:
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sp_validation-stage/1"})
    ctx = _ssl_context(url, cert)
    md5 = hashlib.md5()
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp, part.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            md5.update(chunk)
    got = md5.hexdigest()
    if expected_md5 and got != expected_md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {url}: got {got}, expected {expected_md5}")
    os.replace(part, dest)
    return dest


def download_fits_header(
    url: str,
    dest: Path,
    *,
    cert: Path | None = DEFAULT_CERT,
    timeout: int = 60,
) -> Path:
    """Fetch only the primary FITS header blocks of ``url`` via HTTP Range requests."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size >= 2880:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = _ssl_context(url, cert)
    buf = bytearray()
    step = 2880 * 16  # 46 KiB per range request
    offset = 0
    while offset < 2880 * 512:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "sp_validation-stage/1",
                "Range": f"bytes={offset}-{offset + step - 1}",
            },
        )
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            chunk = resp.read()
        if not chunk:
            break
        buf.extend(chunk)
        # Scan 2880-byte FITS blocks for the END card.
        n_blocks = len(buf) // 2880
        end_at = None
        for b in range(offset // 2880, n_blocks):
            block = bytes(buf[b * 2880 : (b + 1) * 2880])
            for card_i in range(0, 2880, 80):
                if block[card_i : card_i + 8] == b"END     ":
                    end_at = (b + 1) * 2880
                    break
            if end_at is not None:
                break
        if end_at is not None:
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(bytes(buf[:end_at]))
            os.replace(part, dest)
            return dest
        offset += len(chunk)
    raise RuntimeError(f"Could not locate FITS END card in header of {url}")


def parse_history_exposures(header: fits.Header) -> list[str]:
    """Extract sorted unique 7-digit CFIS exposure IDs from FITS ``HISTORY`` cards."""
    seen: list[str] = []
    for line in header.get("HISTORY", []):
        for match in _HISTORY_EXP_RE.findall(str(line)):
            if match not in seen:
                seen.append(match)
    return seen


def tile_centre(tile_id: str) -> list[float]:
    """Nominal CFIS tile centre ``[ra, dec]`` in degrees from ``XXX.YYY``."""
    x, y = (int(v) for v in tile_id.split("."))
    dec = y * 0.5 - 90.0
    ra = x * 0.5 / float(np.cos(np.radians(dec)))
    return [round(ra, 8), round(dec, 8)]


def _trim_ccd_array(arr: np.ndarray) -> np.ndarray:
    """Trim MegaCam overscan (`DATASEC=[33:2080, 1:4612]`) to ``(4612, 2048)``."""
    ny, nx = arr.shape
    if nx == CCD_NX and ny == CCD_NY:
        return arr
    x0 = OVERSCAN_X if nx >= OVERSCAN_X + CCD_NX else max(0, (nx - CCD_NX) // 2)
    return arr[:CCD_NY, x0 : x0 + CCD_NX]


def _trim_ccd_header(header: fits.Header) -> fits.Header:
    """Adjust ``CRPIX1`` and ``NAXIS1`` for MegaCam overscan trimming."""
    h = header.copy()
    if int(h.get("NAXIS1", CCD_NX)) > CCD_NX:
        h["CRPIX1"] = float(h["CRPIX1"]) - OVERSCAN_X
        h["NAXIS1"] = CCD_NX
    if int(h.get("NAXIS2", CCD_NY)) > CCD_NY:
        h["NAXIS2"] = CCD_NY
    return h


def _ccd_sky_rms_and_slope(image: np.ndarray, flag: np.ndarray) -> tuple[float, tuple[float, float]]:
    """Robust per-CCD sky noise [ADU] and fractional 2D planar sky slope ``(sx, sy)`` across the chip."""
    good = (flag == 0) & np.isfinite(image) & (image > 0)
    vals = image[good]
    if vals.size < 100:
        return 15.0, (0.0, 0.0)
    sample = vals[:: max(1, vals.size // 50_000)].astype(np.float64)
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    rms = 1.4826 * mad
    rms_out = round(rms, 4) if np.isfinite(rms) and rms > 0 else 15.0
    if not np.isfinite(med) or med <= 0.0:
        return rms_out, (0.0, 0.0)
    # Fit a 2D sky plane a + b*u + c*v on 4x4 coarse block medians (u, v in [-0.5, 0.5]).
    ny, nx = image.shape
    by, bx = ny // 4, nx // 4
    us, vs, ms = [], [], []
    for iy in range(4):
        for ix in range(4):
            sub_g = good[iy * by : (iy + 1) * by, ix * bx : (ix + 1) * bx]
            if sub_g.sum() < 50:
                continue
            sub_v = image[iy * by : (iy + 1) * by, ix * bx : (ix + 1) * bx][sub_g]
            m_b = float(np.median(sub_v[:: max(1, sub_v.size // 2000)]))
            if np.isfinite(m_b) and m_b > 0:
                us.append((ix + 0.5) / 4.0 - 0.5)
                vs.append((iy + 0.5) / 4.0 - 0.5)
                ms.append(m_b)
    if len(ms) >= 6:
        design = np.column_stack([np.ones(len(ms)), us, vs])
        coef, *_ = np.linalg.lstsq(design, np.asarray(ms, dtype=np.float64), rcond=None)
        if np.isfinite(coef).all() and coef[0] > 0:
            sx = float(np.clip(coef[1] / coef[0], -0.25, 0.25))
            sy = float(np.clip(coef[2] / coef[0], -0.25, 0.25))
            return rms_out, (round(sx, 5), round(sy, 5))
    return rms_out, (0.0, 0.0)


def _ccd_sky_rms(image: np.ndarray, flag: np.ndarray) -> float:
    """Robust per-CCD sky noise estimate (clipped MAD of unflagged pixels)."""
    return _ccd_sky_rms_and_slope(image, flag)[0]


def _extract_val_stars_from_tar(tf: tarfile.TarFile) -> dict[str, np.ndarray]:
    """Read held-out PSF validation stars from ShapePipe ``validation_psf-<exp>-<ccd>.fits`` members."""
    val_re = re.compile(r"validation_psf-\d+-(\d+)\.fits$")
    xs, ys, ccds, snrs, ds = [], [], [], [], []
    for member in tf.getmembers():
        if not member.isfile():
            continue
        m = val_re.search(member.name)
        if not m:
            continue
        ccd = int(m.group(1))
        extracted = tf.extractfile(member)
        if extracted is None:
            continue
        import io

        with fits.open(io.BytesIO(extracted.read())) as hdul:
            if len(hdul) < 3 or hdul[2].data is None or len(hdul[2].data) == 0:
                continue
            tab = hdul[2].data
            names = set(tab.columns.names)
            need = {"HSM_G1_STAR", "HSM_G2_STAR", "HSM_T_STAR", "HSM_G1_PSF", "HSM_G2_PSF", "HSM_T_PSF", "X", "Y", "SNR"}
            if not need <= names:
                continue
            d = np.column_stack([
                np.asarray(tab["HSM_G1_STAR"], float) - np.asarray(tab["HSM_G1_PSF"], float),
                np.asarray(tab["HSM_G2_STAR"], float) - np.asarray(tab["HSM_G2_PSF"], float),
                np.asarray(tab["HSM_T_STAR"], float) / np.maximum(np.asarray(tab["HSM_T_PSF"], float), 1e-6) - 1.0,
            ])
            ok = np.isfinite(d).all(axis=1) & (np.abs(d[:, :2]) < 0.05).all(axis=1) & (np.abs(d[:, 2]) < 0.15)
            if "HSM_FLAG_STAR" in names:
                ok &= np.asarray(tab["HSM_FLAG_STAR"]) == 0
            if "HSM_FLAG_PSF" in names:
                ok &= np.asarray(tab["HSM_FLAG_PSF"]) == 0
            if not np.any(ok):
                continue
            x1 = np.asarray(tab["X"], float)[ok]
            # Untrimmed MegaCam X coordinates exceed 2048+32 -> trim overscan if max > CCD_NX.
            if x1.size and float(np.median(x1)) > 32.0 and float(x1.max()) > CCD_NX:
                x1 = x1 - OVERSCAN_X
            xs.append(x1)
            ys.append(np.asarray(tab["Y"], float)[ok])
            ccds.append(np.full(int(ok.sum()), ccd, dtype=np.int32))
            snrs.append(np.asarray(tab["SNR"], float)[ok])
            ds.append(d[ok])
    if not xs:
        return {}
    return {
        "val_x1": np.concatenate(xs).astype(np.float64),
        "val_y1": np.concatenate(ys).astype(np.float64),
        "val_ccd": np.concatenate(ccds).astype(np.int32),
        "val_snr": np.concatenate(snrs).astype(np.float64),
        "val_d": np.concatenate(ds).astype(np.float64),
    }


def build_exposure_kit(
    exp: str,
    image_path: Path,
    flag_path: Path,
    psf_tar_path: Path,
    out_npz: Path,
) -> dict[str, list]:
    """Assemble ``kit/exp/<exp>.npz`` from real CFIS exposure files and PSF tar (``publish_exp`` or PSFEx).

    Stores headers, delivered flags, per-CCD 2D sky slopes, per-CCD PSF files, and any held-out
    ``validation_psf`` star residuals embedded in the PSF tar.
    Returns what ``blocks/<pair>.json`` holds of each CCD: ``rms``, 1.4826 times the median absolute deviation
    of its pixels, which moves in steps of 1.4826 ADU and counts faint sources; ``white_rms``, the noise of
    blank sky, which the drawn exposures take; and ``corners`` (RA, Dec).
    """
    from narcissus.survey.surveys.unions_conditions import sky_stats

    heads: list[str] = []
    flags = np.zeros((40, CCD_NY, CCD_NX), dtype=np.uint8)
    sky_slopes = np.zeros((40, 2), dtype=np.float32)
    rms_list: list[float] = []
    white_rms: list[float] = []
    corners: list[list[float]] = []

    with fits.open(image_path) as img_hdul, fits.open(flag_path) as flg_hdul:
        heads.append(img_hdul[0].header.tostring(sep="", endcard=True, padding=True))
        n_ext = min(40, len(img_hdul) - 1, len(flg_hdul) - 1)
        for ccd in range(n_ext):
            hdr = img_hdul[ccd + 1].header
            heads.append(hdr.tostring(sep="", endcard=True, padding=True))
            img = _trim_ccd_array(np.asarray(img_hdul[ccd + 1].data))
            flg = _trim_ccd_array(np.asarray(flg_hdul[ccd + 1].data)).astype(np.uint8)
            flags[ccd, : flg.shape[0], : flg.shape[1]] = flg
            rms_c, slope_c = _ccd_sky_rms_and_slope(img, flg)
            rms_list.append(rms_c)
            white_rms.append(round(sky_stats(img, (flg == 0) & (img > 0))[1], 4))
            sky_slopes[ccd] = slope_c
            w = WCS(_trim_ccd_header(hdr))
            pts = w.all_pix2world(
                [[1, 1], [CCD_NX, 1], [1, CCD_NY], [CCD_NX, CCD_NY]], 1
            )
            corners.extend([round(float(r), 6), round(float(d), 6)] for r, d in pts)

    payload: dict[str, Any] = {
        "heads": np.asarray(heads),
        "flag": flags,
        "sky_slope": sky_slopes,
    }
    with tarfile.open(psf_tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            m = _PSF_CCD_RE.search(member.name)
            if not m:
                continue
            ccd = int(m.group(1))
            extracted = tf.extractfile(member)
            if extracted is not None:
                payload[f"psf{ccd}"] = np.frombuffer(extracted.read(), dtype=np.uint8)
        payload.update(_extract_val_stars_from_tar(tf))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_npz.parent, suffix=".npz", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez(tmp_path, **payload)
        os.replace(tmp_path, out_npz)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"rms": rms_list, "white_rms": white_rms, "corners": corners}


def skills_patches(half_widths: list[float]) -> list[list[float]]:
    """Center ``[ra, dec]`` of the patch of SKiLLS whose galaxies each pair takes.

    The patches lie on a square grid over SKiLLS's 108 square degrees, one place per pair, so that a
    galaxy is measured in about one pair of a hundred. ``half_widths`` [deg] is half the side of the sky
    that each pair's exposures reach; a patch keeps that far inside SKiLLS. One pair takes the middle.
    """
    side = int(np.ceil(np.sqrt(len(half_widths))))
    at = np.linspace(0.0, 1.0, side) if side > 1 else np.array([0.5])
    patches = []
    for n, w in enumerate(half_widths):
        j, i = divmod(n, side)
        dec = SKILLS_DEC[0] + w + (SKILLS_DEC[1] - SKILLS_DEC[0] - 2 * w) * at[j]
        w_ra = w / np.cos(np.radians(abs(dec) + w))
        ra = SKILLS_RA[0] + w_ra + (SKILLS_RA[1] - SKILLS_RA[0] - 2 * w_ra) * at[i]
        patches.append([round(float(ra), 3), round(float(dec), 3)])
    return patches


def reach(centre: list[float], corners: list[list[float]]) -> float:
    """Half the side [deg] of the square around ``centre`` that holds the CCD ``corners``, as Narcissus's truth reads it."""
    plane = WCS(naxis=2)
    plane.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    plane.wcs.crval, plane.wcs.crpix = centre, [1, 1]
    return float(np.abs(plane.all_world2pix(np.asarray(corners), 0)).max()) + 0.05


def normalize_pairs(stage_cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Return ``{pair_id: [tile, ...]}`` from ``stage.pairs`` or ``stage.tiles``."""
    if pairs := stage_cfg.get("pairs"):
        if isinstance(pairs, dict):
            return {str(k): [str(t) for t in v] for k, v in pairs.items()}
        raise ValueError("stage.pairs must map pair IDs to lists of tile IDs")
    tiles = [str(t) for t in (stage_cfg.get("tiles") or ())]
    if not tiles:
        raise ValueError("stage config must provide 'pairs' or 'tiles'")
    out: dict[str, list[str]] = {}
    for i in range(0, len(tiles), 2):
        out[f"{i // 2:02d}"] = tiles[i : i + 2]
    return out


def _symlink_or_download(
    local_candidate: Path | None,
    url: str,
    dest: Path,
    *,
    remote_only: bool,
    cert: Path | None,
    expected_md5: str | None = None,
) -> tuple[Path, str]:
    """Use ``local_candidate`` via symlink when available and allowed, else download ``url``."""
    dest = Path(dest)
    if (
        not remote_only
        and local_candidate is not None
        and local_candidate.is_file()
    ):
        target = local_candidate.resolve()
        if not expected_md5 or _md5_file(target) == expected_md5:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if dest.is_symlink() and dest.resolve() == target:
                    return dest, str(target)
                if not expected_md5 or (dest.is_file() and _md5_file(dest) == expected_md5):
                    return dest, str(dest)
            tmp_link = dest.with_name(dest.name + ".link.tmp")
            tmp_link.unlink(missing_ok=True)
            os.symlink(target, tmp_link)
            os.replace(tmp_link, dest)
            return dest, str(target)
    return download_file(url, dest, cert=cert, expected_md5=expected_md5), url


def _local_imsim_root(remote_only: bool) -> Path | None:
    if remote_only:
        return None
    expanded = data_roots.expand("${unions_imsim}")
    if expanded.startswith(("vos:", "${")):
        return None
    p = Path(expanded)
    return p if p.is_dir() else None


def build_donor_catalogue_from_r_coadd(r_coadd: Path, out_path: Path) -> Path:
    """Build the minimal 7-column donor HDF5 from a staged archive ``r`` coadd."""
    import h5py
    from scipy.ndimage import gaussian_filter, label, maximum_filter, zoom

    with fits.open(r_coadd) as hdul:
        h_idx = 1 if len(hdul) > 1 and hdul[0].data is None else 0
        hdr = hdul[h_idx].header.copy()
        data = np.asarray(hdul[h_idx].data, dtype=np.float32)

    ny, nx = data.shape
    mask = ~np.isfinite(data) | (data == 0.0)
    clean = np.where(mask, np.nan, data)

    # Coarse mesh background + clipped MAD sky RMS.
    cell = min(256, max(16, ny // 4), max(16, nx // 4))
    cy, cx = max(1, ny // cell), max(1, nx // cell)
    trimmed = clean[: cy * cell, : cx * cell].reshape(cy, cell, cx, cell)
    with np.errstate(all="ignore"):
        med_cells = np.nanmedian(trimmed, axis=(1, 3))
    global_med = float(np.nanmedian(med_cells)) if np.any(np.isfinite(med_cells)) else 0.0
    med_cells = np.where(np.isfinite(med_cells), med_cells, global_med).astype(np.float32)
    if cy > 1 or cx > 1:
        bkg = zoom(med_cells, (ny / cy, nx / cx), order=1)[:ny, :nx]
    else:
        bkg = np.full((ny, nx), global_med, dtype=np.float32)
    sub = np.where(mask, np.float32(0.0), data - bkg)

    good_vals = sub[~mask]
    if good_vals.size > 100:
        sample = good_vals[:: max(1, good_vals.size // 200_000)].astype(np.float64)
        mad = float(np.median(np.abs(sample - np.median(sample))))
        err = 1.4826 * mad if mad > 0 else 1.0
    else:
        err = 1.0

    # Detect local peaks in PSF-matched smoothed image above 4 sigma.
    smooth = gaussian_filter(sub, sigma=1.5)
    above = (~mask) & (smooth > 4.0 * err)
    labeled, n_comp = label(above)
    if n_comp > 0:
        peaks = above & (smooth == maximum_filter(smooth, size=7))
        py, px = np.nonzero(peaks)
        # Keep only peaks inside components with >= 4 pixels.
        comp_id = labeled[py, px]
        comp_sizes = np.bincount(labeled.ravel())
        keep = comp_sizes[comp_id] >= 4
        py, px = py[keep], px[keep]
    else:
        py = px = np.array([], dtype=np.intp)

    n_obj = len(px)
    x_out = np.empty(n_obj, dtype=np.float64)
    y_out = np.empty(n_obj, dtype=np.float64)
    flux_ap = np.empty(n_obj, dtype=np.float64)
    flux_err = np.empty(n_obj, dtype=np.float64)
    r_half = np.empty(n_obj, dtype=np.float32)
    flags = np.zeros(n_obj, dtype=np.int32)

    half = 10
    oy, ox = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    r_grid0 = np.hypot(ox, oy)
    core_sel = r_grid0 <= 4.0
    ann_sel = (r_grid0 > 8.0) & (r_grid0 <= 10.0)
    radii = np.linspace(0.5, 9.0, 18, dtype=np.float32)
    gain = float(hdr.get("GAIN", 1.585) or 1.585)

    # Pad arrays so boundary cutouts are always valid and flagged cleanly.
    sub_pad = np.pad(sub, half, mode="constant", constant_values=0.0)
    msk_pad = np.pad(mask, half, mode="constant", constant_values=True)

    chunk = 4096
    for i0 in range(0, n_obj, chunk):
        i1 = min(i0 + chunk, n_obj)
        m = i1 - i0
        yc = py[i0:i1] + half
        xc = px[i0:i1] + half
        yy = yc[:, None, None] + oy.astype(np.intp)[None, :, :]
        xx = xc[:, None, None] + ox.astype(np.intp)[None, :, :]
        stamps = sub_pad[yy, xx]
        smask = msk_pad[yy, xx]

        # Local annulus sky residual + positive-flux centroid inside r <= 4 px.
        ann_med = np.median(stamps[:, ann_sel], axis=1)
        stamps = stamps - ann_med[:, None, None]
        w_core = np.where((~smask) & core_sel[None, :, :], np.maximum(stamps, 0.0), 0.0)
        w_sum = np.maximum(w_core.sum(axis=(1, 2)), 1e-12)
        dcx = np.clip((w_core * ox[None, :, :]).sum(axis=(1, 2)) / w_sum, -2.0, 2.0)
        dcy = np.clip((w_core * oy[None, :, :]).sum(axis=(1, 2)) / w_sum, -2.0, 2.0)
        x_out[i0:i1] = px[i0:i1] + dcx
        y_out[i0:i1] = py[i0:i1] + dcy

        rr = np.hypot(ox[None, :, :] - dcx[:, None, None], oy[None, :, :] - dcy[:, None, None])
        in_ap = (rr <= 5.0) & (~smask)
        in_tot = (rr <= 9.0) & (~smask)
        f_ap = np.where(in_ap, stamps, 0.0).sum(axis=(1, 2))
        f_tot = np.where(in_tot, stamps, 0.0).sum(axis=(1, 2))
        n_ap = in_ap.sum(axis=(1, 2))
        flux_ap[i0:i1] = f_tot
        flux_err[i0:i1] = np.sqrt(np.maximum(n_ap * err * err + np.maximum(f_ap, 0.0) / gain, 1e-12))
        flags[i0:i1] = np.any((rr <= 5.0) & smask, axis=(1, 2)).astype(np.int32)

        # Cumulative radial flux profile for half-light radius.
        cum = np.stack(
            [np.where((rr <= r_val) & (~smask), stamps, 0.0).sum(axis=(1, 2)) for r_val in radii],
            axis=1,
        )
        half_flux = 0.5 * np.maximum(f_tot, 1e-12)
        rh = np.full(m, float(radii[-1]), dtype=np.float32)
        for j in range(m):
            c = cum[j]
            hit = np.flatnonzero(c >= half_flux[j])
            if hit.size:
                k = int(hit[0])
                if k == 0:
                    rh[j] = float(radii[0]) * float(half_flux[j] / max(c[0], 1e-12))
                else:
                    denom = max(float(c[k] - c[k - 1]), 1e-12)
                    frac = np.clip((half_flux[j] - c[k - 1]) / denom, 0.0, 1.0)
                    rh[j] = float(radii[k - 1] + frac * (radii[k] - radii[k - 1]))
        r_half[i0:i1] = rh

    wcs = WCS(hdr, naxis=2)
    if n_obj:
        ra, dec = wcs.all_pix2world(x_out, y_out, 0)
    else:
        ra = dec = np.array([], dtype=np.float64)
    zp = float(hdr.get("PHOTZP", 30.0) or 30.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux_ap > 0, zp - 2.5 * np.log10(np.maximum(flux_ap, 1e-30)), 99.0)
        snr = np.where(flux_err > 0, flux_ap / np.maximum(flux_err, 1e-30), 0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".hdf5.tmp")
    with h5py.File(tmp, "w") as hf:
        hf.create_dataset("NUMBER", data=np.arange(1, n_obj + 1, dtype=np.int32))
        hf.create_dataset("XWIN_WORLD", data=np.asarray(ra, dtype=np.float64))
        hf.create_dataset("YWIN_WORLD", data=np.asarray(dec, dtype=np.float64))
        hf.create_dataset("MAG_AUTO", data=np.asarray(mag, dtype=np.float32))
        hf.create_dataset("FLUX_RADIUS", data=r_half)
        hf.create_dataset("FLAGS", data=flags)
        hf.create_dataset("SNR_WIN", data=np.asarray(snr, dtype=np.float32))
    os.replace(tmp, out_path)
    return out_path


def _stage_exposure(
    exp: str,
    *,
    kit_dir: Path,
    real_dir: Path,
    cached_meta: dict[str, Any],
    keep_real: bool,
    remote_only: bool,
    published_exp_dirs: list[str],
    local_exposures_dir: str | None,
    local_root: Path | None,
    cert: Path | None,
) -> tuple[str, dict[str, list], str]:
    """Build one exposure's kit file: its name, what `build_exposure_kit` measured per CCD, and where it came from.

    Its PSF models are those that ShapePipe published under ``published_exp_dirs``, which must then hold
    every exposure; without such directories they are the archive's PSFEx models.
    """
    out_npz = kit_dir / "exp" / f"{exp}.npz"
    real_exp_dir = real_dir / "exposures"
    img_target = real_exp_dir / f"{exp}p.fits.fz"
    wgt_target = real_exp_dir / f"{exp}p.weight.fits.fz"
    flg_target = real_exp_dir / f"{exp}p.flag.fits.fz"
    if (
        out_npz.is_file()
        and "white_rms" in cached_meta.get(exp, {})
        and (not keep_real or (img_target.is_file() and wgt_target.is_file() and flg_target.is_file()))
    ):
        return exp, cached_meta[exp], "cached"

    psf_tar = kit_dir / "exp_psf" / f"{exp}.tar"
    psf_url = f"{IMSIM_VAULT}/exp_psf/{exp}.tar"
    local_psf = None
    if not remote_only:
        exp_prefix = exp[:2]
        for root_p in published_exp_dirs:
            base_p = Path(root_p)
            for pat in (
                f"exp/{exp_prefix}/{exp}/psf/{exp}.tar",
                f"shard_*/products/exp/{exp_prefix}/{exp}/psf/{exp}.tar",
                f"products/exp/{exp_prefix}/{exp}/psf/{exp}.tar",
                f"{exp}.tar",
            ):
                hits = sorted(base_p.glob(pat))
                if hits:
                    local_psf = hits[0]
                    break
            if local_psf is not None:
                break
        if published_exp_dirs and local_psf is None:
            raise FileNotFoundError(f"No published PSF models of exposure {exp} under {published_exp_dirs}")
        if local_psf is None and local_root is not None:
            cand_p = local_root / "exp_psf" / f"{exp}.tar"
            if cand_p.is_file():
                local_psf = cand_p
    _symlink_or_download(
        local_psf, psf_url, psf_tar, remote_only=remote_only, cert=cert
    )

    # Locate local exposure or download from CADC pitcairn/weights/flags.
    local_img = local_flg = local_wgt = None
    if not remote_only and local_exposures_dir:
        exp_base = Path(local_exposures_dir)
        cand = exp_base / f"{exp}p.fits.fz"
        if cand.is_file():
            local_img = cand
            local_flg = exp_base / f"{exp}p.flag.fits.fz"
            local_wgt = exp_base / f"{exp}p.weight.fits.fz"
    if local_img is None and local_root is not None and not remote_only:
        for cand in local_root.glob(f"fields/*/exposures/{exp}p.fits.fz"):
            local_img = cand
            local_flg = cand.with_name(f"{exp}p.flag.fits.fz")
            local_wgt = cand.with_name(f"{exp}p.weight.fits.fz")
            break

    with tempfile.TemporaryDirectory(prefix=f"stage-{exp}-") as td:
        work = real_exp_dir if keep_real else Path(td)
        img_p = work / f"{exp}p.fits.fz"
        flg_p = work / f"{exp}p.flag.fits.fz"
        _symlink_or_download(
            local_img,
            f"{VAULT}/pitcairn/{exp}p.fits.fz",
            img_p,
            remote_only=remote_only,
            cert=cert,
        )
        _symlink_or_download(
            local_flg,
            f"{VAULT}/flags/{exp}p.flag.fits.fz",
            flg_p,
            remote_only=remote_only,
            cert=cert,
        )
        if keep_real:
            _symlink_or_download(
                local_wgt,
                f"{VAULT}/weights/{exp}p.weight.fits.fz",
                work / f"{exp}p.weight.fits.fz",
                remote_only=remote_only,
                cert=cert,
            )
        meta = build_exposure_kit(exp, img_p, flg_p, psf_tar, out_npz)
    return exp, meta, f"{VAULT}/pitcairn/{exp}p.fits.fz"


def stage_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fetch or build all inputs required for a self-staging image-simulation run."""
    set_dir = Path(cfg["set_dir"]).resolve()
    kit_dir = Path(cfg.get("kit_dir") or (set_dir / "kit")).resolve()
    aux_dir = Path(cfg.get("aux_dir") or (set_dir / "aux")).resolve()
    real_dir = Path(cfg.get("real_dir") or (set_dir / "real")).resolve()
    remote_only = bool(cfg.get("remote_only", False))
    keep_real = bool(cfg.get("keep_real_exposures", False))
    raw_bands = cfg.get("bands")
    if raw_bands is None:
        stage_bands = list(DEFAULT_STAGE_BANDS)
    else:
        stage_bands = [str(b).strip() for b in raw_bands if str(b).strip()]
    keep_real_coadds = bool(cfg.get("keep_real_coadds", bool(stage_bands)))
    bright_stars = bool(cfg.get("bright_stars", True))
    fetch_photoz = bool(cfg.get("fetch_photoz", True))
    fetch_dust = bool(cfg.get("fetch_dust", True))
    fetch_stars = bool(cfg.get("fetch_stars", True))
    skills_parts = int(cfg.get("skills_parts", len(SKILLS_PARTS)))
    workers = max(1, int(cfg.get("workers", 4)))
    cert = Path(cfg["cert"]).expanduser() if cfg.get("cert") else _default_cert()
    pairs_map = normalize_pairs(cfg)
    local_root = _local_imsim_root(remote_only)

    sources: dict[str, str] = {}

    # 1. Shared five-band kit assets (CADC VOSpace).
    def _stage_kit_item(item: tuple[str, tuple[str, str]]) -> tuple[str, str]:
        rel, (remote_name, md5) = item
        dest = kit_dir / rel
        url = f"{IMSIM_VAULT}/kit/{remote_name}"
        local_src = (local_root / "kit" / remote_name) if local_root else None
        _, src = _symlink_or_download(
            local_src,
            url,
            dest,
            remote_only=remote_only,
            cert=cert,
            expected_md5=md5,
        )
        return f"kit/{rel}", src

    with ThreadPoolExecutor(workers) as pool:
        for key, src in pool.map(_stage_kit_item, KIT_FILES.items()):
            sources[key] = src

    # 2. SKiLLS galaxy feathers (CADC VOSpace or local unions_imsim).
    def _local_skills_path(*parts: str) -> Path | None:
        if not local_root:
            return None
        for base in (local_root / "skills", local_root / "kit" / "skills"):
            cand = base.joinpath(*parts)
            if cand.is_file():
                return cand
        return None

    def _stage_skills(part: str) -> tuple[str, str]:
        dest = kit_dir / "skills" / part
        url = f"{IMSIM_VAULT}/skills/{part}"
        local_src = _local_skills_path(part)
        _, src = _symlink_or_download(
            local_src, url, dest, remote_only=remote_only, cert=cert
        )
        return f"skills/{part}", src

    with ThreadPoolExecutor(workers) as pool:
        for key, src in pool.map(_stage_skills, SKILLS_PARTS[:skills_parts]):
            sources[key] = src

    if fetch_stars:
        def _stage_trilegal(fname: str) -> tuple[str, str]:
            dest = kit_dir / "skills" / "stars" / fname
            url = f"{IMSIM_VAULT}/skills/stars/{fname}"
            local_src = _local_skills_path("stars", fname)
            _, src = _symlink_or_download(
                local_src, url, dest, remote_only=remote_only, cert=cert
            )
            return f"skills/stars/{fname}", src

        with ThreadPoolExecutor(workers) as pool:
            for key, src in pool.map(_stage_trilegal, TRILEGAL_STARS):
                sources[key] = src

    # 3. Public / vault auxiliary files.
    local_aux_dir = Path(cfg["local_aux_dir"]) if cfg.get("local_aux_dir") else None
    aux_wanted: list[str] = []
    if fetch_photoz and "frostz_bundle-v4-own.npz" in PUBLIC_AUX:
        aux_wanted.append("frostz_bundle-v4-own.npz")
    if fetch_dust and "sfd_ebv.fits" in PUBLIC_AUX:
        aux_wanted.append("sfd_ebv.fits")
    if bright_stars and "gaia_dr3_colours_unions.h5" in PUBLIC_AUX:
        aux_wanted.append("gaia_dr3_colours_unions.h5")
    for name in aux_wanted:
        url, md5 = PUBLIC_AUX[name]
        local_aux = (local_aux_dir / name) if (local_aux_dir and not remote_only) else None
        if local_aux is not None and not local_aux.is_file() and name == "gaia_dr3_colours_unions.h5":
            alt = local_aux_dir / "gaia_dr3_unions.h5"
            if alt.is_file():
                local_aux = alt
        _, src = _symlink_or_download(
            local_aux, url, aux_dir / name, remote_only=remote_only, cert=cert, expected_md5=md5
        )
        sources[f"aux/{name}"] = src

    # 4. Tile r-band headers -> discover exposures per tile.
    all_tiles = sorted({t for ts in pairs_map.values() for t in ts})
    tile_exps: dict[str, list[str]] = {}
    tile_centres_map: dict[str, list[float]] = {}
    local_tiles_dir = Path(cfg["local_tiles_dir"]) if cfg.get("local_tiles_dir") else None
    for tile in all_tiles:
        x, y = (int(v) for v in tile.split("."))
        hdr_dest = kit_dir / "dark" / "inputs" / "tiles" / f"CFIS.{tile}.r.fits"
        url = f"{VAULT}/" + BAND_FILES["r"][0].format(x=x, y=y)
        local_tile = None
        if not remote_only and local_tiles_dir is not None:
            cand = local_tiles_dir / f"CFIS.{tile}.r.fits"
            if cand.is_file():
                local_tile = cand
        if local_tile is None and local_root is not None:
            for cand in local_root.glob(f"fields/*/tiles/CFIS.{tile}.r.fits"):
                local_tile = cand
                break
        if not remote_only and local_tile is not None and not hdr_dest.exists():
            # Save only the primary header block to match Narcissus's tile_header().
            with fits.open(local_tile) as hdul:
                h_src = hdul[1].header if (hdul[0].header.get("NAXIS", 0) == 0 and len(hdul) > 1) else hdul[0].header
                hdr_dest.parent.mkdir(parents=True, exist_ok=True)
                hdr_dest.write_bytes(
                    h_src.tostring(sep="", endcard=True, padding=True).encode("latin1")
                )
            sources[f"tile_header/{tile}"] = str(local_tile)
        else:
            download_fits_header(url, hdr_dest, cert=cert)
            sources[f"tile_header/{tile}"] = url
        hdr = fits.Header.fromstring(hdr_dest.read_bytes().decode("latin1"))
        exps = parse_history_exposures(hdr)
        if not exps:
            raise RuntimeError(f"No exposure IDs found in HISTORY of tile {tile}")
        tile_exps[tile] = exps
        tile_centres_map[tile] = tile_centre(tile)

    # 5. Per-exposure kit/exp/<exp>.npz (+ optional real exposures for Balrog).
    all_exps = sorted({e for exps in tile_exps.values() for e in exps})
    exp_meta_cache = kit_dir / "exp" / "meta.json"
    cached_meta = (
        json.loads(exp_meta_cache.read_text()) if exp_meta_cache.is_file() else {}
    )

    stage_exposure = partial(
        _stage_exposure,
        kit_dir=kit_dir,
        real_dir=real_dir,
        cached_meta=cached_meta,
        keep_real=keep_real,
        remote_only=remote_only,
        published_exp_dirs=list(cfg.get("published_exp_dirs") or ()),
        local_exposures_dir=cfg.get("local_exposures_dir"),
        local_root=local_root,
        cert=cert,
    )
    if workers > 1 and len(all_exps) > 1:
        with ProcessPoolExecutor(workers) as pool:  # unpacking 40 CCDs holds the interpreter's lock
            staged_exps = list(pool.map(stage_exposure, all_exps))
    else:
        staged_exps = [stage_exposure(exp) for exp in all_exps]
    for e, meta, src in staged_exps:
        cached_meta[e] = meta
        sources[f"exp/{e}"] = src
    exp_meta_cache.parent.mkdir(parents=True, exist_ok=True)
    exp_meta_cache.write_text(json.dumps(cached_meta, indent=2, sort_keys=True) + "\n")

    # 5b. Real multi-band coadds (g, z, u, i, and optionally r) into real/tiles/.
    coadd_bands_wanted = list(dict.fromkeys(
        b for b in ((*stage_bands, *(["r"] if keep_real_coadds else []))) if b in BAND_FILES
    ))
    tile_bands: dict[str, list[str]] = {t: ["r"] for t in all_tiles}
    if coadd_bands_wanted:
        real_tiles_dir = real_dir / "tiles"
        real_tiles_dir.mkdir(parents=True, exist_ok=True)
        for tile, exps in tile_exps.items():  # what ShapePipe stacks r from
            (real_tiles_dir / f"CFIS.{tile}.r.exposures.txt").write_text(
                "".join(f"{e}p\n" for e in exps)
            )
        local_tiles_search = [
            p for p in (
                (Path(cfg["local_tiles_dir"]) if cfg.get("local_tiles_dir") else None),
                (local_root / "tiles" if local_root else None),
            )
            if p is not None and p.is_dir()
        ]

        def _stage_tile_band(task: tuple[str, str]) -> tuple[str, str, list[tuple[str, str]] | None]:
            tile, band = task
            x, y = (int(v) for v in tile.split("."))
            fetched: list[tuple[str, str]] = []
            for template in BAND_FILES[band]:
                rel_url = template.format(x=x, y=y)
                fname = Path(rel_url).name
                dest = real_tiles_dir / fname
                local_cand = None
                if not remote_only:
                    for base in local_tiles_search:
                        cand = base / fname
                        if cand.is_file():
                            local_cand = cand
                            break
                url = f"{VAULT}/{rel_url}"
                try:
                    _, src = _symlink_or_download(
                        local_cand, url, dest, remote_only=remote_only, cert=cert
                    )
                except urllib.error.HTTPError as err:
                    if err.code == 404:
                        return tile, band, None
                    raise
                fetched.append((f"real_coadd/{tile}/{band}/{fname}", src))
            return tile, band, fetched

        band_tasks = [(t, b) for t in all_tiles for b in coadd_bands_wanted]
        with ThreadPoolExecutor(min(workers, max(1, len(band_tasks)))) as pool:
            for tile, band, fetched in pool.map(_stage_tile_band, band_tasks):
                if fetched is not None:
                    for key, src in fetched:
                        sources[key] = src
                    if band not in tile_bands[tile]:
                        tile_bands[tile].append(band)

    # 5c. Donor catalogues (from CADC vault or built from the staged r coadd via sep).
    donor_cats: dict[str, Path] = {}
    if stage_bands:
        donors_dir = set_dir / "donors"
        donors_dir.mkdir(parents=True, exist_ok=True)
        local_donor_dirs = [
            p
            for p in (
                (Path(cfg["local_donor_dir"]) if cfg.get("local_donor_dir") else None),
                (local_root / "donors" if local_root else None),
            )
            if p is not None and p.is_dir()
        ]
        for pair, tiles in pairs_map.items():
            donor = tiles[0]
            if donor in donor_cats:
                continue
            dest = donors_dir / f"final_cat-{donor}.hdf5"
            if dest.is_file():
                donor_cats[donor] = dest
                sources[f"donor_cat/{donor}"] = str(dest)
                continue
            local_cand = None
            if not remote_only:
                for base in local_donor_dirs:
                    cand = base / f"final_cat-{donor}.hdf5"
                    if cand.is_file():
                        local_cand = cand
                        break
            vault_url = f"{IMSIM_VAULT}/donors/final_cat-{donor}.hdf5"
            try:
                _, src = _symlink_or_download(
                    local_cand, vault_url, dest, remote_only=remote_only, cert=cert
                )
                donor_cats[donor] = dest
                sources[f"donor_cat/{donor}"] = src
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
                r_coadd = real_dir / "tiles" / f"CFIS.{donor}.r.fits"
                if not r_coadd.is_file():
                    raise FileNotFoundError(
                        f"Donor catalogue {vault_url} returned 404 and staged r coadd {r_coadd} is missing"
                    ) from err
                build_donor_catalogue_from_r_coadd(r_coadd, dest)
                donor_cats[donor] = dest
                sources[f"donor_cat/{donor}"] = f"coadd:{r_coadd.name}"

        donors_csv = set_dir / "donors.csv"
        lines = ["pair,donor,cat_path"]
        for pair, tiles in pairs_map.items():
            donor = tiles[0]
            lines.append(f"{pair},{donor},{donor_cats[donor]}")
        donors_csv.write_text("\n".join(lines) + "\n")

    # 6. Write blocks/<pair>.json for every pair.
    blocks_dir = set_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    skills_glob = str(kit_dir / "skills" / "skills_v07Ds_input_part*.feather")
    stars_r = str(kit_dir / "trial" / "stars_r.npz")
    base_seed = int(cfg.get("seed", 2000))
    default_star_density = float(cfg.get("star_density", 8000.0))
    gaia_h5 = aux_dir / "gaia_dr3_colours_unions.h5"
    if not gaia_h5.is_file() and cfg.get("gaia_cat"):
        gaia_h5 = Path(cfg["gaia_cat"])

    def _tile_star_density(ra_deg: float, dec_deg: float) -> float:
        if "star_density" in cfg:
            return default_star_density
        if gaia_h5.is_file() and gaia_h5.suffix in (".h5", ".hdf5"):
            try:
                from narcissus.survey.surveys.stars import read_gaia_hdf5

                half_d = 0.5
                half_r = half_d / max(float(np.cos(np.radians(dec_deg))), 0.1)
                g = read_gaia_hdf5(
                    gaia_h5,
                    ra_deg - half_r,
                    ra_deg + half_r,
                    dec_deg - half_d,
                    dec_deg + half_d,
                    g_max=20.0,
                )
                area = (2.0 * half_d) * (2.0 * half_r) * float(np.cos(np.radians(dec_deg)))
                if area > 0 and len(g["ra"]) > 20:
                    # G < 20 Gaia density x 4.0 matches TRILEGAL 17.5 <= r < 26 density across UNIONS.
                    return round(float(len(g["ra"]) / area * 4.0), 1)
            except Exception:
                pass
        return default_star_density

    ebv = float(cfg.get("ebv", 0.025))
    sp_commit = str(cfg.get("shapepipe") or os.environ.get("SHAPEPIPE_COMMIT") or "")
    if cfg.get("patch_centre"):
        patches = [list(cfg["patch_centre"])] * len(pairs_map)
    else:
        patches = skills_patches([
            reach(
                np.mean([tile_centres_map[t] for t in tiles], axis=0).tolist(),
                [c for t in tiles for e in tile_exps[t] for c in cached_meta[e]["corners"]],
            )
            for tiles in pairs_map.values()
        ])
    written_blocks: dict[str, str] = {}
    for p_idx, (pair, tiles) in enumerate(pairs_map.items()):
        p_exps = sorted({e for t in tiles for e in tile_exps[t]})
        donor = tiles[0]
        donor_extra = [b for b in tile_bands[donor] if b != "r"]
        centres = [tile_centres_map[t] for t in tiles]
        mean_ra = float(np.mean([c[0] for c in centres]))
        mean_dec = float(np.mean([c[1] for c in centres]))
        block: dict[str, Any] = {
            "tiles": tiles,
            "donor": donor,
            "bands": donor_extra,
            "shapepipe": sp_commit,
            "tile_centres": centres,
            "tile_exposures": {t: tile_exps[t] for t in tiles},
            "tile_bands": {t: tile_bands[t] for t in tiles},
            "exposure_corners": {e: cached_meta[e]["corners"] for e in p_exps},
            "rms": {e: cached_meta[e]["rms"] for e in p_exps},
            "white_rms": {e: cached_meta[e]["white_rms"] for e in p_exps},
            "star_density": _tile_star_density(mean_ra, mean_dec),
            "seed": base_seed + p_idx,
            "patch_centre": patches[p_idx],
            "skills": skills_glob,
            "star_magnitudes": stars_r,
            "ebv": ebv,
        }
        bpath = blocks_dir / f"{pair}.json"
        bpath.write_text(json.dumps(block, indent=2) + "\n")
        written_blocks[pair] = str(bpath)

    manifest = {
        "set_dir": str(set_dir),
        "kit_dir": str(kit_dir),
        "aux_dir": str(aux_dir),
        "real_dir": str(real_dir) if (keep_real or coadd_bands_wanted) else None,
        "dust_map": str(aux_dir / "sfd_ebv.fits") if (aux_dir / "sfd_ebv.fits").is_file() else None,
        "donors_csv": str(set_dir / "donors.csv") if donor_cats else None,
        "remote_only": remote_only,
        "pairs": pairs_map,
        "tile_bands": tile_bands,
        "blocks": written_blocks,
        "exposures": all_exps,
        "sources": sources,
    }
    staged_path = set_dir / "staged.json"
    staged_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML config for self-staging inputs")
    parser.add_argument(
        "--remote-only",
        action="store_true",
        help="Ignore local cluster roots and fetch every input from CADC/public URLs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text()) or {}
    if args.remote_only:
        cfg["remote_only"] = True
    stage_inputs(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
