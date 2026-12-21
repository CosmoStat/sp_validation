"""UNIONS twin and Balrog image simulations driven by ``narcissus``.

Re-simulates a real ShapePipe CFIS campaign with known shear. Every CCD of
every real exposure keeps its overscan-trimmed WCS, zero point, weight and
flag maps, and real Run-1 PSFEx model, and renders SKiLLS galaxies and
TRILEGAL stars via ``narcissus.images.injection.inject_arms`` (C++ GalSim,
``Lanczos(15)``, chunked PSFEx streaming, and common-random-number noise
shared across all shear branches). Exposures are coadded onto the real tiles'
pixel grids with SWarp into ShapePipe's ``input_type: image_sims`` layout::

    python -m sp_validation.image_sims.generate twin_config.yaml [-j N] \\
        [--tiles 205.239 206.239] [--branches 1z2z 1p2z] [--shard I N]

``--shard I N`` draws only every N-th exposure (offset I) and stops; shards
can run concurrently on separate nodes, and a final run without ``--shard``
coadds the tiles and writes ``psf_dict``, ``basic_info.txt``, and truth links.

With ``chromatic: {enabled: true}`` every object is drawn through a PSF that
depends on its own spectrum (``narcissus.images.psf.chromatic.SpectralPsf``
around the real PSFEx model, with MegaCam's fitted optics and refraction at
each exposure's airmass and parallactic angle). Galaxy spectra are template
fits to their SKiLLS ugriz magnitudes at the true redshift; stars take the
Pickles template nearest their TRILEGAL ugri colours. The photon weights are
written to ``seds.npz`` beside ``truth.fits``. Without it (or with
``enabled: false``) every object sees the PSFEx model itself.
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
import shutil
import socket
import subprocess
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, NamedTuple

import galsim
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import yaml
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.images.coaddition import _build_tile_swarp_head
from narcissus.images.injection import (
    NoiseCancellation,
    default_gsparams,
    inject_arms,
)
from narcissus.images.psf.chromatic import (
    MEGACAM_R_OPTICS,
    SpectralPsf,
    fine_band_grid,
    galaxy_photon_weights,
    star_photon_weights,
)
from narcissus.images.sampling import ab_mag_to_nanomaggies
from narcissus.survey.surveys.unions_conditions import (
    BAND_R,
    CCD_NX,
    CCD_NY,
    DEFAULT_GAIN,
    N_CCD,
    OVERSCAN_X,
    PSFEX_PATTERN,
    UNIONS_SATURATION_ADU,
    InstrumentConfig,
    PsfExField,
    UnionsTileConditions,
    build_exposure_table,
    megacam_focal_plane_deg,
    parse_history_exposures,
    trim_megacam_header,
)
from narcissus.survey.surveys.unions_tiles import (
    Q_MAX,
    Q_MIN,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
)
from scipy.spatial import ConvexHull, cKDTree

warnings.simplefilter("ignore", FITSFixedWarning)

STAMP_MAX = 256

# Colours that set each object's spectrum when ``chromatic`` is enabled: SKiLLS
# galaxy columns ``{b}_SDSS_apparent_corr`` and TRILEGAL star columns ``{b}``,
# both read as SDSS (TRILEGAL's 9-band ugri are KiDS/OmegaCAM, close to SDSS).
GALAXY_COLOUR_BANDS = ("u", "g", "r", "i", "z")
STAR_COLOUR_BANDS = ("u", "g", "r", "i")
SDSS_BANDPASS = "sdss2010-{}"


# --- configuration and layout ---------------------------------------------


def branch_shear(name: str, shear: float) -> tuple[float, float]:
    """Return ``(g1, g2)`` of a branch named ``1{z,p,m}2{z,p,m}``."""
    sign = {"z": 0.0, "p": 1.0, "m": -1.0}
    if (
        len(name) != 4
        or name[0] != "1"
        or name[2] != "2"
        or name[1] not in sign
        or name[3] not in sign
    ):
        raise ValueError(f"Invalid branch name {name!r}; expected 1{{z,p,m}}2{{z,p,m}}")
    return sign[name[1]] * shear, sign[name[3]] * shear


class BranchSpec(NamedTuple):
    """Shear specification of one simulation branch.

    When ``z_range`` is ``None``, every galaxy receives ``g``. Otherwise
    galaxies with ``z_lo <= z < z_hi`` receive ``g`` and all others receive
    ``g_bg``.
    """

    g: tuple[float, float]
    g_bg: tuple[float, float] = (0.0, 0.0)
    z_range: tuple[float, float] | None = None


def parse_branches(cfg: dict[str, Any]) -> dict[str, BranchSpec]:
    """Map branch names to :class:`BranchSpec` from ``cfg``.

    Constant-shear branches come from ``cfg["branches"]``. Optional
    ``cfg["z_slices"]`` adds redshift-sliced branches with ``slice_background``
    equal to ``"minus"`` (default, ``+g`` inside and ``-g`` outside) or
    ``"zero"`` (paired ``±g`` inside and ``0`` outside).
    """
    shear = float(cfg["shear"])
    branches = {b: BranchSpec(branch_shear(b, shear)) for b in cfg["branches"]}
    z_slices = cfg.get("z_slices")
    if z_slices:
        bg_mode = cfg.get("slice_background", "minus")
        if bg_mode not in ("minus", "zero"):
            raise ValueError(
                f"slice_background must be 'minus' or 'zero', got {bg_mode!r}"
            )
        for idx, pair in enumerate(z_slices):
            z_range = (float(pair[0]), float(pair[1]))
            if z_range[0] >= z_range[1]:
                raise ValueError(f"z_slices[{idx}] must have z_lo < z_hi, got {pair!r}")
            if bg_mode == "minus":
                branches[f"1p2z_z{idx}"] = BranchSpec(
                    (shear, 0.0), (-shear, 0.0), z_range
                )
                branches[f"1z2p_z{idx}"] = BranchSpec(
                    (0.0, shear), (0.0, -shear), z_range
                )
            else:
                for base in ("1p2z", "1m2z", "1z2p", "1z2m"):
                    branches[f"{base}_z{idx}"] = BranchSpec(
                        branch_shear(base, shear), (0.0, 0.0), z_range
                    )
    return branches


def resolve_inject_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return ``narcissus.images.injection.inject_arms`` kwargs for ``cfg``.

    ``bg`` selects ``"synthetic"`` (Gaussian sky noise at the real CCD RMS,
    default) or ``"real"`` (Balrog injection onto real UNIONS exposures).
    ``physics`` selects ``"matched"`` (5-HLR truncated Sérsic, default GalSim
    accuracy, fixed weights; validated to ``-0.4 ± 1.6 × 10⁻³`` against the
    SKiLLS benchmark at 5× lower walltime, default) or ``"native"``
    (untruncated Sérsic, ``default_gsparams()``, Poisson shot noise, dynamic
    weight update, saturation clipping, and lensing magnification ``μ``).
    """
    bg_raw = str(cfg.get("bg", "synthetic")).lower()
    if bg_raw not in ("synthetic", "real"):
        raise ValueError(f"bg must be 'synthetic' or 'real', got {bg_raw!r}")
    bg_mode = BackgroundMode.REAL if bg_raw == "real" else BackgroundMode.SYNTHETIC

    physics = str(
        cfg.get("physics", "native" if bg_raw == "real" else "matched")
    ).lower()
    if physics == "matched":
        return dict(
            bg=bg_mode,
            noise_cancellation=NoiseCancellation.COMMON,
            stamp_max=STAMP_MAX,
            trunc_hlr=5.0,
            flux_untruncated=True,
            gsparams=galsim.GSParams(),
            add_noise=True,
            include_shot_noise=False,
            update_variance_plane=False,
            clip_saturation=False,
            use_real_masks=True,
            apply_lensing_mu=False,
        )
    if physics == "native":
        return dict(
            bg=bg_mode,
            noise_cancellation=NoiseCancellation.COMMON,
            stamp_max=STAMP_MAX,
            trunc_hlr=None,
            flux_untruncated=False,
            gsparams=default_gsparams(),
            add_noise=True,
            include_shot_noise=True,
            update_variance_plane=True,
            clip_saturation=True,
            use_real_masks=True,
            apply_lensing_mu=True,
        )
    raise ValueError(f"physics must be 'matched' or 'native', got {physics!r}")


def chromatic_enabled(cfg: dict[str, Any]) -> bool:
    return bool((cfg.get("chromatic") or {}).get("enabled", False))


def tile_name(tile: str) -> str:
    return tile.replace(".", "-")


def exp_file(kind: str, exp: str | int) -> str:
    return f"simu_{kind}-{exp}.fits"


class Run:
    """Paths and staged campaign inputs for one image-simulation run."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.campaign = Path(cfg["campaign_dir"])
        self.root = Path(cfg["output_root"])
        layout = cfg.get("layout")
        sim_num = str(cfg["sim_num"])
        tag = f"{layout}_{sim_num}" if layout and layout != "none" else sim_num
        self.shared = self.root / f"{tag}_shared"
        self.work_id = (
            f"run-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.branches = parse_branches(cfg)
        self.sim = {b: self.root / f"{b}_{tag}" for b in self.branches}

        self.tiles: dict[str, tuple[fits.Header, list[str]]] = {}
        for path in sorted(glob.glob(str(self.campaign / "tiles/CFIS.*.r.fits"))):
            m = re.search(r"CFIS\.(\d{3}\.\d{3})\.r\.fits", path)
            if not m:
                continue
            tile = m.group(1)
            header = fits.getheader(path)
            exps = [f"{eid:07d}" for eid in parse_history_exposures(header)]
            self.tiles[tile] = (header, exps)
        if not self.tiles:
            raise FileNotFoundError(
                f"No staged tile FITS found under {self.campaign / 'tiles'}"
            )
        self.build = list(cfg.get("tiles") or self.tiles)
        self.exposures = sorted({e for t in self.build for e in self.tiles[t][1]})

    def exp_path(self, exp: str | int, kind: str = "") -> Path:
        return self.campaign / "exposures" / f"{exp}p{kind}.fits.fz"


# --- truth and star catalogues --------------------------------------------


def _circular_mean_ra_deg(ra_deg: np.ndarray) -> float:
    """Return the circular mean of right ascensions in degrees, in ``[0, 360)``."""
    ra_rad = np.radians(np.asarray(ra_deg, dtype=float))
    return float(
        np.degrees(np.arctan2(np.mean(np.sin(ra_rad)), np.mean(np.cos(ra_rad)))) % 360.0
    )


def _footprint(
    run: Run, scale: float
) -> tuple[WCS, dict[str, tuple[WCS, int, int]], np.ndarray, np.ndarray]:
    """Tangent-plane WCS at the campaign centre, tile WCSs, and pixel bounds."""
    centres = []
    walls: dict[str, tuple[WCS, int, int]] = {}
    for tile, (header, _) in run.tiles.items():
        w = WCS(header)
        nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
        walls[tile] = (w, nx, ny)
        centres.append(w.all_pix2world([[nx / 2, ny / 2]], 1)[0])
    centres_arr = np.asarray(centres, dtype=float)
    lat = WCS(naxis=2)
    lat.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    lat.wcs.crval = [
        _circular_mean_ra_deg(centres_arr[:, 0]),
        float(np.median(centres_arr[:, 1])),
    ]
    lat.wcs.crpix = [0.0, 0.0]
    lat.wcs.cdelt = [-scale, scale]
    corners = []
    for w, nx, ny in walls.values():
        c = w.all_pix2world(
            [[0.5, 0.5], [nx + 0.5, 0.5], [0.5, ny + 0.5], [nx + 0.5, ny + 0.5]],
            1,
        )
        corners.append(lat.all_world2pix(c, 1))
    corners_arr = np.concatenate(corners)
    return lat, walls, np.floor(corners_arr.min(0)), np.ceil(corners_arr.max(0))


def _in_footprint(
    walls: dict[str, tuple[WCS, int, int]], ra: np.ndarray, dec: np.ndarray
) -> np.ndarray:
    keep = np.zeros(np.size(ra), dtype=bool)
    for w, nx, ny in walls.values():
        x, y = w.all_world2pix(ra, dec, 1)
        keep |= (x > 0.5) & (x < nx + 0.5) & (y > 0.5) & (y < ny + 0.5)
    return keep


def _lattice(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """Square sky lattice over the union of the campaign's tiles."""
    lat, walls, lo, hi = _footprint(run, float(run.cfg["grid_spacing_arcsec"]) / 3600.0)
    i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    ra, dec = lat.all_pix2world(i.ravel(), j.ravel(), 1)
    keep = _in_footprint(walls, ra, dec)
    return ra[keep], dec[keep]


def _exposure_hulls(
    run: Run, lat: WCS, margin: float = 30.0 / 3600.0
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Each exposure's CCDs as a convex hull in ``lat``, grown by ``margin`` deg."""
    hulls, corners = [], []
    for exp in run.exposures:
        with fits.open(run.exp_path(exp)) as f:
            n_ext = min(N_CCD, len(f) - 1)
            ccds = []
            for c in range(n_ext):
                raw_hdr = f[c + 1].header
                raw_nx = int(raw_hdr.get("NAXIS1", CCD_NX + 2 * OVERSCAN_X))
                overscan = OVERSCAN_X if raw_nx > CCD_NX else 0
                nx = CCD_NX if raw_nx >= CCD_NX else raw_nx
                ny = min(CCD_NY, int(raw_hdr.get("NAXIS2", CCD_NY)))
                hdr = trim_megacam_header(raw_hdr, overscan_x=overscan, nx=nx, ny=ny)
                ccds.append((WCS(hdr), nx, ny))
        sky = np.concatenate(
            [
                w.all_pix2world(
                    [
                        [0.5, 0.5],
                        [nx + 0.5, 0.5],
                        [0.5, ny + 0.5],
                        [nx + 0.5, ny + 0.5],
                    ],
                    1,
                )
                for w, nx, ny in ccds
            ]
        )
        xy = lat.all_world2pix(sky, 1)
        hull = ConvexHull(xy).equations.copy()
        hull[:, 2] -= margin / abs(lat.wcs.cdelt[1])
        hulls.append(hull)
        corners.append(xy)
    corners_arr = np.concatenate(corners)
    pad = margin / abs(lat.wcs.cdelt[1])
    return hulls, corners_arr.min(0) - pad, corners_arr.max(0) + pad


def _in_hulls(hulls: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    keep = np.zeros(np.size(x), dtype=bool)
    for h in hulls:
        inside = np.ones(np.size(x), dtype=bool)
        for a, b, c in h:
            inside &= a * x + b * y + c <= 0
        keep |= inside
    return keep


def _transplant(
    run: Run, ra: np.ndarray, dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transplant SKiLLS tangent-plane offsets onto the campaign centre.

    Returns ``(ra_on, dec_on, on_mask)`` where ``ra_on`` and ``dec_on`` are the
    transplanted coordinates of the rows with ``on_mask == True``.
    """
    lat, *_ = _footprint(run, 1.0 / 3600.0)
    hulls, lo, hi = _exposure_hulls(run, lat)
    src = lat.deepcopy()
    patch_centre = run.cfg.get("patch_centre")
    if patch_centre is not None:
        ra0, dec0 = float(patch_centre[0]), float(patch_centre[1])
    else:
        ra0 = _circular_mean_ra_deg(ra)
        dec0 = 0.5 * float(dec.min() + dec.max())
    src.wcs.crval = [ra0, dec0]

    max_r_deg = (
        float(np.hypot(max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1]))))
        / 3600.0
        + 0.5
    )
    cos_dec = max(float(np.cos(np.radians(min(abs(dec0) + max_r_deg, 89.0)))), 0.05)
    dra = np.abs((ra - ra0 + 180.0) % 360.0 - 180.0)
    cand = np.flatnonzero(
        (np.abs(dec - dec0) <= max_r_deg) & (dra * cos_dec <= max_r_deg)
    )

    on = np.zeros(ra.size, dtype=bool)
    ra2 = np.empty(0, dtype=np.float64)
    dec2 = np.empty(0, dtype=np.float64)
    if cand.size > 0:
        x, y = src.all_world2pix(ra[cand], dec[cand], 1)
        in_box = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        box_idx = cand[in_box]
        if box_idx.size > 0:
            xb, yb = x[in_box], y[in_box]
            hit = _in_hulls(hulls, xb, yb)
            sel = box_idx[hit]
            on[sel] = True
            if sel.size > 0:
                ra2, dec2 = lat.all_pix2world(xb[hit], yb[hit], 1)
    return ra2, dec2, on


def _read_skills(cfg: dict[str, Any], cols: list[str]) -> pd.DataFrame:
    paths = sorted(glob.glob(str(cfg["skills"])))
    if not paths:
        raise FileNotFoundError(f"skills matched no files: {cfg['skills']!r}")
    lo_m, hi_m = float(cfg["mag_range"][0]), float(cfg["mag_range"][1])
    parts = []
    for path in paths:
        t = feather.read_table(path, columns=cols, use_threads=False).to_pandas()
        mag = t[cfg["mag_column"]]
        keep = (
            np.isfinite(mag)
            & (mag >= lo_m)
            & (mag < hi_m)
            & np.isfinite(t["Re_arcsec"])
            & (t["Re_arcsec"] > 0.0)
            & np.isfinite(t["BA"])
            & np.isfinite(t["shape/sersic_n"])
        )
        parts.append(t[keep])
    return pd.concat(parts, ignore_index=True)


def make_truth(run: Run) -> Table:
    """Build the campaign's galaxy truth table (``skills`` or ``grid`` layout)."""
    cfg = run.cfg
    z_col = cfg.get("z_column", "zobs")
    cols = ["index", "Re_arcsec", "BA", "shape/sersic_n", cfg["mag_column"], z_col]
    colour_cols = (
        [f"{b}_SDSS_apparent_corr" for b in GALAXY_COLOUR_BANDS]
        if chromatic_enabled(cfg)
        else []
    )
    cols += [c for c in colour_cols if c not in cols]
    rng = np.random.default_rng([int(cfg["seed"]), 0])
    layout = cfg.get("layout")
    if layout == "grid":
        ra, dec = _lattice(run)
        skills = _read_skills(cfg, cols)
        pick = skills.iloc[rng.choice(len(skills), size=ra.size, replace=False)]
        pa_deg = rng.uniform(0.0, 180.0, ra.size)
    elif layout == "skills":
        skills = _read_skills(cfg, cols + ["ra", "dec", "PA_random"])
        ra, dec, on = _transplant(
            run, skills["ra"].to_numpy(), skills["dec"].to_numpy()
        )
        pick = skills[on]
        pa_deg = pick["PA_random"].to_numpy()
    else:
        raise ValueError(f"Unsupported layout {layout!r}; expected 'skills' or 'grid'")

    q = np.clip(pick["BA"].to_numpy(), Q_MIN, Q_MAX)
    g = (1.0 - q) / (1.0 + q)
    mag = pick[cfg["mag_column"]].to_numpy()
    colours = {
        f"SDSS_{b.upper()}": pick[c].to_numpy()
        for b, c in zip(GALAXY_COLOUR_BANDS, colour_cols)
    }
    return Table(
        {
            "ID": np.arange(ra.size, dtype=np.int64),
            "RA": ra,
            "DEC": dec,
            "SKILLS_INDEX": pick["index"].to_numpy().astype(np.int64),
            "Z_TRUE": pick[z_col].to_numpy().astype(np.float64),
            "MAG_R": mag,
            "FLUX_ZP30": 10.0 ** (-0.4 * (mag - 30.0)),
            "SERSIC_N": np.clip(
                pick["shape/sersic_n"].to_numpy(), SERSIC_N_MIN, SERSIC_N_MAX
            ),
            "RE_ARCSEC": pick["Re_arcsec"].to_numpy(),
            "HLR_ARCSEC": pick["Re_arcsec"].to_numpy() * np.sqrt(q),
            "Q": q,
            "PA_DEG": pa_deg,
            "G1_INT": g * np.cos(np.radians(2.0 * pa_deg)),
            "G2_INT": g * np.sin(np.radians(2.0 * pa_deg)),
            **colours,
        },
        meta={
            "LAYOUT": str(cfg["layout"]),
            "MAGCOL": str(cfg["mag_column"]),
            "SEED": int(cfg["seed"]),
            "ENGINE": "narcissus",
            "COMMENT": [
                "Rendered via narcissus.images.injection.inject_arms.",
                "Shapes are reduced shears g in IAU sky coordinates; "
                "HLR_ARCSEC = RE_ARCSEC * sqrt(Q) is circularised half-light radius.",
            ],
        },
    )


def _load_star_catalogues(
    cfg: dict[str, Any],
) -> list[tuple[str, float, pd.DataFrame]]:
    raw = cfg.get("catalogues")
    if raw is None:
        raw = [cfg["catalogue"]]
    elif isinstance(raw, str):
        raw = [raw]
    paths: list[str] = []
    for entry in raw:
        matched = sorted(glob.glob(str(entry)))
        paths.extend(matched if matched else [str(entry)])
    if not paths:
        raise ValueError("star_population matched no catalogues")
    lo_m, hi_m = float(cfg["mag_range"][0]), float(cfg["mag_range"][1])
    cats = []
    for p in paths:
        df = feather.read_table(p, use_threads=False).to_pandas()
        m_area = re.search(r"_([\d.]+)deg2_", Path(p).name)
        if not m_area:
            raise ValueError(
                f"Cannot parse area in deg^2 from star catalogue name: {p}"
            )
        area = float(m_area.group(1))
        df = df[(df["r"] >= lo_m) & (df["r"] < hi_m)]
        cats.append((Path(p).name, len(df) / area, df))
    cats.sort(key=lambda item: item[1])
    return cats


def _sample_tile_densities(
    spec: Any, n_tiles: int, rng: np.random.Generator
) -> np.ndarray:
    if np.ndim(spec) == 0:
        return np.full(n_tiles, float(spec), dtype=float)
    vals = np.sort(np.asarray(spec, dtype=float))
    if vals.size == 0 or np.any(vals < 0):
        raise ValueError(f"tile_density_per_deg2 must be non-negative, got {spec!r}")
    if vals.size == 1:
        return np.full(n_tiles, float(vals[0]), dtype=float)
    knots = np.linspace(0.0, 1.0, vals.size)
    return np.interp(rng.uniform(0.0, 1.0, size=n_tiles), knots, vals)


def make_stars(run: Run) -> Table:
    """Build the campaign's TRILEGAL star table with optional per-tile density."""
    cfg = run.cfg["star_population"]
    cats = _load_star_catalogues(cfg)
    lat, walls, *_ = _footprint(run, 1.0 / 3600.0)
    hulls, lo, hi = _exposure_hulls(run, lat)
    box = float(np.prod(hi - lo)) / 3600.0**2
    rng = np.random.default_rng([int(run.cfg["seed"]), 1])
    colour_bands = STAR_COLOUR_BANDS if chromatic_enabled(run.cfg) else ()

    density_spec = cfg.get("tile_density_per_deg2")
    if density_spec is None:
        if len(cats) != 1:
            raise ValueError(
                "star_population with multiple catalogues requires tile_density_per_deg2"
            )
        name, dens, cat = cats[0]
        n = int(rng.poisson(dens * box))
        x = rng.uniform(lo[0], hi[0], n)
        y = rng.uniform(lo[1], hi[1], n)
        ra, dec = lat.all_pix2world(x, y, 1)
        on = _in_hulls(hulls, x, y)
        n_on = int(on.sum())
        pick = cat.iloc[rng.choice(len(cat), size=n_on)]
        mag = pick["r"].to_numpy()
        colours = {f"SDSS_{b.upper()}": pick[b].to_numpy() for b in colour_bands}
        return Table(
            {
                "ID": np.arange(n_on, dtype=np.int64),
                "RA": ra[on],
                "DEC": dec[on],
                "CATALOGUE_INDEX": pick["index"].to_numpy().astype(np.int64),
                "MAG_R": mag,
                "FLUX_ZP30": 10.0 ** (-0.4 * (mag - 30.0)),
                "TILE_DENSITY": np.full(n_on, dens, dtype=np.float64),
                **colours,
            },
            meta={"CATALOG": name, "SEED": int(run.cfg["seed"])},
        )

    tile_names = sorted(walls)
    tile_centres_sky = np.array(
        [
            walls[t][0].all_pix2world([[walls[t][1] / 2.0, walls[t][2] / 2.0]], 1)[0]
            for t in tile_names
        ]
    )
    tile_xy = lat.all_world2pix(tile_centres_sky, 1)
    tile_dens = _sample_tile_densities(density_spec, len(tile_names), rng)
    rho_max = float(tile_dens.max())

    n_cand = int(rng.poisson(rho_max * box)) if rho_max > 0 else 0
    x = rng.uniform(lo[0], hi[0], n_cand)
    y = rng.uniform(lo[1], hi[1], n_cand)
    on = _in_hulls(hulls, x, y)
    x, y = x[on], y[on]

    if len(x):
        _, tile_idx = cKDTree(tile_xy).query(np.column_stack((x, y)), k=1)
        keep = rng.uniform(0.0, 1.0, size=len(x)) < (tile_dens[tile_idx] / rho_max)
        x, y, tile_idx = x[keep], y[keep], tile_idx[keep]
    else:
        tile_idx = np.empty(0, dtype=np.int64)

    n_keep = len(x)
    ra, dec = lat.all_pix2world(x, y, 1) if n_keep else (np.empty(0), np.empty(0))
    native_dens = np.array([c[1] for c in cats], dtype=float)
    cat_for_tile = np.argmin(np.abs(tile_dens[:, None] - native_dens[None, :]), axis=1)

    mag = np.empty(n_keep, dtype=np.float64)
    cat_idx = np.empty(n_keep, dtype=np.int64)
    colours = {f"SDSS_{b.upper()}": np.empty(n_keep) for b in colour_bands}
    star_tile_dens = tile_dens[tile_idx] if n_keep else np.empty(0, dtype=np.float64)
    for ci, (_, _, df) in enumerate(cats):
        mask = (cat_for_tile[tile_idx] == ci) if n_keep else np.zeros(0, dtype=bool)
        m_n = int(mask.sum())
        if m_n:
            pick = df.iloc[rng.choice(len(df), size=m_n)]
            mag[mask] = pick["r"].to_numpy()
            cat_idx[mask] = pick["index"].to_numpy().astype(np.int64)
            for b in colour_bands:
                colours[f"SDSS_{b.upper()}"][mask] = pick[b].to_numpy()

    return Table(
        {
            "ID": np.arange(n_keep, dtype=np.int64),
            "RA": ra,
            "DEC": dec,
            "CATALOGUE_INDEX": cat_idx,
            "MAG_R": mag,
            "FLUX_ZP30": 10.0 ** (-0.4 * (mag - 30.0)),
            "TILE_DENSITY": star_tile_dens,
            **colours,
        },
        meta={
            "CATALOG": ",".join(c[0] for c in cats),
            "SEED": int(run.cfg["seed"]),
            "RHOMEAN": float(tile_dens.mean()),
        },
    )


def build_branch_truths(
    truth_table: Table,
    stars_table: Table | None,
    branches: dict[str, BranchSpec],
    *,
    seed: int,
    sed_id: np.ndarray | None = None,
) -> tuple[dict[str, TruthCatalog], np.ndarray, np.ndarray]:
    """Convert ``truth.fits`` and optional ``stars.fits`` into paired ``TruthCatalog``s.

    ``sed_id`` (galaxies then stars) indexes each object's row of the chromatic
    spectrum library; without it every object has ``sed_id = -1``.

    Every branch shares identical ``object_id`` ordering so
    ``narcissus.images.injection.inject_arms`` deduplicates stars and
    identically sheared galaxies across branches in a single pass.
    """
    ng = len(truth_table)
    ns = len(stars_table) if stars_table is not None else 0
    nt = ng + ns

    ra_g = np.asarray(truth_table["RA"], dtype=np.float64)
    dec_g = np.asarray(truth_table["DEC"], dtype=np.float64)
    z_g = np.asarray(truth_table["Z_TRUE"], dtype=np.float32)
    e1_g = np.asarray(truth_table["G1_INT"], dtype=np.float32)
    e2_g = np.asarray(truth_table["G2_INT"], dtype=np.float32)
    hlr_g = np.asarray(truth_table["HLR_ARCSEC"], dtype=np.float32)
    n_g = np.asarray(truth_table["SERSIC_N"], dtype=np.float32)
    flux_g = ab_mag_to_nanomaggies(np.asarray(truth_table["MAG_R"], dtype=np.float64))

    if ns > 0 and stars_table is not None:
        ra = np.concatenate([ra_g, np.asarray(stars_table["RA"], dtype=np.float64)])
        dec = np.concatenate([dec_g, np.asarray(stars_table["DEC"], dtype=np.float64)])
        z_all = np.concatenate([z_g, np.zeros(ns, dtype=np.float32)])
        e1_all = np.concatenate([e1_g, np.zeros(ns, dtype=np.float32)])
        e2_all = np.concatenate([e2_g, np.zeros(ns, dtype=np.float32)])
        hlr_all = np.concatenate([hlr_g, np.full(ns, np.nan, dtype=np.float32)])
        n_all = np.concatenate([n_g, np.full(ns, np.nan, dtype=np.float32)])
        flux_all = np.concatenate(
            [
                flux_g,
                ab_mag_to_nanomaggies(
                    np.asarray(stars_table["MAG_R"], dtype=np.float64)
                ),
            ]
        )
        obj_type = np.concatenate(
            [
                np.full(ng, int(ObjectType.GALAXY), dtype=np.uint8),
                np.full(ns, int(ObjectType.STAR), dtype=np.uint8),
            ]
        )
        morph = np.concatenate(
            [
                np.full(ng, int(MorphType.SERSIC), dtype=np.uint8),
                np.full(ns, int(MorphType.POINT), dtype=np.uint8),
            ]
        )
    else:
        ra, dec = ra_g, dec_g
        z_all, e1_all, e2_all = z_g, e1_g, e2_g
        hlr_all, n_all, flux_all = hlr_g, n_g, flux_g
        obj_type = np.full(ng, int(ObjectType.GALAXY), dtype=np.uint8)
        morph = np.full(ng, int(MorphType.SERSIC), dtype=np.uint8)

    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(BAND_R,),
        seed_manifest={"background": int(seed), "shot_noise": int(seed) + 1001},
    )
    common_cols: dict[str, np.ndarray] = {
        "object_id": np.arange(1, nt + 1, dtype=np.int64),
        "object_type": obj_type,
        "ra": ra,
        "dec": dec,
        "z_true": z_all,
        "e1_int": e1_all,
        "e2_int": e2_all,
        "kappa": np.zeros(nt, dtype=np.float32),
        "weight": np.ones(nt, dtype=np.float32),
        "sed_id": (
            np.full(nt, -1, dtype=np.int32)
            if sed_id is None
            else np.asarray(sed_id, dtype=np.int32)
        ),
        "morph_type": morph,
        "hlr": hlr_all,
        "sersic_n": n_all,
        "bulge_frac": np.zeros(nt, dtype=np.float32),
        "bulge_hlr": np.full(nt, np.nan, dtype=np.float32),
        "tomo_bin": np.full(nt, -1, dtype=np.int16),
        "inj_tier": np.zeros(nt, dtype=np.uint8),
        "inj_weight": np.ones(nt, dtype=np.float32),
        "pair_id": np.full(nt, -1, dtype=np.int64),
        "rot_angle": np.zeros(nt, dtype=np.float32),
        f"flux_{BAND_R}": flux_all.astype(np.float32, copy=False),
    }

    arms: dict[str, TruthCatalog] = {}
    for b, spec in branches.items():
        gamma1 = np.zeros(nt, dtype=np.float32)
        gamma2 = np.zeros(nt, dtype=np.float32)
        if ng > 0:
            if spec.z_range is None:
                gamma1[:ng] = spec.g[0]
                gamma2[:ng] = spec.g[1]
            else:
                z_lo, z_hi = spec.z_range
                in_slice = (z_g >= z_lo) & (z_g < z_hi)
                gamma1[:ng] = np.where(in_slice, spec.g[0], spec.g_bg[0])
                gamma2[:ng] = np.where(in_slice, spec.g[1], spec.g_bg[1])
        arms[b] = TruthCatalog.from_arrays(
            {**common_cols, "gamma1": gamma1, "gamma2": gamma2},
            metadata=meta,
        )
    return arms, ra, dec


def chromatic_seds(
    truth_table: Table, stars_table: Table | None, *, n_fine: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """In-band MegaCam r photon weights of every object, and its row in them.

    Galaxies are template mixes fitted to their SDSS ugriz magnitudes at
    ``Z_TRUE``; stars share the 28 Pickles template rows appended after them.

    Returns
    -------
    weights : np.ndarray
        ``(n_gal + 28, n_fine)`` photon weights on `fine_band_grid` bins.
    sed_id : np.ndarray
        Row of ``weights`` for each object, galaxies then stars.
    """
    gal_mags = np.column_stack(
        [np.asarray(truth_table[f"SDSS_{b.upper()}"]) for b in GALAXY_COLOUR_BANDS]
    )
    weights = galaxy_photon_weights(
        np.asarray(truth_table["Z_TRUE"]),
        gal_mags,
        [SDSS_BANDPASS.format(b) for b in GALAXY_COLOUR_BANDS],
        n_fine=n_fine,
    )
    ng = len(truth_table)
    sed_id = np.arange(ng, dtype=np.int32)
    if stars_table is not None:
        star_mags = np.column_stack(
            [np.asarray(stars_table[f"SDSS_{b.upper()}"]) for b in STAR_COLOUR_BANDS]
        ).reshape(len(stars_table), len(STAR_COLOUR_BANDS))
        star_weights, template = star_photon_weights(
            star_mags,
            [SDSS_BANDPASS.format(b) for b in STAR_COLOUR_BANDS],
            n_fine=n_fine,
        )
        weights = np.concatenate([weights, star_weights])
        sed_id = np.concatenate([sed_id, ng + template.astype(np.int32)])
    return weights, sed_id


# --- PSF moments & single-exposure injection ------------------------------


def _measure_psf_hsm(stamp: np.ndarray, header: fits.Header) -> dict[str, float]:
    """Measure sky-frame HSM moments of a CCD-centre PSF stamp."""
    gwcs = galsim.GSFitsWCS(header=header)
    nx = int(header.get("NAXIS1", CCD_NX))
    ny = int(header.get("NAXIS2", CCD_NY))
    local = gwcs.local(galsim.PositionD((nx + 1) / 2.0, (ny + 1) / 2.0))
    mom = galsim.hsm.FindAdaptiveMom(
        galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), wcs=local),
        strict=False,
        use_sky_coords=True,
    )
    try:
        from shapepipe.modules.psfex_interp_package.psfex_interp import (
            _hsm_columns,
            _hsm_row,
        )

        return _hsm_columns(_hsm_row(stamp, mom, local), "PSF")
    except ImportError:
        ok = mom.moments_status == 0 and not mom.error_message
        g1 = float(mom.observed_shape.g1) if ok else np.nan
        g2 = float(mom.observed_shape.g2) if ok else np.nan
        t_val = float(2.0 * mom.moments_sigma**2) if ok else np.nan
        return {
            "HSM_T_PSF": t_val,
            "HSM_G1_PSF": g1,
            "HSM_G2_PSF": g2,
            "HSM_FLAG_PSF": int(bool(mom.error_message or mom.moments_status != 0)),
        }


# Globals shared across forked worker processes.
_G_RUN: Run | None = None
_G_ARMS: dict[str, TruthCatalog] | None = None
_G_RA: np.ndarray | None = None
_G_DEC: np.ndarray | None = None
_G_BBOX_INDEX: "_SkyBBoxIndex | None" = None
_G_EXPOSURES: ExposureTable | None = None
_G_PSF: PsfExField | None = None
_G_INSTR: InstrumentConfig | None = None
_G_INJECT_KW: dict[str, Any] | None = None


def _worker_build_exp_table(args: tuple[int, Path, dict[str, int]]) -> pa.Table:
    eid, exp_dir, seeds = args
    return build_exposure_table(
        [eid], exposures_dir=exp_dir, seed_manifest=seeds, compute_sky_stats=True
    ).table


def _near_bbox(
    ra: np.ndarray,
    dec: np.ndarray,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    pad_deg: float = 0.06,
) -> np.ndarray:
    cos_d = max(float(np.cos(np.radians(0.5 * (dec_min + dec_max)))), 0.1)
    pad_ra = pad_deg / cos_d
    in_dec = (dec >= dec_min - pad_deg) & (dec <= dec_max + pad_deg)
    if ra_min <= ra_max:
        lo, hi = ra_min - pad_ra, ra_max + pad_ra
        if lo < 0.0:
            in_ra = (ra >= lo + 360.0) | (ra <= hi)
        elif hi > 360.0:
            in_ra = (ra >= lo) | (ra <= hi - 360.0)
        else:
            in_ra = (ra >= lo) & (ra <= hi)
    else:
        in_ra = (ra >= ra_min - pad_ra) | (ra <= ra_max + pad_ra)
    return in_dec & in_ra


class _SkyBBoxIndex:
    """Dec-sorted index for exact sky bounding-box queries across CCDs."""

    def __init__(self, ra: np.ndarray, dec: np.ndarray):
        self.order = np.argsort(dec, kind="mergesort")
        self.dec = dec[self.order]
        self.ra = ra[self.order]

    def query(
        self,
        ra_min: float,
        ra_max: float,
        dec_min: float,
        dec_max: float,
        pad_deg: float = 0.06,
    ) -> np.ndarray:
        lo = int(np.searchsorted(self.dec, dec_min - pad_deg, side="left"))
        hi = int(np.searchsorted(self.dec, dec_max + pad_deg, side="right"))
        if lo >= hi:
            return np.empty(0, dtype=np.intp)
        ra_sub = self.ra[lo:hi]
        cos_d = max(float(np.cos(np.radians(0.5 * (dec_min + dec_max)))), 0.1)
        pad_ra = pad_deg / cos_d
        if ra_min <= ra_max:
            rlo, rhi = ra_min - pad_ra, ra_max + pad_ra
            if rlo < 0.0:
                in_ra = (ra_sub >= rlo + 360.0) | (ra_sub <= rhi)
            elif rhi > 360.0:
                in_ra = (ra_sub >= rlo) | (ra_sub <= rhi - 360.0)
            else:
                in_ra = (ra_sub >= rlo) & (ra_sub <= rhi)
        else:
            in_ra = (ra_sub >= ra_min - pad_ra) | (ra_sub <= ra_max + pad_ra)
        idx = self.order[lo:hi][in_ra]
        idx.sort()
        return idx


def _worker_inject_ccd(row_idx: int) -> dict[str, Any]:
    """Inject all branches onto one CCD via ``narcissus.images.injection.inject_arms``."""
    assert _G_RUN is not None and _G_EXPOSURES is not None
    assert _G_ARMS is not None and _G_RA is not None and _G_DEC is not None
    assert _G_PSF is not None and _G_INSTR is not None and _G_INJECT_KW is not None

    sub_exp = ExposureTable(_G_EXPOSURES.table.slice(row_idx, 1), _G_EXPOSURES.metadata)
    exp_id = int(sub_exp["exp_id"][0])
    ccd_id = int(sub_exp["ccd_id"][0])
    exp_str = f"{exp_id:07d}"
    ra_min = float(sub_exp["ra_min"][0])
    ra_max = float(sub_exp["ra_max"][0])
    dec_min = float(sub_exp["dec_min"][0])
    dec_max = float(sub_exp["dec_max"][0])
    rms = float(np.sqrt(float(sub_exp["noise_var"][0])))

    near_idx = (
        _G_BBOX_INDEX.query(ra_min, ra_max, dec_min, dec_max)
        if _G_BBOX_INDEX is not None
        else np.flatnonzero(_near_bbox(_G_RA, _G_DEC, ra_min, ra_max, dec_min, dec_max))
    )
    pa_idx = pa.array(near_idx, type=pa.int64())
    sub_arms = {
        b: TruthCatalog(table=cat.table.take(pa_idx), metadata=cat.metadata)
        for b, cat in _G_ARMS.items()
    }
    first_cat = next(iter(sub_arms.values()))
    obj_types = first_cat["object_type"]

    cond = UnionsTileConditions(
        tile_id="campaign",
        instrument=_G_INSTR,
        exposures=sub_exp,
        psf_true=_G_PSF,
        psf_model=_G_PSF,
        tile_header="",
        tile_naxis1=10000,
        tile_naxis2=10000,
        tile_center=(0.0, 0.0),
        exposure_ids=(exp_id,),
    )
    imsets = inject_arms(sub_arms, cond, **_G_INJECT_KW)

    first_imset = next(iter(imsets.values()))
    injected = first_imset.injected
    n_gal = int(np.count_nonzero(injected & (obj_types == int(ObjectType.GALAXY))))
    n_star = int(np.count_nonzero(injected & (obj_types == int(ObjectType.STAR))))

    model = _G_PSF.get_model(exp_id, ccd_id)
    centre_stamp = _G_PSF.center_stamp(exp_id, ccd_id)
    first_ccd = first_imset.get_ccd(exp_id, ccd_id, BAND_R)
    hdr = fits.Header.fromstring(first_ccd.header, sep="\n")
    shapes = _measure_psf_hsm(centre_stamp, hdr)

    work = _G_RUN.shared / "work" / _G_RUN.work_id / exp_str
    work.mkdir(parents=True, exist_ok=True)
    dynamic_wht = bool(_G_INJECT_KW.get("update_variance_plane", False))
    for b, imset in imsets.items():
        ccd_obj = imset.get_ccd(exp_id, ccd_id, BAND_R)
        np.save(
            work / f"{ccd_id:02d}-{b}.npy",
            np.ascontiguousarray(ccd_obj.science, dtype=np.float32),
        )
        if dynamic_wht:
            np.save(
                work / f"{ccd_id:02d}-{b}-weight.npy",
                np.ascontiguousarray(ccd_obj.weight, dtype=np.float32),
            )
    if not dynamic_wht:
        np.save(
            work / f"{ccd_id:02d}-weight.npy",
            np.ascontiguousarray(first_ccd.weight, dtype=np.float32),
        )
    flg_arr = (
        np.ascontiguousarray(first_ccd.flag, dtype=np.int16)
        if first_ccd.flag is not None
        else np.zeros(
            (int(sub_exp["naxis2"][0]), int(sub_exp["naxis1"][0])), dtype=np.int16
        )
    )
    np.save(work / f"{ccd_id:02d}-flag.npy", flg_arr)

    return {
        "EXPOSURE": exp_id,
        "CCD": ccd_id,
        "RMS": rms,
        "N_GAL": n_gal,
        "N_STAR": n_star,
        "PSF_MODEL": "psfex",
        "PSFEX_ACCEPTED": int(model.accepted),
        "PSFEX_CHI2": float(model.chi2),
        "PSFEX_GATE": bool(model.passes_shapepipe_gate),
        "HEADER": first_ccd.header,
        "VIGNET": centre_stamp,
        "SHAPES": shapes,
    }


def _link(src: Path, dst: Path) -> None:
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno != 18:  # EXDEV: cross-device link
                raise
            os.symlink(os.path.realpath(src), dst)


def _assemble_exposure(
    run: Run, exp: str, rows: list[dict[str, Any]], *, dynamic_weight: bool
) -> None:
    """Write one exposure's per-branch image MEFs and weight/flag MEFs."""
    work = run.shared / "work" / run.work_id / exp
    primary = fits.getheader(run.exp_path(exp), 0)
    ordered = sorted(rows, key=lambda r: r["CCD"])
    headers = [fits.Header.fromstring(r["HEADER"], sep="\n") for r in ordered]

    def write(path: Path, part: str) -> None:
        tmp = path.with_name(f"{path.name}.{run.work_id}.tmp")
        fits.PrimaryHDU(header=primary).writeto(tmp, overwrite=True)
        for row, h in zip(ordered, headers):
            ccd = int(row["CCD"])
            fits.append(tmp, np.load(work / f"{ccd:02d}-{part}.npy"), header=h)
        os.replace(tmp, path)

    psf_pkl = run.shared / "psf" / f"{exp}.pickle"
    if not psf_pkl.exists():
        tmp = psf_pkl.with_name(f"{psf_pkl.name}.{run.work_id}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(
                [{k: v for k, v in r.items() if k != "HEADER"} for r in ordered], f
            )
        os.replace(tmp, psf_pkl)

    shared_exp = run.shared / "SP_exp"
    shared_exp.mkdir(parents=True, exist_ok=True)
    shared_kinds = ("flag",) if dynamic_weight else ("weight", "flag")
    for kind in shared_kinds:
        dst = shared_exp / exp_file(kind, exp)
        if not dst.exists():
            write(dst, kind)

    for b, sim in run.sim.items():
        d = sim / "images" / "SP_exp"
        d.mkdir(parents=True, exist_ok=True)
        if dynamic_weight:
            write(d / exp_file("weight", exp), f"{b}-weight")
            _link(shared_exp / exp_file("flag", exp), d / exp_file("flag", exp))
        else:
            for kind in ("weight", "flag"):
                _link(shared_exp / exp_file(kind, exp), d / exp_file(kind, exp))
        write(d / exp_file("image", exp), b)
    shutil.rmtree(work)


# --- SWarp tile coaddition ------------------------------------------------


def _coadd_tile(task: tuple[Run, str, str, int, bool]) -> str:
    """SWarp one branch's exposures onto a real tile's pixel grid."""
    run, tile, branch, nthreads, subtract_back = task
    header, exps = run.tiles[tile]
    sim = run.sim[branch]
    out = sim / "images" / "SP_tiles"
    out.mkdir(parents=True, exist_ok=True)
    tmp = run.shared / "work" / "swarp" / f"{tile}-{branch}"
    tmp.mkdir(parents=True, exist_ok=True)
    img = tmp / f"CFIS_simu_image-{tile_name(tile)}.fits"
    wht = tmp / f"CFIS_simu_weight-{tile_name(tile)}.fits"
    img.with_suffix(".head").write_text(
        _build_tile_swarp_head(header), encoding="utf-8"
    )

    sp_exp = sim / "images" / "SP_exp"
    swarp_bin = (
        run.cfg.get("swarp")
        or shutil.which("swarp")
        or shutil.which("SWarp")
        or "swarp"
    )
    cmd = [
        swarp_bin,
        ",".join(str(sp_exp / exp_file("image", e)) for e in exps),
        "-IMAGEOUT_NAME",
        str(img),
        "-WEIGHTOUT_NAME",
        str(wht),
        "-WEIGHT_TYPE",
        "MAP_WEIGHT",
        "-WEIGHT_IMAGE",
        ",".join(str(sp_exp / exp_file("weight", e)) for e in exps),
        "-COMBINE_TYPE",
        "WEIGHTED",
        "-RESAMPLING_TYPE",
        "LANCZOS3",
        "-SUBTRACT_BACK",
        "Y" if subtract_back else "N",
        "-FSCALE_KEYWORD",
        "FSCALE",
        "-GAIN_KEYWORD",
        "GAIN",
        "-COPY_KEYWORDS",
        "OBJECT,FILTER",
        "-RESAMPLE_DIR",
        str(tmp),
        "-VMEM_DIR",
        str(tmp),
        "-MEM_MAX",
        "4096",
        "-COMBINE_BUFSIZE",
        "4096",
        "-NTHREADS",
        str(nthreads),
        "-WRITE_XML",
        "N",
        "-VERBOSE_TYPE",
        "QUIET",
    ]
    subprocess.run(cmd, check=True, cwd=tmp)
    with fits.open(img, mode="update") as f:
        h = f[0].header
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for line in header.get("HISTORY", []):
            h.add_history(
                re.sub(r"(\d{7})p\.fits", r"simu_image-\1.fits", str(line).strip())
            )
    os.replace(img, out / img.name)
    os.replace(wht, out / wht.name)
    shutil.rmtree(tmp)
    return f"{tile}:{branch}"


# --- driver ---------------------------------------------------------------


def _done_exposure(run: Run, exp: str) -> bool:
    if not (run.shared / "psf" / f"{exp}.pickle").exists():
        return False
    return all(
        (s / "images" / "SP_exp" / exp_file(kind, exp)).exists()
        for s in run.sim.values()
        for kind in ("image", "weight", "flag")
    )


def _done_tile_branch(run: Run, tile: str, branch: str) -> bool:
    sp_tiles = run.sim[branch] / "images" / "SP_tiles"
    tag = tile_name(tile)
    return (sp_tiles / f"CFIS_simu_image-{tag}.fits").exists() and (
        sp_tiles / f"CFIS_simu_weight-{tag}.fits"
    ).exists()


def _done_tile(run: Run, tile: str) -> bool:
    return all(_done_tile_branch(run, tile, b) for b in run.branches)


def _parallel(func: Any, tasks: list[Any], jobs: int):
    with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(func, t) for t in tasks]
        try:
            for f in as_completed(futures):
                yield f.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def finish(run: Run) -> None:
    """Write ``psf_dict``, ``ccds.parquet``, ``tiles.txt``, ``basic_info.txt``, and truth links."""
    rows: list[dict[str, Any]] = []
    for path in sorted((run.shared / "psf").glob("*.pickle")):
        with open(path, "rb") as f:
            rows += pickle.load(f)

    if run.cfg.get("psf_dict"):
        psf_dict = {
            f"{r['EXPOSURE']}-{r['CCD']}": {
                "VIGNET": r["VIGNET"],
                "SHAPES": r["SHAPES"],
            }
            for r in rows
        }
        psf_dict_path = Path(run.cfg["psf_dict"])
        psf_dict_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = psf_dict_path.with_name(f"{psf_dict_path.name}.{run.work_id}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(psf_dict, f)
        os.replace(tmp, psf_dict_path)

    if rows:
        table = pd.DataFrame(
            [
                {k: v for k, v in r.items() if k not in ("VIGNET", "SHAPES")}
                | {
                    k: r["SHAPES"].get(k, np.nan)
                    for k in ("HSM_T_PSF", "HSM_G1_PSF", "HSM_G2_PSF")
                }
                for r in rows
            ]
        )
        tmp_pq = run.shared / f"ccds.{run.work_id}.parquet.tmp"
        table.to_parquet(tmp_pq)
        os.replace(tmp_pq, run.shared / "ccds.parquet")

    tiles = [t for t in run.tiles if _done_tile(run, t)]
    for b, sim in run.sim.items():
        sim.mkdir(parents=True, exist_ok=True)
        (sim / "tiles.txt").write_text("".join(f"{t}\n" for t in tiles))
        spec = run.branches[b]
        g1, g2 = spec.g
        info_lines = [
            f"g_cosmic = {g1} {g2}",
            f"branch = {b}",
            f"campaign_dir = {run.campaign}",
            "generator = narcissus",
        ]
        if run.cfg.get("psf_dict"):
            info_lines.append(f"psf_dict = {run.cfg['psf_dict']}")
        if spec.z_range is not None:
            info_lines.append(f"z_range = {spec.z_range[0]} {spec.z_range[1]}")
            info_lines.append(f"g_bg = {spec.g_bg[0]} {spec.g_bg[1]}")
        (sim / "basic_info.txt").write_text("\n".join(info_lines) + "\n")
        cat = sim / "catalogues" / "input"
        cat.mkdir(parents=True, exist_ok=True)
        _link(run.shared / "truth.fits", cat / "truth.fits")
        if (run.shared / "stars.fits").exists():
            _link(run.shared / "stars.fits", cat / "stars.fits")


def run_campaign(
    cfg: dict[str, Any],
    *,
    jobs: int | None = None,
    tiles: list[str] | None = None,
    branches: list[str] | None = None,
    shard: tuple[int, int] | None = None,
) -> Run:
    """Execute an end-to-end ``narcissus`` UNIONS image-simulation campaign."""
    run = Run(cfg)
    if branches:
        unknown = [b for b in branches if b not in run.branches]
        if unknown:
            raise ValueError(
                f"Unknown branches: {unknown} (configured: {list(run.branches)})"
            )
        run.branches = {b: run.branches[b] for b in branches}
        run.sim = {b: run.sim[b] for b in branches}

    n_jobs = max(1, int(jobs or os.cpu_count() or 1))
    build_tiles = list(tiles) if tiles else run.build
    exps = sorted({e for t in build_tiles for e in run.tiles[t][1]})
    run.shared.mkdir(parents=True, exist_ok=True)
    (run.shared / "psf").mkdir(exist_ok=True)

    truth_path = run.shared / "truth.fits"
    if not truth_path.exists():
        tmp_truth = truth_path.with_name(f"{truth_path.name}.{run.work_id}.tmp")
        make_truth(run).write(str(tmp_truth), format="fits", overwrite=True)
        os.replace(tmp_truth, truth_path)
    truth_table = Table.read(truth_path)
    print(f"truth: {len(truth_table)} galaxies", flush=True)

    stars_table = None
    if "star_population" in run.cfg:
        stars_path = run.shared / "stars.fits"
        if not stars_path.exists():
            tmp_stars = stars_path.with_name(f"{stars_path.name}.{run.work_id}.tmp")
            make_stars(run).write(str(tmp_stars), format="fits", overwrite=True)
            os.replace(tmp_stars, stars_path)
        stars_table = Table.read(stars_path)
        print(f"stars: {len(stars_table)}", flush=True)

    sed_id = None
    chromatic = None
    if chromatic_enabled(run.cfg):
        seds_path = run.shared / "seds.npz"
        if not seds_path.exists():
            weights, sed_id = chromatic_seds(truth_table, stars_table)
            tmp_seds = seds_path.with_name(f"seds.{run.work_id}.tmp.npz")
            np.savez(tmp_seds, weights=weights, sed_id=sed_id)
            os.replace(tmp_seds, seds_path)
        with np.load(seds_path) as seds:
            weights, sed_id = seds["weights"], seds["sed_id"]
        chromatic = SpectralPsf(
            MEGACAM_R_OPTICS,
            fine_band_grid("cfht_megacam-r", weights.shape[1])[1],
            weights,
            n_render=int(run.cfg["chromatic"].get("n_render", 5)),
            focal_plane=megacam_focal_plane_deg,
        )
        print(f"chromatic: {weights.shape[0]} spectra", flush=True)

    if shard is not None:
        exps = exps[shard[0] :: shard[1]]
    todo_exps = [e for e in exps if not _done_exposure(run, e)]

    inject_kw = resolve_inject_kwargs(run.cfg)
    if chromatic is not None:
        inject_kw["chromatic"] = chromatic
    dynamic_wht = bool(inject_kw.get("update_variance_plane", False))
    subtract_back = inject_kw["bg"] is BackgroundMode.REAL

    if todo_exps:
        psf_cfg = run.cfg["psf"]
        psf_model = psf_cfg.get("model", "psfex")
        if psf_model != "psfex":
            raise ValueError(
                f"unsupported psf.model {psf_model!r}; only 'psfex' is supported"
            )
        seed = int(run.cfg["seed"])
        seeds = {"background": seed, "shot_noise": seed + 1001}
        exp_dir = run.campaign / "exposures"

        if n_jobs == 1 or len(todo_exps) == 1:
            exp_tables = [
                _worker_build_exp_table((int(e), exp_dir, seeds)) for e in todo_exps
            ]
        else:
            exp_tables = list(
                _parallel(
                    _worker_build_exp_table,
                    [(int(e), exp_dir, seeds) for e in todo_exps],
                    min(n_jobs, len(todo_exps)),
                )
            )
        exp_meta = ExposureMetadata(
            spin2=Spin2Convention.IAU,
            seed_manifest=seeds,
            survey="unions_cfis",
        )
        exposures = ExposureTable(table=pa.concat_tables(exp_tables), metadata=exp_meta)
        expected_ccds: dict[str, int] = {}
        for eid_val in exposures["exp_id"]:
            key = f"{int(eid_val):07d}"
            expected_ccds[key] = expected_ccds.get(key, 0) + 1

        arms, ra_all, dec_all = build_branch_truths(
            truth_table, stars_table, run.branches, seed=seed, sed_id=sed_id
        )
        psf_field = PsfExField(
            exp_psf_dir=psf_cfg["psfex_models"],
            exposures=exposures,
            pattern=str(psf_cfg.get("pattern", PSFEX_PATTERN)),
            trim_offset_x=-float(OVERSCAN_X),
            vary=bool(psf_cfg.get("vary", True)),
        )
        instr = InstrumentConfig(
            name="cfis_megacam",
            pixel_scale=0.1857,
            bands=(BAND_R,),
            detection_bands=(BAND_R,),
            edge_buffer_px=250,
            saturation_adu=UNIONS_SATURATION_ADU,
            gain_default=DEFAULT_GAIN,
        )

        global \
            _G_RUN, \
            _G_ARMS, \
            _G_RA, \
            _G_DEC, \
            _G_BBOX_INDEX, \
            _G_EXPOSURES, \
            _G_PSF, \
            _G_INSTR, \
            _G_INJECT_KW
        _G_RUN = run
        _G_ARMS = arms
        _G_RA = ra_all
        _G_DEC = dec_all
        _G_BBOX_INDEX = _SkyBBoxIndex(ra_all, dec_all)
        _G_EXPOSURES = exposures
        _G_PSF = psf_field
        _G_INSTR = instr
        _G_INJECT_KW = inject_kw

        try:
            rows_by_exp: dict[str, list[dict[str, Any]]] = {e: [] for e in todo_exps}
            indices = list(range(len(exposures)))
            iterator = (
                (_worker_inject_ccd(i) for i in indices)
                if n_jobs == 1
                else _parallel(_worker_inject_ccd, indices, n_jobs)
            )
            for r in iterator:
                e = f"{r['EXPOSURE']:07d}"
                rows_by_exp[e].append(r)
                print(
                    f"drew {r['EXPOSURE']}-{r['CCD']}: {r['N_GAL']} galaxies, "
                    f"{r['N_STAR']} stars, rms {r['RMS']:.2f}",
                    flush=True,
                )
                if len(rows_by_exp[e]) == expected_ccds[e]:
                    _assemble_exposure(
                        run, e, rows_by_exp.pop(e), dynamic_weight=dynamic_wht
                    )
            print(f"exposures written: {todo_exps}", flush=True)
        finally:
            _G_RUN = _G_ARMS = _G_RA = _G_DEC = _G_BBOX_INDEX = None
            _G_EXPOSURES = _G_PSF = _G_INSTR = _G_INJECT_KW = None
            shutil.rmtree(run.shared / "work" / run.work_id, ignore_errors=True)

    if shard is not None:
        return run

    todo_tiles = [
        (run, t, b, min(4, n_jobs), subtract_back)
        for t in build_tiles
        for b in run.branches
        if not _done_tile_branch(run, t, b)
    ]
    if todo_tiles:
        coadd_workers = max(1, n_jobs // min(4, n_jobs))
        if coadd_workers == 1:
            for task in todo_tiles:
                _coadd_tile(task)
        else:
            for _ in _parallel(_coadd_tile, todo_tiles, coadd_workers):
                pass
        print(
            f"tiles written: {sorted({t for _, t, *_ in todo_tiles})}",
            flush=True,
        )

    finish(run)
    return run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("config", help="YAML run configuration (e.g. twin_config.yaml)")
    p.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    p.add_argument(
        "--tiles", nargs="+", help="build only these tiles and their exposures"
    )
    p.add_argument(
        "--branches",
        nargs="+",
        help="build only this subset of configured branches",
    )
    p.add_argument(
        "--shard",
        nargs=2,
        type=int,
        metavar=("I", "N"),
        help="draw only exposures I, I+N, ... and stop before coadding tiles",
    )
    args = p.parse_args(argv)

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    run_campaign(
        cfg,
        jobs=args.jobs,
        tiles=args.tiles,
        branches=args.branches,
        shard=tuple(args.shard) if args.shard else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
