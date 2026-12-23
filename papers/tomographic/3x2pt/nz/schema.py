"""Catalogue-agnostic input/output schemas and configuration for joint 3x2pt n(z) calibration.

All catalogue inputs accept either a dataclass instance, a plain Python ``dict``,
or a path to an ``.npz`` archive so both real UNIONS + LSx + DESI DR1 products
and simulated correlated lightcones pass through the exact same API unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _load_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, (str, Path)):
        with np.load(obj, allow_pickle=True) as f:
            return {k: f[k] for k in f.files}
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Expected dataclass, dict, or .npz path; got {type(obj).__name__}")


def _first_present(
    d: dict[str, Any], keys: tuple[str, ...], default: Any = None
) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _extract_mags(d: dict[str, Any], prefix: str = "mag") -> np.ndarray:
    """Return (N, 5) or (N, 6) magnitude array from ``mag`` or per-band keys."""
    if prefix in d and d[prefix] is not None:
        arr = np.asarray(d[prefix], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (5, 6):
            raise ValueError(
                f"{prefix} must have shape (N, 5) or (N, 6); got {arr.shape}"
            )
        return arr
    bands = ("u", "g", "r", "i", "z")
    cols = []
    for b in bands:
        k = f"{prefix}_{b}"
        if k not in d or d[k] is None:
            raise KeyError(f"Missing magnitude column '{prefix}' or '{k}'")
        cols.append(np.asarray(d[k], dtype=np.float64))
    z2_key = f"{prefix}_z2"
    if z2_key in d and d[z2_key] is not None:
        cols.append(np.asarray(d[z2_key], dtype=np.float64))
    return np.column_stack(cols)


def _extract_optional_mags(d: dict[str, Any], prefix: str = "err") -> np.ndarray | None:
    if f"mag_{prefix}" in d and d[f"mag_{prefix}"] is not None:
        return np.asarray(d[f"mag_{prefix}"], dtype=np.float64)
    if all(
        f"{prefix}_{b}" in d and d[f"{prefix}_{b}"] is not None
        for b in ("u", "g", "r", "i", "z")
    ):
        cols = [
            np.asarray(d[f"{prefix}_{b}"], dtype=np.float64)
            for b in ("u", "g", "r", "i", "z")
        ]
        if f"{prefix}_z2" in d and d[f"{prefix}_z2"] is not None:
            cols.append(np.asarray(d[f"{prefix}_z2"], dtype=np.float64))
        return np.column_stack(cols)
    return None


def alpha_to_c(alpha: np.ndarray | float) -> np.ndarray | float:
    """Convert DES magnification slope alpha (= 2.5 s) to count response c = 2(alpha - 1)."""
    if np.ndim(alpha) == 0:
        return float(2.0 * (float(alpha) - 1.0))
    return 2.0 * (np.asarray(alpha, dtype=np.float64) - 1.0)


def c_to_alpha(c: np.ndarray | float) -> np.ndarray | float:
    """Convert count magnification response c = d ln n / d kappa to alpha = 1 + c/2."""
    if np.ndim(c) == 0:
        return float(1.0 + 0.5 * float(c))
    return 1.0 + 0.5 * np.asarray(c, dtype=np.float64)


@dataclass
class SourceCatalog:
    """Photometric weak-lensing source catalogue for SOM + clustering-z calibration."""

    ra: np.ndarray
    dec: np.ndarray
    w: np.ndarray
    photoz: np.ndarray
    mag: np.ndarray | None = None
    mag_err: np.ndarray | None = None
    bin: np.ndarray | None = None
    object_id: np.ndarray | None = None
    mag_c: np.ndarray | None = None
    split_labels: dict[str, np.ndarray] = field(default_factory=dict)
    randoms: dict[str, np.ndarray] | None = None

    @classmethod
    def from_input(
        cls, obj: SourceCatalog | dict[str, Any] | str | Path
    ) -> SourceCatalog:
        if isinstance(obj, cls):
            return obj
        d = _load_mapping(obj)
        ra = np.asarray(_first_present(d, ("ra", "RA")), dtype=np.float64)
        dec = np.asarray(_first_present(d, ("dec", "Dec", "DEC")), dtype=np.float64)
        w_raw = _first_present(d, ("w", "weight", "w_des"))
        w = (
            np.ones(len(ra), dtype=np.float64)
            if w_raw is None
            else np.asarray(w_raw, dtype=np.float64)
        )
        pz_raw = _first_present(d, ("photoz", "z_phot", "Z_B", "zb"))
        photoz = (
            np.full(len(ra), np.nan, dtype=np.float64)
            if pz_raw is None
            else np.asarray(pz_raw, dtype=np.float64)
        )
        mag = None
        if "mag" in d or "mag_u" in d:
            mag = _extract_mags(d, "mag")
        mag_err = _extract_optional_mags(d, "err")
        bin_raw = _first_present(d, ("bin", "tom_bin", "TOM_BIN_ID"))
        tom_bin = None if bin_raw is None else np.asarray(bin_raw, dtype=np.int32)
        oid_raw = _first_present(d, ("object_id", "OBJECT_ID"))
        oid = None if oid_raw is None else np.asarray(oid_raw)
        mag_c = _first_present(d, ("mag_c",))
        if mag_c is not None:
            mag_c = np.asarray(mag_c, dtype=np.float64)
        elif _first_present(d, ("mag_alpha",)) is not None:
            mag_c = np.asarray(alpha_to_c(d["mag_alpha"]), dtype=np.float64)
        split_labels = dict(d.get("split_labels") or {})
        randoms = d.get("randoms")
        return cls(
            ra=ra,
            dec=dec,
            w=w,
            photoz=photoz,
            mag=mag,
            mag_err=mag_err,
            bin=tom_bin,
            object_id=oid,
            mag_c=mag_c,
            split_labels=split_labels,
            randoms=randoms,
        )


@dataclass
class SpecCalibratorCatalog:
    """Spectroscopic calibration sample matched to source-band photometry."""

    mag: np.ndarray
    z: np.ndarray
    photoz: np.ndarray
    w: np.ndarray | None = None
    survey: np.ndarray | None = None
    ra: np.ndarray | None = None
    dec: np.ndarray | None = None

    @classmethod
    def from_input(
        cls, obj: SpecCalibratorCatalog | dict[str, Any] | str | Path
    ) -> SpecCalibratorCatalog:
        if isinstance(obj, cls):
            return obj
        d = _load_mapping(obj)
        mag = _extract_mags(d, "mag")
        z = np.asarray(
            _first_present(d, ("z", "z_spec", "z_true", "Z_SPEC")), dtype=np.float64
        )
        photoz = np.asarray(
            _first_present(d, ("photoz", "z_phot", "Z_B", "zb")), dtype=np.float64
        )
        w_raw = _first_present(d, ("w", "weight"))
        w = None if w_raw is None else np.asarray(w_raw, dtype=np.float64)
        survey_raw = _first_present(d, ("survey", "SURVEY"))
        survey = None if survey_raw is None else np.asarray(survey_raw, dtype=str)
        ra_raw = _first_present(d, ("ra", "RA"))
        dec_raw = _first_present(d, ("dec", "Dec", "DEC"))
        return cls(
            mag=mag,
            z=z,
            photoz=photoz,
            w=w,
            survey=survey,
            ra=None if ra_raw is None else np.asarray(ra_raw, dtype=np.float64),
            dec=None if dec_raw is None else np.asarray(dec_raw, dtype=np.float64),
        )


@dataclass
class LensCatalog:
    """Photometric lens galaxy catalogue (e.g. LSx v0.92 or simulated lenses)."""

    ra: np.ndarray
    dec: np.ndarray
    w: np.ndarray
    z_phot: np.ndarray
    bin: np.ndarray
    bin_edges: np.ndarray | None = None
    z16: np.ndarray | None = None
    z84: np.ndarray | None = None
    sigma_z: np.ndarray | None = None
    region: np.ndarray | None = None
    mag_c: np.ndarray | None = None
    bias_prior: np.ndarray | None = None
    randoms: dict[str, np.ndarray] | None = None
    split_labels: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_input(cls, obj: LensCatalog | dict[str, Any] | str | Path) -> LensCatalog:
        if isinstance(obj, cls):
            return obj
        d = _load_mapping(obj)
        ra = np.asarray(_first_present(d, ("ra", "RA")), dtype=np.float64)
        dec = np.asarray(_first_present(d, ("dec", "Dec", "DEC")), dtype=np.float64)
        w_raw = _first_present(d, ("w", "weight"))
        w = (
            np.ones(len(ra), dtype=np.float64)
            if w_raw is None
            else np.asarray(w_raw, dtype=np.float64)
        )
        z_phot = np.asarray(
            _first_present(d, ("z_phot", "photoz", "z_est", "Z_B")), dtype=np.float64
        )
        edges_raw = _first_present(d, ("bin_edges", "edges"))
        bin_edges = (
            None if edges_raw is None else np.asarray(edges_raw, dtype=np.float64)
        )
        bin_raw = _first_present(d, ("bin", "lens_bin"))
        if bin_raw is not None:
            lbin = np.asarray(bin_raw, dtype=np.int32)
        elif "shell" in d and d["shell"] is not None:
            # LSx convention: 10 native shells paired into 5 lens bins L1..L5
            shell = np.asarray(d["shell"], dtype=np.int32)
            lbin = np.where((shell >= 0) & (shell < 10), shell // 2 + 1, 0).astype(
                np.int32
            )
            if bin_edges is None:
                bin_edges = np.array(
                    [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], dtype=np.float64
                )
        elif bin_edges is not None:
            lbin = np.zeros(len(z_phot), dtype=np.int32)
            valid = (
                np.isfinite(z_phot)
                & (z_phot >= bin_edges[0])
                & (z_phot < bin_edges[-1])
            )
            lbin[valid] = np.searchsorted(bin_edges, z_phot[valid], side="right")
        else:
            raise KeyError("LensCatalog requires 'bin', 'shell', or 'bin_edges'")

        z16 = _first_present(d, ("z16",))
        z84 = _first_present(d, ("z84",))
        sigma_z = _first_present(d, ("sigma_z",))
        if sigma_z is None and z16 is not None and z84 is not None:
            z16 = np.asarray(z16, dtype=np.float64)
            z84 = np.asarray(z84, dtype=np.float64)
            sigma_z = 0.5 * (z84 - z16)
        elif sigma_z is not None:
            sigma_z = np.asarray(sigma_z, dtype=np.float64)
            z16 = None if z16 is None else np.asarray(z16, dtype=np.float64)
            z84 = None if z84 is None else np.asarray(z84, dtype=np.float64)
        elif "sigma_z_norm" in d and d["sigma_z_norm"] is not None:
            sigma_z = np.asarray(d["sigma_z_norm"], dtype=np.float64) * (
                1.0 + np.maximum(z_phot, 0.0)
            )

        region = _first_present(d, ("region",))
        region = None if region is None else np.asarray(region, dtype=np.int32)
        mag_c = _first_present(d, ("mag_c",))
        if mag_c is not None:
            mag_c = np.asarray(mag_c, dtype=np.float64)
        elif _first_present(d, ("mag_alpha",)) is not None:
            mag_c = np.asarray(alpha_to_c(d["mag_alpha"]), dtype=np.float64)
        bias_prior = _first_present(d, ("bias_prior", "bias"))
        bias_prior = (
            None if bias_prior is None else np.asarray(bias_prior, dtype=np.float64)
        )
        randoms = d.get("randoms")
        split_labels = dict(d.get("split_labels") or {})
        return cls(
            ra=ra,
            dec=dec,
            w=w,
            z_phot=z_phot,
            bin=lbin,
            bin_edges=bin_edges,
            z16=z16,
            z84=z84,
            sigma_z=sigma_z,
            region=region,
            mag_c=mag_c,
            bias_prior=bias_prior,
            randoms=randoms,
            split_labels=split_labels,
        )


@dataclass
class ReferenceTracer:
    """Spectroscopic reference tracer (e.g. DESI DR1 BGS/LRG/ELG/QSO) + randoms."""

    name: str
    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    w: np.ndarray
    ran_ra: np.ndarray
    ran_dec: np.ndarray
    ran_z: np.ndarray | None
    ran_w: np.ndarray
    z_edges: np.ndarray
    nominal_range: tuple[float, float] | None = None
    mag_c: float | np.ndarray = 0.0

    @classmethod
    def from_input(
        cls, obj: ReferenceTracer | dict[str, Any] | str | Path
    ) -> ReferenceTracer:
        if isinstance(obj, cls):
            return obj
        d = _load_mapping(obj)
        name = str(d.get("name", "ref"))
        ra = np.asarray(_first_present(d, ("ra", "RA")), dtype=np.float64)
        dec = np.asarray(_first_present(d, ("dec", "Dec", "DEC")), dtype=np.float64)
        z = np.asarray(_first_present(d, ("z", "Z")), dtype=np.float64)
        w_raw = _first_present(d, ("w", "weight", "WEIGHT"))
        w = (
            np.ones(len(ra), dtype=np.float64)
            if w_raw is None
            else np.asarray(w_raw, dtype=np.float64)
        )
        ran_ra = np.asarray(_first_present(d, ("ran_ra", "ra_rand")), dtype=np.float64)
        ran_dec = np.asarray(
            _first_present(d, ("ran_dec", "dec_rand")), dtype=np.float64
        )
        ran_z_raw = _first_present(d, ("ran_z", "z_rand"))
        ran_z = None if ran_z_raw is None else np.asarray(ran_z_raw, dtype=np.float64)
        ran_w_raw = _first_present(d, ("ran_w", "w_rand"))
        ran_w = (
            np.ones(len(ran_ra), dtype=np.float64)
            if ran_w_raw is None
            else np.asarray(ran_w_raw, dtype=np.float64)
        )
        z_edges = np.asarray(d["z_edges"], dtype=np.float64)
        nom = d.get("nominal_range")
        nominal_range = None if nom is None else (float(nom[0]), float(nom[1]))
        mag_c = d.get("mag_c")
        if mag_c is None and d.get("mag_alpha") is not None:
            mag_c = alpha_to_c(d["mag_alpha"])
        if mag_c is None:
            mag_c = 0.0
        return cls(
            name=name,
            ra=ra,
            dec=dec,
            z=z,
            w=w,
            ran_ra=ran_ra,
            ran_dec=ran_dec,
            ran_z=ran_z,
            ran_w=ran_w,
            z_edges=z_edges,
            nominal_range=nominal_range,
            mag_c=mag_c,
        )


@dataclass
class SomConfig:
    """Configuration for 3x2pt source tomographic binning and SOM n(z) calibration."""

    n_bins: int = 4
    bpz_range: tuple[float, float] = (0.10, 1.20)
    bin_edges: tuple[float, ...] | None = None
    som_side: int = 101
    som_epochs: int = 60
    som_seed: int = 42
    n_groups: int = 2000
    z2_offset: float = -0.1104888916015625
    use_z2: bool = True
    gold_floor: float = 0.4
    gold_nmad_factor: float = 5.0
    n_draws: int = 2000
    ensemble_seed: int = 1
    bootstrap: bool = True
    density_field: tuple[float, float] | None = (2.0, 0.25)
    density_bias: float = 1.3
    colour_sigma: tuple[float, float, float, float] | None = (
        0.0215,
        0.0194,
        0.0119,
        0.0208,
    )
    colour_corr: tuple[tuple[float, ...], ...] | None = (
        (1.0, -0.59, 0.13, -0.13),
        (-0.59, 1.0, -0.05, 0.16),
        (0.13, -0.05, 1.0, -0.49),
        (-0.13, 0.16, -0.49, 1.0),
    )
    grey_sigma: float = 0.01
    z2_offset_sigma: float = 0.02
    specz_failure: float = 0.01
    nmad_factor_range: tuple[float, float] | None = (4.0, 6.0)
    specz_selection_scale: float = 0.5
    workers: int = 1


@dataclass
class ClusteringConfig:
    """Configuration for joint clustering-redshift measurement and forward model."""

    # Multi-scale comoving separation grid (Mpc/h) with exact edges at 0.45, 1.5, 5.0, 16.67
    r_min: float = 0.45
    r_max: float = 50.0 / 3.0
    n_rad_bins: int = 18
    scale_unit: str = "Mpc/h"
    annulus: tuple[float, float] = (1.5, 5.0)
    r_power: float = -1.0
    bin_slop: float = 0.01
    n_patches: int = 100
    patch_seed: int = 1
    estimator: str = "auto"  # "auto" -> LS when unknown randoms exist, else DP
    use_magnification: bool = True
    nonlinear: bool = True
    threads: int = 1


@dataclass(frozen=True)
class OutlierPrior:
    """Prior on the outlier fractions of a bin."""

    #: redshifts at which the triangles peak; each reaches zero at its neighbours
    nodes: tuple[float, ...] = (0.1, 0.3, 0.55, 0.85, 1.2, 1.6)
    #: outermost zeros of the first and last triangle
    support: tuple[float, float] = (0.0, 2.05)
    #: a node belongs to the core if it lies between these quantiles of the bin's n(z)
    core: tuple[float, float] = (0.05, 0.95)
    #: prior probability that a population is absent
    absent: float = 0.5
    #: the fraction of a population that is present has an equal mixture of exponential
    #: priors with these means. Spread over decades, it makes small fractions common and
    #: leaves large ones to be claimed by the data
    mean_fractions: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1)
    #: scatter of ln(bias of the outliers / the bin's b(z))
    bias_scatter: float = 0.3


@dataclass
class CombineConfig:
    """Configuration for joint SOM + clustering-z combination and realisations."""

    # "shared": one b(z) for all source bins, with scatter per bin (shared_bias_priors);
    # "per_bin": each bin's slope is free under source_alpha_prior
    source_bias: str = "shared"
    source_bias_amplitude_scatter: float = 0.15
    source_bias_slope_scatter: float = 1.0
    source_alpha_prior: tuple[float, float] = (1.0, 1.0)
    # galaxy bias of the calibrating field's structure and the field in degrees
    # (field_structure.py); 0 leaves that structure to the SOM realisations alone
    source_structure_bias: float = 1.3
    source_structure_field: tuple[float, float] = (2.0, 0.25)
    # tracers whose slices the source fits leave out
    source_tracers_excluded: tuple[str, ...] = ()
    lens_alpha_prior: tuple[float, float] = (0.0, 1.0)
    alpha_grid: tuple[float, float, float] = (-3.0, 5.0, 0.2)
    source_mag_c_sigma: float = 0.5
    lens_mag_c_sigma: float = 0.3
    ref_mag_c_sigma: float = 0.5
    lens_shift_prior: float = 0.05
    lens_ln_stretch_prior: float = 0.25
    lens_prior_draws: int = 4000
    source_core_windows: list[tuple[float, float]] | None = None
    lens_window_pad: float = 0.12
    # populations of photo-z outliers outside each bin's core; None fits the core alone
    outliers: OutlierPrior | None = None
    n_joint_draws: int = 2000
    seed: int = 42


@dataclass
class JointNzConfig:
    """Top-level configuration for joint 3x2pt source + lens n(z) calibration."""

    z_grid_spec: tuple[float, float, float] = (0.005, 3.995, 0.01)
    som_z_grid_spec: tuple[float, float, float] = (0.0, 4.0, 0.02)
    cosmology: dict[str, float] | Any | None = None
    som: SomConfig = field(default_factory=SomConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    combine: CombineConfig = field(default_factory=CombineConfig)

    @property
    def z_grid(self) -> np.ndarray:
        lo, hi, step = self.z_grid_spec
        return np.round(np.arange(lo, hi + 0.5 * step, step), 6)

    @property
    def som_z_grid(self) -> np.ndarray:
        lo, hi, step = self.som_z_grid_spec
        return np.round(np.arange(lo, hi + 0.5 * step, step), 6)
