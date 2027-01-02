"""Configuration container for ``spv-check`` (stdlib-only at import time)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import PRESETS, resolve_tests


@dataclass
class ValidationConfig:
    """All inputs and runtime options for one ``spv-check`` validation run."""

    catalog: str
    out_dir: Path
    label: str | None = None
    preset: str = "default"
    include_bmodes: bool = False
    only: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()
    reference: str | None = None

    # Auxiliary inputs
    stars: str | None = None
    randoms: str | None = None
    mask: str | None = None
    maps: dict[str, str] = field(default_factory=dict)
    nz_path: str | None = None
    cat_config: str | None = None
    selection_config: str | None = None
    star_light: str | None = None
    tiles_file: str | None = None
    cache_dir: Path | None = None
    column_map: dict[str, str] = field(default_factory=dict)

    # Filters & blinding (strictly blinded by default)
    r_limit: float | None = None
    filter_expr: str | None = None
    region: tuple[float, float, float, float] | None = None
    max_rows: int | None = None
    tomography: bool | None = None
    unblinded_published: bool = False
    is_mock: bool = False
    blind: str | None = None
    save_sacc: Path | None = None

    # Estimator & runtime knobs
    threads: int = 4
    npatch: int = 100
    bmodes_cov: str = "auto"
    psf_cov: str = "auto"
    theta_min: float = 1.0
    theta_max: float = 250.0
    nbins: int = 20
    theta_min_int: float = 0.08
    theta_max_int: float = 300.0
    nbins_int: int = 360
    scale_cut: tuple[float, float] = (12.0, 83.0)
    nmodes: int = 6
    cosebis_nmodes_all: tuple[int, ...] = (6, 20)
    lmax: int = 2048
    nrot: int = 20
    cl_mode: str = "catalog"
    nside: int = 1024
    close_pair_arcsec: float = 5.0
    skip_existing: bool = False
    no_figure: bool = False
    no_mcal_2pt: bool = False

    def enabled_tests(self) -> tuple[str, ...]:
        return resolve_tests(
            self.preset,
            self.only or None,
            self.skip or None,
            include_bmodes=self.include_bmodes,
        )

    def resolved_label(self) -> str:
        if self.label:
            return self.label
        p = Path(self.catalog)
        if p.name in ("calibrated", "dataset") and p.parent.name:
            return p.parent.name
        return p.stem if p.suffix else p.name


def load_yaml_overrides(path: str | Path) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config file {path} must hold a YAML mapping")
    return raw


def describe_tests_and_presets() -> str:
    desc = {
        "catalog_summary": "1pt counts, area, n_eff, sigma_e, R/c, tile/14' outliers, slices, within-tile B_g1",
        "psf_object": "Object-wise PSF leakage alpha (1pt + 2D spin-2 fit, size splits, r/g/z, per-bin)",
        "preferred_axis": "Chip-axis null test D=<e1e1>-<e2e2>, X=2<e1e2> via sp_validation.preferred_axis",
        "systematic_splits": "Property-split mean-shear shifts (+ float64 FFT m_cal(theta) on shard runs)",
        "psf_scale": "Star residuals, sky-matched rho_0..5, tau_0/2/5, alpha/beta/eta, xi_sys/xi_+ (--stars)",
        "bmodes_config": "Single-pass fine-grid xi -> pure-EB + COSEBIs B_n (strictly blinded by default)",
        "bmodes_harmonic": "Decoupled pseudo-Cl BB & EB with close-pair subtraction & rotations (blinded)",
        "tangential_nulls": "Tangential & cross shear around tile centers and stars with shared patches",
        "nulls_3x2pt": "Survey-property HEALPix map null checks via null_tests_3x2pt (--maps)",
    }
    return "\n".join(
        [
            "Available tests:",
            *(f"  {k:<18s}  {v}" for k, v in desc.items()),
            "\nAvailable presets:",
            *(f"  {k:<10s}  {', '.join(v)}" for k, v in PRESETS.items()),
        ]
    )
