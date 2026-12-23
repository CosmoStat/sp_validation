"""End-to-end catalogue-agnostic pipeline for joint 3x2pt SOM + clustering-z n(z) calibration.

Shared entry point for both real UNIONS + LSx v0.92 + DESI DR1 calibration and
simulated correlated lightcone validation (``papers/tomographic/3x2pt/nz_sim/``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .clustering import (
    JointClusteringMeasurement,
    RawTracerPairs,
    assemble_joint_measurement,
    build_patch_centers,
    correlate_tracer,
    make_cosmology,
)
from .combine import (
    JointCombinationResult,
    build_lens_photoz_prior,
    export_cloe_inputs,
    run_joint_combination,
)
from .schema import (
    ClusteringConfig,
    JointNzConfig,
    LensCatalog,
    ReferenceTracer,
    SourceCatalog,
    SpecCalibratorCatalog,
)
from .som import SomResult, run_source_som


@dataclass
class JointNzResult:
    """Complete output of :func:`run_joint_nz_calibration`."""

    config: JointNzConfig
    som: SomResult | None
    lens_prior: dict[str, Any] | None
    raw_tracers: list[RawTracerPairs]
    clustering: JointClusteringMeasurement
    combination: JointCombinationResult
    patch_centers: np.ndarray
    exported_paths: dict[str, Path] = field(default_factory=dict)

    @property
    def z_grid(self) -> np.ndarray:
        return self.combination.z_grid

    def summary_dict(self) -> dict[str, Any]:
        return dict(
            annulus=list(self.clustering.annulus),
            scale_unit=self.clustering.scale_unit,
            n_patches=self.clustering.n_patch,
            tracers=[rt.tracer for rt in self.raw_tracers],
            overlaps=self.clustering.overlaps,
            som_diagnostics=None if self.som is None else self.som.diagnostics,
            priors=self.combination.priors,
        )


def _unknown_samples_dict(
    sources: SourceCatalog | None,
    source_bins: np.ndarray | None,
    lenses: LensCatalog | None,
) -> dict[str, dict[str, Any]]:
    """Build ordered ``{g0.., l0..}`` unknown-sample dictionary for clustering-z."""
    unknowns: dict[str, dict[str, Any]] = {}
    if lenses is not None:
        n_lens = int(lenses.bin.max())
        lens_rand = lenses.randoms
        for k in range(1, n_lens + 1):
            sel = lenses.bin == k
            entry: dict[str, Any] = dict(
                ra=lenses.ra[sel],
                dec=lenses.dec[sel],
                w=lenses.w[sel],
            )
            if lens_rand is not None:
                entry["randoms"] = lens_rand
                entry["randoms_group"] = "lens_shared"
            unknowns[f"g{k - 1}"] = entry

    if sources is not None:
        sbin = source_bins if source_bins is not None else sources.bin
        if sbin is None:
            raise ValueError(
                "Source bin assignments required when running clustering-z without SOM"
            )
        n_src = int(sbin.max())
        src_rand = sources.randoms
        for k in range(1, n_src + 1):
            sel = sbin == k
            entry = dict(
                ra=sources.ra[sel],
                dec=sources.dec[sel],
                w=sources.w[sel],
            )
            if src_rand is not None:
                entry["randoms"] = src_rand
                entry["randoms_group"] = "source_shared"
            unknowns[f"l{k - 1}"] = entry

    if not unknowns:
        raise ValueError("At least one of sources or lenses must be supplied")
    return unknowns


def run_joint_clustering(
    sources: SourceCatalog | dict[str, Any] | str | None,
    lenses: LensCatalog | dict[str, Any] | str | None,
    references: list[ReferenceTracer | dict[str, Any] | str],
    config: ClusteringConfig | None = None,
    *,
    source_bins: np.ndarray | None = None,
    z_grid: np.ndarray | None = None,
    cosmo: Any = None,
    patch_centers: np.ndarray | None = None,
    overlaps: list[tuple[str, str, float, float]] | None = None,
) -> tuple[list[RawTracerPairs], JointClusteringMeasurement, np.ndarray]:
    """Run multi-scale joint clustering-z for sources and lenses on shared spatial patches."""
    cfg = config or ClusteringConfig()
    cosmo = make_cosmology(cosmo)
    src = None if sources is None else SourceCatalog.from_input(sources)
    lns = None if lenses is None else LensCatalog.from_input(lenses)
    refs = [ReferenceTracer.from_input(r) for r in references]
    if z_grid is None:
        z_grid = np.round(np.arange(0.005, 3.9951, 0.01), 6)

    unknowns = _unknown_samples_dict(src, source_bins, lns)

    # Shared spatial patches across ALL tracers, lens bins, and source bins
    if patch_centers is None:
        all_ran_ra = np.concatenate([r.ran_ra for r in refs])
        all_ran_dec = np.concatenate([r.ran_dec for r in refs])
        patch_centers = build_patch_centers(
            all_ran_ra, all_ran_dec, cfg.n_patches, seed=cfg.patch_seed
        )

    raw_tracers = [
        correlate_tracer(ref, unknowns, patch_centers, cfg, cosmo=cosmo) for ref in refs
    ]
    measurement = assemble_joint_measurement(
        raw_tracers,
        z_grid,
        annulus=cfg.annulus,
        r_power=cfg.r_power,
        cosmo=cosmo,
        nonlinear=cfg.nonlinear,
        overlaps=overlaps,
    )
    return raw_tracers, measurement, patch_centers


def run_joint_nz_calibration(
    sources: SourceCatalog | dict[str, Any] | str | None,
    calibrators: SpecCalibratorCatalog | dict[str, Any] | str | None,
    lenses: LensCatalog | dict[str, Any] | str | None,
    references: list[ReferenceTracer | dict[str, Any] | str],
    config: JointNzConfig | None = None,
    *,
    alternative_calibrators: SpecCalibratorCatalog | dict[str, Any] | str | None = None,
    overlaps: list[tuple[str, str, float, float]] | None = None,
    patch_centers: np.ndarray | None = None,
    outdir: str | Path | None = None,
) -> JointNzResult:
    """Run the full joint 3x2pt SOM + clustering-redshift calibration pipeline.

    Works identically on real survey catalogues and simulated correlated
    lightcones. Pass ``sources=None`` for lens-only calibration or
    ``lenses=None`` for source-only calibration; pass both for the full joint
    3x2pt calibration with cross-bin covariance across all lens and source bins.
    """
    cfg = config or JointNzConfig()
    cosmo = make_cosmology(cfg.cosmology)
    z_grid = cfg.z_grid

    src = None if sources is None else SourceCatalog.from_input(sources)
    lns = None if lenses is None else LensCatalog.from_input(lenses)

    # 1. Source SOM photo-z n(z) + realisations
    som_res = None
    src_bins = None
    if src is not None:
        if calibrators is not None:
            som_res = run_source_som(
                src,
                calibrators,
                cfg.som,
                z_grid=z_grid,
                som_z_grid=cfg.som_z_grid,
                alternative_calibrators=alternative_calibrators,
                cosmo=cosmo,
            )
            src_bins = som_res.tom_bin
        else:
            src_bins = src.bin

    # 2. Lens photo-z prior stacking + ensemble
    lens_prior = None
    if lns is not None:
        lens_prior = build_lens_photoz_prior(
            lns,
            z_grid,
            shift_sigma=cfg.combine.lens_shift_prior,
            ln_stretch_sigma=cfg.combine.lens_ln_stretch_prior,
            n_draw=cfg.combine.lens_prior_draws,
            seed=cfg.combine.seed,
        )

    # 3. Joint clustering-z on shared spatial patches
    raw_tracers, wz_meas, patch_centers = run_joint_clustering(
        src,
        lns,
        references,
        cfg.clustering,
        source_bins=src_bins,
        z_grid=z_grid,
        cosmo=cosmo,
        patch_centers=patch_centers,
        overlaps=overlaps,
    )

    # 4. Joint SOM + clustering-z combination & correlated realisations
    comb = run_joint_combination(
        som_res,
        lens_prior,
        wz_meas,
        cfg.combine,
        source_mag_c=None if src is None else src.mag_c,
        lens_mag_c=None if lns is None else lns.mag_c,
        lens_bias_prior=None if lns is None else lns.bias_prior,
        lens_bin_edges=None if lns is None else lns.bin_edges,
        use_magnification=cfg.clustering.use_magnification,
    )

    exported: dict[str, Path] = {}
    res = JointNzResult(
        config=cfg,
        som=som_res,
        lens_prior=lens_prior,
        raw_tracers=raw_tracers,
        clustering=wz_meas,
        combination=comb,
        patch_centers=patch_centers,
        exported_paths=exported,
    )

    if outdir is not None:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        exported.update(export_cloe_inputs(comb, out))
        p_sum = out / "summary.json"
        p_sum.write_text(json.dumps(res.summary_dict(), indent=2) + "\n")
        exported["summary"] = p_sum
        for rt in raw_tracers:
            rt.save(out / f"raw_pairs_{rt.tracer}.npz")
        np.savez_compressed(out / "patch_centers.npz", centers=patch_centers)
    return res
