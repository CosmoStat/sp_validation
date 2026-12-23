"""Adapter connecting nz_sim correlated catalogues to papers/tomographic/3x2pt/nz/.

Converts the dict bundle emitted by ``catalogues.generate_correlated_catalogues``
into the exact catalogue-agnostic schema of ``nz.run_joint_nz_calibration``
(developed in sibling thread ``unions/3x2pt/joint-3x2pt-nz-calibration``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import INJECTIONS, InjectionSpec, SimConfig


def to_joint_nz_inputs(
    cat_bundle: dict[str, Any],
    cfg: SimConfig,
    inj: InjectionSpec,
    *,
    pass_true_magnification: bool = False,
) -> dict[str, Any]:
    """Convert a simulated catalogue bundle into ``nz.run_joint_nz_calibration`` inputs.

    Returns a dict with keys ``sources``, ``calibrators``, ``lenses``, ``references``
    matching ``papers/tomographic/3x2pt/nz/schema.py``.
    """
    src = cat_bundle["sources"]
    lns = cat_bundle["lenses"]
    cal = cat_bundle["spec_cal_sources"]
    ref = cat_bundle["desi_ref"]
    ran = cat_bundle["desi_ran"]

    # Magnification slope c = 5*s - 2 = 2*(alpha - 1)
    src_s = inj.source_mag_slope if pass_true_magnification else 0.4
    lens_s = inj.lens_mag_slopes if pass_true_magnification else (0.4,) * len(cfg.lens_bias)
    ref_s = inj.ref_mag_slope if pass_true_magnification else 0.4

    sources_dict: dict[str, Any] = dict(
        ra=src["ra"],
        dec=src["dec"],
        w=src["w"],
        photoz=src["z_phot"],
        mag=src["mag"],
        mag_err=src["mag_err"],
        bin=(src["bin"].astype(np.int32) + 1),  # 1-based per nz/schema.py
        mag_c=np.full(cfg.n_source_bins, 5.0 * src_s - 2.0, dtype=np.float64),
    )

    calibrators_dict: dict[str, Any] = dict(
        z=cal["z_spec"],
        photoz=cal["z_phot"],
        mag=cal["mag"],
        w=cal["w"],
    )

    lenses_dict: dict[str, Any] = dict(
        ra=lns["ra"],
        dec=lns["dec"],
        w=lns["w"],
        z_phot=lns["z_phot"],
        bin=(lns["bin"].astype(np.int32) + 1),  # 1-based per nz/schema.py
        region=lns["region"],
        sigma_z=np.full(len(lns["ra"]), 0.030, dtype=np.float32) * (1.0 + lns["z_phot"]),
        mag_c=np.array([5.0 * s - 2.0 for s in lens_s], dtype=np.float64),
    )

    tracer_specs = [
        ("BGS", 0, np.round(np.arange(0.04, 0.4001, 0.02), 5)),
        ("LRG", 1, np.round(np.arange(0.40, 1.0001, 0.02), 5)),
        ("ELG", 2, np.round(np.arange(1.00, 1.6001, 0.05), 5)),
        ("QSO", 3, np.round(np.arange(1.60, 1.9001, 0.05), 5)),
    ]
    references: list[dict[str, Any]] = []
    for name, tid, z_edges in tracer_specs:
        md = ref["tracer_id"] == tid
        mr = ran["tracer_id"] == tid
        if int(np.sum(md)) < 100 or int(np.sum(mr)) < 200:
            continue
        references.append(
            dict(
                name=name,
                ra=ref["ra"][md],
                dec=ref["dec"][md],
                z=ref["z"][md],
                w=ref["w"][md],
                ran_ra=ran["ra"][mr],
                ran_dec=ran["dec"][mr],
                ran_z=ran["z"][mr],
                ran_w=ran["w"][mr],
                z_edges=z_edges,
                nominal_range=(float(z_edges[0]), float(z_edges[-1])),
                mag_c=float(5.0 * ref_s - 2.0),
            )
        )

    return dict(
        sources=sources_dict,
        calibrators=calibrators_dict,
        lenses=lenses_dict,
        references=references,
    )


def calibrate_sky(
    cfg: SimConfig, injection: str, seed: int, work_dir: str | Path, *, threads: int = 32
) -> Path:
    """Draw one sky and calibrate it with ``nz``, every source and lens in the pair counts.

    Writes ``work_dir/calibration/<injection>/seed_<seed>/``: the outputs of
    ``nz.run_joint_nz_calibration`` (n(z) tables, priors, joint realisations and the raw
    pair counts, from which the combination can be redone) and ``truth.npz`` with the
    true n(z) of the calibrated bins and the SOM ensemble. The magnification responses
    given to the model are the simulation's own.
    """
    import nz

    from .calibration import true_nz_from_catalogue
    from .catalogues import DEFAULT_SOURCE_ZPHOT_EDGES, generate_correlated_catalogues
    from .geometry import build_geometry
    from .lightcone import prepare_lightcone_cache

    inj = INJECTIONS[injection]
    work = Path(work_dir)
    out = work / "calibration" / injection / f"seed_{seed:03d}"
    cache = prepare_lightcone_cache(
        cfg, work / "fiducial" / "shells_gls.npz", processes=threads
    )
    cat = generate_correlated_catalogues(
        cfg, inj, build_geometry(cfg, inj), cache, seed=seed, nthreads=threads
    )
    config = nz.JointNzConfig(
        cosmology=cfg.cosmology,
        som=nz.SomConfig(
            bin_edges=DEFAULT_SOURCE_ZPHOT_EDGES, use_z2=False, workers=threads
        ),
        clustering=nz.ClusteringConfig(
            r_min=cfg.wz_rmin_mpch,
            r_max=cfg.wz_rmax_mpch,
            n_rad_bins=cfg.wz_n_rbins,
            annulus=(cfg.wz_rmin_mpch, cfg.wz_rmax_mpch),
            n_patches=cfg.wz_npatch,
            threads=threads,
        ),
    )
    res = nz.run_joint_nz_calibration(
        **to_joint_nz_inputs(cat, cfg, inj, pass_true_magnification=True),
        config=config,
        outdir=out,
    )
    grid, src = res.z_grid, cat["sources"]
    calibrated = dict(z_true=src["z_true"], w=src["w"], bin=res.som.tom_bin - 1)
    n_lens = len(cfg.lens_bias)
    np.savez_compressed(
        out / "truth.npz",
        z=grid,
        sources=true_nz_from_catalogue(calibrated, cfg.n_source_bins, grid),
        lenses=true_nz_from_catalogue(cat["lenses"], n_lens, grid),
        som=res.som.nz,
        som_realisations=res.som.realisations.astype(np.float32),
        photoz_lenses=res.lens_prior["photoz_nz"],
        source_counts=np.bincount(res.som.tom_bin)[1:],
    )
    return out


def recombine(sky_dir: str | Path, cfg: SimConfig, injection: str, combine=None):
    """Redo the combination of a sky written by :func:`calibrate_sky` from its pair counts.

    ``combine`` is an ``nz.CombineConfig``. Returns ``(combination, truth)`` with the
    ``nz.JointCombinationResult`` and the arrays of ``truth.npz``.
    """
    from types import SimpleNamespace

    import nz
    from nz.clustering import (
        RawTracerPairs,
        assemble_joint_measurement,
        make_cosmology,
    )

    sky, inj = Path(sky_dir), INJECTIONS[injection]
    with np.load(sky / "truth.npz") as f:
        truth = {k: f[k] for k in f.files}
    grid = truth["z"]
    counts = [RawTracerPairs.load(p) for p in sorted(sky.glob("raw_pairs_*.npz"))]
    counts.sort(key=lambda c: c.z_edges[0])
    measurement = assemble_joint_measurement(
        counts,
        grid,
        annulus=(cfg.wz_rmin_mpch, cfg.wz_rmax_mpch),
        cosmo=make_cosmology(cfg.cosmology),
    )
    draws = truth["som_realisations"].astype(float)
    mean_z = nz.combine.nz_moments(grid, draws)[0]
    n_source = truth["source_counts"][: cfg.n_source_bins].astype(float)
    som = SimpleNamespace(
        nz=truth["som"],
        realisations=draws,
        mean_z_cov=np.cov(mean_z, rowvar=False),
        weight_fractions=n_source / n_source.sum(),
    )
    config = combine or nz.CombineConfig()
    lens_prior = _lens_prior(grid, truth["photoz_lenses"], config)
    return (
        nz.combine.run_joint_combination(
            som,
            lens_prior,
            measurement,
            config,
            source_mag_c=np.full(cfg.n_source_bins, 5 * inj.source_mag_slope - 2),
            lens_mag_c=5 * np.array(inj.lens_mag_slopes) - 2,
        ),
        truth,
    )


def _lens_prior(grid, photoz_nz, config):
    """The shift-and-stretch ensemble of ``nz.combine.build_lens_photoz_prior``."""
    from nz.combine import shift_stretch_draws

    rng = np.random.default_rng(config.seed)
    draws = [
        shift_stretch_draws(
            grid,
            nz_k,
            shift_sigma=config.lens_shift_prior,
            ln_stretch_sigma=config.lens_ln_stretch_prior,
            n_draw=config.lens_prior_draws,
            rng=rng,
        )[0]
        for nz_k in photoz_nz
    ]
    return dict(photoz_nz=photoz_nz, realisations=np.stack(draws, axis=1))
