"""3x2pt source tomographic binning, SOM direct calibration, and diagnostics.

Wraps :mod:`sp_validation.nz.calibration` and :mod:`sp_validation.nz.ensemble`
through a clean, catalogue-agnostic interface that operates identically on
real UNIONS source catalogues and simulated correlated lightcones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sp_validation.nz import calibration as sp_cal
from sp_validation.nz import ensemble as sp_ens

from .schema import SomConfig, SourceCatalog, SpecCalibratorCatalog


@dataclass
class SomResult:
    """Output of 3x2pt source tomographic binning and SOM n(z) calibration."""

    z_grid: np.ndarray  # (n_z,)
    edges: np.ndarray  # (n_bin + 1,)
    tom_bin: np.ndarray  # (n_src,) 1-based gold bin ID, 0 = excluded
    prelim_bin: np.ndarray  # (n_src,) 0-based pre-gold bin ID, -1 = excluded
    z_channel: np.ndarray  # (n_src,) 0 missing, 1 canonical z, 2 z2
    nz: np.ndarray  # (n_bin, n_z), unit integral per bin
    weight_sums: np.ndarray  # (n_bin,) retained shear weight per bin
    weight_fractions: np.ndarray  # (n_bin,) share of retained weight
    gold_fractions: np.ndarray  # (n_bin,) retained / pre-gold weight per bin
    mean_z: np.ndarray  # (n_bin,)
    realisations: np.ndarray  # (n_draw, n_bin, n_z)
    raw_mean: np.ndarray  # (n_bin, n_z) before recentring
    mean_z_cov: np.ndarray  # (n_bin, n_bin) SOM ensemble covariance of <z>
    mean_z_std: np.ndarray  # (n_bin,)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    model: dict[str, np.ndarray] = field(default_factory=dict)
    selection_shift: np.ndarray | None = None


def _regrid_nz(z_in: np.ndarray, nz_in: np.ndarray, z_out: np.ndarray) -> np.ndarray:
    """Interpolate unit-normalised n(z) arrays onto ``z_out`` preserving unit integral."""
    arr = np.asarray(nz_in, dtype=np.float64)
    if np.array_equal(z_in, z_out):
        return arr.copy()
    flat = arr.reshape(-1, arr.shape[-1])
    out = np.empty((len(flat), len(z_out)), dtype=np.float64)
    for i, row in enumerate(flat):
        interp = np.maximum(np.interp(z_out, z_in, row, left=0.0, right=0.0), 0.0)
        area = float(np.trapezoid(interp, z_out))
        out[i] = interp / area if area > 0 else interp
    return out.reshape(*arr.shape[:-1], len(z_out))


def _prepare_calibrator_mags(
    mag: np.ndarray, offset: float, use_z2: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return 5-band ugriz magnitudes and boolean mask of fully detected rows."""
    m5, _ = sp_cal.z_magnitudes(mag, offset, use_z2=use_z2)
    valid = sp_cal.detected(m5).all(axis=1)
    return m5, valid


def _mag_error_sensitivity(
    src_mag: np.ndarray,
    src_mag_err: np.ndarray | None,
    src_photoz: np.ndarray,
    src_weight: np.ndarray,
    prelim: np.ndarray,
    model: dict[str, np.ndarray],
    gold: np.ndarray,
    cal_z: np.ndarray,
    cal_photoz: np.ndarray,
    cal_group: np.ndarray,
    z_grid: np.ndarray,
    *,
    offset: float,
    use_z2: bool,
    n_mc: int = 8,
    seed: int = 123,
    max_subsample: int = 200_000,
) -> dict[str, Any] | None:
    """Measure <z> sensitivity to photometric noise if ``mag_err`` is available."""
    if src_mag_err is None:
        return None
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(prelim >= 0)
    if len(eligible) == 0:
        return None
    if len(eligible) > max_subsample:
        idx = rng.choice(eligible, size=max_subsample, replace=False)
    else:
        idx = eligible
    m_base, _ = sp_cal.z_magnitudes(src_mag[idx], offset, use_z2=use_z2)
    e_base = src_mag_err[idx, :5].copy()
    e_base = np.where(np.isfinite(e_base) & (e_base > 0) & (e_base < 5.0), e_base, 0.0)
    tree = cKDTree(model["code"])
    n_groups = int(model["group_map"].max()) + 1
    edges = model["edges"]
    n_bin = len(edges) - 1
    base_means = np.zeros(n_bin)
    mc_means = np.zeros((n_mc, n_bin))

    def _means_for_mag(m5):
        valid = sp_cal.detected(m5).all(axis=1)
        x = (sp_cal.features(m5[valid]) - model["center"]) / model["scale"]
        _, cell = tree.query(x)
        grp = model["group_map"][cell]
        res = sp_cal.calibrate(
            prelim[idx][valid],
            grp,
            src_weight[idx][valid],
            src_photoz[idx][valid],
            cal_z,
            cal_photoz,
            cal_group,
            edges,
            n_groups,
            z_grid,
            gold=gold,
        )
        return np.array([b["mean"] for b in res["bins"]])

    base_means = _means_for_mag(m_base)
    for k in range(n_mc):
        m_pert = m_base + rng.normal(0.0, e_base)
        mc_means[k] = _means_for_mag(m_pert)
    delta = mc_means - base_means[None, :]
    return dict(
        n_mc=n_mc,
        n_sub=int(len(idx)),
        mean_shift=delta.mean(axis=0).tolist(),
        rms_shift=delta.std(axis=0).tolist(),
    )


def run_source_som(
    sources: SourceCatalog | dict[str, Any] | str,
    calibrators: SpecCalibratorCatalog | dict[str, Any] | str,
    config: SomConfig | None = None,
    *,
    z_grid: np.ndarray | None = None,
    som_z_grid: np.ndarray | None = None,
    alternative_calibrators: SpecCalibratorCatalog | dict[str, Any] | str | None = None,
    cosmo: Any = None,
) -> SomResult:
    """Run 3x2pt source tomographic binning, SOM calibration, diagnostics, and realisations.

    Parameters
    ----------
    sources
        Source catalogue with ``mag`` (5 or 6 bands), ``photoz`` and ``w``.
    calibrators
        Spectroscopic calibration sample with ``mag``, ``z`` and ``photoz``.
    config
        :class:`SomConfig` settings.
    z_grid
        Final common output redshift grid (default ``0.005..3.995`` step ``0.01``).
    som_z_grid
        Native deposition grid for SOM calibration and ensemble draws (default
        ``0.0..4.0`` step ``0.02``); outputs are regridded cleanly onto ``z_grid``.
    alternative_calibrators
        Optional alternative spectroscopic calibration set (e.g. all EGS surveys
        with >= 100 spectra) to quantify the ``specz_selection`` systematic shift.
    cosmo
        Optional ``pyccl.Cosmology`` for the line-of-sight density variance term.
    """
    cfg = config or SomConfig()
    src = SourceCatalog.from_input(sources)
    cal = SpecCalibratorCatalog.from_input(calibrators)
    if src.mag is None:
        raise ValueError("SourceCatalog.mag is required for SOM calibration")

    if som_z_grid is None:
        som_z_grid = np.round(np.arange(0.0, 4.0001, 0.02), 6)
    if z_grid is None:
        z_grid = np.round(np.arange(0.005, 3.9951, 0.01), 6)

    # Filter calibrators to detected 5-band photometry and in-grid redshifts
    cal_m5, cal_ok = _prepare_calibrator_mags(cal.mag, cfg.z2_offset, use_z2=cfg.use_z2)
    cal_ok &= np.isfinite(cal.z) & (cal.z >= som_z_grid[0]) & (cal.z <= som_z_grid[-1])
    cal_ok &= np.isfinite(cal.photoz)
    cal_m5 = cal_m5[cal_ok]
    cal_z = cal.z[cal_ok]
    cal_pz = cal.photoz[cal_ok]

    # Bin edges: explicit or equal-weight quantiles in photoz
    if cfg.bin_edges is not None:
        edges = np.asarray(cfg.bin_edges, dtype=np.float64)
    else:
        edges = sp_cal.quantile_edges(
            src.mag,
            src.photoz,
            src.w,
            range=cfg.bpz_range,
            count=cfg.n_bins,
            offset=cfg.z2_offset,
        )
    n_bin = len(edges) - 1

    # Train SOM and Ward-cluster into groups (cap n_groups at n_cells)
    n_cells = cfg.som_side * cfg.som_side
    n_groups = min(cfg.n_groups, n_cells)
    model = sp_cal.train(
        cal_m5,
        side=cfg.som_side,
        epochs=cfg.som_epochs,
        seed=cfg.som_seed,
        workers=cfg.workers,
    )
    model["group_map"] = sp_cal.group_cells(model, n_groups)
    model["edges"] = edges
    _, cal_cell = sp_cal.assign(cal_m5, model, workers=cfg.workers)
    cal_group = model["group_map"][cal_cell]

    # Assign all sources to preliminary BPZ bins and SOM cells
    prelim, cell, channel = sp_cal.source_groups(
        src.mag,
        src.photoz,
        src.w,
        model,
        offset=cfg.z2_offset,
        use_z2=cfg.use_z2,
        workers=cfg.workers,
    )
    group = np.where(cell >= 0, model["group_map"][np.maximum(cell, 0)], -1)
    threshold = sp_cal.gold_threshold(
        cal_z, cal_pz, floor=cfg.gold_floor, nmad_factor=cfg.gold_nmad_factor
    )
    est = sp_cal.calibrate(
        prelim,
        group,
        src.w,
        src.photoz,
        cal_z,
        cal_pz,
        cal_group,
        edges,
        n_groups,
        som_z_grid,
        threshold=threshold,
    )
    tom = sp_cal.tom_bin_ids(prelim, group, est["gold"])

    # SOM cell & group occupation diagnostics
    eligible = cell >= 0
    src_cell_w = np.bincount(cell[eligible], weights=src.w[eligible], minlength=n_cells)
    cal_cell_n = np.bincount(cal_cell, minlength=n_cells)
    src_grp_w = np.bincount(
        group[eligible], weights=src.w[eligible], minlength=n_groups
    )
    cal_grp_n = np.bincount(cal_group, minlength=n_groups)
    tot_elig_w = float(src_cell_w.sum())
    occupancy = dict(
        n_cells=n_cells,
        n_groups=n_groups,
        n_calibrators=int(len(cal_z)),
        cells_with_sources=int((src_cell_w > 0).sum()),
        cells_with_ge1_cal=int((cal_cell_n >= 1).sum()),
        cells_with_ge5_cal=int((cal_cell_n >= 5).sum()),
        median_cal_per_occupied_cell=float(np.median(cal_cell_n[cal_cell_n > 0]))
        if np.any(cal_cell_n > 0)
        else 0.0,
        groups_with_sources=int((src_grp_w > 0).sum()),
        groups_with_ge1_cal=int((cal_grp_n >= 1).sum()),
        groups_with_ge5_cal=int((cal_grp_n >= 5).sum()),
        median_cal_per_occupied_group=float(np.median(cal_grp_n[cal_grp_n > 0]))
        if np.any(cal_grp_n > 0)
        else 0.0,
        source_weight_in_supported_cells=float(
            src_cell_w[cal_cell_n > 0].sum() / max(tot_elig_w, 1e-30)
        ),
        source_weight_in_supported_groups=float(
            src_grp_w[cal_grp_n > 0].sum() / max(tot_elig_w, 1e-30)
        ),
    )

    # Photometric noise sensitivity (when mag_err is provided)
    mag_err_diag = _mag_error_sensitivity(
        src.mag,
        src.mag_err,
        src.photoz,
        src.w,
        prelim,
        model,
        est["gold"],
        cal_z,
        cal_pz,
        cal_group,
        som_z_grid,
        offset=cfg.z2_offset,
        use_z2=cfg.use_z2,
    )

    # Ensemble inputs & correlated realisations
    tables = sp_ens.ensemble_inputs(
        src.mag,
        src.photoz,
        src.w,
        prelim,
        channel,
        model,
        est["gold"],
        offset=cfg.z2_offset,
        workers=cfg.workers,
    )
    k_nn = min(128, max(6, len(cal_m5) - 1))
    cal_grad = sp_ens.photoz_gradient(cal_m5, cal_pz, model, k=k_nn)

    sel_shift = None
    if alternative_calibrators is not None:
        alt = SpecCalibratorCatalog.from_input(alternative_calibrators)
        alt_m5, alt_ok = _prepare_calibrator_mags(
            alt.mag, cfg.z2_offset, use_z2=cfg.use_z2
        )
        alt_ok &= (
            np.isfinite(alt.z) & (alt.z >= som_z_grid[0]) & (alt.z <= som_z_grid[-1])
        )
        alt_ok &= np.isfinite(alt.photoz)
        _, alt_cell = sp_cal.assign(alt_m5[alt_ok], model, workers=cfg.workers)
        sel_shift = sp_ens.selection_shift(
            alt.z[alt_ok],
            alt.photoz[alt_ok],
            model["group_map"][alt_cell],
            edges,
            tables["source_weight"] * est["gold"],
            som_z_grid,
            est["bin_hists"],
        )

    cal_state = sp_ens.Calibration(
        z=cal_z,
        photoz=cal_pz,
        group=cal_group,
        weights=est["cal_weights"],
        gold=est["gold"],
        edges=edges,
        grid=som_z_grid,
        source=tables["source_weight"],
        source_photoz=tables["source_photoz"],
        jacobian=tables["catalogue_jacobian"],
        photoz_gradient=cal_grad,
        gold_qc=dict(floor=cfg.gold_floor, nmad_factor=cfg.gold_nmad_factor),
        selection=sel_shift,
    )

    ens_settings: dict[str, Any] = dict(
        draws=cfg.n_draws,
        seed=cfg.ensemble_seed,
        bootstrap=cfg.bootstrap,
    )
    if cfg.colour_sigma is not None and cfg.colour_corr is not None:
        ens_settings["zero_points"] = dict(
            colour_sigma=list(cfg.colour_sigma),
            colour_corr=[list(r) for r in cfg.colour_corr],
            grey=cfg.grey_sigma,
        )
    if cfg.use_z2 and cfg.z2_offset_sigma > 0 and src.mag.shape[1] == 6:
        ens_settings["z2_offset"] = cfg.z2_offset_sigma
    if cfg.specz_failure > 0:
        ens_settings["specz_failure"] = cfg.specz_failure
    if cfg.nmad_factor_range is not None:
        ens_settings["nmad_factor"] = list(cfg.nmad_factor_range)
    if sel_shift is not None and cfg.specz_selection_scale > 0:
        ens_settings["specz_selection"] = dict(scale=cfg.specz_selection_scale)

    density_cov = None
    if cfg.density_field is not None:
        if cosmo is None:
            from sp_validation import theory

            cosmo = theory.cosmology(theory.load_analysis_cosmology())
        density_cov = sp_ens.density_covariance(
            som_z_grid, cfg.density_field, cfg.density_bias, cosmo
        )

    ens_diag: dict[str, Any] = {}
    real_native, raw_native = sp_ens.realisations(
        cal_state, ens_settings, density=density_cov, diagnostics=ens_diag
    )

    # Term-by-term error budget breakdown (shot noise, LSS density, ZP, spec-z failure, selection)
    term_budget: dict[str, list[float]] = {}
    budget_terms: list[tuple[str, dict[str, Any], np.ndarray | None]] = [
        (
            "bootstrap_shot_noise",
            dict(
                draws=min(400, cfg.n_draws), seed=cfg.ensemble_seed + 11, bootstrap=True
            ),
            None,
        ),
    ]
    if density_cov is not None:
        budget_terms.append(
            (
                "lss_density",
                dict(draws=min(400, cfg.n_draws), seed=cfg.ensemble_seed + 12),
                density_cov,
            )
        )
    if "zero_points" in ens_settings:
        budget_terms.append(
            (
                "zero_points",
                dict(
                    draws=min(400, cfg.n_draws),
                    seed=cfg.ensemble_seed + 13,
                    zero_points=ens_settings["zero_points"],
                ),
                None,
            )
        )
    if cfg.specz_failure > 0:
        budget_terms.append(
            (
                "specz_failure",
                dict(
                    draws=min(400, cfg.n_draws),
                    seed=cfg.ensemble_seed + 14,
                    specz_failure=cfg.specz_failure,
                ),
                None,
            )
        )
    if cfg.nmad_factor_range is not None:
        budget_terms.append(
            (
                "gold_qc_nmad",
                dict(
                    draws=min(400, cfg.n_draws),
                    seed=cfg.ensemble_seed + 15,
                    nmad_factor=list(cfg.nmad_factor_range),
                ),
                None,
            )
        )
    if sel_shift is not None and cfg.specz_selection_scale > 0:
        budget_terms.append(
            (
                "specz_selection",
                dict(
                    draws=min(400, cfg.n_draws),
                    seed=cfg.ensemble_seed + 16,
                    specz_selection=dict(scale=cfg.specz_selection_scale),
                ),
                None,
            )
        )

    for tname, tcfg, tdens in budget_terms:
        tr, _ = sp_ens.realisations(cal_state, tcfg, density=tdens)
        tz = np.trapezoid(tr * som_z_grid[None, None, :], som_z_grid, axis=-1)
        term_budget[tname] = tz.std(axis=0).tolist()

    # Regrid onto common z_grid
    nz_out = _regrid_nz(som_z_grid, est["bin_hists"], z_grid)
    real_out = _regrid_nz(som_z_grid, real_native, z_grid)
    raw_out = _regrid_nz(som_z_grid, raw_native, z_grid)
    sel_out = (
        None
        if sel_shift is None
        else np.stack(
            [
                np.interp(z_grid, som_z_grid, sel_shift[k], left=0.0, right=0.0)
                for k in range(n_bin)
            ]
        )
    )

    real_means = np.trapezoid(real_out * z_grid[None, None, :], z_grid, axis=-1)
    mean_z = np.trapezoid(nz_out * z_grid[None, :], z_grid, axis=-1)
    mean_z_cov = np.cov(real_means, rowvar=False)
    if mean_z_cov.ndim == 0:
        mean_z_cov = mean_z_cov.reshape(1, 1)
    mean_z_std = np.sqrt(np.maximum(np.diag(mean_z_cov), 0.0))

    weight_sums = np.array([b["weight_sum"] for b in est["bins"]], dtype=np.float64)
    weight_fractions = weight_sums / np.sum(weight_sums)
    gold_fractions = np.array(
        [b["gold_fraction"] for b in est["bins"]], dtype=np.float64
    )

    diagnostics = dict(
        bins=est["bins"],
        gold_qc_threshold=threshold,
        occupancy=occupancy,
        mag_error_sensitivity=mag_err_diag,
        error_budget_sigma_z=term_budget,
        ensemble_diagnostics={
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in ens_diag.items()
        },
        total_weight=float(src.w.sum()),
        retained_weight_fraction_of_all=float(
            weight_sums.sum() / max(float(src.w.sum()), 1e-30)
        ),
    )

    return SomResult(
        z_grid=z_grid,
        edges=edges,
        tom_bin=tom,
        prelim_bin=prelim,
        z_channel=channel,
        nz=nz_out,
        weight_sums=weight_sums,
        weight_fractions=weight_fractions,
        gold_fractions=gold_fractions,
        mean_z=mean_z,
        realisations=real_out,
        raw_mean=raw_out,
        mean_z_cov=mean_z_cov,
        mean_z_std=mean_z_std,
        diagnostics=diagnostics,
        model=model,
        selection_shift=sel_out,
    )
