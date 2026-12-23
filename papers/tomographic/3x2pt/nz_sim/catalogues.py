"""Correlated source, lens, DESI reference, and deep-field spec-z catalogue generator."""

from __future__ import annotations

import time
from typing import Any

import healpy as hp
import numpy as np

from sp_validation.mocks.painted import default_threads, evaluate_alm, paint_shear

from .config import InjectionSpec, SimConfig
from .geometry import SurveyGeometry
from .lightcone import iter_lightcone_shells, stein_raw_bias
from .sed import (
    SEDModel,
    apply_outlier_colour_confusion,
    lens_dndz_pdf,
    sample_lens_properties,
    sample_source_properties,
    source_dndz_pdf,
)

# Fixed fiducial source photo-z bin edges matching UNIONS v2.0.0 bin fractions & <z>
# (calibrated from baseline SED photometry: ~[20%, 21%, 23%, 36%], <z> ~ [0.30, 0.44, 0.65, 0.94])
DEFAULT_SOURCE_ZPHOT_EDGES = (0.02, 0.32, 0.48, 0.72, 1.85)


def _lens_bias_at_z(z: float, cfg: SimConfig, inj: InjectionSpec) -> float:
    """Linear galaxy bias b_l(z) for LSx-like lenses at redshift z."""
    centers = 0.5 * (np.asarray(cfg.lens_edges[:-1]) + np.asarray(cfg.lens_edges[1:]))
    if inj.lens_intra_bin_alpha != 0.0:
        # Smooth steep bias evolution across the entire lens redshift range
        b = 0.85 * ((1.0 + z) / 1.15) ** inj.lens_intra_bin_alpha
        return float(np.clip(b, 0.6, 2.8))
    if z > float(centers[-1]):
        # Extrapolate linearly above top bin centre so photo-z scattering preserves bin-5 effective bias
        slope = (cfg.lens_bias[-1] - cfg.lens_bias[-2]) / (centers[-1] - centers[-2])
        return float(min(cfg.lens_bias[-1] + slope * (z - float(centers[-1])), 2.2))
    return float(np.interp(z, centers, cfg.lens_bias))


def _lens_mag_slope_at_z(z: float, cfg: SimConfig, inj: InjectionSpec) -> float:
    centers = 0.5 * (np.asarray(cfg.lens_edges[:-1]) + np.asarray(cfg.lens_edges[1:]))
    return float(np.interp(z, centers, inj.lens_mag_slopes))


def _lens_region_step_at_z(z: float, cfg: SimConfig) -> np.ndarray:
    centers = 0.5 * (np.asarray(cfg.lens_edges[:-1]) + np.asarray(cfg.lens_edges[1:]))
    steps = np.asarray(cfg.lens_region_steps, dtype=np.float64)  # (5, 2)
    return np.array(
        [np.interp(z, centers, steps[:, r]) for r in range(steps.shape[1])],
        dtype=np.float64,
    )


def _source_bias_at_z(z: float, inj: InjectionSpec) -> float:
    if inj.source_bias_alpha == 0.0:
        return float(inj.source_bias_z0)
    b = inj.source_bias_z0 * ((1.0 + z) / 1.55) ** inj.source_bias_alpha
    return float(np.clip(b, 0.45, 2.8))


def _desi_tracer_for_z(z: float) -> tuple[str, float, float]:
    """Return (tracer_name, linear_bias, relative_density_per_dz_deg2) for DESI-like reference."""
    if z < 0.40:
        return "BGS", 1.30, 1.0
    if z < 1.00:
        return "LRG", 1.95, 1.0
    if z < 1.60:
        return "ELG", 1.25, 1.0
    return "QSO", 2.10, 1.0


def _desi_shell_counts(
    z_lo: float, z_hi: float, area_deg2: float, cfg: SimConfig
) -> tuple[str, float, float]:
    """Return (tracer, bias, expected_count) for a shell spanning [z_lo, z_hi]."""
    zc = 0.5 * (z_lo + z_hi)
    dz = z_hi - z_lo
    if zc < 0.02 or zc > 1.95:
        return "NONE", 1.0, 0.0
    if zc < 0.40:
        n_per_deg2 = cfg.desi_bgs_deg2 * dz / 0.38
        return "BGS", 1.30, n_per_deg2 * area_deg2 * cfg.density_scale
    if zc < 1.00:
        n_per_deg2 = cfg.desi_lrg_deg2 * dz / 0.60
        return "LRG", 1.95, n_per_deg2 * area_deg2 * cfg.density_scale
    if zc < 1.60:
        n_per_deg2 = cfg.desi_elg_deg2 * dz / 0.60
        return "ELG", 1.25, n_per_deg2 * area_deg2 * cfg.density_scale
    n_per_deg2 = cfg.desi_qso_deg2 * dz / 0.35
    return "QSO", 2.10, n_per_deg2 * area_deg2 * cfg.density_scale


def _precompute_footprint_env(
    geom: SurveyGeometry, nside_sim: int, nside_env: int = 256
) -> dict[str, Any]:
    """Precompute hierarchical envelope lookup tables mapping nside_sim RING <-> nside_env NEST."""
    # Exact sub-pixel membership of footprint pixels inside each nside_env cell
    nside_mask = geom.nside_mask
    inside_mask_ring = np.flatnonzero(geom.footprint > 0)
    inside_mask_nest = hp.ring2nest(nside_mask, inside_mask_ring)
    ratio_m = (nside_mask // nside_env) ** 2
    parent_env_nest = inside_mask_nest // ratio_m
    # Group mask pixels by nside_env NEST cell
    order = np.argsort(parent_env_nest)
    sorted_parents = parent_env_nest[order]
    sorted_mask_nest = inside_mask_nest[order]
    uniq_env, starts, counts = np.unique(
        sorted_parents, return_index=True, return_counts=True
    )
    pix_area_mask = hp.nside2pixarea(nside_mask)
    env_area_sr = counts.astype(np.float64) * pix_area_mask

    # Map nside_sim RING pixels belonging to occupied nside_env cells
    # For fast max-pooling of delta_s over nside_env cells:
    # We only need sim pixels inside uniq_env!
    ratio_s = (nside_sim // nside_env) ** 2
    sim_nest_all = (
        uniq_env[:, None].astype(np.int64) * ratio_s
        + np.arange(ratio_s, dtype=np.int64)[None, :]
    )
    sim_ring_inside = hp.nest2ring(nside_sim, sim_nest_all.ravel()).reshape(
        len(uniq_env), ratio_s
    )
    return dict(
        nside_env=nside_env,
        nside_mask=nside_mask,
        uniq_env=uniq_env,
        starts=starts,
        counts=counts,
        sorted_mask_nest=sorted_mask_nest,
        env_area_sr=env_area_sr,
        sim_ring_inside=sim_ring_inside,
        total_area_sr=float(np.sum(env_area_sr)),
    )


def _draw_candidates_from_envelope(
    env: dict[str, Any],
    m_env: np.ndarray,
    nbar_sr: float,
    rng: np.random.Generator,
    sub_depth: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw continuous (ra, dec) candidates inside footprint with intensity nbar_sr * M_env[cell].

    Returns (ra_deg, dec_deg, m_bound_per_cand).
    """
    lam = nbar_sr * env["env_area_sr"] * m_env
    n_cell = rng.poisson(lam)
    n_tot = int(np.sum(n_cell))
    if n_tot == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    cell_idx = np.repeat(np.arange(len(n_cell), dtype=np.int32), n_cell)
    m_bound = m_env[cell_idx]
    # Pick a random occupied footprint pixel inside each cell, then a random sub-pixel
    starts = env["starts"][cell_idx]
    counts = env["counts"][cell_idx]
    offset = (rng.random(n_tot) * counts).astype(np.int64)
    mask_nest = env["sorted_mask_nest"][starts + offset]
    sub = mask_nest.astype(np.int64) * (4**sub_depth) + rng.integers(
        0, 4**sub_depth, n_tot
    )
    ra, dec = hp.pix2ang(
        env["nside_mask"] * (2**sub_depth), sub, nest=True, lonlat=True
    )
    return ra, dec, m_bound


def _draw_uniform_z(
    z_lo: float, z_hi: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw continuous redshifts uniformly inside a top-hat shell ``[z_lo, z_hi]``."""
    if n == 0:
        return np.empty(0, dtype=np.float32)
    return rng.uniform(z_lo, z_hi, size=n).astype(np.float32)


def _build_envelope(
    delta_in: np.ndarray,
    b_raw: float,
    mean_g: float,
    kappa_in: np.ndarray | None,
    mag_coef: float,
    step_max: float = 1.0,
) -> np.ndarray:
    """Conservative piecewise-constant upper bound M_P on each nside_env cell."""
    mu = np.clip(1.0 + b_raw * delta_in, 0.0, None) / mean_g
    if mag_coef != 0.0 and kappa_in is not None:
        mu = np.clip(mu + mag_coef * kappa_in, 0.0, None)
    # 1.75x local max + 0.85 margin prevents clipping of high-delta lognormal peaks
    return (step_max * (1.75 * np.max(mu, axis=1) + 0.85)).astype(np.float64)


def _draw_lens_photoz(
    z_true: np.ndarray, error: tuple[float, float, float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Photo-z scattered about the truth, and the error each galaxy reports."""
    median, log_scatter, outliers = error
    n = len(z_true)
    sigma = median * np.exp(log_scatter * rng.standard_normal(n)) * (1.0 + z_true)
    z_phot = z_true + sigma * rng.standard_normal(n)
    out = rng.random(n) < outliers
    z_phot[out] = rng.uniform(0.02, 0.7, out.sum())
    return z_phot.astype(np.float32), sigma.astype(np.float32)


def _generate_spec_calibrator(
    sed: SEDModel,
    cfg: SimConfig,
    inj: InjectionSpec,
    rng: np.random.Generator,
    *,
    is_lens: bool,
    n_target: int,
    z_phot_edges: tuple[float, ...],
) -> dict[str, np.ndarray]:
    """Generate a deep-field spectroscopic calibration sample for SOM direct calibration.

    Drawn from the identical underlying population & SED model as the wide survey,
    observed at nominal depth with zero ZP offset, and optionally subject to
    colour/magnitude/redshift-dependent spectroscopic incompleteness (Injection 1)
    and outlier under-representation (Injection 5).
    """
    nom_depth = np.array([23.8, 24.7, 24.4, 24.0, 23.4], dtype=np.float32)
    # Oversample to absorb selection cuts and optional spec-z incompleteness
    n_draw = int(n_target * (4.5 if inj.specz_incompleteness else 2.2))

    if is_lens:
        z_grid = np.linspace(0.02, 0.72, 1000)
        pdf = lens_dndz_pdf(z_grid)
        pdf /= pdf.sum()
        if inj.outlier_injection and inj.lens_highz_outlier_frac > 0:
            # Include high-z outlier parent at the same raw rate (underrep applied inside confusion)
            n_out = int(n_draw * inj.lens_highz_outlier_frac)
            z_main = rng.choice(z_grid, n_draw - n_out, p=pdf).astype(np.float32)
            z_out = rng.uniform(0.75, 1.35, n_out).astype(np.float32)
            z_true = np.concatenate([z_main, z_out])
        else:
            z_true = rng.choice(z_grid, n_draw, p=pdf).astype(np.float32)
        t_type, ebv, mag_r = sample_lens_properties(z_true, rng)
        z_sed, mag_r, _ = apply_outlier_colour_confusion(
            z_true, mag_r, t_type, rng, inj, is_lens=True, is_spec_cal=True
        )
        m_true = sed.true_magnitudes(
            z_sed, t_type, ebv, mag_r, rng, intrinsic_scatter=0.015
        )
        depth = np.broadcast_to(nom_depth, (len(z_true), 5))
        m_obs, m_err, snr = sed.observe_photometry(
            m_true, depth, np.zeros_like(depth), rng
        )
        keep = (snr >= 12.0) & (m_obs[:, 2] >= 16.5) & (m_obs[:, 2] <= 21.8)
        z_true, m_obs, m_err = z_true[keep], m_obs[keep], m_err[keep]
        z_phot = sed.estimate_photoz(m_obs, m_err, is_lens=True)
        in_range = (z_phot >= z_phot_edges[0]) & (z_phot < z_phot_edges[-1])
        z_true, m_obs, m_err, z_phot = (
            z_true[in_range],
            m_obs[in_range],
            m_err[in_range],
            z_phot[in_range],
        )
        bins = np.clip(
            np.digitize(z_phot, z_phot_edges) - 1, 0, len(z_phot_edges) - 2
        ).astype(np.int8)
    else:
        z_grid = np.linspace(0.02, 1.94, 1500)
        pdf = source_dndz_pdf(z_grid)
        pdf /= pdf.sum()
        z_true = rng.choice(z_grid, n_draw, p=pdf).astype(np.float32)
        t_type, ebv, mag_r, size = sample_source_properties(
            z_true, rng, inj, is_spec_cal=True
        )
        z_sed, mag_r, _ = apply_outlier_colour_confusion(
            z_true, mag_r, t_type, rng, inj, is_lens=False, is_spec_cal=True
        )
        m_true = sed.true_magnitudes(
            z_sed, t_type, ebv, mag_r, rng, intrinsic_scatter=0.030
        )
        depth = np.broadcast_to(nom_depth, (len(z_true), 5))
        m_obs, m_err, snr = sed.observe_photometry(
            m_true, depth, np.zeros_like(depth), rng
        )
        # Same flux/S/N/size selection as wide survey (at nominal seeing 0.66")
        keep = (snr >= 10.0) & (m_obs[:, 2] < 23.8) & (size > 0.32 * 0.66)
        z_true, m_obs, m_err = z_true[keep], m_obs[keep], m_err[keep]
        z_phot = sed.estimate_photoz(m_obs, m_err, is_lens=False)
        in_range = (z_phot >= z_phot_edges[0]) & (z_phot < z_phot_edges[-1])
        z_true, m_obs, m_err, z_phot = (
            z_true[in_range],
            m_obs[in_range],
            m_err[in_range],
            z_phot[in_range],
        )
        bins = np.clip(
            np.digitize(z_phot, z_phot_edges) - 1, 0, len(z_phot_edges) - 2
        ).astype(np.int8)

    # Injection 1: colour + magnitude + redshift-dependent spectroscopic incompleteness
    if inj.specz_incompleteness:
        r_minus_i = m_obs[:, 2] - m_obs[:, 3]
        mr = m_obs[:, 2]
        z_sig = 1.0 / (
            1.0 + np.exp(-(z_true - inj.specz_fail_z0) / inj.specz_fail_width)
        )
        red_fac = 1.0 / (1.0 + np.exp(-(r_minus_i - 0.25) / 0.18))
        faint_fac = 1.0 / (1.0 + np.exp(-(mr - (20.2 if is_lens else 22.0)) / 0.55))
        p_fail = np.clip(
            inj.specz_fail_max
            * z_sig
            * (0.45 + 0.55 * (0.5 + inj.specz_red_color_boost * red_fac * faint_fac)),
            0.0,
            0.93,
        )
        # Also inject a mild redshift-desert failure on red lenses above z > 0.30
        if is_lens:
            z_sig_l = 1.0 / (1.0 + np.exp(-(z_true - 0.32) / 0.08))
            p_fail = np.clip(0.80 * z_sig_l * (0.4 + 0.6 * red_fac), 0.0, 0.90)
        got_spec = rng.random(len(z_true)) > p_fail
        z_true = z_true[got_spec]
        m_obs = m_obs[got_spec]
        m_err = m_err[got_spec]
        z_phot = z_phot[got_spec]
        bins = bins[got_spec]

    if len(z_true) > n_target:
        sel = rng.choice(len(z_true), n_target, replace=False)
        z_true, m_obs, m_err, z_phot, bins = (
            z_true[sel],
            m_obs[sel],
            m_err[sel],
            z_phot[sel],
            bins[sel],
        )

    return dict(
        mag=m_obs.astype(np.float32),
        mag_err=m_err.astype(np.float32),
        z_spec=z_true.astype(np.float32),
        z_phot=z_phot.astype(np.float32),
        bin=bins,
        w=np.ones(len(z_true), dtype=np.float32),
    )


def generate_correlated_catalogues(
    cfg: SimConfig,
    inj: InjectionSpec,
    geom: SurveyGeometry,
    cache: dict[str, np.ndarray],
    seed: int,
    *,
    source_zphot_edges: tuple[float, ...] = DEFAULT_SOURCE_ZPHOT_EDGES,
    nthreads: int | None = None,
) -> dict[str, Any]:
    """Generate correlated sources, lenses, DESI reference (+ randoms), and SOM calibrators
    from a single narcissus dark-matter lightcone realisation.

    Paired-seed design: for a fixed ``seed``, the underlying dark-matter shells delta_s,
    multi-plane convergence kappa_s, and spin-2 shear gamma_s are bit-for-bit identical
    across baseline and every systematic injection.
    """
    t0 = time.time()
    nthreads = default_threads() if nthreads is None else int(nthreads)
    sed = SEDModel.build()
    env = _precompute_footprint_env(
        geom, nside_sim=cfg.nside_sim, nside_env=min(512, cfg.nside_sim, cfg.nside_mask)
    )
    sim_ring = env["sim_ring_inside"]

    # Independent RNG streams per component (all deterministically derived from seed)
    rng_pos = np.random.default_rng([seed, 101])
    rng_phot = np.random.default_rng([seed, 202])
    rng_shape = np.random.default_rng([seed, 303])
    rng_cal = np.random.default_rng([seed, 404])
    rng_ran = np.random.default_rng([seed, 505])

    # Precompute shell redshift integrals for parent source and lens populations
    zeff = cache["zeff"]
    n_shells = len(zeff)

    # Parent oversampling factor so after flux/S/N/size selection we hit target UNIONS/LSx densities
    area_arcmin2 = geom.area_deg2 * 3600.0
    n_src_parent_tot = (
        cfg.source_density_total_arcmin2 * area_arcmin2 * cfg.density_scale * 1.12
    )
    n_lens_parent_tot = (
        sum(cfg.lens_densities_arcmin2) * area_arcmin2 * cfg.density_scale * 1.18
    )

    # Exact top-hat shell partition weights: evaluate normalized parent pdfs ONCE on the
    # full redshift domain before integrating over each shell [z_lo[s], z_hi[s]]
    z_lo_arr = cache["z_lo"]
    z_hi_arr = cache["z_hi"]
    z_fine = np.linspace(0.0, float(z_hi_arr[-1]), 8000)
    src_pdf_full = source_dndz_pdf(z_fine)
    lens_pdf_full = lens_dndz_pdf(z_fine)
    src_shell_w = np.zeros(n_shells)
    lens_shell_w = np.zeros(n_shells)
    for s in range(n_shells):
        za, zb = float(z_lo_arr[s]), float(z_hi_arr[s])
        # Midpoint quadrature over open shell interior (za, zb) so support cuts at exact boundaries
        z_edges = np.linspace(za, zb, 33)
        z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
        dz_sub = (zb - za) / 32.0
        src_shell_w[s] = float(np.sum(np.interp(z_mid, z_fine, src_pdf_full)) * dz_sub)
        lens_shell_w[s] = float(
            np.sum(np.interp(z_mid, z_fine, lens_pdf_full)) * dz_sub
        )
    src_shell_w /= max(src_shell_w.sum(), 1e-12)
    lens_shell_w /= max(lens_shell_w.sum(), 1e-12)

    # Injection 5: add high-z lens interloper parent population (0.75 < z < 1.35)
    lens_outlier_shell_w = np.zeros(n_shells)
    if inj.outlier_injection and inj.lens_highz_outlier_frac > 0:
        out_mask = (zeff >= 0.75) & (zeff <= 1.35)
        if np.any(out_mask):
            lens_outlier_shell_w[out_mask] = 1.0 / np.sum(out_mask)

    # Accumulators across shells
    src_parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ra", "dec", "z_true", "g1_hp", "g2_hp", "kappa")
    }
    lens_parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ra", "dec", "z_true", "kappa")
    }
    desi_parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ra", "dec", "z", "tracer_id")
    }
    tracer_names = ("BGS", "LRG", "ELG", "QSO")
    tracer_to_id = {name: i for i, name in enumerate(tracer_names)}

    need_kappa = (
        any(abs(s - 0.4) > 1e-6 for s in inj.lens_mag_slopes)
        or abs(inj.source_mag_slope - 0.4) > 1e-6
        or abs(inj.ref_mag_slope - 0.4) > 1e-6
    )
    over_counts = dict(sources=0, lenses=0, desi=0)

    # Stream through correlated dark-matter shells
    for (
        s,
        z_s,
        delta_s,
        delta_alm,
        kappa_alm,
        shear_lens_alm,
        shear_ia_alm,
    ) in iter_lightcone_shells(cfg, cache, seed):
        za, zb = float(z_lo_arr[s]), float(z_hi_arr[s])

        n_src_s = n_src_parent_tot * src_shell_w[s]
        n_lens_s = n_lens_parent_tot * (
            lens_shell_w[s] + inj.lens_highz_outlier_frac * lens_outlier_shell_w[s]
        )
        tr_name, b_desi, n_desi_s = _desi_shell_counts(
            max(za, 0.02), min(zb, 1.95), geom.area_deg2, cfg
        )

        if n_src_s < 1.0 and n_lens_s < 1.0 and n_desi_s < 1.0:
            continue

        delta_in = delta_s[sim_ring]  # (N_env, ratio_s)
        kappa_map_in = None
        if need_kappa:
            kmap = hp.alm2map(kappa_alm, cfg.nside_sim, lmax=cfg.lmax)
            kappa_map_in = kmap[sim_ring]

        # Build candidate pools for all active populations in this shell, then ONE SHT call!
        cand_ra, cand_dec = [], []
        slices: dict[
            str, tuple[int, int, np.ndarray, float, float, float, np.ndarray | None]
        ] = {}
        cursor = 0

        # (1) Sources
        if n_src_s >= 1.0:
            b_s = _source_bias_at_z(z_s, inj)
            b_raw_s = stein_raw_bias(delta_s, b_s)
            mean_g_s = float(np.mean(np.clip(1.0 + b_raw_s * delta_s, 0.0, None)))
            mag_c_s = 5.0 * inj.source_mag_slope - 2.0
            m_env = _build_envelope(delta_in, b_raw_s, mean_g_s, kappa_map_in, mag_c_s)
            ra_c, dec_c, mb_c = _draw_candidates_from_envelope(
                env, m_env, n_src_s / env["total_area_sr"], rng_pos
            )
            if len(ra_c) > 0:
                cand_ra.append(ra_c)
                cand_dec.append(dec_c)
                slices["sources"] = (
                    cursor,
                    cursor + len(ra_c),
                    mb_c,
                    b_raw_s,
                    mean_g_s,
                    mag_c_s,
                    None,
                )
                cursor += len(ra_c)

        # (2) Lenses
        if n_lens_s >= 1.0:
            b_l = _lens_bias_at_z(z_s, cfg, inj)
            b_raw_l = stein_raw_bias(delta_s, b_l)
            mean_g_l = float(np.mean(np.clip(1.0 + b_raw_l * delta_s, 0.0, None)))
            s_l = _lens_mag_slope_at_z(z_s, cfg, inj)
            mag_c_l = 5.0 * s_l - 2.0
            reg_step = _lens_region_step_at_z(z_s, cfg)
            m_env = _build_envelope(
                delta_in,
                b_raw_l,
                mean_g_l,
                kappa_map_in,
                mag_c_l,
                step_max=float(reg_step.max()),
            )
            ra_c, dec_c, mb_c = _draw_candidates_from_envelope(
                env, m_env, n_lens_s / env["total_area_sr"], rng_pos
            )
            if len(ra_c) > 0:
                cand_ra.append(ra_c)
                cand_dec.append(dec_c)
                slices["lenses"] = (
                    cursor,
                    cursor + len(ra_c),
                    mb_c,
                    b_raw_l,
                    mean_g_l,
                    mag_c_l,
                    reg_step,
                )
                cursor += len(ra_c)

        # (3) DESI spectroscopic reference
        if n_desi_s >= 1.0 and tr_name != "NONE":
            b_raw_r = stein_raw_bias(delta_s, b_desi)
            mean_g_r = float(np.mean(np.clip(1.0 + b_raw_r * delta_s, 0.0, None)))
            mag_c_r = 5.0 * inj.ref_mag_slope - 2.0
            m_env = _build_envelope(delta_in, b_raw_r, mean_g_r, kappa_map_in, mag_c_r)
            ra_c, dec_c, mb_c = _draw_candidates_from_envelope(
                env, m_env, n_desi_s / env["total_area_sr"], rng_pos
            )
            if len(ra_c) > 0:
                cand_ra.append(ra_c)
                cand_dec.append(dec_c)
                slices["desi"] = (
                    cursor,
                    cursor + len(ra_c),
                    mb_c,
                    b_raw_r,
                    mean_g_r,
                    mag_c_r,
                    None,
                )
                cursor += len(ra_c)

        if cursor == 0:
            continue

        all_ra = np.concatenate(cand_ra)
        all_dec = np.concatenate(cand_dec)
        # Single non-uniform SHT evaluation of delta_alm (zero pixel window; eps=1e-5 >> float32)
        delta_all = evaluate_alm(
            delta_alm[None], all_ra, all_dec, epsilon=1e-5, nthreads=nthreads
        )[0]
        kappa_all = (
            evaluate_alm(
                kappa_alm[None], all_ra, all_dec, epsilon=1e-5, nthreads=nthreads
            )[0]
            if need_kappa
            else np.zeros_like(delta_all)
        )

        # Thin each population cleanly
        for pop, (i0, i1, mb_c, b_raw, mean_g, mag_c, reg_step) in slices.items():
            ra_p = all_ra[i0:i1]
            dec_p = all_dec[i0:i1]
            d_p = delta_all[i0:i1]
            k_p = kappa_all[i0:i1]
            mu_p = np.clip(1.0 + b_raw * d_p, 0.0, None) / mean_g
            if mag_c != 0.0:
                mu_p = np.clip(mu_p + mag_c * k_p, 0.0, None)
            if reg_step is not None:
                pix_r = hp.ang2pix(geom.nside_prop, ra_p, dec_p, lonlat=True)
                reg_p = np.maximum(geom.regions_prop[pix_r], 0)
                mu_p = mu_p * reg_step[reg_p]
            over_counts[pop] += int(np.sum(mu_p > mb_c))
            keep = rng_pos.uniform(0.0, mb_c) < mu_p
            if not np.any(keep):
                continue
            ra_k, dec_k, k_k = ra_p[keep], dec_p[keep], k_p[keep]
            z_k = _draw_uniform_z(za, zb, len(ra_k), rng_pos)

            if pop == "sources":
                # Evaluate exact spin-2 lensing and NLA IA fields separately (zero pixel window).
                # De-weight NLA IA by local source density mu_p (floored at 0.05) so the
                # number-weighted catalogue shear field realises linear NLA (b_TA = 0) while
                # preserving full source clustering for DESI w_ur.
                z_alm = np.zeros_like(shear_lens_alm)
                g1_l, g2_l = evaluate_alm(
                    np.stack([shear_lens_alm, z_alm]),
                    ra_k,
                    dec_k,
                    epsilon=1e-5,
                    nthreads=nthreads,
                )
                g1_ia, g2_ia = evaluate_alm(
                    np.stack([shear_ia_alm, z_alm]),
                    ra_k,
                    dec_k,
                    epsilon=1e-5,
                    nthreads=nthreads,
                )
                inv_mu = 1.0 / np.maximum(mu_p[keep], 0.05)
                g1_hp = g1_l + g1_ia * inv_mu
                g2_hp = g2_l + g2_ia * inv_mu
                src_parts["ra"].append(ra_k.astype(np.float64))
                src_parts["dec"].append(dec_k.astype(np.float64))
                src_parts["z_true"].append(z_k)
                src_parts["g1_hp"].append(g1_hp.astype(np.float32))
                src_parts["g2_hp"].append(g2_hp.astype(np.float32))
                src_parts["kappa"].append(k_k.astype(np.float32))
            elif pop == "lenses":
                lens_parts["ra"].append(ra_k.astype(np.float64))
                lens_parts["dec"].append(dec_k.astype(np.float64))
                lens_parts["z_true"].append(z_k)
                lens_parts["kappa"].append(k_k.astype(np.float32))
            else:
                desi_parts["ra"].append(ra_k.astype(np.float64))
                desi_parts["dec"].append(dec_k.astype(np.float64))
                desi_parts["z"].append(z_k)
                desi_parts["tracer_id"].append(
                    np.full(len(ra_k), tracer_to_id[tr_name], dtype=np.int8)
                )

    # ---- Assemble & observe SOURCES photometry, selection, photo-z, shapes ---- #
    src_ra = np.concatenate(src_parts["ra"])
    src_dec = np.concatenate(src_parts["dec"])
    src_zt = np.concatenate(src_parts["z_true"])
    src_g1 = np.concatenate(src_parts["g1_hp"])
    src_g2 = np.concatenate(src_parts["g2_hp"])
    src_kap = np.concatenate(src_parts["kappa"])
    del src_parts

    s_depth, s_seeing, s_zp, s_reg = geom.eval_props(src_ra, src_dec)
    s_t, s_ebv, s_mr, s_size = sample_source_properties(src_zt, rng_phot, inj)
    s_zsed, s_mr, s_out_flag = apply_outlier_colour_confusion(
        src_zt, s_mr, s_t, rng_phot, inj, is_lens=False, is_spec_cal=False
    )
    # Injection 6: blending colour/redshift pull for unrecognized blends
    if inj.blending_enabled and inj.blend_fraction > 0:
        blended = rng_phot.random(len(src_zt)) < inj.blend_fraction
        s_zsed = np.where(
            blended, np.clip(s_zsed + inj.blend_z_pull, 0.03, 1.90), s_zsed
        ).astype(np.float32)

    s_mtrue = sed.true_magnitudes(
        s_zsed, s_t, s_ebv, s_mr, rng_phot, intrinsic_scatter=0.030
    )
    s_mobs, s_merr, s_snr = sed.observe_photometry(s_mtrue, s_depth, s_zp, rng_phot)
    # Flux, S/N, and resolved-size selection cuts
    s_keep = (s_snr >= 10.0) & (s_mobs[:, 2] < 23.8) & (s_size > 0.32 * s_seeing)
    src_ra, src_dec, src_zt = src_ra[s_keep], src_dec[s_keep], src_zt[s_keep]
    src_g1, src_g2, src_kap = src_g1[s_keep], src_g2[s_keep], src_kap[s_keep]
    s_mobs, s_merr = s_mobs[s_keep], s_merr[s_keep]
    s_zphot = sed.estimate_photoz(s_mobs, s_merr, is_lens=False, nthreads=nthreads)

    # Assign source tomographic bins [0..3] using fixed photo-z edges
    in_s = (s_zphot >= source_zphot_edges[0]) & (s_zphot < source_zphot_edges[-1])
    src_ra, src_dec, src_zt = src_ra[in_s], src_dec[in_s], src_zt[in_s]
    src_g1, src_g2, src_kap = src_g1[in_s], src_g2[in_s], src_kap[in_s]
    s_mobs, s_merr, s_zphot = s_mobs[in_s], s_merr[in_s], s_zphot[in_s]
    src_bin = np.clip(
        np.digitize(s_zphot, source_zphot_edges) - 1, 0, cfg.n_source_bins - 1
    ).astype(np.int8)

    # Apply multiplicative shear bias m(z) (Injection 6) & compose with per-bin shape noise
    if inj.blending_enabled:
        m_z = (inj.shear_m_const + inj.shear_m_z_slope * src_zt).astype(np.float32)
        src_g1 = src_g1 * (1.0 + m_z)
        src_g2 = src_g2 * (1.0 + m_z)

    sig_e = np.asarray(cfg.source_sigma_e, dtype=np.float32)[src_bin]
    # Scale shape noise only if density_scale != 1 (so N_ell = sigma_e^2 / n_eff is preserved)
    if cfg.density_scale != 1.0:
        sig_e = sig_e * np.sqrt(cfg.density_scale)
    # Draw isotropic Gaussian intrinsic ellipticities (clipped gently to |e| < 0.85)
    e1_int = rng_shape.normal(0.0, sig_e).astype(np.float32)
    e2_int = rng_shape.normal(0.0, sig_e).astype(np.float32)
    emod = np.hypot(e1_int, e2_int)
    clip_e = emod > 0.85
    if np.any(clip_e):
        e1_int[clip_e] *= 0.85 / emod[clip_e]
        e2_int[clip_e] *= 0.85 / emod[clip_e]
    # Exact paint_shear composition in UNIONS catalogue convention (pol_factor=-1)
    # Chunked to avoid peak RAM spikes on 60M sources
    src_e1 = np.empty(len(src_ra), dtype=np.float32)
    src_e2 = np.empty(len(src_ra), dtype=np.float32)
    for c0 in range(0, len(src_ra), 5_000_000):
        c1 = min(c0 + 5_000_000, len(src_ra))
        p = paint_shear(
            e1_int[c0:c1],
            e2_int[c0:c1],
            (np.zeros(c1 - c0, dtype=np.float32), src_g1[c0:c1], src_g2[c0:c1]),
            rng_shape,
            shear="gamma",
            pol_factor=-1,
        )
        src_e1[c0:c1] = p["e1"].astype(np.float32)
        src_e2[c0:c1] = p["e2"].astype(np.float32)
    del e1_int, e2_int, src_g1, src_g2, src_kap

    sources = dict(
        ra=src_ra,
        dec=src_dec,
        e1=src_e1,
        e2=src_e2,
        w=np.ones(len(src_ra), dtype=np.float32),
        bin=src_bin,
        mag=s_mobs,
        mag_err=s_merr,
        z_phot=s_zphot,
        z_true=src_zt,
        blind="none",
    )

    # ---- Assemble & observe LENSES photometry, selection, photo-z ---- #
    lens_ra = np.concatenate(lens_parts["ra"])
    lens_dec = np.concatenate(lens_parts["dec"])
    lens_zt = np.concatenate(lens_parts["z_true"])
    del lens_parts

    l_depth, _, l_zp, l_reg = geom.eval_props(lens_ra, lens_dec)
    l_t, l_ebv, l_mr = sample_lens_properties(lens_zt, rng_phot)
    l_zsed, l_mr, _ = apply_outlier_colour_confusion(
        lens_zt, l_mr, l_t, rng_phot, inj, is_lens=True, is_spec_cal=False
    )
    l_mtrue = sed.true_magnitudes(
        l_zsed, l_t, l_ebv, l_mr, rng_phot, intrinsic_scatter=0.015
    )
    l_mobs, l_merr, l_snr = sed.observe_photometry(l_mtrue, l_depth, l_zp, rng_phot)
    l_keep = (l_snr >= 12.0) & (l_mobs[:, 2] >= 16.5) & (l_mobs[:, 2] <= 21.8)
    lens_ra, lens_dec, lens_zt = lens_ra[l_keep], lens_dec[l_keep], lens_zt[l_keep]
    l_mobs, l_merr, l_reg = l_mobs[l_keep], l_merr[l_keep], l_reg[l_keep]
    if inj.lens_photoz_error is None:
        l_zphot = sed.estimate_photoz(l_mobs, l_merr, is_lens=True, nthreads=nthreads)
        l_sigma = np.full(len(l_zphot), 0.030, dtype=np.float32) * (1.0 + l_zphot)
    else:
        l_zphot, l_sigma = _draw_lens_photoz(lens_zt, inj.lens_photoz_error, rng_phot)

    in_l = (l_zphot >= cfg.lens_edges[0]) & (l_zphot < cfg.lens_edges[-1])
    lens_ra, lens_dec, lens_zt = lens_ra[in_l], lens_dec[in_l], lens_zt[in_l]
    l_mobs, l_merr, l_zphot, l_sigma, l_reg = (
        l_mobs[in_l],
        l_merr[in_l],
        l_zphot[in_l],
        l_sigma[in_l],
        l_reg[in_l],
    )
    lens_bin = np.clip(
        np.digitize(l_zphot, cfg.lens_edges) - 1, 0, len(cfg.lens_edges) - 2
    ).astype(np.int8)

    lenses = dict(
        ra=lens_ra,
        dec=lens_dec,
        w=np.ones(len(lens_ra), dtype=np.float32),
        bin=lens_bin,
        region=np.maximum(l_reg, 0).astype(np.int8),
        mag=l_mobs,
        mag_err=l_merr,
        z_phot=l_zphot,
        sigma_z=l_sigma,
        z_true=lens_zt,
    )

    # ---- Assemble DESI spectroscopic reference + uniform matched randoms ---- #
    desi_ra = np.concatenate(desi_parts["ra"])
    desi_dec = np.concatenate(desi_parts["dec"])
    desi_z = np.concatenate(desi_parts["z"])
    desi_tid = np.concatenate(desi_parts["tracer_id"])
    del desi_parts

    desi_ref = dict(
        ra=desi_ra,
        dec=desi_dec,
        z=desi_z,
        w=np.ones(len(desi_ra), dtype=np.float32),
        tracer_id=desi_tid,
        tracer_names=tracer_names,
    )

    # Uniform randoms over the exact same footprint, matching the exact z distribution
    n_ran = len(desi_ra) * cfg.desi_random_factor
    inside_mask = np.flatnonzero(geom.footprint > 0)
    parent = hp.ring2nest(
        geom.nside_mask, rng_ran.choice(inside_mask, n_ran, replace=True)
    )
    sub = parent.astype(np.int64) * (4**5) + rng_ran.integers(0, 4**5, n_ran)
    ran_ra, ran_dec = hp.pix2ang(geom.nside_mask * (2**5), sub, nest=True, lonlat=True)
    # Shuffle z & tracer_id from data (exact redshift distribution matching DESI LSS randoms!)
    idx_z = rng_ran.integers(0, len(desi_z), n_ran)
    desi_ran = dict(
        ra=ran_ra.astype(np.float64),
        dec=ran_dec.astype(np.float64),
        z=desi_z[idx_z].astype(np.float32),
        w=np.ones(n_ran, dtype=np.float32),
        tracer_id=desi_tid[idx_z].astype(np.int8),
        tracer_names=tracer_names,
    )

    # ---- Deep-field SOM spectroscopic calibrators (sources & lenses) ---- #
    spec_cal_sources = _generate_spec_calibrator(
        sed,
        cfg,
        inj,
        rng_cal,
        is_lens=False,
        n_target=cfg.n_spec_cal_sources,
        z_phot_edges=source_zphot_edges,
    )
    spec_cal_lenses = _generate_spec_calibrator(
        sed,
        cfg,
        inj,
        rng_cal,
        is_lens=True,
        n_target=cfg.n_spec_cal_lenses,
        z_phot_edges=cfg.lens_edges,
    )

    return dict(
        sources=sources,
        lenses=lenses,
        desi_ref=desi_ref,
        desi_ran=desi_ran,
        spec_cal_sources=spec_cal_sources,
        spec_cal_lenses=spec_cal_lenses,
        meta=dict(
            seed=seed,
            injection=inj.name,
            wall_s=float(time.time() - t0),
            over_counts=over_counts,
            n_sources=int(len(src_ra)),
            n_lenses=int(len(lens_ra)),
            n_desi=int(len(desi_ra)),
            source_counts_per_bin=[
                int(np.sum(src_bin == i)) for i in range(cfg.n_source_bins)
            ],
            lens_counts_per_bin=[
                int(np.sum(lens_bin == i)) for i in range(len(cfg.lens_edges) - 1)
            ],
        ),
    )
