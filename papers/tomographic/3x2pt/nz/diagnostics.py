"""Null, consistency, scale-range, split, and systematic-sensitivity diagnostics for 3x2pt n(z)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from .clustering import (
    JointClusteringMeasurement,
    RawTracerPairs,
    assemble_joint_measurement,
    correlate_tracer,
    jackknife_covariance,
    jackknife_precision,
    make_cosmology,
)
from .combine import (
    JointCombinationResult,
    run_joint_combination,
)
from .schema import ClusteringConfig, CombineConfig, ReferenceTracer
from .som import SomResult


def scale_stability_suite(
    raw_tracers: list[RawTracerPairs],
    som: SomResult | None,
    lens_prior: dict[str, Any] | None,
    z_grid: np.ndarray,
    annuli: dict[str, tuple[float, float]] | None = None,
    *,
    combine_config: CombineConfig | None = None,
    source_mag_c: np.ndarray | None = None,
    lens_mag_c: np.ndarray | None = None,
    lens_bias_prior: np.ndarray | None = None,
    lens_bin_edges: np.ndarray | None = None,
    use_magnification: bool = True,
    r_power: float = -1.0,
    cosmo: Any = None,
) -> dict[str, dict[str, Any]]:
    """Re-integrate raw multi-scale pairs across physical ``r_p`` cuts (zero re-counting!)."""
    if annuli is None:
        annuli = {
            "small_0p45_1p5": (0.45, 1.5),
            "fiducial_1p5_5p0": (1.5, 5.0),
            "mid_2p2_7p5": (2.2, 7.5),
            "large_5p0_16p7": (5.0, 50.0 / 3.0),
        }
    cosmo = make_cosmology(cosmo)
    out: dict[str, dict[str, Any]] = {}
    for label, ann in annuli.items():
        wz = assemble_joint_measurement(
            raw_tracers, z_grid, annulus=ann, r_power=r_power, cosmo=cosmo
        )
        comb = run_joint_combination(
            som,
            lens_prior,
            wz,
            combine_config,
            source_mag_c=source_mag_c,
            lens_mag_c=lens_mag_c,
            lens_bias_prior=lens_bias_prior,
            lens_bin_edges=lens_bin_edges,
            use_magnification=use_magnification,
        )
        out[label] = dict(
            annulus=list(wz.annulus),
            fields=comb.all_fields,
            mean_z=comb.joint_mean_z.tolist(),
            mean_z_std=comb.joint_mean_z_std.tolist(),
            wz_only_mean_z=[
                b["wz_only"]["mean_z"] for b in (comb.lens_bins + comb.source_bins)
            ],
            wz_only_std=[
                b["wz_only"]["mean_z_std"] for b in (comb.lens_bins + comb.source_bins)
            ],
            alpha=[b["alpha_mean"] for b in (comb.lens_bins + comb.source_bins)],
            b0=[b["b0_mean"] for b in (comb.lens_bins + comb.source_bins)],
            chi2=[b["chi2"] for b in (comb.lens_bins + comb.source_bins)],
            dof=[b["dof"] for b in (comb.lens_bins + comb.source_bins)],
        )
    return out


def systematic_prior_sensitivity(
    wz: JointClusteringMeasurement,
    som: SomResult | None,
    lens_prior: dict[str, Any] | None,
    base_config: CombineConfig | None = None,
    *,
    source_mag_c: np.ndarray | None = None,
    lens_mag_c: np.ndarray | None = None,
    lens_bias_prior: np.ndarray | None = None,
    lens_bin_edges: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Quantify sensitivity of calibrated ``<z>`` to magnification and bias-evolution priors."""
    base = base_config or CombineConfig()

    def per_bin(source, lens):
        """Each bin's bias slope free under its own prior, instead of a shared one."""
        return replace(
            base,
            source_bias="per_bin",
            source_alpha_prior=source,
            lens_alpha_prior=lens,
        )

    variants: list[
        tuple[str, CombineConfig, bool, np.ndarray | None, np.ndarray | None]
    ] = [
        ("fiducial", base, True, source_mag_c, lens_mag_c),
        ("no_magnification", base, False, source_mag_c, lens_mag_c),
        (
            "mag_2x",
            base,
            True,
            None if source_mag_c is None else 2.0 * source_mag_c,
            None if lens_mag_c is None else 2.0 * lens_mag_c,
        ),
        (
            "shared_bias_loose",
            replace(
                base, source_bias_amplitude_scatter=0.3, source_bias_slope_scatter=2.0
            ),
            True,
            source_mag_c,
            lens_mag_c,
        ),
        (
            "alpha_fixed_0",
            per_bin((0.0, 0.05), (0.0, 0.05)),
            True,
            source_mag_c,
            lens_mag_c,
        ),
        (
            "alpha_tight_1_0p5",
            per_bin((1.0, 0.5), (0.0, 0.5)),
            True,
            source_mag_c,
            lens_mag_c,
        ),
        (
            "alpha_wide_0_2",
            per_bin((0.0, 2.0), (0.0, 2.0)),
            True,
            source_mag_c,
            lens_mag_c,
        ),
        (
            "alpha_high_2_1",
            per_bin((2.0, 1.0), (1.0, 1.0)),
            True,
            source_mag_c,
            lens_mag_c,
        ),
    ]
    out: dict[str, dict[str, Any]] = {}
    for name, vcfg, use_mag, smc, lmc in variants:
        comb = run_joint_combination(
            som,
            lens_prior,
            wz,
            vcfg,
            source_mag_c=smc,
            lens_mag_c=lmc,
            lens_bias_prior=lens_bias_prior,
            lens_bin_edges=lens_bin_edges,
            use_magnification=use_mag,
        )
        out[name] = dict(
            fields=comb.all_fields,
            mean_z=comb.joint_mean_z.tolist(),
            mean_z_std=comb.joint_mean_z_std.tolist(),
            wz_only_mean_z=[
                b["wz_only"]["mean_z"] for b in (comb.lens_bins + comb.source_bins)
            ],
            wz_only_std=[
                b["wz_only"]["mean_z_std"] for b in (comb.lens_bins + comb.source_bins)
            ],
            alpha=[b["alpha_mean"] for b in (comb.lens_bins + comb.source_bins)],
            chi2=[b["chi2"] for b in (comb.lens_bins + comb.source_bins)],
        )
    return out


def known_answer_tracer_gate(
    ref: ReferenceTracer | dict[str, Any],
    patch_centers: np.ndarray,
    config: ClusteringConfig,
    *,
    cosmo: Any = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Split a reference tracer randomly in half and recover one half's known ``n(z)``."""
    tracer = ReferenceTracer.from_input(ref)
    cosmo = make_cosmology(cosmo)
    rng = np.random.default_rng(seed)
    half = rng.random(len(tracer.z)) < 0.5

    ref_a = ReferenceTracer(
        name=f"{tracer.name}_gate",
        ra=tracer.ra[~half],
        dec=tracer.dec[~half],
        z=tracer.z[~half],
        w=tracer.w[~half],
        ran_ra=tracer.ran_ra,
        ran_dec=tracer.ran_dec,
        ran_z=tracer.ran_z,
        ran_w=tracer.ran_w,
        z_edges=tracer.z_edges,
        mag_c=tracer.mag_c,
    )
    unknown_b = {
        "half": dict(
            ra=tracer.ra[half],
            dec=tracer.dec[half],
            w=tracer.w[half],
            randoms=dict(ra=tracer.ran_ra, dec=tracer.ran_dec, w=tracer.ran_w),
            randoms_group="gate_rand",
        )
    }
    raw = correlate_tracer(ref_a, unknown_b, patch_centers, config, cosmo=cosmo)
    z_grid = np.linspace(0.0, float(tracer.z_edges[-1]) + 0.5, 501)
    wz = assemble_joint_measurement(
        [raw], z_grid, annulus=config.annulus, r_power=config.r_power, cosmo=cosmo
    )
    # Both halves share identical bias b_r, so n(z) = nb / b_r
    b_r_jk = np.sqrt(
        np.clip(wz.w_rr_jk * wz.dz[None, :] / wz.w_mm[None, :], 1e-8, None)
    )
    n_est = wz.nb[0] / wz.b_r
    n_jk = wz.nb_jk[:, 0, :] / b_r_jk
    cov = jackknife_covariance(n_jk)
    prec = jackknife_precision(n_jk, full=n_est)

    z_b, w_b = tracer.z[half], tracer.w[half]
    in_range = (z_b >= tracer.z_edges[0]) & (z_b <= tracer.z_edges[-1])
    truth = np.histogram(z_b[in_range], tracer.z_edges, weights=w_b[in_range])[0]
    truth = truth / max(w_b[in_range].sum(), 1e-30) / wz.dz

    diff = n_est - truth
    chi2_val = float(diff @ prec @ diff)

    def _mean(arr):
        return np.sum(arr * wz.z_mid, axis=-1) / np.sum(arr, axis=-1)

    mean_est = float(_mean(n_est))
    mean_truth = float(_mean(truth))
    mean_err = float(np.sqrt(jackknife_covariance(_mean(n_jk)[:, None])[0, 0]))
    return dict(
        tracer=tracer.name,
        annulus=list(wz.annulus),
        z_mid=wz.z_mid.tolist(),
        n_est=n_est.tolist(),
        n_err=np.sqrt(np.maximum(np.diag(cov), 0.0)).tolist(),
        n_truth=truth.tolist(),
        chi2=chi2_val,
        dof=len(truth),
        mean_z_est=mean_est,
        mean_z_err=mean_err,
        mean_z_truth=mean_truth,
        mean_z_pull=(mean_est - mean_truth) / max(mean_err, 1e-12),
    )


def som_wz_agreement_table(comb: JointCombinationResult) -> list[dict[str, Any]]:
    """Per-bin comparison of prior (SOM / photo-z) vs WZ-only vs combined ``<z>`` and tails."""
    z = comb.z_grid
    rows = []
    for kind, bins in (("lens", comb.lens_bins), ("source", comb.source_bins)):
        for b in bins:
            wzo = b["wz_only"]
            # Low-z and high-z tail fractions (below 10th and above 90th percentile of prior)
            dz = np.diff(z)
            cdf = np.r_[
                0.0, np.cumsum(0.5 * (b["prior_nz"][:-1] + b["prior_nz"][1:]) * dz)
            ]
            cdf /= max(cdf[-1], 1e-30)
            z10 = float(np.interp(0.10, cdf, z))
            z90 = float(np.interp(0.90, cdf, z))
            low_post = float(np.trapezoid(b["posterior_nz"][z <= z10], z[z <= z10]))
            high_post = float(np.trapezoid(b["posterior_nz"][z >= z90], z[z >= z90]))
            diff = wzo["mean_z"] - b["prior_mean_z"] if wzo else float("nan")
            sig_comb = (
                float(np.hypot(wzo["mean_z_std"], b["prior_mean_z_std"]))
                if wzo
                else float("nan")
            )
            rows.append(
                dict(
                    kind=kind,
                    field=b["sample"],
                    prior_mean_z=b["prior_mean_z"],
                    prior_std=b["prior_mean_z_std"],
                    wz_mean_z=wzo["mean_z"] if wzo else float("nan"),
                    wz_std=wzo["mean_z_std"] if wzo else float("nan"),
                    combined_mean_z=b["posterior_mean_z"],
                    combined_std=b["posterior_mean_z_std"],
                    wz_minus_prior=diff,
                    tension_sigma=diff / max(sig_comb, 1e-12)
                    if np.isfinite(diff)
                    else float("nan"),
                    low_tail_shift=low_post - 0.10,
                    high_tail_shift=high_post - 0.10,
                    chi2=b["chi2"],
                    dof=b["dof"],
                    ess=b["ess"],
                )
            )
    return rows
