"""Configuration and controlled systematic-injection registry for the 3x2pt n(z) simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: Lightcone shell nodes: dz=0.02 to z=1.00 (resolving narrow LSx lens bins and DESI BGS/LRG slices),
#: dz=0.05 to z=2.05 (covering high-z UNIONS sources and DESI ELG/QSO).
ZNODES = np.r_[np.arange(0.0, 1.00, 0.02), np.arange(1.00, 2.05001, 0.05)]


@dataclass(frozen=True)
class InjectionSpec:
    """Controlled physical systematic injection parameters.

    Defaults correspond to the uncontaminated baseline simulation.
    """

    name: str
    label: str
    description: str

    # 1. Spectroscopic incompleteness in the SOM deep-field calibration sample
    specz_incompleteness: bool = False
    specz_fail_z0: float = 0.65
    specz_fail_width: float = 0.16
    specz_fail_max: float = 0.88
    specz_red_color_boost: float = 0.65

    # 2. Spatially varying photometric depth & colour zero-point gradients
    zp_gradient_enabled: bool = False
    zp_ns_step: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    zp_grad_amp: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    depth_variation_sigma: float = 0.12
    apply_region_weights: bool = True

    # 3. Unmodelled galaxy-bias evolution b_u(z) inside source & lens bins
    source_bias_z0: float = 1.0
    source_bias_alpha: float = 0.0
    lens_intra_bin_alpha: float = 0.0

    # 4. Physical magnification slopes s = d log10 N / dm (5s - 2 = 2(alpha - 1))
    # Baseline s = 0.4 gives 5s - 2 = 0 (exact match to unions_v2_lsx.yaml).
    lens_mag_slopes: tuple[float, ...] = (0.4, 0.4, 0.4, 0.4, 0.4)
    source_mag_slope: float = 0.4
    ref_mag_slope: float = 0.4

    # 5. Catastrophic photo-z outliers / high-z tails (colour-degenerate population)
    outlier_injection: bool = False
    source_highz_outlier_frac: float = 0.0
    source_lowz_outlier_frac: float = 0.0
    lens_highz_outlier_frac: float = 0.0
    outlier_specz_underrep: float = 0.10  # fraction of degenerate pop present in spec-z

    # Lens photo-z drawn about the true redshift in place of the template fit: the median
    # and the log-scatter of the errors, over 1 + z, and the share of outliers
    lens_photoz_error: tuple[float, float, float] | None = None

    # 6. Blending / redshift-dependent shear-bias coupling m(z) & blend colour pull
    blending_enabled: bool = False
    shear_m_const: float = 0.0
    shear_m_z_slope: float = 0.0
    blend_fraction: float = 0.0
    blend_z_pull: float = 0.0


INJECTIONS: dict[str, InjectionSpec] = {
    "baseline": InjectionSpec(
        name="baseline",
        label="Baseline (clean)",
        description="Uncontaminated correlated lightcone, photometry, SOM + clustering-z, and 3x2pt.",
    ),
    "inj1_specz_incompleteness": InjectionSpec(
        name="inj1_specz_incompleteness",
        label="1. Spec-z incompleteness",
        description=(
            "Red/faint/high-z spectroscopic failure in the SOM calibration sample "
            "(testing whether clustering-z rescues a biased SOM)."
        ),
        specz_incompleteness=True,
        specz_fail_z0=0.62,
        specz_fail_width=0.14,
        specz_fail_max=0.90,
        specz_red_color_boost=0.70,
    ),
    "inj2_depth_zp_gradient": InjectionSpec(
        name="inj2_depth_zp_gradient",
        label="2. Depth & ZP gradients",
        description=(
            "Uncorrected DR9N/DR10S colour zero-point step, large-scale colour gradients, "
            "and enhanced depth variation across the footprint."
        ),
        zp_gradient_enabled=True,
        zp_ns_step=(0.06, 0.045, 0.015, -0.025, -0.045),
        zp_grad_amp=(0.05, 0.04, 0.01, -0.03, -0.04),
        depth_variation_sigma=0.35,
        apply_region_weights=False,
    ),
    "lsx_photoz": InjectionSpec(
        name="lsx_photoz",
        label="LSx-like lens photo-z",
        description=(
            "Baseline with lens photo-z as good as LSx's: median error 0.0105 (1+z) with a "
            "wide tail (84th percentile 0.021), and 0.3% of outliers."
        ),
        lens_photoz_error=(0.0105, 0.7, 0.003),
    ),
    "inj3_bias_evolution": InjectionSpec(
        name="inj3_bias_evolution",
        label="3. Unmodelled b_u(z) evolution",
        description=(
            "Strong galaxy-bias evolution b_u(z) ~ (1+z)^alpha inside wide source and lens bins "
            "(stress-testing clustering-z bias-evolution degeneracy)."
        ),
        source_bias_z0=1.0,
        source_bias_alpha=2.8,
        lens_intra_bin_alpha=2.4,
    ),
    "inj4_magnification": InjectionSpec(
        name="inj4_magnification",
        label="4. Lens & source magnification",
        description=(
            "Strong physical magnification slopes (s_l = 0.78..1.02, s_s = 0.78, s_r = 0.82) "
            "entering both clustering-z (w_ur) and 3x2pt (C_ell^gg, C_ell^gE)."
        ),
        lens_mag_slopes=(0.78, 0.84, 0.90, 0.96, 1.02),
        source_mag_slope=0.78,
        ref_mag_slope=0.82,
    ),
    "inj5_photoz_outliers": InjectionSpec(
        name="inj5_photoz_outliers",
        label="5. Catastrophic photo-z outliers",
        description=(
            "Colour-degenerate high-z outlier tails (7% in low-z sources, 6% in lenses) "
            "underrepresented in deep spec-z calibration."
        ),
        outlier_injection=True,
        source_highz_outlier_frac=0.07,
        source_lowz_outlier_frac=0.04,
        lens_highz_outlier_frac=0.06,
        outlier_specz_underrep=0.10,
    ),
    "inj6_blending_mz_nz": InjectionSpec(
        name="inj6_blending_mz_nz",
        label="6. Blending m(z)-n(z) coupling",
        description=(
            "Redshift-dependent multiplicative shear bias m(z) = -0.008 - 0.048 z "
            "coupled with unrecognized-blend colour/redshift pull."
        ),
        blending_enabled=True,
        shear_m_const=-0.008,
        shear_m_z_slope=-0.048,
        blend_fraction=0.06,
        blend_z_pull=-0.08,
    ),
}


@dataclass
class SimConfig:
    """Full configuration for the end-to-end 3x2pt redshift forward simulation."""

    # Resolution & harmonic binning (matches unions_v2_lsx.yaml)
    nside_sim: int = 2048
    nside_mask: int = 1024
    nside_prop: int = 256
    lmax: int = 2600
    ell_min: int = 10
    ell_max: int = 2000
    n_bands: int = 40

    # Common n(z) grid [first, last, step] matching unions_v2_lsx.yaml
    z_grid: tuple[float, float, float] = (0.005, 3.995, 0.01)

    # Footprint target: ~4,100 deg^2 Northern sky (UNIONS x LSx overlap)
    dec_min: float = 30.0
    dec_max: float = 76.0
    gal_b_min: float = 28.0
    dr10s_dec_split: float = 34.0

    # Fiducial cosmology (exact match to unions_v2_lsx.yaml)
    cosmology: dict[str, float] = field(
        default_factory=lambda: {
            "logA": 3.044,
            "omch2": 0.12057,
            "ombh2": 0.0219961,
            "h": 0.67,
            "n_s": 0.96,
            "HMCode_logT_AGN": 7.7,
            "m_nu": 0.06,
            "A_IA": 0.83,
            "eta_IA": 0.0,
        }
    )

    # UNIONS-like source population (4 bins, matching survey_tomo.json)
    n_source_bins: int = 4
    source_density_total_arcmin2: float = 4.08
    source_sigma_e: tuple[float, ...] = (0.265, 0.262, 0.273, 0.277)
    # Optional subsampling factor for fast unit/dev runs (1.0 = full UNIONS density)
    density_scale: float = 1.0

    # LSx-like lens population (5 bins, matching unions_v2_lsx.yaml)
    lens_edges: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55)
    lens_densities_arcmin2: tuple[float, ...] = (0.0808, 0.1549, 0.1584, 0.1213, 0.0622)
    lens_bias: tuple[float, ...] = (1.05, 1.19, 1.37, 1.35, 1.53)
    # DR9N (region 0), DR10S (region 1) density factors matching unions_v2_lsx.yaml
    lens_region_steps: tuple[tuple[float, float], ...] = (
        (0.9864, 1.1063),
        (1.0063, 0.9515),
        (1.0019, 0.9854),
        (1.0014, 0.9898),
        (1.0012, 0.9916),
    )

    # DESI-like spectroscopic reference sample (per deg^2 over footprint)
    # BGS (0.02-0.40), LRG (0.40-1.00), ELG (1.00-1.60), QSO/high-z (1.60-1.95)
    desi_bgs_deg2: float = 240.0
    desi_lrg_deg2: float = 280.0
    desi_elg_deg2: float = 220.0
    desi_qso_deg2: float = 60.0
    desi_random_factor: int = 5

    # Deep-field spectroscopic calibrator sample for SOM training/assignment
    n_spec_cal_sources: int = 60_000
    n_spec_cal_lenses: int = 40_000

    # SOM calibration settings
    som_side: int = 45
    som_epochs: int = 40
    som_n_draws: int = 400

    # Clustering-z settings
    wz_npatch: int = 64
    wz_rmin_mpch: float = 3.0
    wz_rmax_mpch: float = 24.0
    wz_n_rbins: int = 8
    wz_alpha_prior_mean: float = 0.0
    wz_alpha_prior_sigma: float = 1.0

    # Inference settings (CLOE-JAX + Nautilus)
    scale_cut: str = "first"
    n_live: int = 1500
    n_eff: int = 3000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def build_survey_recipe(
        self,
        *,
        source_nz_path: str | Path,
        lens_nz_path: str | Path,
        source_survey_path: str | Path,
        footprint_path: str | Path,
        lens_randoms_path: str | Path,
        area_deg2: float,
        lens_counts: list[int],
        lens_bias: list[float] | None = None,
        lens_mag_slopes: list[float] | None = None,
        source_dz_sigma: list[float] | None = None,
        lens_dz_sigma: list[float] | None = None,
        region_weights: bool = True,
    ) -> dict[str, Any]:
        """Build a Survey-compatible recipe dict matching papers/tomographic/3x2pt/config/unions_v2_lsx.yaml."""
        n_lens = len(self.lens_bias)
        n_src = self.n_source_bins
        dz_g = lens_dz_sigma or [0.008] * n_lens
        dz_l = source_dz_sigma or [0.024] * n_src
        priors_lenses: dict[str, Any] = {}
        priors_sources: dict[str, Any] = {}
        for i in range(n_lens):
            priors_lenses[f"bias_{i}"] = {"dist": "flat", "min": 0.5, "max": 3.0}
            priors_lenses[f"delta_z_G_{i}"] = {
                "dist": "norm",
                "loc": 0.0,
                "scale": float(dz_g[i]),
            }
            priors_lenses[f"mag_slope_{i}"] = {
                "dist": "norm",
                "loc": 0.4,
                "scale": 0.2,
            }
        for i in range(n_src):
            priors_sources[f"delta_z_L_{i}"] = {
                "dist": "norm",
                "loc": 0.0,
                "scale": float(dz_l[i]),
            }
            priors_sources[f"m_{i}"] = {"dist": "norm", "loc": 0.0, "scale": 0.01}

        # Note: Survey.priors iterates over group entries with .format(i=i), which is
        # a no-op when the key has no {i}; to avoid duplicating per-bin keys, we use
        # explicit per-bin keys in cosmology or keep uniform scales when equal.
        # Cleanest: if all scales match, use template keys; else attach explicit priors
        # via Survey.priors-compatible structure (template keys with average, overridden
        # in chain runner).
        recipe: dict[str, Any] = {
            "nside": self.nside_mask,
            "lmax": self.lmax,
            "bands": {
                "ell_min": self.ell_min,
                "ell_max": self.ell_max,
                "n": self.n_bands,
            },
            "z_grid": list(self.z_grid),
            "sources": {
                "nz": str(source_nz_path),
                "survey": str(source_survey_path),
                "footprint": str(footprint_path),
            },
            "lenses": {
                "count": int(sum(lens_counts)),
                "area_deg2": float(area_deg2),
                "randoms": str(lens_randoms_path),
                "coverage": [
                    min(512, self.nside_mask),
                    min(64, max(16, self.nside_mask // 4)),
                ],
                "nz": str(lens_nz_path),
                "bias": list(lens_bias or self.lens_bias),
                "fractions": [int(c) for c in lens_counts],
                "mag_slope": list(lens_mag_slopes or [0.4] * n_lens),
                "regions": [list(r) for r in self.lens_region_steps],
                "region_weights": bool(region_weights),
            },
            "mock": {
                "nside": self.nside_sim,
                "randoms_per_lens": 5,
            },
            "cosmology": dict(self.cosmology),
            "probe": {
                "engine": "cosmopower_mead2020_feedback",
                "ia_z_pivot": 0.62,
                "magnification": True,
            },
            "priors": {
                "cosmology": {
                    "logA": {"dist": "flat", "min": 1.609, "max": 3.664},
                    "omch2": {"dist": "flat", "min": 0.085, "max": 0.2},
                    "ombh2": {"dist": "norm", "loc": 0.0219961, "scale": 0.00055},
                    "h": {"dist": "flat", "min": 0.4, "max": 0.91},
                    "n_s": {"dist": "norm", "loc": 0.96, "scale": 0.042},
                    "HMCode_logT_AGN": {"dist": "flat", "min": 7.3, "max": 8.5},
                    "A_IA": {"dist": "norm", "loc": 0.83, "scale": 0.78},
                    "eta_IA": {"dist": "flat", "min": -5.0, "max": 5.0},
                },
                "lenses": {
                    "bias_{i}": {"dist": "flat", "min": 0.5, "max": 3.0},
                    "delta_z_G_{i}": {
                        "dist": "norm",
                        "loc": 0.0,
                        "scale": float(np.mean(dz_g)),
                    },
                    "mag_slope_{i}": {"dist": "norm", "loc": 0.4, "scale": 0.2},
                },
                "sources": {
                    "delta_z_L_{i}": {
                        "dist": "norm",
                        "loc": 0.0,
                        "scale": float(np.mean(dz_l)),
                    },
                    "m_{i}": {"dist": "norm", "loc": 0.0, "scale": 0.01},
                },
            },
            "per_bin_priors": {
                "delta_z_G": [float(s) for s in dz_g],
                "delta_z_L": [float(s) for s in dz_l],
            },
            "cuts": {
                "first": {
                    "shear": [300, 1600],
                    "lens_ell_min": 20,
                    "lens_k_max": {"GG": 0.2, "GL": 0.15},
                    "lens_source_pairs": [
                        [0, 0],
                        [0, 1],
                        [0, 2],
                        [0, 3],
                        [1, 1],
                        [1, 2],
                        [1, 3],
                        [2, 2],
                        [2, 3],
                        [3, 2],
                        [3, 3],
                        [4, 3],
                    ],
                },
                "wide": {
                    "shear": [20, 2000],
                    "lens_ell_min": 20,
                    "lens_k_max": {"GG": 0.2, "GL": 0.15},
                    "lens_source_pairs": [
                        [0, 0],
                        [0, 1],
                        [0, 2],
                        [0, 3],
                        [1, 1],
                        [1, 2],
                        [1, 3],
                        [2, 2],
                        [2, 3],
                        [3, 2],
                        [3, 3],
                        [4, 3],
                    ],
                },
            },
        }
        return recipe
