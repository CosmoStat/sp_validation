"""Configuration schema for a single UNIONS x SPHEREx 3x2pt forecast.

One YAML file == one forecast. The config fixes the cosmology, the source and
lens tomographic n(z) (by reference to committed tables under data/nz/), which
two-point blocks to include, the scale cuts, which systematics are marginalized
(IA, magnification, baryons, shear calibration, photo-z shifts, galaxy bias),
the external prior, and the Fisher settings.

Pure stdlib + PyYAML (no numpy), so it can be loaded and validated anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Cosmology:
    Omega_m: float = 0.315
    Omega_b: float = 0.0493
    h: float = 0.674
    n_s: float = 0.965
    sigma8: float = 0.811
    w0: float = -1.0
    wa: float = 0.0
    # mu-Sigma modified gravity (CCL MuSigmaMG); 0,0 == GR. mu_0 scales the
    # growth/Poisson source (clustering, GGL), sigma_0 the lensing/Weyl source
    # (shear, GGL). 3x2pt separates them; shear alone cannot.
    mu0: float = 0.0
    sigma0: float = 0.0
    # Total neutrino mass [eV]. 0 == massless (every existing GR/LCDM forecast).
    # Massive neutrinos free-stream and suppress small-scale growth, degenerate
    # with S8; Omega_m is held fixed by subtracting Omega_nu from Omega_c.
    m_nu: float = 0.0
    # "eh_halofit" (June default): Eisenstein-Hu transfer + Halofit, no baryons in
    # P(k). "camb_hmcode": CAMB transfer + HMcode-2020 with baryonic feedback
    # (logT_AGN); then logT_AGN can be a Fisher parameter.
    pk: str = "eh_halofit"
    logT_AGN: float = 7.8

    @property
    def S8(self) -> float:
        return self.sigma8 * (self.Omega_m / 0.30) ** 0.5


@dataclass
class SampleConfig:
    nz_file: str = ""
    # Optional overrides; otherwise taken from the n(z) table itself.
    n_eff_total_arcmin2: float | None = None
    sigma_e_total: float | None = None


@dataclass
class Samples:
    source: SampleConfig = field(default_factory=SampleConfig)
    lens: SampleConfig = field(default_factory=SampleConfig)


@dataclass
class Probes:
    clustering: bool = True  # lens x lens   (pp)
    ggl: bool = True  # lens x source (ps)
    cosmic_shear: bool = True  # source x source (ss)
    clustering_cross: bool = True  # keep lens-bin cross-correlations in clustering


@dataclass
class ScaleCuts:
    # "des_y6_like" | "global_ell" | "k_cut" (per-family: shear ell window,
    # lens probes k_max = ell/chi(z_eff) and an ell floor)
    model: str = "des_y6_like"
    ss_ell_min: float = 300.0
    ss_ell_max: float = 1600.0
    lens_ell_min: float = 20.0
    kmax_pp: float = 0.2  # h/Mpc
    kmax_ps: float = 0.15
    ell_min: float = 30.0
    ell_max: float = 3000.0
    rmin_pp_mpc_h: float = 9.0
    rmin_ps_mpc_h: float = 6.0
    rmin_ss_mpc_h: float = 2.8
    ell_prefactor: float = 3.141592653589793
    # xi_- carries information from higher ell than xi_+ at the same angle, so a
    # small-scale cut that removes a common ell_max sits at a LARGER theta for
    # xi_- than for xi_+. DES-Y3 defines the two cosmic-shear cuts by the first
    # zeros of the relevant Bessel functions (arXiv:2203.07128): theta_min(xi+)
    # = j_{0,1}/ell_max and theta_min(xi-) = j_{4,1}/ell_max, so the xi_- cut is
    # larger by j_{4,1}/j_{0,1} = 7.5883/2.4048 = 3.1555. In the real-space path
    # xi_+ keeps theta_min = rmin_ss/chi and xi_- is scaled by this ratio; a
    # single ell_max harmonic cut cannot represent the asymmetry, so it is part
    # of the real-vs-harmonic cut-translation cost. Set to 1.0 to recover the old
    # single-theta_min behaviour (both shear components cut at the same angle).
    xim_theta_min_ratio: float = 3.155464815215507
    # Real-space forecasting path (src/realspace.py). The same physical R_min
    # values above drive the per-pair angular cut theta_min = R_min / chi(z_eff),
    # so harmonic (ell_max) and real-space (theta_min) paths cut on one R_min.
    realspace_theta_max_arcmin: float = 250.0  # large-scale (upper) angular bound
    realspace_n_theta: int = 24  # log-spaced theta bins before cuts
    # Average the Bessel kernels over theta bins (DES-Y6: 20 bins over 2.5-250').
    # False = June 2026 point-sampled kernels.
    realspace_bin_average: bool = False
    realspace_theta_min_arcmin: float = 2.5
    realspace_ell_min: float = 2.0  # fine ell grid for the Hankel transform
    realspace_ell_max: float = 20000.0
    realspace_n_ell: int = 1024
    # Coarse ell grid on which the (smooth) non-Gaussian SSC/cNG blocks are
    # computed before being interpolated (log-ell, 2D) onto the fine grid above
    # and projected through the Hankel weights. The halo-model NG covariance is
    # smooth in log-ell, so a coarse grid suffices and keeps the cost bounded;
    # the fine grid is reserved for the oscillatory Bessel data-vector transform.
    realspace_ng_n_ell: int = 64


@dataclass
class Systematic:
    enabled: bool = False
    prior_sigma: float | None = None
    amplitude: float = 0.0  # fiducial value (e.g. IA amplitude)


@dataclass
class Systematics:
    intrinsic_alignment: Systematic = field(
        default_factory=lambda: Systematic(True, 1.0, 0.0)
    )
    # Redshift evolution A_IA ((1+z)/(1+z_pivot))^eta; off reproduces June.
    ia_eta: Systematic = field(default_factory=lambda: Systematic(False, 2.89, 0.0))
    magnification: Systematic = field(default_factory=lambda: Systematic(True, 0.2))
    baryons: Systematic = field(default_factory=lambda: Systematic(True, 1.0))
    shear_calibration: Systematic = field(
        default_factory=lambda: Systematic(True, 0.006)
    )
    source_photoz_shift: Systematic = field(default_factory=lambda: Systematic(True))
    lens_photoz_shift: Systematic = field(default_factory=lambda: Systematic(True))
    # Width ("stretch") uncertainty of each lens n(z); n(z) -> n(mean + (z-mean)/(1+s))/(1+s).
    # A prior_sigma entry of 0 means the bin has no such parameter. Off reproduces June.
    lens_photoz_stretch: Systematic = field(
        default_factory=lambda: Systematic(False, 0.06)
    )
    lens_galaxy_bias: Systematic = field(default_factory=lambda: Systematic(True, 0.5))
    lens_nonlinear_bias: Systematic = field(
        default_factory=lambda: Systematic(True, 0.5)
    )


@dataclass
class Covariance:
    # "gaussian": disconnected Gaussian covariance only (block-diagonal in ell).
    # Halo-model non-Gaussian terms (each couples ell bins) can be added:
    #   "gaussian_ssc"     -> + super-sample covariance (disc window, configured area)
    #   "gaussian_cng"     -> + connected (in-survey) trispectrum
    #   "gaussian_ssc_cng" -> + both (the full halo-model covariance)
    model: str = "gaussian"
    # SSC of galaxy fields relative to the local mean density: subtract the
    # (b1+b2)P counter-term (CCL is_number_counts). False = June 2026, which
    # treated galaxy overdensity as matter and overestimated lens-probe SSC.
    ssc_number_counts: bool = False
    # Invert the full covariance in unit-diagonal scaling. False = June 2026's
    # pinv(rcond=1e-12) on the raw matrix, which drops modes when the variances span
    # more than ~1e12. June's own UNIONS 3x2pt is inside that (370/370 kept, same
    # widths); the l>=20 k-cut set-up of the review is not (356/468 kept).
    scaled_inverse: bool = False
    # Number of log-spaced ell nodes for the SSC/cNG blocks (cubic interpolation to the
    # data ells). None = evaluate on every data ell (June).
    ng_n_ell: int | None = None
    n_a: int = 24  # scale-factor samples for the SSC response Tk3D / sigma^2_B
    n_k: int = 64  # log-k samples for the SSC response Tk3D


@dataclass
class Priors:
    external: str = "planck_base_lcdm"  # "none" | "planck_base_lcdm" | "planck_fisher"
    # Gaussian sigmas applied to base parameters for planck_base_lcdm (diagonal prior).
    planck_sigmas: dict[str, float] = field(
        default_factory=lambda: {"S8": 0.013, "Omega_m": 0.007}
    )
    # For "planck_fisher": a full off-diagonal CMB Fisher block from
    # data/external/planck_fisher.json (built by scripts/build_planck_fisher.py).
    # Carries the S8-Omega_m correlation and, in w0waCDM, the geometric w0-wa
    # degeneracy the diagonal prior cannot represent.
    planck_fisher_file: str = "data/external/planck_fisher.json"
    # Flat (top-hat) priors the source analysis samples over, as {param: [min, max]}.
    # Applied as a Gaussian Fisher term with sigma = (max-min)/sqrt(12) (the
    # variance of a uniform distribution) -- the standard Fisher treatment of a
    # top-hat. Used to marginalize the background/shape parameters (h, n_s,
    # Omega_b, m_nu) the source analyses float; see DES-Y6 Table III
    # (arXiv:2601.14559). Independent of `external` (the Planck prior); both add.
    flat_priors: dict[str, list[float]] = field(default_factory=dict)
    # Gaussian priors on Fisher parameters, {param: sigma}.
    gaussian_priors: dict[str, float] = field(default_factory=dict)
    # Priors on derived parameters (Omega_b_h2, Omega_c_h2, ln1e10As): {name: sigma}.
    # Applied through the Jacobian to the Fisher parameters.
    derived_priors: dict[str, float] = field(default_factory=dict)


@dataclass
class FisherCfg:
    parameters: list[str] = field(default_factory=lambda: ["S8", "Omega_m", "w0", "wa"])
    n_ell_bins: int = 18
    z_samples: int = 500


@dataclass
class ForecastConfig:
    name: str = "forecast"
    area_deg2: float = 4900.0
    # Area of the lens sample inside area_deg2 (clustering and GGL); None = same.
    area_lens_deg2: float | None = None
    cosmology: Cosmology = field(default_factory=Cosmology)
    samples: Samples = field(default_factory=Samples)
    probes: Probes = field(default_factory=Probes)
    scale_cuts: ScaleCuts = field(default_factory=ScaleCuts)
    systematics: Systematics = field(default_factory=Systematics)
    covariance: Covariance = field(default_factory=Covariance)
    priors: Priors = field(default_factory=Priors)
    fisher: FisherCfg = field(default_factory=FisherCfg)

    @property
    def source(self) -> SampleConfig:
        return self.samples.source

    @property
    def lens(self) -> SampleConfig:
        return self.samples.lens

    def resolve_paths(self, base: Path) -> None:
        """Make nz_file paths absolute relative to the repository root."""
        for sample in (self.samples.source, self.samples.lens):
            if sample.nz_file and not Path(sample.nz_file).is_absolute():
                sample.nz_file = str((base / sample.nz_file).resolve())


# --------------------------------------------------------------------- loader
def _build(cls: type, data: Any) -> Any:
    """Recursively construct a (possibly nested) dataclass from a dict, keeping
    declared defaults for any missing keys and rejecting unknown keys."""
    if not is_dataclass(cls):
        return data
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(
            f"expected a mapping for {cls.__name__}, got {type(data).__name__}"
        )
    kwargs: dict[str, Any] = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown config key '{key}' for {cls.__name__}")
        ftype = known[key].type
        # Resolve string annotations for nested dataclasses.
        nested = {
            c.__name__: c
            for c in (
                Cosmology,
                SampleConfig,
                Samples,
                Probes,
                ScaleCuts,
                Systematic,
                Systematics,
                Covariance,
                Priors,
                FisherCfg,
            )
        }
        if isinstance(ftype, str) and ftype in nested:
            kwargs[key] = _build(nested[ftype], value)
        elif is_dataclass(ftype):
            kwargs[key] = _build(ftype, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> ForecastConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = _build(ForecastConfig, raw)
    validate(cfg)
    # nz_file paths are relative to the repository root (config lives in configs/).
    cfg.resolve_paths(path.resolve().parent.parent)
    return cfg


def validate(cfg: ForecastConfig) -> None:
    if cfg.area_deg2 <= 0:
        raise ValueError("area_deg2 must be positive")
    if not cfg.source.nz_file or not cfg.lens.nz_file:
        raise ValueError("both source.nz_file and lens.nz_file must be set")
    if cfg.scale_cuts.model not in {"des_y6_like", "global_ell", "k_cut"}:
        raise ValueError(f"unknown scale_cuts.model: {cfg.scale_cuts.model}")
    if cfg.priors.external not in {"none", "planck_base_lcdm", "planck_fisher"}:
        raise ValueError(f"unknown priors.external: {cfg.priors.external}")
    if cfg.covariance.model not in {
        "gaussian",
        "gaussian_ssc",
        "gaussian_cng",
        "gaussian_ssc_cng",
    }:
        raise ValueError(f"unknown covariance.model: {cfg.covariance.model}")
    if not (cfg.probes.clustering or cfg.probes.ggl or cfg.probes.cosmic_shear):
        raise ValueError("at least one probe must be enabled")
    allowed = {
        "S8",
        "Omega_m",
        "w0",
        "wa",
        "mu0",
        "sigma0",
        "m_nu",
        "h",
        "n_s",
        "Omega_b",
        "logT_AGN",
    }
    bad = set(cfg.fisher.parameters) - allowed
    if bad:
        raise ValueError(f"unsupported fisher parameters: {sorted(bad)}")
    bad_fp = set(cfg.priors.flat_priors) - allowed
    if bad_fp:
        raise ValueError(f"unsupported flat_prior parameters: {sorted(bad_fp)}")


if __name__ == "__main__":
    import sys

    c = load_config(sys.argv[1])
    print(
        f"loaded config '{c.name}': area={c.area_deg2} deg^2, prior={c.priors.external}"
    )
    print(f"  source nz: {c.source.nz_file}")
    print(f"  lens   nz: {c.lens.nz_file}")
    print(
        f"  probes: clustering={c.probes.clustering} ggl={c.probes.ggl} shear={c.probes.cosmic_shear}"
    )
    enabled = [k for k, v in vars(c.systematics).items() if v.enabled]
    print(f"  systematics on: {enabled}")
