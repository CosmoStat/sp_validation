"""Config-driven Gaussian Fisher forecast for UNIONS x SPHEREx 3x2pt.

One ForecastConfig (configs/*.yaml) + two committed n(z) tables (data/nz/*.json)
fully specify a forecast. The pyccl angular-power-spectrum + Gaussian-covariance
+ Fisher core is preserved from the original parametric forecaster; what changed
is that the tomographic n(z), galaxy bias, shape noise, scale cuts, systematics
toggles and priors now all come from the config instead of hard-coded ladders.

Requires numpy / scipy / pyccl (the science container). Config and n(z) loading
(config.py, nz.py) are pure-stdlib and can be exercised without the science stack.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyccl as ccl
from nz import NzTable, load_nz

from config import ForecastConfig, load_config

FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2

# Finite-difference steps for the cosmological parameters. h, n_s, Omega_b are
# the "background"/shape parameters DES-Y6 and KiDS marginalize with flat priors
# (Table III of arXiv:2601.14559); floating them is what opens the Omega_m
# degeneracy a fixed-background Fisher artificially collapses.
COSMO_STEPS = {
    "S8": 0.02,
    "Omega_m": 0.01,
    "w0": 0.05,
    "wa": 0.15,
    "mu0": 0.05,
    "sigma0": 0.05,
    "m_nu": 0.02,
    "h": 0.01,
    "n_s": 0.01,
    "Omega_b": 0.002,
    "logT_AGN": 0.1,
}


@dataclass
class TracerSpec:
    name: str
    kind: str  # "lens" | "source"
    tracer: object
    density_arcmin2: float
    noise: float
    z_eff: float
    bias: float = 1.0


@dataclass(frozen=True)
class NuisanceSpec:
    name: str
    kind: str
    prior_sigma: float
    tracer_index: int | None = None
    bin_index: int | None = None


# --------------------------------------------------------------------- cosmology
def build_cosmology(cfg: ForecastConfig, **overrides: float) -> ccl.Cosmology:
    c = cfg.cosmology
    omega_m = overrides.get("Omega_m", c.Omega_m)
    s8 = overrides.get("S8", c.S8)
    w0 = overrides.get("w0", c.w0)
    wa = overrides.get("wa", c.wa)
    mu0 = overrides.get("mu0", c.mu0)
    sigma0 = overrides.get("sigma0", c.sigma0)
    m_nu = overrides.get("m_nu", c.m_nu)
    # Background/shape parameters DES-Y6 marginalizes (flat priors, Table III).
    h = overrides.get("h", c.h)
    n_s = overrides.get("n_s", c.n_s)
    omega_b = overrides.get("Omega_b", c.Omega_b)
    sigma8 = s8 / math.sqrt(omega_m / 0.30)
    # Attach mu-Sigma modified gravity only when departing from GR, so every
    # existing GR forecast is bit-for-bit unchanged. The mu-Sigma model modifies
    # linear growth (mu) and the lensing/Weyl potential (sigma); halofit is left
    # as the (GR-calibrated) nonlinear prescription -- a deliberate small-scale
    # approximation standard in mu-Sigma Fisher forecasts (see DES-Y3 MG).
    mg = None
    if mu0 != 0.0 or sigma0 != 0.0:
        mg = ccl.modified_gravity.MuSigmaMG(mu_0=mu0, sigma_0=sigma0)
    # Massive neutrinos only when m_nu != 0, so massless forecasts stay
    # bit-identical. Omega_m is held fixed by removing Omega_nu from Omega_c
    # (Omega_nu h^2 = m_nu / 93.14 eV). The transfer function is kept at the
    # EH98 fitting formula (which models neutrino free-streaming suppression) for
    # consistency with the rest of the pipeline -- a deliberate approximation
    # vs a Boltzmann transfer, parallel to the halofit choice for mu-Sigma.
    nu_kwargs = {}
    omega_nu = 0.0
    if m_nu != 0.0:
        omega_nu = (m_nu / 93.14) / (h**2)
        # Degenerate hierarchy (three equal species): the standard Fisher-forecast
        # convention, and it imposes no lower bound on m_nu so the central-difference
        # derivative point (m_nu - step) stays valid below the normal-hierarchy floor.
        nu_kwargs = {"m_nu": m_nu, "mass_split": "equal"}
    if c.pk == "camb_hmcode":
        pk_kwargs = dict(
            transfer_function="boltzmann_camb",
            matter_power_spectrum="camb",
            extra_parameters={
                "camb": {
                    "halofit_version": "mead2020_feedback",
                    "HMCode_logT_AGN": overrides.get("logT_AGN", c.logT_AGN),
                }
            },
        )
        if not nu_kwargs:
            nu_kwargs = {"m_nu": 0.0}
    else:
        pk_kwargs = dict(
            transfer_function="eisenstein_hu", matter_power_spectrum="halofit"
        )
    amp = {"sigma8": sigma8} if "A_s" not in overrides else {"A_s": overrides["A_s"]}
    return ccl.Cosmology(
        Omega_c=omega_m - omega_b - omega_nu,
        Omega_b=omega_b,
        h=h,
        n_s=n_s,
        w0=w0,
        wa=wa,
        **amp,
        **pk_kwargs,
        mg_parametrization=mg,
        **nu_kwargs,
    )


def fiducial_params(cfg: ForecastConfig) -> dict[str, float]:
    c = cfg.cosmology
    return {
        "S8": c.S8,
        "Omega_m": c.Omega_m,
        "w0": c.w0,
        "wa": c.wa,
        "mu0": c.mu0,
        "sigma0": c.sigma0,
        "m_nu": c.m_nu,
        "h": c.h,
        "n_s": c.n_s,
        "Omega_b": c.Omega_b,
        "logT_AGN": c.logT_AGN,
    }


# --------------------------------------------------------------------- n(z) utils
def normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.clip(np.asarray(nz, dtype=float), 0.0, None)
    norm = np.trapz(nz, z)
    if norm <= 0:
        raise ValueError("redshift distribution has zero normalization")
    return nz / norm


def shift_nz(z: np.ndarray, nz: np.ndarray, delta_z: float) -> np.ndarray:
    if not delta_z:
        return nz
    shifted = np.interp(z - delta_z, z, nz, left=0.0, right=0.0)
    return normalize_nz(z, shifted)


def stretch_nz(z: np.ndarray, nz: np.ndarray, s: float) -> np.ndarray:
    """Widen the n(z) about its mean by (1+s)."""
    if not s:
        return nz
    m = effective_redshift(z, nz)
    return normalize_nz(
        z, np.interp(m + (z - m) / (1.0 + s), z, nz, left=0.0, right=0.0)
    )


def effective_redshift(z: np.ndarray, nz: np.ndarray) -> float:
    return float(np.trapz(z * nz, z))


def interp_bins(table: NzTable, z: np.ndarray) -> list[np.ndarray]:
    """Interpolate each bin's tabulated n(z) onto the forecast grid (unit area)."""
    tz = np.asarray(table.z, dtype=float)
    out = []
    for b in table.bins:
        nz = np.interp(z, tz, np.asarray(b.nz, dtype=float), left=0.0, right=0.0)
        out.append(normalize_nz(z, nz))
    return out


# --------------------------------------------------------------------- tracers
def make_tracers(
    cosmo: ccl.Cosmology,
    cfg: ForecastConfig,
    src_table: NzTable,
    lens_table: NzTable,
    z: np.ndarray,
    lens_nz0: list[np.ndarray],
    src_nz0: list[np.ndarray],
    lens_z_shifts: list[float] | None = None,
    source_z_shifts: list[float] | None = None,
    ia_amp: float = 0.0,
    ia_eta: float = 0.0,
    lens_mag_amps: list[float] | None = None,
    lens_stretches: list[float] | None = None,
) -> list[TracerSpec]:
    n_lens = len(lens_table.bins)
    n_src = len(src_table.bins)
    lens_z_shifts = lens_z_shifts or [0.0] * n_lens
    source_z_shifts = source_z_shifts or [0.0] * n_src
    lens_mag_amps = lens_mag_amps or [0.0] * n_lens
    lens_stretches = lens_stretches or [0.0] * n_lens

    lens_n_eff = cfg.lens.n_eff_total_arcmin2 or lens_table.n_eff_total_arcmin2
    src_n_eff = cfg.source.n_eff_total_arcmin2 or src_table.n_eff_total_arcmin2

    tracers: list[TracerSpec] = []

    for i, b in enumerate(lens_table.bins):
        nz = stretch_nz(
            z, shift_nz(z, lens_nz0[i], lens_z_shifts[i]), lens_stretches[i]
        )
        density = max(lens_n_eff * b.frac, 1.0e-6)
        bias = np.full_like(z, float(b.bias))
        mag_bias = None
        if lens_mag_amps[i]:
            # s = 0.4 gives zero magnification response in the CCL convention.
            mag_bias = (z, np.full_like(z, 0.4 + 0.2 * lens_mag_amps[i]))
        tracer = ccl.NumberCountsTracer(
            cosmo, has_rsd=False, dndz=(z, nz), bias=(z, bias), mag_bias=mag_bias
        )
        tracers.append(
            TracerSpec(
                name=b.name,
                kind="lens",
                tracer=tracer,
                density_arcmin2=density,
                noise=1.0 / (density * ARCMIN2_PER_SR),
                z_eff=effective_redshift(z, nz),
                bias=float(b.bias),
            )
        )

    for i, b in enumerate(src_table.bins):
        nz = shift_nz(z, src_nz0[i], source_z_shifts[i])
        density = max(src_n_eff * b.frac, 1.0e-6)
        sigma_e = float(b.sigma_e)
        ia_bias = (z, ia_amp * ((1.0 + z) / 1.62) ** ia_eta) if ia_amp else None
        tracer = ccl.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=ia_bias)
        tracers.append(
            TracerSpec(
                name=b.name,
                kind="source",
                tracer=tracer,
                density_arcmin2=density,
                noise=sigma_e**2 / (density * ARCMIN2_PER_SR),
                z_eff=effective_redshift(z, nz),
            )
        )

    return tracers


# --------------------------------------------------------------------- pairs / Cls
def data_pairs(tracers: list[TracerSpec], cfg: ForecastConfig) -> list[tuple[int, int]]:
    p = cfg.probes
    pairs: list[tuple[int, int]] = []
    n = len(tracers)
    for i in range(n):
        for j in range(i, n):
            kinds = {tracers[i].kind, tracers[j].kind}
            if kinds == {"lens"} and p.clustering and (i == j or p.clustering_cross):
                pairs.append((i, j))
            elif kinds == {"source"} and p.cosmic_shear:
                pairs.append((i, j))
            elif kinds == {"lens", "source"} and p.ggl:
                pairs.append((i, j))
    return pairs


def compute_cls(cosmo, tracers, ells) -> dict[tuple[int, int], np.ndarray]:
    cls: dict[tuple[int, int], np.ndarray] = {}
    n = len(tracers)
    for i in range(n):
        for j in range(i, n):
            cls[(i, j)] = ccl.angular_cl(
                cosmo, tracers[i].tracer, tracers[j].tracer, ells
            )
    return cls


def cl_lookup(cls, i, j, k) -> float:
    return float(cls[(i, j)][k]) if i <= j else float(cls[(j, i)][k])


def pair_probe_type(tracers, pair) -> str:
    kinds = {tracers[pair[0]].kind, tracers[pair[1]].kind}
    if kinds == {"lens"}:
        return "pp"
    if kinds == {"source"}:
        return "ss"
    return "ps"


def pair_scale_redshift(tracers, pair) -> float:
    i, j = pair
    family = pair_probe_type(tracers, pair)
    if family == "ps":
        lens_index = i if tracers[i].kind == "lens" else j
        return tracers[lens_index].z_eff
    if family == "ss":
        return 0.5 * min(tracers[i].z_eff, tracers[j].z_eff)
    return min(tracers[i].z_eff, tracers[j].z_eff)


def pair_ell_max(cosmo, cfg, tracers, pair) -> float:
    sc = cfg.scale_cuts
    if sc.model == "global_ell":
        return float(sc.ell_max)
    family = pair_probe_type(tracers, pair)
    if sc.model == "k_cut":
        if family == "ss":
            return float(sc.ss_ell_max)
        kmax = sc.kmax_pp if family == "pp" else sc.kmax_ps
        lens_i = min(pair, key=lambda t: (tracers[t].kind != "lens", tracers[t].z_eff))
        chi = (
            ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + tracers[lens_i].z_eff))
            * cfg.cosmology.h
        )
        return max(min(float(sc.ell_max), kmax * chi - 0.5), sc.lens_ell_min)
    rmin = {"pp": sc.rmin_pp_mpc_h, "ps": sc.rmin_ps_mpc_h, "ss": sc.rmin_ss_mpc_h}[
        family
    ]
    z_scale = max(pair_scale_redshift(tracers, pair), 0.01)
    chi_mpc_h = (
        ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_scale)) * cfg.cosmology.h
    )
    ell_max = sc.ell_prefactor * chi_mpc_h / rmin
    return min(float(sc.ell_max), max(float(sc.ell_min), ell_max))


def pair_ell_masks(
    cosmo, cfg, tracers, pairs, ells
) -> dict[tuple[int, int], np.ndarray]:
    sc = cfg.scale_cuts

    def floor(pair):
        if sc.model != "k_cut":
            return float(sc.ell_min)
        return float(
            sc.ss_ell_min if pair_probe_type(tracers, pair) == "ss" else sc.lens_ell_min
        )

    return {
        pair: (ells >= floor(pair)) & (ells <= pair_ell_max(cosmo, cfg, tracers, pair))
        for pair in pairs
    }


# --------------------------------------------------------------------- nuisances
def tracer_ordinals(tracers) -> dict[int, int]:
    ordinals: dict[int, int] = {}
    counts = {"lens": 0, "source": 0}
    for idx, tr in enumerate(tracers):
        counts[tr.kind] += 1
        ordinals[idx] = counts[tr.kind] - 1
    return ordinals


def prior_for_bin(sigma, b):
    """A scalar prior, or a per-bin list."""
    return sigma[b] if isinstance(sigma, (list, tuple)) else sigma


def nuisance_specs(
    cfg: ForecastConfig, tracers, src_table: NzTable, lens_table: NzTable
) -> list[NuisanceSpec]:
    s = cfg.systematics
    ordinals = tracer_ordinals(tracers)
    specs: list[NuisanceSpec] = []
    for idx, tr in enumerate(tracers):
        b = ordinals[idx]
        if tr.kind == "lens":
            if s.lens_photoz_shift.enabled:
                sigma = prior_for_bin(s.lens_photoz_shift.prior_sigma, b)
                if sigma is None:
                    sigma = lens_table.bins[b].dz_prior_sigma or 0.01
                if sigma > 0:
                    specs.append(
                        NuisanceSpec(f"lens_dz_{b + 1}", "lens_dz", sigma, idx, b)
                    )
            if s.lens_photoz_stretch.enabled:
                sigma = prior_for_bin(s.lens_photoz_stretch.prior_sigma, b)
                if sigma > 0:
                    specs.append(
                        NuisanceSpec(
                            f"lens_stretch_{b + 1}", "lens_stretch", sigma, idx, b
                        )
                    )
            if s.lens_galaxy_bias.enabled:
                specs.append(
                    NuisanceSpec(
                        f"lens_bias_{b + 1}",
                        "lens_bias",
                        prior_for_bin(s.lens_galaxy_bias.prior_sigma, b),
                        idx,
                        b,
                    )
                )
            if s.lens_nonlinear_bias.enabled:
                specs.append(
                    NuisanceSpec(
                        f"lens_nl_bias_{b + 1}",
                        "lens_nl_bias",
                        s.lens_nonlinear_bias.prior_sigma,
                        idx,
                        b,
                    )
                )
            if s.magnification.enabled:
                specs.append(
                    NuisanceSpec(
                        f"lens_mag_{b + 1}",
                        "lens_mag",
                        prior_for_bin(s.magnification.prior_sigma, b),
                        idx,
                        b,
                    )
                )
        else:
            if s.source_photoz_shift.enabled:
                sigma = prior_for_bin(s.source_photoz_shift.prior_sigma, b)
                if sigma is None:
                    sigma = src_table.bins[b].mean_z_prior_sigma or 0.01
                specs.append(
                    NuisanceSpec(f"source_dz_{b + 1}", "source_dz", sigma, idx, b)
                )
            if s.shear_calibration.enabled:
                specs.append(
                    NuisanceSpec(
                        f"source_m_{b + 1}",
                        "source_m",
                        prior_for_bin(s.shear_calibration.prior_sigma, b),
                        idx,
                        b,
                    )
                )
    if s.intrinsic_alignment.enabled:
        specs.append(NuisanceSpec("ia_a1", "ia_a1", s.intrinsic_alignment.prior_sigma))
        if s.ia_eta.enabled:
            specs.append(NuisanceSpec("ia_eta", "ia_eta", s.ia_eta.prior_sigma))
    if s.baryons.enabled:
        specs.append(
            NuisanceSpec("baryon_response", "baryon_response", s.baryons.prior_sigma)
        )
    return specs


def nuisance_step(spec: NuisanceSpec) -> float:
    if spec.kind in {"lens_dz", "source_dz"}:
        return max(spec.prior_sigma * 0.5, 0.001)
    if spec.kind == "lens_stretch":
        return 0.03
    if spec.kind == "ia_a1":
        return 0.5
    if spec.kind == "ia_eta":
        return 0.3
    if spec.kind == "lens_mag":
        return 0.5
    return 0.02


def multiplicative_derivative(fid_cls, pairs, spec):
    deriv = {}
    for pair in pairs:
        count = int(pair[0] == spec.tracer_index) + int(pair[1] == spec.tracer_index)
        deriv[pair] = count * fid_cls[pair] if count else np.zeros_like(fid_cls[pair])
    return deriv


def lens_nonlinear_bias_derivative(fid_cls, pairs, spec, ells):
    deriv = {}
    w = (ells / 800.0) ** 2 / (1.0 + (ells / 800.0) ** 2)
    for pair in pairs:
        count = int(pair[0] == spec.tracer_index) + int(pair[1] == spec.tracer_index)
        deriv[pair] = (
            count * w * fid_cls[pair] if count else np.zeros_like(fid_cls[pair])
        )
    return deriv


def baryon_derivative(fid_cls, pairs, tracers, ells):
    deriv = {}
    w = (ells / 700.0) ** 2 / (1.0 + (ells / 700.0) ** 2)
    for pair in pairs:
        src = int(tracers[pair[0]].kind == "source") + int(
            tracers[pair[1]].kind == "source"
        )
        deriv[pair] = (
            -0.08 * src * w * fid_cls[pair] if src else np.zeros_like(fid_cls[pair])
        )
    return deriv


def finite_difference_nuisance_derivative(
    cosmo, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ells, pairs, spec
):
    n_lens = len(lens_table.bins)
    n_src = len(src_table.bins)
    step = nuisance_step(spec)
    kw_plus: dict[str, object] = {}
    kw_minus: dict[str, object] = {}
    if spec.kind == "lens_dz":
        plus = [0.0] * n_lens
        minus = [0.0] * n_lens
        plus[spec.bin_index] = step
        minus[spec.bin_index] = -step
        kw_plus["lens_z_shifts"] = plus
        kw_minus["lens_z_shifts"] = minus
    elif spec.kind == "lens_stretch":
        plus = [0.0] * n_lens
        minus = [0.0] * n_lens
        plus[spec.bin_index] = step
        minus[spec.bin_index] = -step
        kw_plus["lens_stretches"] = plus
        kw_minus["lens_stretches"] = minus
    elif spec.kind == "source_dz":
        plus = [0.0] * n_src
        minus = [0.0] * n_src
        plus[spec.bin_index] = step
        minus[spec.bin_index] = -step
        kw_plus["source_z_shifts"] = plus
        kw_minus["source_z_shifts"] = minus
    elif spec.kind == "ia_a1":
        a0 = cfg.systematics.intrinsic_alignment.amplitude
        eta0 = cfg.systematics.ia_eta.amplitude
        kw_plus.update(ia_amp=a0 + step, ia_eta=eta0)
        kw_minus.update(ia_amp=a0 - step, ia_eta=eta0)
    elif spec.kind == "ia_eta":
        a0 = cfg.systematics.intrinsic_alignment.amplitude
        eta0 = cfg.systematics.ia_eta.amplitude
        kw_plus.update(ia_amp=a0, ia_eta=eta0 + step)
        kw_minus.update(ia_amp=a0, ia_eta=eta0 - step)
    elif spec.kind == "lens_mag":
        plus = [0.0] * n_lens
        minus = [0.0] * n_lens
        plus[spec.bin_index] = step
        minus[spec.bin_index] = -step
        kw_plus["lens_mag_amps"] = plus
        kw_minus["lens_mag_amps"] = minus
    else:
        raise ValueError(f"finite difference not implemented for {spec.kind}")

    fid_ia = dict(
        ia_amp=cfg.systematics.intrinsic_alignment.amplitude
        if cfg.systematics.intrinsic_alignment.enabled
        else 0.0,
        ia_eta=cfg.systematics.ia_eta.amplitude,
    )
    kw_plus = {**fid_ia, **kw_plus}
    kw_minus = {**fid_ia, **kw_minus}
    tr_plus = make_tracers(
        cosmo, cfg, src_table, lens_table, z, lens_nz0, src_nz0, **kw_plus
    )
    tr_minus = make_tracers(
        cosmo, cfg, src_table, lens_table, z, lens_nz0, src_nz0, **kw_minus
    )
    cls_plus = compute_cls(cosmo, tr_plus, ells)
    cls_minus = compute_cls(cosmo, tr_minus, ells)
    return {pair: (cls_plus[pair] - cls_minus[pair]) / (2.0 * step) for pair in pairs}


def nuisance_derivatives(
    cosmo,
    cfg,
    src_table,
    lens_table,
    z,
    lens_nz0,
    src_nz0,
    ells,
    tracers,
    pairs,
    fid_cls,
    specs,
):
    derivs = {}
    for spec in specs:
        if spec.kind in {"source_m", "lens_bias"}:
            derivs[spec.name] = multiplicative_derivative(fid_cls, pairs, spec)
        elif spec.kind == "lens_nl_bias":
            derivs[spec.name] = lens_nonlinear_bias_derivative(
                fid_cls, pairs, spec, ells
            )
        elif spec.kind == "baryon_response":
            derivs[spec.name] = baryon_derivative(fid_cls, pairs, tracers, ells)
        else:
            derivs[spec.name] = finite_difference_nuisance_derivative(
                cosmo,
                cfg,
                src_table,
                lens_table,
                z,
                lens_nz0,
                src_nz0,
                ells,
                pairs,
                spec,
            )
    return derivs


def derived_values(cfg: ForecastConfig, p: dict[str, float]) -> dict[str, float]:
    """Omega_b h^2, Omega_c h^2 and ln(1e10 A_s) at Fisher point `p`."""
    c = cfg.cosmology
    onuh2 = p["m_nu"] / 93.14
    # CCL's analytic transfer functions need sigma8, so the A_s reference uses CAMB.
    ref_cfg = replace(cfg, cosmology=replace(c, pk="camb_hmcode"))
    ref = build_cosmology(ref_cfg, **{**p, "A_s": 2.1e-9})
    s8 = p["S8"] / math.sqrt(p["Omega_m"] / 0.30)
    ln_as = math.log(21.0) + 2.0 * math.log(s8 / float(ccl.sigma8(ref)))
    return {
        "Omega_b_h2": p["Omega_b"] * p["h"] ** 2,
        "Omega_c_h2": (p["Omega_m"] - p["Omega_b"]) * p["h"] ** 2 - onuh2,
        "ln1e10As": ln_as,
    }


def derived_prior_fisher(cfg: ForecastConfig, params: list[str]) -> np.ndarray:
    """Gaussian priors on derived parameters, mapped to the Fisher basis by J^T J."""
    fp = fiducial_params(cfg)
    names = list(cfg.priors.derived_priors)
    J = np.zeros((len(names), len(params)))
    for j, p in enumerate(params):
        if p == "logT_AGN":
            continue
        st = COSMO_STEPS[p]
        hi = derived_values(cfg, {**fp, p: fp[p] + st})
        lo = derived_values(cfg, {**fp, p: fp[p] - st})
        for i, n in enumerate(names):
            J[i, j] = (hi[n] - lo[n]) / (2 * st)
    w = np.array([1.0 / cfg.priors.derived_priors[n] ** 2 for n in names])
    return J.T @ (w[:, None] * J)


def prior_fisher(cfg: ForecastConfig, params: list[str]) -> np.ndarray:
    n = len(params)
    fisher = np.zeros((n, n))
    # Flat (top-hat) priors the source analysis samples its parameters over
    # (e.g. DES-Y6 Table III). A uniform prior of width W has variance W^2/12, so
    # the standard Fisher treatment of a top-hat adds 1/sigma^2 = 12/W^2 to the
    # diagonal. This bounds the otherwise-degenerate background directions (h,
    # n_s, Omega_b, m_nu) that the data alone leaves unconstrained (dashes in
    # arXiv:2601.14559 Table IV) -- without it, marginalizing them would make the
    # Fisher singular instead of opening the Omega_m degeneracy realistically.
    for param, rng in cfg.priors.flat_priors.items():
        if param in params:
            width = float(rng[1]) - float(rng[0])
            if width > 0:
                idx = params.index(param)
                fisher[idx, idx] += 12.0 / width**2
    for param, sigma in cfg.priors.gaussian_priors.items():
        if param in params:
            idx = params.index(param)
            fisher[idx, idx] += 1.0 / sigma**2
    if cfg.priors.derived_priors:
        fisher = fisher + derived_prior_fisher(cfg, params)
    if cfg.priors.external == "none":
        return fisher
    if cfg.priors.external == "planck_fisher":
        return _planck_fisher_block(cfg, params, fisher)
    # diagonal "planck_base_lcdm"
    for param, sigma in cfg.priors.planck_sigmas.items():
        if param in params:
            idx = params.index(param)
            fisher[idx, idx] += 1.0 / sigma**2
    return fisher


def _planck_fisher_block(
    cfg: ForecastConfig, params: list[str], fisher: np.ndarray
) -> np.ndarray:
    """Add the off-diagonal CMB Fisher block from data/external/planck_fisher.json.

    Picks the w0wa block when w0/wa are among the varied params (carrying the
    geometric w0-wa degeneracy), else the LambdaCDM {S8, Omega_m} block. Only the
    block's own parameters are touched; everything else (mu0, sigma0, m_nu) gets
    no CMB prior -- the diagonal {S8,Omega_m} Planck prior carries no information
    on them either, and the calibrated CMB Fisher was built in a GR+w0wa basis.
    """
    import json
    from pathlib import Path

    path = Path(cfg.priors.planck_fisher_file)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    data = json.loads(path.read_text())
    use_w0wa = ("w0" in params) or ("wa" in params)
    block = data["w0wa"] if use_w0wa else data["lcdm"]
    basis = block["basis"]
    F = np.asarray(block["fisher"], dtype=float)
    idx = {p: params.index(p) for p in basis if p in params}
    for a, pa in enumerate(basis):
        if pa not in idx:
            continue
        for b, pb in enumerate(basis):
            if pb not in idx:
                continue
            fisher[idx[pa], idx[pb]] += F[a, b]
    return fisher


# --------------------------------------------------------------------- covariance
def pair_fsky(cfg: ForecastConfig, tracers, pa, pb) -> float:
    """f_sky for Cov(pa, pb): with the lens area nested in the source area,
    A_overlap / (A_a A_b) -> 1/max(A); pairs without lenses use the full area."""

    def area(p):
        has_lens = any(tracers[t].kind == "lens" for t in p)
        return (
            cfg.area_lens_deg2 if (has_lens and cfg.area_lens_deg2) else cfg.area_deg2
        )

    return max(area(pa), area(pb)) / FULL_SKY_DEG2


def total_signal_matrix(fid_cls, tracers, k: int) -> np.ndarray:
    """Tracer x tracer matrix of fiducial C_ell at band k, plus shot/shape noise."""
    n = len(tracers)
    ctot = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            v = cl_lookup(fid_cls, i, j, k)
            ctot[i, j] = v
            ctot[j, i] = v
    for i, tr in enumerate(tracers):
        ctot[i, i] += tr.noise
    return ctot


def invert_cov(cov: np.ndarray, scaled: bool, rcond: float) -> np.ndarray:
    """Inverse of the data covariance. `scaled` normalises to unit diagonal first
    so small-amplitude (shear) modes are not truncated next to clustering ones."""
    if not scaled:
        return np.linalg.pinv(cov, rcond=rcond)
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    return np.linalg.inv(corr) / np.outer(d, d)


def build_fisher_gaussian(
    fid_cls, tracers, pairs, pair_masks, ells, delta_ell, cfg, derivs, all_params
):
    """Disconnected Gaussian covariance, block-diagonal in ell (one inversion per band)."""
    fisher = np.zeros((len(all_params), len(all_params)))
    n_data_points = 0
    used_ells: list[float] = []
    for k, ell in enumerate(ells):
        active = [p for p in pairs if pair_masks[p][k]]
        if not active:
            continue
        n_data_points += len(active)
        used_ells.append(float(ell))
        ctot = total_signal_matrix(fid_cls, tracers, k)
        prefactor = (2.0 * ell + 1.0) * delta_ell[k]
        cov = np.zeros((len(active), len(active)))
        for a, (i, j) in enumerate(active):
            for b, (m, n) in enumerate(active):
                cov[a, b] = (ctot[i, m] * ctot[j, n] + ctot[i, n] * ctot[j, m]) / (
                    prefactor * pair_fsky(cfg, tracers, (i, j), (m, n))
                )
        inv_cov = invert_cov(cov, cfg.covariance.scaled_inverse, 1.0e-10)
        dvecs = [np.array([derivs[p][pair][k] for pair in active]) for p in all_params]
        for a in range(len(all_params)):
            for b in range(len(all_params)):
                fisher[a, b] += float(dvecs[a] @ inv_cov @ dvecs[b])
    return fisher, n_data_points, used_ells


def halo_model(cosmo, cfg: ForecastConfig, zmax: float):
    """Tinker10 mass function + bias, Duffy08-concentration NFW profile, and the
    a/k grids for the response Tk3D objects."""
    md = ccl.halos.MassDef200m
    conc = ccl.halos.ConcentrationDuffy08(mass_def=md)
    nfw = ccl.halos.HaloProfileNFW(mass_def=md, concentration=conc)
    mf = ccl.halos.MassFuncTinker10(mass_def=md)
    hb = ccl.halos.HaloBiasTinker10(mass_def=md)
    hmc = ccl.halos.HMCalculator(mass_function=mf, halo_bias=hb, mass_def=md)
    a_arr = np.linspace(1.0 / (1.0 + zmax), 1.0, cfg.covariance.n_a)
    lk_arr = np.log(np.geomspace(1.0e-3, 30.0, cfg.covariance.n_k))
    return hmc, nfw, a_arr, lk_arr


def _ssc_block(cosmo, t1, t2, t3, t4, ells, tk_ssc, a_arr, sigma2_b, f_sky):
    """One super-sample covariance block, with the same per-method robustness as
    _cng_block: the SSC Limber integral can diverge for some pairs / ell ranges
    under one integrator ('qag_quad') but converge under the other ('spline'), so
    try one then the other and raise only if both fail."""
    last = None
    for method in ("qag_quad", "spline"):
        try:
            return np.asarray(
                ccl.angular_cl_cov_SSC(
                    cosmo,
                    t1,
                    t2,
                    ell=ells,
                    t_of_kk_a=tk_ssc,
                    tracer3=t3,
                    tracer4=t4,
                    sigma2_B=(a_arr, sigma2_b),
                    fsky=f_sky,
                    integration_method=method,
                ),
                dtype=float,
            )
        except ccl.errors.CCLError as exc:
            last = exc
    raise last


def _cng_block(cosmo, t1, t2, t3, t4, ells, tk_cng, f_sky):
    """One connected-trispectrum covariance block. Neither Limber integrator is
    universal — shear-shear blocks converge with 'spline', clustering/GGL blocks
    with 'qag_quad' — so try one then the other and raise only if both fail."""
    last = None
    for method in ("spline", "qag_quad"):
        try:
            return np.asarray(
                ccl.angular_cl_cov_cNG(
                    cosmo,
                    t1,
                    t2,
                    ell=ells,
                    t_of_kk_a=tk_cng,
                    tracer3=t3,
                    tracer4=t4,
                    fsky=f_sky,
                    integration_method=method,
                ),
                dtype=float,
            )
        except ccl.errors.CCLError as exc:
            last = exc
    raise last


def nongaussian_blocks(
    cosmo, cfg, tracers, pairs, ells, f_sky, zmax, want_ssc, want_cng
):
    """Non-Gaussian covariance per (pair, pair') block as an n_ell x n_ell matrix:
    the super-sample (SSC) and/or connected-trispectrum (cNG) halo-model terms.
    Galaxy bias enters through each tracer kernel (matter-response approximation).
    Both couple ell bins."""
    hmc, nfw, a_arr, lk_arr = halo_model(cosmo, cfg, zmax)
    tk_ssc = sigma2_b = tk_cng = None
    counts_tk: dict = {}
    if want_ssc:
        tk_ssc = ccl.halos.halomod_Tk3D_SSC(
            cosmo, hmc, prof=nfw, a_arr=a_arr, lk_arr=lk_arr
        )
        sigma2_b = ccl.sigma2_B_disc(cosmo, a_arr=a_arr, fsky=f_sky)
    if want_cng:
        tk_cng = ccl.halos.halomod_Tk3D_cNG(
            cosmo, hmc, prof=nfw, a_arr=a_arr, lk_arr=lk_arr
        )
    if want_ssc and cfg.covariance.ssc_number_counts:
        # One response per (lens?, lens?, lens?, lens?) pattern, at the mean lens
        # bias b; the tracers already carry the bias, so b^n is divided out below.
        import itertools

        bbar = float(np.mean([t.bias for t in tracers if t.kind == "lens"] or [1.0]))
        for pat in itertools.product((False, True), repeat=4):
            counts_tk[pat] = (
                ccl.halos.halomod_Tk3D_SSC_linear_bias(
                    cosmo,
                    hmc,
                    prof=nfw,
                    a_arr=a_arr,
                    lk_arr=lk_arr,
                    bias1=bbar if pat[0] else 1.0,
                    bias2=bbar if pat[1] else 1.0,
                    bias3=bbar if pat[2] else 1.0,
                    bias4=bbar if pat[3] else 1.0,
                    is_number_counts1=pat[0],
                    is_number_counts2=pat[1],
                    is_number_counts3=pat[2],
                    is_number_counts4=pat[3],
                ),
                bbar ** sum(pat),
            )
    n_ell = len(ells)
    blocks: dict[tuple[int, int], np.ndarray] = {}
    for a_idx in range(len(pairs)):
        i, j = pairs[a_idx]
        for b_idx in range(a_idx, len(pairs)):
            k, m_idx = pairs[b_idx]
            t1, t2, t3, t4 = (
                tracers[i].tracer,
                tracers[j].tracer,
                tracers[k].tracer,
                tracers[m_idx].tracer,
            )
            m = np.zeros((n_ell, n_ell))
            if want_ssc:
                tk_use, scale = tk_ssc, 1.0
                if counts_tk:
                    tk_use, scale = counts_tk[
                        tuple(tracers[q].kind == "lens" for q in (i, j, k, m_idx))
                    ]
                m = (
                    m
                    + _ssc_block(
                        cosmo, t1, t2, t3, t4, ells, tk_use, a_arr, sigma2_b, f_sky
                    )
                    / scale
                )
            if want_cng:
                m = m + _cng_block(cosmo, t1, t2, t3, t4, ells, tk_cng, f_sky)
            blocks[(a_idx, b_idx)] = m
            if b_idx != a_idx:
                blocks[(b_idx, a_idx)] = m.T
    return blocks


def build_fisher_nongaussian(
    cosmo,
    cfg,
    fid_cls,
    tracers,
    pairs,
    pair_masks,
    ells,
    delta_ell,
    f_sky,
    derivs,
    all_params,
    zmax,
    want_ssc,
    want_cng,
):
    """Gaussian + non-Gaussian (SSC and/or cNG) covariance. The non-Gaussian terms
    couple different ell bins, so the whole data vector is assembled and the full
    covariance is inverted once."""
    n_node = cfg.covariance.ng_n_ell
    if n_node:
        from scipy.interpolate import RectBivariateSpline

        nodes = np.geomspace(ells[0], ells[-1], n_node)
        coarse = nongaussian_blocks(
            cosmo, cfg, tracers, pairs, nodes, f_sky, zmax, want_ssc, want_cng
        )
        blocks = {
            k: RectBivariateSpline(np.log(nodes), np.log(nodes), m)(
                np.log(ells), np.log(ells)
            )
            for k, m in coarse.items()
        }
    else:
        blocks = nongaussian_blocks(
            cosmo, cfg, tracers, pairs, ells, f_sky, zmax, want_ssc, want_cng
        )
    entries = [
        (p_idx, k)
        for p_idx, pair in enumerate(pairs)
        for k in range(len(ells))
        if pair_masks[pair][k]
    ]
    n = len(entries)
    ctot = [total_signal_matrix(fid_cls, tracers, k) for k in range(len(ells))]
    cov = np.zeros((n, n))
    for a, (pa, ka) in enumerate(entries):
        ia, ja = pairs[pa]
        for b, (pb, kb) in enumerate(entries):
            val = blocks[(pa, pb)][ka, kb]
            if ka == kb:
                ib, jb = pairs[pb]
                pref = (
                    (2.0 * ells[ka] + 1.0)
                    * delta_ell[ka]
                    * pair_fsky(cfg, tracers, (ia, ja), (ib, jb))
                )
                cmat = ctot[ka]
                val += (
                    cmat[ia, ib] * cmat[ja, jb] + cmat[ia, jb] * cmat[ja, ib]
                ) / pref
            cov[a, b] = val
    inv_cov = invert_cov(cov, cfg.covariance.scaled_inverse, 1.0e-12)
    dvecs = [
        np.array([derivs[p][pairs[pa]][ka] for (pa, ka) in entries]) for p in all_params
    ]
    fisher = np.zeros((len(all_params), len(all_params)))
    for a in range(len(all_params)):
        for b in range(len(all_params)):
            fisher[a, b] = float(dvecs[a] @ inv_cov @ dvecs[b])
    used_ells = sorted({float(ells[k]) for (_, k) in entries})
    return fisher, n, used_ells


# --------------------------------------------------------------------- main driver
def run_forecast(cfg: ForecastConfig) -> dict:
    f_sky = cfg.area_deg2 / FULL_SKY_DEG2
    params = list(cfg.fisher.parameters)
    z = np.linspace(0.001, 2.5, cfg.fisher.z_samples)

    src_table = load_nz(cfg.source.nz_file)
    lens_table = load_nz(cfg.lens.nz_file)
    lens_nz0 = interp_bins(lens_table, z)
    src_nz0 = interp_bins(src_table, z)

    sc = cfg.scale_cuts
    ell_edges = np.geomspace(sc.ell_min, sc.ell_max, cfg.fisher.n_ell_bins + 1)
    ells = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    delta_ell = np.diff(ell_edges)

    ia_fid = (
        cfg.systematics.intrinsic_alignment.amplitude
        if cfg.systematics.intrinsic_alignment.enabled
        else 0.0
    )
    eta_fid = cfg.systematics.ia_eta.amplitude
    fid = build_cosmology(cfg)
    tracers = make_tracers(
        fid,
        cfg,
        src_table,
        lens_table,
        z,
        lens_nz0,
        src_nz0,
        ia_amp=ia_fid,
        ia_eta=eta_fid,
    )
    pairs = data_pairs(tracers, cfg)
    if not pairs:
        raise ValueError("no tracer pairs selected by the probe configuration")
    pair_masks = pair_ell_masks(fid, cfg, tracers, pairs, ells)
    fid_cls = compute_cls(fid, tracers, ells)

    # cosmological-parameter derivatives
    derivs: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    fp = fiducial_params(cfg)
    for param in params:
        step = COSMO_STEPS[param]
        plus = dict(fp)
        minus = dict(fp)
        plus[param] += step
        minus[param] -= step
        cp = build_cosmology(cfg, **plus)
        cm = build_cosmology(cfg, **minus)
        tp = make_tracers(
            cp,
            cfg,
            src_table,
            lens_table,
            z,
            lens_nz0,
            src_nz0,
            ia_amp=ia_fid,
            ia_eta=eta_fid,
        )
        tm = make_tracers(
            cm,
            cfg,
            src_table,
            lens_table,
            z,
            lens_nz0,
            src_nz0,
            ia_amp=ia_fid,
            ia_eta=eta_fid,
        )
        clsp = compute_cls(cp, tp, ells)
        clsm = compute_cls(cm, tm, ells)
        derivs[param] = {
            pair: (clsp[pair] - clsm[pair]) / (2.0 * step) for pair in pairs
        }

    specs = nuisance_specs(cfg, tracers, src_table, lens_table)
    derivs.update(
        nuisance_derivatives(
            fid,
            cfg,
            src_table,
            lens_table,
            z,
            lens_nz0,
            src_nz0,
            ells,
            tracers,
            pairs,
            fid_cls,
            specs,
        )
    )
    all_params = params + [s.name for s in specs]

    if cfg.covariance.model != "gaussian":
        fisher, n_data_points, used_ells = build_fisher_nongaussian(
            fid,
            cfg,
            fid_cls,
            tracers,
            pairs,
            pair_masks,
            ells,
            delta_ell,
            f_sky,
            derivs,
            all_params,
            float(z[-1]),
            want_ssc="ssc" in cfg.covariance.model,
            want_cng="cng" in cfg.covariance.model,
        )
    else:
        fisher, n_data_points, used_ells = build_fisher_gaussian(
            fid_cls,
            tracers,
            pairs,
            pair_masks,
            ells,
            delta_ell,
            cfg,
            derivs,
            all_params,
        )

    data_fisher = fisher.copy()
    fisher[: len(params), : len(params)] += prior_fisher(cfg, params)
    for idx, spec in enumerate(specs, start=len(params)):
        fisher[idx, idx] += 1.0 / spec.prior_sigma**2

    cov_params = np.linalg.pinv(fisher, rcond=1.0e-12)
    sigmas = {p: math.sqrt(max(cov_params[i, i], 0.0)) for i, p in enumerate(params)}

    def fom(pa: str, pb: str) -> float | None:
        if pa not in params or pb not in params:
            return None
        ia, ib = params.index(pa), params.index(pb)
        sub = cov_params[np.ix_([ia, ib], [ia, ib])]
        det = float(np.linalg.det(sub))
        return 1.0 / math.sqrt(det) if det > 0 else None

    src_n_eff = cfg.source.n_eff_total_arcmin2 or src_table.n_eff_total_arcmin2
    lens_n_eff = cfg.lens.n_eff_total_arcmin2 or lens_table.n_eff_total_arcmin2

    return {
        "name": cfg.name,
        "area_deg2": cfg.area_deg2,
        "f_sky": f_sky,
        "probes": {
            "clustering": cfg.probes.clustering,
            "ggl": cfg.probes.ggl,
            "cosmic_shear": cfg.probes.cosmic_shear,
        },
        "external_prior": cfg.priors.external,
        "covariance_model": cfg.covariance.model,
        "sigmas": {p: sigmas[p] for p in params},
        "param_cov": cov_params.tolist(),
        "data_fisher": data_fisher.tolist(),
        "cosmo_prior_fisher": prior_fisher(cfg, params).tolist(),
        "nuisance_prior_sigma": {sp.name: sp.prior_sigma for sp in specs},
        "all_params": all_params,
        "fiducial": {p: fp[p] for p in params},
        "fom_s8_omega_m": fom("S8", "Omega_m"),
        "fom_w0_wa": fom("w0", "wa"),
        "fom_mu0_sigma0": fom("mu0", "sigma0"),
        "n_data_points": n_data_points,
        "min_ell_used": min(used_ells) if used_ells else None,
        "max_ell_used": max(used_ells) if used_ells else None,
        "n_nuisance_params": len(specs),
        "nuisance_params": [s.name for s in specs],
        "source": {
            "nz_file": cfg.source.nz_file,
            "label": src_table.label,
            "n_bins": len(src_table.bins),
            "n_eff_arcmin2": src_n_eff,
            "sigma_e": cfg.source.sigma_e_total or src_table.sigma_e_total,
            "mean_z": [b.mean_z for b in src_table.bins],
        },
        "lens": {
            "nz_file": cfg.lens.nz_file,
            "label": lens_table.label,
            "n_bins": len(lens_table.bins),
            "n_eff_arcmin2": lens_n_eff,
            "mean_z": [b.mean_z for b in lens_table.bins],
            "total_lenses": lens_n_eff * cfg.area_deg2 * 3600.0,
        },
    }


def render_summary(result: dict) -> str:
    s = result["sigmas"]
    lines = [
        f"# Forecast: {result['name']}",
        "",
        f"- Area: {result['area_deg2']:,.0f} deg^2 (f_sky={result['f_sky']:.4f})",
        f"- Probes: clustering={result['probes']['clustering']} ggl={result['probes']['ggl']} cosmic_shear={result['probes']['cosmic_shear']}",
        f"- External prior: {result['external_prior']}",
        f"- Covariance: {result['covariance_model']}",
        f"- Nuisance parameters marginalized: {result['n_nuisance_params']}",
        f"- Source: {result['source']['label']} ({result['source']['n_bins']} bins, n_eff={result['source']['n_eff_arcmin2']:.3g}, sigma_e={result['source']['sigma_e']})",
        f"- Lens: {result['lens']['label']} ({result['lens']['n_bins']} bins, n_eff={result['lens']['n_eff_arcmin2']:.3g}, {result['lens']['total_lenses']:,.0f} lenses)",
        f"- Data-vector points: {result['n_data_points']}; ell {result['min_ell_used']:.4g}-{result['max_ell_used']:.4g}",
        "",
        "## Marginalized constraints",
        "",
    ]
    for p, v in s.items():
        lines.append(f"- sigma({p}) = {v:.4g}")
    if result["fom_s8_omega_m"]:
        lines.append(f"- S8-Omega_m FoM = {result['fom_s8_omega_m']:.4g}")
    if result["fom_w0_wa"]:
        lines.append(f"- w0-wa FoM = {result['fom_w0_wa']:.4g}")
    lines.append("")
    return "\n".join(lines)


def write_outputs(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "forecast.json").write_text(json.dumps(result, indent=2))
    (out_dir / "summary.md").write_text(render_summary(result))


if __name__ == "__main__":
    import sys

    cfg = load_config(sys.argv[1])
    res = run_forecast(cfg)
    print(render_summary(res))
