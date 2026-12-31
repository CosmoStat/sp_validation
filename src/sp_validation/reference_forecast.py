"""Unified five-band UNIONS x LSx 3x2pt reference forecast and bias calculator.

Reads survey settings from ``papers/tomographic/3x2pt/config/unions_full_area_lsx.yaml``
(and optionally reference cosmology from ``config/analysis_cosmology.json``), builds
noiseless harmonic-space bandpowers through :mod:`sp_validation.cloe`, and evaluates
box-bounded posteriors and linear-response biases through
:mod:`sp_validation.linear_posterior` (exact Pakman & Paninski HMC inside the prior
box, with analytical marginalisation of ``GG`` and ``GL`` white-noise constants).

Default options follow the recipe (``ia="recipe"``: per-bin ``A_IA`` Gaussian
``+-0.5``, fixed ``b_TA = 1.0``). Proposed choices from Calum's side (``ia="proposal"``:
flat per-bin ``A_IA`` in ``[-3, 3]`` and free ``b_TA`` in ``[-2, 2]``; ``parts=2``
for separate Subaru-z and Pan-STARRS-z skies) are selected by name.

Two recipe inputs remain placeholders until new measurements land:
- shear-bias prior (``0 +- 0.008``, correlation ``0.7``) awaits new simulated pairs;
- ``n(z)`` tables are still those of ``v2.0.1`` (``nz_v2.0.1_elais_n1``).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import cloe, linear_posterior, pipeline_3x2pt, recipe_3x2pt
from .cloe.probe import build_model
from .cloe.survey import Survey

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECIPE = _REPO_ROOT / "papers/tomographic/3x2pt/config/unions_full_area_lsx.yaml"
DEFAULT_COSMOLOGY_JSON = _REPO_ROOT / "config/analysis_cosmology.json"

# Checked five-band sky footprints (occupied nside=4096 areas, NO_DATA==0) and
# measured survey-2 per-bin densities at r_ap < 24.5 (unions/3x2pt/subaru-z-vs-panstarrs-z-on-995-tiles).
REAL_SKY_FIVEBAND: dict[str, Any] = {
    "area_5b_occ_deg2": 4649.6,
    "area_lsx_5b_occ_deg2": 4049.9,
    "area_subaru_occ_deg2": 3122.2,
    "area_lsx_subaru_occ_deg2": 2813.8,
    "area_panstarrs_occ_deg2": 1496.4,
    "area_lsx_panstarrs_occ_deg2": 1212.3,
    "frac_subaru": 0.6723 / (0.6723 + 0.3212),
    "frac_panstarrs": 0.3212 / (0.6723 + 0.3212),
    "subaru_z": {
        "n_eff": [2.149, 2.026, 2.544, 3.319],
        "sigma_e": [0.2266, 0.2470, 0.2368, 0.2503],
    },
    "panstarrs_z": {
        "n_eff": [2.086, 2.054, 2.615, 3.237],
        "sigma_e": [0.2320, 0.2507, 0.2491, 0.2651],
    },
    # Extra additive Pan-STARRS calibration width relative to Subaru-z (0.75 * sigma_sub).
    "panstarrs_extra_cal_ratio": 0.75,
}


def merged_source_sample(sky: dict[str, Any] | None = None) -> tuple[list[float], list[float]]:
    """Area-weighted five-band ``(n_eff, sigma_e)`` preserving total shear information."""
    sk = REAL_SKY_FIVEBAND if sky is None else sky
    fs, fp = float(sk["frac_subaru"]), float(sk["frac_panstarrs"])
    ns, ses = sk["subaru_z"]["n_eff"], sk["subaru_z"]["sigma_e"]
    np_, sep = sk["panstarrs_z"]["n_eff"], sk["panstarrs_z"]["sigma_e"]
    n_eff = [fs * ns[i] + fp * np_[i] for i in range(4)]
    info = [fs * (ns[i] / ses[i] ** 2) + fp * (np_[i] / sep[i] ** 2) for i in range(4)]
    sigma_e = [float(np.sqrt(n_eff[i] / info[i])) for i in range(4)]
    return [float(x) for x in n_eff], sigma_e


def project_desi_clustering_z(
    z: np.ndarray,
    nz_true: np.ndarray,
    nz_model: np.ndarray,
    *,
    z_max_desi: float = 1.5,
    bin4_z_min: float = 0.5,
) -> np.ndarray:
    """Exact partition-of-unity DESI clustering-redshift (w_ur) calibration projection.

    Replaces ``nz_model`` with ``nz_true`` on the DESI-calibrated core (``z < z_max_desi``,
    and ``bin4_z_min <= z < z_max_desi`` for source bin 4) while holding the uncalibrated
    high-z tail (``z >= z_max_desi``) and bin-4 low-z interloper region (``z < bin4_z_min``)
    at ``nz_model``. Uses full-grid trapezoidal integration on complementary indicator
    weights so the identity ``project_desi_clustering_z(z, nz, nz) == nz`` holds to
    machine precision (avoiding the half-cell boundary drop of slicing ``z >= 1.5``).
    """
    z = np.asarray(z, dtype=float)
    nz_t = np.asarray(nz_true, dtype=float)
    nz_m = np.asarray(nz_model, dtype=float)
    if nz_t.shape != nz_m.shape or nz_t.ndim != 2:
        raise ValueError(f"Expected 2D (n_bins, n_z) arrays of equal shape, got {nz_t.shape} and {nz_m.shape}")

    out = np.zeros_like(nz_m)
    w_hi = (z >= z_max_desi).astype(float)
    w_lo = (z < bin4_z_min).astype(float)
    n_bins = nz_m.shape[0]
    for k in range(n_bins):
        area_m = float(np.trapezoid(nz_m[k], z))
        nm_k = nz_m[k] / area_m if area_m > 0 else nz_m[k]
        if k < n_bins - 1:
            w_core = 1.0 - w_hi
            tail_m = nm_k * w_hi
            core_t = nz_t[k] * w_core
            tm = float(np.trapezoid(tail_m, z))
            ct = float(np.trapezoid(core_t, z))
            f_hi = tm
            out[k] = (
                (1.0 - f_hi) * (core_t / max(ct, 1e-30))
                + (f_hi * (tail_m / max(tm, 1e-30)) if tm > 0 else 0.0)
            )
        else:
            w_mid = np.clip(1.0 - w_hi - w_lo, 0.0, 1.0)
            tail_m = nm_k * w_hi
            low_m = nm_k * w_lo
            mid_t = nz_t[k] * w_mid
            tm = float(np.trapezoid(tail_m, z))
            lm = float(np.trapezoid(low_m, z))
            mt = float(np.trapezoid(mid_t, z))
            f_mid = max(1.0 - tm - lm, 0.0)
            out[k] = (
                (lm * (low_m / max(lm, 1e-30)) if lm > 0 else 0.0)
                + f_mid * (mid_t / max(mt, 1e-30))
                + (tm * (tail_m / max(tm, 1e-30)) if tm > 0 else 0.0)
            )
        area = float(np.trapezoid(out[k], z))
        if area > 0:
            out[k] /= area
    return out


@dataclass(frozen=True)
class ReferenceForecastResult:
    """Output of :func:`reference_forecast`."""

    baryon: str
    ia: str
    parts: int
    cut: str
    cosmology: str
    include_ng_cov: bool
    n_data: int
    n_params: int
    s8_fid: float
    omega_m_fid: float
    sigma_s8: float
    sigma_s8_unboxed: float
    mean_s8_offset: float
    sigma_omega_m: float
    sigma_omega_m_unboxed: float
    delta_s8: float | None = None
    delta_s8_sigma: float | None = None
    delta_s8_box: float | None = None
    delta_s8_box_sigma: float | None = None
    delta_omega_m: float | None = None
    delta_omega_m_sigma: float | None = None
    chi2_raw: float | None = None
    chi2_residual: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _load_offline_survey(
    n_eff: list[float],
    sigma_e: list[float],
    *,
    area_lens: float,
    area_src: float,
    recipe_path: Path = DEFAULT_RECIPE,
    cosmology: str = "recipe",
    cosmology_json: Path = DEFAULT_COSMOLOGY_JSON,
) -> Survey:
    recipe = recipe_3x2pt.load_recipe(
        recipe_path,
        "full_area_data",
        load_yaml=lambda p: yaml.safe_load(Path(p).read_text()),
        localise=None,
    )
    recipe["lenses"]["area_deg2"] = float(area_lens)
    recipe["lenses"]["count"] = int(round(8534860 * float(area_lens) / 4099.28))
    if cosmology == "analysis":
        ac = json.loads(cosmology_json.read_text())["cosmology"]
        h = float(ac["h"])
        ombh2 = float(ac["Omega_b"]) * h**2
        omnu_h2 = float(ac["m_nu"]) / 93.14
        omch2 = float(ac["Omega_m"]) * h**2 - ombh2 - omnu_h2
        recipe["cosmology"]["h"] = h
        recipe["cosmology"]["ombh2"] = ombh2
        recipe["cosmology"]["omch2"] = omch2
        recipe["cosmology"]["n_s"] = float(ac["n_s"])
        recipe["cosmology"]["HMCode_logT_AGN"] = float(ac["logT_AGN"])
        recipe["cosmology"]["logA"] = 3.044
    elif cosmology != "recipe":
        raise ValueError(f"cosmology must be 'recipe' or 'analysis', got {cosmology!r}")
    sv = Survey(recipe)
    sv.__dict__["source_survey"] = [
        {"n_eff": float(n_eff[i]), "sigma_e_per_component": float(sigma_e[i])}
        for i in range(4)
    ]
    sv.__dict__["source_area_deg2"] = float(area_src)
    return sv


def _build_harmonic_sacc(
    sv: Survey,
    area_lens_deg2: float,
    area_src_deg2: float,
    *,
    include_ng_cov: bool = False,
):
    lmax = int(sv["lmax"])
    labels = [tuple(map(sv.label, p)) for p in sv.pairs]
    nz = {sv.label(f): (sv.z, n) for f, n in sv.nz.items()}
    cl, _ = cloe.predict_cl(
        sv.truth,
        labels,
        nz,
        lmax,
        ia_z_pivot=sv["probe"]["ia_z_pivot"],
        ia_model=sv["probe"].get("ia_model", "TATT"),
        magnification=sv["probe"].get("magnification", True),
        nonlinear_bias=sv["probe"].get("nonlinear_bias", False),
        nlbias_coevolution=sv["probe"].get("nlbias_coevolution", False),
        exact=sv["probe"].get("exact", []),
        rsd=sv["probe"].get("rsd", False),
        galaxies_trace=sv["probe"].get("galaxies_trace", "m"),
        engine=sv["probe"]["engine"],
    )
    B = np.asarray(sv.binning, float)
    n_b = B.shape[0]
    w_ell = 2 * np.arange(lmax + 1) + 1
    n_modes = np.array([w_ell[B[b] > 0].sum() for b in range(n_b)], float)
    bp = cl @ B.T

    n_f = len(sv.fields)
    C_bp = np.zeros((n_f, n_f, n_b))
    pidx = {p: k for k, p in enumerate(sv.pairs)}
    for i, fi in enumerate(sv.fields):
        for j in range(i, n_f):
            v = bp[pidx[(fi, sv.fields[j])]]
            C_bp[i, j] = v
            C_bp[j, i] = v

    deg2_sr = (np.pi / 180.0) ** 2
    arcmin2_sr = (np.pi / (180.0 * 60.0)) ** 2
    lens_counts_v200 = np.array([1182991, 2292362, 2343694, 1796419, 919394], float)
    lens_noise = np.asarray(sv["covariance"].get("lens_noise", [1.0] * 5), float)
    n_l_sr = lens_counts_v200 / (4099.28 * deg2_sr)
    for i in range(sv.n_lens):
        C_bp[i, i] += lens_noise[i] / n_l_sr[i]
    for s in range(sv.n_source):
        ne = sv.source_survey[s]["n_eff"]
        se = sv.source_survey[s]["sigma_e_per_component"]
        C_bp[sv.n_lens + s, sv.n_lens + s] += (se**2) / (ne / arcmin2_sr)

    full_sky = 41252.96125
    f_l = area_lens_deg2 / full_sky
    f_s = area_src_deg2 / full_sky
    f_ov = min(f_l, f_s)

    def pair_fsky(fi: str, fj: str) -> float:
        return f_s if (fi[0] == "l" and fj[0] == "l") else f_l

    f_idx = {f: i for i, f in enumerate(sv.fields)}
    n_p = len(sv.pairs)
    cov = np.zeros((n_p * n_b, n_p * n_b))
    for pi, (a, b) in enumerate(sv.pairs):
        ia, ib = f_idx[a], f_idx[b]
        f1 = pair_fsky(a, b)
        for pj in range(pi, n_p):
            c, d = sv.pairs[pj]
            ic, id_ = f_idx[c], f_idx[d]
            f2 = pair_fsky(c, d)
            fov = f1 if (f1 == f2) else f_ov
            fac = fov / (f1 * f2)
            diag_b = fac * (C_bp[ia, ic] * C_bp[ib, id_] + C_bp[ia, id_] * C_bp[ib, ic]) / n_modes
            for kb in range(n_b):
                r, col = pi * n_b + kb, pj * n_b + kb
                cov[r, col] = diag_b[kb]
                cov[col, r] = diag_b[kb]

    if include_ng_cov:
        from .cloe import covariance as cv

        n_pix = 12 * 64**2
        cap = np.arange(n_pix) / n_pix
        masks = {"g": (cap < f_l).astype(float), "l": (cap < f_s).astype(float)}
        cov = cov + cv.non_gaussian(sv, masks, terms=("ssc", "cng"))

    op = np.broadcast_to(B[None, :, :], (n_p, n_b, lmax + 1))
    return sv.sacc(bp, op, cov=cov)


def _configure_priors(sv: Survey, baryon: str, ia: str):
    priors = copy.deepcopy(sv.priors)
    if baryon == "flat":
        priors["HMCode_logT_AGN"] = {"dist": "flat", "min": 7.3, "max": 8.5}
    elif baryon == "lsx_gas":
        priors["HMCode_logT_AGN"] = {
            "dist": "truncnorm",
            "a": (7.3 - 7.70) / 0.12,
            "b": (8.5 - 7.70) / 0.12,
            "loc": 7.70,
            "scale": 0.12,
        }
    elif baryon == "wide_gas":
        priors["HMCode_logT_AGN"] = {
            "dist": "truncnorm",
            "a": (7.3 - 7.85) / 0.25,
            "b": (8.5 - 7.85) / 0.25,
            "loc": 7.85,
            "scale": 0.25,
        }
    else:
        raise ValueError(f"baryon must be 'flat', 'lsx_gas', or 'wide_gas', got {baryon!r}")

    priors.pop("A_IA", None)
    priors.pop("eta_IA", None)
    if ia == "proposal":
        for i in range(4):
            priors[f"A_IA_{i}"] = {"dist": "flat", "min": -3.0, "max": 3.0}
        priors["b_TA"] = {"dist": "flat", "min": -2.0, "max": 2.0}
    elif ia == "recipe":
        for i, loc in enumerate([0.69, 0.73, 0.29, 0.01]):
            priors[f"A_IA_{i}"] = {"dist": "norm", "loc": loc, "scale": 0.5}
        priors.pop("b_TA", None)
    elif ia == "one_amp":
        priors["A_IA"] = {"dist": "norm", "loc": 0.83, "scale": 0.78}
        priors["eta_IA"] = {"dist": "flat", "min": -5.0, "max": 5.0}
        priors.pop("b_TA", None)
    else:
        raise ValueError(f"ia must be 'recipe', 'proposal', or 'one_amp', got {ia!r}")

    fixed = {k: v for k, v in sv.fixed.items() if k not in priors}
    if ia in ("recipe", "one_amp"):
        fixed["b_TA"] = 1.0

    theta0 = dict(sv.point)
    if ia in ("proposal", "recipe"):
        for i, v in enumerate([0.69, 0.73, 0.29, 0.01]):
            theta0[f"A_IA_{i}"] = v
        theta0["b_TA"] = 0.0 if ia == "proposal" else 1.0
    else:
        theta0["A_IA"] = 0.83
        theta0["eta_IA"] = 0.0
        theta0["b_TA"] = 1.0
    theta0["A2_IA"] = 0.0
    theta0["eta2_IA"] = 0.0
    if baryon == "wide_gas":
        theta0["HMCode_logT_AGN"] = 7.85
    elif baryon == "lsx_gas":
        theta0["HMCode_logT_AGN"] = 7.70
    return priors, fixed, theta0


_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _build_cached_system(
    baryon: str,
    ia: str,
    parts: int,
    cut: str,
    cosmology: str,
    include_ng_cov: bool,
    recipe_path: Path,
    cosmology_json: Path,
) -> dict[str, Any]:
    key = (baryon, ia, parts, cut, cosmology, include_ng_cov, str(recipe_path), str(cosmology_json))
    if key in _CACHE:
        return _CACHE[key]

    sk = REAL_SKY_FIVEBAND
    if parts == 1:
        n_eff, sig_e = merged_source_sample(sk)
        sv = _load_offline_survey(
            n_eff, sig_e,
            area_lens=sk["area_lsx_5b_occ_deg2"],
            area_src=sk["area_5b_occ_deg2"],
            recipe_path=recipe_path,
            cosmology=cosmology,
            cosmology_json=cosmology_json,
        )
        s = _build_harmonic_sacc(
            sv, sk["area_lsx_5b_occ_deg2"], sk["area_5b_occ_deg2"], include_ng_cov=include_ng_cov
        )
        probe_cfg = pipeline_3x2pt._probe_config(sv, space="harmonic")
        cut_cfg = pipeline_3x2pt._cut_config(sv, cut, tuple(pipeline_3x2pt.FAMILIES), space="harmonic")
        priors, fixed, theta0 = _configure_priors(sv, baryon, ia)
        lik = build_model(probe_cfg, cut_cfg, s, list(priors), fixed)
        for n in lik.names:
            theta0.setdefault(n, 0.0)
        lm = linear_posterior.LinearModel.from_likelihood(lik, priors, theta0)
        lp = linear_posterior.LinearPosterior(
            lm, lik.cov, templates=linear_posterior.marginalised(lik.vector)
        )
        entry = {"parts": 1, "lm": lm, "lp": lp, "n_data": len(lik.data), "n_params": len(lik.names)}
    elif parts == 2:
        sv1 = _load_offline_survey(
            sk["subaru_z"]["n_eff"], sk["subaru_z"]["sigma_e"],
            area_lens=sk["area_lsx_subaru_occ_deg2"], area_src=sk["area_subaru_occ_deg2"],
            recipe_path=recipe_path, cosmology=cosmology, cosmology_json=cosmology_json,
        )
        sv2 = _load_offline_survey(
            sk["panstarrs_z"]["n_eff"], sk["panstarrs_z"]["sigma_e"],
            area_lens=sk["area_lsx_panstarrs_occ_deg2"], area_src=sk["area_panstarrs_occ_deg2"],
            recipe_path=recipe_path, cosmology=cosmology, cosmology_json=cosmology_json,
        )
        s1 = _build_harmonic_sacc(sv1, sk["area_lsx_subaru_occ_deg2"], sk["area_subaru_occ_deg2"], include_ng_cov=include_ng_cov)
        s2 = _build_harmonic_sacc(sv2, sk["area_lsx_panstarrs_occ_deg2"], sk["area_panstarrs_occ_deg2"], include_ng_cov=include_ng_cov)
        probe_cfg1 = pipeline_3x2pt._probe_config(sv1, space="harmonic")
        probe_cfg2 = pipeline_3x2pt._probe_config(sv2, space="harmonic")
        cut_cfg1 = pipeline_3x2pt._cut_config(sv1, cut, tuple(pipeline_3x2pt.FAMILIES), space="harmonic")
        cut_cfg2 = pipeline_3x2pt._cut_config(sv2, cut, tuple(pipeline_3x2pt.FAMILIES), space="harmonic")
        priors, fixed, theta0 = _configure_priors(sv1, baryon, ia)
        lik1 = build_model(probe_cfg1, cut_cfg1, s1, list(priors), fixed)
        lik2 = build_model(probe_cfg2, cut_cfg2, s2, list(priors), fixed)
        for n in lik1.names:
            theta0.setdefault(n, 0.0)
        lm1 = linear_posterior.LinearModel.from_likelihood(lik1, priors, theta0)
        lp1 = linear_posterior.LinearPosterior(lm1, lik1.cov, templates=linear_posterior.marginalised(lik1.vector))
        lm2 = linear_posterior.LinearModel.from_likelihood(lik2, priors, theta0)
        lp2 = linear_posterior.LinearPosterior(lm2, lik2.cov, templates=linear_posterior.marginalised(lik2.vector))

        names = list(lm1.names)
        src_cal_idx = [
            i for i, n in enumerate(names)
            if n.startswith(("m_u_", "m_", "nz_mode_", "delta_z_L_", "u_"))
        ]
        shared_idx = [i for i in range(len(names)) if i not in src_cal_idx]
        n_sh, n_sc = len(shared_idx), len(src_cal_idx)
        n_tot = n_sh + 2 * n_sc

        J1 = np.zeros((lm1.jacobian.shape[0], n_tot))
        J2 = np.zeros((lm2.jacobian.shape[0], n_tot))
        for k, orig in enumerate(shared_idx):
            J1[:, k] = lm1.jacobian[:, orig]
            J2[:, k] = lm2.jacobian[:, orig]
        for k, orig in enumerate(src_cal_idx):
            J1[:, n_sh + k] = lm1.jacobian[:, orig]
            J2[:, n_sh + k] = lm2.jacobian[:, orig]
            J2[:, n_sh + n_sc + k] = lm2.jacobian[:, orig]

        lo = np.full(n_tot, -np.inf)
        hi = np.full(n_tot, np.inf)
        prior_sd = np.full(n_tot, np.inf)
        prior_mean = np.zeros(n_tot)
        theta0_j = np.zeros(n_tot)
        ratio_extra = float(sk["panstarrs_extra_cal_ratio"])
        for k, orig in enumerate(shared_idx):
            lo[k], hi[k] = lm1.lo[orig], lm1.hi[orig]
            prior_sd[k], prior_mean[k], theta0_j[k] = lm1.prior_sd[orig], lm1.prior_mean[orig], lm1.theta0[orig]
        for k, orig in enumerate(src_cal_idx):
            lo[n_sh + k], hi[n_sh + k] = lm1.lo[orig], lm1.hi[orig]
            prior_sd[n_sh + k], prior_mean[n_sh + k], theta0_j[n_sh + k] = (
                lm1.prior_sd[orig], lm1.prior_mean[orig], lm1.theta0[orig]
            )
            prior_sd[n_sh + n_sc + k] = ratio_extra * lm1.prior_sd[orig]

        F_data = J1.T @ lp1.icov @ J1 + J2.T @ lp2.icov @ J2
        P_prior = np.diag(np.where(np.isfinite(prior_sd), prior_sd**-2.0, 0.0))
        F_tot = F_data + P_prior
        boxed = np.isfinite(lo) & np.isfinite(hi) & np.isinf(prior_sd)
        reg = np.diag(np.where(boxed, 1e-3 / (hi - lo) ** 2, 0.0))
        F_reg = F_tot + reg
        sc = np.sqrt(np.diag(F_reg))
        param_cov = np.linalg.inv(F_reg / np.outer(sc, sc)) / np.outer(sc, sc)
        param_cov = 0.5 * (param_cov + param_cov.T)

        i_s8 = lm1.derived_names.index("S8")
        i_om = lm1.derived_names.index("Omega_m")
        g_s8 = np.zeros(n_tot)
        g_om = np.zeros(n_tot)
        for k, orig in enumerate(shared_idx):
            g_s8[k] = lm1.derived_jacobian[i_s8, orig]
            g_om[k] = lm1.derived_jacobian[i_om, orig]

        entry = {
            "parts": 2,
            "J1": J1, "J2": J2, "icov1": lp1.icov, "icov2": lp2.icov,
            "F_tot": F_tot, "param_cov": param_cov,
            "lo": lo, "hi": hi, "prior_sd": prior_sd, "prior_mean": prior_mean, "theta0": theta0_j,
            "g_s8": g_s8, "g_om": g_om,
            "s8_fid": float(lm1.derived0[i_s8]), "om_fid": float(lm1.derived0[i_om]),
            "n_data": int(len(lik1.data) + len(lik2.data)), "n_params": int(n_tot),
        }
    else:
        raise ValueError(f"parts must be 1 or 2, got {parts!r}")

    _CACHE[key] = entry
    return entry


def reference_forecast(
    delta_d: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    *,
    baryon: str = "flat",
    ia: str = "recipe",
    parts: int = 1,
    cut: str | None = None,
    cosmology: str = "recipe",
    include_ng_cov: bool = False,
    n_samples: int = 20000,
    seed: int = 42,
    recipe_path: Path = DEFAULT_RECIPE,
    cosmology_json: Path = DEFAULT_COSMOLOGY_JSON,
) -> ReferenceForecastResult:
    """Return the five-band UNIONS x LSx 3x2pt reference forecast and (optionally)
    the S8 / Omega_m bias induced by an additive data-vector error ``delta_d``.

    Parameters
    ----------
    delta_d:
        Optional data-vector perturbation ``d_true - d_model`` in the kept harmonic
        order (length ``n_data`` for ``parts=1``, or a pair ``(delta_d_sub, delta_d_ps)``
        or concatenated array of length ``n_data`` for ``parts=2``).
    baryon:
        ``"flat"`` (``[7.3, 8.5]``), ``"lsx_gas"`` (``7.70 +- 0.12``), or
        ``"wide_gas"`` (``7.85 +- 0.25``).
    ia:
        ``"recipe"`` (default: per-bin ``A_IA`` ``+-0.5``, fixed ``b_TA=1``),
        ``"proposal"`` (per-bin flat ``[-3, 3]``, free ``b_TA`` in ``[-2, 2]``),
        or ``"one_amp"`` (single ``A_IA``, ``eta_IA``, fixed ``b_TA=1``).
    parts:
        ``1`` (single area-weighted five-band sky) or ``2`` (Subaru-z + Pan-STARRS-z
        with additive extra Pan-STARRS calibration uncertainty).
    cut:
        Harmonic scale-cut preset from ``unions_full_area_lsx.yaml``. Defaults to
        ``"per_bin"`` for ``flat`` / ``wide_gas`` and ``"per_bin_lsx"`` for ``lsx_gas``.
    cosmology:
        ``"recipe"`` (from ``unions_full_area_lsx.yaml``) or ``"analysis"``
        (from ``config/analysis_cosmology.json``).
    include_ng_cov:
        Whether to include halo-model SSC + cNG non-Gaussian covariance terms.
    """
    cut_use = ("per_bin_lsx" if baryon == "lsx_gas" else "per_bin") if cut is None else cut
    sys_obj = _build_cached_system(
        baryon, ia, parts, cut_use, cosmology, include_ng_cov, Path(recipe_path), Path(cosmology_json)
    )

    if parts == 1:
        lm = sys_obj["lm"]
        lp = sys_obj["lp"]
        d0 = np.asarray(lm.model0, float)
        i_s8 = lm.derived_names.index("S8")
        i_om = lm.derived_names.index("Omega_m")
        s8_fid = float(lm.derived0[i_s8])
        om_fid = float(lm.derived0[i_om])
        g_s8 = lm.derived_jacobian[i_s8]
        g_om = lm.derived_jacobian[i_om]
        sig_s8_unb = float(np.sqrt(g_s8 @ lp.param_cov @ g_s8))
        sig_om_unb = float(np.sqrt(g_om @ lp.param_cov @ g_om))

        draws0 = lp.sample(d0, n=n_samples, rng=seed)
        der0 = lm.derived(draws0)
        sig_s8_box = float(np.std(der0[:, i_s8]))
        sig_om_box = float(np.std(der0[:, i_om]))
        mean_off = float(np.mean(der0[:, i_s8]) - s8_fid)

        if delta_d is None:
            return ReferenceForecastResult(
                baryon=baryon, ia=ia, parts=parts, cut=cut_use, cosmology=cosmology,
                include_ng_cov=include_ng_cov, n_data=sys_obj["n_data"], n_params=sys_obj["n_params"],
                s8_fid=s8_fid, omega_m_fid=om_fid, sigma_s8=sig_s8_box, sigma_s8_unboxed=sig_s8_unb,
                mean_s8_offset=mean_off, sigma_omega_m=sig_om_box, sigma_omega_m_unboxed=sig_om_unb,
            )

        dd = np.asarray(delta_d, float)
        if dd.shape != d0.shape:
            raise ValueError(f"delta_d must have shape {d0.shape}, got {dd.shape}")
        d_pert = d0 + dd
        dtheta = lp.mean(d_pert) - lm.theta0
        ds8 = float(g_s8 @ dtheta)
        dom = float(g_om @ dtheta)
        chi2_raw = float(dd @ lp.icov @ dd)
        resid = dd - lm.jacobian @ dtheta
        chi2_res = float(resid @ lp.icov @ resid)

        # Box-bounded shift (subtracting noiseless box offset so delta_d=0 gives exact 0)
        draws_p = lp.sample(d_pert, n=n_samples, rng=seed)
        der_p = lm.derived(draws_p)
        ds8_box = float(np.mean(der_p[:, i_s8]) - np.mean(der0[:, i_s8]))

        return ReferenceForecastResult(
            baryon=baryon, ia=ia, parts=parts, cut=cut_use, cosmology=cosmology,
            include_ng_cov=include_ng_cov, n_data=sys_obj["n_data"], n_params=sys_obj["n_params"],
            s8_fid=s8_fid, omega_m_fid=om_fid, sigma_s8=sig_s8_box, sigma_s8_unboxed=sig_s8_unb,
            mean_s8_offset=mean_off, sigma_omega_m=sig_om_box, sigma_omega_m_unboxed=sig_om_unb,
            delta_s8=ds8, delta_s8_sigma=ds8 / sig_s8_box,
            delta_s8_box=ds8_box, delta_s8_box_sigma=ds8_box / sig_s8_box,
            delta_omega_m=dom, delta_omega_m_sigma=dom / sig_om_box,
            chi2_raw=chi2_raw, chi2_residual=chi2_res,
        )

    # parts == 2
    lo, hi = sys_obj["lo"], sys_obj["hi"]
    prior_sd = sys_obj["prior_sd"]
    prior_mean = sys_obj["prior_mean"]
    F_tot = sys_obj["F_tot"]
    param_cov = sys_obj["param_cov"]
    theta0 = sys_obj["theta0"]
    g_s8, g_om = sys_obj["g_s8"], sys_obj["g_om"]
    s8_fid, om_fid = sys_obj["s8_fid"], sys_obj["om_fid"]
    sig_s8_unb = float(np.sqrt(g_s8 @ param_cov @ g_s8))
    sig_om_unb = float(np.sqrt(g_om @ param_cov @ g_om))

    boxed = np.isfinite(lo) & np.isfinite(hi) & np.isinf(prior_sd)
    weight = np.zeros(len(lo))
    weight[boxed] = 0.1 / (hi[boxed] - lo[boxed]) ** 2
    centre = theta0.copy()
    centre[boxed] = 0.5 * (lo[boxed] + hi[boxed])
    F_samp = F_tot + np.diag(weight)
    sc = np.sqrt(np.diag(F_samp))
    cov_s = np.linalg.inv(F_samp / np.outer(sc, sc)) / np.outer(sc, sc)
    cov_s = 0.5 * (cov_s + cov_s.T)

    pull = np.where(np.isfinite(prior_sd), (prior_mean - theta0) * prior_sd**-2.0, 0.0)
    mean0_unb = theta0 + param_cov @ pull

    def _sample_at(mean_unb: np.ndarray):
        mean_s = cov_s @ (F_tot @ mean_unb + weight * centre)
        return linear_posterior.truncated_gaussian(mean_s, cov_s, lo, hi, n_samples, np.random.default_rng(seed))

    draws0 = _sample_at(mean0_unb)
    s8_0 = s8_fid + (draws0 - theta0) @ g_s8
    om_0 = om_fid + (draws0 - theta0) @ g_om
    sig_s8_box = float(np.std(s8_0))
    sig_om_box = float(np.std(om_0))
    mean_off = float(np.mean(s8_0) - s8_fid)

    if delta_d is None:
        return ReferenceForecastResult(
            baryon=baryon, ia=ia, parts=parts, cut=cut_use, cosmology=cosmology,
            include_ng_cov=include_ng_cov, n_data=sys_obj["n_data"], n_params=sys_obj["n_params"],
            s8_fid=s8_fid, omega_m_fid=om_fid, sigma_s8=sig_s8_box, sigma_s8_unboxed=sig_s8_unb,
            mean_s8_offset=mean_off, sigma_omega_m=sig_om_box, sigma_omega_m_unboxed=sig_om_unb,
        )

    n1 = sys_obj["J1"].shape[0]
    n2 = sys_obj["J2"].shape[0]
    if isinstance(delta_d, tuple):
        dd1, dd2 = np.asarray(delta_d[0], float), np.asarray(delta_d[1], float)
    else:
        dd_all = np.asarray(delta_d, float)
        if dd_all.shape != (n1 + n2,):
            raise ValueError(f"Expected delta_d of length {n1 + n2} or tuple ({n1}, {n2}), got {dd_all.shape}")
        dd1, dd2 = dd_all[:n1], dd_all[n1:]

    rhs = sys_obj["J1"].T @ (sys_obj["icov1"] @ dd1) + sys_obj["J2"].T @ (sys_obj["icov2"] @ dd2)
    dtheta = param_cov @ rhs
    ds8 = float(g_s8 @ dtheta)
    dom = float(g_om @ dtheta)
    chi2_raw = float(dd1 @ sys_obj["icov1"] @ dd1 + dd2 @ sys_obj["icov2"] @ dd2)
    r1 = dd1 - sys_obj["J1"] @ dtheta
    r2 = dd2 - sys_obj["J2"] @ dtheta
    chi2_res = float(r1 @ sys_obj["icov1"] @ r1 + r2 @ sys_obj["icov2"] @ r2)

    draws_p = _sample_at(mean0_unb + dtheta)
    s8_p = s8_fid + (draws_p - theta0) @ g_s8
    ds8_box = float(np.mean(s8_p) - np.mean(s8_0))

    return ReferenceForecastResult(
        baryon=baryon, ia=ia, parts=parts, cut=cut_use, cosmology=cosmology,
        include_ng_cov=include_ng_cov, n_data=sys_obj["n_data"], n_params=sys_obj["n_params"],
        s8_fid=s8_fid, omega_m_fid=om_fid, sigma_s8=sig_s8_box, sigma_s8_unboxed=sig_s8_unb,
        mean_s8_offset=mean_off, sigma_omega_m=sig_om_box, sigma_omega_m_unboxed=sig_om_unb,
        delta_s8=ds8, delta_s8_sigma=ds8 / sig_s8_box,
        delta_s8_box=ds8_box, delta_s8_box_sigma=ds8_box / sig_s8_box,
        delta_omega_m=dom, delta_omega_m_sigma=dom / sig_om_box,
        chi2_raw=chi2_raw, chi2_residual=chi2_res,
    )
