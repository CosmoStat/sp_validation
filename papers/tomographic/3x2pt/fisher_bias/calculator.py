"""Core CLOE-JAX linear-response (Fisher bias) calculator for UNIONS 3x2pt.

Reuses ``papers/tomographic/3x2pt/forecast.py`` probe/cut conventions and
``sp_validation.cloe`` differentiable forward models so every harmonic and
real-space query runs in milliseconds once the baseline Jacobian and Fisher
inverse are cached.
"""

from __future__ import annotations

import copy
import importlib.util
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sp_validation import cloe, sacc_io
from sp_validation.cloe import covariance as cv
from sp_validation.cloe.data import DataVector
from sp_validation.cloe.data import cut as cut_sacc
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.theory import _make_background


def _load_forecast_module():
    """Load the sibling ``papers/tomographic/3x2pt/forecast.py`` cleanly."""
    forecast_path = Path(__file__).resolve().parent.parent / "forecast.py"
    spec = importlib.util.spec_from_file_location("_spv_3x2pt_forecast", forecast_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not locate forecast.py at {forecast_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_forecast = _load_forecast_module()
FAMILIES: tuple[str, ...] = tuple(_forecast.FAMILIES)
DERIVED: tuple[str, ...] = tuple(_forecast.DERIVED)

# Parameters whose marginal posteriors suffer non-Gaussian prior-volume projection
# shifts (e.g. one-sided b_TA in [0, 2] or wide flat 1-loop bias b2/bs2 in [-3, 3])
# that local Gaussian Fisher cannot see at Delta d = 0.
PRIOR_VOLUME_SENSITIVE_PREFIXES = ("b2_", "bs2_", "b_TA", "eta2_IA")


def _prior_width(prior: dict[str, Any]) -> float:
    """Equivalent Gaussian standard deviation of a recipe prior entry."""
    if prior["dist"] == "norm":
        return float(prior["scale"])
    return float(prior["max"] - prior["min"]) / np.sqrt(12.0)


def _prior_mean(prior: dict[str, Any]) -> float:
    """Mean of a recipe prior entry."""
    if prior["dist"] == "norm":
        return float(prior["loc"])
    return 0.5 * float(prior["min"] + prior["max"])


def load_survey(
    recipe_path: str | Path,
    *,
    nz: str | Path | None = None,
    survey: str | Path | None = None,
    footprint: str | Path | None = None,
    lens_nz: str | Path | None = None,
    randoms: str | Path | None = None,
    sacc_for_nz: Any | None = None,
    offline: bool = True,
) -> Survey:
    """Load a 3x2pt :class:`Survey` recipe, optionally overriding paths before
    VOSpace localisation so desk calculations run offline without CADC auth.

    When ``sacc_for_nz`` is provided and ``nz`` is omitted, source and lens
    ``n(z)`` tables are read directly from the SACC tracers instead of hitting
    ``${unions_v2}`` on VOSpace.
    """
    path = Path(recipe_path).resolve()
    raw = yaml.safe_load(path.read_text())
    base_dir = path.parent.parent

    if nz is not None:
        raw["sources"]["nz"] = str(Path(nz).resolve())
    if survey is not None:
        raw["sources"]["survey"] = str(Path(survey).resolve())
    if footprint is not None:
        raw["sources"]["footprint"] = str(Path(footprint).resolve())
    if lens_nz is not None:
        raw["lenses"]["nz"] = str(Path(lens_nz).resolve())
    elif "nz" in raw["lenses"] and not str(raw["lenses"]["nz"]).startswith(("/", "$")):
        candidate = base_dir / raw["lenses"]["nz"]
        if candidate.exists():
            raw["lenses"]["nz"] = str(candidate)
    if randoms is not None:
        raw["lenses"]["randoms"] = str(Path(randoms).resolve())

    if not offline:
        return Survey.load(
            path,
            nz=raw["sources"].get("nz"),
            survey=raw["sources"].get("survey"),
            footprint=raw["sources"].get("footprint"),
        )

    sv = Survey(raw)
    if sacc_for_nz is not None:
        z_ref = np.asarray(sacc_for_nz.tracers["source_0"].z, float)
        nz_map: dict[str, np.ndarray] = {}
        for i in range(sv.n_lens):
            tr = sacc_for_nz.tracers[sacc_io.lens_name(i)]
            v = np.interp(sv.z, tr.z, tr.nz, left=0.0, right=0.0)
            v = np.maximum(v, 0.0)
            nz_map[f"g{i}"] = v / np.trapezoid(v, sv.z)
        n_src = sum(1 for k in sacc_for_nz.tracers if k.startswith("source_"))
        for i in range(n_src):
            tr = sacc_for_nz.tracers[sacc_io.source_name(i)]
            v = np.interp(sv.z, tr.z, tr.nz, left=0.0, right=0.0)
            v = np.maximum(v, 0.0)
            nz_map[f"l{i}"] = v / np.trapezoid(v, sv.z)
        sv.__dict__["nz"] = nz_map
        if "survey" not in raw["sources"] or str(raw["sources"]["survey"]).startswith(
            "${"
        ):
            sv.__dict__["source_survey"] = [
                {"n_eff": 1.0, "sigma_e_per_component": 0.28} for _ in range(n_src)
            ]
        _ = z_ref
    return sv


def build_real_space_sacc(
    survey: Survey,
    *,
    lmax: int | None = None,
    noise_bias: dict[str, float] | None = None,
    f_sky_lens: float | None = None,
    f_sky_source: float | None = None,
    pair_variances: np.ndarray | None = None,
    ssc: np.ndarray | None = None,
    cl: np.ndarray | None = None,
    real_ops: dict[str, np.ndarray] | None = None,
):
    """Build a noiseless real-space 3x2pt SACC (``xi_pm, gamma_t, w``) with
    Gaussian (+ optional SSC) covariance on a single CPU process.

    Uses synthetic binary sky-fraction masks matching ``f_sky_lens`` and
    ``f_sky_source`` (defaulting to the survey's ``area_deg2`` values), so no
    full-resolution HEALPix mask files are required for desk calculations.
    """
    lmax_use = int(survey["lmax"] if lmax is None else lmax)
    full_sky_deg2 = 41252.96125
    area_g = float(survey["lenses"]["area_deg2"])
    f_g = float(area_g / full_sky_deg2 if f_sky_lens is None else f_sky_lens)
    if f_sky_source is None:
        # Read source area from survey_tomo.json when present; fall back to lens area.
        src_path = Path(str(survey["sources"].get("survey", "")))
        if src_path.exists():
            import json

            area_l = float(json.loads(src_path.read_text()).get("area_deg2", area_g))
        else:
            area_l = area_g
        f_l = area_l / full_sky_deg2
    else:
        f_l = float(f_sky_source)

    n_pix = 100_000
    m_l = np.zeros(n_pix, dtype=float)
    m_l[: max(1, int(round(f_l * n_pix)))] = 1.0
    m_g = np.zeros(n_pix, dtype=float)
    m_g[: max(1, int(round(f_g * n_pix)))] = 1.0
    masks = {"g": m_g, "l": m_l}

    if cl is None:
        labels = [tuple(map(survey.label, p)) for p in survey.pairs]
        nz = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
        cl, _ = cloe.predict_cl(
            survey.truth,
            labels,
            nz,
            lmax_use,
            ia_z_pivot=survey["probe"]["ia_z_pivot"],
            ia_model=survey["probe"].get("ia_model", "NLA"),
            magnification=survey["probe"].get("magnification", True),
            nonlinear_bias=survey["probe"].get("nonlinear_bias", False),
            nlbias_coevolution=survey["probe"].get("nlbias_coevolution", False),
            engine=survey["probe"]["engine"],
        )

    nb = cv.noise(survey, masks)
    if noise_bias is not None:
        nb.update({k: float(v) for k, v in noise_bias.items()})

    ops_map = real_ops or cv.real_space_operators(survey, lmax=lmax_use)
    gauss = cv.real_space_gaussian(
        survey,
        masks,
        cl,
        lmax_cov=lmax_use,
        noise_bias=nb,
        pair_variances=pair_variances,
        real_ops=ops_map,
    )
    cov = gauss + (0.0 if ssc is None else np.asarray(ssc, float))
    pidx = {p: k for k, p in enumerate(survey.pairs)}
    vals = np.array(
        [
            ops_map[st] @ cl[pidx[(a, b)], : lmax_use + 1]
            for _, st, a, b in survey.real_blocks
        ]
    )
    meta = {
        "origin": f"noiseless real-space desk forecast (lmax={lmax_use})",
        "covariance": "Gaussian real-space + SSC"
        if ssc is not None
        else "Gaussian real-space",
        "space": "real",
        "lmax_cov": lmax_use,
    }
    return survey.sacc_real(vals, cov=cov, metadata=meta)


@dataclass(frozen=True)
class RegimeAssessment:
    """Automatic validity verdict for a linear-response Fisher bias calculation."""

    regime: str  # "valid" | "caution_large_shift" | "invalid_nonlinear_or_wall"
    reliable: bool
    prior_volume_blind: bool
    wall_hits: tuple[str, ...]
    degenerate_params: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "reliable": self.reliable,
            "prior_volume_blind": self.prior_volume_blind,
            "wall_hits": list(self.wall_hits),
            "degenerate_params": list(self.degenerate_params),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class FisherBiasResult:
    """Result of a single linear-response systematic shift evaluation."""

    label: str
    space: str
    cut: str
    families: tuple[str, ...]
    n_data: int
    n_params: int
    delta_derived: dict[str, float]
    delta_derived_sigma: dict[str, float]
    fisher_sigma: dict[str, float]
    delta_params: dict[str, float]
    delta_params_sigma: dict[str, float]
    chi2_at_fid: float
    chi2_residual: float
    chi2_absorbed: float
    assessment: RegimeAssessment
    wall_ms: float

    @property
    def delta_s8(self) -> float:
        return self.delta_derived["S8"]

    @property
    def delta_s8_sigma(self) -> float:
        return self.delta_derived_sigma["S8"]

    @property
    def delta_omega_m(self) -> float:
        return self.delta_derived["Omega_m"]

    @property
    def delta_omega_m_sigma(self) -> float:
        return self.delta_derived_sigma["Omega_m"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "space": self.space,
            "cut": self.cut,
            "families": list(self.families),
            "n_data": self.n_data,
            "n_params": self.n_params,
            "delta_derived": dict(self.delta_derived),
            "delta_derived_sigma": dict(self.delta_derived_sigma),
            "fisher_sigma": dict(self.fisher_sigma),
            "delta_params": dict(self.delta_params),
            "delta_params_sigma": dict(self.delta_params_sigma),
            "chi2_at_fid": self.chi2_at_fid,
            "chi2_residual": self.chi2_residual,
            "chi2_absorbed": self.chi2_absorbed,
            "assessment": self.assessment.to_dict(),
            "wall_ms": round(self.wall_ms, 3),
        }


@dataclass(frozen=True)
class PriorCovarianceImpact:
    """Impact of replacing a subset of prior covariances on derived widths."""

    base_sigma: dict[str, float]
    updated_sigma: dict[str, float]
    width_ratio: dict[str, float]
    percent_change: dict[str, float]
    quadrature_excess: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_sigma": dict(self.base_sigma),
            "updated_sigma": dict(self.updated_sigma),
            "width_ratio": dict(self.width_ratio),
            "percent_change": dict(self.percent_change),
            "quadrature_excess": dict(self.quadrature_excess),
        }


@dataclass
class FisherBiasCalculator:
    """Cached CLOE-JAX linear-response calculator for harmonic or real-space 3x2pt.

    Precomputes the model Jacobian ``J = d(model)/d(theta)`` (using symmetric
    central finite differences for ``delta_z_*`` parameters to avoid the
    ``NzShiftModel`` piecewise-linear interpolation knot at ``delta_z = 0``),
    the prior-informed Fisher matrix ``F = J^T C^-1 J + P``, posterior
    covariance ``Sigma = F^-1``, and linear response operator
    ``R = Sigma J^T C^-1``.

    After initialization, ``bias_from_delta_d`` and ``bias_from_prior_shift``
    execute in under 1 ms, while nonlinear theory-vector perturbations
    (``bias_from_nuisance``, ``bias_from_nz``) execute in ~0.2-2 s warm.
    """

    survey: Survey
    sacc: Any
    cut: str = "first"
    families: tuple[str, ...] = FAMILIES
    space: str = "harmonic"
    xi_operator: str = "angular"
    xi_lmax: int | None = None
    probe_overrides: dict[str, Any] = field(default_factory=dict)
    prior_overrides: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    prior_covariance: dict[tuple[str, ...], np.ndarray] = field(default_factory=dict)
    fixed_overrides: dict[str, float] = field(default_factory=dict)
    fiducial: dict[str, float] = field(default_factory=dict)
    dz_fd_eps: float = 5e-3

    def __post_init__(self) -> None:
        import jax
        import jax.numpy as jnp

        t0 = time.perf_counter()
        self.families = tuple(self.families)
        if self.space not in ("harmonic", "real"):
            raise ValueError(f"space must be 'harmonic' or 'real', got {self.space!r}")

        # Build probe and scale-cut configs via forecast.py helpers
        self.probe_config = _forecast._probe_config(
            self.survey,
            space=self.space,
            xi_operator=self.xi_operator,
            xi_lmax=self.xi_lmax,
        )
        self.probe_config.update(self.probe_overrides)
        self.cut_config = _forecast._cut_config(
            self.survey, self.cut, self.families, space=self.space
        )

        # Merge priors (None removes a prior)
        priors = copy.deepcopy(self.survey.priors)
        for name, spec in self.prior_overrides.items():
            if spec is None:
                priors.pop(name, None)
            else:
                priors[name] = copy.deepcopy(spec)
        self.priors = priors

        fixed = {"m_nu": self.survey["cosmology"]["m_nu"]}
        fixed.update(self.fixed_overrides)
        self.fixed = fixed

        self.model = build_model(
            self.probe_config,
            self.cut_config,
            self.sacc,
            list(self.priors),
            self.fixed,
        )
        self.names: tuple[str, ...] = tuple(self.model.names)
        self._name_idx: dict[str, int] = {n: i for i, n in enumerate(self.names)}

        # Fiducial expansion point
        truth = dict(self.survey.truth)
        for i in range(self.survey.n_lens):
            truth.setdefault(f"b2_{i}", 0.0)
            truth.setdefault(f"bs2_{i}", 0.0)
        truth.setdefault("A2_IA", 0.0)
        truth.setdefault("eta2_IA", 0.0)
        truth.setdefault("b_TA", 0.0)
        for name in self.names:
            truth.setdefault(name, _prior_mean(self.priors[name]))
        truth.update(self.fiducial)
        self.truth = truth
        self.theta0 = np.array([float(truth[n]) for n in self.names], dtype=float)

        # Compile JIT forward & Jacobian functions
        self._model_jit = jax.jit(self.model.model)
        self._jac_jit = jax.jit(jax.jacfwd(self.model.model))
        self._derived_jit = jax.jit(self.model.derived)
        self._djac_jit = jax.jit(jax.jacobian(self.model.derived))

        theta_j = jnp.asarray(self.theta0)
        self.d0 = np.asarray(self._model_jit(theta_j), dtype=float)
        self.derived0 = dict(
            zip(
                self.model.DERIVED,
                np.asarray(self._derived_jit(theta_j), dtype=float).tolist(),
            )
        )
        self.jacobian = self._compute_jacobian(theta_j)
        self.derived_jacobian = np.asarray(self._djac_jit(theta_j), dtype=float)

        self.icov = np.asarray(self.model.icov, dtype=float)
        self.cov = np.asarray(self.model.cov, dtype=float)
        self.prior_sd = np.array(
            [_prior_width(self.priors[n]) for n in self.names], dtype=float
        )
        self.prior_precision = self._build_prior_precision(self.prior_covariance)
        self._solve_fisher()
        self.build_seconds = time.perf_counter() - t0

        # Cache kept baseline SACC (for row alignment & PSF metadata) and fast nz evaluator
        self._kept_sacc = self._cut_sacc_obj(self.sacc)
        self._eval_nz_jit = None
        self._pair_index = self._build_pair_index()

    def _cut_sacc_obj(self, sacc_obj: Any):
        sc = dict(self.cut_config)
        if "statistic" in self.probe_config and "statistic" not in sc:
            sc["statistic"] = self.probe_config["statistic"]
        ref_cosmo = self.probe_config.get("reference")
        if ref_cosmo is not None and (
            sc.get("statistic", "cl") == "cl"
            or (sc.get("statistic") == "xi" and "lens_r_min" in sc)
        ):
            sc.setdefault("reference", ref_cosmo)
        return cut_sacc(sacc_obj, **sc)

    def _build_pair_index(self) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        for k, pair in enumerate(self.survey.pairs):
            la, lb = self.survey.label(pair[0]), self.survey.label(pair[1])
            out[(la, lb)] = k
            out[(lb, la)] = k
        return out

    def extract_sacc_vector(self, sacc_obj: Any) -> np.ndarray:
        """Extract the data vector from ``sacc_obj`` aligned strictly to
        ``self.model.data`` (matching ``DataVector.from_sacc`` block order)."""
        kept_base = self._kept_sacc
        rows = np.asarray(self.model.vector.rows, dtype=int)
        tag_key = "ell" if self.space == "harmonic" else "theta"
        src_map = {
            (
                dp.data_type,
                tuple(dp.tracers),
                round(float(dp.tags[tag_key]), 5),
                dp.tags.get("grid", "reporting"),
            ): i
            for i, dp in enumerate(sacc_obj.data)
            if tag_key in dp.tags
        }
        idx = []
        for r in rows:
            dp = kept_base.data[int(r)]
            key = (
                dp.data_type,
                tuple(dp.tracers),
                round(float(dp.tags[tag_key]), 5),
                dp.tags.get("grid", "reporting"),
            )
            if key not in src_map:
                # Fall back to DataVector.from_sacc when grids differ slightly
                kept = self._cut_sacc_obj(sacc_obj)
                dv = DataVector.from_sacc(
                    kept,
                    statistic=self.probe_config.get("statistic"),
                    grid=self.cut_config.get("grid", "reporting"),
                    xi_operator=self.probe_config.get("xi_operator", "angular"),
                    xi_lmax=self.probe_config.get("xi_lmax", self.survey["lmax"]),
                )
                return np.asarray(dv.data, dtype=float)
            idx.append(src_map[key])
        return np.asarray(sacc_obj.mean, dtype=float)[np.asarray(idx, dtype=int)]

    def with_priors(
        self,
        *,
        prior_overrides: dict[str, dict[str, Any]] | None = None,
        prior_covariance: dict[tuple[str, ...], np.ndarray] | None = None,
    ) -> FisherBiasCalculator:
        """Return a new calculator sharing the cached CLOE-JAX Jacobian and model
        with updated prior widths or correlated prior blocks (< 1 ms)."""
        clone = copy.copy(self)
        priors = copy.deepcopy(self.priors)
        if prior_overrides:
            for name, spec in prior_overrides.items():
                if name not in self._name_idx:
                    raise KeyError(
                        f"Cannot override prior for unsampled parameter {name!r}; "
                        "initialize a new FisherBiasCalculator to add/remove parameters."
                    )
                priors[name] = copy.deepcopy(spec)
        clone.priors = priors
        clone.prior_sd = np.array(
            [_prior_width(priors[n]) for n in self.names], dtype=float
        )
        cov_blocks = dict(self.prior_covariance)
        if prior_covariance:
            cov_blocks.update(prior_covariance)
        clone.prior_covariance = cov_blocks
        clone.prior_precision = clone._build_prior_precision(cov_blocks)
        clone._solve_fisher()
        return clone

    def _compute_jacobian(self, theta_j) -> np.ndarray:
        """Forward-mode JAX Jacobian with central FD on ``delta_z_*`` parameters
        to avoid the piecewise-linear interpolation knot at ``delta_z = 0``."""
        jac = np.array(self._jac_jit(theta_j), dtype=float, copy=True)
        eps = float(self.dz_fd_eps)
        if eps > 0:
            for k, name in enumerate(self.names):
                if name.startswith("delta_z_"):
                    tp = theta_j.at[k].add(eps)
                    tm = theta_j.at[k].add(-eps)
                    dp = np.asarray(self._model_jit(tp), dtype=float)
                    dm = np.asarray(self._model_jit(tm), dtype=float)
                    jac[:, k] = (dp - dm) / (2.0 * eps)
        return jac

    def _build_prior_precision(
        self, cov_blocks: dict[tuple[str, ...], np.ndarray]
    ) -> np.ndarray:
        prec = np.diag(self.prior_sd**-2)
        for group, cov_mat in cov_blocks.items():
            idx = [self._name_idx[n] for n in group if n in self._name_idx]
            if len(idx) != len(group):
                present = [i for i, n in enumerate(group) if n in self._name_idx]
                if not present:
                    continue
                cov_sub = np.asarray(cov_mat, dtype=float)[np.ix_(present, present)]
            else:
                cov_sub = np.asarray(cov_mat, dtype=float)
            prec[np.ix_(idx, idx)] = np.linalg.inv(cov_sub)
        return prec

    def _solve_fisher(self) -> None:
        self.fisher_data = self.jacobian.T @ self.icov @ self.jacobian
        self.fisher = self.fisher_data + self.prior_precision
        self.fisher = 0.5 * (self.fisher + self.fisher.T)
        self.param_cov = np.linalg.inv(self.fisher)
        self.param_cov = 0.5 * (self.param_cov + self.param_cov.T)
        self.param_sd = np.sqrt(np.maximum(np.diag(self.param_cov), 0.0))

        self.derived_cov = (
            self.derived_jacobian @ self.param_cov @ self.derived_jacobian.T
        )
        self.derived_sd = np.sqrt(np.maximum(np.diag(self.derived_cov), 0.0))
        self.fisher_sigma: dict[str, float] = dict(
            zip(self.model.DERIVED, self.derived_sd.tolist())
        )
        # Linear response matrices: Delta theta = R_theta @ Delta d
        self.response_params = self.param_cov @ self.jacobian.T @ self.icov
        self.response_derived = self.derived_jacobian @ self.response_params
        # Prior-mean shift response: Delta theta = F^-1 P Delta mu
        self.prior_response_params = self.param_cov @ self.prior_precision
        self.prior_response_derived = self.derived_jacobian @ self.prior_response_params

    @property
    def prior_dominance(self) -> dict[str, float]:
        """Posterior-to-prior width ratio ``sigma_post / sigma_prior`` per parameter."""
        return {
            n: float(self.param_sd[i] / self.prior_sd[i])
            for i, n in enumerate(self.names)
        }

    def degenerate_parameters(self, tol: float = 1e-10) -> tuple[str, ...]:
        """Parameters whose data-vector Jacobian column norm vanishes at ``theta0``."""
        col_chi2 = np.einsum("ij,ik,kj->j", self.jacobian, self.icov, self.jacobian)
        return tuple(n for i, n in enumerate(self.names) if float(col_chi2[i]) <= tol)

    def _has_prior_volume_nuisances(self) -> bool:
        return any(n.startswith(PRIOR_VOLUME_SENSITIVE_PREFIXES) for n in self.names)

    def _assess_regime(
        self,
        delta_theta: np.ndarray,
        delta_derived_sigma: dict[str, float],
        chi2_at_fid: float,
        chi2_residual: float,
    ) -> RegimeAssessment:
        warnings: list[str] = []
        wall_hits: list[str] = []
        for i, name in enumerate(self.names):
            p = self.priors[name]
            if p["dist"] != "flat":
                continue
            lo, hi = float(p["min"]), float(p["max"])
            margin = 0.02 * (hi - lo)
            val = float(self.theta0[i] + delta_theta[i])
            if val <= lo + margin or val >= hi - margin:
                wall_hits.append(name)

        degen = self.degenerate_parameters()
        pv_blind = self._has_prior_volume_nuisances()

        if wall_hits:
            warnings.append(
                f"Linearized shift hits/crosses flat prior bound on {', '.join(wall_hits)}."
            )
        if degen:
            warnings.append(
                f"Vanishing Jacobian at expansion point for {', '.join(degen)} "
                "(e.g. eta2_IA at A2_IA=0); linear response cannot move those parameters."
            )
        if pv_blind:
            warnings.append(
                "Model includes wide flat/one-sided extension nuisances (b2/bs2/b_TA/eta2_IA): "
                "linear Fisher misses non-Gaussian prior-volume projection shifts (~0.2-1.1 sigma)."
            )

        max_cosmo_sig = max(
            abs(delta_derived_sigma["S8"]), abs(delta_derived_sigma["Omega_m"])
        )
        if wall_hits or chi2_residual > 100.0 or chi2_at_fid > 1000.0:
            regime = "invalid_nonlinear_or_wall"
            reliable = False
            if chi2_residual > 100.0:
                warnings.append(
                    f"Severe linearized residual misfit (chi2_res={chi2_residual:.1f}); "
                    "non-local or nonlinear response invalidates first-order Fisher."
                )
        elif max_cosmo_sig > 1.5 or chi2_residual > 25.0:
            regime = "caution_large_shift"
            reliable = False
            warnings.append(
                f"Large perturbation (max |Delta cosmo|={max_cosmo_sig:.2f} sigma, "
                f"chi2_res={chi2_residual:.1f}); expect 15-40% curvature error."
            )
        else:
            regime = "valid"
            reliable = not pv_blind

        return RegimeAssessment(
            regime=regime,
            reliable=reliable,
            prior_volume_blind=pv_blind,
            wall_hits=tuple(wall_hits),
            degenerate_params=degen,
            warnings=tuple(warnings),
        )

    def _pack_result(
        self,
        delta_theta: np.ndarray,
        chi2_at_fid: float,
        chi2_residual: float,
        label: str,
        t_start: float,
    ) -> FisherBiasResult:
        delta_der_arr = self.derived_jacobian @ delta_theta
        delta_derived = {k: float(v) for k, v in zip(self.model.DERIVED, delta_der_arr)}
        delta_derived_sigma = {
            k: float(delta_derived[k] / self.fisher_sigma[k])
            for k in self.model.DERIVED
        }
        delta_params = {n: float(delta_theta[i]) for i, n in enumerate(self.names)}
        delta_params_sigma = {
            n: float(delta_theta[i] / self.param_sd[i])
            for i, n in enumerate(self.names)
        }
        assessment = self._assess_regime(
            delta_theta, delta_derived_sigma, chi2_at_fid, chi2_residual
        )
        return FisherBiasResult(
            label=label,
            space=self.space,
            cut=self.cut,
            families=self.families,
            n_data=len(self.d0),
            n_params=len(self.names),
            delta_derived=delta_derived,
            delta_derived_sigma=delta_derived_sigma,
            fisher_sigma=dict(self.fisher_sigma),
            delta_params=delta_params,
            delta_params_sigma=delta_params_sigma,
            chi2_at_fid=float(chi2_at_fid),
            chi2_residual=float(chi2_residual),
            chi2_absorbed=float(max(chi2_at_fid - chi2_residual, 0.0)),
            assessment=assessment,
            wall_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    # ------------------------------------------------------------------ #
    # Fast warm evaluation methods
    # ------------------------------------------------------------------ #
    def bias_from_delta_d(
        self, delta_d: np.ndarray, *, label: str = ""
    ) -> FisherBiasResult:
        """Compute ``(Delta S8, Delta Omega_m, Delta sigma8)`` for a cut data-vector
        perturbation ``delta_d = d_perturbed - d_fiducial``."""
        t0 = time.perf_counter()
        dd = np.asarray(delta_d, dtype=float)
        if dd.shape != self.d0.shape:
            raise ValueError(
                f"delta_d shape {dd.shape} does not match cut data vector {self.d0.shape}"
            )
        delta_theta = self.response_params @ dd
        chi2_fid = float(dd @ self.icov @ dd)
        resid = dd - self.jacobian @ delta_theta
        chi2_res = float(resid @ self.icov @ resid)
        return self._pack_result(delta_theta, chi2_fid, chi2_res, label, t0)

    def bias_from_sacc(
        self,
        perturbed_sacc: Any,
        *,
        reference_sacc: Any | None = None,
        label: str = "",
    ) -> FisherBiasResult:
        """Extract ``perturbed_sacc`` in exact ``self.model.data`` block order
        and compute its linear-response cosmological shift.

        By default compares ``d_perturbed - d_model(theta0)``; pass
        ``reference_sacc`` to compare ``d_perturbed - d_reference`` (useful for
        paired noisy mocks where sky noise cancels in the difference).
        """
        t0 = time.perf_counter()
        v_pert = self.extract_sacc_vector(perturbed_sacc)
        if reference_sacc is not None:
            v_ref = self.extract_sacc_vector(reference_sacc)
            dd = v_pert - v_ref
        else:
            dd = v_pert - self.d0
        res = self.bias_from_delta_d(dd, label=label)
        return FisherBiasResult(
            **{**res.__dict__, "wall_ms": (time.perf_counter() - t0) * 1000.0}
        )

    def bias_from_prior_shift(
        self,
        delta_prior_mean: dict[str, float],
        *,
        label: str = "",
    ) -> FisherBiasResult:
        """Cosmological shift when data are fixed and Gaussian prior means move
        by ``delta_prior_mean`` (``Delta theta = F^-1 P Delta mu``).

        Useful for comparing two calibration priors (e.g. coherent-shear vs
        real-sky-injection ``m(z)`` prior centers) at fixed data.
        """
        t0 = time.perf_counter()
        dmu = np.zeros(len(self.names), dtype=float)
        for name, shift in delta_prior_mean.items():
            if name == "m":
                for i in range(self.survey.n_source):
                    k = f"m_{i}"
                    if k in self._name_idx:
                        dmu[self._name_idx[k]] += float(shift)
            elif name in self._name_idx:
                dmu[self._name_idx[name]] += float(shift)
            else:
                raise KeyError(
                    f"Parameter {name!r} is not in sampled model parameters {self.names}"
                )
        delta_theta = self.prior_response_params @ dmu
        # Equivalent data-space residual from moving the posterior by delta_theta
        dd_eq = self.jacobian @ delta_theta
        chi2_eq = float(dd_eq @ self.icov @ dd_eq)
        return self._pack_result(delta_theta, chi2_eq, 0.0, label, t0)

    def prior_covariance_impact(
        self,
        updated_cov_blocks: dict[tuple[str, ...], np.ndarray],
    ) -> PriorCovarianceImpact:
        """Compute how replacing prior covariance blocks changes derived widths
        ``sigma(S8), sigma(Omega_m), sigma(sigma8)`` without recomputing ``J``."""
        prec_new = self._build_prior_precision(
            {**self.prior_covariance, **updated_cov_blocks}
        )
        cov_new = np.linalg.inv(self.fisher_data + prec_new)
        der_sd_new = np.sqrt(
            np.maximum(
                np.diag(self.derived_jacobian @ cov_new @ self.derived_jacobian.T), 0.0
            )
        )
        updated = dict(zip(self.model.DERIVED, der_sd_new.tolist()))
        ratio = {k: updated[k] / self.fisher_sigma[k] for k in self.model.DERIVED}
        pct = {k: 100.0 * (ratio[k] - 1.0) for k in self.model.DERIVED}
        quad = {
            k: float(np.sqrt(max(updated[k] ** 2 - self.fisher_sigma[k] ** 2, 0.0)))
            for k in self.model.DERIVED
        }
        return PriorCovarianceImpact(
            base_sigma=dict(self.fisher_sigma),
            updated_sigma=updated,
            width_ratio=ratio,
            percent_change=pct,
            quadrature_excess=quad,
        )

    def _project_cl_to_cut_vector(self, cl: np.ndarray) -> np.ndarray:
        """Project full ``(n_pair, lmax + 1)`` spectra through
        ``self.model.vector.operators`` in exact ``self.model.data`` order."""
        vec = self.model.vector
        ells = np.asarray(vec.ells, dtype=float)
        ell_grid = np.arange(cl.shape[1], dtype=float)
        cl_nodes = np.stack(
            [np.interp(ells, ell_grid, cl[self._pair_index[p]]) for p in vec.pairs],
            axis=0,
        )
        bands = np.einsum("pbl,pl->pb", vec.operators, cl_nodes).reshape(-1)
        return np.asarray(bands[vec.indices], dtype=float)

    def bias_from_nuisance(
        self,
        shifts: dict[str, float],
        *,
        exact_delta_d: bool = True,
        probe_overrides: dict[str, Any] | None = None,
        label: str = "",
    ) -> FisherBiasResult:
        """Compute cosmological shift from nuisance parameter shifts applied to
        the true sky while the analysis model & priors stay at baseline.

        Supports:
        - Sampled baseline nuisances (``m_0..3`` or uniform ``m``, ``delta_z_L_*``,
          ``delta_z_G_*``, ``A_IA``, ``eta_IA``, ``mag_slope_*``, ``bias_*``).
        - Unmodeled physical extensions via ``exact_delta_d=True``: TATT
          (``A2_IA``, ``eta2_IA``, ``b_TA``), 1-loop NL bias (``b2_*``, ``bs2_*``,
          ``b3nl_*``), or lens magnification when disabled in the baseline.
        """
        import jax.numpy as jnp

        t0 = time.perf_counter()
        # Expand uniform shorthands ("m", "delta_z_L", "delta_z_G", "mag_slope")
        expanded: dict[str, float] = {}
        for k, v in shifts.items():
            if k == "m":
                for i in range(self.survey.n_source):
                    expanded[f"m_{i}"] = float(v)
            elif k == "delta_z_L":
                for i in range(self.survey.n_source):
                    expanded[f"delta_z_L_{i}"] = float(v)
            elif k == "delta_z_G":
                for i in range(self.survey.n_lens):
                    expanded[f"delta_z_G_{i}"] = float(v)
            elif k == "mag_slope":
                for i in range(self.survey.n_lens):
                    expanded[f"mag_slope_{i}"] = float(v)
            else:
                expanded[k] = float(v)

        all_in_model = all(k in self._name_idx for k in expanded)
        need_alt_probe = bool(probe_overrides) or not all_in_model

        if not exact_delta_d and all_in_model and not probe_overrides:
            # Pure first-order Jacobian pushforward: Delta d = J[:, k] * Delta nu_k
            dnu = np.zeros(len(self.names), dtype=float)
            for k, v in expanded.items():
                dnu[self._name_idx[k]] = v
            dd = self.jacobian @ dnu
        elif not need_alt_probe:
            theta_pert = self.theta0.copy()
            for k, v in expanded.items():
                theta_pert[self._name_idx[k]] += v
            d_pert = np.asarray(self._model_jit(jnp.asarray(theta_pert)), dtype=float)
            dd = d_pert - self.d0
        else:
            # Unmodeled physics (e.g. TATT on NLA baseline, 1-loop NL bias on linear,
            # or magnification ON when baseline has magnification=False):
            p_true = dict(self.truth)
            for k, v in expanded.items():
                p_true[k] = p_true.get(k, 0.0) + v

            ov = dict(probe_overrides or {})
            has_tatt = any(k in expanded for k in ("A2_IA", "eta2_IA", "b_TA"))
            has_nl = any(k.startswith(("b2_", "bs2_", "b3nl_")) for k in expanded)
            has_mag = any(k.startswith("mag_slope_") for k in expanded)
            ia_model = ov.get(
                "ia_model",
                "TATT" if has_tatt else self.probe_config.get("ia_model", "NLA"),
            )
            nl_bias = ov.get(
                "nonlinear_bias",
                True if has_nl else self.probe_config.get("nonlinear_bias", False),
            )
            nl_coev = ov.get(
                "nlbias_coevolution",
                False
                if any(k.startswith("bs2_") for k in expanded)
                else self.probe_config.get("nlbias_coevolution", False),
            )
            mag = ov.get(
                "magnification",
                True if has_mag else self.probe_config.get("magnification", True),
            )
            lmax = int(
                self.probe_config.get("xi_lmax", self.survey["lmax"])
                if self.space == "real"
                else self.survey["lmax"]
            )
            if self.space == "real" and (ia_model == "TATT" or nl_bias):
                # Use cloe.predict directly on the kept SACC and reorder to self.model.vector.rows
                # so TATT B-modes (+C_BB in xi+, -C_BB in xi-) and NL bias match the real likelihood.
                kept_tmpl = self._kept_sacc
                pred_kept = np.asarray(
                    cloe.predict(
                        p_true,
                        kept_tmpl,
                        ia_z_pivot=self.probe_config.get("ia_z_pivot", 0.62),
                        ia_model=ia_model,
                        magnification=mag,
                        nonlinear_bias=nl_bias,
                        nlbias_coevolution=nl_coev,
                        xi_operator=self.probe_config.get("xi_operator", "angular"),
                        xi_lmax=lmax,
                        engine=self.probe_config["engine"],
                    ),
                    dtype=float,
                )
                d_pert = pred_kept[np.asarray(self.model.vector.rows, dtype=int)]
            else:
                labels = [tuple(map(self.survey.label, p)) for p in self.survey.pairs]
                nz = {
                    self.survey.label(f): (self.survey.z, n)
                    for f, n in self.survey.nz.items()
                }
                cl_pert, _ = cloe.predict_cl(
                    p_true,
                    labels,
                    nz,
                    lmax,
                    ia_z_pivot=self.probe_config.get("ia_z_pivot", 0.62),
                    ia_model=ia_model,
                    magnification=mag,
                    nonlinear_bias=nl_bias,
                    nlbias_coevolution=nl_coev,
                    subtract_sig4=ov.get("subtract_sig4", self.space == "harmonic"),
                    engine=self.probe_config["engine"],
                )
                d_pert = self._project_cl_to_cut_vector(cl_pert)
            dd = d_pert - self.d0

        res = self.bias_from_delta_d(dd, label=label)
        return FisherBiasResult(
            **{**res.__dict__, "wall_ms": (time.perf_counter() - t0) * 1000.0}
        )

    def _get_eval_nz_jit(self):
        """Cached JIT forward evaluator taking ``(nz_on_limber_grid, theta)`` -> cut vector."""
        if self._eval_nz_jit is None:
            import jax
            import jax.numpy as jnp

            theory = self.model.theory
            space = self.model.space

            @jax.jit
            def _eval(nz_limber, theta):
                get_param = space.getter(theta)
                cosmo = theory.cosmology(get_param)
                bg = _make_background(cosmo, theory.m_nu)
                pert = theory._make_perturbations(bg, cosmo)
                cls = theory._project(get_param, pert, nz_limber)
                bands = jnp.einsum("pbl,pl->pb", theory._operators, cls).reshape(-1)
                return bands[theory._selection]

            self._eval_nz_jit = _eval
        return self._eval_nz_jit

    def _nz_dict_to_limber_array(
        self, nz_map: dict[str, tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        """Regrid normalized ``{label: (z, nz)}`` onto ``self.model.theory.z``
        using Akima interpolation matching :class:`NzShiftModel`."""
        from scipy.interpolate import Akima1DInterpolator

        theory = self.model.theory
        z_limber = np.asarray(theory.z, dtype=float)
        rows = []
        for tr_label in theory.tracers:
            z_src, n_src = nz_map[tr_label]
            z_a = np.asarray(z_src, dtype=float)
            n_a = np.maximum(np.asarray(n_src, dtype=float), 0.0)
            area = float(np.trapezoid(n_a, z_a))
            if area > 0:
                n_a = n_a / area
            interp = Akima1DInterpolator(z_a, n_a)
            inside = (z_limber >= z_a[0]) & (z_limber <= z_a[-1])
            vals = np.where(inside, interp(np.clip(z_limber, z_a[0], z_a[-1])), 0.0)
            rows.append(np.maximum(vals, 0.0))
        return np.stack(rows, axis=0)

    def bias_from_nz(
        self,
        nz_true: dict[str, tuple[np.ndarray, np.ndarray]],
        nz_cal: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        m_per_bin: dict[int, float] | list[float] | None = None,
        m_of_z: Any | None = None,
        extra_params_true: dict[str, float] | None = None,
        label: str = "",
    ) -> FisherBiasResult:
        """Compute cosmological shift when the true sky has ``nz_true`` (plus
        optional shear bias ``m_per_bin`` or redshift-dependent ``m_of_z(z)``)
        while the analysis assumes ``nz_cal`` (defaults to baseline ``survey.nz``).

        Uses a cached JIT forward pass on ``self.model.theory`` so warm calls
        execute in ~0.05 s instead of recompiling CLOE-JAX.
        """
        import jax.numpy as jnp

        t0 = time.perf_counter()

        def _norm_nz_dict(src: dict[str, tuple[np.ndarray, np.ndarray]]):
            out = {
                self.survey.label(f): (self.survey.z, n)
                for f, n in self.survey.nz.items()
            }
            for k, (z_arr, n_arr) in src.items():
                lk = k if k[0] in ("G", "L") else self.survey.label(k)
                z_a = np.asarray(z_arr, float)
                n_a = np.maximum(np.asarray(n_arr, float), 0.0)
                area = np.trapezoid(n_a, z_a)
                out[lk] = (z_a, n_a / area if area > 0 else n_a)
            return out

        nz_t = _norm_nz_dict(nz_true)
        nz_c = (
            _norm_nz_dict(nz_cal)
            if nz_cal is not None
            else {
                self.survey.label(f): (self.survey.z, n)
                for f, n in self.survey.nz.items()
            }
        )

        # Redshift-dependent m(z) enters shear kernels as an effective (1 + m_eff)
        # multiplicative factor plus an n_eff(z) = (1 + m(z)) n(z) shape reweighting.
        theta_t = self.theta0.copy()
        if extra_params_true:
            for k, v in extra_params_true.items():
                if k in self._name_idx:
                    theta_t[self._name_idx[k]] = float(v)
        if m_of_z is not None:
            for i in range(self.survey.n_source):
                lk = f"L{i}"
                z_i, n_i = nz_t[lk]
                w_z = 1.0 + np.asarray(m_of_z(z_i), float)
                eff_amp = float(np.trapezoid(w_z * n_i, z_i))
                n_eff = np.maximum(w_z * n_i, 0.0)
                n_eff /= np.trapezoid(n_eff, z_i)
                nz_t[lk] = (z_i, n_eff)
                mk = f"m_{i}"
                if mk in self._name_idx:
                    theta_t[self._name_idx[mk]] += eff_amp - 1.0
        if m_per_bin is not None:
            items = (
                m_per_bin.items()
                if isinstance(m_per_bin, dict)
                else enumerate(m_per_bin)
            )
            for i, mv in items:
                mk = f"m_{int(i)}"
                if mk in self._name_idx:
                    theta_t[self._name_idx[mk]] += float(mv)

        eval_nz = self._get_eval_nz_jit()
        arr_t = jnp.asarray(self._nz_dict_to_limber_array(nz_t), dtype=float)
        arr_c = jnp.asarray(self._nz_dict_to_limber_array(nz_c), dtype=float)
        d_true = np.asarray(eval_nz(arr_t, jnp.asarray(theta_t)), dtype=float)
        d_cal = np.asarray(eval_nz(arr_c, jnp.asarray(self.theta0)), dtype=float)
        dd = d_true - d_cal
        res = self.bias_from_delta_d(dd, label=label)
        return FisherBiasResult(
            **{**res.__dict__, "wall_ms": (time.perf_counter() - t0) * 1000.0}
        )

    def bias_from_psf(
        self,
        alpha: float | list[float],
        beta: float | list[float],
        eta: float | list[float] | None = None,
        *,
        rho_templates: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]
        | None = None,
        psf_sacc: Any | None = None,
        grid: str | None = "reporting",
        label: str = "",
    ) -> FisherBiasResult:
        """Compute real-space cosmological shift from additive PSF leakage
        ``(alpha, beta[, eta])`` on ``xi_pm`` using the exact :class:`PsfLeakage`
        formula."""
        from .perturbations import psf_leakage_delta_d

        t0 = time.perf_counter()
        if self.space != "real":
            raise ValueError(
                "PSF leakage (alpha, beta, eta x rho_k) is defined on real-space xi_pm; "
                "initialize FisherBiasCalculator with space='real'."
            )
        dd = psf_leakage_delta_d(
            self._kept_sacc,
            rows=self.model.vector.rows,
            alpha=alpha,
            beta=beta,
            eta=eta,
            rho_templates=rho_templates,
            psf_sacc=psf_sacc or self.sacc,
            grid=grid,
        )
        res = self.bias_from_delta_d(dd, label=label)
        return FisherBiasResult(
            **{**res.__dict__, "wall_ms": (time.perf_counter() - t0) * 1000.0}
        )

    def response_table(
        self,
        params: list[str] | None = None,
        *,
        mode: str = "data_shift",
    ) -> dict[str, dict[str, float]]:
        """Per-unit linear sensitivity ``d(S8, Omega_m, sigma8) / d(param)``
        (raw and in units of ``sigma_Fisher``).

        - ``mode='data_shift'``: sky parameter increases by +1 while prior stays fixed
          (``d_der / d_nu = R_der @ J[:, k]``).
        - ``mode='prior_shift'``: Gaussian prior mean increases by +1 while data stay
          fixed (``d_der / d_mu = (D F^-1 P)[:, k]``).
        """
        selected = list(self.names) if params is None else list(params)
        out: dict[str, dict[str, float]] = {}
        for name in selected:
            if name not in self._name_idx:
                continue
            k = self._name_idx[name]
            if mode == "data_shift":
                vec = self.response_derived @ self.jacobian[:, k]
            elif mode == "prior_shift":
                vec = self.prior_response_derived[:, k]
            else:
                raise ValueError(
                    f"mode must be 'data_shift' or 'prior_shift', got {mode!r}"
                )
            out[name] = {
                "dS8": float(vec[1]),
                "dS8_sigma": float(vec[1] / self.fisher_sigma["S8"]),
                "dOmega_m": float(vec[2]),
                "dOmega_m_sigma": float(vec[2] / self.fisher_sigma["Omega_m"]),
                "dsigma8": float(vec[0]),
                "dsigma8_sigma": float(vec[0] / self.fisher_sigma["sigma8"]),
                "prior_sd": float(self.prior_sd[k]),
                "post_over_prior": float(self.param_sd[k] / self.prior_sd[k]),
            }
        return out
