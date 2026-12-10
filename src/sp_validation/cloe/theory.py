"""Pure-JAX CLOE forward model: cosmology, P(k), Limber projection, and SACC prediction.

Delegates cosmology background, CosmoPower-JAX HMcode-2020 + feedback P(k),
lensing efficiency, and Limber projection to ``cloelib``'s traced classes
(:mod:`cloelib.cosmology.cosmopower_jax_traced`, :mod:`cloelib.observables.photo`,
:class:`~cloelib.summary_statistics.angular_two_point.AngularTwoPoint`), and
redshift shifts / additive systematics to :mod:`.systematics`.

Importing this module enables JAX's 64-bit mode (``jax_enable_x64``) process-wide.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS
from cloelib.cosmology.cosmopower_jax_traced import (
    MEAD2020_LOG_T_AGN,
    TracedBackground,
    TracedNonLinearPerturbations,
    density_tables,
)
from cloelib.cosmology.cosmopower_jax_traced import sigma8 as _cloelib_sigma8
from cloelib.observables.photo import PositionsTracer, ShearTracer
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

from .. import sacc_io
from .. import theory as fiducial_theory
from . import operators
from .data import FAMILY, XI_STAT, ZERO_COSMO_TYPES, Block, DataVector, tracer_label
from .systematics import NzShiftModel

jax.config.update("jax_enable_x64", True)

#: Engine name -> (P(k) backend, nonlinear model) in cloelib.
ENGINES: dict[str, tuple[str, str]] = {
    "cosmopower_mead2020_feedback": ("cosmopower_jax", "mead2020_feedback"),
    "camb_mead2020": ("camb", "mead2020"),
}
#: Highest redshift each P(k) backend is trained on.
Z_TRAINED: dict[str, float] = {"cosmopower_jax": 5.0, "camb": np.inf}
Z_STEP = 0.002
Z_MARGIN = 0.2
N_PK_REDSHIFTS = 100
K_RANGE = (1e-4, 50.0)
N_K = 400

#: CCL's physical constants (ccl_constants.h) for the NLA normalisation.
GNEWT = 6.6743e-11
MPC_TO_METER = 3.085677581491367e22
SOLAR_MASS = 1.988409871e30
RHO_CRITICAL = (
    (3 * 100 * 100) / (8 * math.pi * GNEWT) * (1000 * 1000 * MPC_TO_METER / SOLAR_MASS)
)
C1_RHO_CRIT = 5e-14 * RHO_CRITICAL

#: Reference ln 10^10 A_s at which the S8 basis evaluates the sigma8 network.
REFERENCE_LOGA = 3.044


def default_correction_reference() -> dict[str, float]:
    """Reference cosmology for dark-matter-only ``mead2020`` from ``analysis_cosmology.json``."""
    ref = fiducial_theory.load_analysis_cosmology()
    h2 = ref.h**2
    omega_nu = nu_density_today(ref.m_nu) / h2
    omega_c = ref.Omega_m - ref.Omega_b - omega_nu
    cosmo = {
        "omch2": jnp.asarray(omega_c * h2, dtype=float),
        "ombh2": jnp.asarray(ref.Omega_b * h2, dtype=float),
        "h": jnp.asarray(ref.h, dtype=float),
        "n_s": jnp.asarray(ref.n_s, dtype=float),
        "logT": jnp.asarray(MEAD2020_LOG_T_AGN, dtype=float),
    }
    log_a = float(
        _resolve_log_a_from_s8(
            cosmo, jnp.asarray(ref.S8, dtype=float), ref.m_nu, "mead2020", False
        )
    )
    return {
        "Omega_c": float(omega_c),
        "Omega_b": float(ref.Omega_b),
        "h": float(ref.h),
        "n_s": float(ref.n_s),
        "A_s": float(1e-10 * math.exp(log_a)),
    }


#: Core cosmological parameters (with either ``logA`` or ``S8`` first).
COSMOLOGY_BASE = ("omch2", "ombh2", "h", "n_s")
DERIVED = ("sigma8", "S8", "Omega_m")


def camb_background(cosmology: dict[str, float]):
    """cloelib's CAMB background of a flat LCDM cosmology with one massive neutrino."""
    from cloelib.cosmology.camb_cosmology import CAMBBackground

    m_nu = float(cosmology["m_nu"])
    return CAMBBackground(
        H0=100 * cosmology["h"],
        Omega_b0=cosmology["Omega_b"],
        Omega_cdm0=cosmology["Omega_c"],
        Omega_k0=0.0,
        As=cosmology["A_s"],
        ns=cosmology["n_s"],
        mnu=m_nu,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.545,
        N_mnu=int(m_nu > 0),
    )


def nu_density_today(m_nu: float) -> float:
    """Present-day massive-neutrino physical density ``omega_nu(0)`` for one species."""
    return float(density_tables(float(m_nu), int(m_nu > 0))[1][-1])


class Grid:
    """Evaluation grids for Limber projection and P(k) tables up to ``z_top``."""

    def __init__(self, z_top: float, engine: str):
        if engine not in ENGINES:
            raise ValueError(
                f"unknown engine {engine!r}; choose from {sorted(ENGINES)}"
            )
        self.engine = engine
        self.pk, self.nonlinear_model = ENGINES[engine]
        self.z = Z_STEP * np.arange(1, int(np.ceil((z_top + Z_MARGIN) / Z_STEP)) + 1)
        z_pk = np.linspace(0.0, self.z[-1], N_PK_REDSHIFTS)
        trained = Z_TRAINED[self.pk]
        if trained < z_pk[-1]:
            near = np.flatnonzero(np.abs(z_pk - trained) <= 1e-3 * np.diff(z_pk).min())
            if near.size:
                z_pk[near[0]] = trained
            else:
                z_pk = np.unique(np.r_[z_pk, trained])
        self.z_pk = z_pk
        self.ks = np.geomspace(*K_RANGE, N_K)
        self.c1_rho_crit = C1_RHO_CRIT


def _make_background(cosmo: dict, m_nu: float) -> TracedBackground:
    h = cosmo["h"]
    h2 = h**2
    return TracedBackground(
        H0=100.0 * h,
        Omega_b0=cosmo["ombh2"] / h2,
        Omega_cdm0=cosmo["omch2"] / h2,
        Omega_k0=0.0,
        As=1e-10 * jnp.exp(cosmo["logA"]),
        ns=cosmo["n_s"],
        mnu=m_nu,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.545,
        N_mnu=int(m_nu > 0),
    )


def _resolve_log_a_from_s8(
    cosmo: dict, s8_val, m_nu: float, nonlinear_model: str, feedback: bool
):
    """Map ``S8`` to ``ln 10^10 A_s`` using cloelib's ``sigma8`` network."""
    ref = {**cosmo, "logA": jnp.asarray(REFERENCE_LOGA)}
    bg = _make_background(ref, m_nu)
    sigma = _cloelib_sigma8(
        bg,
        ref["logT"] if feedback else None,
        nonlinear_model,
    )
    target = s8_val / jnp.sqrt(bg.Omega_m0 / 0.3)
    return REFERENCE_LOGA + 2.0 * jnp.log(target / sigma)


def normalize_cosmology(params: dict, *, feedback: bool = True) -> dict[str, float]:
    """Convert either CLOE native or UNIONS fiducial cosmology dicts to CLOE native keys.

    Accepts ``(omch2, ombh2)``, ``(Omega_c, Omega_b)``, or ``(Omega_m, Omega_b)``;
    amplitude as ``logA``, ``A_s``, ``S8``, ``sigma_8``, or ``sigma8``; feedback as
    ``HMCode_logT_AGN`` or ``logT_AGN``. Enforces flat LCDM (``w0 = -1, wa = 0``).
    """
    p = dict(params)
    if not np.isclose(float(p.get("w0", -1.0)), -1.0) or not np.isclose(
        float(p.get("wa", 0.0)), 0.0
    ):
        raise ValueError(
            "CLOE-JAX CosmoPower emulator supports flat LCDM only (w0=-1, wa=0)"
        )
    h = float(p["h"])
    m_nu = float(p.get("m_nu", 0.06))
    nu_today = nu_density_today(m_nu)
    if "ombh2" in p and "omch2" in p:
        ombh2 = float(p["ombh2"])
        omch2 = float(p["omch2"])
        omega_m = (omch2 + ombh2 + nu_today) / h**2
    elif "Omega_c" in p and "Omega_b" in p:
        ombh2 = float(p["Omega_b"]) * h**2
        omch2 = float(p["Omega_c"]) * h**2
        omega_m = (omch2 + ombh2 + nu_today) / h**2
    elif "Omega_m" in p and "Omega_b" in p:
        omega_m = float(p["Omega_m"])
        ombh2 = float(p["Omega_b"]) * h**2
        omch2 = omega_m * h**2 - ombh2 - nu_today
    else:
        raise ValueError(
            "params must provide (omch2, ombh2), (Omega_c, Omega_b), or (Omega_m, Omega_b)"
        )

    out: dict[str, float] = {
        "omch2": omch2,
        "ombh2": ombh2,
        "h": h,
        "n_s": float(p["n_s"]),
        "m_nu": m_nu,
    }
    if "logA" in p:
        out["logA"] = float(p["logA"])
    elif "A_s" in p:
        out["logA"] = float(np.log(1e10 * float(p["A_s"])))
    elif "S8" in p:
        out["S8"] = float(p["S8"])
    elif "sigma_8" in p or "sigma8" in p:
        s8 = float(p.get("sigma_8", p.get("sigma8"))) * np.sqrt(omega_m / 0.3)
        out["S8"] = float(s8)
    else:
        raise ValueError("params must provide one of logA, A_s, S8, sigma_8, or sigma8")

    if feedback:
        if "HMCode_logT_AGN" in p:
            out["HMCode_logT_AGN"] = float(p["HMCode_logT_AGN"])
        elif "logT_AGN" in p:
            out["HMCode_logT_AGN"] = float(p["logT_AGN"])
        else:
            raise ValueError(
                "feedback engine requires HMCode_logT_AGN (or logT_AGN) in params"
            )
    return out


_COSMOLOGY_INPUT_KEYS = frozenset(
    {
        "omch2",
        "ombh2",
        "Omega_c",
        "Omega_m",
        "Omega_b",
        "h",
        "n_s",
        "m_nu",
        "logA",
        "A_s",
        "S8",
        "sigma_8",
        "sigma8",
        "HMCode_logT_AGN",
        "logT_AGN",
        "w0",
        "wa",
    }
)


def in_emulator_box(
    params: dict, *, engine: str = "cosmopower_mead2020_feedback"
) -> bool:
    """Whether cosmology ``params`` (CLOE or UNIONS keys, ``logA`` or ``S8``) lies
    inside the CosmoPower-JAX emulator training box."""
    _, nonlinear_model = ENGINES[engine]
    feedback = nonlinear_model == "mead2020_feedback"
    norm = normalize_cosmology(params, feedback=feedback)
    log_t = float(norm.get("HMCode_logT_AGN", MEAD2020_LOG_T_AGN))
    checks = {
        "ombh2": norm["ombh2"],
        "omch2": norm["omch2"],
        "H0": 100.0 * norm["h"],
        "ns": norm["n_s"],
        "logT_AGN": log_t,
    }
    if norm["m_nu"] > 0:
        checks["mnu"] = norm["m_nu"]
    for name, val in checks.items():
        lo, hi = CP_EMULATOR_BOUNDS[name]
        if not (lo <= val <= hi):
            return False
    if "S8" in norm:
        cosmo = {
            "omch2": jnp.asarray(norm["omch2"], dtype=float),
            "ombh2": jnp.asarray(norm["ombh2"], dtype=float),
            "h": jnp.asarray(norm["h"], dtype=float),
            "n_s": jnp.asarray(norm["n_s"], dtype=float),
            "logT": jnp.asarray(log_t, dtype=float),
        }
        log_a = float(
            jax.jit(
                lambda s8: _resolve_log_a_from_s8(
                    cosmo, s8, norm["m_nu"], nonlinear_model, feedback
                )
            )(jnp.asarray(norm["S8"], dtype=float))
        )
    else:
        log_a = float(norm["logA"])
    lo, hi = CP_EMULATOR_BOUNDS["lnAs"]
    return bool(lo <= log_a <= hi)


class CloeTheory:
    """Pure-JAX forward model from parameter values to ``C_ell``, bandpowers, and
    derived parameters for one :class:`~.data.DataVector`.

    Supports both ``logA`` and ``S8`` amplitude parameterisations natively,
    realized-mean ``n(z)`` shifts via :class:`~.systematics.NzShiftModel`, NLA
    intrinsic alignments, multiplicative shear bias, linear galaxy bias,
    magnification bias, and any :class:`~.systematics.AdditiveSystematic`
    attached to ``data_vector``.
    """

    def __init__(
        self,
        data_vector: DataVector,
        *,
        s8_basis: bool = False,
        m_nu: float = 0.06,
        correction_reference: dict[str, float] | None = None,
        newton_steps: int = 16,
        shift_bracket: float | None = None,
        limber_precision: str = "double",
    ):
        self.vector = data_vector
        self.s8_basis = bool(s8_basis)
        self.m_nu = float(m_nu)
        self.limber_precision = limber_precision
        self.grid = Grid(
            max(z[-1] for z, _ in data_vector.nz.values()), data_vector.engine
        )
        self.nonlinear_model = self.grid.nonlinear_model
        self.feedback = self.nonlinear_model == "mead2020_feedback"
        self.include_mag_bias = bool(data_vector.include_mag_bias)
        self.gc_bins = list(data_vector.gc_bins)
        self.wl_bins = list(data_vector.wl_bins)
        self.ells = np.asarray(data_vector.ells, dtype=float)
        self.ia_z_pivot = float(data_vector.ia_z_pivot)
        self.c1_rho_crit = float(self.grid.c1_rho_crit)
        self.emulator_log_t_agn = MEAD2020_LOG_T_AGN

        self.tracers = [f"G{i}" for i in self.gc_bins] + [f"L{i}" for i in self.wl_bins]
        self._g_idx = [i for i, t in enumerate(self.tracers) if t[0] == "G"]
        self._l_idx = [i for i, t in enumerate(self.tracers) if t[0] == "L"]
        column = {t: i for i, t in enumerate(self.tracers[j] for j in self._g_idx)}
        column.update(
            {t: i for i, t in enumerate(self.tracers[j] for j in self._l_idx)}
        )
        self._slots = []
        for a, b in data_vector.pairs:
            if a[0] + b[0] == "LG":
                a, b = b, a
            self._slots.append((a[0] + b[0], column[a], column[b]))

        self._operators = np.asarray(data_vector.operators, float)
        if self._operators.shape[2] != len(self.ells):
            raise ValueError("operators do not act on the multipole nodes")
        self._selection = np.asarray(data_vector.indices)

        self.z = np.asarray(self.grid.z, float)
        self.z_tab = np.asarray(self.grid.z_pk, float)
        self.nz_model = NzShiftModel(
            self.tracers,
            data_vector.nz,
            self.z,
            newton_steps=newton_steps,
            shift_bracket=shift_bracket,
        )

        self.correction_reference = None
        if not self.feedback:
            ref = (
                default_correction_reference()
                if correction_reference is None
                else correction_reference
            )
            self.correction_reference = {
                k: float(ref[k]) for k in ("Omega_c", "Omega_b", "h", "n_s", "A_s")
            }

    @classmethod
    def parameter_spec(
        cls, data_vector: DataVector, *, s8_basis: bool = False
    ) -> tuple[set[str], set[str]]:
        """Return ``(required, allowed)`` parameter name sets for ``data_vector``."""
        _, nonlinear_model = ENGINES[data_vector.engine]
        feedback = nonlinear_model == "mead2020_feedback"
        amp = "S8" if s8_basis else "logA"
        required = {"m_nu", amp, *COSMOLOGY_BASE}
        required |= {f"bias_{i}" for i in data_vector.gc_bins}
        if data_vector.include_mag_bias:
            required |= {f"mag_slope_{i}" for i in data_vector.gc_bins}
        allowed = set(required)
        if feedback:
            allowed.add("HMCode_logT_AGN")
        allowed |= {
            f"{p}_{f}_{i}"
            for p in ("delta_z", "stretch")
            for f, bins in (("G", data_vector.gc_bins), ("L", data_vector.wl_bins))
            for i in bins
        }
        if data_vector.wl_bins:
            allowed |= {"A_IA", "eta_IA"} | {f"m_{i}" for i in data_vector.wl_bins}
        for sys in data_vector.systematics:
            allowed |= sys.parameter_names(data_vector.wl_bins, data_vector.gc_bins)
        return required, allowed

    def cosmology(self, get_param) -> dict:
        """Resolved cosmology dict with ``logA`` (converting from ``S8`` if needed)."""
        cosmo = dict(
            omch2=get_param("omch2", np.nan),
            ombh2=get_param("ombh2", np.nan),
            h=get_param("h", np.nan),
            n_s=get_param("n_s", np.nan),
            logT=get_param("HMCode_logT_AGN", self.emulator_log_t_agn),
        )
        if self.s8_basis:
            cosmo["logA"] = _resolve_log_a_from_s8(
                cosmo,
                get_param("S8", np.nan),
                self.m_nu,
                self.nonlinear_model,
                self.feedback,
            )
        else:
            cosmo["logA"] = get_param("logA", np.nan)
        return cosmo

    def _make_perturbations(self, bg: TracedBackground, cosmo: dict):
        return TracedNonLinearPerturbations(
            bg,
            None,
            self.z_tab,
            log10TAGN=cosmo["logT"] if self.feedback else None,
            nonlinear_model=self.nonlinear_model,
            correction_reference=self.correction_reference,
            limber_precision=self.limber_precision,
        )

    def _project(self, get_param, pert, nz):
        z = self.z
        names = self.tracers
        pos = {
            f"b1_photo_bin{i}": get_param(f"bias_{names[j][1:]}", np.nan)
            for i, j in enumerate(self._g_idx)
        }
        for i in range(len(self._g_idx)):
            pos.update(
                {
                    f"dz_pos_{i + 1}": 0.0,
                    f"width_pos_{i + 1}": 1.0,
                    f"magnification_bias_{i + 1}": 0.0,
                }
            )
        she = {
            "AIA": get_param("A_IA", 0.0),
            "CIA": self.c1_rho_crit,
            "EtaIA": get_param("eta_IA", 0.0),
            "z0IA": self.ia_z_pivot,
        }
        for i, j in enumerate(self._l_idx):
            she.update(
                {
                    f"multiplicative_bias_{i + 1}": get_param(f"m_{names[j][1:]}", 0.0),
                    f"dz_shear_{i + 1}": 0.0,
                    f"width_shear_{i + 1}": 1.0,
                }
            )
        tracers = {}
        if self._g_idx:
            galaxies = nz[jnp.asarray(self._g_idx)]
            tracers["G"] = PositionsTracer(pert, galaxies, z, "per_bin", pos)
            if self.include_mag_bias:
                mag = dict(pos)
                for i, j in enumerate(self._g_idx):
                    mag[f"b1_photo_bin{i}"] = 0.0
                    mag[f"magnification_bias_{i + 1}"] = (
                        5.0 * get_param(f"mag_slope_{names[j][1:]}", np.nan) - 2.0
                    )
                tracers["M"] = PositionsTracer(pert, galaxies, z, "per_bin", mag)
        if self._l_idx:
            tracers["L"] = ShearTracer(
                pert, nz[jnp.asarray(self._l_idx)], z, she, ia_model="NLA"
            )

        ells = jnp.asarray(self.ells)
        tensors = {}

        def tensor(family):
            if family not in tensors:
                tensors[family] = AngularTwoPoint(
                    tracers[family[0]], tracers[family[1]]
                ).get_Cl_tensor(ells, 0, pert.k)
            return tensors[family]

        cls = jnp.stack([tensor(f)[:, i, j] for f, i, j in self._slots])
        if self.include_mag_bias:
            kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2
            extra = []
            for family, i, j in self._slots:
                a, b = family
                val = jnp.zeros_like(ells)
                if a == "G":
                    val = val + tensor("M" + b)[:, i, j] * kappa
                if b == "G":
                    val = val + tensor(a + "M")[:, i, j] * kappa
                if a == "G" and b == "G":
                    val = val + tensor("MM")[:, i, j] * kappa**2
                extra.append(val)
            cls = cls + jnp.stack(extra)
        return cls

    def spectra(self, get_param, *, lnp=None):
        """``(C_ell_nodes, status)`` where ``status`` holds ``residual`` and ``in_box``."""
        cosmo = self.cosmology(get_param)
        bg = _make_background(cosmo, self.m_nu)
        pert = self._make_perturbations(bg, cosmo)
        if lnp is not None:
            pert.lnp = lnp
        nz, residual = self.nz_model.evaluate(get_param)
        cls = self._project(get_param, pert, nz)
        return cls, dict(residual=residual, in_box=pert.in_box())

    def predict_vector(self, get_param):
        """Predicted kept data vector (with attached systematics) and status dict."""
        cls, status = self.spectra(get_param)
        bands = jnp.einsum("pbl,pl->pb", self._operators, cls).reshape(-1)
        vec = bands[self._selection]
        for sys in self.vector.systematics:
            vec = sys.apply(vec, get_param, self.wl_bins)
        return vec, status

    def derived(self, get_param):
        """``(sigma8, S8, Omega_m)`` at the cosmology of ``get_param``."""
        cosmo = self.cosmology(get_param)
        bg = _make_background(cosmo, self.m_nu)
        pert = self._make_perturbations(bg, cosmo)
        sigma8 = pert.sigma8_0()
        omega_m = bg.Omega_m0
        return jnp.stack([sigma8, sigma8 * jnp.sqrt(omega_m / 0.3), omega_m])


# --------------------------------------------------------------------------- #
# Pure-theory entry points: predict_cl and predict (full SACC)
# --------------------------------------------------------------------------- #
def _fixed_params_for(params: dict, data_vector: DataVector) -> dict[str, float]:
    """Normalize ``params`` and retain only keys consumed by ``data_vector``."""
    _, nonlinear_model = ENGINES[data_vector.engine]
    out = normalize_cosmology(params, feedback=(nonlinear_model == "mead2020_feedback"))
    s8_basis = "S8" in out
    _, allowed = CloeTheory.parameter_spec(data_vector, s8_basis=s8_basis)
    for k, val in params.items():
        if k not in _COSMOLOGY_INPUT_KEYS and k in allowed:
            out[k] = float(val)
    return out


def predict_cl(
    params: dict,
    pairs: list[tuple[str, str]],
    nz: dict[str, tuple[np.ndarray, np.ndarray]],
    lmax: int,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    ia_z_pivot: float = 0.62,
    magnification: bool = False,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute ``(n_pair, lmax + 1)`` angular power spectra and derived parameters."""
    vec = DataVector(
        [Block("cl", pairs, np.ones((1, int(lmax) + 1)))],
        nz,
        engine=engine,
        ia_z_pivot=ia_z_pivot,
        magnification=magnification,
    )
    fixed = _fixed_params_for(params, vec)
    kw = {}
    if correction_reference is not None:
        kw["correction_reference"] = correction_reference
    theory = CloeTheory(vec, s8_basis=("S8" in fixed), m_nu=fixed["m_nu"], **kw)

    def get_param(name, default):
        return jnp.asarray(fixed.get(name, default), dtype=float)

    nodes, status = jax.jit(lambda _: theory.spectra(get_param))(jnp.zeros(0))
    if enforce_box and not bool(status["in_box"]):
        raise ValueError(
            "cosmology is outside the CosmoPower-JAX emulator training box"
        )
    cl = np.asarray(nodes) @ operators.interpolation_matrix(vec.ells, int(lmax)).T
    derived_vals = np.asarray(
        jax.jit(lambda _: theory.derived(get_param))(jnp.zeros(0))
    )
    return cl, dict(zip(DERIVED, derived_vals.tolist()))


def predict(
    params: dict,
    s,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    ia_z_pivot: float = 0.62,
    magnification: bool = False,
    xi_operator: str = "hankel",
    xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    cosebis_n_fine: int = operators.DEFAULT_COSEBIS_NFINE,
    cosebis_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
) -> np.ndarray:
    """Pure CLOE-JAX theory prediction for every row of SACC ``s``.

    Returns a 1-D array shaped like ``s.mean`` in ``s.data`` order: harmonic
    E-mode spectra, real-space ``xi_pm`` on every grid, and COSEBIs ``E_n`` for
    every scale cut; exact zeros for B-modes and PSF ``rho``/``tau``.
    """
    out = np.zeros(len(s.mean), dtype=float)
    cl_groups, xi_groups, cos_groups = {}, {}, {}
    unique_pairs = {}
    lmax = 0

    for i, dp in enumerate(s.data):
        dt = dp.data_type
        if dt in ZERO_COSMO_TYPES:
            continue
        pair = tuple(map(tracer_label, dp.tracers))
        if dt in FAMILY:
            key = (dt, pair, id(dp.tags.get("window")))
            cl_groups.setdefault(key, []).append(i)
        elif dt in XI_STAT:
            key = (dt, pair, dp.tags.get("grid"))
            xi_groups.setdefault(key, []).append(i)
            lmax = max(lmax, int(xi_lmax))
        elif dt == sacc_io.COSEBI_EE:
            key = (pair, float(dp.tags["theta_min"]), float(dp.tags["theta_max"]))
            cos_groups.setdefault(key, []).append(i)
            lmax = max(lmax, int(cosebis_lmax))
        else:
            raise ValueError(f"cloe.predict has no theory for data type {dt!r}")
        unique_pairs.setdefault(pair, len(unique_pairs))

    if not unique_pairs:
        return out

    cl_windows = {}
    for key, rows in cl_groups.items():
        w = s.get_bandpower_windows(rows)
        cl_windows[key] = w
        lmax = max(lmax, int(w.values.max()))

    nz = {
        tracer_label(n): (t.z, t.nz)
        for n, t in s.tracers.items()
        if getattr(t, "nz", None) is not None
    }
    cl, _ = predict_cl(
        params,
        list(unique_pairs),
        nz,
        lmax,
        engine=engine,
        ia_z_pivot=ia_z_pivot,
        magnification=magnification,
        enforce_box=enforce_box,
        correction_reference=correction_reference,
    )

    for key, rows in cl_groups.items():
        _, pair, _ = key
        w = cl_windows[key]
        out[rows] = w.weight.T @ cl[unique_pairs[pair], w.values.astype(int)]

    for (dt, pair, _), rows in xi_groups.items():
        pts = [s.data[i] for i in rows]
        op = operators.xi_points(XI_STAT[dt], pts, int(xi_lmax), xi_operator)
        out[rows] = op @ cl[unique_pairs[pair], : op.shape[1]]

    for (pair, tmin, tmax), rows in cos_groups.items():
        modes = [int(s.data[i].tags["n"]) for i in rows]
        full_op = operators.cosebis(
            tmin,
            tmax,
            max(modes),
            int(cosebis_lmax),
            n_fine=cosebis_n_fine,
            xi_operator=xi_operator,
        )
        op = full_op[[m - 1 for m in modes]]
        out[rows] = op @ cl[unique_pairs[pair], : op.shape[1]]

    return out
