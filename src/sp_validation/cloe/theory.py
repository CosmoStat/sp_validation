"""Pure-JAX CLOE forward model: cosmology, P(k), Limber projection, and SACC prediction.

Delegates cosmology background, CosmoPower-JAX HMcode-2020 + feedback P(k),
and tracer radial kernels to ``cloelib``'s traced classes
(:mod:`cloelib.cosmology.cosmopower_jax_traced`, :mod:`cloelib.observables.photo`),
projects all unique tracer pairs via a single shared Limber GEMM, and applies
redshift shifts and additive systematics via :mod:`.systematics`.

Importing this module enables JAX's 64-bit mode (``jax_enable_x64``) process-wide.
"""

from __future__ import annotations

import functools
import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.auxiliary.math_utils import simpsons_weights_avg
from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS
from cloelib.cosmology.cosmopower_jax_traced import (
    MEAD2020_LOG_T_AGN,
    TracedBackground,
    TracedNonLinearPerturbations,
    density_tables,
)
from cloelib.cosmology.cosmopower_jax_traced import _linear as _cloelib_linear
from cloelib.cosmology.cosmopower_jax_traced import sigma8 as _cloelib_sigma8
from cloelib.observables.photo import PositionsTracer, ShearTracer

from .. import sacc_io
from .. import theory as fiducial_theory
from . import networks, operators
from .data import STATISTICS, ZERO_COSMO_TYPES, Block, DataVector, tracer_label
from .nlbias import NonlinearBiasEngine
from .systematics import NzShiftModel
from .tatt import TATTEngine

jax.config.update("jax_enable_x64", True)
# Keep float32 emulator matmuls (CosmoPower-JAX) in full IEEE-754 FP32 on
# Ampere/Hopper GPUs rather than 10-bit TF32, preserving CPU/GPU parity.
jax.config.update("jax_default_matmul_precision", "highest")
# cloelib reads the pinned emulator networks (networks.py), wherever it is installed.
networks.use_pinned()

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


@functools.partial(jax.jit, static_argnums=(2, 3, 4))
def _jit_resolve_log_a_from_s8(
    cosmo: dict, s8_val, m_nu: float, nonlinear_model: str, feedback: bool
):
    return _resolve_log_a_from_s8(cosmo, s8_val, m_nu, nonlinear_model, feedback)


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
        "z_pivot_IA",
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
            _jit_resolve_log_a_from_s8(
                cosmo,
                jnp.asarray(norm["S8"], dtype=float),
                norm["m_nu"],
                nonlinear_model,
                feedback,
            )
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
    and pure-JAX one-loop TATT intrinsic alignments, linear and one-loop
    Eulerian nonlinear galaxy bias, magnification bias, and any
    :class:`~.systematics.AdditiveSystematic` attached to ``data_vector``.

    Multiplicative shear bias scales shear spectra by ``(1 + m_i)(1 + m_j)`` and
    galaxy-galaxy lensing by ``(1 + m_i)``. ``m_<i>`` sets one source bin and
    ``m`` is shared by every bin without its own.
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
        subtract_sig4: bool | None = None,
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
        self.include_nl_bias = bool(data_vector.include_nl_bias)
        self.nlbias_coevolution = bool(data_vector.nlbias_coevolution)
        self.ia_model = str(data_vector.ia_model)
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
        # Sign with which shear B-modes (e.g. TATT II-BB) enter each slot:
        # +1 for xi_+, -1 for xi_-, 0 for harmonic EE / GL / GG / gammat / w.
        self._bb_sign = [
            1.0
            if k.startswith(f"{sacc_io.XI_PLUS}:")
            else (-1.0 if k.startswith(f"{sacc_io.XI_MINUS}:") else 0.0)
            for k in data_vector.keys
        ]
        self._has_bb_slots = any(s != 0.0 for s in self._bb_sign)

        self._operators = np.asarray(data_vector.operators, float)
        if self._operators.shape[2] != len(self.ells):
            raise ValueError("operators do not act on the multipole nodes")
        self._selection = np.asarray(data_vector.indices, dtype=np.intp)

        # Precompute minimal unique unordered window-pair indices for single-GEMM
        # Limber projection. Galaxy bias (G) and magnification (M) stay separate
        # so magnification legs carry their kappa = ell*(ell+1)/(ell+0.5)^2 factor.
        n_g = len(self._g_idx)
        g_off = 0
        m_off = n_g if self.include_mag_bias else -1
        l_off = (2 * n_g) if self.include_mag_bias else n_g
        pair_map: dict[tuple[int, int], int] = {}
        limber_u: list[int] = []
        limber_v: list[int] = []

        def _add_pair(u: int, v: int) -> int:
            key = (u, v) if u <= v else (v, u)
            idx = pair_map.get(key)
            if idx is None:
                idx = len(limber_u)
                pair_map[key] = idx
                limber_u.append(key[0])
                limber_v.append(key[1])
            return idx

        # Per-slot recipe: tuple of (pair_idx, prefactor_kind)
        self._slot_terms: list[tuple[tuple[int, str], ...]] = []
        for family, i, j in self._slots:
            terms_slot: list[tuple[int, str]] = []
            if family == "GG":
                terms_slot.append((_add_pair(g_off + i, g_off + j), "1"))
                if self.include_mag_bias:
                    terms_slot.append((_add_pair(m_off + i, g_off + j), "kappa"))
                    terms_slot.append((_add_pair(g_off + i, m_off + j), "kappa"))
                    terms_slot.append((_add_pair(m_off + i, m_off + j), "kappa_sq"))
            elif family == "GL":
                terms_slot.append((_add_pair(g_off + i, l_off + j), "spin2"))
                if self.include_mag_bias:
                    terms_slot.append((_add_pair(m_off + i, l_off + j), "spin2_kappa"))
            elif family == "LL":
                terms_slot.append((_add_pair(l_off + i, l_off + j), "spin2_sq"))
            else:
                raise ValueError(f"unsupported slot family {family!r}")
            self._slot_terms.append(tuple(terms_slot))
        self._limber_u = np.array(limber_u, dtype=np.int32)
        self._limber_v = np.array(limber_v, dtype=np.int32)

        self.z = np.asarray(self.grid.z, float)
        self.z_tab = np.asarray(self.grid.z_pk, float)
        self._simpson_w = np.asarray(simpsons_weights_avg(len(self.z)), dtype=float)
        self.nz_model = NzShiftModel(
            self.tracers,
            data_vector.nz,
            self.z,
            newton_steps=newton_steps,
            shift_bracket=shift_bracket,
        )
        k_pt = np.geomspace(*K_RANGE, 600)
        self._nlbias_engine = (
            NonlinearBiasEngine(k_pt) if self.include_nl_bias else None
        )
        self._tatt_engine = (
            TATTEngine(k_pt, include_bmodes=self._has_bb_slots)
            if (self.ia_model == "TATT" and self._l_idx)
            else None
        )
        # Subtract the k-independent sig4 shot-noise floor per slot: enabled on
        # harmonic C_ell^gg per McDonald & Roy (2009), disabled on real-space
        # w(theta > 0) where a constant C_ell offset transforms to delta_D(theta) = 0
        # and finite-lmax truncation would create Gibbs ringing.
        self._slot_subtract_sig4 = [
            (not k.startswith(f"{sacc_io.W_THETA}:"))
            if subtract_sig4 is None
            else bool(subtract_sig4)
            for k in data_vector.keys
        ]
        self._nlbias_subtract_sig4 = all(self._slot_subtract_sig4)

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
        if data_vector.include_nl_bias:
            allowed |= {
                f"{p}_{i}"
                for p in ("b2", "bs2", "b3nl", "bk2")
                for i in data_vector.gc_bins
            }
        if feedback:
            allowed.add("HMCode_logT_AGN")
        allowed |= {
            f"{p}_{f}_{i}"
            for p in ("delta_z", "stretch")
            for f, bins in (("G", data_vector.gc_bins), ("L", data_vector.wl_bins))
            for i in bins
        }
        if data_vector.wl_bins:
            allowed |= {"A_IA", "eta_IA", "m"}
            if data_vector.ia_model == "TATT":
                allowed |= {"A2_IA", "eta2_IA", "b_TA"}
            allowed |= {f"m_{i}" for i in data_vector.wl_bins}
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
        shared_m = get_param("m", 0.0)
        for i, j in enumerate(self._l_idx):
            m = get_param(f"m_{names[j][1:]}", shared_m)
            she.update(
                {
                    f"multiplicative_bias_{i + 1}": m,
                    f"dz_shear_{i + 1}": 0.0,
                    f"width_shear_{i + 1}": 1.0,
                }
            )
        tracers = {}
        window_blocks = []
        w_mag = None
        if self._g_idx:
            galaxies = nz[jnp.asarray(self._g_idx)]
            tracers["G"] = PositionsTracer(pert, galaxies, z, "per_bin", pos)
            window_blocks.append(tracers["G"].get_window(z))
            if self.include_mag_bias:
                mag = dict(pos)
                for i, j in enumerate(self._g_idx):
                    mag[f"b1_photo_bin{i}"] = 0.0
                    mag[f"magnification_bias_{i + 1}"] = (
                        5.0 * get_param(f"mag_slope_{names[j][1:]}", np.nan) - 2.0
                    )
                tracers["M"] = PositionsTracer(pert, galaxies, z, "per_bin", mag)
                w_mag = tracers["M"].get_window_magnification(z)
                window_blocks.append(w_mag)
        if self._l_idx:
            tracers["L"] = ShearTracer(
                pert, nz[jnp.asarray(self._l_idx)], z, she, ia_model="NLA"
            )
            window_blocks.append(tracers["L"].get_window(z))

        # Single shared Limber P(k_lz, z) evaluation and single-GEMM contraction
        # across all unique window pairs needed by self._slots.
        ells = jnp.asarray(self.ells)
        bg = pert.background
        c_0 = SPEED_OF_LIGHT / 1000.0
        dz = float(z[1] - z[0])
        h_z = bg.hubble_parameter(z, units="km/s/Mpc")
        chi = bg.comoving_distance(z)
        chi2 = chi * chi
        weights = jnp.asarray(self._simpson_w, dtype=float)
        measure = (c_0 * dz) * weights / (h_z * chi2)
        k_lz = (ells[:, None] + 0.5) / chi[None, :]
        p_nl = pert.limber_matter_power_spectrum(k_lz, z)

        w_all = jnp.concatenate(window_blocks, axis=0)
        u_idx = jnp.asarray(self._limber_u)
        v_idx = jnp.asarray(self._limber_v)
        if getattr(pert, "limber_dtype", None) == jnp.float32:
            w32 = (weights / (h_z * chi2)).astype(jnp.float32)
            pair_w = (w_all[u_idx].astype(jnp.float32) * w32[None, :]) * w_all[
                v_idx
            ].astype(jnp.float32)
            c_pairs = (c_0 * dz) * (pair_w @ p_nl.astype(jnp.float32).T).astype(
                h_z.dtype
            )
        else:
            pair_w = (w_all[u_idx] * measure[None, :]) * w_all[v_idx]
            c_pairs = pair_w @ p_nl.T

        spin2 = (
            jnp.sqrt(jnp.clip((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0), 0.0))
            / (ells + 0.5) ** 2
        )
        kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2
        prefactors = {
            "1": None,
            "kappa": kappa,
            "kappa_sq": kappa * kappa,
            "spin2": spin2,
            "spin2_kappa": spin2 * kappa,
            "spin2_sq": spin2 * spin2,
        }
        slot_cls = []
        for terms_slot in self._slot_terms:
            acc = None
            for pidx, pkind in terms_slot:
                pf = prefactors[pkind]
                contrib = c_pairs[pidx] if pf is None else c_pairs[pidx] * pf
                acc = contrib if acc is None else (acc + contrib)
            slot_cls.append(acc)
        cls = jnp.stack(slot_cls)

        if self.include_nl_bias or self._tatt_engine is not None:
            k_pt = (
                self._nlbias_engine.k_in
                if self._nlbias_engine is not None
                else self._tatt_engine.k_in
            )
            lin = _cloelib_linear(bg)
            p_lin_z0 = jnp.asarray(
                lin.matter_power_spectrum(jnp.array([0.0]), jnp.asarray(k_pt)),
                dtype=float,
            ).reshape(-1)
            d_raw = jnp.asarray(pert.growth_factor(z, pert.k), dtype=float)
            d_z = d_raw[:, 1] if d_raw.ndim == 2 else d_raw.reshape(-1)
            d4 = d_z**4
            lnk_lz = jnp.log(k_lz)
            # Precompute O(1) uniform-log-k gather indices shared by nlbias and TATT.
            lnk_0 = float(np.log(k_pt[0]))
            inv_dl = float((k_pt.size - 1) / (np.log(k_pt[-1]) - lnk_0))
            u_k = (lnk_lz - lnk_0) * inv_dl
            in_support = (u_k >= 0.0) & (u_k <= float(k_pt.size - 1))
            idx0_k = jnp.clip(jnp.floor(u_k).astype(jnp.int32), 0, k_pt.size - 2)
            frac_k = jnp.clip(u_k - idx0_k, 0.0, 1.0)

            def _interp_k(arr):
                val = arr[idx0_k] + frac_k * (arr[idx0_k + 1] - arr[idx0_k])
                return jnp.where(in_support, val, 0.0)

            shared_m = get_param("m", 0.0) if self._l_idx else 0.0
            m_arr = (
                jnp.stack(
                    [get_param(f"m_{names[j][1:]}", shared_m) for j in self._l_idx]
                )
                if self._l_idx
                else None
            )
            w_lens = (
                tracers["L"].get_window_lensing(z) * (1.0 + m_arr)[:, None]
                if self._l_idx
                else None
            )
            ctx = dict(
                h_z=h_z,
                measure=measure,
                k_lz=k_lz,
                in_support=in_support,
                interp_k=_interp_k,
                p_nl=p_nl,
                d_z=d_z,
                d4=d4,
                spin2=spin2,
                kappa=kappa,
                m_arr=m_arr,
                w_lens=w_lens,
                w_mag=w_mag,
            )
            if self.include_nl_bias:
                cls = cls + self._nlbias_delta(get_param, nz, ells, p_lin_z0, ctx)
            if self._tatt_engine is not None:
                cls = cls + self._tatt_delta(get_param, pert, nz, ells, p_lin_z0, ctx)
        return cls

    def _nlbias_delta(self, get_param, nz, ells, p_lin_z0, ctx):
        """Pure-JAX one-loop McDonald & Roy (2009) nonlinear galaxy-bias delta-C_ell."""
        c_0 = SPEED_OF_LIGHT / 1000.0
        h_z = ctx["h_z"]
        measure = ctx["measure"]
        k_lz = ctx["k_lz"]
        d4 = ctx["d4"]
        _interp_k = ctx["interp_k"]
        in_support = ctx["in_support"].astype(float)

        ker = self._nlbias_engine.kernels(p_lin_z0)
        p_d1d2 = _interp_k(ker["Pd1d2"])
        p_d2d2_raw = _interp_k(ker["Pd2d2"])
        p_d1s2 = _interp_k(ker["Pd1s2"])
        p_d2s2_raw = _interp_k(ker["Pd2s2"])
        p_s2s2_raw = _interp_k(ker["Ps2s2"])
        p_s3nl = _interp_k(ker["sig3nl"])
        k2_pnl = (k_lz * k_lz) * ctx["p_nl"]

        names = self.tracers
        b1 = jnp.stack([get_param(f"bias_{names[j][1:]}", np.nan) for j in self._g_idx])
        b2 = jnp.stack([get_param(f"b2_{names[j][1:]}", 0.0) for j in self._g_idx])
        bs2 = jnp.stack(
            [
                get_param(
                    f"bs2_{names[j][1:]}",
                    (-4.0 / 7.0) * (b1[k] - 1.0) if self.nlbias_coevolution else 0.0,
                )
                for k, j in enumerate(self._g_idx)
            ]
        )
        b3nl = jnp.stack(
            [
                get_param(
                    f"b3nl_{names[j][1:]}",
                    (b1[k] - 1.0) if self.nlbias_coevolution else 0.0,
                )
                for k, j in enumerate(self._g_idx)
            ]
        )
        bk2 = jnp.stack([get_param(f"bk2_{names[j][1:]}", 0.0) for j in self._g_idx])

        # Unit-bias galaxy density kernel: n_i(z) * H(z) / c
        w_g = nz[jnp.asarray(self._g_idx)] * (h_z / c_0)[None, :]
        w_g_d4 = w_g * (measure * d4)[None, :]
        w_g_nl = w_g * measure[None, :]

        # Compute only the unique GG pairs actually present in self._slots
        gg_pairs = list(
            dict.fromkeys((i, j) for fam, i, j in self._slots if fam == "GG")
        )
        gg_sub_by_pair: dict[tuple[int, int], object] = {}
        gg_raw_by_pair: dict[tuple[int, int], object] = {}
        if gg_pairs:
            gi = jnp.asarray([p[0] for p in gg_pairs])
            gj = jnp.asarray([p[1] for p in gg_pairs])
            w_pair_d4 = w_g_d4[gi] * w_g[gj]  # (n_gg, n_z)
            w_pair_nl = w_g_nl[gi] * w_g[gj]  # (n_gg, n_z)

            c_d1d2 = 0.5 * (b1[gi] * b2[gj] + b2[gi] * b1[gj])
            c_d2d2 = 0.25 * (b2[gi] * b2[gj])
            c_d1s2 = 0.5 * (b1[gi] * bs2[gj] + bs2[gi] * b1[gj])
            c_d2s2 = 0.25 * (b2[gi] * bs2[gj] + bs2[gi] * b2[gj])
            c_s2s2 = 0.25 * (bs2[gi] * bs2[gj])
            c_s3nl = 0.5 * (b1[gi] * b3nl[gj] + b3nl[gi] * b1[gj])
            c_k2 = 0.5 * (b1[gi] * bk2[gj] + bk2[gi] * b1[gj])

            common = (
                c_d1d2[:, None] * (w_pair_d4 @ p_d1d2.T)
                + c_d1s2[:, None] * (w_pair_d4 @ p_d1s2.T)
                + c_s3nl[:, None] * (w_pair_d4 @ p_s3nl.T)
                + c_k2[:, None] * (w_pair_nl @ k2_pnl.T)
            )
            raw_quad = (
                c_d2d2[:, None] * (w_pair_d4 @ p_d2d2_raw.T)
                + c_d2s2[:, None] * (w_pair_d4 @ p_d2s2_raw.T)
                + c_s2s2[:, None] * (w_pair_d4 @ p_s2s2_raw.T)
            )
            need_sub = any(
                sub
                for (fam, _, _), sub in zip(self._slots, self._slot_subtract_sig4)
                if fam == "GG"
            )
            need_raw = any(
                not sub
                for (fam, _, _), sub in zip(self._slots, self._slot_subtract_sig4)
                if fam == "GG"
            )
            if need_raw:
                dcl_raw = common + raw_quad
                for idx_p, pair in enumerate(gg_pairs):
                    gg_raw_by_pair[pair] = dcl_raw[idx_p]
            if need_sub:
                sig4 = ker["sig4"]
                int_sup = w_pair_d4 @ in_support.T
                sig4_term = (
                    (2.0 * c_d2d2 + (4.0 / 3.0) * c_d2s2 + (8.0 / 9.0) * c_s2s2)[
                        :, None
                    ]
                    * sig4
                    * int_sup
                )
                dcl_sub = common + raw_quad - sig4_term
                for idx_p, pair in enumerate(gg_pairs):
                    gg_sub_by_pair[pair] = dcl_sub[idx_p]

        # Cross terms against shear lensing (no NLA) and magnification
        def _cross_pairs(pair_list, w_other, prefactor):
            if not pair_list:
                return {}
            pi = jnp.asarray([p[0] for p in pair_list])
            pj = jnp.asarray([p[1] for p in pair_list])
            wp_d4 = w_g_d4[pi] * w_other[pj]
            wp_nl = w_g_nl[pi] * w_other[pj]
            val = (
                (0.5 * b2[pi])[:, None] * (wp_d4 @ p_d1d2.T)
                + (0.5 * bs2[pi])[:, None] * (wp_d4 @ p_d1s2.T)
                + (0.5 * b3nl[pi])[:, None] * (wp_d4 @ p_s3nl.T)
                + (0.5 * bk2[pi])[:, None] * (wp_nl @ k2_pnl.T)
            ) * prefactor[None, :]
            return {pair: val[idx_p] for idx_p, pair in enumerate(pair_list)}

        gl_pairs = list(
            dict.fromkeys((i, j) for fam, i, j in self._slots if fam == "GL")
        )
        dcl_gl = (
            _cross_pairs(gl_pairs, ctx["w_lens"], ctx["spin2"])
            if (self._l_idx and gl_pairs)
            else {}
        )

        dcl_gm = {}
        if self.include_mag_bias and gg_pairs:
            gm_pairs = list(
                dict.fromkeys(p for i, j in gg_pairs for p in ((i, j), (j, i)))
            )
            dcl_gm = _cross_pairs(gm_pairs, ctx["w_mag"], ctx["kappa"])

        extra = []
        zeros_ell = jnp.zeros_like(ells)
        for (family, i, j), sub in zip(self._slots, self._slot_subtract_sig4):
            if family == "GG":
                val = gg_sub_by_pair[i, j] if sub else gg_raw_by_pair[i, j]
                if dcl_gm:
                    val = val + dcl_gm[i, j] + dcl_gm[j, i]
            elif family == "GL":
                val = dcl_gl[i, j]
            else:
                val = zeros_ell
            extra.append(val)
        return jnp.stack(extra)

    def _tatt_delta(self, get_param, pert, nz, ells, p_lin_z0, ctx):
        """Pure-JAX one-loop TATT delta-C_ell beyond tree-level NLA (Blazek+19 / Navarro-Girones+26)."""
        z = self.z
        c_0 = SPEED_OF_LIGHT / 1000.0
        h_z = ctx["h_z"]
        measure = ctx["measure"]
        d_z = ctx["d_z"]
        d4 = ctx["d4"]
        spin2 = ctx["spin2"]
        _interp_k = ctx["interp_k"]

        ker = self._tatt_engine.kernels(p_lin_z0)

        omega_m0 = pert.background.Omega_m0
        a1 = get_param("A_IA", 0.0)
        eta1 = get_param("eta_IA", 0.0)
        a2 = get_param("A2_IA", 0.0)
        eta2 = get_param("eta2_IA", 0.0)
        b_ta = get_param("b_TA", 0.0)
        z_fac = (1.0 + z) / (1.0 + self.ia_z_pivot)

        c1 = -a1 * self.c1_rho_crit * omega_m0 * (z_fac**eta1) / d_z
        c1d = b_ta * c1
        c2 = 5.0 * a2 * self.c1_rho_crit * omega_m0 * (z_fac**eta2) / (d_z**2)

        t_00e = _interp_k(ker["A_0_0E"] + ker["C_0_0E"])
        t_0e0e = _interp_k(ker["A_0E_0E"])
        t_e2e2 = _interp_k(ker["A_E2_E2"])
        t_0e2 = _interp_k(ker["A_0_E2"] + ker["B_0_E2"])
        t_d0ee2 = _interp_k(ker["D_0E_E2"])

        dp_di = (c1d * d4)[None, :] * t_00e + (c2 * d4)[None, :] * t_0e2
        dp_ii = (
            (2.0 * c1 * c1d * d4)[None, :] * t_00e
            + (c1d**2 * d4)[None, :] * t_0e0e
            + (c2**2 * d4)[None, :] * t_e2e2
            + (2.0 * c1 * c2 * d4)[None, :] * t_0e2
            + (2.0 * c1d * c2 * d4)[None, :] * t_d0ee2
        )

        names = self.tracers
        m_arr = ctx["m_arr"]
        w_ia = (
            nz[jnp.asarray(self._l_idx)] * (h_z / c_0)[None, :] * (1.0 + m_arr)[:, None]
        )
        w_lens = ctx["w_lens"]
        w_ia_m = w_ia * measure[None, :]
        spin2_sq = spin2 * spin2

        # Compute only unique LL pairs present in self._slots
        ll_pairs = list(
            dict.fromkeys((i, j) for fam, i, j in self._slots if fam == "LL")
        )
        dcl_ll = {}
        dcl_ll_bb = {}
        if ll_pairs:
            li = jnp.asarray([p[0] for p in ll_pairs])
            lj = jnp.asarray([p[1] for p in ll_pairs])
            w_gi = w_lens[li] * w_ia_m[lj] + w_lens[lj] * w_ia_m[li]
            w_ii = w_ia[li] * w_ia_m[lj]
            val_ll = (w_gi @ dp_di.T + w_ii @ dp_ii.T) * spin2_sq[None, :]
            dcl_ll = {pair: val_ll[idx_p] for idx_p, pair in enumerate(ll_pairs)}

            if self._has_bb_slots:
                t_0b0b = _interp_k(ker["A_0B_0B"])
                t_b2b2 = _interp_k(ker["A_B2_B2"])
                t_d0bb2 = _interp_k(ker["D_0B_B2"])
                dp_ii_bb = (
                    (c1d**2 * d4)[None, :] * t_0b0b
                    + (c2**2 * d4)[None, :] * t_b2b2
                    + (2.0 * c1d * c2 * d4)[None, :] * t_d0bb2
                )
                val_bb = (w_ii @ dp_ii_bb.T) * spin2_sq[None, :]
                dcl_ll_bb = {pair: val_bb[idx_p] for idx_p, pair in enumerate(ll_pairs)}

        gl_pairs = list(
            dict.fromkeys((i, j) for fam, i, j in self._slots if fam == "GL")
        )
        dcl_gl = {}
        if self._g_idx and gl_pairs:
            b1 = jnp.stack(
                [get_param(f"bias_{names[j][1:]}", np.nan) for j in self._g_idx]
            )
            w_g = nz[jnp.asarray(self._g_idx)] * (h_z / c_0)[None, :] * b1[:, None]
            gi = jnp.asarray([p[0] for p in gl_pairs])
            lj = jnp.asarray([p[1] for p in gl_pairs])
            val_gl = ((w_g[gi] * w_ia_m[lj]) @ dp_di.T) * spin2[None, :]
            if self.include_mag_bias:
                val_gl = val_gl + (
                    ((ctx["w_mag"][gi] * w_ia_m[lj]) @ dp_di.T)
                    * (spin2 * ctx["kappa"])[None, :]
                )
            dcl_gl = {pair: val_gl[idx_p] for idx_p, pair in enumerate(gl_pairs)}

        extra = []
        zeros_ell = jnp.zeros_like(ells)
        for (family, i, j), bb_sign in zip(self._slots, self._bb_sign):
            if family == "LL":
                val = dcl_ll[i, j]
                if dcl_ll_bb and bb_sign != 0.0:
                    val = val + bb_sign * dcl_ll_bb[i, j]
            elif family == "GL":
                val = dcl_gl[i, j]
            else:
                val = zeros_ell
            extra.append(val)
        return jnp.stack(extra)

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
        bands = jnp.einsum("pbl,pl->pb", jnp.asarray(self._operators), cls).reshape(-1)
        vec = bands[jnp.asarray(self._selection)]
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
def _is_conditional_parameter(name: str) -> bool:
    """Whether ``name`` is a valid tracer/engine/IA/PSF parameter that may be absent
    for a given DataVector (as opposed to an unknown or misspelled key)."""
    import re

    if name in (
        "HMCode_logT_AGN",
        "A_IA",
        "eta_IA",
        "A2_IA",
        "eta2_IA",
        "b_TA",
        "m",
        "psf_alpha",
        "psf_beta",
        "psf_eta",
    ):
        return True
    return bool(
        re.fullmatch(
            r"(bias|b2|bs2|b3nl|bk2|mag_slope|m|delta_z_[GL]|stretch_[GL]|psf_alpha|psf_beta|psf_eta)_(\d+)",
            name,
        )
    )


def _fixed_params_for(params: dict, data_vector: DataVector) -> dict[str, float]:
    """Normalize ``params``, validate required and unknown keys, and retain keys
    consumed by ``data_vector``."""
    _, nonlinear_model = ENGINES[data_vector.engine]
    out = normalize_cosmology(params, feedback=(nonlinear_model == "mead2020_feedback"))
    s8_basis = "S8" in out
    required, allowed = CloeTheory.parameter_spec(data_vector, s8_basis=s8_basis)
    unknown = []
    for k, val in params.items():
        if k in _COSMOLOGY_INPUT_KEYS:
            continue
        if k in allowed:
            out[k] = float(val)
        elif not _is_conditional_parameter(k):
            unknown.append(k)
    if unknown:
        raise ValueError(f"CloeTheory does not evaluate {sorted(unknown)}")
    missing = sorted(n for n in required if n not in out)
    if missing:
        raise ValueError(f"{missing} neither sampled nor fixed")
    return out


_PREDICT_CACHE_MAX = 8
_PREDICT_CACHE: dict[tuple, tuple[CloeTheory, tuple[str, ...], object, object]] = {}


def _nz_digest(nz: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple:
    h = hashlib.sha256()
    for key in sorted(nz):
        z, p = nz[key]
        za = np.ascontiguousarray(z, dtype=np.float64)
        pa = np.ascontiguousarray(p, dtype=np.float64)
        h.update(key.encode("utf-8"))
        h.update(za.tobytes())
        h.update(pa.tobytes())
    return (h.digest(),)


def _get_predict_bundle(
    vec: DataVector,
    slot_specs: tuple[tuple[str, tuple[str, str]], ...],
    lmax: int,
    *,
    s8_basis: bool,
    m_nu: float,
    engine: str,
    ia_z_pivot: float,
    ia_model: str,
    magnification: bool,
    nonlinear_bias: bool,
    nlbias_coevolution: bool,
    subtract_sig4: bool | None,
    correction_reference: dict[str, float] | None,
    param_names: tuple[str, ...],
):
    ref_key = (
        None
        if correction_reference is None
        else tuple(sorted((k, float(v)) for k, v in correction_reference.items()))
    )
    key = (
        slot_specs,
        int(lmax),
        bool(s8_basis),
        float(m_nu),
        engine,
        float(ia_z_pivot),
        str(ia_model),
        bool(magnification),
        bool(nonlinear_bias),
        bool(nlbias_coevolution),
        subtract_sig4,
        ref_key,
        param_names,
        _nz_digest(vec.nz),
    )
    cached = _PREDICT_CACHE.get(key)
    if cached is not None:
        return cached

    kw: dict = {}
    if subtract_sig4 is not None:
        kw["subtract_sig4"] = subtract_sig4
    if correction_reference is not None:
        kw["correction_reference"] = correction_reference
    theory = CloeTheory(vec, s8_basis=s8_basis, m_nu=m_nu, **kw)
    index = {name: i for i, name in enumerate(param_names)}

    def _getter(theta):
        def get_param(name, default):
            idx = index.get(name)
            return theta[idx] if idx is not None else jnp.asarray(default, dtype=float)

        return get_param

    @jax.jit
    def eval_spectra(theta):
        return theory.spectra(_getter(theta))

    @jax.jit
    def eval_both(theta):
        gp = _getter(theta)
        nodes, status = theory.spectra(gp)
        return nodes, status, theory.derived(gp)

    if len(_PREDICT_CACHE) >= _PREDICT_CACHE_MAX:
        _PREDICT_CACHE.pop(next(iter(_PREDICT_CACHE)))
    bundle = (theory, param_names, eval_spectra, eval_both)
    _PREDICT_CACHE[key] = bundle
    return bundle


def predict_cl(
    params: dict,
    pairs: list[tuple[str, str]],
    nz: dict[str, tuple[np.ndarray, np.ndarray]],
    lmax: int,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    ia_z_pivot: float | None = None,
    ia_model: str = "NLA",
    magnification: bool = False,
    nonlinear_bias: bool = False,
    nlbias_coevolution: bool = False,
    subtract_sig4: bool = True,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
    return_derived: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute ``(n_pair, lmax + 1)`` angular power spectra and derived parameters."""
    pivot = (
        float(params.get("z_pivot_IA", 0.62))
        if ia_z_pivot is None
        else float(ia_z_pivot)
    )
    vec = DataVector(
        [Block("cl", pairs, np.ones((1, int(lmax) + 1)))],
        nz,
        engine=engine,
        ia_z_pivot=pivot,
        ia_model=ia_model,
        magnification=magnification,
        nonlinear_bias=nonlinear_bias,
        nlbias_coevolution=nlbias_coevolution,
    )
    fixed = _fixed_params_for(params, vec)
    param_names = tuple(sorted(fixed))
    slot_specs = tuple(("cl", tuple(p)) for p in pairs)
    _, _, eval_spectra, eval_both = _get_predict_bundle(
        vec,
        slot_specs,
        int(lmax),
        s8_basis=("S8" in fixed),
        m_nu=fixed["m_nu"],
        engine=engine,
        ia_z_pivot=pivot,
        ia_model=ia_model,
        magnification=magnification,
        nonlinear_bias=nonlinear_bias,
        nlbias_coevolution=nlbias_coevolution,
        subtract_sig4=subtract_sig4,
        correction_reference=correction_reference,
        param_names=param_names,
    )
    theta = jnp.asarray([fixed[n] for n in param_names], dtype=float)
    if return_derived:
        nodes, status, derived_vals = eval_both(theta)
        derived = dict(zip(DERIVED, np.asarray(derived_vals).tolist()))
    else:
        nodes, status = eval_spectra(theta)
        derived = {}
    if enforce_box and not bool(status["in_box"]):
        raise ValueError(
            "cosmology is outside the CosmoPower-JAX emulator training box"
        )
    cl = np.asarray(nodes) @ operators.interpolation_matrix(vec.ells, int(lmax)).T
    return cl, derived


def predict(
    params: dict,
    s,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    ia_z_pivot: float | None = None,
    ia_model: str = "NLA",
    magnification: bool = False,
    nonlinear_bias: bool = False,
    nlbias_coevolution: bool = False,
    xi_operator: str = "hankel",
    xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    cosebis_n_fine: int = operators.DEFAULT_COSEBIS_NFINE,
    cosebis_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
) -> np.ndarray:
    """Pure CLOE-JAX theory prediction for every row of SACC ``s``.

    Dispatches each registered statistic in :data:`~.data.STATISTICS` via its
    ``prepare_predict`` and ``apply_predict`` hooks; B-modes and PSF ``rho``/``tau``
    stay exact zero.
    """
    out = np.zeros(len(s.mean), dtype=float)
    dtype_to_spec = {dt: spec for spec in STATISTICS.values() for dt in spec.data_types}
    rows_by_stat: dict[str, list[int]] = {}
    unique_slots: dict[tuple[str, tuple[str, str]], int] = {}

    for i, dp in enumerate(s.data):
        dt = dp.data_type
        if dt in ZERO_COSMO_TYPES:
            continue
        spec = dtype_to_spec.get(dt)
        if spec is None:
            raise ValueError(f"cloe.predict has no theory for data type {dt!r}")
        rows_by_stat.setdefault(spec.name, []).append(i)
        pair = tuple(map(tracer_label, dp.tracers))
        unique_slots.setdefault((dt, pair), len(unique_slots))

    if not unique_slots:
        return out

    op_kw = dict(
        xi_operator=xi_operator,
        xi_lmax=xi_lmax,
        cosebis_n_fine=cosebis_n_fine,
        cosebis_lmax=cosebis_lmax,
    )
    lmax = 0
    prepared = {}
    for name, rows in rows_by_stat.items():
        stat_lmax, state = STATISTICS[name].prepare_predict(s, rows, **op_kw)
        lmax = max(lmax, stat_lmax)
        prepared[name] = state

    nz = {
        tracer_label(n): (t.z, t.nz)
        for n, t in s.tracers.items()
        if getattr(t, "nz", None) is not None
    }
    pivot = (
        float(params.get("z_pivot_IA", 0.62))
        if ia_z_pivot is None
        else float(ia_z_pivot)
    )
    dummy_op = np.ones((1, int(lmax) + 1))
    blocks = [Block(dt, [pair], dummy_op) for dt, pair in unique_slots]
    vec = DataVector(
        blocks,
        nz,
        engine=engine,
        ia_z_pivot=pivot,
        ia_model=ia_model,
        magnification=magnification,
        nonlinear_bias=nonlinear_bias,
        nlbias_coevolution=nlbias_coevolution,
    )
    fixed = _fixed_params_for(params, vec)
    param_names = tuple(sorted(fixed))
    slot_specs = tuple((dt, tuple(pair)) for dt, pair in unique_slots)
    _, _, eval_spectra, _ = _get_predict_bundle(
        vec,
        slot_specs,
        int(lmax),
        s8_basis="S8" in fixed,
        m_nu=fixed["m_nu"],
        engine=engine,
        ia_z_pivot=pivot,
        ia_model=ia_model,
        magnification=magnification,
        nonlinear_bias=nonlinear_bias,
        nlbias_coevolution=nlbias_coevolution,
        subtract_sig4=None,
        correction_reference=correction_reference,
        param_names=param_names,
    )
    theta = jnp.asarray([fixed[n] for n in param_names], dtype=float)
    cls_nodes, status = eval_spectra(theta)
    if enforce_box and not bool(status["in_box"]):
        raise ValueError(
            "cosmology is outside the CosmoPower-JAX emulator training box"
        )
    interp = operators.interpolation_matrix(vec.ells, int(lmax))
    cl = np.asarray(cls_nodes, dtype=float) @ interp.T

    for name, state in prepared.items():
        STATISTICS[name].apply_predict(s, state, cl, unique_slots, out, **op_kw)

    return out
