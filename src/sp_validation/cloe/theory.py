"""Pure-JAX CLOE forward model: cosmology, P(k), Limber projection, and SACC prediction.

Delegates cosmology background, CosmoPower-JAX HMcode-2020 + feedback P(k),
lensing efficiency, and Limber projection to ``cloelib``'s traced classes
(:mod:`cloelib.cosmology.cosmopower_jax_traced`, :mod:`cloelib.observables.photo`,
:class:`~cloelib.summary_statistics.angular_two_point.AngularTwoPoint`), and
redshift shifts / additive systematics to :mod:`.systematics`.

Importing this module enables JAX's 64-bit mode (``jax_enable_x64``) process-wide.
"""

from __future__ import annotations

import copy
import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.auxiliary.math_utils import simpsons_weights_avg
from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS
from cloelib.cosmology.cosmopower_jax_traced import MEAD2020_LOG_T_AGN
from cloelib.observables.photo import PositionsTracer, ShearTracer
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

from .. import sacc_io
from .. import theory as fiducial_theory
from . import networks, operators
from .cosmology import (
    Background,
    Basis,
    Perturbations,
    log_a_from_s8,
    nu_density_today,
)
from .data import STATISTICS, ZERO_COSMO_TYPES, Block, DataVector, tracer_label
from .exact import ExactProjection
from .nlbias import NonlinearBiasEngine
from .systematics import NzShiftModel
from .tatt import TATTEngine

jax.config.update("jax_enable_x64", True)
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


def default_correction_reference() -> dict[str, float]:
    """Reference cosmology for dark-matter-only ``mead2020`` from ``analysis_cosmology.json``."""
    ref = fiducial_theory.load_analysis_cosmology()
    h2 = ref.h**2
    omega_nu = float(nu_density_today(ref.m_nu)) / h2
    omega_c = ref.Omega_m - ref.Omega_b - omega_nu
    cosmo = {
        "omch2": jnp.asarray(omega_c * h2, dtype=float),
        "ombh2": jnp.asarray(ref.Omega_b * h2, dtype=float),
        "h": jnp.asarray(ref.h, dtype=float),
        "n_s": jnp.asarray(ref.n_s, dtype=float),
        "logT": jnp.asarray(MEAD2020_LOG_T_AGN, dtype=float),
    }
    cosmo |= dict(m_nu=ref.m_nu, w0=-1.0, wa=0.0, dark_energy="lcdm", n_nu=1)
    log_a = float(log_a_from_s8(cosmo, ref.S8, "mead2020"))
    return {
        "Omega_c": float(omega_c),
        "Omega_b": float(ref.Omega_b),
        "h": float(ref.h),
        "n_s": float(ref.n_s),
        "A_s": float(1e-10 * math.exp(log_a)),
    }


DERIVED = ("sigma8", "S8", "Omega_m")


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


def normalize_cosmology(
    params: dict, *, feedback: bool = True, n_massive_nu: int = 1
) -> dict[str, float]:
    """Convert either CLOE native or UNIONS fiducial cosmology dicts to CLOE native keys.

    Accepts ``(omch2, ombh2)``, ``(Omega_c, Omega_b)``, or ``(Omega_m, Omega_b)``;
    amplitude as ``logA``, ``A_s``, ``S8``, ``sigma_8``, or ``sigma8``; feedback as
    ``HMCode_logT_AGN`` or ``logT_AGN``. ``w0`` and ``wa`` are kept where they
    depart from a cosmological constant, which chooses the emulator.
    """
    p = dict(params)
    h = float(p["h"])
    m_nu = float(p.get("m_nu", 0.06))
    nu_today = float(nu_density_today(m_nu, n_massive_nu if m_nu > 0 else 0))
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
    w0, wa = float(p.get("w0", -1.0)), float(p.get("wa", 0.0))
    if wa != 0.0:
        out |= {"w0": w0, "wa": wa}
    elif w0 != -1.0:
        out["w0"] = w0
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
        "A_s_1e9",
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
    params: dict,
    *,
    engine: str = "cosmopower_mead2020_feedback",
    n_massive_nu: int = 1,
) -> bool:
    """Whether cosmology ``params`` (CLOE or UNIONS keys, ``logA`` or ``S8``) lies
    inside the CosmoPower-JAX emulator training box."""
    _, nonlinear_model = ENGINES[engine]
    norm = normalize_cosmology(
        params,
        feedback=nonlinear_model == "mead2020_feedback",
        n_massive_nu=n_massive_nu,
    )
    cosmo = Basis.from_names(norm).resolve(
        lambda name, default: jnp.asarray(norm.get(name, default), dtype=float),
        log_t=jnp.asarray(norm.get("HMCode_logT_AGN", MEAD2020_LOG_T_AGN), float),
        n_nu=n_massive_nu if norm["m_nu"] > 0 else 0,
        nonlinear_model=nonlinear_model,
    )
    values = {
        "ombh2": cosmo["ombh2"],
        "omch2": cosmo["omch2"],
        "H0": 100.0 * cosmo["h"],
        "ns": cosmo["n_s"],
        "logT_AGN": cosmo["logT"],
        "mnu": cosmo["m_nu"],
        "lnAs": cosmo["logA"],
        "w0": cosmo["w0"],
        "wa": cosmo["wa"],
    }
    return all(
        CP_EMULATOR_BOUNDS[k][0] <= float(v) <= CP_EMULATOR_BOUNDS[k][1]
        for k, v in values.items()
    )


def halo_b2(b1):
    """The quadratic bias of halos of linear bias ``b1`` (Lazeyras et al. 2016,
    arXiv:1511.01096). Galaxies fill halos of many masses, and lie above it."""
    return 0.412 - 2.143 * b1 + 0.929 * b1**2 + 0.008 * b1**3


class AlignedShear(ShearTracer):
    """cloelib's shear tracer with an alignment amplitude per source bin."""

    amplitude = 1.0

    def get_window_IA(self, z):
        return super().get_window_IA(z) * jnp.reshape(self.amplitude, (-1, 1))


class CloeTheory:
    """Pure-JAX forward model from parameter values to ``C_ell``, bandpowers, and
    derived parameters for one :class:`~.data.DataVector`.

    ``basis`` (:class:`~.cosmology.Basis`) names the cosmological parameters it is
    given. Supports realized-mean ``n(z)`` shifts via :class:`~.systematics.NzShiftModel`, NLA
    and pure-JAX one-loop TATT intrinsic alignments, linear and one-loop
    Eulerian nonlinear galaxy bias (its quadratic term given as ``b2_<i>``, or as
    ``db2_<i>`` above that of halos, :func:`halo_b2`), magnification bias, and any
    :class:`~.systematics.AdditiveSystematic` attached to ``data_vector``.

    Multiplicative shear bias scales shear spectra by ``(1 + m_i)(1 + m_j)`` and
    galaxy-galaxy lensing by ``(1 + m_i)``. ``m_<i>`` sets one source bin and
    ``m`` is shared by every bin without its own. The alignment amplitude works the
    same way, ``A_IA_<i>`` in place of ``A_IA``; its power of redshift is shared.
    """

    def __init__(
        self,
        data_vector: DataVector,
        *,
        basis: Basis = Basis(),
        m_nu: float | None = None,
        correction_reference: dict[str, float] | None = None,
        newton_steps: int = 16,
        shift_bracket: float | None = None,
        limber_precision: str = "double",
        subtract_sig4: bool | None = None,
    ):
        self.vector = data_vector
        self.basis = basis
        self.n_nu = 0 if m_nu == 0 else data_vector.n_massive_nu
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
        self._selection = np.asarray(data_vector.indices)

        self.z = np.asarray(self.grid.z, float)
        self.z_tab = np.asarray(self.grid.z_pk, float)
        self.nz_model = NzShiftModel(
            self.tracers,
            data_vector.nz,
            self.z,
            newton_steps=newton_steps,
            shift_bracket=shift_bracket,
            modes=data_vector.nz_modes,
        )
        self.k_pt = k_pt = np.geomspace(*K_RANGE, 600)
        self.exact = data_vector.exact
        self.rsd = data_vector.rsd
        self.cold = data_vector.galaxies_trace == "cb"
        if self.exact:
            self._build_exact(data_vector.exact_ell_max)
        self._nlbias_engine = (
            NonlinearBiasEngine(k_pt) if self.include_nl_bias else None
        )
        self._tatt_engine = (
            TATTEngine(k_pt) if (self.ia_model == "TATT" and self._l_idx) else None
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
            if basis.dark_energy != "lcdm" or self.n_nu > 1 or m_nu is None:
                raise ValueError(
                    "the dark-matter-only engine is LCDM with one neutrino of fixed mass"
                )
            ref = (
                default_correction_reference()
                if correction_reference is None
                else correction_reference
            )
            self.correction_reference = {
                k: float(ref[k]) for k in ("Omega_c", "Omega_b", "h", "n_s", "A_s")
            }

    def _build_exact(self, ell_max):
        """The transforms, and their interpolation onto the operators' multipoles."""
        support = [
            z[np.flatnonzero(p > 1e-6 * p.max())[-1]]
            for z, p in self.vector.nz.values()
        ]
        self._projection = ExactProjection(self.z, max(support) + Z_MARGIN, ell_max)
        nodes = self._projection.ells
        self._exact_mask = self.ells <= nodes[-1]
        rows = operators.interpolation_matrix(nodes, int(nodes[-1]))
        self._exact_interp = rows[self.ells[self._exact_mask].astype(int)]

    @classmethod
    def parameter_spec(
        cls, data_vector: DataVector, basis: Basis = Basis()
    ) -> tuple[set[str], set[str]]:
        """Return ``(required, allowed)`` parameter name sets for ``data_vector``."""
        _, nonlinear_model = ENGINES[data_vector.engine]
        feedback = nonlinear_model == "mead2020_feedback"
        required = set(basis.names)
        required |= {f"bias_{i}" for i in data_vector.gc_bins}
        if data_vector.include_mag_bias:
            required |= {f"mag_slope_{i}" for i in data_vector.gc_bins}
        allowed = set(required)
        if data_vector.include_nl_bias:
            allowed |= {
                f"{p}_{i}"
                for p in ("b2", "db2", "bs2", "b3nl", "bk2")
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
                allowed |= {"A2_IA", "eta2_IA", "b_TA", "A1d_IA"}
                allowed |= {f"A1d_IA_{i}" for i in data_vector.wl_bins}
            allowed |= {f"{p}_{i}" for p in ("m", "A_IA") for i in data_vector.wl_bins}
        if data_vector.nbody_power:
            allowed.add("nbody_spread")
        if data_vector.nz_modes is not None:
            tracers = [f"G{i}" for i in data_vector.gc_bins]
            tracers += [f"L{i}" for i in data_vector.wl_bins]
            z = next(iter(data_vector.nz.values()))[0]
            allowed |= set(data_vector.nz_modes.on(tracers, z).names)
        for sys in data_vector.systematics:
            allowed |= sys.parameter_names(data_vector.wl_bins, data_vector.gc_bins)
        return required, allowed

    def cosmology(self, get_param) -> dict:
        """The emulators' inputs (:meth:`~.cosmology.Basis.resolve`)."""
        return self.basis.resolve(
            get_param,
            log_t=get_param("HMCode_logT_AGN", MEAD2020_LOG_T_AGN),
            n_nu=self.n_nu,
            nonlinear_model=self.nonlinear_model,
        )

    def _make_perturbations(self, cosmo: dict) -> Perturbations:
        return Perturbations(
            Background.from_cosmo(cosmo),
            self.z_tab,
            cosmo["logT"],
            dark_energy=cosmo["dark_energy"],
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
            "AIA": 1.0,  # each bin's own multiplies the window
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
            tracers["L"] = AlignedShear(
                pert, nz[jnp.asarray(self._l_idx)], z, she, ia_model="NLA"
            )
            tracers["L"].amplitude = self._alignment(get_param)

        ells = jnp.asarray(self.ells)
        tensors = {}

        sectors = [pert, pert, pert]
        if self.cold and self._g_idx:
            sectors = [pert, *(pert.traced_by_galaxies(n) for n in (1, 2))]

        def tensor(family):
            if family not in tensors:
                # cloelib projects the P(k) of the first tracer's perturbations.
                first = copy.copy(tracers[family[0]])
                first.perturbations = sectors[family.count("G")]
                tensors[family] = AngularTwoPoint(
                    first, tracers[family[1]]
                ).get_Cl_tensor(ells, 0, pert.k)
            return tensors[family]

        cls = jnp.stack([tensor(f)[:, i, j] for f, i, j in self._slots])
        if self.exact:
            cls = cls + self._exact_delta(get_param, pert, nz, tracers)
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
        if self.include_nl_bias or self._tatt_engine is not None:
            p_lin_z0 = pert.linear_today(self.k_pt)
            if self.include_nl_bias:
                cls = cls + self._nlbias_delta(
                    get_param,
                    pert,
                    nz,
                    tracers,
                    ells,
                    pert.linear_today(self.k_pt, cold=self.cold),
                )
            if self._tatt_engine is not None:
                cls = cls + self._tatt_delta(
                    get_param, pert, nz, tracers, ells, p_lin_z0
                )
        return cls

    def _alignment(self, get_param):
        """The alignment amplitude of each source bin: ``A_IA_<i>``, or ``A_IA``."""
        shared = get_param("A_IA", 0.0)
        names = (self.tracers[j][1:] for j in self._l_idx)
        return jnp.stack([jnp.asarray(get_param(f"A_IA_{i}", shared)) for i in names])

    def _density_alignment(self, get_param, a1):
        """The TATT density-weighted alignment amplitude ``A_{1 delta}`` of each source bin.

        Defaults to ``b_TA * A_1`` per bin; optional ``A1d_IA`` or per-bin
        ``A1d_IA_<i>`` decouples ``A_{1 delta}`` from ``A_1`` (needed when mixed
        red/blue populations cancel in ``A_1`` without cancelling in ``A_{1 delta}``).
        """
        b_ta = get_param("b_TA", 0.0)
        shared = get_param("A1d_IA", np.nan)
        names = [self.tracers[j][1:] for j in self._l_idx]
        vals = []
        for idx, i in enumerate(names):
            default = jnp.where(
                jnp.isnan(shared), b_ta * a1[idx], jnp.nan_to_num(shared, nan=0.0)
            )
            raw = get_param(f"A1d_IA_{i}", np.nan)
            vals.append(
                jnp.where(jnp.isnan(raw), default, jnp.nan_to_num(raw, nan=0.0))
            )
        return jnp.stack(vals)

    def _exact_delta(self, get_param, pert, nz, tracers):
        """Exact minus Limber projection of the linear spectrum, per slot, on the
        multipoles up to the exact limit (zero above)."""
        z, bg, proj = self.z, pert.background, self._projection
        chi = bg.comoving_distance(z)
        h_c = bg.hubble_parameter(z, units="1/Mpc")
        growth = pert.growth_factor(z)
        ells = jnp.asarray(self.ells[self._exact_mask])
        nodes = proj.ells
        k_lz = (nodes[:, None] + 0.5) / chi[None, :]
        lnp = jnp.log(pert.linear_today(self.k_pt))
        lnk = np.log(self.k_pt)
        slope_lo = (lnp[1] - lnp[0]) / (lnk[1] - lnk[0])
        k = proj.wavenumbers(chi)

        def p_lin(k):
            x = jnp.log(k)
            low = slope_lo * jnp.minimum(x - lnk[0], 0.0)
            return jnp.exp(jnp.interp(x, lnk, lnp) + low) * (k < self.k_pt[-1])

        def cold_amplitude(k):
            """sqrt(P_cb / P_m) today: what a galaxy density adds to the shared P_m."""
            if not self.cold:
                return jnp.ones_like(k)
            half = 0.5 * (jnp.log(pert.linear_today(self.k_pt, cold=True)) - lnp)
            return jnp.exp(jnp.interp(jnp.log(k), lnk, half))

        # Windows W(z) with growth, and their Limber factors at the exact nodes.
        delta, limber = {}, {}
        if self._g_idx and set(self.exact) & {"GG", "GL"}:
            names = [self.tracers[j][1:] for j in self._g_idx]
            unit = nz[jnp.asarray(self._g_idx)] * h_c
            bias = jnp.stack([get_param(f"bias_{n}", np.nan) for n in names])
            growth_g = pert.growth_factor(z, cold=self.cold)
            density = bias[:, None] * unit * growth_g
            mag = (
                tracers["M"].get_window_magnification(z) * growth
                if self.include_mag_bias
                else None
            )
            rsd = (
                unit * growth_g * pert.growth_rate(z, cold=self.cold)
                if self.rsd
                else None
            )
            if self.cold:
                delta["G"] = (
                    proj.transfer(chi, density, rsd) * cold_amplitude(k)[:, None]
                )
                if mag is not None:
                    delta["G"] = delta["G"] + proj.transfer(chi, potential=mag)
            else:
                delta["G"] = proj.transfer(chi, density, rsd, mag)
            limber["G"] = density * cold_amplitude(k_lz)[:, None]
            if mag is not None:
                kappa = nodes * (nodes + 1.0) / (nodes + 0.5) ** 2
                limber["G"] = limber["G"] + kappa[:, None, None] * mag
        if self._l_idx and set(self.exact) & {"GL", "LL"}:
            shear = tracers["L"].get_window(z) * growth
            delta["L"] = proj.transfer(chi, potential=shear, spin2=True)
            limber["L"] = (proj.s_shear / (nodes + 0.5) ** 2)[:, None, None] * shear

        p_k, p_lz = p_lin(k), p_lin(k_lz)
        weights = jnp.asarray(simpsons_weights_avg(len(z)), float)
        measure = weights * (z[1] - z[0]) / (h_c * chi**2)
        extra = {}
        for a, b in self.exact:
            flat = jnp.einsum(
                "lz,laz,lbz->lab",
                p_lz * measure,
                *(
                    jnp.broadcast_to(limber[t], (len(nodes), *limber[t].shape[1:]))
                    for t in (a, b)
                ),
            )
            extra[a + b] = proj.spectra(delta[a], delta[b], k, p_k) - flat
        zero = jnp.zeros(len(self.ells))
        out = []
        for family, i, j in self._slots:
            if family not in extra:
                out.append(zero)
                continue
            values = jnp.asarray(self._exact_interp) @ extra[family][:, i, j]
            out.append(zero.at[: len(ells)].set(values))
        return jnp.stack(out)

    def _nlbias_delta(self, get_param, pert, nz, tracers, ells, p_lin_z0):
        """Pure-JAX one-loop McDonald & Roy (2009) nonlinear galaxy-bias delta-C_ell."""
        z = self.z
        bg = pert.background
        c_0 = SPEED_OF_LIGHT / 1000.0
        dz = float(z[1] - z[0])
        h_z = bg.hubble_parameter(z, units="km/s/Mpc")
        chi = bg.comoving_distance(z)
        weights = jnp.asarray(simpsons_weights_avg(len(z)), dtype=float)
        measure = c_0 * dz * weights / (h_z * chi**2)

        k_nl = self._nlbias_engine.k_in
        ker = self._nlbias_engine.kernels(p_lin_z0)

        d_z = pert.growth_factor(z, cold=self.cold)
        d4 = d_z**4

        k_lz = (ells[:, None] + 0.5) / chi[None, :]
        lnk_grid = jnp.asarray(np.log(k_nl), dtype=float)
        lnk_lz = jnp.log(k_lz)

        def _interp_k(arr):
            flat = jnp.interp(lnk_lz.ravel(), lnk_grid, arr, left=0.0, right=0.0)
            return flat.reshape(k_lz.shape)

        p_d1d2 = _interp_k(ker["Pd1d2"])
        p_d2d2_raw = _interp_k(ker["Pd2d2"])
        p_d1s2 = _interp_k(ker["Pd1s2"])
        p_d2s2_raw = _interp_k(ker["Pd2s2"])
        p_s2s2_raw = _interp_k(ker["Ps2s2"])
        p_s3nl = _interp_k(ker["sig3nl"])
        k2_pnl = (k_lz**2) * pert.limber_matter_power_spectrum(k_lz, z)

        names = self.tracers
        b1 = jnp.stack([get_param(f"bias_{names[j][1:]}", np.nan) for j in self._g_idx])
        above_halos = jnp.stack(
            [get_param(f"db2_{names[j][1:]}", np.nan) for j in self._g_idx]
        )
        b2 = jnp.stack([get_param(f"b2_{names[j][1:]}", 0.0) for j in self._g_idx])
        b2 = jnp.where(jnp.isnan(above_halos), b2, halo_b2(b1) + above_halos)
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

        def _gg_int(pk_lz, w1_weighted, w2):
            return jnp.einsum("iz,jz,lz->lij", w1_weighted, w2, pk_lz)

        c_d1d2 = 0.5 * (b1[:, None] * b2[None, :] + b2[:, None] * b1[None, :])
        c_d2d2 = 0.25 * (b2[:, None] * b2[None, :])
        c_d1s2 = 0.5 * (b1[:, None] * bs2[None, :] + bs2[:, None] * b1[None, :])
        c_d2s2 = 0.25 * (b2[:, None] * bs2[None, :] + bs2[:, None] * b2[None, :])
        c_s2s2 = 0.25 * (bs2[:, None] * bs2[None, :])
        c_s3nl = 0.5 * (b1[:, None] * b3nl[None, :] + b3nl[:, None] * b1[None, :])
        c_k2 = 0.5 * (b1[:, None] * bk2[None, :] + bk2[:, None] * b1[None, :])

        dcl_gg_common = (
            c_d1d2[None, :, :] * _gg_int(p_d1d2, w_g_d4, w_g)
            + c_d1s2[None, :, :] * _gg_int(p_d1s2, w_g_d4, w_g)
            + c_s3nl[None, :, :] * _gg_int(p_s3nl, w_g_d4, w_g)
            + c_k2[None, :, :] * _gg_int(k2_pnl, w_g_nl, w_g)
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
        sig4 = ker["sig4"]
        dcl_gg_sub = (
            dcl_gg_common
            + c_d2d2[None, :, :]
            * _gg_int(_interp_k(ker["Pd2d2"] - 2.0 * sig4), w_g_d4, w_g)
            + c_d2s2[None, :, :]
            * _gg_int(_interp_k(ker["Pd2s2"] - (4.0 / 3.0) * sig4), w_g_d4, w_g)
            + c_s2s2[None, :, :]
            * _gg_int(_interp_k(ker["Ps2s2"] - (8.0 / 9.0) * sig4), w_g_d4, w_g)
            if need_sub
            else None
        )
        dcl_gg_raw = (
            dcl_gg_common
            + c_d2d2[None, :, :] * _gg_int(p_d2d2_raw, w_g_d4, w_g)
            + c_d2s2[None, :, :] * _gg_int(p_d2s2_raw, w_g_d4, w_g)
            + c_s2s2[None, :, :] * _gg_int(p_s2s2_raw, w_g_d4, w_g)
            if need_raw
            else None
        )

        # Cross terms against shear lensing (no NLA) and magnification
        gm_d1d2_w = 0.5 * b2[:, None] * w_g_d4
        gm_d1s2_w = 0.5 * bs2[:, None] * w_g_d4
        gm_s3nl_w = 0.5 * b3nl[:, None] * w_g_d4
        gm_k2_w = 0.5 * bk2[:, None] * w_g_nl

        def _cross_delta(w_other):
            return (
                jnp.einsum("iz,jz,lz->lij", gm_d1d2_w, w_other, p_d1d2)
                + jnp.einsum("iz,jz,lz->lij", gm_d1s2_w, w_other, p_d1s2)
                + jnp.einsum("iz,jz,lz->lij", gm_s3nl_w, w_other, p_s3nl)
                + jnp.einsum("iz,jz,lz->lij", gm_k2_w, w_other, k2_pnl)
            )

        dcl_gl = None
        if self._l_idx:
            shared_m = get_param("m", 0.0)
            m_arr = jnp.stack(
                [get_param(f"m_{names[j][1:]}", shared_m) for j in self._l_idx]
            )
            w_lens = tracers["L"].get_window_lensing(z) * (1.0 + m_arr)[:, None]
            spin2 = (
                jnp.sqrt(
                    jnp.clip((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0), 0.0)
                )
                / (ells + 0.5) ** 2
            )
            dcl_gl = _cross_delta(w_lens) * spin2[:, None, None]

        dcl_gm = None
        if self.include_mag_bias:
            kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2
            w_mag = tracers["M"].get_window_magnification(z)
            dcl_gm = _cross_delta(w_mag) * kappa[:, None, None]

        extra = []
        for (family, i, j), sub in zip(self._slots, self._slot_subtract_sig4):
            if family == "GG":
                val = dcl_gg_sub[:, i, j] if sub else dcl_gg_raw[:, i, j]
                if dcl_gm is not None:
                    val = val + dcl_gm[:, i, j] + dcl_gm[:, j, i]
            elif family == "GL":
                val = dcl_gl[:, i, j]
            else:
                val = jnp.zeros_like(ells)
            extra.append(val)
        return jnp.stack(extra)

    def _tatt_delta(self, get_param, pert, nz, tracers, ells, p_lin_z0):
        """Pure-JAX one-loop TATT delta-C_ell beyond tree-level NLA (Blazek+19 / Navarro-Girones+26)."""
        z = self.z
        bg = pert.background
        c_0 = SPEED_OF_LIGHT / 1000.0
        dz = float(z[1] - z[0])
        h_z = bg.hubble_parameter(z, units="km/s/Mpc")
        chi = bg.comoving_distance(z)
        weights = jnp.asarray(simpsons_weights_avg(len(z)), dtype=float)
        measure = c_0 * dz * weights / (h_z * chi**2)

        k_pt = self._tatt_engine.k_in
        ker = self._tatt_engine.kernels(p_lin_z0)

        d_z = pert.growth_factor(z)
        d4 = d_z**4

        omega_m0 = bg.Omega_m0
        a1 = self._alignment(get_param)
        a1d = self._density_alignment(get_param, a1)
        eta1 = get_param("eta_IA", 0.0)
        a2 = get_param("A2_IA", 0.0)
        eta2 = get_param("eta2_IA", 0.0)
        z_fac = (1.0 + z) / (1.0 + self.ia_z_pivot)

        c1 = -1.0 * self.c1_rho_crit * omega_m0 * (z_fac**eta1) / d_z
        c2 = 5.0 * a2 * self.c1_rho_crit * omega_m0 * (z_fac**eta2) / (d_z**2)

        k_lz = (ells[:, None] + 0.5) / chi[None, :]
        lnk_grid = jnp.asarray(np.log(k_pt), dtype=float)
        lnk_lz = jnp.log(k_lz)

        def _interp_k(arr):
            flat = jnp.interp(lnk_lz.ravel(), lnk_grid, arr, left=0.0, right=0.0)
            return flat.reshape(k_lz.shape)

        t_00e = _interp_k(ker["A_0_0E"] + ker["C_0_0E"])
        t_0e0e = _interp_k(ker["A_0E_0E"])
        t_e2e2 = _interp_k(ker["A_E2_E2"])
        t_0e2 = _interp_k(ker["A_0_E2"] + ker["B_0_E2"])
        t_d0ee2 = _interp_k(ker["D_0E_E2"])

        # Each power-spectrum piece carries its own source-bin amplitude factor:
        # c2 terms take 1, c1 terms take a1, and density-weighted c1d terms take a1d.
        dp_di = ((c2 * d4)[None, :] * t_0e2, (c1 * d4)[None, :] * t_00e)
        dp_ii = (
            (c2**2 * d4)[None, :] * t_e2e2,
            (c1 * c2 * d4)[None, :] * t_0e2,
            (c1 * c2 * d4)[None, :] * t_d0ee2,
            (c1**2 * d4)[None, :] * t_00e,
            (c1**2 * d4)[None, :] * t_0e0e,
        )

        names = self.tracers
        shared_m = get_param("m", 0.0)
        m_arr = jnp.stack(
            [get_param(f"m_{names[j][1:]}", shared_m) for j in self._l_idx]
        )
        w_ia = (
            nz[jnp.asarray(self._l_idx)] * (h_z / c_0)[None, :] * (1.0 + m_arr)[:, None]
        )
        w_lens = tracers["L"].get_window_lensing(z) * (1.0 + m_arr)[:, None]
        spin2 = (
            jnp.sqrt(jnp.clip((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0), 0.0))
            / (ells + 0.5) ** 2
        )

        w_ia_m = w_ia * measure[None, :]

        def with_shapes(window, power):
            """``window`` with the shapes of the source bins."""
            c = [jnp.einsum("iz,jz,lz->lij", window, w_ia_m, p) for p in power]
            return c[0] + a1d * c[1]

        def between_shapes(power):
            c = [jnp.einsum("iz,jz,lz->lij", w_ia, w_ia_m, p) for p in power]
            return (
                c[0]
                + (a1[:, None] + a1) * c[1]
                + (a1d[:, None] + a1d) * c[2]
                + (a1[:, None] * a1d + a1d[:, None] * a1) * c[3]
                + (a1d[:, None] * a1d) * c[4]
            )

        dcl_gi, dcl_ii = with_shapes(w_lens, dp_di), between_shapes(dp_ii)
        dcl_ll = (dcl_gi + jnp.swapaxes(dcl_gi, 1, 2) + dcl_ii) * (spin2**2)[
            :, None, None
        ]

        dcl_ll_bb = None
        if self._has_bb_slots:
            t_0b0b = _interp_k(ker["A_0B_0B"])
            t_b2b2 = _interp_k(ker["A_B2_B2"])
            t_d0bb2 = _interp_k(ker["D_0B_B2"])
            dp_ii_bb = (
                (c2**2 * d4)[None, :] * t_b2b2,
                (c1 * c2 * d4)[None, :] * t_d0bb2,
                (c1**2 * d4)[None, :] * t_0b0b,
            )
            c_bb = [jnp.einsum("iz,jz,lz->lij", w_ia, w_ia_m, p) for p in dp_ii_bb]
            dcl_ll_bb = (
                c_bb[0]
                + (a1d[:, None] + a1d) * c_bb[1]
                + (a1d[:, None] * a1d) * c_bb[2]
            ) * (spin2**2)[:, None, None]

        dcl_gl = None
        if self._g_idx:
            b1 = jnp.stack(
                [get_param(f"bias_{names[j][1:]}", np.nan) for j in self._g_idx]
            )
            w_g = nz[jnp.asarray(self._g_idx)] * (h_z / c_0)[None, :] * b1[:, None]
            dcl_gl = with_shapes(w_g, dp_di) * spin2[:, None, None]
            if self.include_mag_bias:
                kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2
                w_mag = tracers["M"].get_window_magnification(z)
                dcl_gl = (
                    dcl_gl + with_shapes(w_mag, dp_di) * (spin2 * kappa)[:, None, None]
                )

        extra = []
        for (family, i, j), bb_sign in zip(self._slots, self._bb_sign):
            if family == "LL":
                val = dcl_ll[:, i, j]
                if dcl_ll_bb is not None and bb_sign != 0.0:
                    val = val + bb_sign * dcl_ll_bb[:, i, j]
            elif family == "GL":
                val = dcl_gl[:, i, j]
            else:
                val = jnp.zeros_like(ells)
            extra.append(val)
        return jnp.stack(extra)

    def spectra(self, get_param, *, lnp=None):
        """``(C_ell_nodes, status)`` where ``status`` holds ``residual`` and ``in_box``.
        ``lnp`` replaces ln P(k, z) of total matter on the table; what galaxies trace
        changes by the same factor."""
        pert = self._make_perturbations(self.cosmology(get_param))
        if self.vector.nbody_power:
            pert = pert.with_nbody_power(get_param("nbody_spread", 0.0))
        if lnp is not None:
            # As a factor, so that cold matter's P(k) takes it too.
            pert.ln_ratio = pert.ln_ratio + lnp - pert.lnp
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
        pert = self._make_perturbations(self.cosmology(get_param))
        sigma8 = pert.sigma8_0()
        omega_m = pert.background.Omega_m0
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
        "A1d_IA",
        "nbody_spread",
        "m",
        "psf_alpha",
        "psf_beta",
        "psf_eta",
    ):
        return True
    if re.fullmatch(r"u_\d+(_\d+)?", name):  # amplitudes of n(z) modes
        return True
    return bool(
        re.fullmatch(
            r"(bias|d?b2|bs2|b3nl|bk2|mag_slope|m|A_IA|A1d_IA|delta_z_[GL]|stretch_[GL]|psf_alpha|psf_beta|psf_eta)_(\d+)",
            name,
        )
    )


def _fixed_params_for(params: dict, data_vector: DataVector) -> dict[str, float]:
    """Normalize ``params``, validate required and unknown keys, and retain keys
    consumed by ``data_vector``."""
    _, nonlinear_model = ENGINES[data_vector.engine]
    out = normalize_cosmology(
        params,
        feedback=nonlinear_model == "mead2020_feedback",
        n_massive_nu=data_vector.n_massive_nu,
    )
    required, allowed = CloeTheory.parameter_spec(data_vector, Basis.from_names(out))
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


#: What a :class:`~.data.DataVector` says of its model, for the cache of predictions.
_MODEL_ATTRIBUTES = (
    "engine",
    "ia_model",
    "ia_z_pivot",
    "include_mag_bias",
    "include_nl_bias",
    "nlbias_coevolution",
    "exact",
    "exact_ell_max",
    "rsd",
    "n_massive_nu",
    "galaxies_trace",
    "nbody_power",
)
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
    lmax: int,
    fixed: dict[str, float],
    *,
    subtract_sig4: bool | None,
    correction_reference: dict[str, float] | None,
):
    """Compiled spectra of ``vec`` as functions of the values of the names in
    ``fixed``, cached on everything that defines them. The parameters enter traced,
    so a prediction is computed exactly as a sampled :class:`Likelihood` computes it."""
    param_names = tuple(sorted(fixed))
    reference = (
        None
        if correction_reference is None
        else tuple(sorted((k, float(v)) for k, v in correction_reference.items()))
    )
    modes = vec.nz_modes
    key = (
        tuple(vec.keys),
        int(lmax),
        fixed["m_nu"],
        *(getattr(vec, name) for name in _MODEL_ATTRIBUTES),
        subtract_sig4,
        reference,
        param_names,
        _nz_digest(vec.nz),
        None if modes is None else (modes.names, modes.directions.tobytes()),
    )
    cached = _PREDICT_CACHE.get(key)
    if cached is not None:
        return cached

    kw = {"subtract_sig4": subtract_sig4}
    if correction_reference is not None:
        kw["correction_reference"] = correction_reference
    theory = CloeTheory(vec, basis=Basis.from_names(fixed), m_nu=fixed["m_nu"], **kw)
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
    ia_z_pivot: float | None = None,
    subtract_sig4: bool = True,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
    return_derived: bool = True,
    **model,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute ``(n_pair, lmax + 1)`` angular power spectra and derived parameters.

    ``model`` holds the model options of :class:`~.data.DataVector` (``engine``,
    ``ia_model``, ``magnification``, ``nonlinear_bias``, ``exact``, ``rsd``, ...).
    """
    pivot = (
        float(params.get("z_pivot_IA", 0.62))
        if ia_z_pivot is None
        else float(ia_z_pivot)
    )
    vec = DataVector(
        [Block("cl", pairs, np.ones((1, int(lmax) + 1)))],
        nz,
        ia_z_pivot=pivot,
        **model,
    )
    fixed = _fixed_params_for(params, vec)
    _, param_names, eval_spectra, eval_both = _get_predict_bundle(
        vec,
        int(lmax),
        fixed,
        subtract_sig4=subtract_sig4,
        correction_reference=correction_reference,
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
    ia_z_pivot: float | None = None,
    xi_operator: str = "angular",
    xi_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    cosebis_n_fine: int = operators.DEFAULT_COSEBIS_NFINE,
    cosebis_lmax: int = operators.DEFAULT_REALSPACE_LMAX,
    enforce_box: bool = True,
    correction_reference: dict[str, float] | None = None,
    **model,
) -> np.ndarray:
    """Pure CLOE-JAX theory prediction for every row of SACC ``s``.

    ``model`` holds the model options of :class:`~.data.DataVector`.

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
        ia_z_pivot=pivot,
        **model,
    )
    fixed = _fixed_params_for(params, vec)
    _, param_names, eval_spectra, _ = _get_predict_bundle(
        vec,
        int(lmax),
        fixed,
        subtract_sig4=None,
        correction_reference=correction_reference,
    )
    cls_nodes, status = eval_spectra(
        jnp.asarray([fixed[n] for n in param_names], dtype=float)
    )
    if enforce_box and not bool(status["in_box"]):
        raise ValueError(
            "cosmology is outside the CosmoPower-JAX emulator training box"
        )
    interp = operators.interpolation_matrix(vec.ells, int(lmax))
    cl = np.asarray(cls_nodes, dtype=float) @ interp.T

    for name, state in prepared.items():
        STATISTICS[name].apply_predict(s, state, cl, unique_slots, out, **op_kw)

    return out
