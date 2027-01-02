"""Pure-JAX CLOE forward model: cosmology, P(k), Limber projection, and SACC prediction.

Computes cosmology background and CosmoPower-JAX HMcode-2020 + feedback P(k)
via :mod:`.cosmology`, lensing efficiencies and Simpson quadrature weights via
:mod:`cloelib.auxiliary.math_utils`, direct JAX Limber/TATT/exact/nonlinear-bias
projections, and redshift shifts / additive systematics via :mod:`.systematics`.

Importing this module enables JAX's 64-bit mode (``jax_enable_x64``) process-wide.
"""

from __future__ import annotations

import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.auxiliary.math_utils import lensing_efficiency, simpsons_weights_avg
from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmopower_jax_cosmology import CP_EMULATOR_BOUNDS
from cloelib.cosmology.cosmopower_jax_traced import MEAD2020_LOG_T_AGN

from .. import sacc_io
from .. import theory as fiducial_theory
from . import networks, operators
from .cosmology import (
    Background,
    Basis,
    Perturbations,
    _limber_z_spline,
    _sigma8_today,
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
        "m_nu": float(ref.m_nu),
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
    }
    dark_energy = cosmo["dark_energy"]
    if dark_energy == "wcdm":
        values["w"] = cosmo["w0"]
    elif dark_energy == "w0wa":
        values["w0"] = cosmo["w0"]
        values["wa"] = cosmo["wa"]
    return all(
        CP_EMULATOR_BOUNDS[k][0] <= float(v) <= CP_EMULATOR_BOUNDS[k][1]
        for k, v in values.items()
    )


def halo_b2(b1):
    """The quadratic bias of halos of linear bias ``b1`` (Lazeyras et al. 2016,
    arXiv:1511.01096). Galaxies fill halos of many masses, and lie above it."""
    return 0.412 - 2.143 * b1 + 0.929 * b1**2 + 0.008 * b1**3


def _uniform_grid_params(grid: np.ndarray) -> tuple[float, float, float, int]:
    g0 = float(grid[0])
    g1 = float(grid[-1])
    n = len(grid)
    return g0, g1, (n - 1) / (g1 - g0), n


def _uniform_interp_setup(x, grid: np.ndarray):
    """O(1) linear-interpolation indices, fractions, and in-bounds mask on uniform ``grid``."""
    g0, g1, inv_d, n = _uniform_grid_params(grid)
    u = (x - g0) * inv_d
    idx = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, n - 2)
    frac = u - idx
    inside = (x >= g0) & (x <= g1)
    return idx, frac, inside


def _uniform_interp_clamped(x, grid: np.ndarray, fp):
    """O(1) linear interpolation on uniform ``grid``, clamped at ends (matches ``jnp.interp``)."""
    g0, g1, inv_d, n = _uniform_grid_params(grid)
    xc = jnp.clip(x, g0, g1)
    u = (xc - g0) * inv_d
    idx = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, n - 2)
    frac = u - idx
    return fp[idx] + frac * (fp[idx + 1] - fp[idx])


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
        # Deduplicate (family, i, j) pairs across slots (e.g., real-space xi_+ and xi_-
        # share identical E-mode C_ell) so Limber, exact, and TATT evaluate each pair once.
        uniq_map: dict[tuple[str, int, int], int] = {}
        self._unique_slots: list[tuple[str, int, int]] = []
        slot_to_unique = []
        for slot in self._slots:
            if slot not in uniq_map:
                uniq_map[slot] = len(self._unique_slots)
                self._unique_slots.append(slot)
            slot_to_unique.append(uniq_map[slot])
        self._slot_to_unique = np.asarray(slot_to_unique, dtype=np.int32)
        self._u_by_family: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for fam in ("GG", "GL", "LL"):
            pos = [k for k, (f, _, _) in enumerate(self._unique_slots) if f == fam]
            self._u_by_family[fam] = (
                np.asarray(pos, dtype=np.int32),
                np.asarray([self._unique_slots[k][1] for k in pos], dtype=np.int32),
                np.asarray([self._unique_slots[k][2] for k in pos], dtype=np.int32),
            )
        # Sign with which shear B-modes (e.g. TATT II-BB) enter each slot:
        # +1 for xi_+, -1 for xi_-, 0 for harmonic EE / GL / GG / gammat / w.
        self._bb_sign = [
            1.0
            if k.startswith(f"{sacc_io.XI_PLUS}:")
            else (-1.0 if k.startswith(f"{sacc_io.XI_MINUS}:") else 0.0)
            for k in data_vector.keys
        ]
        self._has_bb_slots = any(s != 0.0 for s in self._bb_sign)
        ll_pos = self._u_by_family["LL"][0]
        u_to_ll = {int(u): k for k, u in enumerate(ll_pos)}
        self._slot_bb_idx = np.asarray(
            [
                u_to_ll.get(int(self._slot_to_unique[k]), 0)
                for k in range(len(self._slots))
            ],
            dtype=np.int32,
        )
        self._slot_bb_sign_arr = np.asarray(self._bb_sign, dtype=float)

        self._operators = np.asarray(data_vector.operators, float)
        if self._operators.shape[2] != len(self.ells):
            raise ValueError("operators do not act on the multipole nodes")
        self._selection = np.asarray(data_vector.indices)
        n_bands = self._operators.shape[1]
        self._kept_slot = np.asarray(self._selection // n_bands, dtype=np.int32)
        self._kept_op = np.asarray(
            self._operators.reshape(-1, len(self.ells))[self._selection], dtype=float
        )

        self.z = np.asarray(self.grid.z, float)
        self._simpson_z = np.asarray(simpsons_weights_avg(len(self.z)), dtype=float)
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
        self._lnk_pt = np.log(k_pt)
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

    _project_chunk_z = 64

    def _limber_tatt_chunked(
        self,
        get_param,
        pert,
        nz,
        h_z,
        chi,
        measure,
        d_z,
        b1,
        a1,
        m_arr,
        w_g,
        w_m,
        w_l_lens,
        w_l,
        spin2,
        kappa,
        spec,
    ):
        """L2-cache-resident z-chunked Limber (+ TATT) projection over ``self.z``.

        Processes ``self._project_chunk_z`` redshifts per ``lax.scan`` step so the
        Hermite z-spline slice ``(B, N_K)``, Lagrange-4 k-interpolation, and TATT
        kernel slices stay inside L2 cache with zero ``(n_ell, n_z)`` transposes.
        """
        z = self.z
        n_z = len(z)
        n_ell = len(self.ells)
        block_z = self._project_chunk_z
        n_chunks = (n_z + block_z - 1) // block_z
        pad = n_chunks * block_z - n_z
        c_0 = SPEED_OF_LIGHT / 1000.0

        d_mat, idx_z, h00, h01, h10_dz, h11_dz = spec
        lnk_u = np.log(pert.k)
        lnk0, lnk1 = float(lnk_u[0]), float(lnk_u[-1])
        n_k = len(lnk_u)
        dlnk = (lnk1 - lnk0) / (n_k - 1)
        ln_ell_half = jnp.asarray(np.log(np.asarray(self.ells, float) + 0.5))

        idx_z_c = jnp.asarray(
            np.pad(idx_z, (0, pad), mode="edge").reshape(n_chunks, block_z)
        )
        h00_c = jnp.asarray(np.pad(h00, (0, pad)).reshape(n_chunks, block_z))
        h01_c = jnp.asarray(np.pad(h01, (0, pad)).reshape(n_chunks, block_z))
        h10_c = jnp.asarray(np.pad(h10_dz, (0, pad)).reshape(n_chunks, block_z))
        h11_c = jnp.asarray(np.pad(h11_dz, (0, pad)).reshape(n_chunks, block_z))
        d_mat_j = jnp.asarray(d_mat, dtype=h_z.dtype)

        def _chunk2d(arr):
            if pad:
                arr = jnp.pad(arr, ((0, 0), (0, pad)))
            return arr.reshape(arr.shape[0], n_chunks, block_z).transpose(1, 0, 2)

        gg_pos, gg_i, gg_j = self._u_by_family["GG"]
        gl_pos, gl_i, gl_j = self._u_by_family["GL"]
        ll_pos, ll_i, ll_j = self._u_by_family["LL"]
        n_gg, n_gl, n_ll = len(gg_pos), len(gl_pos), len(ll_pos)

        mm_parts, mm_slices = [], []
        cursor = 0
        if n_ll:
            mm_parts.append(w_l[ll_i] * w_l[ll_j])
            mm_slices.append(("LL", cursor, cursor + n_ll))
            cursor += n_ll
        if self.include_mag_bias and n_gl:
            mm_parts.append(w_m[gl_i] * w_l[gl_j])
            mm_slices.append(("ML", cursor, cursor + n_gl))
            cursor += n_gl
        if self.include_mag_bias and n_gg:
            mm_parts.append(w_m[gg_i] * w_m[gg_j])
            mm_slices.append(("MM", cursor, cursor + n_gg))
            cursor += n_gg
        w_mm = (
            jnp.concatenate(mm_parts, axis=0) * measure[None, :]
            if mm_parts
            else jnp.zeros((0, n_z), dtype=h_z.dtype)
        )

        cr_parts, cr_slices = [], []
        cursor = 0
        if n_gl:
            cr_parts.append(w_g[gl_i] * w_l[gl_j])
            cr_slices.append(("GL", cursor, cursor + n_gl))
            cursor += n_gl
        if self.include_mag_bias and n_gg:
            cr_parts.append(w_m[gg_i] * w_g[gg_j] + w_g[gg_i] * w_m[gg_j])
            cr_slices.append(("GM", cursor, cursor + n_gg))
            cursor += n_gg
        w_cr = (
            jnp.concatenate(cr_parts, axis=0) * measure[None, :]
            if cr_parts
            else jnp.zeros((0, n_z), dtype=h_z.dtype)
        )
        w_cb = (
            (w_g[gg_i] * w_g[gg_j]) * measure[None, :]
            if n_gg
            else jnp.zeros((0, n_z), dtype=h_z.dtype)
        )

        cold_needed = bool(self.cold and self._g_idx and (n_gg or len(cr_parts)))
        lnp_m = pert.lnp
        yp_m = d_mat_j @ lnp_m
        lnp_cb = pert._cold_lnp() if cold_needed else None
        yp_cb = (d_mat_j @ lnp_cb) if cold_needed else None

        use_tatt = self._tatt_engine is not None
        has_bb = bool(use_tatt and self._has_bb_slots and n_ll)
        k0_slices, k3_slices = [], []
        if use_tatt:
            p_lin_z0 = pert.linear_today(self.k_pt)
            ker = self._tatt_engine.kernels(p_lin_z0)
            k_00e = ker["A_0_0E"] + ker["C_0_0E"]
            k_0e0e = ker["A_0E_0E"]
            k_e2e2 = ker["A_E2_E2"]
            k_0e2 = ker["A_0_E2"] + ker["B_0_E2"]
            k_d0ee2 = ker["D_0E_E2"]
            if has_bb:
                k_0b0b, k_b2b2, k_d0bb2 = ker["A_0B_0B"], ker["A_B2_B2"], ker["D_0B_B2"]

            d4 = d_z**4
            omega_m0 = pert.background.Omega_m0
            a1d = self._density_alignment(get_param, a1)
            eta1 = get_param("eta_IA", 0.0)
            a2 = get_param("A2_IA", 0.0)
            eta2 = get_param("eta2_IA", 0.0)
            z_fac = (1.0 + z) / (1.0 + self.ia_z_pivot)
            c1 = -1.0 * self.c1_rho_crit * omega_m0 * (z_fac**eta1) / d_z
            c2 = 5.0 * a2 * self.c1_rho_crit * omega_m0 * (z_fac**eta2) / (d_z**2)
            one_plus_m = (1.0 + m_arr)[:, None]
            w_ia = nz[jnp.asarray(self._l_idx)] * (h_z / c_0)[None, :] * one_plus_m
            w_lens_m = w_l_lens * one_plus_m
            w_ia_m = w_ia * measure[None, :]
            c1_d4, c2_d4 = c1 * d4, c2 * d4
            c1c1_d4, c1c2_d4, c2c2_d4 = (c1**2) * d4, (c1 * c2) * d4, (c2**2) * d4

            k0_parts, k3_parts = [], []
            if n_ll:
                w_gi_ij = w_lens_m[ll_i] * w_ia_m[ll_j]
                w_gi_ji = w_lens_m[ll_j] * w_ia_m[ll_i]
                w_ii = w_ia[ll_i] * w_ia_m[ll_j]
                a1_i, a1_j = a1[ll_i, None], a1[ll_j, None]
                a1d_i, a1d_j = a1d[ll_i, None], a1d[ll_j, None]
                k0_parts.append(
                    (a1d_j * w_gi_ij + a1d_i * w_gi_ji) * c1_d4[None, :]
                    + (a1_i * a1d_j + a1d_i * a1_j) * w_ii * c1c1_d4[None, :]
                )
                k0_slices.append(("LL", 0, n_ll))
                k3_parts.append(
                    (w_gi_ij + w_gi_ji) * c2_d4[None, :]
                    + (a1_i + a1_j) * w_ii * c1c2_d4[None, :]
                )
                k3_slices.append(("LL", 0, n_ll))
                w_k1 = (a1d_i * a1d_j) * w_ii * c1c1_d4[None, :]
                w_k2 = w_ii * c2c2_d4[None, :]
                w_k4 = (a1d_i + a1d_j) * w_ii * c1c2_d4[None, :]
            else:
                w_k1 = w_k2 = w_k4 = jnp.zeros((0, n_z), dtype=h_z.dtype)

            if n_gl and self._g_idx:
                w_g_raw = (
                    nz[jnp.asarray(self._g_idx)] * (h_z / c_0)[None, :] * b1[:, None]
                )
                w_gl_pair = w_g_raw[gl_i] * w_ia_m[gl_j]
                a1d_gl = a1d[gl_j, None]
                s0 = sum(p.shape[0] for p in k0_parts)
                k0_parts.append(a1d_gl * w_gl_pair * c1_d4[None, :])
                k0_slices.append(("GL", s0, s0 + n_gl))
                s3 = sum(p.shape[0] for p in k3_parts)
                k3_parts.append(w_gl_pair * c2_d4[None, :])
                k3_slices.append(("GL", s3, s3 + n_gl))
                if self.include_mag_bias:
                    w_ml_pair = w_m[gl_i] * w_ia_m[gl_j]
                    s0 = sum(p.shape[0] for p in k0_parts)
                    k0_parts.append(a1d_gl * w_ml_pair * c1_d4[None, :])
                    k0_slices.append(("ML", s0, s0 + n_gl))
                    s3 = sum(p.shape[0] for p in k3_parts)
                    k3_parts.append(w_ml_pair * c2_d4[None, :])
                    k3_slices.append(("ML", s3, s3 + n_gl))

            w_k0 = (
                jnp.concatenate(k0_parts, axis=0)
                if k0_parts
                else jnp.zeros((0, n_z), dtype=h_z.dtype)
            )
            w_k3 = (
                jnp.concatenate(k3_parts, axis=0)
                if k3_parts
                else jnp.zeros((0, n_z), dtype=h_z.dtype)
            )
            pt0, pt1 = float(self._lnk_pt[0]), float(self._lnk_pt[-1])
            n_pt = len(self._lnk_pt)
            dpt = (pt1 - pt0) / (n_pt - 1)
        else:
            w_k0 = w_k3 = w_k1 = w_k2 = w_k4 = jnp.zeros((0, n_z), dtype=h_z.dtype)

        ln_chi = jnp.log(chi)
        ln_chi_c = (jnp.pad(ln_chi, (0, pad)) if pad else ln_chi).reshape(
            n_chunks, block_z
        )
        scan_in = (
            ln_chi_c,
            idx_z_c,
            h00_c,
            h01_c,
            h10_c,
            h11_c,
            _chunk2d(w_mm),
            _chunk2d(w_cb),
            _chunk2d(w_cr),
            _chunk2d(w_k0),
            _chunk2d(w_k3),
            _chunk2d(w_k1),
            _chunk2d(w_k2),
            _chunk2d(w_k4),
        )
        init = (
            jnp.zeros((w_mm.shape[0], n_ell), dtype=h_z.dtype),
            jnp.zeros((w_cb.shape[0], n_ell), dtype=h_z.dtype),
            jnp.zeros((w_cr.shape[0], n_ell), dtype=h_z.dtype),
            jnp.zeros((w_k0.shape[0], n_ell), dtype=h_z.dtype),
            jnp.zeros((w_k3.shape[0], n_ell), dtype=h_z.dtype),
            jnp.zeros((n_ll if use_tatt else 0, n_ell), dtype=h_z.dtype),
            jnp.zeros((n_ll if has_bb else 0, n_ell), dtype=h_z.dtype),
        )

        def _body(acc, xs):
            a_mm, a_cb, a_cr, a_k0, a_k3, a_ll_e, a_ll_b = acc
            (
                ln_chi_b,
                iz,
                c00,
                c01,
                c10,
                c11,
                wmm_b,
                wcb_b,
                wcr_b,
                wk0_b,
                wk3_b,
                wk1_b,
                wk2_b,
                wk4_b,
            ) = xs
            lnk = ln_ell_half[None, :] - ln_chi_b[:, None]
            x = (jnp.clip(lnk, lnk0, lnk1) - lnk0) / dlnk
            ik = jnp.clip(jnp.floor(x).astype(jnp.int32), 1, n_k - 3)
            t = x - ik
            hi_s = jnp.maximum(lnk - lnk1, 0.0) / dlnk
            lo_s = jnp.minimum(lnk - lnk0, 0.0) / dlnk
            tm1, tm2, tp1 = t - 1.0, t - 2.0, t + 1.0
            wm1 = -t * tm1 * tm2 / 6.0
            w0 = tp1 * tm1 * tm2 / 2.0
            w1 = -tp1 * t * tm2 / 2.0
            w2 = tp1 * t * tm1 / 6.0

            def _interp_p(lnp, yp):
                tz = (
                    c00[:, None] * lnp[iz]
                    + c01[:, None] * lnp[iz + 1]
                    + c10[:, None] * yp[iz]
                    + c11[:, None] * yp[iz + 1]
                )
                v = (
                    wm1 * jnp.take_along_axis(tz, ik - 1, axis=-1)
                    + w0 * jnp.take_along_axis(tz, ik, axis=-1)
                    + w1 * jnp.take_along_axis(tz, ik + 1, axis=-1)
                    + w2 * jnp.take_along_axis(tz, ik + 2, axis=-1)
                )
                return jnp.exp(
                    v
                    + (tz[:, -1] - tz[:, -2])[:, None] * hi_s
                    + (tz[:, 1] - tz[:, 0])[:, None] * lo_s
                )

            pmm = _interp_p(lnp_m, yp_m)
            if mm_parts:
                a_mm = a_mm + wmm_b @ pmm
            if cold_needed:
                pcb = _interp_p(lnp_cb, yp_cb)
                pcr = jnp.sqrt(pmm * pcb)
            else:
                pcb = pcr = pmm
            if n_gg:
                a_cb = a_cb + wcb_b @ pcb
            if cr_parts:
                a_cr = a_cr + wcr_b @ pcr

            if use_tatt:
                xp = (lnk - pt0) / dpt
                inside = (lnk >= pt0) & (lnk <= pt1)
                ip = jnp.clip(jnp.floor(xp).astype(jnp.int32), 0, n_pt - 2)
                fp = jnp.clip(xp - ip, 0.0, 1.0)

                def _itatt(arr):
                    return jnp.where(
                        inside, arr[ip] + fp * (arr[ip + 1] - arr[ip]), 0.0
                    )

                if k0_slices:
                    a_k0 = a_k0 + wk0_b @ _itatt(k_00e)
                    a_k3 = a_k3 + wk3_b @ _itatt(k_0e2)
                if n_ll:
                    a_ll_e = (
                        a_ll_e
                        + wk1_b @ _itatt(k_0e0e)
                        + wk2_b @ _itatt(k_e2e2)
                        + wk4_b @ _itatt(k_d0ee2)
                    )
                if has_bb:
                    a_ll_b = (
                        a_ll_b
                        + wk2_b @ _itatt(k_b2b2)
                        + wk4_b @ _itatt(k_d0bb2)
                        + wk1_b @ _itatt(k_0b0b)
                    )
            return (a_mm, a_cb, a_cr, a_k0, a_k3, a_ll_e, a_ll_b), None

        (a_mm, a_cb, a_cr, a_k0, a_k3, a_ll_e, a_ll_b), _ = jax.lax.scan(
            _body, init, scan_in
        )

        u_cls = jnp.zeros((len(self._unique_slots), n_ell), dtype=h_z.dtype)
        for tag, s0, s1 in mm_slices:
            if tag == "LL":
                u_cls = u_cls.at[ll_pos].add(a_mm[s0:s1] * (spin2**2)[None, :])
            elif tag == "ML":
                u_cls = u_cls.at[gl_pos].add(a_mm[s0:s1] * (spin2 * kappa)[None, :])
            else:
                u_cls = u_cls.at[gg_pos].add(a_mm[s0:s1] * (kappa**2)[None, :])
        for tag, s0, s1 in cr_slices:
            if tag == "GL":
                u_cls = u_cls.at[gl_pos].add(a_cr[s0:s1] * spin2[None, :])
            else:
                u_cls = u_cls.at[gg_pos].add(a_cr[s0:s1] * kappa[None, :])
        if n_gg:
            u_cls = u_cls.at[gg_pos].add(a_cb)
        if use_tatt:
            if n_ll:
                u_cls = u_cls.at[ll_pos].add(a_ll_e * (spin2**2)[None, :])
            for (tag, s0, s1), (_, t0, t1) in zip(k0_slices, k3_slices):
                val = a_k0[s0:s1] + a_k3[t0:t1]
                if tag == "LL":
                    u_cls = u_cls.at[ll_pos].add(val * (spin2**2)[None, :])
                elif tag == "GL":
                    u_cls = u_cls.at[gl_pos].add(val * spin2[None, :])
                else:
                    u_cls = u_cls.at[gl_pos].add(val * (spin2 * kappa)[None, :])
        tatt_bb_ll = (a_ll_b * (spin2**2)[None, :]) if has_bb else None
        return u_cls, tatt_bb_ll

    def _project(self, get_param, pert, nz):
        z = self.z
        dz = float(z[1] - z[0])
        c_0 = SPEED_OF_LIGHT / 1000.0
        ells = jnp.asarray(self.ells)
        names = self.tracers
        bg = pert.background
        h_z = bg.hubble_parameter(z, units="km/s/Mpc")
        chi = bg.comoving_distance(z)
        weights = jnp.asarray(self._simpson_z, dtype=float)
        measure = (c_0 * dz) * weights / (h_z * chi**2)
        spin2 = (
            jnp.sqrt(jnp.clip((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0), 0.0))
            / (ells + 0.5) ** 2
        )
        kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2

        # Match cloelib PositionsTracer / ShearTracer trapezoidal normalization on self.z.
        norm_trap = (-0.5 * (nz[:, 0] + nz[:, -1]) + jnp.sum(nz, axis=1)) * dz
        nz_norm = nz / norm_trap[:, None]

        lens_pref = 1.5 * (bg.H0 / c_0) ** 2 * bg.Omega_m0 * (1.0 + z) * chi
        sigma_fn = getattr(pert, "Sigma", None)
        if sigma_fn is not None:
            lens_pref = lens_pref * sigma_fn(z)

        b1 = w_g = w_m = None
        if self._g_idx:
            g_idx = jnp.asarray(self._g_idx)
            b1 = jnp.stack(
                [get_param(f"bias_{names[j][1:]}", np.nan) for j in self._g_idx]
            )
            nz_g = nz_norm[g_idx]
            w_g = b1[:, None] * nz_g * (h_z / c_0)[None, :]
            if self.include_mag_bias:
                mag_coeff = jnp.stack(
                    [
                        5.0 * get_param(f"mag_slope_{names[j][1:]}", np.nan) - 2.0
                        for j in self._g_idx
                    ]
                )
                w_m = (lensing_efficiency(nz_g, chi, dz) * lens_pref[None, :]) * (
                    mag_coeff[:, None]
                )

        a1 = m_arr = w_l_lens = w_l = d_z = None
        if self._l_idx:
            l_idx = jnp.asarray(self._l_idx)
            nz_l = nz_norm[l_idx]
            shared_m = get_param("m", 0.0)
            m_arr = jnp.stack(
                [get_param(f"m_{names[j][1:]}", shared_m) for j in self._l_idx]
            )
            a1 = self._alignment(get_param)
            eta_ia = get_param("eta_IA", 0.0)
            d_z = pert.growth_factor(z)
            w_l_lens = lensing_efficiency(nz_l, chi, dz) * lens_pref[None, :]
            ia_fac = (
                (-h_z / c_0)
                * self.c1_rho_crit
                * bg.Omega_m0
                * (((1.0 + z) / (1.0 + self.ia_z_pivot)) ** eta_ia)
                / d_z
            )
            w_l_ia = (a1[:, None] * nz_l) * ia_fac[None, :]
            w_l = (1.0 + m_arr)[:, None] * (w_l_lens + w_l_ia)

        spec = (
            _limber_z_spline(pert.z.tobytes(), np.asarray(z, float).tobytes())
            if (
                isinstance(pert, Perturbations)
                and self.limber_precision != "mixed"
                and not self.include_nl_bias
            )
            else None
        )
        if spec is not None:
            u_cls, tatt_bb_ll = self._limber_tatt_chunked(
                get_param,
                pert,
                nz_norm,
                h_z,
                chi,
                measure,
                d_z,
                b1,
                a1,
                m_arr,
                w_g,
                w_m,
                w_l_lens,
                w_l,
                spin2,
                kappa,
                spec,
            )
            if self.exact:
                u_cls = u_cls + self._exact_delta(
                    pert, nz_norm, h_z, chi, weights, b1, w_m, w_l, d_z
                )
            cls = u_cls[self._slot_to_unique]
            if tatt_bb_ll is not None:
                cls = cls + (
                    jnp.asarray(self._slot_bb_sign_arr)[:, None]
                    * tatt_bb_ll[self._slot_bb_idx]
                )
            return cls

        k_lz = (ells[:, None] + 0.5) / chi[None, :]
        lnk_lz = (
            jnp.asarray(np.log(np.asarray(self.ells, float) + 0.5))[:, None]
            - jnp.log(chi)[None, :]
        )
        p_mm, p_cross, p_cb = pert.limber_power_spectra(
            k_lz, z, lnk_lz=lnk_lz, cold=bool(self.cold and self._g_idx)
        )

        mixed = self.limber_precision == "mixed"
        measure_m = measure.astype(jnp.float32) if mixed else measure

        def _limber_dot(pairs, pk):
            if mixed:
                return jnp.matmul(
                    pairs.astype(jnp.float32) * measure_m[None, :],
                    pk.astype(jnp.float32).T,
                    preferred_element_type=jnp.float32,
                ).astype(h_z.dtype)
            return (pairs * measure_m[None, :]) @ pk.T

        gg_pos, gg_i, gg_j = self._u_by_family["GG"]
        gl_pos, gl_i, gl_j = self._u_by_family["GL"]
        ll_pos, ll_i, ll_j = self._u_by_family["LL"]

        u_cls = jnp.zeros((len(self._unique_slots), len(self.ells)), dtype=h_z.dtype)

        # Group active unique pairs by base power spectrum (at most 3 BLAS GEMMs).
        mm_parts, mm_slices = [], []
        cursor = 0
        if len(ll_pos):
            mm_parts.append(w_l[ll_i] * w_l[ll_j])
            mm_slices.append(("LL", cursor, cursor + len(ll_pos)))
            cursor += len(ll_pos)
        if self.include_mag_bias and len(gl_pos):
            mm_parts.append(w_m[gl_i] * w_l[gl_j])
            mm_slices.append(("ML", cursor, cursor + len(gl_pos)))
            cursor += len(gl_pos)
        if self.include_mag_bias and len(gg_pos):
            mm_parts.append(w_m[gg_i] * w_m[gg_j])
            mm_slices.append(("MM", cursor, cursor + len(gg_pos)))
            cursor += len(gg_pos)
        if mm_parts:
            res_mm = _limber_dot(jnp.concatenate(mm_parts, axis=0), p_mm)
            for tag, s0, s1 in mm_slices:
                if tag == "LL":
                    u_cls = u_cls.at[ll_pos].add(res_mm[s0:s1] * (spin2**2)[None, :])
                elif tag == "ML":
                    u_cls = u_cls.at[gl_pos].add(
                        res_mm[s0:s1] * (spin2 * kappa)[None, :]
                    )
                else:
                    u_cls = u_cls.at[gg_pos].add(res_mm[s0:s1] * (kappa**2)[None, :])

        cr_parts, cr_slices = [], []
        cursor = 0
        if len(gl_pos):
            cr_parts.append(w_g[gl_i] * w_l[gl_j])
            cr_slices.append(("GL", cursor, cursor + len(gl_pos)))
            cursor += len(gl_pos)
        if self.include_mag_bias and len(gg_pos):
            cr_parts.append(w_m[gg_i] * w_g[gg_j] + w_g[gg_i] * w_m[gg_j])
            cr_slices.append(("GM", cursor, cursor + len(gg_pos)))
            cursor += len(gg_pos)
        if cr_parts:
            res_cr = _limber_dot(jnp.concatenate(cr_parts, axis=0), p_cross)
            for tag, s0, s1 in cr_slices:
                if tag == "GL":
                    u_cls = u_cls.at[gl_pos].add(res_cr[s0:s1] * spin2[None, :])
                else:
                    u_cls = u_cls.at[gg_pos].add(res_cr[s0:s1] * kappa[None, :])

        if len(gg_pos):
            res_cb = _limber_dot(w_g[gg_i] * w_g[gg_j], p_cb)
            u_cls = u_cls.at[gg_pos].add(res_cb)

        if self.exact:
            u_cls = u_cls + self._exact_delta(
                pert, nz_norm, h_z, chi, weights, b1, w_m, w_l, d_z
            )

        tatt_bb_ll = None
        if self._tatt_engine is not None:
            p_lin_z0 = pert.linear_today(self.k_pt)
            u_tatt_ee, tatt_bb_ll = self._tatt_delta(
                get_param,
                pert,
                nz_norm,
                h_z,
                measure,
                lnk_lz,
                d_z,
                b1,
                a1,
                m_arr,
                w_l_lens,
                w_m,
                spin2,
                kappa,
                p_lin_z0,
            )
            u_cls = u_cls + u_tatt_ee

        cls = u_cls[self._slot_to_unique]
        if tatt_bb_ll is not None:
            cls = cls + (
                jnp.asarray(self._slot_bb_sign_arr)[:, None]
                * tatt_bb_ll[self._slot_bb_idx]
            )
        if self.include_nl_bias:
            cls = cls + self._nlbias_delta(
                get_param,
                pert,
                nz_norm,
                h_z,
                measure,
                k_lz,
                lnk_lz,
                b1,
                m_arr,
                w_l_lens,
                w_m,
                p_mm,
                spin2,
                kappa,
                pert.linear_today(self.k_pt, cold=self.cold),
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

    def _exact_delta(self, pert, nz, h_z, chi, weights, b1, w_m, w_l, d_z):
        """Exact minus Limber projection of the linear spectrum, per unique slot, on the
        multipoles up to the exact limit (zero above)."""
        from .exact import DLN_CHI

        z, proj = self.z, self._projection
        c_0 = SPEED_OF_LIGHT / 1000.0
        h_c = h_z / c_0
        growth = pert.growth_factor(z) if d_z is None else d_z
        n_exact = int(np.sum(self._exact_mask))
        nodes = proj.ells
        k_lz = (nodes[:, None] + 0.5) / chi[None, :]
        lnk_lz = jnp.log(k_lz)
        lnp = jnp.log(pert.linear_today(self.k_pt))
        lnk = self._lnk_pt
        slope_lo = (lnp[1] - lnp[0]) / (lnk[1] - lnk[0])
        k = proj.wavenumbers(chi)
        lnk_k = jnp.log(k)

        def p_lin_from_lnk(x, k_val):
            low = slope_lo * jnp.minimum(x - lnk[0], 0.0)
            return jnp.exp(_uniform_interp_clamped(x, lnk, lnp) + low) * (
                k_val < self.k_pt[-1]
            )

        if self.cold:
            half_cb = 0.5 * (jnp.log(pert.linear_today(self.k_pt, cold=True)) - lnp)

            def cold_amp(x):
                return jnp.exp(_uniform_interp_clamped(x, lnk, half_cb))
        else:

            def cold_amp(x):
                return jnp.ones_like(x)

        chi_weights = proj.prepare_chi(chi)
        delta = {}
        density = mag = shear = None
        if self._g_idx and set(self.exact) & {"GG", "GL"}:
            unit = nz[jnp.asarray(self._g_idx)] * h_c
            growth_g = pert.growth_factor(z, cold=self.cold)
            density = b1[:, None] * unit * growth_g
            mag = w_m * growth if self.include_mag_bias else None
            rsd = (
                unit * growth_g * pert.growth_rate(z, cold=self.cold)
                if self.rsd
                else None
            )
            if self.cold:
                delta["G"] = (
                    proj.transfer(chi, density, rsd, chi_weights=chi_weights)
                    * cold_amp(lnk_k)[:, None]
                )
                if mag is not None:
                    delta["G"] = delta["G"] + proj.transfer(
                        chi, potential=mag, chi_weights=chi_weights
                    )
            else:
                delta["G"] = proj.transfer(
                    chi, density, rsd, mag, chi_weights=chi_weights
                )
        if self._l_idx and set(self.exact) & {"GL", "LL"}:
            shear = w_l * growth
            delta["L"] = proj.transfer(
                chi, potential=shear, spin2=True, chi_weights=chi_weights
            )

        p_k = p_lin_from_lnk(lnk_k, k)
        p_lz = p_lin_from_lnk(lnk_lz, k_lz)
        c_lz = cold_amp(lnk_lz)
        measure_e = weights * float(z[1] - z[0]) / (h_c * chi**2)
        kappa_n = nodes * (nodes + 1.0) / (nodes + 0.5) ** 2
        s_shear_n = proj.s_shear / (nodes + 0.5) ** 2
        spec_w = (2.0 / np.pi * DLN_CHI) * (k**3 * p_k)
        interp_t = jnp.asarray(self._exact_interp).T

        u_out = jnp.zeros((len(self._unique_slots), len(self.ells)), dtype=h_z.dtype)
        for family in self.exact:
            pos, idx_a, idx_b = self._u_by_family[family]
            if not len(pos):
                continue
            a, b = family
            exact_pair = jnp.einsum(
                "lpk,lk->pl",
                delta[a][:, idx_a, :] * delta[b][:, idx_b, :],
                spec_w,
            )
            if family == "GG":
                p_dd = (p_lz * (c_lz**2)).T
                flat_pair = ((density[idx_a] * density[idx_b]) * measure_e) @ p_dd
                if mag is not None:
                    p_dm = (p_lz * c_lz * kappa_n[:, None]).T
                    p_mm_e = (p_lz * (kappa_n**2)[:, None]).T
                    flat_pair = (
                        flat_pair
                        + (
                            (density[idx_a] * mag[idx_b] + mag[idx_a] * density[idx_b])
                            * measure_e
                        )
                        @ p_dm
                        + ((mag[idx_a] * mag[idx_b]) * measure_e) @ p_mm_e
                    )
            elif family == "GL":
                p_ds = (p_lz * c_lz * s_shear_n[:, None]).T
                flat_pair = ((density[idx_a] * shear[idx_b]) * measure_e) @ p_ds
                if mag is not None:
                    p_ms = (p_lz * (kappa_n * s_shear_n)[:, None]).T
                    flat_pair = (
                        flat_pair + ((mag[idx_a] * shear[idx_b]) * measure_e) @ p_ms
                    )
            else:
                p_ss = (p_lz * (s_shear_n**2)[:, None]).T
                flat_pair = ((shear[idx_a] * shear[idx_b]) * measure_e) @ p_ss
            u_out = u_out.at[pos, :n_exact].set((exact_pair - flat_pair) @ interp_t)
        return u_out

    def _nlbias_delta(
        self,
        get_param,
        pert,
        nz,
        h_z,
        measure,
        k_lz,
        lnk_lz,
        b1,
        m_arr,
        w_l_lens,
        w_m,
        p_mm,
        spin2,
        kappa,
        p_lin_z0,
    ):
        """Pure-JAX one-loop McDonald & Roy (2009) nonlinear galaxy-bias delta-C_ell."""
        z = self.z
        c_0 = SPEED_OF_LIGHT / 1000.0
        ker = self._nlbias_engine.kernels(p_lin_z0)

        d_z = pert.growth_factor(z, cold=self.cold)
        d4 = d_z**4

        idx, frac, inside = _uniform_interp_setup(lnk_lz, self._lnk_pt)
        ker_stack = jnp.stack(
            [
                ker["Pd1d2"],
                ker["Pd2d2"],
                ker["Pd1s2"],
                ker["Pd2s2"],
                ker["Ps2s2"],
                ker["sig3nl"],
            ],
            axis=0,
        )
        interp_all = jnp.where(
            inside[None],
            ker_stack[:, idx]
            + frac[None] * (ker_stack[:, idx + 1] - ker_stack[:, idx]),
            0.0,
        )
        p_d1d2, p_d2d2_raw, p_d1s2, p_d2s2_raw, p_s2s2_raw, p_s3nl = interp_all
        k2_pnl = (k_lz**2) * p_mm

        names = self.tracers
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
        if need_sub:
            in_mask = inside.astype(h_z.dtype)
            dcl_gg_sub = (
                dcl_gg_common
                + c_d2d2[None, :, :]
                * _gg_int(p_d2d2_raw - 2.0 * sig4 * in_mask, w_g_d4, w_g)
                + c_d2s2[None, :, :]
                * _gg_int(p_d2s2_raw - (4.0 / 3.0) * sig4 * in_mask, w_g_d4, w_g)
                + c_s2s2[None, :, :]
                * _gg_int(p_s2s2_raw - (8.0 / 9.0) * sig4 * in_mask, w_g_d4, w_g)
            )
        else:
            dcl_gg_sub = None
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
            w_lens = w_l_lens * (1.0 + m_arr)[:, None]
            dcl_gl = _cross_delta(w_lens) * spin2[:, None, None]

        dcl_gm = None
        if self.include_mag_bias:
            dcl_gm = _cross_delta(w_m) * kappa[:, None, None]

        extra = []
        for (family, i, j), sub in zip(self._slots, self._slot_subtract_sig4):
            if family == "GG":
                val = dcl_gg_sub[:, i, j] if sub else dcl_gg_raw[:, i, j]
                if dcl_gm is not None:
                    val = val + dcl_gm[:, i, j] + dcl_gm[:, j, i]
            elif family == "GL":
                val = dcl_gl[:, i, j]
            else:
                val = jnp.zeros(len(self.ells), dtype=h_z.dtype)
            extra.append(val)
        return jnp.stack(extra)

    def _tatt_delta(
        self,
        get_param,
        pert,
        nz,
        h_z,
        measure,
        lnk_lz,
        d_z,
        b1,
        a1,
        m_arr,
        w_l_lens,
        w_m,
        spin2,
        kappa,
        p_lin_z0,
    ):
        """Pure-JAX one-loop TATT delta-C_ell beyond tree-level NLA (Blazek+19 / Navarro-Girones+26).

        Returns ``(u_tatt_ee, dcl_ll_bb)`` on the deduplicated unique slots and unique LL pairs.
        """
        z = self.z
        bg = pert.background
        c_0 = SPEED_OF_LIGHT / 1000.0
        ker = self._tatt_engine.kernels(p_lin_z0)

        d4 = d_z**4
        omega_m0 = bg.Omega_m0
        a1d = self._density_alignment(get_param, a1)
        eta1 = get_param("eta_IA", 0.0)
        a2 = get_param("A2_IA", 0.0)
        eta2 = get_param("eta2_IA", 0.0)
        z_fac = (1.0 + z) / (1.0 + self.ia_z_pivot)

        c1 = -1.0 * self.c1_rho_crit * omega_m0 * (z_fac**eta1) / d_z
        c2 = 5.0 * a2 * self.c1_rho_crit * omega_m0 * (z_fac**eta2) / (d_z**2)

        idx, frac, inside = _uniform_interp_setup(lnk_lz, self._lnk_pt)
        ker_e_list = [
            ker["A_0_0E"] + ker["C_0_0E"],
            ker["A_0E_0E"],
            ker["A_E2_E2"],
            ker["A_0_E2"] + ker["B_0_E2"],
            ker["D_0E_E2"],
        ]
        if self._has_bb_slots:
            ker_e_list.extend([ker["A_0B_0B"], ker["A_B2_B2"], ker["D_0B_B2"]])
        ker_stack = jnp.stack(ker_e_list, axis=0)
        t_all = jnp.where(
            inside[None],
            ker_stack[:, idx]
            + frac[None] * (ker_stack[:, idx + 1] - ker_stack[:, idx]),
            0.0,
        )
        t_00e, t_0e0e, t_e2e2, t_0e2, t_d0ee2 = t_all[:5]

        one_plus_m = (1.0 + m_arr)[:, None]
        w_ia = nz[jnp.asarray(self._l_idx)] * (h_z / c_0)[None, :] * one_plus_m
        w_lens = w_l_lens * one_plus_m
        w_ia_m = w_ia * measure[None, :]

        c1_d4 = c1 * d4
        c2_d4 = c2 * d4
        c1c1_d4 = (c1**2) * d4
        c1c2_d4 = (c1 * c2) * d4
        c2c2_d4 = (c2**2) * d4

        ll_pos, ll_i, ll_j = self._u_by_family["LL"]
        gl_pos, gl_i, gl_j = self._u_by_family["GL"]
        u_ee = jnp.zeros((len(self._unique_slots), len(self.ells)), dtype=h_z.dtype)

        # Accumulate active LL and GL terms per TATT kernel (5 tiny BLAS GEMMs total).
        k0_parts, k3_parts = [], []
        k0_slices, k3_slices = [], []
        n_ll = len(ll_pos)
        n_gl = len(gl_pos)
        w_ii = None
        if n_ll:
            w_gi_ij = w_lens[ll_i] * w_ia_m[ll_j]
            w_gi_ji = w_lens[ll_j] * w_ia_m[ll_i]
            w_ii = w_ia[ll_i] * w_ia_m[ll_j]
            a1_i, a1_j = a1[ll_i, None], a1[ll_j, None]
            a1d_i, a1d_j = a1d[ll_i, None], a1d[ll_j, None]
            k0_ll = (a1d_j * w_gi_ij + a1d_i * w_gi_ji) * c1_d4[None, :] + (
                a1_i * a1d_j + a1d_i * a1_j
            ) * w_ii * c1c1_d4[None, :]
            k3_ll = (w_gi_ij + w_gi_ji) * c2_d4[None, :] + (
                a1_i + a1_j
            ) * w_ii * c1c2_d4[None, :]
            k0_parts.append(k0_ll)
            k0_slices.append(("LL", 0, n_ll))
            k3_parts.append(k3_ll)
            k3_slices.append(("LL", 0, n_ll))
            ll_other = (
                ((a1d_i * a1d_j) * w_ii * c1c1_d4[None, :]) @ t_0e0e.T
                + (w_ii * c2c2_d4[None, :]) @ t_e2e2.T
                + ((a1d_i + a1d_j) * w_ii * c1c2_d4[None, :]) @ t_d0ee2.T
            )
            u_ee = u_ee.at[ll_pos].add(ll_other * (spin2**2)[None, :])

        if n_gl and self._g_idx:
            w_g_raw = nz[jnp.asarray(self._g_idx)] * (h_z / c_0)[None, :] * b1[:, None]
            w_gl_pair = w_g_raw[gl_i] * w_ia_m[gl_j]
            a1d_gl = a1d[gl_j, None]
            s0 = sum(p.shape[0] for p in k0_parts)
            k0_parts.append(a1d_gl * w_gl_pair * c1_d4[None, :])
            k0_slices.append(("GL", s0, s0 + n_gl))
            s3 = sum(p.shape[0] for p in k3_parts)
            k3_parts.append(w_gl_pair * c2_d4[None, :])
            k3_slices.append(("GL", s3, s3 + n_gl))
            if self.include_mag_bias:
                w_ml_pair = w_m[gl_i] * w_ia_m[gl_j]
                s0 = sum(p.shape[0] for p in k0_parts)
                k0_parts.append(a1d_gl * w_ml_pair * c1_d4[None, :])
                k0_slices.append(("ML", s0, s0 + n_gl))
                s3 = sum(p.shape[0] for p in k3_parts)
                k3_parts.append(w_ml_pair * c2_d4[None, :])
                k3_slices.append(("ML", s3, s3 + n_gl))

        if k0_parts:
            res_k0 = jnp.concatenate(k0_parts, axis=0) @ t_00e.T
            res_k3 = jnp.concatenate(k3_parts, axis=0) @ t_0e2.T
            for (tag, a0, a1_), (_, b0, b1_) in zip(k0_slices, k3_slices):
                val = res_k0[a0:a1_] + res_k3[b0:b1_]
                if tag == "LL":
                    u_ee = u_ee.at[ll_pos].add(val * (spin2**2)[None, :])
                elif tag == "GL":
                    u_ee = u_ee.at[gl_pos].add(val * spin2[None, :])
                else:
                    u_ee = u_ee.at[gl_pos].add(val * (spin2 * kappa)[None, :])

        dcl_ll_bb = None
        if self._has_bb_slots and n_ll:
            t_0b0b, t_b2b2, t_d0bb2 = t_all[5:8]
            a1d_i, a1d_j = a1d[ll_i, None], a1d[ll_j, None]
            dcl_ll_bb = (
                (w_ii * c2c2_d4[None, :]) @ t_b2b2.T
                + ((a1d_i + a1d_j) * w_ii * c1c2_d4[None, :]) @ t_d0bb2.T
                + ((a1d_i * a1d_j) * w_ii * c1c1_d4[None, :]) @ t_0b0b.T
            ) * (spin2**2)[None, :]
        return u_ee, dcl_ll_bb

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
            pert._lnp_cb = None
        nz, residual = self.nz_model.evaluate(get_param)
        cls = self._project(get_param, pert, nz)
        return cls, dict(residual=residual, in_box=pert.in_box())

    def predict_vector(self, get_param):
        """Predicted kept data vector (with attached systematics) and status dict."""
        cls, status = self.spectra(get_param)
        vec = jnp.einsum("dl,dl->d", jnp.asarray(self._kept_op), cls[self._kept_slot])
        for sys in self.vector.systematics:
            vec = sys.apply(vec, get_param, self.wl_bins)
        return vec, status

    def derived(self, get_param):
        """``(sigma8, S8, Omega_m)`` at the cosmology of ``get_param``."""
        cosmo = self.cosmology(get_param)
        bg = Background.from_cosmo(cosmo)
        sigma8 = _sigma8_today(
            bg, cosmo["dark_energy"], cosmo["logT"], self.nonlinear_model
        )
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
            r"(bias|d?b2|bs2|b3nl|bk2|mag_slope|m|A_IA|A1d_IA|A_tilt|delta_z_[GL]|stretch_[GL]|psf_alpha|psf_beta|psf_eta)_(\d+)",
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
    residual = float(status["residual"])
    if not (residual < 1e-9):
        raise ValueError(
            f"n(z) shift/mode model did not converge or exceeded negative limit "
            f"(residual={residual})"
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
    residual = float(status["residual"])
    if not (residual < 1e-9):
        raise ValueError(
            f"n(z) shift/mode model did not converge or exceeded negative limit "
            f"(residual={residual})"
        )
    interp = operators.interpolation_matrix(vec.ells, int(lmax))
    cl = np.asarray(cls_nodes, dtype=float) @ interp.T

    for name, state in prepared.items():
        STATISTICS[name].apply_predict(s, state, cl, unique_slots, out, **op_kw)

    return out
