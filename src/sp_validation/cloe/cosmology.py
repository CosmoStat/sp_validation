"""Cosmology of the CLOE JAX theory: parameter bases, background, and P(k).

:class:`Basis` names which cosmological parameters are given (``omch2`` or
``Omega_m``, ``ombh2`` or ``Omega_b``, ``logA``, ``A_s_1e9`` or ``S8``, and
``w0``/``wa`` when dark energy is free) and :meth:`Basis.resolve` turns them into
the emulators' inputs. Flat priors on ``Omega_m``, ``Omega_b`` and ``A_s_1e9`` are
therefore flat in those parameters.

:class:`Background` extends cloelib's :class:`TracedBackground` to one, two or
three degenerate massive neutrinos whose summed mass is traced, and to
``w0``/``wa`` dark energy. :class:`Perturbations` extends its P(k) table to the
matching CosmoPower-JAX networks and adds the linear spectrum at z = 0 and the
growth of structure.
"""

from __future__ import annotations

import copy
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from cloelib.cosmology import cosmopower_jax_cosmology as cp
from cloelib.cosmology import cosmopower_jax_traced as traced

from . import networks

# cloelib reads the pinned emulator networks (networks.py), wherever it is installed.
networks.use_pinned()

#: Dark-energy model -> cloelib's emulator family.
FAMILIES = {
    "lcdm": cp.CosmoPowerJAXLCDMPerturbations,
    "wcdm": cp.CosmoPowerJAXwCDMPerturbations,
    "w0wa": cp.CosmoPowerJAXw0waCDMPerturbations,
}
#: Reference ln 10^10 A_s at which the S8 basis evaluates the sigma8 network.
REFERENCE_LOGA = 3.044
#: Summed neutrino mass [eV] of the density table, and its lowest a * m_nu [eV].
NU_TABLE_MASS = 1.0
NU_TABLE_MIN = 1e-6
N_NU_TABLE = 4097
#: Wavenumber [1/Mpc] at which the linear growth factor is read.
K_GROWTH = 0.05


# --------------------------------------------------------------------------- #
# parameter bases
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Basis:
    """Names under which the cosmological parameters are given."""

    amplitude: str = "logA"
    matter: str = "omch2"
    baryon: str = "ombh2"
    dark_energy: str = "lcdm"

    CHOICES: ClassVar = {
        "amplitude": ("logA", "S8", "A_s_1e9"),
        "matter": ("omch2", "Omega_m"),
        "baryon": ("ombh2", "Omega_b"),
    }

    @classmethod
    def from_names(cls, names) -> Basis:
        """The basis the parameter ``names`` span; missing ones keep the default."""
        names = set(names)
        kw = {}
        for slot, options in cls.CHOICES.items():
            given = [o for o in options if o in names]
            if len(given) > 1:
                raise ValueError(f"give one of {given}, not both")
            if given:
                kw[slot] = given[0]
        if "wa" in names:
            kw["dark_energy"] = "w0wa"
        elif "w0" in names:
            kw["dark_energy"] = "wcdm"
        return cls(**kw)

    @property
    def names(self) -> tuple[str, ...]:
        """Every parameter this basis needs."""
        w = {"lcdm": (), "wcdm": ("w0",), "w0wa": ("w0", "wa")}[self.dark_energy]
        return (self.amplitude, self.matter, self.baryon, "h", "n_s", "m_nu", *w)

    @classmethod
    def all_names(cls) -> frozenset[str]:
        out = {"h", "n_s", "m_nu", "w0", "wa"}
        for options in cls.CHOICES.values():
            out |= set(options)
        return frozenset(out)

    def resolve(self, get_param, *, log_t, n_nu: int, nonlinear_model: str) -> dict:
        """The emulators' inputs from ``get_param(name, default)``."""
        h, n_s, m_nu = (get_param(n, np.nan) for n in ("h", "n_s", "m_nu"))
        h2 = h**2
        ombh2 = get_param(self.baryon, np.nan) * (h2 if self.baryon == "Omega_b" else 1)
        if self.matter == "Omega_m":
            omch2 = (
                get_param("Omega_m", np.nan) * h2 - ombh2 - nu_density_today(m_nu, n_nu)
            )
        else:
            omch2 = get_param("omch2", np.nan)
        cosmo = dict(
            omch2=omch2,
            ombh2=ombh2,
            h=h,
            n_s=n_s,
            m_nu=m_nu,
            logT=log_t,
            w0=get_param("w0", -1.0),
            wa=get_param("wa", 0.0),
            dark_energy=self.dark_energy,
            n_nu=n_nu,
        )
        amplitude = get_param(self.amplitude, np.nan)
        if self.amplitude == "S8":
            cosmo["logA"] = log_a_from_s8(cosmo, amplitude, nonlinear_model)
        elif self.amplitude == "A_s_1e9":
            cosmo["logA"] = jnp.log(10.0 * amplitude)
        else:
            cosmo["logA"] = amplitude
        return cosmo


# --------------------------------------------------------------------------- #
# background
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=None)
def neutrino_table(n_nu: int):
    """``(omega_r today, a^4 omega_nu)`` of ``n_nu`` degenerate massive neutrinos.

    The second is tabulated on ln(a m_nu), on which alone it depends, from CAMB.
    """
    from cloelib.cosmology.camb_cosmology import CAMBBackground

    background = CAMBBackground(
        H0=70.0,
        Omega_b0=0.05,
        Omega_cdm0=0.25,
        Omega_k0=0.0,
        As=2e-9,
        ns=0.96,
        mnu=NU_TABLE_MASS if n_nu else 0.0,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.545,
        N_mnu=n_nu,
    )
    a = np.geomspace(NU_TABLE_MIN, NU_TABLE_MASS, N_NU_TABLE) / NU_TABLE_MASS
    d = background.results.get_background_densities(
        a, vars=["photon", "neutrino", "nu"]
    )
    scale = 3.0 * (100.0 / traced.C_KMS) ** 2
    radiation = np.asarray(d["photon"] + d["neutrino"]) / scale
    return float(radiation[-1]), np.asarray(d["nu"]) / scale


def _nu_a4(a, m_nu, n_nu: int):
    """a^4 omega_nu(a) for summed mass ``m_nu`` [eV]; both may be traced."""
    if n_nu == 0:
        return jnp.zeros_like(jnp.asarray(a, float))
    table = jnp.asarray(neutrino_table(n_nu)[1])
    lo = np.log(NU_TABLE_MIN)
    step = (np.log(NU_TABLE_MASS) - lo) / (N_NU_TABLE - 1)
    x = jnp.log(jnp.asarray(a, float) * m_nu)
    return traced.lagrange4(
        table, jnp.atleast_1d(jnp.maximum(x, lo) - lo) / step
    ).reshape(jnp.shape(x))


def nu_density_today(m_nu, n_nu: int = 1):
    """Present-day physical density omega_nu of ``n_nu`` degenerate neutrinos."""
    return _nu_a4(1.0, m_nu, n_nu)


class Background(traced.TracedBackground):
    """Flat background with ``N_mnu`` degenerate massive neutrinos and w0-wa dark
    energy; every parameter but ``N_mnu`` may be traced."""

    def __init__(
        self,
        H0,
        Omega_b0,
        Omega_cdm0,
        Omega_k0,
        As,
        ns,
        mnu,
        w0,
        wa,
        gamma_MG,
        N_mnu,
        **_,
    ):
        self.H0, self.h = H0, H0 / 100.0
        self.Omega_b0, self.Omega_cdm0, self.Omega_k0 = Omega_b0, Omega_cdm0, 0.0
        self.As, self.ns, self.alpha_s = As, ns, 0.0
        self.mnu, self.N_mnu = mnu, int(N_mnu)
        self.w0, self.wa, self.gamma_MG = w0, wa, gamma_MG
        self._omega_r = neutrino_table(self.N_mnu)[0]
        h2 = self.h**2
        self._omega_cb = (Omega_b0 + Omega_cdm0) * h2
        self._omega_nu0 = nu_density_today(mnu, self.N_mnu)
        self.Omega_nu0 = self._omega_nu0 / h2
        self._omega_l = h2 - self._omega_cb - self._omega_r - self._omega_nu0
        self.Omega_m0 = (self._omega_cb + self._omega_nu0) / h2
        self.z_star = traced.Z_STAR
        self._memo = {}

    @classmethod
    def from_cosmo(cls, cosmo: dict) -> Background:
        """From the output of :meth:`Basis.resolve`."""
        h2 = cosmo["h"] ** 2
        return cls(
            H0=100.0 * cosmo["h"],
            Omega_b0=cosmo["ombh2"] / h2,
            Omega_cdm0=cosmo["omch2"] / h2,
            Omega_k0=0.0,
            As=1e-10 * jnp.exp(cosmo["logA"]),
            ns=cosmo["n_s"],
            mnu=cosmo["m_nu"],
            w0=cosmo["w0"],
            wa=cosmo["wa"],
            gamma_MG=0.545,
            N_mnu=cosmo["n_nu"],
        )

    def _omega_nu(self, a):
        return _nu_a4(a, self.mnu, self.N_mnu) / a**4

    def dimensionless_hubble(self, a):
        dark = (
            self._omega_l
            * a ** (-3.0 * (1.0 + self.w0 + self.wa))
            * jnp.exp(-3.0 * self.wa * (1.0 - a))
        )
        return (
            jnp.sqrt(
                self._omega_cb / a**3 + self._omega_r / a**4 + self._omega_nu(a) + dark
            )
            / self.h
        )


# --------------------------------------------------------------------------- #
# P(k)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def nbody_table():
    """``(ln k [h/Mpc], z, mean, half difference)`` of ln[P_N-body / P_HMCode2020] in
    the Mira-Titan and Euclid Emulator 2 emulators: dark matter only, at Omega_m =
    0.279, sigma8 = 0.82, h = 0.7 and massless neutrinos, zero below k = 0.02 and held
    at the ends of the table elsewhere."""
    with np.load(Path(__file__).with_name("nbody_power.npz")) as f:
        k, z, a, b = (
            f[n].astype(float) for n in ("k_h", "z", "mira_titan", "euclid_emulator_2")
        )
    return np.log(k), z, 0.5 * (a + b), 0.5 * (a - b)


def _nonlinear(background, dark_energy, redshifts, log_t):
    return FAMILIES[dark_energy].NonLinear(
        traced._single(background),
        None,
        np.asarray(redshifts, np.float32),
        jnp.asarray(log_t, jnp.float32),
    )


def _linear(background, dark_energy, redshifts):
    return FAMILIES[dark_energy].Linear(
        traced._single(background), np.asarray(redshifts, np.float32)
    )


def _sigma8_today(background, dark_energy, log_t, nonlinear_model):
    if nonlinear_model == "mead2020":
        return traced.sigma8(background, None, nonlinear_model)
    return _nonlinear(background, dark_energy, [0.0, 1.0], log_t).sigma8_0()


@functools.lru_cache(maxsize=None)
def _limber_z_spline(z_table_bytes: bytes, z_limber_bytes: bytes):
    """Factored SciPy not-a-knot cubic spline from ``z_table`` onto ``z_limber``.

    Returns ``None`` when the grids coincide, else ``(D, idx, h00, h01, h10_dz, h11_dz)``
    where ``yp = D @ y`` gives the knot derivatives and the four Hermite weights
    reconstruct ``CubicSpline(z_table, y)(z_limber)`` to machine precision with >10x
    fewer FLOPs than a dense ``(len(z_limber), len(z_table))`` matrix product.
    """
    from scipy.interpolate import CubicSpline

    zt = np.frombuffer(z_table_bytes, dtype=float)
    zl = np.frombuffer(z_limber_bytes, dtype=float)
    if zt.shape == zl.shape and np.array_equal(zt, zl):
        return None
    cs = CubicSpline(zt, np.eye(len(zt)), axis=0)
    d_mat = np.asarray(cs(zt, 1), dtype=float)
    idx = np.clip(np.searchsorted(zt, zl, side="right") - 1, 0, len(zt) - 2)
    dz = zt[idx + 1] - zt[idx]
    u = (zl - zt[idx]) / dz
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10_dz = (u3 - 2.0 * u2 + u) * dz
    h01 = -2.0 * u3 + 3.0 * u2
    h11_dz = (u3 - u2) * dz
    return d_mat, idx, h00, h01, h10_dz, h11_dz


def log_a_from_s8(cosmo: dict, s8, nonlinear_model: str):
    """ln 10^10 A_s giving ``s8`` at ``cosmo``, from the sigma8 network."""
    bg = Background.from_cosmo({**cosmo, "logA": jnp.asarray(REFERENCE_LOGA)})
    sigma = _sigma8_today(bg, cosmo["dark_energy"], cosmo["logT"], nonlinear_model)
    return REFERENCE_LOGA + 2.0 * jnp.log(s8 / jnp.sqrt(bg.Omega_m0 / 0.3) / sigma)


class Perturbations(traced.TracedNonLinearPerturbations):
    """cloelib's nonlinear P(k, z) table on the networks of ``dark_energy`` and the
    background's neutrinos, with the linear P(k) at z = 0 and the linear growth."""

    def __init__(
        self,
        background: Background,
        redshifts,
        log_t,
        *,
        dark_energy: str = "lcdm",
        nonlinear_model: str = "mead2020_feedback",
        correction_reference=None,
        limber_precision: str = "double",
    ):
        self.dark_energy = dark_energy
        if nonlinear_model == "mead2020":
            super().__init__(
                background,
                None,
                redshifts,
                nonlinear_model=nonlinear_model,
                correction_reference=correction_reference,
                limber_precision=limber_precision,
            )
        else:
            self.background, self.linearperturbations = background, None
            self.limber_dtype = {"double": None, "mixed": jnp.float32}[limber_precision]
            table = traced._table(
                np.asarray(redshifts, float).tobytes(),
                Background,
                None,
                nonlinear_model,
                None,
            )
            self.z, self.k = table.z, table.k
            self.log_t, self.nonlinear_model = log_t, nonlinear_model
            self._emulator = _nonlinear(background, dark_energy, self.z, log_t)
            self.lnp = table.lnp_table(background, self._emulator)
            self._table = table
        self._linear_emulator = _linear(background, dark_energy, self.z)
        self._lnp_cb = None
        self._memo_growth = {}
        self._memo_linear_today = {}

    def with_nbody_power(self, spread):
        """These perturbations with the dark matter power of N-body simulations in
        place of HMCode2020's: the mean of two emulators at ``spread`` 0, Mira-Titan
        at 1 and Euclid Emulator 2 at -1 (:func:`nbody_table`). The feedback stays
        HMCode2020's."""
        ln_k, z, mean, half = nbody_table()
        rows = traced._linear_weights(z, self.z)
        on_z = [(1.0 - rows[1])[:, None] * t[rows[0]] for t in (mean, half)]
        on_z = [
            a + rows[1][:, None] * t[rows[0] + 1] for a, t in zip(on_z, (mean, half))
        ]
        x = jnp.log(self.k / self.background.h)
        ratio = [
            jax.vmap(lambda row: jnp.interp(x, ln_k, row))(jnp.asarray(t)) for t in on_z
        ]
        out = copy.copy(self)
        out.ln_ratio = ratio[0] + spread * ratio[1]
        out.lnp = self.lnp + out.ln_ratio
        out._lnp_cb = None
        return out

    #: ln of the factor applied to the emulated P(k).
    ln_ratio = 0.0

    def _cold_lnp(self):
        if self.nonlinear_model == "mead2020":
            raise ValueError("the dark-matter-only engine has no cold-matter table")
        if self._lnp_cb is None:
            cold = copy.copy(self._emulator)
            cold.Pk = self._emulator.Pk_cb
            self._lnp_cb = self._table.lnp_table(self.background, cold) + self.ln_ratio
        return self._lnp_cb

    def traced_by_galaxies(self, n_galaxy: int):
        """These perturbations with the P(k) of ``n_galaxy`` (0, 1 or 2) factors of
        the cold matter and baryons that galaxies trace, the others total matter:
        P_m, sqrt(P_cb P_m) or P_cb."""
        lnp_cb = self._cold_lnp()
        out = copy.copy(self)
        out.lnp = self.lnp + 0.5 * n_galaxy * (lnp_cb - self.lnp)
        return out

    def _eval_z_spline(self, lnp, z_l):
        spec = _limber_z_spline(self.z.tobytes(), np.asarray(z_l, float).tobytes())
        if spec is None:
            return lnp
        d_mat, idx, h00, h01, h10_dz, h11_dz = spec
        dt = lnp.dtype
        yp = jnp.asarray(d_mat, dtype=dt) @ lnp
        return (
            jnp.asarray(h00, dtype=dt)[:, None] * lnp[idx]
            + jnp.asarray(h01, dtype=dt)[:, None] * lnp[idx + 1]
            + jnp.asarray(h10_dz, dtype=dt)[:, None] * yp[idx]
            + jnp.asarray(h11_dz, dtype=dt)[:, None] * yp[idx + 1]
        )

    def limber_power_spectra(self, k_lz, z_l, *, lnk_lz=None, cold: bool = False):
        """``(P_mm, P_cross, P_cb)`` on ``(k_lz, z_l)``, each shape ``(n_ell, len(z_l))``.

        Shares the factored z-spline and k-interpolation indices across total and
        cold-matter tables, and computes ``P_cross = sqrt(P_mm * P_cb)`` directly
        (exact because the z-spline and k-Lagrange interpolation are linear in ln P).
        """
        lnp_m = (
            self.lnp
            if self.limber_dtype is None
            else self.lnp.astype(self.limber_dtype)
        )
        dt = lnp_m.dtype
        lnk_u = np.log(self.k)
        dlnk = float((lnk_u[-1] - lnk_u[0]) / (len(lnk_u) - 1))
        lnk = (jnp.log(k_lz) if lnk_lz is None else lnk_lz).T
        x = (jnp.clip(lnk, lnk_u[0], lnk_u[-1]) - lnk_u[0]) / dlnk
        i = jnp.clip(jnp.floor(x).astype(jnp.int32), 1, len(lnk_u) - 3)
        t = (x - i).astype(dt)
        lnk_d = lnk.astype(dt)
        hi_scale = jnp.maximum(lnk_d - float(lnk_u[-1]), 0.0) / dlnk
        lo_scale = jnp.minimum(lnk_d - float(lnk_u[0]), 0.0) / dlnk
        tm1 = t - 1.0
        tm2 = t - 2.0
        tp1 = t + 1.0
        w_m1 = -t * tm1 * tm2 / 6.0
        w_0 = tp1 * tm1 * tm2 / 2.0
        w_1 = -tp1 * t * tm2 / 2.0
        w_2 = tp1 * t * tm1 / 6.0

        def _interp_lnp(table_zk):
            tz = self._eval_z_spline(table_zk, z_l)
            val = (
                w_m1 * jnp.take_along_axis(tz, i - 1, axis=-1)
                + w_0 * jnp.take_along_axis(tz, i, axis=-1)
                + w_1 * jnp.take_along_axis(tz, i + 1, axis=-1)
                + w_2 * jnp.take_along_axis(tz, i + 2, axis=-1)
            )
            hi = (tz[:, -1] - tz[:, -2])[:, None] * hi_scale
            lo = (tz[:, 1] - tz[:, 0])[:, None] * lo_scale
            return (val + hi + lo).T

        ln_mm = _interp_lnp(lnp_m)
        p_mm = jnp.exp(ln_mm)
        if not cold:
            return p_mm, p_mm, p_mm
        lnp_cb = self._cold_lnp()
        if self.limber_dtype is not None:
            lnp_cb = lnp_cb.astype(self.limber_dtype)
        ln_cb = _interp_lnp(lnp_cb)
        return p_mm, jnp.exp(0.5 * (ln_mm + ln_cb)), jnp.exp(ln_cb)

    def limber_matter_power_spectrum(self, k_lz, z_l):
        """P(k_lz, z_l), shape ``(n_ell, len(z_l))``, via the factored z-spline."""
        return self.limber_power_spectra(k_lz, z_l, cold=False)[0]

    def _linear_spectrum(self, z, k, cold: bool):
        emu = self._linear_emulator
        spectrum = emu.matter_power_spectrum_cb if cold else emu.matter_power_spectrum
        return jnp.asarray(spectrum(z, k), float)

    def linear_today(self, k, cold: bool = False):
        """Linear P(k) [Mpc^3] at z = 0 on ``k`` [1/Mpc] of total matter, or of
        ``cold`` matter and baryons: log-log cubic between the network's modes, power
        laws beyond them."""
        k_arr = np.asarray(k, float)
        key = (bool(cold), k_arr.shape, k_arr.tobytes())
        cached = self._memo_linear_today.get(key)
        if cached is not None:
            return cached
        emu = self._linear_emulator
        nodes = np.log(np.asarray(emu.k_emu))
        lnp = jnp.log(self._linear_spectrum(0.0, emu.k_emu, cold)[0])
        lnk = np.log(k_arr)
        inside = np.clip(lnk, nodes[0], nodes[-1])
        out = jnp.asarray(traced.spline_matrix(nodes, inside)) @ lnp
        lo = (lnp[1] - lnp[0]) / (nodes[1] - nodes[0])
        hi = (lnp[-1] - lnp[-2]) / (nodes[-1] - nodes[-2])
        res = jnp.exp(
            out
            + lo * np.minimum(lnk - nodes[0], 0.0)
            + hi * np.maximum(lnk - nodes[-1], 0.0)
        )
        self._memo_linear_today[key] = res
        return res

    def _growth_nodes(self, cold: bool):
        p = self._linear_spectrum(self.z, np.array([K_GROWTH]), cold)[:, 0]
        return jnp.sqrt(p / p[0])

    def growth_factor(self, zs, ks=None, *, cold: bool = False):
        """Linear D(z), one at z = 0, read at :data:`K_GROWTH`."""
        z = np.asarray(zs, float)
        key = (bool(cold), z.shape, z.tobytes())
        cached = self._memo_growth.get(key)
        if cached is not None:
            return cached
        spline = jnp.asarray(traced.spline_matrix(self.z, z.ravel()))
        res = (spline @ self._growth_nodes(cold)).reshape(z.shape)
        self._memo_growth[key] = res
        return res

    def growth_rate(self, zs, *, cold: bool = False):
        """The growth rate on ``zs`` that multiplies matter's (or ``cold`` matter's)
        density to give the velocity of cold matter, which galaxies follow: the
        f sigma8 network's over sigma8, times delta_m / delta_cb at :data:`K_GROWTH`
        for cold matter, whose rate is then dlnD_cb/dlna."""
        emu = self._linear_emulator
        z = self.z[: len(emu.sigma8)]  # the networks stop at their trained redshift
        rate = jnp.asarray(emu.fsigma8 / emu.sigma8, float)
        if cold:
            k = np.array([K_GROWTH])
            ratio = self._linear_spectrum(z, k, False) / self._linear_spectrum(
                z, k, True
            )
            rate = rate * jnp.sqrt(ratio[:, 0])
        return jnp.asarray(traced.spline_matrix(z, np.clip(zs, z[0], z[-1]))) @ rate

    def sigma8_0(self):
        return _sigma8_today(
            self.background, self.dark_energy, self.log_t, self.nonlinear_model
        )

    def in_box(self):
        ok = super().in_box()
        w = "w" if self.dark_energy == "wcdm" else "w0"
        for name, value in ((w, self.background.w0), ("wa", self.background.wa)):
            lo, hi = cp.CP_EMULATOR_BOUNDS[name]
            ok = ok & (value >= lo) & (value <= hi)
        return ok
