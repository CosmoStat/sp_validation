"""CLOE's theory of a Euclid data vector as one pure-JAX, batched, differentiable function.

:class:`JaxVector` delegates all CLOE-generic cosmology, emulator P(k), HMcode-2020
baryonic-feedback response, O(N) lensing efficiency, and Limber projection to cloelib's
:mod:`cloelib.cosmology.cosmopower_jax_traced` (:class:`TracedBackground`,
:class:`TracedNonLinearPerturbations`) and cloelib's tracers and
:class:`~cloelib.summary_statistics.angular_two_point.AngularTwoPoint`.

This module keeps only what is specific to the Euclid x SPT analysis vector:
- realized-mean n(z) shift/stretch (:meth:`shift_nz`) and Akima regrid onto the Limber grid;
- per-spectrum bandpower operators, scale-cut selection, data vector and inverse covariance
  from :class:`~euclid_spt_like.vector.EuclidVector`;
- the ``A_cmb_lensing_cross`` amplitude and batched/chunked evaluation helpers.

Importing this module enables JAX's 64-bit mode (``jax_enable_x64``) process-wide. Points
whose n(z) shift cannot reach the target mean, or whose stretch is not positive, get
``log L = -1e300``.
"""

import numpy as np

import jax
import jax.numpy as jnp
from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmopower_jax_traced import (
    MEAD2020_LOG_T_AGN,
    TracedBackground,
    TracedNonLinearPerturbations,
    density_tables,
)
from cloelib.observables.cmb import CMBLensingTracer
from cloelib.observables.photo import PositionsTracer, ShearTracer
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

jax.config.update("jax_enable_x64", True)

#: Default cosmology of the mead2020 correction table: the production chains' reference cosmology.
CORRECTION_REFERENCE = {
    "Omega_c": 0.26066675992680977,
    "Omega_b": 0.04897468161869667,
    "h": 0.6766,
    "n_s": 0.9665,
    "A_s": 2.1049988209300684e-09,
}


def scipy_simpson_weights(x):
    """The weight vector scipy.integrate.simpson applies on the nodes ``x`` (it is linear in y)."""
    from scipy.integrate import simpson
    eye = np.eye(len(x))
    return np.array([simpson(row, x=x) for row in eye])


def akima_slopes(x, y):
    """The node slopes of scipy's ``Akima1DInterpolator`` (``method="akima"``) through
    ``(x, y)``, ``y`` (..., n): its end extension, and its fill value where both weights
    vanish (below 1e-9 of their largest along the last axis)."""
    m = jnp.diff(y, axis=-1) / jnp.diff(x)
    left1 = 2.0 * m[..., :1] - m[..., 1:2]
    left0 = 2.0 * left1 - m[..., :1]
    right1 = 2.0 * m[..., -1:] - m[..., -2:-1]
    right2 = 2.0 * right1 - m[..., -1:]
    m = jnp.concatenate([left0, left1, m, right1, right2], axis=-1)
    dm = jnp.abs(jnp.diff(m, axis=-1))
    f1, f2 = dm[..., 2:], dm[..., :-2]
    f12 = f1 + f2
    defined = f12 > 1e-9 * jnp.max(f12, axis=-1, keepdims=True)
    safe = jnp.where(defined, f12, 1.0)
    return jnp.where(
        defined,
        (f1 * m[..., 1:-2] + f2 * m[..., 2:-1]) / safe,
        0.5 * (m[..., 3:] + m[..., :-3]),
    )


def uniform_interp(x, xp, fp):
    """``jnp.interp(x, xp, fp, left=0, right=0)`` on a uniform grid ``xp`` (numpy), with the
    interval found arithmetically instead of by binary search."""
    step = (xp[-1] - xp[0]) / (len(xp) - 1)
    i = jnp.clip(jnp.floor((x - xp[0]) / step).astype(int) + 1, 1, len(xp) - 1)
    xp = jnp.asarray(xp)
    lo, hi = xp[i - 1], xp[i]
    f = fp[i - 1] + ((x - lo) / (hi - lo)) * (fp[i] - fp[i - 1])
    return jnp.where((x < xp[0]) | (x > xp[-1]), 0.0, f)


class JaxVector:
    """Theory bands, log-likelihood and derived parameters of a Euclid data vector under CLOE,
    as pure JAX functions backed by cloelib's traced CosmoPower-JAX classes."""

    COSMOLOGY = ("logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN")
    DERIVED = ("sigma8", "S8", "Omega_m")
    SHIFT_TOLERANCE = 1e-15

    def __init__(
        self,
        vector,
        names,
        *,
        fixed,
        newton_steps=16,
        correction_reference=CORRECTION_REFERENCE,
        shift_bracket=None,
        limber_precision="double",
    ):
        self.names = list(names)
        self.fixed = dict(fixed)
        grid = vector.grid
        self.nonlinear_model = grid.nonlinear_model
        self.feedback = self.nonlinear_model == "mead2020_feedback"
        self.limber_precision = limber_precision
        self.include_mag_bias = bool(vector.include_mag_bias)
        self.gc_bins, self.wl_bins = list(vector.gc_bins), list(vector.wl_bins)
        self._check_parameters()
        self.keys = list(vector.keys)
        self.ells = np.asarray(vector.ells, dtype=float)
        self.ia_z_pivot = float(vector.ia_z_pivot)
        self.c1_rho_crit = float(grid.c1_rho_crit)
        self.clight_hmpc = SPEED_OF_LIGHT / 1000.0 / 100.0
        self.newton_steps = int(newton_steps)
        self.shift_bracket = shift_bracket
        self.m_nu = float(self.fixed["m_nu"])
        self.emulator_log_t_agn = MEAD2020_LOG_T_AGN

        # ---- tracers, spectra, projection slot map ----------------------- #
        pairs = [tuple(p) for p in vector.pairs]
        self.tracers = (
            ["K"] * any("K" in p for p in pairs)
            + [f"G{i}" for i in self.gc_bins]
            + [f"L{i}" for i in self.wl_bins]
        )
        self._operators = np.asarray(vector.operators, float)
        if self._operators.shape[2] != len(self.ells):
            raise ValueError("operators do not act on the multipole nodes")
        self.nbands = self._operators.shape[1]
        self._one_kappa = np.array([a.count("K") + b.count("K") == 1 for a, b in pairs])

        nz_names = self._nz_names
        self._g_idx = [i for i, t in enumerate(nz_names) if t[0] == "G"]
        self._l_idx = [i for i, t in enumerate(nz_names) if t[0] == "L"]
        column = {t: i for i, t in enumerate(nz_names[j] for j in self._g_idx)}
        column.update({t: i for i, t in enumerate(nz_names[j] for j in self._l_idx)})
        self._slots = []
        for a, b in pairs:
            if a[0] + b[0] in ("GK", "LK", "LG"):
                a, b = b, a
            self._slots.append((a[0] + b[0], 0 if a == "K" else column[a], column[b]))
        kappa = self.ells * (self.ells + 1.0) / (self.ells + 0.5) ** 2
        self._prefactor = np.stack([kappa ** (a.count("K") + b.count("K")) for a, b in pairs])

        # ---- likelihood: retained bands, data, icov ---------------------- #
        self.selection = np.asarray(vector.indices)
        self.data = np.asarray(vector.data, float)
        self.icov = np.asarray(vector.icov, float)

        # ---- n(z): delivered grid and regrid onto the Limber grid -------- #
        grids = [np.asarray(vector.nz[t][0], float) for t in nz_names]
        z_n = grids[0]
        if not all(np.array_equal(g, z_n) for g in grids):
            raise ValueError("every n(z) must share one redshift grid")
        step = np.diff(z_n)
        if not np.allclose(step, step[0], rtol=0, atol=1e-9 * step[0]):
            raise ValueError("the n(z) grid must be uniform")
        self.z_n = z_n
        self.nz = np.stack([np.asarray(vector.nz[t][1], float) for t in nz_names])
        self._simpson_n = scipy_simpson_weights(z_n)
        self.nz_mean = (self.nz @ (self._simpson_n * z_n)) / (self.nz @ self._simpson_n)
        self._source_z = np.r_[z_n[0] - (z_n[1] - z_n[0]), z_n, z_n[-1] + (z_n[-1] - z_n[-2])]

        z = self.z = np.asarray(grid.z, float)
        self.dz = float(z[1] - z[0])
        self._regrid_inside = (z >= z_n[0]) & (z <= z_n[-1])
        self._regrid_i = np.clip(np.searchsorted(z_n, z, side="right") - 1, 0, len(z_n) - 2)
        self._regrid_s = z - z_n[self._regrid_i]

        self.z_tab = np.asarray(grid.z_pk, float)
        self.ks = np.asarray(grid.ks, float)

        omega_r, nu_table = density_tables(self.m_nu, int(self.m_nu > 0))
        self._r_today = float(omega_r)
        self._nu_today = float(nu_table[-1])

        self.correction_reference = None
        if not self.feedback:
            if "HMCode_logT_AGN" in self.names or "HMCode_logT_AGN" in self.fixed:
                raise ValueError("HMCode_logT_AGN is not a parameter of mead2020")
            self.correction_reference = {
                k: float(correction_reference[k])
                for k in ("Omega_c", "Omega_b", "h", "n_s", "A_s")
            }

        self._index = {n: i for i, n in enumerate(self.names)}
        self._jit_bands = jax.jit(self._bands_with_status)
        self._jit_chi2 = jax.jit(self._chi2_with_status)
        self._jit_derived = jax.jit(self.derived)

    # ------------------------------------------------------------------ #
    # validation & parameter access
    # ------------------------------------------------------------------ #
    def _check_parameters(self):
        consumed = set(self.COSMOLOGY) | {"m_nu", "A_cmb_lensing_cross"}
        required = [f"bias_{i}" for i in self.gc_bins]
        if self.include_mag_bias:
            required += [f"mag_slope_{i}" for i in self.gc_bins]
        consumed |= set(required)
        consumed |= {
            f"{p}_{f}_{i}"
            for p in ("delta_z", "stretch")
            for f, bins in (("G", self.gc_bins), ("L", self.wl_bins))
            for i in bins
        }
        if self.wl_bins:
            consumed |= {"A_IA", "eta_IA"} | {f"m_{i}" for i in self.wl_bins}
        if len(set(self.names)) != len(self.names):
            raise ValueError("repeated parameter names")
        unknown = sorted((set(self.names) | set(self.fixed)) - consumed)
        if unknown:
            raise ValueError(f"JaxVector does not evaluate {unknown}")
        if "m_nu" in self.names:
            raise ValueError(
                "m_nu cannot be sampled: the neutrino tables and the emulator's m_nu are fixed at build"
            )
        both = sorted(set(self.names) & set(self.fixed))
        if both:
            raise ValueError(f"{both} are both sampled and fixed")
        missing = [
            n
            for n in ["m_nu", *self.COSMOLOGY[:-1], *required]
            if n not in self.names and n not in self.fixed
        ]
        if missing:
            raise ValueError(f"{missing} neither sampled nor fixed")

    def params(self, values):
        """The parameter array (in :attr:`names` order) of a dict."""
        return np.array([values[n] for n in self.names], dtype=float)

    def _get(self, theta, name, default):
        if name in self._index:
            return theta[self._index[name]]
        return jnp.asarray(self.fixed.get(name, default), dtype=float)

    def cosmology(self, theta):
        h = self._get(theta, "h", np.nan)
        return dict(
            logA=self._get(theta, "logA", np.nan),
            omch2=self._get(theta, "omch2", np.nan),
            ombh2=self._get(theta, "ombh2", np.nan),
            h=h,
            n_s=self._get(theta, "n_s", np.nan),
            logT=self._get(theta, "HMCode_logT_AGN", self.emulator_log_t_agn),
        )

    @property
    def _nz_names(self):
        return [t for t in self.tracers if t != "K"]

    # ------------------------------------------------------------------ #
    # cloelib traced cosmology & P(k)
    # ------------------------------------------------------------------ #
    def _make_background(self, cosmo):
        h = cosmo["h"]
        h2 = h ** 2
        return TracedBackground(
            H0=100.0 * h,
            Omega_b0=cosmo["ombh2"] / h2,
            Omega_cdm0=cosmo["omch2"] / h2,
            Omega_k0=0.0,
            As=1e-10 * jnp.exp(cosmo["logA"]),
            ns=cosmo["n_s"],
            mnu=self.m_nu,
            w0=-1.0,
            wa=0.0,
            gamma_MG=0.545,
            N_mnu=int(self.m_nu > 0),
        )

    def _make_perturbations(self, bg, cosmo):
        return TracedNonLinearPerturbations(
            bg,
            None,
            self.z_tab,
            log10TAGN=cosmo["logT"] if self.feedback else None,
            nonlinear_model=self.nonlinear_model,
            correction_reference=self.correction_reference,
            limber_precision=self.limber_precision,
        )

    def background(self, cosmo):
        """E(z) and chi(z) [Mpc] on the Limber grid, chi*, Omega_m and h."""
        bg = self._make_background(cosmo)
        return dict(
            e=bg.dimensionless_hubble(1.0 / (1.0 + self.z)),
            chi=bg.comoving_distance(self.z),
            chi_star=bg.comoving_distance(bg.z_star),
            omega_m=bg.Omega_m0,
            h=bg.h,
        )

    def lnp_table(self, cosmo):
        """ln P on (:attr:`z_tab`, ``ks``)."""
        bg = self._make_background(cosmo)
        return self._make_perturbations(bg, cosmo).lnp

    # ------------------------------------------------------------------ #
    # realized-mean n(z) shift + Akima regrid
    # ------------------------------------------------------------------ #
    def _shifted_copy(self, nz, mean, shift, stretch):
        z = self.z_n
        stretch = jnp.where(stretch > 0, stretch, 1.0)
        sample = mean + (z - mean - shift) / stretch
        source = jnp.concatenate([jnp.zeros(1), nz, jnp.zeros(1)])
        copy = uniform_interp(sample, self._source_z, source) / stretch
        norm = jnp.dot(copy, self._simpson_n)
        copy = copy / jnp.where(norm > 0, norm, 1.0)
        return copy, jnp.dot(copy, self._simpson_n * z), norm

    def shift_nz(self, nz, mean, delta_z, stretch):
        """Realized-mean shift + stretch of one normalized n(z); returns (n, residual)."""
        span = (
            float(self.z_n[-1] - self.z_n[0]) + 1.0
            if self.shift_bracket is None
            else float(self.shift_bracket)
        )

        def excess(d, dz_val, st_val):
            _, realized, norm = self._shifted_copy(nz, mean, d, st_val)
            return jnp.where(norm > 0, realized - (mean + dz_val), jnp.sign(d))

        fixed = jax.lax.stop_gradient((delta_z, stretch))
        d = jax.lax.stop_gradient(self._solve_shift(lambda x: excess(x, *fixed), fixed[0], span))
        r, slope = jax.jvp(lambda x: excess(x, delta_z, stretch), (d,), (jnp.ones_like(d),))
        newton = -r / jax.lax.stop_gradient(jnp.where(slope > 0, slope, 1.0))
        d = d + (newton - jax.lax.stop_gradient(newton))
        copy, realized, norm = self._shifted_copy(nz, mean, d, stretch)
        residual = jnp.abs(realized - (mean + delta_z))
        return copy, jnp.where((norm > 0) & (stretch > 0), residual, jnp.inf)

    def _solve_shift(self, excess, delta_z, span):
        def step(state):
            k, d, lo, hi, _ = state
            r, slope = jax.jvp(excess, (d,), (jnp.ones_like(d),))
            lo = jnp.where(r < 0, d, lo)
            hi = jnp.where(r > 0, d, hi)
            newton = d - r / jnp.where(slope > 0, slope, 1.0)
            inside = (slope > 0) & (newton > lo) & (newton < hi)
            done = jnp.abs(r) <= self.SHIFT_TOLERANCE
            d = jnp.where(done, d, jnp.where(inside, newton, 0.5 * (lo + hi)))
            return k + 1, d, lo, hi, done

        def going(state):
            k, _, _, _, done = state
            return (k < self.newton_steps) & ~done

        init = (0, delta_z * jnp.ones(()), delta_z - span, delta_z + span, jnp.array(False))
        return jax.lax.while_loop(going, step, init)[1]

    def nz_on_grid(self, theta):
        delta = jnp.stack(
            [self._get(theta, f"delta_z_{t[0]}_{t[1:]}", 0.0) for t in self._nz_names]
        )
        stretch = jnp.stack(
            [self._get(theta, f"stretch_{t[0]}_{t[1:]}", 1.0) for t in self._nz_names]
        )
        nz, residual = jax.vmap(self.shift_nz)(
            jnp.asarray(self.nz), jnp.asarray(self.nz_mean), delta, stretch
        )
        x = self.z_n
        slopes = akima_slopes(x, nz)
        i, s = self._regrid_i, self._regrid_s
        h = x[i + 1] - x[i]
        m = (nz[:, i + 1] - nz[:, i]) / h
        t0, t1 = slopes[:, i], slopes[:, i + 1]
        value = (
            nz[:, i]
            + t0 * s
            + (3.0 * m - 2.0 * t0 - t1) / h * s ** 2
            + (t0 + t1 - 2.0 * m) / h ** 2 * s ** 3
        )
        return jnp.where(self._regrid_inside, value, 0.0), jnp.max(residual)

    # ------------------------------------------------------------------ #
    # Limber projection via cloelib, bands, likelihood, derived
    # ------------------------------------------------------------------ #
    def _project(self, theta, pert, nz):
        z = self.z
        names = self._nz_names
        pos = {
            f"b1_photo_bin{i}": self._get(theta, f"bias_{names[j][1:]}", np.nan)
            for i, j in enumerate(self._g_idx)
        }
        for i in range(len(self._g_idx)):
            pos.update(
                {f"dz_pos_{i + 1}": 0.0, f"width_pos_{i + 1}": 1.0, f"magnification_bias_{i + 1}": 0.0}
            )
        she = {
            "AIA": self._get(theta, "A_IA", 0.0),
            "CIA": self.c1_rho_crit,
            "EtaIA": self._get(theta, "eta_IA", 0.0),
            "z0IA": self.ia_z_pivot,
        }
        for i, j in enumerate(self._l_idx):
            she.update(
                {
                    f"multiplicative_bias_{i + 1}": self._get(theta, f"m_{names[j][1:]}", 0.0),
                    f"dz_shear_{i + 1}": 0.0,
                    f"width_shear_{i + 1}": 1.0,
                }
            )
        tracers = {"K": CMBLensingTracer(pert, z)}
        if self._g_idx:
            galaxies = nz[jnp.asarray(self._g_idx)]
            tracers["G"] = PositionsTracer(pert, galaxies, z, "per_bin", pos)
            if self.include_mag_bias:
                mag = dict(pos)
                for i, j in enumerate(self._g_idx):
                    mag[f"b1_photo_bin{i}"] = 0.0
                    mag[f"magnification_bias_{i + 1}"] = (
                        5.0 * self._get(theta, f"mag_slope_{names[j][1:]}", np.nan) - 2.0
                    )
                tracers["M"] = PositionsTracer(pert, galaxies, z, "per_bin", mag)
        if self._l_idx:
            tracers["L"] = ShearTracer(pert, nz[jnp.asarray(self._l_idx)], z, she, ia_model="NLA")

        ells = jnp.asarray(self.ells)
        tensors = {}

        def tensor(family):
            if family not in tensors:
                tensors[family] = AngularTwoPoint(
                    tracers[family[0]], tracers[family[1]]
                ).get_Cl_tensor(ells, 0, pert.k)
            return tensors[family]

        cls = jnp.stack([tensor(f)[:, i, j] for f, i, j in self._slots]) * self._prefactor
        if self.include_mag_bias:
            kappa = ells * (ells + 1.0) / (ells + 0.5) ** 2
            extra = []
            for p, (family, i, j) in enumerate(self._slots):
                a, b = family
                val = jnp.zeros_like(ells)
                if a == "G":
                    val = val + tensor("M" + b)[:, i, j] * kappa
                if b == "G":
                    val = val + tensor(a + "M")[:, i, j] * kappa
                if a == "G" and b == "G":
                    val = val + tensor("MM")[:, i, j] * kappa ** 2
                extra.append(val * self._prefactor[p])
            cls = cls + jnp.stack(extra)
        return cls

    def spectra(self, theta, lnp=None):
        """C_ell (n_spectra, n_ell) with every amplitude applied, and the status."""
        cosmo = self.cosmology(theta)
        bg = self._make_background(cosmo)
        pert = self._make_perturbations(bg, cosmo)
        if lnp is not None:
            pert.lnp = lnp
        nz, residual = self.nz_on_grid(theta)
        cls = self._project(theta, pert, nz)
        amplitude = self._get(theta, "A_cmb_lensing_cross", 1.0)
        cls = cls * jnp.where(self._one_kappa, amplitude, 1.0)[:, None]
        return cls, dict(residual=residual, in_box=pert.in_box())

    def _bands_with_status(self, theta):
        cls, status = self.spectra(theta)
        bands = jnp.einsum("pbl,pl->pb", self._operators, cls).reshape(-1)
        return bands, status

    def bands(self, theta):
        return self._jit_bands(jnp.asarray(theta, dtype=float))[0]

    def _chi2_with_status(self, theta):
        bands, status = self._bands_with_status(theta)
        delta = bands[self.selection] - self.data
        chi2 = delta @ (self.icov @ delta)
        valid = (status["residual"] < 1e-9) & jnp.isfinite(chi2)
        return chi2, valid, status["in_box"]

    def chi2(self, theta):
        return self._jit_chi2(jnp.asarray(theta, dtype=float))[0]

    def loglike(self, theta):
        chi2, valid, _ = self._chi2_with_status(theta)
        return jnp.where(valid, -0.5 * chi2, -1e300)

    def derived(self, theta):
        cosmo = self.cosmology(theta)
        bg = self._make_background(cosmo)
        pert = self._make_perturbations(bg, cosmo)
        sigma8 = pert.sigma8_0()
        omega_m = bg.Omega_m0
        return jnp.stack([sigma8, sigma8 * jnp.sqrt(omega_m / 0.3), omega_m])

    @staticmethod
    def _batched(single, chunk):
        vectorized = jax.vmap(single)
        if chunk is None:
            return jax.jit(vectorized)

        @jax.jit
        def chunked(thetas):
            n = thetas.shape[0]
            pad = (-n) % chunk
            padded = jnp.concatenate([thetas, jnp.repeat(thetas[-1:], pad, axis=0)])
            out = jax.lax.map(vectorized, padded.reshape(-1, chunk, thetas.shape[1]))
            return jax.tree_util.tree_map(lambda o: o.reshape((-1,) + o.shape[2:])[:n], out)

        return chunked

    def batched_loglike(self, *, chunk=None):
        def single(theta):
            chi2, valid, in_box = self._chi2_with_status(theta)
            return jnp.where(valid, -0.5 * chi2, -1e300), in_box

        return self._batched(single, chunk)

    def batched_derived(self, *, chunk=None):
        return self._batched(self.derived, chunk)
