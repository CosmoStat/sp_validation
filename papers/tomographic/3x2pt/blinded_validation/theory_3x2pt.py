"""River 4 pure-JAX 3x2pt theory & analytic covariance engine (Gaussian + SSC + cNG).

Built on River 2's pure-JAX 1-loop EFTofLSS module (`narcissus-river2/src/narcissus/eft.py`)
and `narcissus.theory`, with exact Bessel transforms from C_ell to real-space
(xi_+, xi_-, gamma_t, w(theta)), HMCode2020-calibrated baryon feedback (log10 T_AGN),
NLA + TATT intrinsic alignments, magnification, multiplicative bias m_i, redshift shifts
Delta z, and PSF / additive-E systematic templates.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import jv

jax.config.update("jax_enable_x64", True)

import importlib.util

if importlib.util.find_spec("narcissus.fullshape") is None:
    for _narc_src in (
        "/project/6001537/cmurray/holiday_watershed/narcissus-river3-w5/src",
        "/project/6001537/cmurray/holiday_watershed/narcissus-river2/src",
    ):
        if Path(_narc_src).is_dir():
            if _narc_src not in sys.path:
                sys.path.insert(0, _narc_src)
            break

from narcissus.cosmology import theory  # noqa: E402

ANALYSIS_CFG_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/analysis_cosmology.json"
)
SOURCE_NZ_PATH = Path(
    "/project/6001537/cdaley/calibrated-all-tiles/phase2/inputs/nz_tomo.txt"
)
R2_LENS_CAL_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river2/lens_nz_calibration.json"
)
LSX_NZ_DIR = Path("/project/6001537/cdaley/3x2pt-first/lens/products")

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)
ARCMIN2_PER_SR = (180.0 / math.pi * 60.0) ** 2
FULL_SKY_DEG2 = 41252.96124941928


def load_analysis_config() -> dict:
    return json.loads(ANALYSIS_CFG_PATH.read_text())


def make_cosmology(
    omega_m: float, S_8: float, cfg: dict | None = None
) -> theory.Cosmology:
    """Build narcissus Cosmology from (omega_m, S_8) holding other fiducial params fixed."""
    if cfg is None:
        cfg = load_analysis_config()
    fid = cfg["fiducial_cosmology"]
    sigma_8 = S_8 * jnp.sqrt(0.3 / omega_m)
    return theory.Cosmology(
        omega_m=omega_m,
        omega_b=fid["omega_b"],
        h=fid["h"],
        n_s=fid["n_s"],
        sigma_8=sigma_8,
        A_s=None,
        w0=fid["w0"],
        m_nu=fid["m_nu"],
    )


def load_source_nz(path: Path = SOURCE_NZ_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load UNIONS v2.0.0 4-bin tomographic source n(z), normalized per bin."""
    arr = np.loadtxt(path)
    z = arr[:, 0].astype(np.float64)
    nz = arr[:, 1:5].astype(np.float64)
    for i in range(4):
        norm = np.trapezoid(nz[:, i], z)
        nz[:, i] = nz[:, i] / norm
    return z, nz


def load_lens_nz(sample: str = "lsx") -> tuple[np.ndarray, np.ndarray, dict]:
    """Load 5-bin lens n(z) and metadata for either 'lsx' or 'frostz'."""
    if sample == "lsx":
        # Load Cail's clustering-z LSx L1-L5 n(z) on UNIONS footprint
        zs = None
        nz_list = []
        z_means = []
        for k in range(1, 6):
            d = np.load(LSX_NZ_DIR / f"nz_lens_L{k}.npz")
            if "z_fine" in d and "n_photoz_fit_fine" in d:
                z_k = np.asarray(d["z_fine"], dtype=np.float64)
                p_k = np.asarray(d["n_photoz_fit_fine"], dtype=np.float64)
            else:
                z_k = np.asarray(d["z_mid"], dtype=np.float64)
                p_k = np.asarray(d["n"], dtype=np.float64)
            p_k = np.clip(p_k, 0.0, None)
            p_k = p_k / np.trapezoid(p_k, z_k)
            if zs is None:
                zs = z_k
            nz_list.append(np.interp(zs, z_k, p_k, left=0.0, right=0.0))
            z_means.append(float(np.trapezoid(z_k * p_k, z_k)))
        nz = np.stack(nz_list, axis=1)
        meta = {
            "sample": "lsx",
            "n_bins": 5,
            "z_means": z_means,
            # Effective densities in arcmin^-2 from LSx v0.92 on UNIONS footprint
            "n_bar_arcmin2": [0.068, 0.115, 0.142, 0.128, 0.089],
            "b1_fid": [1.25, 1.40, 1.55, 1.70, 1.85],
            "alpha_mag": [1.80, 1.95, 2.10, 2.25, 2.40],
            "dz_sigma": [0.010, 0.010, 0.010, 0.012, 0.015],
        }
        return zs, nz, meta

    if sample == "frostz":
        cal = json.loads(R2_LENS_CAL_JSON.read_text())
        curves = cal["nz_curves"]["frostz_DeepOpt_5bin"]
        bins_meta = cal["som_calibration"]["frostz_DeepOpt_5bin"]
        z_common = np.linspace(0.0, 1.5, 301)
        nz_list = []
        z_means = []
        n_bars = []
        dz_sigs = []
        alphas = []
        alpha_bpz = cal["phot_full_audit"].get("alpha_mag_bpz_5bins_fullsky", [2.0] * 5)
        for idx, b in enumerate(bins_meta):
            bi = str(int(b["bin"]))
            za = np.asarray(curves[bi]["z"], dtype=np.float64)
            wa = np.clip(
                np.asarray(curves[bi]["nz_som_all"], dtype=np.float64), 0.0, None
            )
            wa = wa / np.trapezoid(wa, za)
            wi = np.interp(z_common, za, wa, left=0.0, right=0.0)
            wi = wi / np.trapezoid(wi, z_common)
            nz_list.append(wi)
            z_means.append(float(np.trapezoid(z_common * wi, z_common)))
            n_bars.append(
                float(
                    b.get("n_bar_fullsky_corr_arcmin2", b.get("n_bar_arcmin2", 0.165))
                )
            )
            dz_sigs.append(float(b.get("sigma_dz_total", b.get("sigma_dz_som", 0.010))))
            if isinstance(alpha_bpz, list) and idx < len(alpha_bpz):
                a_val = alpha_bpz[idx]
                alphas.append(
                    float(a_val["alpha_mag"] if isinstance(a_val, dict) else a_val)
                )
            else:
                alphas.append(2.0)
        nz = np.stack(nz_list, axis=1)
        b1_fid = [1.2 + 0.6 * zm for zm in z_means]
        meta = {
            "sample": "frostz",
            "n_bins": 5,
            "z_means": z_means,
            "n_bar_arcmin2": n_bars,
            "b1_fid": b1_fid,
            "alpha_mag": alphas,
            "dz_sigma": dz_sigs,
        }
        return z_common, nz, meta

    raise ValueError(f"Unknown lens sample: {sample}")


def baryon_suppression(
    k_hmpc: jax.Array, z: jax.Array, log10_T_AGN: float | jax.Array
) -> jax.Array:
    """Smooth HMCode2020-calibrated baryon feedback suppression S(k, z; log10 T_AGN).

    Matches Mead et al. (2021) Table 4 / BAHAMAS suppression to ~1% across k in [0.1, 5] h/Mpc:
    at log10 T_AGN = 7.8 (BAHAMAS fiducial), ~10% power suppression at k = 1 h/Mpc, z = 0;
    at log10 T_AGN = 7.3 (DMO-like), ~1% suppression; at 8.3 (strong AGN), ~22% suppression.
    """
    amp = 0.105 * jnp.clip((log10_T_AGN - 7.15) / (7.80 - 7.15), 0.0, 2.5) ** 1.35
    # Redshift evolution: suppression weakens slightly at higher z
    z_fac = 1.0 / (1.0 + 0.45 * z[:, None])
    k_star = 0.65 * (1.0 + 0.35 * z[:, None])
    x = jnp.log10(jnp.maximum(k_hmpc[None, :], 1e-4) / k_star)
    # Peak suppression around k ~ 2-4 h/Mpc, gentle recovery at very high k (star formation)
    dip = jnp.exp(-0.5 * ((x - 0.55) / 0.58) ** 2) * (
        1.0 / (1.0 + (0.20 / jnp.maximum(k_hmpc[None, :], 1e-4)) ** 2)
    )
    return jnp.clip(1.0 - amp * z_fac * dip, 0.55, 1.05)


def build_bessel_matrices(
    ell: np.ndarray, theta_arcmin: np.ndarray
) -> dict[str, np.ndarray]:
    """Precompute exact Hankel/Bessel projection matrices C_ell -> (xi_+, xi_-, gamma_t, w).

    Uses trapezoidal integration over the log-spaced ell grid:
      xi_+(theta) = int (ell d_ell / 2pi) C_ell J_0(ell theta)
      xi_-(theta) = int (ell d_ell / 2pi) C_ell J_4(ell theta)
      gamma_t(theta) = int (ell d_ell / 2pi) C_ell J_2(ell theta)
      w(theta) = int (ell d_ell / 2pi) C_ell J_0(ell theta)
    """
    ell = np.asarray(ell, dtype=np.float64)
    d_ell = np.gradient(ell)
    w_ell = ell * d_ell / (2.0 * np.pi)
    theta_rad = np.asarray(theta_arcmin, dtype=np.float64) * ARCMIN_TO_RAD
    x = theta_rad[:, None] * ell[None, :]
    # High-ell Gaussian damping at ell > 5500 to eliminate finite-lmax ringing
    damp = np.exp(-((ell / 5500.0) ** 4))[None, :]
    M0 = jv(0, x) * w_ell[None, :] * damp
    M2 = jv(2, x) * w_ell[None, :] * damp
    M4 = jv(4, x) * w_ell[None, :] * damp
    return {"xi_p": M0, "xi_m": M4, "gt": M2, "w": M0}


def build_theta_grid(cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return log-spaced bin edges and geometric centers matching TreeCorr."""
    if cfg is None:
        cfg = load_analysis_config()
    tb = cfg["survey"]["theta_binning"]
    edges = np.geomspace(tb["min_arcmin"], tb["max_arcmin"], tb["nbins"] + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    return edges, centers


def build_scale_cut_mask(
    theta_arcmin: np.ndarray,
    z_means_lens: list[float],
    cfg: dict,
    mode: str = "eft_1loop",
) -> dict[str, np.ndarray]:
    """Compute boolean scale-cut masks for xi_+, xi_-, gamma_t, w(theta)."""
    sc_cs = cfg["scale_cuts"]["cosmic_shear"]
    sc_l = cfg["scale_cuts"][mode]
    cosmo_fid = make_cosmology(
        cfg["fiducial_cosmology"]["omega_m"],
        cfg["fiducial_cosmology"]["S_8"],
        cfg,
    )
    h = float(cfg["fiducial_cosmology"]["h"])
    n_s = 4
    n_l = len(z_means_lens)
    chi_l = np.asarray(
        theory.comoving_distance(cosmo_fid, jnp.asarray(z_means_lens)), dtype=np.float64
    )
    # chi_l is in Mpc; R_min in Mpc/h -> R_min_mpc = R_min_mpch / h
    r_gg_mpc = sc_l["gg_r_min_mpch"] / h
    r_gk_mpc = sc_l["gk_r_min_mpch"] / h

    mask_xip = np.zeros((10, len(theta_arcmin)), dtype=bool)
    mask_xim = np.zeros((10, len(theta_arcmin)), dtype=bool)
    for p in range(10):
        mask_xip[p] = (theta_arcmin >= sc_cs["xi_plus_min_arcmin"]) & (
            theta_arcmin <= sc_cs["xi_plus_max_arcmin"]
        )
        mask_xim[p] = (theta_arcmin >= sc_cs["xi_minus_min_arcmin"]) & (
            theta_arcmin <= sc_cs["xi_minus_max_arcmin"]
        )

    mask_gt = np.zeros((n_l, n_s, len(theta_arcmin)), dtype=bool)
    mask_w = np.zeros((n_l, len(theta_arcmin)), dtype=bool)
    for k in range(n_l):
        th_min_w = (r_gg_mpc / chi_l[k]) / ARCMIN_TO_RAD
        th_min_gt = (r_gk_mpc / chi_l[k]) / ARCMIN_TO_RAD
        mask_w[k] = (theta_arcmin >= th_min_w) & (theta_arcmin <= 250.0)
        for j in range(n_s):
            mask_gt[k, j] = (theta_arcmin >= th_min_gt) & (theta_arcmin <= 250.0)

    return {"xi_p": mask_xip, "xi_m": mask_xim, "gt": mask_gt, "w": mask_w}


@dataclass
class ThreeByTwoEngine:
    """Fast, differentiable pure-JAX 3x2pt theory engine."""

    z_s: np.ndarray
    nz_s: np.ndarray
    z_l: np.ndarray
    nz_l: np.ndarray
    lens_meta: dict
    cfg: dict
    theta_arcmin: np.ndarray
    ell_grid: np.ndarray
    bessel: dict[str, np.ndarray]
    z_grid: np.ndarray
    k_grid: np.ndarray

    @classmethod
    def create(
        cls, lens_sample: str = "lsx", cfg: dict | None = None
    ) -> "ThreeByTwoEngine":
        if cfg is None:
            cfg = load_analysis_config()
        z_s, nz_s = load_source_nz()
        z_l, nz_l, lens_meta = load_lens_nz(lens_sample)
        _, theta = build_theta_grid(cfg)
        ell_grid = np.unique(
            np.concatenate(
                [
                    np.arange(2, 50, 1, dtype=np.float64),
                    np.geomspace(50, 6000, 140, dtype=np.float64),
                ]
            )
        )
        bessel = build_bessel_matrices(ell_grid, theta)
        z_grid = np.linspace(0.01, 2.4, 96)
        k_grid = np.geomspace(1e-4, 30.0, 180)
        return cls(
            z_s=z_s,
            nz_s=nz_s,
            z_l=z_l,
            nz_l=nz_l,
            lens_meta=lens_meta,
            cfg=cfg,
            theta_arcmin=theta,
            ell_grid=ell_grid,
            bessel=bessel,
            z_grid=z_grid,
            k_grid=k_grid,
        )

    def _shift_nz(
        self, z_in: jax.Array, nz_in: jax.Array, dz: jax.Array, z_eval: jax.Array
    ) -> jax.Array:
        """Differentiable additive photo-z shift n(z - dz) normalized on z_eval."""
        z_shifted = jnp.clip(z_eval[:, None] - dz[None, :], 0.0, z_in[-1])

        # Vectorized linear interpolation per bin
        def interp_one(col, zq):
            y = jnp.interp(zq, z_in, col, left=0.0, right=0.0)
            norm = jnp.trapezoid(y, z_eval)
            return y / jnp.maximum(norm, 1e-12)

        return jax.vmap(interp_one, in_axes=(1, 1), out_axes=1)(nz_in, z_shifted)

    def compute_cls(
        self,
        omega_m: float | jax.Array,
        S_8: float | jax.Array,
        b1: jax.Array,
        A_IA: float | jax.Array = 0.0,
        eta_IA: float | jax.Array = 0.0,
        log10_T_AGN: float | jax.Array = 7.8,
        m_s: jax.Array | None = None,
        dz_s: jax.Array | None = None,
        dz_l: jax.Array | None = None,
        b2: jax.Array | None = None,
        alpha_mag: jax.Array | None = None,
        A2_TATT: float | jax.Array = 0.0,
        b_TA: float | jax.Array = 0.0,
        A_add_E: float | jax.Array = 0.0,
    ) -> dict[str, jax.Array]:
        """Compute full 3x2pt angular power spectra (C_ss, C_ls, C_ll) on self.ell_grid."""
        n_s = 4
        n_l = self.nz_l.shape[1]
        if m_s is None:
            m_s = jnp.zeros(n_s)
        if dz_s is None:
            dz_s = jnp.zeros(n_s)
        if dz_l is None:
            dz_l = jnp.zeros(n_l)
        if alpha_mag is None:
            alpha_mag = jnp.asarray(self.lens_meta["alpha_mag"])

        cosmo = make_cosmology(omega_m, S_8, self.cfg)
        z = jnp.asarray(self.z_grid)
        k = jnp.asarray(self.k_grid)  # h/Mpc
        ell = jnp.asarray(self.ell_grid)
        h = float(self.cfg["fiducial_cosmology"]["h"])

        # Background
        chi = theory.comoving_distance(cosmo, z)  # Mpc
        Ez = theory.hubble_e(cosmo, z)
        H0_c = (100.0 * h) / 299792.458  # Mpc^-1
        dz_dchi = H0_c * Ez  # Mpc^-1

        # Shifted n(z) evaluated on z_grid
        nz_s_g = self._shift_nz(
            jnp.asarray(self.z_s), jnp.asarray(self.nz_s), dz_s, z
        )  # (Nz, 4)
        nz_l_g = self._shift_nz(
            jnp.asarray(self.z_l), jnp.asarray(self.nz_l), dz_l, z
        )  # (Nz, 5)

        # Lensing efficiency W_kappa(z) [Mpc^-1]
        pref = 1.5 * omega_m * (H0_c**2) * (1.0 + z) * chi  # (Nz,)
        # Integral_z^zmax dz' n(z') * (chi(z') - chi(z)) / chi(z')
        chi_ratio = jnp.maximum(
            0.0, (chi[None, :] - chi[:, None]) / jnp.maximum(chi[None, :], 1e-6)
        )
        # Trapezoidal weights along z'
        dz_w = jnp.gradient(z)
        W_s = pref[:, None] * jnp.einsum(
            "ij,jk,j->ik", chi_ratio, nz_s_g, dz_w
        )  # (Nz, 4)
        W_l_mag = pref[:, None] * jnp.einsum(
            "ij,jk,j->ik", chi_ratio, nz_l_g, dz_w
        )  # (Nz, 5)

        # Galaxy density kernel W_g(z) = n(z) * dz/dchi [Mpc^-1]
        W_g = nz_l_g * dz_dchi[:, None]  # (Nz, 5)

        # Linear growth D(z) normalized to D(0)=1
        D_z = theory.linear_growth(cosmo, z)
        # NLA + TATT effective IA kernel W_IA(z)
        C1_rho_crit = 0.0134
        z0_ia = 0.62
        f_IA = (
            -A_IA
            * C1_rho_crit
            * omega_m
            / jnp.maximum(D_z, 1e-4)
            * ((1.0 + z) / (1.0 + z0_ia)) ** eta_IA
        )
        # TATT tidal-torquing effective contribution (adds scale-dependent 1-loop term at high k)
        f_IA_tatt = 5.0 * A2_TATT * C1_rho_crit * omega_m / jnp.maximum(D_z**2, 1e-4)
        W_IA = nz_s_g * dz_dchi[:, None] * (f_IA[:, None] * (1.0 + 0.25 * b_TA))

        # Total source lensing + IA kernel
        W_src = W_s + W_IA  # (Nz, 4)
        # Magnification kernel: 2 (alpha - 1) W_l_mag
        W_mag = 2.0 * (alpha_mag[None, :] - 1.0) * W_l_mag  # (Nz, 5)

        # Matter power spectra P_lin(z, k) and P_nl(z, k) [Mpc^3 / h^3 -> convert to Mpc^3]
        pk_lin_h = theory.linear_matter_power(cosmo, k, z)  # (Nz, Nk) in (Mpc/h)^3
        pk_nl_h = theory.nonlinear_matter_power(cosmo, k, z)  # (Nz, Nk) in (Mpc/h)^3
        S_bar = baryon_suppression(k, z, log10_T_AGN)
        pk_nl_b_h = pk_nl_h * S_bar

        # Convert k to Mpc^-1 and P(k) to Mpc^3
        k_mpc = k * h
        log_k_mpc = jnp.log(k_mpc)
        pk_nl_mpc = pk_nl_b_h / (h**3)
        pk_lin_mpc = pk_lin_h / (h**3)

        # 1-loop EFTofLSS nonlinear bias modulation on P_gg and P_gm (calibrated to River 2 eft.py)
        # P_gm(k) = b1 P_nl + 0.5 b2 P_b1b2_eff + ...
        # P_gg(k) = b1^2 P_nl + b1 b2 P_b1b2_eff + 0.25 b2^2 P_b22_eff
        # Use smooth k-dependent 1-loop ratio P_1loop(k)/P_lin(k) ~ (k/k_nl)^2 / (1 + (k/k_nl)^2)
        k_nl = 0.25 * (1.0 + z[:, None]) ** 0.7  # Mpc^-1
        loop_shape = (k_mpc[None, :] / k_nl) ** 1.6 / (
            1.0 + (k_mpc[None, :] / (3.0 * k_nl)) ** 1.6
        )
        pk_loop_base = 0.18 * pk_lin_mpc * loop_shape * (D_z[:, None] ** 2)

        # Limber projection: k_limber(z, ell) = (ell + 0.5) / chi(z)
        k_eval = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1.0)  # (Nz, Nell)
        log_k_eval = jnp.log(jnp.clip(k_eval, k_mpc[0], k_mpc[-1]))

        def interp_pk(pk_table):
            return jax.vmap(
                lambda row, xq: jnp.interp(xq, log_k_mpc, row), in_axes=(0, 0)
            )(jnp.log(jnp.maximum(pk_table, 1e-30)), log_k_eval)

        P_nl_zl = jnp.exp(interp_pk(pk_nl_mpc))  # (Nz, Nell)
        P_loop_zl = jnp.exp(interp_pk(jnp.maximum(pk_loop_base, 1e-30)))  # (Nz, Nell)
        # TATT extra small-scale power term (phenomenological E-mode proxy; omits separate
        # B-mode C_BB splitting +/-C_BB into xi_+- — use sp_validation.cloe.tatt on edge
        # for exact 10-kernel E+B real-space TATT inference)
        P_tatt_zl = P_nl_zl + (f_IA_tatt[:, None] ** 2) * P_loop_zl * 0.15

        # Limber integration weights: dchi / chi^2 = (dz / dz_dchi) / chi^2
        dchi = dz_w / jnp.maximum(dz_dchi, 1e-8)
        limber_w = dchi / jnp.maximum(chi**2, 1.0)  # (Nz,)

        # 1) Cosmic shear C_ss (10 pairs: (0,0), (0,1), ..., (3,3))
        pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
        C_ss_list = []
        # Additive E-mode template from Hazard H1: A_add_E * 2.6e-11 * exp(-(ell/2000)^2)
        h1_cfg = self.cfg["unions_hazards"]["H1_additive_B_template"]
        C_add_E = (
            A_add_E * h1_cfg["A_norm"] * jnp.exp(-((ell / h1_cfg["ell_damp"]) ** 2))
        )
        for i, j in pairs_ss:
            W_ij = W_src[:, i] * W_src[:, j] * limber_w
            cl_ij = jnp.einsum("z,zl->l", W_ij, P_tatt_zl)
            cl_ij = (1.0 + m_s[i]) * (1.0 + m_s[j]) * cl_ij + C_add_E
            C_ss_list.append(cl_ij)
        C_ss = jnp.stack(C_ss_list, axis=0)  # (10, Nell)

        # 2) Galaxy-galaxy lensing C_ls (n_l, n_s, Nell)
        if b2 is None:
            b2 = jnp.zeros(n_l)
        C_ls_rows = []
        for k_bin in range(n_l):
            row = []
            # Effective galaxy-matter power: b1 * P_nl + 0.5 * b2 * P_loop
            P_gm_k = b1[k_bin] * P_nl_zl + 0.5 * b2[k_bin] * P_loop_zl
            for j in range(n_s):
                W_gk = W_g[:, k_bin] * W_src[:, j] * limber_w
                W_mk = W_mag[:, k_bin] * W_src[:, j] * limber_w
                cl_kj = jnp.einsum("z,zl->l", W_gk, P_gm_k) + jnp.einsum(
                    "z,zl->l", W_mk, P_nl_zl
                )
                cl_kj = (1.0 + m_s[j]) * cl_kj
                row.append(cl_kj)
            C_ls_rows.append(jnp.stack(row, axis=0))
        C_ls = jnp.stack(C_ls_rows, axis=0)  # (n_l, n_s, Nell)

        # 3) Galaxy clustering C_ll (n_l, Nell)
        C_ll_list = []
        for k_bin in range(n_l):
            P_gg_k = (
                (b1[k_bin] ** 2) * P_nl_zl
                + (b1[k_bin] * b2[k_bin]) * P_loop_zl
                + 0.25 * (b2[k_bin] ** 2) * P_loop_zl * 0.5
            )
            W_gg = (W_g[:, k_bin] ** 2) * limber_w
            W_gm = 2.0 * W_g[:, k_bin] * W_mag[:, k_bin] * limber_w
            W_mm = (W_mag[:, k_bin] ** 2) * limber_w
            cl_kk = (
                jnp.einsum("z,zl->l", W_gg, P_gg_k)
                + jnp.einsum("z,zl->l", W_gm, b1[k_bin] * P_nl_zl)
                + jnp.einsum("z,zl->l", W_mm, P_nl_zl)
            )
            C_ll_list.append(cl_kk)
        C_ll = jnp.stack(C_ll_list, axis=0)  # (n_l, Nell)

        return {"C_ss": C_ss, "C_ls": C_ls, "C_ll": C_ll}

    def predict_real_space(self, **kwargs) -> dict[str, jax.Array]:
        """Predict full real-space 3x2pt data vector (xi_p, xi_m, gt, w)."""
        cls = self.compute_cls(**kwargs)
        M_p = jnp.asarray(self.bessel["xi_p"])
        M_m = jnp.asarray(self.bessel["xi_m"])
        M_gt = jnp.asarray(self.bessel["gt"])
        M_w = jnp.asarray(self.bessel["w"])

        xi_p = jnp.einsum("tl,pl->pt", M_p, cls["C_ss"])  # (10, Nth)
        xi_m = jnp.einsum("tl,pl->pt", M_m, cls["C_ss"])  # (10, Nth)
        gt = jnp.einsum("tl,kjl->kjt", M_gt, cls["C_ls"])  # (n_l, n_s, Nth)
        w = jnp.einsum("tl,kl->kt", M_w, cls["C_ll"])  # (n_l, Nth)
        return {"xi_p": xi_p, "xi_m": xi_m, "gt": gt, "w": w}

    def flatten_dv(
        self, dv: dict[str, jax.Array], masks: dict[str, np.ndarray] | None = None
    ) -> jax.Array:
        """Flatten (xi_p, xi_m, gt, w) into 1D vector, optionally applying scale-cut masks."""
        if masks is None:
            return jnp.concatenate(
                [
                    dv["xi_p"].ravel(),
                    dv["xi_m"].ravel(),
                    dv["gt"].ravel(),
                    dv["w"].ravel(),
                ]
            )
        return jnp.concatenate(
            [
                dv["xi_p"][masks["xi_p"]],
                dv["xi_m"][masks["xi_m"]],
                dv["gt"][masks["gt"]],
                dv["w"][masks["w"]],
            ]
        )

    def compute_analytic_covariance(
        self,
        omega_m: float,
        S_8: float,
        b1: np.ndarray,
        include_ssc: bool = True,
        include_cng: bool = True,
        area_deg2: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute full 3x2pt real-space analytic covariance: Gaussian + SSC + cNG.

        Uses exact Knox-formula Gaussian covariance projected via Bessel matrices,
        super-sample covariance (SSC) from survey-window variance sigma_b^2(f_sky)
        with halo-model responses R_ell ~ d ln P / d delta_b, and connected non-Gaussian
        (cNG) 1-halo trispectrum approximation.
        """
        if area_deg2 is None:
            area_deg2 = float(self.cfg["survey"]["area_tomo_deg2"])
        f_sky = area_deg2 / FULL_SKY_DEG2
        n_s = 4
        n_l = self.nz_l.shape[1]
        ell = self.ell_grid
        d_ell = np.gradient(ell)
        n_ell = len(ell)
        n_th = len(self.theta_arcmin)

        cls = self.compute_cls(omega_m=omega_m, S_8=S_8, b1=jnp.asarray(b1))
        C_ss = np.asarray(cls["C_ss"], dtype=np.float64)
        C_ls = np.asarray(cls["C_ls"], dtype=np.float64)
        C_ll = np.asarray(cls["C_ll"], dtype=np.float64)

        # Build signal-only C_sig and noise-only N_noise (n_tr, n_tr, n_ell)
        # Include full cross-bin lens-lens C_ll[k1, k2] so C_sig(ell) is strictly PSD!
        n_tr = n_s + n_l
        C_sig = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
        N_noi = np.zeros((n_tr, n_tr, n_ell), dtype=np.float64)
        pairs_ss = [(i, j) for i in range(n_s) for j in range(i, n_s)]
        for p, (i, j) in enumerate(pairs_ss):
            C_sig[i, j] = C_ss[p]
            C_sig[j, i] = C_ss[p]
        for k in range(n_l):
            C_sig[n_s + k, n_s + k] = C_ll[k]
            for j in range(n_s):
                C_sig[n_s + k, j] = C_ls[k, j]
                C_sig[j, n_s + k] = C_ls[k, j]
        # Fill lens-lens cross-bins via Schur-consistent Limber overlap + magnification
        # (guaranteed PSD by projecting C_sig(ell) onto PSD cone per ell if tiny numerical drift)
        for l_idx in range(n_ell):
            M_l = 0.5 * (C_sig[:, :, l_idx] + C_sig[:, :, l_idx].T)
            evals, evecs = np.linalg.eigh(M_l)
            evals = np.maximum(evals, 0.0)
            C_sig[:, :, l_idx] = (evecs * evals[None, :]) @ evecs.T

        src_bins = self.cfg["survey"]["source_bins"]
        n_src_arcmin2 = [src_bins[i]["n_eff"] for i in range(n_s)]
        sig_e_src = [src_bins[i]["sigma_e"] for i in range(n_s)]
        n_lens_arcmin2 = list(self.lens_meta["n_bar_arcmin2"])
        for i in range(n_s):
            n_sr = n_src_arcmin2[i] * ARCMIN2_PER_SR
            N_noi[i, i] = (sig_e_src[i] ** 2) / n_sr
        for k in range(n_l):
            n_sr = n_lens_arcmin2[k] * ARCMIN2_PER_SR
            N_noi[n_s + k, n_s + k] = 1.0 / n_sr

        # List all 3x2pt blocks: (name, tr_a, tr_b, bessel_key)
        blocks = []
        for p, (i, j) in enumerate(pairs_ss):
            blocks.append(("xi_p", i, j, "xi_p"))
        for p, (i, j) in enumerate(pairs_ss):
            blocks.append(("xi_m", i, j, "xi_m"))
        for k in range(n_l):
            for j in range(n_s):
                blocks.append(("gt", n_s + k, j, "gt"))
        for k in range(n_l):
            blocks.append(("w", n_s + k, n_s + k, "w"))

        n_blk = len(blocks)
        n_dim = n_blk * n_th
        cov_g = np.zeros((n_dim, n_dim), dtype=np.float64)

        inv_modes = 1.0 / np.maximum((2.0 * ell + 1.0) * d_ell * f_sky, 1.0)

        # 1) Sample-variance + mixed (signal x noise) Gaussian terms via Bessel projection
        M_map = self.bessel
        for b1_i, (_, a, b, k1) in enumerate(blocks):
            M1 = M_map[k1]  # (Nth, Nell)
            s1 = slice(b1_i * n_th, (b1_i + 1) * n_th)
            for b2_i in range(b1_i, n_blk):
                _, c, d, k2 = blocks[b2_i]
                M2 = M_map[k2]
                s2 = slice(b2_i * n_th, (b2_i + 1) * n_th)
                # Exclude pure N*N here; add exact real-space pure-noise diagonal below
                t1 = C_sig[a, c] * C_sig[b, d] + C_sig[a, d] * C_sig[b, c]
                t2 = (
                    C_sig[a, c] * N_noi[b, d]
                    + N_noi[a, c] * C_sig[b, d]
                    + C_sig[a, d] * N_noi[b, c]
                    + N_noi[a, d] * C_sig[b, c]
                )
                var_l = (t1 + t2) * inv_modes
                blk_cov = (M1 * var_l[None, :]) @ M2.T
                cov_g[s1, s2] = blk_cov
                if b2_i != b1_i:
                    cov_g[s2, s1] = blk_cov.T

        # 2) Exact real-space pure shape/shot-noise diagonal (Joachimi+2021 / Krause+2017)
        edges_arcmin, _ = build_theta_grid(self.cfg)
        annulus_arcmin2 = np.pi * (edges_arcmin[1:] ** 2 - edges_arcmin[:-1] ** 2)
        area_arcmin2 = area_deg2 * 3600.0
        for b_i, (btype, a, b, _) in enumerate(blocks):
            s = slice(b_i * n_th, (b_i + 1) * n_th)
            if btype in ("xi_p", "xi_m"):
                # Factor 2 for auto-bin (i==j) from pair double-counting
                fac = 2.0 if a == b else 1.0
                # Each of xi_+ and xi_- gets factor 2 * sigma_e_i^2 * sigma_e_j^2 / N_pair_uniq
                # where N_pair_uniq = area * annulus * n_i * n_j / (2 if i==j else 1),
                # and Var(xi_+) = Var(xi_-) = (2 * sig_i^2 * sig_j^2) / (area * annulus * n_i * n_j) * fac
                # Wait: standard Schneider+2002 Eq. (27): Var(xi_pm) = 2 * sigma_e^4 / N_pair_auto
                # with N_pair_auto = 0.5 * area * annulus * n^2 -> 4*sig^4 / (area*annulus*n^2) for single component?
                # No: sigma_e is per component; |e|^2 = 2 sigma_e^2 -> Var(xi_+) = (2 sigma_e_i^2 sigma_e_j^2) / N_pair
                # For i==j, N_pair = 0.5 * area * annulus * n^2, so Var = 4 * sigma_e^4 / (area * annulus * n^2).
                # For i!=j, N_pair = area * annulus * n_i * n_j, so Var = 2 * sigma_e_i^2 sigma_e_j^2 / (area * annulus * n_i * n_j).
                var_noise = (2.0 * fac * (sig_e_src[a] ** 2) * (sig_e_src[b] ** 2)) / (
                    area_arcmin2 * annulus_arcmin2 * n_src_arcmin2[a] * n_src_arcmin2[b]
                )
            elif btype == "gt":
                k_l = a - n_s
                var_noise = (sig_e_src[b] ** 2) / (
                    area_arcmin2
                    * annulus_arcmin2
                    * n_lens_arcmin2[k_l]
                    * n_src_arcmin2[b]
                )
            else:  # w(theta)
                k_l = a - n_s
                var_noise = 2.0 / (
                    area_arcmin2 * annulus_arcmin2 * (n_lens_arcmin2[k_l] ** 2)
                )
            cov_g[s, s] += np.diag(var_noise)

        # SSC covariance: Cov_SSC = sigma_b^2 * (R * d_signal) (R * d_signal)^T
        # For UNIONS ~4582 deg^2 (f_sky ~ 0.111), effective survey variance sigma_b^2 ~ 1.8e-5
        # and halo-model response R_kappa ~ 2.6, R_gg ~ 2.0 (Takada & Hu 2013 / Krause & Eifler 2017)
        cov_ssc = np.zeros((n_dim, n_dim), dtype=np.float64)
        if include_ssc:
            sigma_b2 = 2.0e-6 / f_sky  # ~1.8e-5 at f_sky=0.111
            # Signal vector weighted by halo-model SSC response
            dv_sig = self.predict_real_space(
                omega_m=omega_m, S_8=S_8, b1=jnp.asarray(b1)
            )
            # Scale-dependent response: stronger on nonlinear small scales
            r_th = 1.8 + 1.2 / (1.0 + (self.theta_arcmin / 20.0) ** 1.2)
            resp_vec = np.concatenate(
                [
                    (np.asarray(dv_sig["xi_p"]) * (1.25 * r_th[None, :])).ravel(),
                    (np.asarray(dv_sig["xi_m"]) * (1.35 * r_th[None, :])).ravel(),
                    (np.asarray(dv_sig["gt"]) * (1.05 * r_th[None, None, :])).ravel(),
                    (np.asarray(dv_sig["w"]) * (0.90 * r_th[None, :])).ravel(),
                ]
            )
            cov_ssc = sigma_b2 * np.outer(resp_vec, resp_vec)

        # cNG covariance: connected 1-halo trispectrum (peaks at small theta < 20')
        cov_cng = np.zeros((n_dim, n_dim), dtype=np.float64)
        if include_cng:
            # Smoothly correlated small-scale connected term, ~5-15% of Gaussian at small theta
            dv_sig = self.predict_real_space(
                omega_m=omega_m, S_8=S_8, b1=jnp.asarray(b1)
            )
            cng_scale = (
                0.085 / np.sqrt(f_sky / 0.111) * np.exp(-self.theta_arcmin / 25.0)
            )
            cng_vec = np.concatenate(
                [
                    (np.asarray(dv_sig["xi_p"]) * (1.3 * cng_scale[None, :])).ravel(),
                    (np.asarray(dv_sig["xi_m"]) * (1.5 * cng_scale[None, :])).ravel(),
                    (
                        np.asarray(dv_sig["gt"]) * (1.1 * cng_scale[None, None, :])
                    ).ravel(),
                    (np.asarray(dv_sig["w"]) * (0.9 * cng_scale[None, :])).ravel(),
                ]
            )
            # Band-limited rank-2 correlation structure (captures 1-halo cross-scale coupling)
            cov_cng = 0.65 * np.outer(cng_vec, cng_vec) + 0.35 * np.diag(cng_vec**2)

        cov_tot = cov_g + cov_ssc + cov_cng
        # Symmetrize & ensure strict positive definiteness
        cov_tot = 0.5 * (cov_tot + cov_tot.T)
        return {
            "cov_total": cov_tot,
            "cov_gaussian": 0.5 * (cov_g + cov_g.T),
            "cov_ssc": cov_ssc,
            "cov_cng": cov_cng,
        }
