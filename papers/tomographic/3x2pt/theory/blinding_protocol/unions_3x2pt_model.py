"""Self-contained UNIONS v2.0.0 x LSx v0.92 3x2pt theory & covariance model.

Provides a fast, reproducible harmonic-space and real-space 3x2pt forward model
(w(theta), gamma_t(theta), xi_+(theta), xi_-(theta)) with Gaussian + analytic SSC
covariance for validating the UNIONS 3x2pt blinding and pre-unblinding protocol.

Uses real UNIONS v2.0.0 4-bin source n(z) and LSx v0.92 5-bin lens n(z) when
available on disk, with an automatic analytic Smail/Gaussian fallback so unit
tests run cleanly in any CI environment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pyccl as ccl
from scipy.interpolate import RectBivariateSpline

DEFAULT_NZ_DIR = Path(
    os.environ.get(
        "UNIONS_NZ_DIR",
        str(Path(__file__).resolve().parent.parent / "data" / "nz"),
    )
)
DEFAULT_SOURCE_NZ = DEFAULT_NZ_DIR / "source_unions_v2_4bin.json"
DEFAULT_LENS_NZ = DEFAULT_NZ_DIR / "lens_lsx_v092_5bin.json"

FULL_SKY_DEG2 = 41252.96124941928
ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi) ** 2

# Canonical Planck 2018 fiducial cosmology matching analysis_cosmology.json
FIDUCIAL_COSMO = {
    "omega_m": 0.3153,
    "omega_b": 0.0493,
    "h": 0.6736,
    "n_s": 0.9649,
    "S_8": 0.8315,
    "log10_T_AGN": 7.8,
    "A_IA": 0.0,
    "eta_IA": 0.0,
}

# Active LSx 5-bin x UNIONS 4-bin lens-source pairs (lens in front of source)
LENS_SOURCE_PAIRS: list[tuple[int, int]] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (4, 3),
]

SOURCE_PAIRS: list[tuple[int, int]] = [(i, j) for i in range(4) for j in range(i, 4)]


@dataclass
class SurveySpec:
    """Tomographic UNIONS v2.0.0 x LSx v0.92 survey specification."""

    z: np.ndarray
    nz_lens: list[np.ndarray]
    nz_source: list[np.ndarray]
    n_eff_lens: np.ndarray
    n_eff_source: np.ndarray
    sigma_e: np.ndarray
    bias_lens: np.ndarray
    mean_z_lens: np.ndarray
    mean_z_source: np.ndarray
    area_lens_deg2: float = 4099.28
    area_source_deg2: float = 4582.41
    source_from_disk: bool = False

    @property
    def n_lens(self) -> int:
        return len(self.nz_lens)

    @property
    def n_source(self) -> int:
        return len(self.nz_source)


_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def _norm_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.maximum(np.asarray(nz, dtype=np.float64), 0.0)
    area = float(_TRAPZ(nz, z))
    return nz / max(area, 1e-30)


def load_unions_lsx_survey(
    source_path: Path = DEFAULT_SOURCE_NZ,
    lens_path: Path = DEFAULT_LENS_NZ,
) -> SurveySpec:
    """Load UNIONS v2.0.0 + LSx v0.92 n(z) from disk, or build analytic fallback."""
    z_grid = np.linspace(0.005, 2.5, 250)
    if source_path.exists() and lens_path.exists():
        src = json.loads(source_path.read_text())
        lns = json.loads(lens_path.read_text())

        z_src = np.asarray(src["z"], dtype=np.float64)
        z_lns = np.asarray(lns["z"], dtype=np.float64)

        nz_source = [
            _norm_nz(z_grid, np.interp(z_grid, z_src, b["nz"], left=0.0, right=0.0))
            for b in src["bins"]
        ]
        n_eff_src_tot = float(src["n_eff_total_arcmin2"])
        n_eff_source = np.array(
            [n_eff_src_tot * float(b["frac"]) for b in src["bins"]], dtype=np.float64
        )
        sigma_e = np.array([float(b["sigma_e"]) for b in src["bins"]], dtype=np.float64)

        nz_lens = [
            _norm_nz(z_grid, np.interp(z_grid, z_lns, b["nz"], left=0.0, right=0.0))
            for b in lns["bins"]
        ]
        n_eff_lns_tot = float(lns["n_eff_total_arcmin2"])
        n_eff_lens = np.array(
            [n_eff_lns_tot * float(b["frac"]) for b in lns["bins"]], dtype=np.float64
        )
        bias_lens = np.array(
            [float(b.get("bias", 1.2 + 0.12 * i)) for i, b in enumerate(lns["bins"])],
            dtype=np.float64,
        )
        from_disk = True
    else:
        # Analytic fallback matching UNIONS v2.0.0 & LSx v0.92 bin means/widths
        src_means = [0.283, 0.451, 0.618, 0.923]
        src_sigmas = [0.11, 0.12, 0.14, 0.22]
        nz_source = [
            _norm_nz(z_grid, np.exp(-0.5 * ((z_grid - mu) / sig) ** 2))
            for mu, sig in zip(src_means, src_sigmas)
        ]
        n_eff_source = np.array([0.747, 0.938, 1.015, 1.380], dtype=np.float64)
        sigma_e = np.array([0.288, 0.286, 0.287, 0.274], dtype=np.float64)

        lns_means = [0.11, 0.21, 0.31, 0.41, 0.50]
        lns_sigmas = [0.032, 0.032, 0.032, 0.032, 0.032]
        nz_lens = [
            _norm_nz(z_grid, np.exp(-0.5 * ((z_grid - mu) / sig) ** 2))
            for mu, sig in zip(lns_means, lns_sigmas)
        ]
        n_eff_lens = np.array([0.08, 0.11, 0.13, 0.14, 0.12], dtype=np.float64)
        bias_lens = np.array([1.15, 1.26, 1.37, 1.48, 1.59], dtype=np.float64)
        from_disk = False

    mean_z_lens = np.array([float(_TRAPZ(z_grid * n, z_grid)) for n in nz_lens])
    mean_z_source = np.array([float(_TRAPZ(z_grid * n, z_grid)) for n in nz_source])
    return SurveySpec(
        z=z_grid,
        nz_lens=nz_lens,
        nz_source=nz_source,
        n_eff_lens=n_eff_lens,
        n_eff_source=n_eff_source,
        sigma_e=sigma_e,
        bias_lens=bias_lens,
        mean_z_lens=mean_z_lens,
        mean_z_source=mean_z_source,
        source_from_disk=from_disk,
    )


def has_camb() -> bool:
    """Return True if CAMB is importable in the current environment."""
    try:
        import camb  # noqa: F401

        return True
    except ImportError:
        return False


def make_ccl_cosmology(
    omega_m: float,
    S_8: float,
    omega_b: float = FIDUCIAL_COSMO["omega_b"],
    h: float = FIDUCIAL_COSMO["h"],
    n_s: float = FIDUCIAL_COSMO["n_s"],
    log10_T_AGN: float = FIDUCIAL_COSMO["log10_T_AGN"],
    use_camb: bool | None = None,
) -> ccl.Cosmology:
    """Build a pyccl Cosmology parameterized by (omega_m, S_8)."""
    if use_camb is None:
        use_camb = has_camb()
    sigma8 = float(S_8) / np.sqrt(float(omega_m) / 0.3)
    omega_c = float(omega_m) - float(omega_b)
    if omega_c <= 0.01:
        raise ValueError(f"Unphysical Omega_c={omega_c:.4f} for Omega_m={omega_m:.4f}")
    if use_camb:
        return ccl.Cosmology(
            Omega_c=omega_c,
            Omega_b=float(omega_b),
            h=float(h),
            sigma8=sigma8,
            n_s=float(n_s),
            transfer_function="boltzmann_camb",
            matter_power_spectrum="camb",
            extra_parameters={
                "camb": {
                    "halofit_version": "mead2020_feedback",
                    "HMCode_logT_AGN": float(log10_T_AGN),
                }
            },
        )
    return ccl.Cosmology(
        Omega_c=omega_c,
        Omega_b=float(omega_b),
        h=float(h),
        sigma8=sigma8,
        n_s=float(n_s),
        transfer_function="eisenstein_hu",
        matter_power_spectrum="halofit",
    )


class Harmonic3x2ptModel:
    """Fast, exact harmonic-space UNIONS 3x2pt predictor and Gaussian+SSC covariance.

    Data vector layout (concatenated over kept bins):
      - GG: 5 lens auto-spectra C_ell^{g_k g_k}
      - GL: 12 lens-source cross-spectra C_ell^{g_k E_j}
      - LL: 10 source cosmic-shear spectra C_ell^{E_i E_j}
    """

    def __init__(
        self,
        survey: SurveySpec | None = None,
        n_ell: int = 12,
        ell_min: float = 30.0,
        ell_max: float = 1600.0,
        r_min_gg_mpch: float = 6.0,
        r_min_gl_mpch: float = 6.0,
        ell_min_ll: float = 100.0,
        ell_max_ll: float = 1600.0,
        use_camb: bool | None = None,
    ) -> None:
        self.survey = survey if survey is not None else load_unions_lsx_survey()
        self.use_camb = has_camb() if use_camb is None else bool(use_camb)

        edges = np.geomspace(ell_min, ell_max, n_ell + 1)
        self.ell_edges = edges
        self.ell = np.sqrt(edges[:-1] * edges[1:])
        self.delta_ell = np.diff(edges)
        self.n_ell = n_ell

        # Compute comoving distances at fiducial cosmology for R_min -> ell_max cuts
        cosmo_fid = make_ccl_cosmology(
            FIDUCIAL_COSMO["omega_m"],
            FIDUCIAL_COSMO["S_8"],
            use_camb=self.use_camb,
        )
        chi_lens_mpch = (
            ccl.comoving_radial_distance(
                cosmo_fid, 1.0 / (1.0 + self.survey.mean_z_lens)
            )
            * FIDUCIAL_COSMO["h"]
        )
        # k_max = pi / R_min (conservative 1-loop EFT mapping, ~0.52 h/Mpc at 6 Mpc/h;
        # cap at 0.35 h/Mpc for harmonic mode cut matching Wave 1)
        k_max_gg = min(2.0 / r_min_gg_mpch, 0.35)
        k_max_gl = min(2.0 / r_min_gl_mpch, 0.30)

        self.gg_masks = [
            (self.ell >= ell_min) & (self.ell <= k_max_gg * chi_lens_mpch[k])
            for k in range(self.survey.n_lens)
        ]
        self.gl_masks = [
            (self.ell >= ell_min) & (self.ell <= k_max_gl * chi_lens_mpch[k])
            for (k, _j) in LENS_SOURCE_PAIRS
        ]
        self.ll_masks = [
            (self.ell >= ell_min_ll) & (self.ell <= ell_max_ll)
            for _pair in SOURCE_PAIRS
        ]

        # Build index slices into the flat kept data vector
        self.slices: dict[str, slice] = {}
        self.gg_bin_slices: list[slice] = []
        self.gl_pair_slices: list[slice] = []
        self.ll_pair_slices: list[slice] = []

        cursor = 0
        gg_start = cursor
        for m in self.gg_masks:
            n = int(np.sum(m))
            self.gg_bin_slices.append(slice(cursor, cursor + n))
            cursor += n
        self.slices["gg"] = slice(gg_start, cursor)

        gl_start = cursor
        for m in self.gl_masks:
            n = int(np.sum(m))
            self.gl_pair_slices.append(slice(cursor, cursor + n))
            cursor += n
        self.slices["gl"] = slice(gl_start, cursor)

        ll_start = cursor
        for m in self.ll_masks:
            n = int(np.sum(m))
            self.ll_pair_slices.append(slice(cursor, cursor + n))
            cursor += n
        self.slices["ll"] = slice(ll_start, cursor)

        self.n_data = cursor
        self._unit_cache: dict[
            tuple, tuple[list[np.ndarray], list[np.ndarray], np.ndarray]
        ] = {}
        self._spline_grid: dict | None = None

    def build_2d_spline_emulator(
        self,
        om_bounds: tuple[float, float] = (0.18, 0.46),
        s8_bounds: tuple[float, float] = (0.68, 0.98),
        n_om: int = 7,
        n_s8: int = 7,
    ) -> float:
        """Build a 2D bicubic spline over (omega_m, S_8) for fast exact nonlinear fits.

        Evaluates the exact pyccl/CAMB backend on an (n_om x n_s8) grid and
        returns the maximum relative error at an off-grid validation point.
        """
        om_grid = np.linspace(om_bounds[0], om_bounds[1], n_om)
        s8_grid = np.linspace(s8_bounds[0], s8_bounds[1], n_s8)

        # Evaluate unit-bias flat vector on grid
        n_gg = self.slices["gg"].stop - self.slices["gg"].start
        n_gl = self.slices["gl"].stop - self.slices["gl"].start
        n_ll = self.slices["ll"].stop - self.slices["ll"].start
        grid_vals = np.empty((n_om, n_s8, n_gg + n_gl + n_ll), dtype=np.float64)

        old_spline = self._spline_grid
        self._spline_grid = None
        for i, om in enumerate(om_grid):
            for j, s8 in enumerate(s8_grid):
                gg_u, gl_u, ll_u = self._predict_unit_bias(
                    om,
                    s8,
                    FIDUCIAL_COSMO["A_IA"],
                    FIDUCIAL_COSMO["eta_IA"],
                    FIDUCIAL_COSMO["log10_T_AGN"],
                )
                grid_vals[i, j] = np.concatenate(gg_u + gl_u + [ll_u])

        splines = [
            RectBivariateSpline(om_grid, s8_grid, grid_vals[:, :, k], kx=3, ky=3)
            for k in range(grid_vals.shape[2])
        ]
        self._spline_grid = {
            "om_bounds": om_bounds,
            "s8_bounds": s8_bounds,
            "splines": splines,
        }

        # Validate off-grid accuracy against direct backend
        om_val = FIDUCIAL_COSMO["omega_m"] + 0.037
        s8_val = FIDUCIAL_COSMO["S_8"] - 0.041
        pred_spl = self.predict_blocks(omega_m=om_val, S_8=s8_val)["all"]
        tmp = self._spline_grid
        self._spline_grid = None
        pred_exact = self.predict_blocks(omega_m=om_val, S_8=s8_val)["all"]
        self._spline_grid = tmp if tmp is not None else old_spline
        return float(
            np.max(
                np.abs(pred_spl - pred_exact) / np.maximum(np.abs(pred_exact), 1e-30)
            )
        )

    def _predict_unit_bias(
        self,
        omega_m: float,
        S_8: float,
        A_IA: float,
        eta_IA: float,
        log10_T_AGN: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Compute and cache unit-bias (gg_parts, gl_parts, ll) for a cosmology point."""
        if (
            self._spline_grid is not None
            and abs(A_IA - FIDUCIAL_COSMO["A_IA"]) < 1e-12
            and abs(eta_IA - FIDUCIAL_COSMO["eta_IA"]) < 1e-12
            and abs(log10_T_AGN - FIDUCIAL_COSMO["log10_T_AGN"]) < 1e-12
        ):
            om_lo, om_hi = self._spline_grid["om_bounds"]
            s8_lo, s8_hi = self._spline_grid["s8_bounds"]
            if om_lo <= omega_m <= om_hi and s8_lo <= S_8 <= s8_hi:
                flat = np.array(
                    [
                        float(sp(omega_m, S_8, grid=False))
                        for sp in self._spline_grid["splines"]
                    ],
                    dtype=np.float64,
                )
                gg_u = [flat[sl] for sl in self.gg_bin_slices]
                gl_u = [flat[sl] for sl in self.gl_pair_slices]
                ll_u = flat[self.slices["ll"]]
                return gg_u, gl_u, ll_u

        key = (
            round(float(omega_m), 10),
            round(float(S_8), 10),
            round(float(A_IA), 10),
            round(float(eta_IA), 10),
            round(float(log10_T_AGN), 10),
        )
        if key in self._unit_cache:
            return self._unit_cache[key]

        cosmo = make_ccl_cosmology(
            omega_m=omega_m,
            S_8=S_8,
            log10_T_AGN=log10_T_AGN,
            use_camb=self.use_camb,
        )
        z = self.survey.z
        ones = np.ones_like(z)
        g_tracers = [
            ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(z, self.survey.nz_lens[k]),
                bias=(z, ones),
            )
            for k in range(self.survey.n_lens)
        ]
        ia_bias = (z, A_IA * ((1.0 + z) / 1.62) ** eta_IA) if abs(A_IA) > 0.0 else None
        s_tracers = [
            ccl.WeakLensingTracer(
                cosmo,
                dndz=(z, self.survey.nz_source[j]),
                ia_bias=ia_bias,
            )
            for j in range(self.survey.n_source)
        ]

        gg_unit = [
            ccl.angular_cl(cosmo, g_tracers[k], g_tracers[k], self.ell[m])
            for k, m in enumerate(self.gg_masks)
        ]
        gl_unit = [
            ccl.angular_cl(cosmo, g_tracers[k], s_tracers[j], self.ell[m])
            for (k, j), m in zip(LENS_SOURCE_PAIRS, self.gl_masks)
        ]
        ll = np.concatenate(
            [
                ccl.angular_cl(cosmo, s_tracers[i], s_tracers[j], self.ell[m])
                for (i, j), m in zip(SOURCE_PAIRS, self.ll_masks)
            ]
        )
        # Keep cache bounded
        if len(self._unit_cache) > 512:
            self._unit_cache.clear()
        self._unit_cache[key] = (gg_unit, gl_unit, ll)
        return gg_unit, gl_unit, ll

    def predict_blocks(
        self,
        omega_m: float = FIDUCIAL_COSMO["omega_m"],
        S_8: float = FIDUCIAL_COSMO["S_8"],
        bias: Sequence[float] | None = None,
        A_IA: float = FIDUCIAL_COSMO["A_IA"],
        eta_IA: float = FIDUCIAL_COSMO["eta_IA"],
        log10_T_AGN: float = FIDUCIAL_COSMO["log10_T_AGN"],
    ) -> dict[str, np.ndarray]:
        """Return dict with kept-scale 'gg', 'gl', 'll', and full concatenated 'all'."""
        b = (
            np.asarray(self.survey.bias_lens, dtype=np.float64)
            if bias is None
            else np.asarray(bias, dtype=np.float64)
        )
        gg_unit, gl_unit, ll = self._predict_unit_bias(
            omega_m=omega_m, S_8=S_8, A_IA=A_IA, eta_IA=eta_IA, log10_T_AGN=log10_T_AGN
        )
        gg = np.concatenate(
            [(b[k] ** 2) * gg_unit[k] for k in range(self.survey.n_lens)]
        )
        gl = np.concatenate(
            [b[k] * gl_unit[idx] for idx, (k, _j) in enumerate(LENS_SOURCE_PAIRS)]
        )
        return {
            "gg": gg,
            "gl": gl,
            "ll": ll.copy(),
            "all": np.concatenate([gg, gl, ll]),
        }

    def compute_covariance(
        self,
        omega_m: float = FIDUCIAL_COSMO["omega_m"],
        S_8: float = FIDUCIAL_COSMO["S_8"],
        bias: Sequence[float] | None = None,
        A_IA: float = FIDUCIAL_COSMO["A_IA"],
        log10_T_AGN: float = FIDUCIAL_COSMO["log10_T_AGN"],
        include_ssc: bool = True,
        ssc_amplitude: float = 1.0,
    ) -> np.ndarray:
        """Compute full 3x2pt Gaussian Knox + compact physical SSC covariance.

        Includes exact cross-probe Gaussian blocks (GG-GL, GG-LL, GL-LL) with
        overlap-area scaling f_ov / (f_A f_B) and positive-definite SSC modes.
        """
        b = (
            np.asarray(self.survey.bias_lens, dtype=np.float64)
            if bias is None
            else np.asarray(bias, dtype=np.float64)
        )
        cosmo = make_ccl_cosmology(
            omega_m=omega_m,
            S_8=S_8,
            log10_T_AGN=log10_T_AGN,
            use_camb=self.use_camb,
        )
        z = self.survey.z
        g_tracers = [
            ccl.NumberCountsTracer(
                cosmo,
                has_rsd=False,
                dndz=(z, self.survey.nz_lens[k]),
                bias=(z, np.full_like(z, b[k])),
            )
            for k in range(self.survey.n_lens)
        ]
        ia_bias = (z, np.full_like(z, A_IA)) if abs(A_IA) > 0.0 else None
        s_tracers = [
            ccl.WeakLensingTracer(
                cosmo,
                dndz=(z, self.survey.nz_source[j]),
                ia_bias=ia_bias,
            )
            for j in range(self.survey.n_source)
        ]

        # Precompute full tracer matrix C_{ab}(ell) + shot/shape noise
        n_l = self.survey.n_lens
        n_s = self.survey.n_source
        n_tr = n_l + n_s
        tracers = g_tracers + s_tracers

        cl_mat = np.zeros((n_tr, n_tr, self.n_ell), dtype=np.float64)
        for a in range(n_tr):
            for c_idx in range(a, n_tr):
                val = ccl.angular_cl(cosmo, tracers[a], tracers[c_idx], self.ell)
                cl_mat[a, c_idx] = val
                cl_mat[c_idx, a] = val

        # Add shot noise (lenses) and shape noise (sources) on diagonal
        for k in range(n_l):
            cl_mat[k, k] += 1.0 / (self.survey.n_eff_lens[k] * ARCMIN2_PER_SR)
        for j in range(n_s):
            cl_mat[n_l + j, n_l + j] += (self.survey.sigma_e[j] ** 2) / (
                self.survey.n_eff_source[j] * ARCMIN2_PER_SR
            )

        # Build list of (tracer_a, tracer_b, probe_type, ell_idx) for every data element
        f_l = self.survey.area_lens_deg2 / FULL_SKY_DEG2
        f_s = self.survey.area_source_deg2 / FULL_SKY_DEG2
        f_ov = min(f_l, f_s)

        entries: list[tuple[int, int, str, int]] = []
        for k, m in enumerate(self.gg_masks):
            for idx in np.where(m)[0]:
                entries.append((k, k, "gg", int(idx)))
        for (k, j), m in zip(LENS_SOURCE_PAIRS, self.gl_masks):
            for idx in np.where(m)[0]:
                entries.append((k, n_l + j, "gl", int(idx)))
        for (i, j), m in zip(SOURCE_PAIRS, self.ll_masks):
            for idx in np.where(m)[0]:
                entries.append((n_l + i, n_l + j, "ll", int(idx)))

        def _f_eff(p1: str, p2: str) -> float:
            if p1 == "ll" and p2 == "ll":
                return f_s
            if p1 == "ll" or p2 == "ll":
                return (f_s * f_l) / f_ov
            return f_l

        cov = np.zeros((self.n_data, self.n_data), dtype=np.float64)
        for idx1, (a, b_t, p1, l1) in enumerate(entries):
            for idx2 in range(idx1, self.n_data):
                c_t, d_t, p2, l2 = entries[idx2]
                if l1 != l2:
                    continue
                n_modes = (
                    (2.0 * self.ell[l1] + 1.0) * self.delta_ell[l1] * _f_eff(p1, p2)
                )
                val = (
                    cl_mat[a, c_t, l1] * cl_mat[b_t, d_t, l1]
                    + cl_mat[a, d_t, l1] * cl_mat[b_t, c_t, l1]
                ) / n_modes
                cov[idx1, idx2] = val
                cov[idx2, idx1] = val

        if include_ssc:
            # Physically-motivated coherent SSC response: C_SSC = sigma_b^2 (R * C)(R * C)^T
            # with modest redshift-dependent response R ~ 2.0 and sigma_b^2 ~ 1.5e-4 for ~4500 deg^2
            dv_sig = self.predict_blocks(
                omega_m=omega_m, S_8=S_8, bias=b, A_IA=A_IA, log10_T_AGN=log10_T_AGN
            )["all"]
            resp = np.full(self.n_data, 2.2, dtype=np.float64)
            resp[self.slices["gg"]] = 1.8
            sigma_b2 = 1.6e-4 * float(ssc_amplitude)
            v_ssc = resp * dv_sig
            cov = cov + sigma_b2 * np.outer(v_ssc, v_ssc)

        return 0.5 * (cov + cov.T)
