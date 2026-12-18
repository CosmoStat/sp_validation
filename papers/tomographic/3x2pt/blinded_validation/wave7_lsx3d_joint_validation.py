#!/usr/bin/env python3
"""River 4 Wave 7: Strictly Blinded Joint LSx 3D P_ell(k) + UNIONS 3x2pt Validation Suite.

Combines three complementary, non-double-counted real blinded datasets openly in
CosmoStat/sp_validation:
  1. frostz 5-band 3x2pt (tier2_recommended bright-star mask, theta <= 100', EFT 8/6,
     nz_som_deep, sigma_dz_total, flux-perturbed alpha_mag).
  2. LSx angular gamma_t(theta) (dropping redundant 2D w_lsx(theta) in the redshift
     overlap 0.15-0.55 and excluding z < 0.15 to prevent double-counting).
  3. Real blinded LSx v0.92 3D multipoles P_0(k), P_2(k) (0.15-0.35, 0.35-0.55;
     excluding z < 0.15) with exact survey WindowMatrix and depth-stratified /
     effective Lorentzian radial-smearing marginalization via `narcissus.fullshape`.

HARD BLINDING WALL:
  - Enforces `require_blind_stamp` on every real-data 3x2pt file before loading.
  - Applies `apply_blind_3d_consistent` with the IDENTICAL sealed hidden blind point
    (unions-r4-3x2pt-v1) atomically in memory to the 3D P_ell(k) data vector so that
    (theta_3D_blind - theta_3x2pt_blind) == (theta_3D_true - theta_3x2pt_true) with
    zero artificial tension and zero leak of the secret blind shift.
  - NEVER prints, logs, returns, or writes absolute real-data (Omega_m, S_8, sigma_8).
  - Every saved JSON summary and chain is strictly zero-centered (mean < 1e-12).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2 as chi2_dist

jax.config.update("jax_enable_x64", True)

BV_DIR = Path(__file__).resolve().parent
R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
CHAIN_DIR = R4_DIR / "chains"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
LSX3D_DIR = Path("/project/6001537/cmurray/lsx_3d_fullshape/products")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from blinding import apply_blind_3d_consistent, apply_blind_atomic, require_blind_stamp  # noqa: E402
from stage_v_and_cov import make_keep_flat, run_whitened_mcmc  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config  # noqa: E402
from wave4_3x2pt_alpha_and_joint import compute_joint_14tracer_covariance  # noqa: E402
from wave5_frostz_closure import build_custom_scale_mask, load_frostz_nz_variant, log  # noqa: E402
from wave6_internal_consistency_matrix import (  # noqa: E402
    _eval_engine_full,
    build_joint_param_spec,
    lw_regularize_cov_inv,
)

from narcissus.cosmology import theory as ntheory  # noqa: E402
from narcissus.fullshape import covariance as fcov  # noqa: E402
from narcissus.fullshape import eft as feft  # noqa: E402
from narcissus.fullshape import window as fwin  # noqa: E402

# Exact redshift-to-distance fiducial cosmology used by pypower in lsx_3d_fullshape
LSX3D_FID_COSMO = ntheory.Cosmology(
    omega_m=0.31,
    omega_b=0.049,
    h=0.676,
    n_s=0.965,
    sigma_8=0.81,
    A_s=None,
)

SLICE_Z_BOUNDS: dict[str, tuple[float, float]] = {
    "z1_mid": (0.15, 0.35),
    "z2_high": (0.35, 0.55),
}

# Total LSx clustering footprint area in steradians (DR9N + DR10S + DR11S = 20,241.18 deg^2)
LSX3D_TOTAL_AREA_DEG2 = 4359.047946216471 + 14953.106221012464 + 929.0235916791173
LSX3D_TOTAL_AREA_SR = LSX3D_TOTAL_AREA_DEG2 * (np.pi / 180.0) ** 2

# Wave 5 mock forecast reference (River 3 Wave 5, UNIONS 3x2pt -> + LSx 3D P_ell(k))
WAVE5_MOCK_FORECAST_REF = {
    "source": "River 3 Wave 5 (r3-w5-fullshape-3d-lensing-mirror, LSx sigma_NMAD=0.01)",
    "sigma_S8_3x2pt": 0.0104,
    "sigma_Om_3x2pt": 0.0188,
    "sigma_S8_joint_lsx3d": 0.0100,
    "sigma_Om_joint_lsx3d": 0.0091,
    "gain_sigma_S8": round(0.0104 / 0.0100, 3),
    "gain_sigma_Om": round(0.0188 / 0.0091, 3),
    "fom_ratio_vs_3x2pt": round(4.89 / 2.41, 3),
}


@dataclass
class LSx3DBlock:
    """Single 3D P_ell(k) data block (one redshift slice and optional depth tier)."""

    block_id: str
    slice_name: str
    tier_name: str
    z_eff: float
    k_fit: np.ndarray
    k_idx: np.ndarray
    sel_rows: list[int]
    y_raw: np.ndarray
    cov: np.ndarray
    cov_inv: np.ndarray
    shotnoise: float
    vol_survey: float
    sigma_r_cat: float
    wmat: fwin.WindowMatrix


def _comoving_volume_mpch3(z_lo: float, z_hi: float, area_sr: float) -> float:
    """Exact comoving volume in (Mpc/h)^3 under LSX3D_FID_COSMO."""
    chi_lo = float(LSX3D_FID_COSMO.h * ntheory.comoving_distance(LSX3D_FID_COSMO, jnp.asarray(z_lo)))
    chi_hi = float(LSX3D_FID_COSMO.h * ntheory.comoving_distance(LSX3D_FID_COSMO, jnp.asarray(z_hi)))
    return float(area_sr * (chi_hi ** 3 - chi_lo ** 3) / 3.0)


def load_lsx3d_blocks(
    stratified: bool = True,
    slices: tuple[str, ...] = ("z1_mid", "z2_high"),
    weight_tag: str = "r2",
    k_min: float = 0.02,
    k_max: float = 0.20,
    ells_fit: tuple[int, ...] = (0, 2),
) -> list[LSx3DBlock]:
    """Load real LSx v0.92 3D multipole blocks, WindowMatrix, and Gaussian covariance."""
    ell_to_row = {0: 0, 2: 1, 4: 2}
    sel_rows = [ell_to_row[e] for e in ells_fit]
    blocks: list[LSx3DBlock] = []

    if stratified:
        strat_dir = LSX3D_DIR / "stratified"
        tiers = ("spx_t0", "spx_t1", "spx_t2")
        for sl in slices:
            z_lo, z_hi = SLICE_Z_BOUNDS[sl]
            for tr in tiers:
                pk_d = np.load(strat_dir / f"pk_{sl}_{tr}_{weight_tag}.npz")
                win_d = np.load(strat_dir / f"window_{sl}_{tr}.npz")
                summ = json.loads((strat_dir / f"summary_{sl}_{tr}.json").read_text())

                area_sr = float(sum(summ["area_sr_by_region"].values()))
                vol_survey = _comoving_volume_mpch3(z_lo, z_hi, area_sr)
                z_eff = float(summ["z_eff"])
                sigma_r_cat = float(summ["sigma_r_cat_med_mpc_h"])
                blocks.append(
                    _assemble_3d_block(
                        f"{sl}_{tr}", sl, tr, z_eff, pk_d, win_d,
                        vol_survey, sigma_r_cat, k_min, k_max, ells_fit, sel_rows,
                    )
                )
    else:
        meas_dir = LSX3D_DIR / "meas"
        strat_dir = LSX3D_DIR / "stratified"
        for sl in slices:
            z_lo, z_hi = SLICE_Z_BOUNDS[sl]
            pk_d = np.load(meas_dir / f"pk_{sl}_{weight_tag}.npz")
            win_d = np.load(meas_dir / f"window_{sl}.npz")
            vol_survey = _comoving_volume_mpch3(z_lo, z_hi, LSX3D_TOTAL_AREA_SR)
            z_eff = float(pk_d["z_eff"])
            # Mean catalogue radial photo-z scatter across the 3 equal-area tiers
            sr_list = [
                float(json.loads((strat_dir / f"summary_{sl}_{tr}.json").read_text())["sigma_r_cat_med_mpc_h"])
                for tr in ("spx_t0", "spx_t1", "spx_t2")
            ]
            sigma_r_cat = float(np.mean(sr_list))
            blocks.append(
                _assemble_3d_block(
                    f"{sl}_full", sl, "full", z_eff, pk_d, win_d,
                    vol_survey, sigma_r_cat, k_min, k_max, ells_fit, sel_rows,
                )
            )
    return blocks


def _assemble_3d_block(
    block_id: str,
    slice_name: str,
    tier_name: str,
    z_eff: float,
    pk_d: Any,
    win_d: Any,
    vol_survey: float,
    sigma_r_cat: float,
    k_min: float,
    k_max: float,
    ells_fit: tuple[int, ...],
    sel_rows: list[int],
) -> LSx3DBlock:
    k = pk_d["k"].astype(np.float64)
    k_edges = pk_d["k_edges"].astype(np.float64)
    poles = pk_d["poles"].astype(np.float64)
    shotnoise = float(pk_d["shotnoise"])

    # 3-bin smoothed poles for noiseless Gaussian covariance (matches fit_stratified.py)
    poles_sm = np.empty_like(poles)
    for i in range(3):
        poles_sm[i] = np.convolve(np.pad(poles[i], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

    cov_full, _ = fcov.gaussian_pk_covariance(
        jnp.asarray(poles_sm, dtype=jnp.float64),
        jnp.asarray(k_edges, dtype=jnp.float64),
        ells=(0, 2, 4),
        volume=vol_survey,
        shot_noise=shotnoise,
    )
    cov_full = np.asarray(cov_full, dtype=np.float64)

    n_k = k.size
    m_k = np.isfinite(k) & (k >= k_min) & (k <= k_max)
    k_idx = np.flatnonzero(m_k)

    sel_indices = []
    for r in sel_rows:
        sel_indices.extend((r * n_k + k_idx).tolist())
    sel_arr = np.array(sel_indices, dtype=np.int64)

    y_raw = poles.ravel()[sel_arr]
    cov_sub = cov_full[np.ix_(sel_arr, sel_arr)]
    cov_sub = 0.5 * (cov_sub + cov_sub.T)
    L = np.linalg.cholesky(cov_sub)
    cov_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(y_raw))))

    wmat = fwin.WindowMatrix(
        matrix=jnp.asarray(win_d["wmat_matrix"], dtype=jnp.float64),
        k_out=jnp.asarray(win_d["wmat_k_out"], dtype=jnp.float64),
        k_in=jnp.asarray(win_d["wmat_k_in"], dtype=jnp.float64),
        ells_out=tuple(int(x) for x in win_d["wmat_ells_out"]),
        ells_in=tuple(int(x) for x in win_d["wmat_ells_in"]),
        wa_orders_in=(0,) * len(win_d["wmat_ells_in"]),
        w_k0=jnp.asarray(win_d["wmat_w_k0"], dtype=jnp.float64),
    )

    return LSx3DBlock(
        block_id=block_id,
        slice_name=slice_name,
        tier_name=tier_name,
        z_eff=z_eff,
        k_fit=k[m_k],
        k_idx=k_idx,
        sel_rows=sel_rows,
        y_raw=y_raw,
        cov=cov_sub,
        cov_inv=cov_inv,
        shotnoise=shotnoise,
        vol_survey=vol_survey,
        sigma_r_cat=sigma_r_cat,
        wmat=wmat,
    )


class LSx3DForwardModel:
    """Cosmology-varying 1-loop EFT + photo-z smearing + WindowMatrix model for LSx 3D P_ell(k).

    Caches `eft_loop_table` per `(round(omega_m, 7), round(S_8, 7), slice_name)` so nuisance
    Jacobians evaluate in milliseconds while cosmology derivatives use exact 1-loop EFT + AP.
    """

    def __init__(
        self,
        blocks: list[LSx3DBlock],
        cfg: dict,
        photoz_model: str = "lorentzian",
    ) -> None:
        self.blocks = blocks
        self.cfg = cfg
        self.photoz_model = photoz_model
        self.fid = cfg["fiducial_cosmology"]
        self.slices = list(dict.fromkeys(b.slice_name for b in blocks))
        self.slice_zeff = {
            sl: float(np.mean([b.z_eff for b in blocks if b.slice_name == sl]))
            for sl in self.slices
        }
        self.slice_kin = {
            sl: next(b.wmat.k_in for b in blocks if b.slice_name == sl)
            for sl in self.slices
        }
        self.k_lin = jnp.geomspace(1e-4, 10.0, 512)
        self._loop_cache: dict[tuple[float, float, str], tuple[feft.EFTLoopTable, float, float]] = {}
        self._jit_block_fns = [self._make_jit_block_fn(b) for b in blocks]

    def _make_jit_block_fn(self, b: LSx3DBlock):
        k_in = b.wmat.k_in
        wmat = b.wmat
        pz_model = self.photoz_model
        shot = float(b.shotnoise)
        sel_rows_j = jnp.asarray(b.sel_rows, dtype=jnp.int32)
        k_idx_j = jnp.asarray(b.k_idx, dtype=jnp.int32)

        @jax.jit
        def _fn(loop_table, b1, b2, c0, c2, a0, a2, sr, alpha_par, alpha_perp):
            bs2, b3nl = feft.coevolution_bias(b1)
            params = feft.EFTParams(
                b1=b1, b2=b2, bs2=bs2, b3nl=b3nl,
                c0=c0, c2=c2, c4=0.0, ctilde=0.0,
                P_shot=shot, a0=a0, a2=a2,
            )
            pk_th = feft.eft_multipoles(
                loop_table, k_in, params,
                alpha_par=alpha_par, alpha_perp=alpha_perp,
                ells=(0, 2, 4), ir_resum=True,
            )
            pk_sm = fwin.apply_photoz_smearing(
                k_in, pk_th, sigma_r=sr, model=pz_model,
                ells_out=(0, 2, 4), ells_in=(0, 2, 4),
            )
            pk_obs = fwin.observe_pk_multipoles(pk_sm, wmat)
            return pk_obs[sel_rows_j, :][:, k_idx_j].reshape(-1)

        return _fn

    def _get_loop_and_ap(self, omega_m: float, S_8: float, sl: str) -> tuple[feft.EFTLoopTable, float, float]:
        key = (round(float(omega_m), 7), round(float(S_8), 7), sl)
        if key in self._loop_cache:
            return self._loop_cache[key]

        sigma_8 = float(S_8) / np.sqrt(float(omega_m) / 0.3)
        cosmo = ntheory.Cosmology(
            omega_m=float(omega_m),
            omega_b=float(self.fid["omega_b"]),
            h=float(self.fid["h"]),
            n_s=float(self.fid["n_s"]),
            sigma_8=sigma_8,
            A_s=None,
        )
        z_eff = self.slice_zeff[sl]
        h = float(cosmo.h)
        k_mpc = self.k_lin * h
        pk_mpc3 = ntheory.linear_matter_power(cosmo, k_mpc, jnp.asarray(z_eff))
        pk_lin = pk_mpc3 * (h ** 3)
        f0 = float(ntheory.growth_rate(cosmo, jnp.asarray(z_eff)))
        loop_table = feft.eft_loop_table(
            self.k_lin,
            pk_lin,
            f0,
            k_out=self.slice_kin[sl],
            n_fftlog=128,
            h_ref=h,
        )
        alpha_par, alpha_perp = feft.ap_parameters(cosmo, LSX3D_FID_COSMO, z_eff)
        val = (loop_table, float(alpha_par), float(alpha_perp))
        if len(self._loop_cache) > 64:
            self._loop_cache.clear()
        self._loop_cache[key] = val
        return val

    def build_param_spec(self) -> tuple[list[str], dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
        """Return 3D nuisance parameter names, prior means, prior sigmas, lo, hi (excluding cosmology)."""
        pnames: list[str] = []
        p_mean: dict[str, float] = {}
        p_sig: dict[str, float] = {}
        lo: list[float] = []
        hi: list[float] = []

        # Per-block b1 and sigma_r (exact Model C recommendation for spx_nobs depth tiers)
        for b in self.blocks:
            b1_key = f"b1_3d_{b.block_id}"
            b1_init = 1.45 if b.slice_name == "z1_mid" else 1.75
            pnames.append(b1_key)
            p_mean[b1_key] = b1_init
            p_sig[b1_key] = 2.0
            lo.append(0.3)
            hi.append(4.0)

            sr_key = f"sr_3d_{b.block_id}"
            sr_init = float(b.sigma_r_cat * 1.15)
            pnames.append(sr_key)
            p_mean[sr_key] = sr_init
            p_sig[sr_key] = 30.0
            lo.append(5.0)
            hi.append(80.0)

        # Shared per-slice higher-order EFT + stochastic nuisances (standard BOSS/DESI priors)
        for sl in self.slices:
            for nm, mu, sig, l_b, u_b in [
                (f"b2_3d_{sl}", 0.0, 4.0, -8.0, 8.0),
                (f"c0_3d_{sl}", 0.0, 50.0, -150.0, 150.0),
                (f"c2_3d_{sl}", 0.0, 50.0, -150.0, 150.0),
                (f"a0_3d_{sl}", 0.0, 2.0, -5.0, 5.0),
                (f"a2_3d_{sl}", 0.0, 50.0, -150.0, 150.0),
            ]:
                pnames.append(nm)
                p_mean[nm] = mu
                p_sig[nm] = sig
                lo.append(l_b)
                hi.append(u_b)

        return pnames, p_mean, p_sig, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)

    def predict_vector(self, pdict: dict[str, float]) -> np.ndarray:
        """Predict concatenated 3D P_ell(k) vector across all blocks (JIT-accelerated)."""
        om = float(pdict["omega_m"])
        s8 = float(pdict["S_8"])
        out_parts: list[np.ndarray] = []

        for b, jit_fn in zip(self.blocks, self._jit_block_fns):
            sl = b.slice_name
            loop_table, alpha_par, alpha_perp = self._get_loop_and_ap(om, s8, sl)
            vec_b = jit_fn(
                loop_table,
                jnp.asarray(float(pdict[f"b1_3d_{b.block_id}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"b2_3d_{sl}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"c0_3d_{sl}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"c2_3d_{sl}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"a0_3d_{sl}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"a2_3d_{sl}"]), dtype=jnp.float64),
                jnp.asarray(float(pdict[f"sr_3d_{b.block_id}"]), dtype=jnp.float64),
                jnp.asarray(alpha_par, dtype=jnp.float64),
                jnp.asarray(alpha_perp, dtype=jnp.float64),
            )
            out_parts.append(np.asarray(vec_b, dtype=np.float64))
        return np.concatenate(out_parts)

    def predict_fiducial_nuis(self, omega_m: float, S_8: float) -> np.ndarray:
        """Predict 3D vector at fixed data-independent nominal nuisances (for atomic blinding)."""
        _, p_mean, _, _, _ = self.build_param_spec()
        p = dict(p_mean)
        p["omega_m"] = float(omega_m)
        p["S_8"] = float(S_8)
        return self.predict_vector(p)

    def block_diag_cov_inv(self) -> np.ndarray:
        """Assemble block-diagonal inverse covariance across all 3D blocks."""
        n_tot = sum(len(b.y_raw) for b in self.blocks)
        C_inv = np.zeros((n_tot, n_tot), dtype=np.float64)
        off = 0
        for b in self.blocks:
            m = len(b.y_raw)
            C_inv[off : off + m, off : off + m] = b.cov_inv
            off += m
        return C_inv

    def raw_data_vector(self) -> np.ndarray:
        return np.concatenate([b.y_raw for b in self.blocks])


def run_gn_and_whitened_mcmc(
    y_obs: np.ndarray,
    C_inv: np.ndarray,
    predict_fn,
    pnames: list[str],
    p_mean: dict[str, float],
    p_sig: dict[str, float],
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
    n_gn: int = 4,
    init_center: dict[str, float] | None = None,
    n_steps: int = 40000,
    check_nl_samples: int = 8,
    split_blocks: tuple[int, Any, Any, set[str], set[str]] | None = None,
    precomp_2d_jac: np.ndarray | None = None,
    refresh_2d_jac_final: bool = False,
) -> dict[str, Any]:
    """Converged nonlinear Gauss-Newton MAP + exact Jacobian + whitened MCMC (rhat < 1.01).

    If `split_blocks = (n_2d, pred_2d, pred_3d, pset_2d, pset_3d)` is provided, computes the
    exact block-sparse Jacobian without evaluating 2D for 3D-only nuisances or 3D for 2D-only nuisances.
    If `precomp_2d_jac` (shape `(n_2d, n_p2d)`) is also supplied, reuses it during GN iterations
    and optionally refreshes it once at the converged MAP (`refresh_2d_jac_final=True`), while
    always evaluating exact nonlinear `predict_fn` for residuals and objective!
    """
    pmean_vec = np.array([p_mean[p] for p in pnames], dtype=np.float64)
    prior_iv = np.array([1.0 / (p_sig[p] ** 2) for p in pnames], dtype=np.float64)

    center = dict(p_mean)
    if init_center is not None:
        for k in pnames:
            if k in init_center:
                center[k] = float(np.clip(init_center[k], lo[pnames.index(k)] + 1e-5, hi[pnames.index(k)] - 1e-5))

    def _compute_jacobian(cdict: dict[str, float], use_precomp_2d: bool = True) -> tuple[np.ndarray, np.ndarray]:
        t0_v = predict_fn(cdict)
        J = np.zeros((len(y_obs), len(pnames)), dtype=np.float64)
        if split_blocks is not None and precomp_2d_jac is not None and use_precomp_2d:
            n_2d = split_blocks[0]
            n_p2d = precomp_2d_jac.shape[1]
            J[:n_2d, :n_p2d] = precomp_2d_jac
        for idx, p in enumerate(pnames):
            if p in ("omega_m", "S_8"):
                step = 0.005
            elif p.startswith("c0_3d_") or p.startswith("c2_3d_") or p.startswith("a2_3d_"):
                step = 1.0
            elif p.startswith("sr_3d_"):
                step = 0.5
            else:
                step = 0.02
            p_hi, p_lo = dict(cdict), dict(cdict)
            p_hi[p] = min(cdict[p] + step, float(hi[idx]))
            p_lo[p] = max(cdict[p] - step, float(lo[idx]))
            dp = p_hi[p] - p_lo[p]
            if split_blocks is not None:
                n_2d, fn_2d, fn_3d, pset_2d, pset_3d = split_blocks
                if p in pset_2d and not (precomp_2d_jac is not None and use_precomp_2d):
                    J[:n_2d, idx] = (fn_2d(p_hi) - fn_2d(p_lo)) / dp
                if p in pset_3d:
                    J[n_2d:, idx] = (fn_3d(p_hi) - fn_3d(p_lo)) / dp
            else:
                J[:, idx] = (predict_fn(p_hi) - predict_fn(p_lo)) / dp
        return t0_v, J

    def _obj(cdict: dict[str, float]) -> tuple[float, float, np.ndarray]:
        tv = predict_fn(cdict)
        r = y_obs - tv
        chi2_d = float(r @ C_inv @ r)
        th = np.array([cdict[p] for p in pnames], dtype=np.float64)
        chi2_p = float(np.sum(prior_iv * (th - pmean_vec) ** 2))
        return chi2_d + chi2_p, chi2_d, tv

    t0_k, J_k = _compute_jacobian(center, use_precomp_2d=True)
    for it in range(max(n_gn, 1)):
        obj0, chi2_0, _ = _obj(center)
        r0 = y_obs - t0_k
        th_c = np.array([center[p] for p in pnames], dtype=np.float64)
        F_tot = J_k.T @ C_inv @ J_k + np.diag(prior_iv)
        rhs = J_k.T @ C_inv @ r0 + prior_iv * (pmean_vec - th_c)
        # Correlation-scaled Levenberg-Marquardt for guaranteed descent across mixed parameter scales
        s_scale = 1.0 / np.sqrt(np.maximum(np.diag(F_tot), 1e-12))
        F_norm = (F_tot * s_scale[:, None]) * s_scale[None, :]
        F_norm = 0.5 * (F_norm + F_norm.T)
        rhs_norm = s_scale * rhs
        accepted = False
        for damp in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
            F_d = F_norm + damp * np.eye(len(pnames))
            dth = s_scale * np.linalg.solve(F_d, rhs_norm)
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                cand = dict(zip(pnames, np.clip(th_c + alpha * dth, lo + 1e-6, hi - 1e-6)))
                obj_c, _, _ = _obj(cand)
                if obj_c <= obj0 - 1e-6:
                    center = cand
                    accepted = True
                    break
            if accepted:
                break
        is_last = (it == max(n_gn, 1) - 1)
        t0_k, J_k = _compute_jacobian(center, use_precomp_2d=not (is_last and refresh_2d_jac_final))
        obj_new, _, _ = _obj(center)
        if (not accepted) or (abs(obj0 - obj_new) < 1e-2 and it >= 1):
            if refresh_2d_jac_final and precomp_2d_jac is not None and not is_last:
                t0_k, J_k = _compute_jacobian(center, use_precomp_2d=False)
            break

    r_ex = y_obs - t0_k
    chi2_ex = float(r_ex @ C_inv @ r_ex)
    th_c = np.array([center[p] for p in pnames], dtype=np.float64)
    F_data = J_k.T @ C_inv @ J_k
    F_tot = F_data + np.diag(prior_iv)
    P_cov = np.linalg.inv(F_tot)
    n_eff = float(np.trace(P_cov @ F_data))
    dof_eff = float(len(y_obs) - n_eff)

    chain = run_whitened_mcmc(
        y_obs, t0_k, J_k, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
        n_steps=n_steps, n_walkers=8,
    )
    if float(chain["rhat_max"]) >= 1.0095:
        chain = run_whitened_mcmc(
            y_obs, t0_k, J_k, C_inv, th_c, pmean_vec, prior_iv, lo, hi, P_cov, rng,
            n_steps=n_steps * 2, n_walkers=8,
        )

    # Nonlinear surrogate check: compare exact nonlinear chi2 vs linearized chi2 at posterior draws
    nl_max_diff = 0.0
    nl_med_diff = 0.0
    if check_nl_samples > 0:
        samples = chain["samples"]
        idx_chk = rng.choice(len(samples), size=min(check_nl_samples, len(samples)), replace=False)
        diffs = []
        for ii in idx_chk:
            th_s = samples[ii]
            p_s = dict(zip(pnames, th_s))
            r_nl = y_obs - predict_fn(p_s)
            r_lin = y_obs - (t0_k + J_k @ (th_s - th_c))
            c_nl = float(r_nl @ C_inv @ r_nl)
            c_lin = float(r_lin @ C_inv @ r_lin)
            diffs.append(abs(c_nl - c_lin))
        nl_max_diff = float(np.max(diffs))
        nl_med_diff = float(np.median(diffs))

    return {
        "pnames": pnames,
        "center": center,
        "mean": chain["mean"],
        "std": chain["std"],
        "samples": chain["samples"],
        "rhat_max": float(chain["rhat_max"]),
        "chi2_map": chi2_ex,
        "n_pts": int(len(y_obs)),
        "n_eff": n_eff,
        "dof_eff": dof_eff,
        "rchi2": chi2_ex / max(dof_eff, 1.0),
        "pte": float(chi2_dist.sf(chi2_ex, max(dof_eff, 1.0))),
        "P_cov": P_cov,
        "J_k": J_k,
        "nl_check_med_dchi2": nl_med_diff,
        "nl_check_max_dchi2": nl_max_diff,
    }


def _build_2d_setup(cfg: dict) -> dict[str, Any]:
    """Load real blinded frostz (tier2_recommended) + LSx 3x2pt engines, data, masks, and covariance."""
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    stamp_fr = json.loads((DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_lsx)
    require_blind_stamp(stamp_fr)
    if stamp_lsx["BLIND_SHA256"] != stamp_fr["BLIND_SHA256"]:
        raise RuntimeError("Blind SHA256 mismatch between LSx and frostz blinded 3x2pt products.")

    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    df = np.load(DATA_DIR / "unions_3x2pt_frostz_w6_b5b_rec_blinded.npz")
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_fr = {k: np.asarray(df[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")

    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])
    fid = cfg["fiducial_cosmology"]

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, fid["omega_m"], fid["S_8"],
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)

    # Non-double-counted mask: DROP all 2D w_lsx(theta) (L2-L5 overlap 3D 0.15-0.55; L1 is z<0.15 excluded)
    masks_lsx_no_w = {
        "xi_p": masks_lsx["xi_p"].copy(),
        "xi_m": masks_lsx["xi_m"].copy(),
        "gt": masks_lsx["gt"].copy(),
        "w": np.zeros_like(masks_lsx["w"], dtype=bool),
    }

    return {
        "stamp": stamp_fr,
        "eng_lsx": eng_lsx,
        "eng_fr": eng_fr,
        "dv_lsx": dv_lsx,
        "dv_fr": dv_fr,
        "cov_14": cov_14,
        "masks_lsx_with_w": masks_lsx,
        "masks_lsx_no_w": masks_lsx_no_w,
        "masks_fr": masks_fr,
    }


def _make_2d_predictor(
    eng_lsx: ThreeByTwoEngine,
    eng_fr: ThreeByTwoEngine,
    keep_2d: np.ndarray,
):
    """Return predictor function mapping parameter dict -> kept 2D 14-tracer data vector."""
    shared_keys = ["omega_m", "S_8", "A_IA", "log10_T_AGN"] + [f"m_{i}" for i in range(4)] + [f"dz_s_{i}" for i in range(4)]

    def _pred(pdict: dict[str, float]) -> np.ndarray:
        base = {k: pdict[k] for k in shared_keys}
        p_lsx, p_fr = dict(base), dict(base)
        for k in range(5):
            p_lsx[f"b1_{k}"] = pdict[f"b1_lsx_{k}"]
            p_lsx[f"b2_{k}"] = pdict[f"b2_lsx_{k}"]
            p_lsx[f"dz_l_{k}"] = pdict[f"dz_lsx_{k}"]
            p_fr[f"b1_{k}"] = pdict[f"b1_fr_{k}"]
            p_fr[f"b2_{k}"] = pdict[f"b2_fr_{k}"]
            p_fr[f"dz_l_{k}"] = pdict[f"dz_fr_{k}"]
        d_lsx = _eval_engine_full(eng_lsx, p_lsx, use_eft=True, use_tatt=False)
        d_fr = _eval_engine_full(eng_fr, p_fr, use_eft=True, use_tatt=False)
        full_vec = np.concatenate([
            d_lsx["xi_p"].reshape(-1), d_lsx["xi_m"].reshape(-1),
            d_lsx["gt"].reshape(-1), d_lsx["w"].reshape(-1),
            d_fr["gt"].reshape(-1), d_fr["w"].reshape(-1),
        ])
        return full_vec[keep_2d]

    return _pred


def _fom_s8_om(samples: np.ndarray) -> float:
    """2D Figure of Merit FoM(Omega_m, S_8) = 1 / sqrt(det(Cov(Om, S8)))."""
    c2 = np.cov(samples[:, :2].T)
    det = float(np.linalg.det(c2))
    return float(1.0 / np.sqrt(max(det, 1e-24)))


def _tension_2d(res_a: dict, res_b: dict) -> dict[str, float]:
    """Compute strictly zero-centered 1D & 2D parameter-difference tension between two independent probes."""
    mu_a = np.asarray(res_a["mean"][:2], dtype=np.float64)
    mu_b = np.asarray(res_b["mean"][:2], dtype=np.float64)
    cov_a = np.cov(res_a["samples"][:, :2].T)
    cov_b = np.cov(res_b["samples"][:, :2].T)
    diff = mu_a - mu_b
    cov_diff = cov_a + cov_b
    sd_om = float(np.sqrt(cov_diff[0, 0]))
    sd_s8 = float(np.sqrt(cov_diff[1, 1]))
    chi2_2d = float(diff @ np.linalg.solve(cov_diff, diff))
    pte_2d = float(chi2_dist.sf(chi2_2d, 2.0))
    n_sig_2d = float(np.sqrt(chi2_dist.isf(max(pte_2d, 1e-15), 1.0))) if pte_2d < 1.0 else 0.0
    return {
        "dS8": round(float(diff[1]), 5),
        "dOm": round(float(diff[0]), 5),
        "sigma_diff_S8": round(sd_s8, 4),
        "sigma_diff_Om": round(sd_om, 4),
        "dS8_sigma": round(float(diff[1] / max(sd_s8, 1e-8)), 3),
        "dOm_sigma": round(float(diff[0] / max(sd_om, 1e-8)), 3),
        "chi2_2d": round(chi2_2d, 3),
        "pte_2d": round(pte_2d, 4),
        "n_sigma_2d": round(n_sig_2d, 3),
    }


def _pack_blinded_fit(res: dict, ref_om: float, ref_s8: float, extra: dict | None = None) -> dict[str, Any]:
    """Pack strictly zero-centered blinded fit summary (ZERO absolute cosmology values!)."""
    dOm = float(res["mean"][0]) - ref_om
    dS8 = float(res["mean"][1]) - ref_s8
    sig_om = float(res["std"][0])
    sig_s8 = float(res["std"][1])
    out: dict[str, Any] = {
        "dS8": round(dS8, 5),
        "dOm": round(dOm, 5),
        "sigma_S8": round(sig_s8, 4),
        "sigma_Om": round(sig_om, 4),
        "fom_S8_Om": round(_fom_s8_om(res["samples"]), 1),
        "chi2_map": round(float(res["chi2_map"]), 2),
        "n_pts": int(res["n_pts"]),
        "n_eff": round(float(res["n_eff"]), 1),
        "dof_eff": round(float(res["dof_eff"]), 1),
        "rchi2": round(float(res["rchi2"]), 3),
        "pte": round(float(res["pte"]), 4),
        "rhat_max": round(float(res["rhat_max"]), 4),
        "nl_check_med_dchi2": round(float(res["nl_check_med_dchi2"]), 3),
        "nl_check_max_dchi2": round(float(res["nl_check_max_dchi2"]), 3),
    }
    if extra:
        out.update(extra)
    return out


def run_mock_verification(cfg: dict, rng: np.random.Generator, t0: float) -> dict[str, Any]:
    """Modeller gate: certify theory-as-data (chi2 ~ 0) and throwaway-blind invariance."""
    log("=== STAGE 0: Mock / Theory-as-Data & Blinding Invariance Verification ===", t0)
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])

    # Load 2D engines & covariance (NO real data read!)
    w6_meta = json.loads((DATA_DIR / "wave6_bstar_splits_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, nz_deep, dz_tot_sigs, _ = load_frostz_nz_variant("som_deep")
    area_cs = float(cfg["survey"]["area_tomo_deg2"])
    area_fr = float(w6_meta["variants"]["b5b_rec"]["area_eff_deg2"])
    n_fr = list(w6_meta["variants"]["b5b_rec"]["n_bar_arcmin2"])

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.nz_l = nz_deep
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    cov_14 = compute_joint_14tracer_covariance(
        eng_lsx, eng_fr, om_fid, s8_fid,
        np.asarray(eng_lsx.lens_meta["b1_fid"], dtype=np.float64),
        np.asarray(eng_fr.lens_meta["b1_fid"], dtype=np.float64),
        area_cs=area_cs, area_lsx=area_cs, area_fr=area_fr,
        n_fr_arcmin2=n_fr, include_ssc=True, include_cng=True,
    )["cov_total"]

    masks_lsx = build_custom_scale_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_fr = build_custom_scale_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, 8.0, 6.0, 100.0)
    masks_lsx_no_w = {**masks_lsx, "w": np.zeros_like(masks_lsx["w"], dtype=bool)}

    keep_2d = np.concatenate([
        make_keep_flat(masks_lsx_no_w),
        masks_fr["gt"].reshape(-1),
        masks_fr["w"].reshape(-1),
    ])
    C_inv_2d, _, _ = lw_regularize_cov_inv(cov_14[np.ix_(keep_2d, keep_2d)], lam=0.02)

    # 3D model (3-tier stratified, k_max=0.20)
    blocks_3d = load_lsx3d_blocks(stratified=True, k_max=0.20)
    mod_3d = LSx3DForwardModel(blocks_3d, cfg, photoz_model="lorentzian")
    C_inv_3d = mod_3d.block_diag_cov_inv()

    # Build noiseless theory-as-data at (om_fid, s8_fid)
    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_joint_param_spec(eng_lsx, eng_fr, cfg, use_eft=True, use_tatt=False)
    pnames_3d_nuis, pmean_3d_nuis, psig_3d_nuis, lo_3d_nuis, hi_3d_nuis = mod_3d.build_param_spec()

    pred_2d = _make_2d_predictor(eng_lsx, eng_fr, keep_2d)
    y_2d_true = pred_2d(pmean_2d)
    y_3d_true = mod_3d.predict_fiducial_nuis(om_fid, s8_fid)

    # Apply throwaway blind shift (dOm = +0.05, dS8 = -0.04) to BOTH 2D and 3D
    throwaway = (om_fid + 0.05, s8_fid - 0.04)
    dv_lsx_raw = _eval_engine_full(eng_lsx, {**pmean_2d, **{f"b1_{k}": pmean_2d[f"b1_lsx_{k}"] for k in range(5)}, **{f"b2_{k}": 0.0 for k in range(5)}, **{f"dz_l_{k}": 0.0 for k in range(5)}})
    dv_fr_raw = _eval_engine_full(eng_fr, {**pmean_2d, **{f"b1_{k}": pmean_2d[f"b1_fr_{k}"] for k in range(5)}, **{f"b2_{k}": 0.0 for k in range(5)}, **{f"dz_l_{k}": 0.0 for k in range(5)}})
    dv_lsx_b, st_2d = apply_blind_atomic(dv_lsx_raw, eng_lsx, masks_lsx, throwaway_point=throwaway)
    dv_fr_b, _ = apply_blind_atomic(dv_fr_raw, eng_fr, masks_fr, throwaway_point=throwaway)
    y_2d_b = np.concatenate([
        dv_lsx_b["xi_p"].reshape(-1), dv_lsx_b["xi_m"].reshape(-1),
        dv_lsx_b["gt"].reshape(-1), dv_lsx_b["w"].reshape(-1),
        dv_fr_b["gt"].reshape(-1), dv_fr_b["w"].reshape(-1),
    ])[keep_2d]
    y_3d_b, st_3d = apply_blind_3d_consistent(
        y_3d_true, mod_3d.predict_fiducial_nuis, om_fid, s8_fid, throwaway_point=throwaway
    )
    require_blind_stamp(st_2d)
    require_blind_stamp(st_3d)

    # Fit 3D alone, 2D alone, and Joint on throwaway-blinded noiseless mock
    pnames_3d = ["omega_m", "S_8"] + pnames_3d_nuis
    pmean_3d = {"omega_m": om_fid, "S_8": s8_fid, **pmean_3d_nuis}
    psig_3d = {"omega_m": 0.5, "S_8": 0.5, **psig_3d_nuis}
    lo_3d = np.concatenate([[0.15, 0.50], lo_3d_nuis])
    hi_3d = np.concatenate([[0.55, 1.15], hi_3d_nuis])

    res_3d_m = run_gn_and_whitened_mcmc(y_3d_b, C_inv_3d, mod_3d.predict_vector, pnames_3d, pmean_3d, psig_3d, lo_3d, hi_3d, rng, n_gn=4, n_steps=24000, check_nl_samples=4)
    log(f"  [mock 3D   ] chi2={res_3d_m['chi2_map']:.4f} sig(S8)={res_3d_m['std'][1]:.4f} sig(Om)={res_3d_m['std'][0]:.4f}", t0)
    res_2d_m = run_gn_and_whitened_mcmc(y_2d_b, C_inv_2d, pred_2d, pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, rng, n_gn=2, n_steps=24000, check_nl_samples=4)
    log(f"  [mock 2D   ] chi2={res_2d_m['chi2_map']:.4f} sig(S8)={res_2d_m['std'][1]:.4f} sig(Om)={res_2d_m['std'][0]:.4f}", t0)

    # Joint mock fit (reusing converged 2D Jacobian from res_2d_m)
    pnames_j = pnames_2d + pnames_3d_nuis
    pmean_j = {**pmean_2d, **pmean_3d_nuis}
    psig_j = {**psig_2d, **psig_3d_nuis}
    lo_j = np.concatenate([lo_2d, lo_3d_nuis])
    hi_j = np.concatenate([hi_2d, hi_3d_nuis])
    y_j_b = np.concatenate([y_2d_b, y_3d_b])
    C_inv_j = np.zeros((len(y_j_b), len(y_j_b)), dtype=np.float64)
    C_inv_j[: len(y_2d_b), : len(y_2d_b)] = C_inv_2d
    C_inv_j[len(y_2d_b) :, len(y_2d_b) :] = C_inv_3d

    def pred_j(pdict: dict[str, float]) -> np.ndarray:
        return np.concatenate([pred_2d(pdict), mod_3d.predict_vector(pdict)])

    split_m = (len(y_2d_b), pred_2d, mod_3d.predict_vector, set(pnames_2d), {"omega_m", "S_8"} | set(pnames_3d_nuis))
    s8_2d_c = float(res_2d_m["center"]["S_8"]) / np.sqrt(float(res_2d_m["center"]["omega_m"]) / 0.3)
    s8_3d_c = float(res_3d_m["center"]["S_8"]) / np.sqrt(float(res_3d_m["center"]["omega_m"]) / 0.3)
    b1_ratio = s8_3d_c / max(s8_2d_c, 1e-6)
    init_jm = {
        **res_2d_m["center"],
        **{
            k: (res_3d_m["center"][k] * b1_ratio if k.startswith("b1_3d_") else res_3d_m["center"][k])
            for k in pnames_3d_nuis
        },
    }
    res_j_m = run_gn_and_whitened_mcmc(
        y_j_b, C_inv_j, pred_j, pnames_j, pmean_j, psig_j, lo_j, hi_j, rng,
        n_gn=3, init_center=init_jm, n_steps=24000, check_nl_samples=4,
        split_blocks=split_m, precomp_2d_jac=res_2d_m["J_k"], refresh_2d_jac_final=False,
    )

    tens_m = _tension_2d(res_3d_m, res_2d_m)
    dchi2_add = float(res_j_m["chi2_map"] - res_2d_m["chi2_map"] - res_3d_m["chi2_map"])
    mock_out = {
        "throwaway_shift": {"dOm": 0.05, "dS8": -0.04},
        "blinding_mode_3d": "w_consistent_s8_shift_om_invariant",
        "chi2_3d_mock": round(float(res_3d_m["chi2_map"]), 4),
        "chi2_2d_mock": round(float(res_2d_m["chi2_map"]), 4),
        "chi2_joint_mock": round(float(res_j_m["chi2_map"]), 4),
        "dchi2_joint_minus_sum": round(dchi2_add, 4),
        "tension_3d_vs_2d_mock": tens_m,
        "sigma_S8_2d_mock": round(float(res_2d_m["std"][1]), 4),
        "sigma_Om_2d_mock": round(float(res_2d_m["std"][0]), 4),
        "sigma_S8_3d_mock": round(float(res_3d_m["std"][1]), 4),
        "sigma_Om_3d_mock": round(float(res_3d_m["std"][0]), 4),
        "sigma_S8_joint_mock": round(float(res_j_m["std"][1]), 4),
        "sigma_Om_joint_mock": round(float(res_j_m["std"][0]), 4),
        "fom_gain_mock": round(_fom_s8_om(res_j_m["samples"]) / _fom_s8_om(res_2d_m["samples"]), 3),
        "rhat_joint_mock": round(float(res_j_m["rhat_max"]), 4),
        "pass": (
            res_3d_m["chi2_map"] < 1.0
            and abs(dchi2_add) < 15.0
            and abs(tens_m["dS8_sigma"]) < 0.25
            and abs(tens_m["dOm_sigma"]) < 0.25
            and res_j_m["rhat_max"] < 1.01
        ),
    }
    log(
        f"  [MOCK PASS={mock_out['pass']}] chi2_j={mock_out['chi2_joint_mock']:.4f} "
        f"3D-2D tension=({tens_m['dS8_sigma']:+.3f}s S8, {tens_m['dOm_sigma']:+.3f}s Om) "
        f"sig(S8): {mock_out['sigma_S8_2d_mock']}->{mock_out['sigma_S8_joint_mock']} "
        f"sig(Om): {mock_out['sigma_Om_2d_mock']}->{mock_out['sigma_Om_joint_mock']} "
        f"FoM gain={mock_out['fom_gain_mock']:.2f}x",
        t0,
    )
    return mock_out


def run_real_blinded_suite(cfg: dict, rng: np.random.Generator, t0: float, mock_res: dict | None = None) -> dict[str, Any]:
    """Run strictly blinded real-data 3D P_ell(k), 3x2pt, and Joint 3D+3x2pt validation suite."""
    log("=== STAGE 1: Loading Strictly Blinded UNIONS 3x2pt (frostz + LSx gamma_t) ===", t0)
    fid = cfg["fiducial_cosmology"]
    om_fid, s8_fid = float(fid["omega_m"]), float(fid["S_8"])
    s2d = _build_2d_setup(cfg)
    eng_lsx, eng_fr = s2d["eng_lsx"], s2d["eng_fr"]
    dv_lsx, dv_fr = s2d["dv_lsx"], s2d["dv_fr"]
    cov_14 = s2d["cov_14"]
    stamp_2d = s2d["stamp"]

    y_14_full = np.concatenate([
        dv_lsx["xi_p"].reshape(-1), dv_lsx["xi_m"].reshape(-1),
        dv_lsx["gt"].reshape(-1), dv_lsx["w"].reshape(-1),
        dv_fr["gt"].reshape(-1), dv_fr["w"].reshape(-1),
    ])

    # Non-double-counted 2D vector: frostz 5-band 3x2pt + LSx gamma_t (w_lsx dropped!)
    keep_2d_now = np.concatenate([
        make_keep_flat(s2d["masks_lsx_no_w"]),
        s2d["masks_fr"]["gt"].reshape(-1),
        s2d["masks_fr"]["w"].reshape(-1),
    ])
    y_2d_now = y_14_full[keep_2d_now]
    C_inv_2d_now, min_eig_2d, cond_2d = lw_regularize_cov_inv(cov_14[np.ix_(keep_2d_now, keep_2d_now)], lam=0.02)
    pred_2d_now = _make_2d_predictor(eng_lsx, eng_fr, keep_2d_now)

    # Full 14-tracer 2D vector (with w_lsx, for Wave 6 reference comparison)
    keep_2d_14 = np.concatenate([
        make_keep_flat(s2d["masks_lsx_with_w"]),
        s2d["masks_fr"]["gt"].reshape(-1),
        s2d["masks_fr"]["w"].reshape(-1),
    ])
    y_2d_14 = y_14_full[keep_2d_14]
    C_inv_2d_14, _, cond_14 = lw_regularize_cov_inv(cov_14[np.ix_(keep_2d_14, keep_2d_14)], lam=0.02)
    pred_2d_14 = _make_2d_predictor(eng_lsx, eng_fr, keep_2d_14)

    pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d = build_joint_param_spec(eng_lsx, eng_fr, cfg, use_eft=True, use_tatt=False)

    log("  Fitting UNIONS 3x2pt (frostz 5-band + LSx gamma_t, w_lsx dropped)...", t0)
    res_2d_now = run_gn_and_whitened_mcmc(
        y_2d_now, C_inv_2d_now, pred_2d_now, pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, rng,
        n_gn=3, n_steps=40000, check_nl_samples=8,
    )
    J_2d_base = res_2d_now["J_k"]
    log(
        f"  [3x2pt no w_lsx] rchi2={res_2d_now['rchi2']:.3f} (p={res_2d_now['pte']:.4f}) "
        f"sig(S8)={res_2d_now['std'][1]:.4f} sig(Om)={res_2d_now['std'][0]:.4f} rhat={res_2d_now['rhat_max']:.4f}",
        t0,
    )

    log("  Fitting 14-tracer 2D (frostz + LSx with w_lsx, Wave 6 reference)...", t0)
    res_2d_14 = run_gn_and_whitened_mcmc(
        y_2d_14, C_inv_2d_14, pred_2d_14, pnames_2d, pmean_2d, psig_2d, lo_2d, hi_2d, rng,
        n_gn=2, init_center=res_2d_now["center"], n_steps=40000, check_nl_samples=8,
    )
    log(
        f"  [14-tr 2D ref  ] rchi2={res_2d_14['rchi2']:.3f} (p={res_2d_14['pte']:.4f}) "
        f"sig(S8)={res_2d_14['std'][1]:.4f} sig(Om)={res_2d_14['std'][0]:.4f} rhat={res_2d_14['rhat_max']:.4f}",
        t0,
    )

    # Helper to run a 3D-alone + Joint 3D+3x2pt pair for a given 3D configuration
    def _run_3d_and_joint(
        label: str,
        stratified: bool = True,
        slices: tuple[str, ...] = ("z1_mid", "z2_high"),
        weight_tag: str = "r2",
        photoz_model: str = "lorentzian",
        k_max: float = 0.20,
        run_3d_alone: bool = True,
        refresh_2d_final: bool = False,
        j2d_ref: np.ndarray | None = None,
    ) -> tuple[dict | None, dict, dict[str, str]]:
        blocks = load_lsx3d_blocks(
            stratified=stratified, slices=slices, weight_tag=weight_tag, k_min=0.02, k_max=k_max,
        )
        mod_3d = LSx3DForwardModel(blocks, cfg, photoz_model=photoz_model)
        C_inv_3d = mod_3d.block_diag_cov_inv()
        # HARD BLINDING WALL: apply identical sealed UNIONS blind shift atomically in memory
        y_3d_b, stamp_3d = apply_blind_3d_consistent(
            mod_3d.raw_data_vector(), mod_3d.predict_fiducial_nuis, om_fid, s8_fid
        )
        require_blind_stamp(stamp_3d)
        if stamp_3d["BLIND_SHA256"] != stamp_2d["BLIND_SHA256"]:
            raise RuntimeError("Blind SHA256 mismatch between 3D and 3x2pt!")

        pnames_3d_nuis, pmean_3d_nuis, psig_3d_nuis, lo_3d_nuis, hi_3d_nuis = mod_3d.build_param_spec()
        res_3d = None
        init_3d_center = None
        if run_3d_alone:
            pnames_3d = ["omega_m", "S_8"] + pnames_3d_nuis
            pmean_3d = {"omega_m": om_fid, "S_8": s8_fid, **pmean_3d_nuis}
            psig_3d = {"omega_m": 0.5, "S_8": 0.5, **psig_3d_nuis}
            lo_3d = np.concatenate([[0.15, 0.50], lo_3d_nuis])
            hi_3d = np.concatenate([[0.55, 1.15], hi_3d_nuis])
            res_3d = run_gn_and_whitened_mcmc(
                y_3d_b, C_inv_3d, mod_3d.predict_vector, pnames_3d, pmean_3d, psig_3d, lo_3d, hi_3d, rng,
                n_gn=6, n_steps=40000, check_nl_samples=10,
            )
            init_3d_center = res_3d["center"]
            log(
                f"  [3D {label:16s}] rchi2={res_3d['rchi2']:.3f} (p={res_3d['pte']:.4f}) "
                f"sig(S8)={res_3d['std'][1]:.4f} sig(Om)={res_3d['std'][0]:.4f} rhat={res_3d['rhat_max']:.4f} "
                f"nl_dchi2={res_3d['nl_check_med_dchi2']:.2f}",
                t0,
            )

        # Joint 3D + 3x2pt (non-double-counted!)
        pnames_j = pnames_2d + pnames_3d_nuis
        pmean_j = {**pmean_2d, **pmean_3d_nuis}
        psig_j = {**psig_2d, **psig_3d_nuis}
        lo_j = np.concatenate([lo_2d, lo_3d_nuis])
        hi_j = np.concatenate([hi_2d, hi_3d_nuis])
        y_j = np.concatenate([y_2d_now, y_3d_b])
        C_inv_j = np.zeros((len(y_j), len(y_j)), dtype=np.float64)
        C_inv_j[: len(y_2d_now), : len(y_2d_now)] = C_inv_2d_now
        C_inv_j[len(y_2d_now) :, len(y_2d_now) :] = C_inv_3d

        def pred_j(pdict: dict[str, float]) -> np.ndarray:
            return np.concatenate([pred_2d_now(pdict), mod_3d.predict_vector(pdict)])

        init_j = dict(res_2d_now["center"])
        if init_3d_center is not None:
            s8_2d_c = float(res_2d_now["center"]["S_8"]) / np.sqrt(float(res_2d_now["center"]["omega_m"]) / 0.3)
            s8_3d_c = float(init_3d_center["S_8"]) / np.sqrt(float(init_3d_center["omega_m"]) / 0.3)
            b1_ratio = s8_3d_c / max(s8_2d_c, 1e-6)
            for k in pnames_3d_nuis:
                init_j[k] = init_3d_center[k] * b1_ratio if k.startswith("b1_3d_") else init_3d_center[k]

        split_j = (len(y_2d_now), pred_2d_now, mod_3d.predict_vector, set(pnames_2d), {"omega_m", "S_8"} | set(pnames_3d_nuis))
        res_j = run_gn_and_whitened_mcmc(
            y_j, C_inv_j, pred_j, pnames_j, pmean_j, psig_j, lo_j, hi_j, rng,
            n_gn=4, init_center=init_j, n_steps=40000, check_nl_samples=8,
            split_blocks=split_j,
            precomp_2d_jac=J_2d_base if j2d_ref is None else j2d_ref,
            refresh_2d_jac_final=refresh_2d_final,
        )
        log(
            f"  [JT {label:16s}] rchi2={res_j['rchi2']:.3f} (p={res_j['pte']:.4f}) "
            f"sig(S8)={res_j['std'][1]:.4f} sig(Om)={res_j['std'][0]:.4f} rhat={res_j['rhat_max']:.4f} "
            f"nl_dchi2={res_j['nl_check_med_dchi2']:.2f}",
            t0,
        )
        return res_3d, res_j, stamp_3d

    log("=== STAGE 2: Core Blinded LSx 3D + Joint 3D+3x2pt Fits ===", t0)
    r3d_fid, rj_fid, stamp_3d = _run_3d_and_joint("spx3_k020_lor", stratified=True, k_max=0.20, photoz_model="lorentzian", weight_tag="r2", refresh_2d_final=True)
    # Reuse converged exact 2D Jacobian at Joint fiducial MAP for sensitivity variants!
    J_2d_jt = rj_fid["J_k"][: len(y_2d_now), : len(pnames_2d)]
    r3d_k15, rj_k15, _ = _run_3d_and_joint("spx3_k015_lor", stratified=True, k_max=0.15, photoz_model="lorentzian", weight_tag="r2", j2d_ref=J_2d_jt)
    r3d_uns, rj_uns, _ = _run_3d_and_joint("unstrat_k020", stratified=False, k_max=0.20, photoz_model="lorentzian", weight_tag="r2", j2d_ref=J_2d_jt)

    log("=== STAGE 3: Sensitivity Suite (w_cv, Gaussian kernel, z-slice LOO) ===", t0)
    _, rj_wcv, _ = _run_3d_and_joint("spx3_k020_wcv", stratified=True, k_max=0.20, photoz_model="lorentzian", weight_tag="w_cv", run_3d_alone=False, j2d_ref=J_2d_jt)
    _, rj_gau, _ = _run_3d_and_joint("spx3_k020_gau", stratified=True, k_max=0.20, photoz_model="gaussian", weight_tag="r2", run_3d_alone=False, j2d_ref=J_2d_jt)
    _, rj_z1, _ = _run_3d_and_joint("spx3_z1_only", stratified=True, slices=("z1_mid",), k_max=0.20, photoz_model="lorentzian", weight_tag="r2", run_3d_alone=False, j2d_ref=J_2d_jt)
    _, rj_z2, _ = _run_3d_and_joint("spx3_z2_only", stratified=True, slices=("z2_high",), k_max=0.20, photoz_model="lorentzian", weight_tag="r2", run_3d_alone=False, j2d_ref=J_2d_jt)

    # Reference point for ALL zero-centered shifts: Blinded Joint Fiducial (spx3, k_max=0.20, Lorentzian)
    ref_om = float(rj_fid["mean"][0])
    ref_s8 = float(rj_fid["mean"][1])

    # Internal consistency: 3D alone vs 3x2pt alone
    tens_fid = _tension_2d(r3d_fid, res_2d_now)
    tens_k15 = _tension_2d(r3d_k15, res_2d_now)
    tens_uns = _tension_2d(r3d_uns, res_2d_now)

    # Precision gains vs 3x2pt alone
    fom_2d = _fom_s8_om(res_2d_now["samples"])
    fom_14 = _fom_s8_om(res_2d_14["samples"])
    fom_3d = _fom_s8_om(r3d_fid["samples"])
    fom_jt = _fom_s8_om(rj_fid["samples"])
    precision_gains = {
        "gain_sigma_S8_vs_3x2pt": round(float(res_2d_now["std"][1] / rj_fid["std"][1]), 3),
        "gain_sigma_Om_vs_3x2pt": round(float(res_2d_now["std"][0] / rj_fid["std"][0]), 3),
        "fom_ratio_vs_3x2pt": round(float(fom_jt / fom_2d), 3),
        "gain_sigma_S8_vs_14tr2d": round(float(res_2d_14["std"][1] / rj_fid["std"][1]), 3),
        "gain_sigma_Om_vs_14tr2d": round(float(res_2d_14["std"][0] / rj_fid["std"][0]), 3),
        "fom_ratio_vs_14tr2d": round(float(fom_jt / fom_14), 3),
        "fom_3d_alone": round(fom_3d, 1),
        "fom_3x2pt_no_wlsx": round(fom_2d, 1),
        "fom_14tr_2d": round(fom_14, 1),
        "fom_joint_fid": round(fom_jt, 1),
        "wave5_mock_forecast_ref": WAVE5_MOCK_FORECAST_REF,
    }

    log(
        f"  [COMPATIBILITY spx3 k<=0.20] 3D - 3x2pt: dS8/sig={tens_fid['dS8_sigma']:+.2f}s, "
        f"dOm/sig={tens_fid['dOm_sigma']:+.2f}s, 2D chi2={tens_fid['chi2_2d']:.2f} (PTE={tens_fid['pte_2d']:.3f})",
        t0,
    )
    log(
        f"  [PRECISION GAIN vs 3x2pt   ] sig(S8) {precision_gains['gain_sigma_S8_vs_3x2pt']:.2f}x, "
        f"sig(Om) {precision_gains['gain_sigma_Om_vs_3x2pt']:.2f}x, FoM {precision_gains['fom_ratio_vs_3x2pt']:.2f}x "
        f"(Wave 5 mock forecast: {WAVE5_MOCK_FORECAST_REF['gain_sigma_S8']:.2f}x S8, "
        f"{WAVE5_MOCK_FORECAST_REF['gain_sigma_Om']:.2f}x Om, {WAVE5_MOCK_FORECAST_REF['fom_ratio_vs_3x2pt']:.2f}x FoM)",
        t0,
    )

    # Save strictly zero-centered 2D (dOm, dS8) chains for figures (centered at joint fiducial!)
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    chain_bundle: dict[str, np.ndarray] = {}
    for cname, r_obj in [
        ("joint_fid", rj_fid),
        ("3x2pt_no_wlsx", res_2d_now),
        ("14tr_2d_ref", res_2d_14),
        ("lsx3d_spx3_k020", r3d_fid),
        ("lsx3d_spx3_k015", r3d_k15),
        ("lsx3d_unstrat_k020", r3d_uns),
        ("joint_spx3_k015", rj_k15),
        ("joint_unstrat_k020", rj_uns),
        ("joint_spx3_wcv", rj_wcv),
        ("joint_spx3_gauss", rj_gau),
        ("joint_z1_only", rj_z1),
        ("joint_z2_only", rj_z2),
    ]:
        s2 = np.asarray(r_obj["samples"][:, :2], dtype=np.float64).copy()
        s2[:, 0] -= ref_om
        s2[:, 1] -= ref_s8
        chain_bundle[f"{cname}_dOm_dS8"] = s2
    # Enforce strict zero-centering on joint_fid (< 1e-12)
    assert abs(float(np.mean(chain_bundle["joint_fid_dOm_dS8"][:, 0]))) < 1e-12
    assert abs(float(np.mean(chain_bundle["joint_fid_dOm_dS8"][:, 1]))) < 1e-12

    chain_path = CHAIN_DIR / "wave7_lsx3d_joint_chains_zero_centered.npz"
    np.savez_compressed(
        chain_path,
        **chain_bundle,
        BLIND_ID=np.array(stamp_3d["BLIND_ID"]),
        BLIND_SHA256=np.array(stamp_3d["BLIND_SHA256"]),
        BLIND_MODE=np.array(stamp_3d["BLIND_MODE"]),
    )

    # Assemble strictly zero-centered summary JSON
    summary = {
        "blind_id": stamp_3d["BLIND_ID"],
        "blind_sha256": stamp_3d["BLIND_SHA256"],
        "blind_mode": stamp_3d["BLIND_MODE"],
        "reference_frame": "zero_centered_at_joint_spx3_kmax020_lorentzian",
        "cov_2d_lw_lambda": 0.02,
        "cov_2d_cond_R": round(cond_2d, 1),
        "cov_14tr_cond_R": round(cond_14, 1),
        "mock_verification": mock_res,
        "fits": {
            "joint_spx3_kmax020": _pack_blinded_fit(rj_fid, ref_om, ref_s8, {"probe": "Joint 3D (spx3, k<=0.20) + 3x2pt"}),
            "unions_3x2pt_no_wlsx": _pack_blinded_fit(res_2d_now, ref_om, ref_s8, {"probe": "UNIONS 3x2pt (frostz + LSx gt, no w_lsx)"}),
            "unions_14tr_2d_ref": _pack_blinded_fit(res_2d_14, ref_om, ref_s8, {"probe": "UNIONS 14-tr 2D (frostz + LSx w/ w_lsx)"}),
            "lsx3d_spx3_kmax020": _pack_blinded_fit(r3d_fid, ref_om, ref_s8, {"probe": "LSx 3D P_ell (spx3, k<=0.20, Lor)"}),
            "lsx3d_spx3_kmax015": _pack_blinded_fit(r3d_k15, ref_om, ref_s8, {"probe": "LSx 3D P_ell (spx3, k<=0.15, Lor)"}),
            "lsx3d_unstrat_kmax020": _pack_blinded_fit(r3d_uns, ref_om, ref_s8, {"probe": "LSx 3D P_ell (unstrat, k<=0.20, Lor)"}),
            "joint_spx3_kmax015": _pack_blinded_fit(rj_k15, ref_om, ref_s8, {"probe": "Joint 3D (spx3, k<=0.15) + 3x2pt"}),
            "joint_unstrat_kmax020": _pack_blinded_fit(rj_uns, ref_om, ref_s8, {"probe": "Joint 3D (unstrat, k<=0.20) + 3x2pt"}),
            "joint_spx3_wcv_kmax020": _pack_blinded_fit(rj_wcv, ref_om, ref_s8, {"probe": "Joint 3D (spx3, w_cv, k<=0.20) + 3x2pt"}),
            "joint_spx3_gauss_kmax020": _pack_blinded_fit(rj_gau, ref_om, ref_s8, {"probe": "Joint 3D (spx3, Gaussian, k<=0.20) + 3x2pt"}),
            "joint_z1_only": _pack_blinded_fit(rj_z1, ref_om, ref_s8, {"probe": "Joint 3D (z1_mid 0.15-0.35) + 3x2pt"}),
            "joint_z2_only": _pack_blinded_fit(rj_z2, ref_om, ref_s8, {"probe": "Joint 3D (z2_high 0.35-0.55) + 3x2pt"}),
        },
        "compatibility_3d_vs_3x2pt": {
            "spx3_kmax020_lorentzian": tens_fid,
            "spx3_kmax015_lorentzian": tens_k15,
            "unstrat_kmax020_lorentzian": tens_uns,
        },
        "precision_gains": precision_gains,
        "wall_time_s": round(time.time() - t0, 1),
    }

    out_path = DATA_DIR / "wave7_lsx3d_joint_validation.json"
    out_path.write_text(json.dumps(summary, indent=2))
    log(f"Saved strictly blinded summary -> {out_path} and chains -> {chain_path}", t0)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="River 4 Wave 7 strictly blinded LSx 3D + UNIONS 3x2pt validation.")
    parser.add_argument("--mode", choices=["mock_verify", "real_blinded", "all"], default="all")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_analysis_config()
    rng = np.random.default_rng(args.seed)

    mock_res = None
    if args.mode in ("mock_verify", "all"):
        mock_res = run_mock_verification(cfg, rng, t0)
        if args.mode == "mock_verify":
            out_m = DATA_DIR / "wave7_lsx3d_mock_verify.json"
            out_m.write_text(json.dumps(mock_res, indent=2))
            log(f"Saved mock verification -> {out_m}", t0)
            if not mock_res["pass"]:
                sys.exit(2)
            return
        if not mock_res["pass"]:
            raise RuntimeError(f"Mock verification failed! Aborting real-data run: {mock_res}")

    if args.mode in ("real_blinded", "all"):
        if mock_res is None:
            mock_path = DATA_DIR / "wave7_lsx3d_mock_verify.json"
            if mock_path.exists():
                mock_res = json.loads(mock_path.read_text())
        run_real_blinded_suite(cfg, rng, t0, mock_res=mock_res)


if __name__ == "__main__":
    main()
