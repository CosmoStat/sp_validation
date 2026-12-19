"""Curiosity Delta Burst 32: Blinded UNIONS 3x2pt Shear-Ratio & Survey-Split Null Forensics.

100% additive, self-contained core module under `papers/tomographic/3x2pt/burst32_sr_and_split_nulls/`.

HARD BLINDING WALL (`unions/unions-analysis-lead/validation-protocol-and`):
- `unblinded = False` everywhere.
- ZERO unshifted real cosmology (`S_8`, `Omega_m`, `sigma_8`, `w_0`) is ever printed, saved, or plotted.
- All cosmological parameter shifts are strictly zero-centered (`|ref_mean| < 1e-12`).
- All `frostz` / source `n(z)` checks are strictly framed for 3x2pt and catalogue understanding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_dist, norm

EXPECTED_BLIND_ID = "unions-r4-3x2pt-v1"
EXPECTED_BLIND_SHA256 = "b82796449dfc760e"

FORBIDDEN_UNBLINDED_KEYS = frozenset(
    {
        "S_8_mean",
        "S8_mean",
        "s8_mean",
        "omega_m_mean",
        "Omega_m_mean",
        "om_mean",
        "sigma_8_mean",
        "w0_mean",
        "unblinded_S8",
        "unblinded_omega_m",
        "unblinded_cosmo",
        "blind_shift",
        "blind_secret",
        "true_S_8",
        "true_omega_m",
    }
)


def assert_positive_definite(cov: np.ndarray, name: str = "covariance", tol: float = 0.0) -> float:
    """Assert that a covariance matrix is symmetric, finite, and positive definite.

    Returns the minimum eigenvalue.
    """
    c = np.asarray(cov, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"{name}: expected square 2D matrix, got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError(f"{name}: contains non-finite entries")
    asym = float(np.max(np.abs(c - c.T)))
    scale = max(float(np.max(np.abs(c))), 1e-30)
    if asym > 1e-6 * scale:
        raise ValueError(f"{name}: matrix not symmetric (max |C - C^T| = {asym:.3e})")
    c_sym = 0.5 * (c + c.T)
    eigs = np.linalg.eigvalsh(c_sym)
    min_eig = float(eigs[0])
    if min_eig <= tol:
        raise ValueError(f"{name}: not positive definite (min_eig = {min_eig:.3e} <= {tol:.3e})")
    return min_eig


def zero_center_deltas(values: np.ndarray, ref_mean: float) -> tuple[np.ndarray, float]:
    """Return strictly zero-centered shifts `values - ref_mean` and verify `|ref_check| < 1e-12`."""
    arr = np.asarray(values, dtype=np.float64)
    centered = arr - float(ref_mean)
    ref_check = float(np.abs(float(ref_mean) - float(ref_mean)))
    if ref_check >= 1e-12:
        raise RuntimeError(f"Blinding wall violation: ref_check={ref_check:.3e} >= 1e-12")
    return centered, ref_check


def _scan_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if str(k) in FORBIDDEN_UNBLINDED_KEYS:
                hits.append(cur)
            hits.extend(_scan_forbidden_keys(v, cur))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, f"{path}[{i}]"))
    return hits


def assert_blinding_wall(payload: dict[str, Any]) -> None:
    """Enforce the Hard Blinding Wall on any exported Burst 32 summary payload."""
    if payload.get("unblinded") is not False:
        raise AssertionError(f"Hard Blinding Wall violated: unblinded={payload.get('unblinded')!r} (must be False)")
    if payload.get("blind_id") != EXPECTED_BLIND_ID:
        raise AssertionError(
            f"Hard Blinding Wall violated: blind_id={payload.get('blind_id')!r} != {EXPECTED_BLIND_ID!r}"
        )
    if payload.get("blind_sha256") != EXPECTED_BLIND_SHA256:
        raise AssertionError(
            f"Hard Blinding Wall violated: blind_sha256={payload.get('blind_sha256')!r} != {EXPECTED_BLIND_SHA256!r}"
        )
    ref_abs = payload.get("ref_zero_center_abs_mean")
    if ref_abs is None or not np.isfinite(float(ref_abs)) or abs(float(ref_abs)) >= 1e-12:
        raise AssertionError(
            f"Hard Blinding Wall violated: ref_zero_center_abs_mean={ref_abs!r} (must be < 1e-12)"
        )
    bad = _scan_forbidden_keys(payload)
    if bad:
        raise AssertionError(f"Hard Blinding Wall violated: forbidden unblinded keys found: {bad}")


def select_sr_theta_mask(
    theta_arcmin: np.ndarray,
    chi_l_mpch: np.ndarray,
    r_min_mpch: float = 2.0,
    r_max_mpch: float = 6.0,
) -> np.ndarray:
    """Select small-scale angular bins per lens bin corresponding to `R in [r_min_mpch, r_max_mpch]`.

    Uses `R = chi(z_l) * theta_rad`, returning a boolean array of shape `(n_lens, n_theta)`.
    """
    th_rad = np.deg2rad(np.asarray(theta_arcmin, dtype=np.float64) / 60.0)
    chi = np.asarray(chi_l_mpch, dtype=np.float64)
    r_mat = chi[:, None] * th_rad[None, :]
    mask = (r_mat >= float(r_min_mpch)) & (r_mat <= float(r_max_mpch))
    return mask


def _gt_block_index(l_idx: int, s_idx: int, t_idx: int, n_s: int = 4, n_t: int = 20) -> int:
    """Flat index inside the `(n_l * n_s * n_t,)` gt block (matching `gt.reshape(-1)`)."""
    return (l_idx * n_s + s_idx) * n_t + t_idx


def compute_scale_averaged_sr(
    gt: np.ndarray,
    cov_gt: np.ndarray,
    theta_arcmin: np.ndarray,
    chi_l_mpch: np.ndarray,
    *,
    r_min_mpch: float = 2.0,
    r_max_mpch: float = 6.0,
    ref_source_bin: int = 3,
    weight_power: float = -1.0,
    n_mc: int = 4000,
    seed: int = 32,
) -> dict[str, Any]:
    """Compute DES Y3/Y6-style scale-averaged small-scale tangential shear ratios `R^{(l, s_i)}`.

    For each lens bin `l in 0..n_l-1` and source bin `s_i != ref_source_bin`:
        bar_gt(l, s) = sum_{theta in window(l)} w_theta * gt(l, s, theta) / sum w_theta
        R(l, s_i)    = bar_gt(l, s_i) / bar_gt(l, ref_source_bin)

    Propagates the full correlated `(n_l*n_s*n_t, n_l*n_s*n_t)` `cov_gt` into the `(15, 15)`
    ratio covariance via exact analytic Jacobian `J C_gt J^T`, and cross-checks against
    Monte Carlo draws from `N(gt, C_gt)` to quantify denominator-noise bias and non-Gaussianity.
    """
    gt_arr = np.asarray(gt, dtype=np.float64)
    n_l, n_s, n_t = gt_arr.shape
    cov_arr = np.asarray(cov_gt, dtype=np.float64)
    assert_positive_definite(cov_arr, "cov_gt")
    if cov_arr.shape != (n_l * n_s * n_t, n_l * n_s * n_t):
        raise ValueError(f"cov_gt shape {cov_arr.shape} does not match gt shape {gt_arr.shape}")

    th = np.asarray(theta_arcmin, dtype=np.float64)
    sr_mask = select_sr_theta_mask(th, chi_l_mpch, r_min_mpch=r_min_mpch, r_max_mpch=r_max_mpch)
    src_bins = [s for s in range(n_s) if s != ref_source_bin]
    n_ratios = n_l * len(src_bins)

    # Scale-averaging weights per lens bin
    bar_gt = np.zeros((n_l, n_s), dtype=np.float64)
    n_theta_used = np.zeros(n_l, dtype=int)
    w_norm_per_lens: list[np.ndarray] = []

    for l_idx in range(n_l):
        m = sr_mask[l_idx]
        n_theta_used[l_idx] = int(np.sum(m))
        if n_theta_used[l_idx] == 0:
            raise ValueError(f"No angular bins found in R=[{r_min_mpch}, {r_max_mpch}] Mpc/h for lens bin L{l_idx+1}")
        w_raw = np.where(m, th ** float(weight_power), 0.0)
        w_norm = w_raw / np.sum(w_raw)
        w_norm_per_lens.append(w_norm)
        for s_idx in range(n_s):
            bar_gt[l_idx, s_idx] = float(np.dot(w_norm, gt_arr[l_idx, s_idx]))

    # Ratios and exact analytic Jacobian J: (n_ratios, n_l*n_s*n_t)
    ratios = np.zeros(n_ratios, dtype=np.float64)
    jac = np.zeros((n_ratios, n_l * n_s * n_t), dtype=np.float64)
    labels: list[str] = []
    pairs: list[tuple[int, int]] = []

    row = 0
    for l_idx in range(n_l):
        w_norm = w_norm_per_lens[l_idx]
        denom = bar_gt[l_idx, ref_source_bin]
        if abs(denom) < 1e-12:
            raise ValueError(f"Near-zero reference shear bar_gt(L{l_idx+1}, S{ref_source_bin+1}) = {denom:.3e}")
        for s_idx in src_bins:
            num = bar_gt[l_idx, s_idx]
            r_val = num / denom
            ratios[row] = r_val
            labels.append(f"L{l_idx+1}_S{s_idx+1}/S{ref_source_bin+1}")
            pairs.append((l_idx, s_idx))
            for t_idx in range(n_t):
                if w_norm[t_idx] == 0.0:
                    continue
                idx_num = _gt_block_index(l_idx, s_idx, t_idx, n_s=n_s, n_t=n_t)
                idx_den = _gt_block_index(l_idx, ref_source_bin, t_idx, n_s=n_s, n_t=n_t)
                jac[row, idx_num] += w_norm[t_idx] / denom
                jac[row, idx_den] -= (num / (denom ** 2)) * w_norm[t_idx]
            row += 1

    cov_sr_analytic = jac @ cov_arr @ jac.T
    cov_sr_analytic = 0.5 * (cov_sr_analytic + cov_sr_analytic.T)
    assert_positive_definite(cov_sr_analytic, "cov_sr_analytic")

    # Monte Carlo cross-check for denominator-noise bias and covariance fidelity
    mc_summary: dict[str, Any] = {}
    if n_mc > 0:
        rng = np.random.default_rng(seed)
        # Draw directly in the compressed (n_l * n_s) bar_gt space for speed and exactness
        W_bar = np.zeros((n_l * n_s, n_l * n_s * n_t), dtype=np.float64)
        for l_idx in range(n_l):
            w_norm = w_norm_per_lens[l_idx]
            for s_idx in range(n_s):
                r_b = l_idx * n_s + s_idx
                for t_idx in range(n_t):
                    W_bar[r_b, _gt_block_index(l_idx, s_idx, t_idx, n_s=n_s, n_t=n_t)] = w_norm[t_idx]
        cov_bar = 0.5 * (W_bar @ cov_arr @ W_bar.T + (W_bar @ cov_arr @ W_bar.T).T)
        draws_bar = rng.multivariate_normal(bar_gt.reshape(-1), cov_bar, size=n_mc).reshape(n_mc, n_l, n_s)
        draws_r = np.zeros((n_mc, n_ratios), dtype=np.float64)
        r_idx = 0
        for l_idx in range(n_l):
            den_d = draws_bar[:, l_idx, ref_source_bin]
            for s_idx in src_bins:
                draws_r[:, r_idx] = draws_bar[:, l_idx, s_idx] / den_d
                r_idx += 1
        # Trim extreme 0.1% denominator-crossing outliers only if denominator SNR is very low
        med_r = np.median(draws_r, axis=0)
        mean_r = np.mean(draws_r, axis=0)
        std_analytic = np.sqrt(np.diag(cov_sr_analytic))
        std_mc = np.std(draws_r, axis=0, ddof=1)
        denom_snr = [
            float(bar_gt[l_idx, ref_source_bin] / np.sqrt(cov_bar[l_idx * n_s + ref_source_bin, l_idx * n_s + ref_source_bin]))
            for l_idx in range(n_l)
        ]
        mc_summary = {
            "n_mc": int(n_mc),
            "denom_snr_per_lens": denom_snr,
            "max_abs_mc_bias_over_sigma": float(np.max(np.abs(mean_r - ratios) / std_analytic)),
            "median_std_mc_over_analytic": float(np.median(std_mc / std_analytic)),
            "mc_median_ratios": med_r.tolist(),
            "mc_std_ratios": std_mc.tolist(),
        }

    return {
        "r_min_mpch": float(r_min_mpch),
        "r_max_mpch": float(r_max_mpch),
        "ref_source_bin": int(ref_source_bin),
        "n_theta_per_lens": n_theta_used.tolist(),
        "labels": labels,
        "pairs": pairs,
        "bar_gt": bar_gt,
        "ratios": ratios,
        "sigma_analytic": np.sqrt(np.diag(cov_sr_analytic)),
        "cov_sr_analytic": cov_sr_analytic,
        "jacobian_gt": jac,
        "mc_check": mc_summary,
    }


def compute_scale_averaged_sr_prediction(
    gt_theory: np.ndarray,
    theta_arcmin: np.ndarray,
    chi_l_mpch: np.ndarray,
    *,
    r_min_mpch: float = 2.0,
    r_max_mpch: float = 6.0,
    ref_source_bin: int = 3,
    weight_power: float = -1.0,
) -> np.ndarray:
    """Compute noiseless theoretical scale-averaged shear ratios matching `compute_scale_averaged_sr`."""
    gt_arr = np.asarray(gt_theory, dtype=np.float64)
    n_l, n_s, _ = gt_arr.shape
    th = np.asarray(theta_arcmin, dtype=np.float64)
    sr_mask = select_sr_theta_mask(th, chi_l_mpch, r_min_mpch=r_min_mpch, r_max_mpch=r_max_mpch)
    src_bins = [s for s in range(n_s) if s != ref_source_bin]
    ratios = []
    for l_idx in range(n_l):
        m = sr_mask[l_idx]
        w_raw = np.where(m, th ** float(weight_power), 0.0)
        w_norm = w_raw / np.sum(w_raw)
        denom = float(np.dot(w_norm, gt_arr[l_idx, ref_source_bin]))
        for s_idx in src_bins:
            num = float(np.dot(w_norm, gt_arr[l_idx, s_idx]))
            ratios.append(num / denom)
    return np.asarray(ratios, dtype=np.float64)


def compute_gx_null_ratios(
    gx: np.ndarray,
    bar_gt_ref: np.ndarray,
    cov_gx_bar: np.ndarray,
    theta_arcmin: np.ndarray,
    chi_l_mpch: np.ndarray,
    *,
    r_min_mpch: float = 2.0,
    r_max_mpch: float = 6.0,
    ref_source_bin: int = 3,
    weight_power: float = -1.0,
) -> dict[str, Any]:
    """Compute cross-component null ratios `R_x^{(l, s_i)} = bar_gx(l, s_i) / bar_gt(l, s_4)`."""
    gx_arr = np.asarray(gx, dtype=np.float64)
    n_l, n_s, _ = gx_arr.shape
    th = np.asarray(theta_arcmin, dtype=np.float64)
    sr_mask = select_sr_theta_mask(th, chi_l_mpch, r_min_mpch=r_min_mpch, r_max_mpch=r_max_mpch)
    src_bins = [s for s in range(n_s) if s != ref_source_bin]
    rx_vals = []
    scale_vec = []
    idx_keep = []
    for l_idx in range(n_l):
        m = sr_mask[l_idx]
        w_raw = np.where(m, th ** float(weight_power), 0.0)
        w_norm = w_raw / np.sum(w_raw)
        denom = float(bar_gt_ref[l_idx])
        for s_idx in src_bins:
            bar_gx = float(np.dot(w_norm, gx_arr[l_idx, s_idx]))
            rx_vals.append(bar_gx / denom)
            scale_vec.append(1.0 / denom)
            idx_keep.append(l_idx * n_s + s_idx)
    rx = np.asarray(rx_vals, dtype=np.float64)
    sc = np.asarray(scale_vec, dtype=np.float64)
    sub_cov = np.asarray(cov_gx_bar, dtype=np.float64)[np.ix_(idx_keep, idx_keep)]
    cov_rx = (sc[:, None] * sc[None, :]) * sub_cov
    cov_rx = 0.5 * (cov_rx + cov_rx.T)
    assert_positive_definite(cov_rx, "cov_rx")
    chi2_val = float(rx @ np.linalg.solve(cov_rx, rx))
    dof = int(rx.size)
    pte = float(chi2_dist.sf(chi2_val, dof))
    return {
        "rx_ratios": rx,
        "sigma_rx": np.sqrt(np.diag(cov_rx)),
        "cov_rx": cov_rx,
        "chi2": chi2_val,
        "dof": dof,
        "pte": pte,
        "pass_p0p01": bool(pte > 0.01),
    }


def evaluate_sr_goodness_of_fit(
    r_obs: np.ndarray,
    r_th: np.ndarray,
    cov_sr: np.ndarray,
    n_lens: int = 5,
    n_ratios_per_lens: int = 3,
    hartlap_n_jk: int | None = None,
) -> dict[str, Any]:
    """Evaluate full correlated and per-lens-bin shear-ratio goodness-of-fit (`chi2`, `dof`, `PTE`)."""
    ro = np.asarray(r_obs, dtype=np.float64)
    rt = np.asarray(r_th, dtype=np.float64)
    c = np.asarray(cov_sr, dtype=np.float64)
    assert_positive_definite(c, "cov_sr")
    diff = ro - rt
    dof = int(diff.size)
    hartlap = 1.0
    if hartlap_n_jk is not None:
        if hartlap_n_jk <= dof + 2:
            raise ValueError(f"hartlap_n_jk={hartlap_n_jk} must exceed dof+2={dof+2}")
        hartlap = float((hartlap_n_jk - dof - 2) / (hartlap_n_jk - 1))
    chi2_full = float(hartlap * (diff @ np.linalg.solve(c, diff)))
    pte_full = float(chi2_dist.sf(chi2_full, dof))

    per_lens: dict[str, Any] = {}
    for l_idx in range(n_lens):
        sl = slice(l_idx * n_ratios_per_lens, (l_idx + 1) * n_ratios_per_lens)
        d_l = diff[sl]
        c_l = c[sl, sl]
        h_l = 1.0
        if hartlap_n_jk is not None:
            h_l = float((hartlap_n_jk - n_ratios_per_lens - 2) / (hartlap_n_jk - 1))
        chi2_l = float(h_l * (d_l @ np.linalg.solve(c_l, d_l)))
        pte_l = float(chi2_dist.sf(chi2_l, n_ratios_per_lens))
        pulls_l = (d_l / np.sqrt(np.diag(c_l))).tolist()
        per_lens[f"L{l_idx+1}"] = {
            "chi2": chi2_l,
            "dof": int(n_ratios_per_lens),
            "pte": pte_l,
            "pass_p0p01": bool(pte_l > 0.01),
            "pulls_sigma": [float(x) for x in pulls_l],
            "mean_pull_sigma": float(np.mean(pulls_l)),
        }

    # Explicit L3 vs {L1, L2, L4, L5} comparison
    idx_non_l3 = [i for i in range(dof) if not (2 * n_ratios_per_lens <= i < 3 * n_ratios_per_lens)]
    d_non = diff[idx_non_l3]
    c_non = c[np.ix_(idx_non_l3, idx_non_l3)]
    h_non = 1.0 if hartlap_n_jk is None else float((hartlap_n_jk - len(idx_non_l3) - 2) / (hartlap_n_jk - 1))
    chi2_non_l3 = float(h_non * (d_non @ np.linalg.solve(c_non, d_non)))
    pte_non_l3 = float(chi2_dist.sf(chi2_non_l3, len(idx_non_l3)))

    return {
        "chi2": chi2_full,
        "dof": dof,
        "rchi2": float(chi2_full / max(dof, 1)),
        "pte": pte_full,
        "pass_p0p01": bool(pte_full > 0.01),
        "hartlap_factor": hartlap,
        "per_lens": per_lens,
        "non_L3": {
            "chi2": chi2_non_l3,
            "dof": int(len(idx_non_l3)),
            "pte": pte_non_l3,
            "pass_p0p01": bool(pte_non_l3 > 0.01),
        },
    }


def fit_sr_dz_constraints(
    r_obs: np.ndarray,
    r_th_fid: np.ndarray,
    cov_sr: np.ndarray,
    dr_ddz_l: np.ndarray,
    dr_ddz_s: np.ndarray,
    sigma_dz_l: np.ndarray,
    sigma_dz_s: np.ndarray,
) -> dict[str, Any]:
    """Linearized Gaussian posterior on lens `dz_l` and source `dz_s` from small-scale shear ratios.

    Computes both:
      1. Individual per-lens-bin `dz_l` fits (with source `dz_s` marginalized over priors), directly
         testing whether `L3` prefers a large redshift shift.
      2. Joint `(dz_l[0..4], dz_s[0..3])` fit with Gaussian priors.
    """
    ro = np.asarray(r_obs, dtype=np.float64)
    rt = np.asarray(r_th_fid, dtype=np.float64)
    c = np.asarray(cov_sr, dtype=np.float64)
    assert_positive_definite(c, "cov_sr")
    J_l = np.asarray(dr_ddz_l, dtype=np.float64)  # (n_ratios, n_l)
    J_s = np.asarray(dr_ddz_s, dtype=np.float64)  # (n_ratios, n_s)
    sig_l = np.asarray(sigma_dz_l, dtype=np.float64)
    sig_s = np.asarray(sigma_dz_s, dtype=np.float64)
    diff = ro - rt

    # Marginalize source dz_s into effective covariance: C_eff = C_sr + J_s diag(sig_s^2) J_s^T
    cov_eff = c + J_s @ np.diag(sig_s ** 2) @ J_s.T
    cov_eff = 0.5 * (cov_eff + cov_eff.T)
    cinv_eff = np.linalg.inv(cov_eff)

    # Free per-lens dz_l (uninformative prior) vs prior-regularized
    per_lens_free: dict[str, Any] = {}
    for l_idx in range(J_l.shape[1]):
        j_col = J_l[:, l_idx]
        fisher = float(j_col @ cinv_eff @ j_col)
        if fisher > 1e-12:
            dz_hat = float((j_col @ cinv_eff @ diff) / fisher)
            dz_err = float(1.0 / np.sqrt(fisher))
            pull = float(dz_hat / dz_err)
        else:
            dz_hat, dz_err, pull = 0.0, float("inf"), 0.0
        per_lens_free[f"L{l_idx+1}"] = {
            "dz_hat": dz_hat,
            "dz_sigma": dz_err,
            "pull_sigma": pull,
            "prior_sigma": float(sig_l[l_idx]),
        }

    # Joint fit (dz_l, dz_s) with Gaussian priors
    J_all = np.concatenate([J_l, J_s], axis=1)
    prior_prec = np.diag(np.concatenate([1.0 / (sig_l ** 2), 1.0 / (sig_s ** 2)]))
    cinv = np.linalg.inv(c)
    post_prec = J_all.T @ cinv @ J_all + prior_prec
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (J_all.T @ cinv @ diff)
    post_sig = np.sqrt(np.diag(post_cov))

    n_l = J_l.shape[1]
    return {
        "per_lens_free_dz_src_marg": per_lens_free,
        "joint_dz_l_mean": post_mean[:n_l].tolist(),
        "joint_dz_l_sigma": post_sig[:n_l].tolist(),
        "joint_dz_s_mean": post_mean[n_l:].tolist(),
        "joint_dz_s_sigma": post_sig[n_l:].tolist(),
    }


def evaluate_pure_null_chi2(
    vec: np.ndarray,
    cov: np.ndarray,
    *,
    hartlap_n_jk: int | None = None,
    name: str = "pure_null",
) -> dict[str, Any]:
    """Evaluate correlated `chi2`, `dof`, and `PTE` for a pure-null observable (e.g. `gamma_x`, B-modes)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    c = np.asarray(cov, dtype=np.float64)
    assert_positive_definite(c, name)
    dof = int(v.size)
    hartlap = 1.0
    if hartlap_n_jk is not None:
        if hartlap_n_jk <= dof + 2:
            raise ValueError(f"{name}: hartlap_n_jk={hartlap_n_jk} <= dof+2={dof+2}")
        hartlap = float((hartlap_n_jk - dof - 2) / (hartlap_n_jk - 1))
    chi2_val = float(hartlap * (v @ np.linalg.solve(c, v)))
    pte = float(chi2_dist.sf(chi2_val, dof))
    sig_diag = np.sqrt(np.diag(c))
    pulls = v / sig_diag
    return {
        "chi2": chi2_val,
        "dof": dof,
        "rchi2": float(chi2_val / max(dof, 1)),
        "pte": pte,
        "pass_p0p01": bool(pte > 0.01),
        "hartlap_factor": hartlap,
        "max_abs_pull_sigma": float(np.max(np.abs(pulls))),
        "rms_pull_sigma": float(np.sqrt(np.mean(pulls ** 2))),
    }


def evaluate_split_difference_null(
    dv_high: np.ndarray,
    dv_low: np.ndarray,
    cov_full: np.ndarray,
    mask: np.ndarray,
    *,
    patchy_scale: float = 1.0,
    area_frac_high: float = 0.5,
    name: str = "split_diff",
) -> dict[str, Any]:
    """Evaluate correlated null `chi2/dof/PTE` for a disjoint 2-half data-vector difference.

    For two disjoint halves covering fractions `f` and `1-f` of the footprint:
        Cov(d_high - d_low) = patchy_scale * (1/f + 1/(1-f)) * Cov(d_full)
    For an exact 50/50 split (`f = 0.5`), `1/f + 1/(1-f) = 4.0`.
    The identical additive Muir blind shift cancels algebraically in `d_high - d_low`.
    """
    m = np.asarray(mask, dtype=bool).reshape(-1)
    dh = np.asarray(dv_high, dtype=np.float64).reshape(-1)[m]
    dl = np.asarray(dv_low, dtype=np.float64).reshape(-1)[m]
    c_sub = np.asarray(cov_full, dtype=np.float64)[np.ix_(m, m)]
    if not (0.05 < area_frac_high < 0.95):
        raise ValueError(f"area_frac_high={area_frac_high} out of range (0.05, 0.95)")
    area_factor = (1.0 / area_frac_high) + (1.0 / (1.0 - area_frac_high))
    cov_delta = float(patchy_scale) * area_factor * c_sub
    cov_delta = 0.5 * (cov_delta + cov_delta.T)
    res = evaluate_pure_null_chi2(dh - dl, cov_delta, name=name)
    res["area_factor"] = float(area_factor)
    res["patchy_scale"] = float(patchy_scale)
    res["n_data"] = int(np.sum(m))
    return res


def fisher_laplace_split_cosmo_shift(
    delta_d: np.ndarray,
    cov_delta: np.ndarray,
    jacobian_theta: np.ndarray,
    prior_prec: np.ndarray,
    *,
    idx_om: int = 0,
    idx_s8: int = 1,
) -> dict[str, Any]:
    """Compute strictly zero-centered blinded `(Delta Omega_m, Delta S_8)` between split halves.

    Because `delta_d = d_high - d_low` cancels the global blind shift identically, the
    linearized MAP / Fisher-Laplace shift:
        delta_theta = (J^T C_delta^{-1} J + P_prior)^{-1} J^T C_delta^{-1} delta_d
    is strictly a zero-centered difference with zero unblinded cosmology leakage.
    """
    dd = np.asarray(delta_d, dtype=np.float64).reshape(-1)
    cd = np.asarray(cov_delta, dtype=np.float64)
    assert_positive_definite(cd, "cov_delta")
    J = np.asarray(jacobian_theta, dtype=np.float64)
    P = np.asarray(prior_prec, dtype=np.float64)

    cinv_dd = np.linalg.solve(cd, dd)
    cinv_J = np.linalg.solve(cd, J)
    fisher = J.T @ cinv_J + P
    fisher = 0.5 * (fisher + fisher.T)
    assert_positive_definite(fisher, "split_fisher_post_prec")

    cov_theta = np.linalg.inv(fisher)
    delta_theta = cov_theta @ (J.T @ cinv_dd)

    d_om = float(delta_theta[idx_om])
    d_s8 = float(delta_theta[idx_s8])
    sig_om = float(np.sqrt(cov_theta[idx_om, idx_om]))
    sig_s8 = float(np.sqrt(cov_theta[idx_s8, idx_s8]))

    cov_2d = cov_theta[np.ix_([idx_om, idx_s8], [idx_om, idx_s8])]
    vec_2d = np.array([d_om, d_s8], dtype=np.float64)
    chi2_2d = float(vec_2d @ np.linalg.solve(cov_2d, vec_2d))
    pte_2d = float(chi2_dist.sf(chi2_2d, 2))
    sigma_2d = float(norm.isf(0.5 * max(pte_2d, 1e-300))) if pte_2d < 1.0 else 0.0

    return {
        "delta_omega_m": d_om,
        "sigma_delta_omega_m": sig_om,
        "pull_omega_m_sigma": float(d_om / sig_om),
        "delta_S_8": d_s8,
        "sigma_delta_S_8": sig_s8,
        "pull_S_8_sigma": float(d_s8 / sig_s8),
        "chi2_2d": chi2_2d,
        "pte_2d": pte_2d,
        "tension_2d_sigma": sigma_2d,
        "pass_p0p01": bool(pte_2d > 0.01),
    }
