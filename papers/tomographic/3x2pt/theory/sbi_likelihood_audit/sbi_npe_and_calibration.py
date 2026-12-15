"""Pure-JAX Neural Posterior Estimation (NPE) and exact TARP / SBC calibration.

Implements:
  - TARP (Lemos et al. 2023, ICML): Tests of Accuracy with Random Points,
    computing empirical coverage ECP(alpha), bootstrap uncertainties, integrated
    expected calibration error (ECE), and 68% / 95% coverage deviations.
  - SBC (Talts et al. 2018): Simulation-Based Calibration rank-statistic
    uniformity test (KS p-value, rank mean bias, rank std dispersion ratio).
  - Direct posterior accuracy metrics against an exact reference posterior
    (mean bias in units of true sigma, width ratio error, KL/pull statistics).
  - Pure-JAX Ensemble Conditional Mixture Density Network (MDN-NPE) with
    full-covariance Gaussian components, cosine-decayed Adam, early stopping,
    exact log-density evaluation, and exact posterior sampling.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# TARP (Lemos et al. 2023) & SBC (Talts et al. 2018)
# ---------------------------------------------------------------------------


def compute_tarp(
    theta_true: np.ndarray,
    theta_samples: np.ndarray,
    n_alpha: int = 51,
    n_ref_repeats: int = 16,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict:
    """Compute exact TARP empirical coverage probability ECP(alpha).

    Parameters
    ----------
    theta_true : (N, D) array
        True parameters for N held-out test simulations.
    theta_samples : (N, M, D) array
        M posterior samples per test simulation.
    n_alpha : int
        Number of credibility levels in [0, 1].
    n_ref_repeats : int
        Number of independent random reference-point draws to average over
        (reduces reference-point MC noise while remaining exact).
    n_bootstrap : int
        Bootstrap resamples over the N test cases for ECP uncertainty.
    seed : int
        RNG seed.
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    theta_samples = np.asarray(theta_samples, dtype=np.float64)
    if theta_true.ndim == 1:
        theta_true = theta_true[:, None]
    if theta_samples.ndim == 2:
        theta_samples = theta_samples[:, :, None]

    n_sim, n_samp, dim = theta_samples.shape
    assert theta_true.shape == (n_sim, dim)

    # Normalize each parameter to [0, 1] using test-set bounding box
    lo = np.min(theta_true, axis=0)
    hi = np.max(theta_true, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    t_true = (theta_true - lo) / span
    t_samp = (theta_samples - lo) / span

    rng = np.random.default_rng(seed)
    alphas = np.linspace(0.0, 1.0, n_alpha)

    # Compute TARP f_i for each repeat: shape (n_ref_repeats, n_sim)
    f_all = np.empty((n_ref_repeats, n_sim), dtype=np.float64)
    for r in range(n_ref_repeats):
        refs = rng.uniform(0.0, 1.0, size=(n_sim, dim))
        d_true = np.linalg.norm(t_true - refs, axis=-1)  # (N,)
        d_samp = np.linalg.norm(t_samp - refs[:, None, :], axis=-1)  # (N, M)
        f_all[r] = np.mean(d_samp < d_true[:, None], axis=-1)

    # ECP(alpha) averaged across reference draws: shape (n_alpha,)
    # ecp_per_sim[i, a] = mean_r I(f_all[r, i] < alpha[a])
    ecp_per_sim = np.mean(f_all[:, :, None] < alphas[None, None, :], axis=0)
    ecp = np.mean(ecp_per_sim, axis=0)

    # Bootstrap uncertainty over the N test simulations
    boot_ecp = np.empty((n_bootstrap, n_alpha), dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_sim, size=n_sim)
        boot_ecp[b] = np.mean(ecp_per_sim[idx], axis=0)
    ecp_std = np.std(boot_ecp, axis=0)

    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    ece = float(_trapz(np.abs(ecp - alphas), alphas))
    max_err = float(np.max(np.abs(ecp - alphas)))

    # Signed coverage at 68.27% and 95.45%
    ecp_68 = float(np.interp(0.6827, alphas, ecp))
    ecp_95 = float(np.interp(0.9545, alphas, ecp))
    std_68 = float(np.interp(0.6827, alphas, ecp_std))
    std_95 = float(np.interp(0.9545, alphas, ecp_std))

    # Signed mean calibration error (negative = under-coverage / overconfident)
    signed_ce = float(_trapz(ecp - alphas, alphas))

    return {
        "alphas": alphas.tolist(),
        "ecp": ecp.tolist(),
        "ecp_std": ecp_std.tolist(),
        "ece": ece,
        "max_abs_err": max_err,
        "signed_ce": signed_ce,
        "ecp_68": ecp_68,
        "ecp_68_std": std_68,
        "delta_cov_68": ecp_68 - 0.6827,
        "ecp_95": ecp_95,
        "ecp_95_std": std_95,
        "delta_cov_95": ecp_95 - 0.9545,
        "n_sim": int(n_sim),
    }


def compute_sbc(
    theta_true: np.ndarray,
    theta_samples: np.ndarray,
    param_names: list[str] | None = None,
) -> dict:
    """Compute Simulation-Based Calibration (Talts et al. 2018) rank statistics."""
    theta_true = np.asarray(theta_true, dtype=np.float64)
    theta_samples = np.asarray(theta_samples, dtype=np.float64)
    if theta_true.ndim == 1:
        theta_true = theta_true[:, None]
    if theta_samples.ndim == 2:
        theta_samples = theta_samples[:, :, None]

    n_sim, n_samp, dim = theta_samples.shape
    if param_names is None:
        param_names = [f"p{k}" for k in range(dim)]

    uniform_std = 1.0 / np.sqrt(12.0)
    per_param = {}
    for k, name in enumerate(param_names):
        ranks = np.sum(theta_samples[:, :, k] < theta_true[:, k : k + 1], axis=1)
        u = (ranks + 0.5) / (n_samp + 1.0)
        ks_stat, ks_p = stats.kstest(u, "uniform")
        mean_u = float(np.mean(u))
        std_u = float(np.std(u, ddof=1))
        # Standardized pull: (mean - truth) / std
        post_mean = np.mean(theta_samples[:, :, k], axis=1)
        post_std = np.std(theta_samples[:, :, k], axis=1, ddof=1)
        z_pull = (post_mean - theta_true[:, k]) / np.maximum(post_std, 1e-12)
        per_param[name] = {
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "rank_mean": mean_u,
            "rank_mean_bias": mean_u - 0.5,
            "rank_std_ratio": std_u / uniform_std,  # >1: overconfident, <1: underconfident
            "z_pull_mean": float(np.mean(z_pull)),
            "z_pull_std": float(np.std(z_pull, ddof=1)),
            "cov_68_1d": float(np.mean(np.abs(z_pull) <= 1.0)),
            "cov_95_1d": float(np.mean(np.abs(z_pull) <= 1.96)),
        }
    return per_param


def compare_posteriors(
    samples_approx: np.ndarray,
    samples_ref: np.ndarray,
    param_names: list[str],
) -> dict:
    """Quantify bias and width misestimation of an approximate posterior vs exact reference.

    Parameters
    ----------
    samples_approx : (N, M, D)
        Posterior samples from approximate likelihood (e.g., fixed-C Gaussian).
    samples_ref : (N, M, D)
        Posterior samples from exact reference (e.g., Wishart or calibrated SBI).
    """
    mu_a = np.mean(samples_approx, axis=1)  # (N, D)
    sd_a = np.std(samples_approx, axis=1, ddof=1)  # (N, D)
    mu_r = np.mean(samples_ref, axis=1)
    sd_r = np.std(samples_ref, axis=1, ddof=1)

    out = {}
    for k, name in enumerate(param_names):
        shift_sigma = (mu_a[:, k] - mu_r[:, k]) / np.maximum(sd_r[:, k], 1e-12)
        width_ratio = sd_a[:, k] / np.maximum(sd_r[:, k], 1e-12)
        out[name] = {
            "mean_bias_sigma": float(np.mean(shift_sigma)),
            "rms_shift_sigma": float(np.sqrt(np.mean(shift_sigma**2))),
            "p95_abs_shift_sigma": float(np.percentile(np.abs(shift_sigma), 95)),
            "median_width_ratio": float(np.median(width_ratio)),
            "mean_width_err_pct": float(100.0 * (np.mean(width_ratio) - 1.0)),
            "p95_abs_width_err_pct": float(
                100.0 * np.percentile(np.abs(width_ratio - 1.0), 95)
            ),
            "mean_ref_sigma": float(np.mean(sd_r[:, k])),
            "mean_approx_sigma": float(np.mean(sd_a[:, k])),
        }
    return out


# ---------------------------------------------------------------------------
# Pure-JAX Conditional Mixture Density Network (MDN) for NPE SBI
# ---------------------------------------------------------------------------


def _init_mlp(key, dims: list[int]) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    n_layers = len(dims) - 1
    for idx, (k, (d_in, d_out)) in enumerate(zip(keys, zip(dims[:-1], dims[1:]))):
        # Small output-layer init keeps initial MDN covariance near I_D (prevents NLL blowup)
        scale = 0.01 if idx == n_layers - 1 else jnp.sqrt(2.0 / d_in)
        w = jax.random.normal(k, (d_in, d_out)) * scale
        b = jnp.zeros((d_out,))
        params.append((w, b))
    return params


def _apply_mlp(params, x):
    h = x
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w, b = params[-1]
    return h @ w + b


def _unpack_mdn(out: jnp.ndarray, n_comp: int, dim: int):
    """Map raw network output to (log_pi, means, L_chol) for full-cov Gaussian mixture."""
    # Sizes per component: 1 (logit) + dim (mean) + dim*(dim+1)//2 (tril)
    n_tril = dim * (dim + 1) // 2
    idx0 = n_comp
    idx1 = idx0 + n_comp * dim
    logits = out[..., :idx0]
    log_pi = jax.nn.log_softmax(logits, axis=-1)
    means = out[..., idx0:idx1].reshape(out.shape[:-1] + (n_comp, dim))
    tril_raw = out[..., idx1:].reshape(out.shape[:-1] + (n_comp, n_tril))

    # Build lower-triangular Cholesky factors L with positive diagonal via softplus
    rows, cols = np.tril_indices(dim)
    diag_mask = rows == cols
    L = jnp.zeros(out.shape[:-1] + (n_comp, dim, dim))
    tril_vals = jnp.where(
        diag_mask,
        jax.nn.softplus(tril_raw) + 1e-3,
        tril_raw,
    )
    L = L.at[..., rows, cols].set(tril_vals)
    return log_pi, means, L


def _mdn_log_prob(params, x_std: jnp.ndarray, theta_std: jnp.ndarray, n_comp: int, dim: int):
    """Exact log q(theta_std | x_std) for a full-covariance Gaussian mixture."""
    out = _apply_mlp(params, x_std)
    log_pi, means, L = _unpack_mdn(out, n_comp, dim)

    # diff: (B, K, D)
    diff = theta_std[:, None, :] - means
    # Solve L y = diff using triangular solve
    y = jax.scipy.linalg.solve_triangular(L, diff[..., None], lower=True)[..., 0]
    maha = jnp.sum(y**2, axis=-1)  # (B, K)
    log_det = jnp.sum(jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)), axis=-1)  # (B, K)
    log_comp = -0.5 * (dim * jnp.log(2.0 * jnp.pi) + maha) - log_det
    return jax.scipy.special.logsumexp(log_pi + log_comp, axis=-1)


@dataclass
class EnsembleMDNNPE:
    """Ensemble of Conditional Full-Covariance Mixture Density Networks in JAX."""

    members: list
    n_comp: int
    dim: int
    x_mean: np.ndarray
    x_std: np.ndarray
    t_mean: np.ndarray
    t_std: np.ndarray
    prior_lo: np.ndarray | None = None
    prior_hi: np.ndarray | None = None
    val_nll: float = 0.0

    def sample(
        self,
        x_obs: np.ndarray,
        n_samples: int = 1000,
        seed: int = 0,
    ) -> np.ndarray:
        """Draw posterior samples for batch x_obs of shape (N, F) -> (N, n_samples, D)."""
        x_obs = np.asarray(x_obs, dtype=np.float64)
        single = x_obs.ndim == 1
        if single:
            x_obs = x_obs[None, :]

        x_s = jnp.asarray((x_obs - self.x_mean) / self.x_std, dtype=jnp.float32)
        n_obs = x_s.shape[0]
        n_ens = len(self.members)

        # Oversample slightly if prior bounds are active so rejection keeps exact count
        oversample = 3 if (self.prior_lo is not None and self.prior_hi is not None) else 1
        n_draw_per_ens = int(np.ceil(n_samples * oversample / n_ens))

        rng = np.random.default_rng(seed)
        all_draws = []
        for params in self.members:
            out = np.asarray(_apply_mlp(params, x_s))
            log_pi, means, L = _unpack_mdn(jnp.asarray(out), self.n_comp, self.dim)
            pi = np.exp(np.asarray(log_pi))  # (N, K)
            pi /= np.sum(pi, axis=-1, keepdims=True)
            means_np = np.asarray(means)  # (N, K, D)
            L_np = np.asarray(L)  # (N, K, D, D)

            # Vectorized sampling per observation
            draws_m = np.empty((n_obs, n_draw_per_ens, self.dim), dtype=np.float64)
            z = rng.standard_normal((n_obs, n_draw_per_ens, self.dim))
            u = rng.uniform(0.0, 1.0, size=(n_obs, n_draw_per_ens))
            cdf = np.cumsum(pi, axis=-1)
            for i in range(n_obs):
                comp_idx = np.clip(np.searchsorted(cdf[i], u[i]), 0, self.n_comp - 1)
                mu_i = means_np[i, comp_idx]  # (S, D)
                L_i = L_np[i, comp_idx]  # (S, D, D)
                draws_m[i] = mu_i + np.einsum("sij,sj->si", L_i, z[i])
            all_draws.append(draws_m)

        draws = np.concatenate(all_draws, axis=1)  # (N, n_ens * n_draw_per_ens, D)
        # Unstandardize
        draws = draws * self.t_std[None, None, :] + self.t_mean[None, None, :]

        # Enforce prior support via rejection (fallback to clipping if extreme outlier)
        out_samples = np.empty((n_obs, n_samples, self.dim), dtype=np.float64)
        for i in range(n_obs):
            d_i = draws[i]
            if self.prior_lo is not None and self.prior_hi is not None:
                in_box = np.all(
                    (d_i >= self.prior_lo[None, :]) & (d_i <= self.prior_hi[None, :]),
                    axis=-1,
                )
                valid = d_i[in_box]
                if len(valid) >= n_samples:
                    pick = rng.choice(len(valid), size=n_samples, replace=False)
                    out_samples[i] = valid[pick]
                elif len(valid) > 0:
                    pick = rng.choice(len(valid), size=n_samples, replace=True)
                    out_samples[i] = valid[pick]
                else:
                    out_samples[i] = np.clip(
                        d_i[:n_samples], self.prior_lo, self.prior_hi
                    )
            else:
                perm = rng.permutation(len(d_i))[:n_samples]
                out_samples[i] = d_i[perm]

        return out_samples[0] if single else out_samples


@dataclass
class MopedCompressor:
    """Lossless MOPED linear score + quadratic variance/tail compressor for SBI (NPE).

    For a data vector x with fiducial mean mu_0, Jacobian J = d(mu)/d(theta), and
    fiducial covariance C_0:
      - Linear score (D dims): t_lin = J^T C_0^-1 (x - mu_0)
        (mathematically lossless for any fixed-C Gaussian likelihood!)
      - Quadratic Mahalanobis & variance scores (1 + D dims):
        captures parameter-dependent covariance C(theta) and Wishart/non-Gaussian
        amplitude-variance coupling without inflating feature dimension.
    """

    mu_0: np.ndarray
    W_lin: np.ndarray  # (F, D) = C_0^-1 J
    W_quad: np.ndarray | None  # (F, D) normalized Jacobian directions for local variance
    inv_C0: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        dx = x - self.mu_0[None, :]
        t_lin = dx @ self.W_lin  # (N, D)
        # Global chi2 / Mahalanobis norm (sensitive to overall covariance scaling C(theta))
        chi2 = np.einsum("ni,ij,nj->n", dx, self.inv_C0, dx)[:, None]
        # Log(1 + chi2 / F) for well-behaved tail scaling
        t_chi2 = np.log1p(np.maximum(chi2, 0.0) / max(x.shape[1], 1))
        feats = [t_lin, t_chi2]
        if self.W_quad is not None:
            # Squared residuals along Fisher directions (sensitive to directional C(theta))
            proj = dx @ self.W_quad  # (N, D)
            feats.append(np.log1p(proj**2))
        out = np.hstack(feats)
        return out[0] if single else out


def fit_moped_compressor(
    mu_0: np.ndarray,
    jacobian: np.ndarray,
    inv_C0: np.ndarray,
) -> MopedCompressor:
    """Build a classical orthonormalized MOPED + O(1) quadratic score compressor.

    Whitens the linear score by the Cholesky factor L_F of the Fisher matrix
    F = J^T C_0^-1 J so that W_lin = C_0^-1 J L_F^-T yields unit covariance
    Cov(t_lin) = I_D at fiducial (preserving tightly correlated degeneracy axes
    in float32 and keeping quadratic projections O(1)).
    """
    F = jacobian.T @ inv_C0 @ jacobian
    # Ensure strict SPD before Cholesky
    F = 0.5 * (F + F.T)
    eig_min = float(np.min(np.linalg.eigvalsh(F)))
    if eig_min <= 0.0:
        F = F + (abs(eig_min) + 1e-12) * np.eye(F.shape[0])
    L_F = np.linalg.cholesky(F)
    W_lin = inv_C0 @ jacobian @ np.linalg.inv(L_F).T  # (F, D), Cov(dx @ W_lin) = I_D
    return MopedCompressor(mu_0=mu_0.copy(), W_lin=W_lin, W_quad=W_lin, inv_C0=inv_C0)


def train_mdn_npe(
    x_train: np.ndarray,
    theta_train: np.ndarray,
    n_ensemble: int = 4,
    n_comp: int = 5,
    hidden_dims: tuple[int, ...] = (64, 64),
    n_epochs: int = 250,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    prior_lo: np.ndarray | None = None,
    prior_hi: np.ndarray | None = None,
    seed: int = 0,
) -> EnsembleMDNNPE:
    """Train an ensemble of Conditional MDNs in JAX for Neural Posterior Estimation."""
    x_train = np.asarray(x_train, dtype=np.float64)
    theta_train = np.asarray(theta_train, dtype=np.float64)
    if theta_train.ndim == 1:
        theta_train = theta_train[:, None]

    n_tot, x_dim = x_train.shape
    dim = theta_train.shape[1]

    # Standardize inputs and targets
    x_mean = np.mean(x_train, axis=0)
    x_std = np.std(x_train, axis=0)
    x_std = np.where(x_std > 1e-12, x_std, 1.0)
    t_mean = np.mean(theta_train, axis=0)
    t_std = np.std(theta_train, axis=0)
    t_std = np.where(t_std > 1e-12, t_std, 1.0)

    x_s = ((x_train - x_mean) / x_std).astype(np.float32)
    t_s = ((theta_train - t_mean) / t_std).astype(np.float32)

    out_dim = n_comp * (1 + dim + dim * (dim + 1) // 2)
    layer_dims = [x_dim, *hidden_dims, out_dim]

    def loss_fn(params, xb, tb):
        nll = -jnp.mean(_mdn_log_prob(params, xb, tb, n_comp, dim))
        l2 = weight_decay * sum(jnp.sum(w**2) for w, _ in params)
        return nll + l2

    def eval_nll(params, xb, tb):
        return -jnp.mean(_mdn_log_prob(params, xb, tb, n_comp, dim))

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    eval_fn = jax.jit(eval_nll)

    # Pure-JAX Adam update (no optax dependency needed)
    @jax.jit
    def adam_step(params, m, v, xb, tb, step_lr, t_step):
        loss, grads = grad_fn(params, xb, tb)
        # Global L2 gradient clipping for rock-solid MDN stability
        g_norm = jnp.sqrt(
            sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)) + 1e-12
        )
        clip_scale = jnp.minimum(1.0, 5.0 / g_norm)
        grads = jax.tree.map(lambda g: g * clip_scale, grads)
        b1, b2, eps = 0.9, 0.999, 1e-8
        new_m = jax.tree.map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, m, grads)
        new_v = jax.tree.map(lambda vi, gi: b2 * vi + (1.0 - b2) * (gi**2), v, grads)
        m_hat = jax.tree.map(lambda mi: mi / (1.0 - b1**t_step), new_m)
        v_hat = jax.tree.map(lambda vi: vi / (1.0 - b2**t_step), new_v)
        new_params = jax.tree.map(
            lambda pi, mh, vh: pi - step_lr * mh / (jnp.sqrt(vh) + eps),
            params,
            m_hat,
            v_hat,
        )
        return new_params, new_m, new_v, loss

    rng = np.random.default_rng(seed)
    members = []
    val_nlls = []

    for ens_idx in range(n_ensemble):
        perm = rng.permutation(n_tot)
        n_val = max(1, int(round(val_frac * n_tot)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        x_tr, t_tr = jnp.asarray(x_s[tr_idx]), jnp.asarray(t_s[tr_idx])
        x_va, t_va = jnp.asarray(x_s[val_idx]), jnp.asarray(t_s[val_idx])

        key = jax.random.PRNGKey(seed * 100 + ens_idx + 1)
        params = _init_mlp(key, layer_dims)
        m = jax.tree.map(jnp.zeros_like, params)
        v = jax.tree.map(jnp.zeros_like, params)

        best_val = float("inf")
        best_params = params
        patience = 35
        stale = 0
        t_step = 0
        n_tr = len(tr_idx)

        for epoch in range(n_epochs):
            # Cosine learning-rate decay
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * epoch / n_epochs)))
            ep_perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                batch_idx = ep_perm[start : start + batch_size]
                t_step += 1
                params, m, v, _ = adam_step(
                    params,
                    m,
                    v,
                    x_tr[batch_idx],
                    t_tr[batch_idx],
                    jnp.float32(cur_lr),
                    jnp.float32(t_step),
                )

            if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
                vn = float(eval_fn(params, x_va, t_va))
                if vn < best_val - 1e-4:
                    best_val = vn
                    best_params = jax.tree.map(lambda a: a.copy(), params)
                    stale = 0
                else:
                    stale += 5
                    if stale >= patience:
                        break

        members.append(best_params)
        val_nlls.append(best_val)

    return EnsembleMDNNPE(
        members=members,
        n_comp=n_comp,
        dim=dim,
        x_mean=x_mean,
        x_std=x_std,
        t_mean=t_mean,
        t_std=t_std,
        prior_lo=None if prior_lo is None else np.asarray(prior_lo, dtype=np.float64),
        prior_hi=None if prior_hi is None else np.asarray(prior_hi, dtype=np.float64),
        val_nll=float(np.mean(val_nlls)),
    )
