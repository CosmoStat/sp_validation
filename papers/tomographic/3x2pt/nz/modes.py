"""The joint n(z) realizations as the modes the 3x2pt likelihood samples.

Many ways an n(z) can vary change no observable. :func:`sp_validation.nz.modes.fit`
compresses the realizations of all bins to the few combinations ``u`` that move the data
vector, as DES Y6 does (Bernstein et al., arXiv:2506.00758). This module gives it the
3x2pt likelihood's own response to n(z), and writes the file
``sp_validation.cloe.systematics.NzModes`` reads, with the shear biases m in the same
Gaussian as the amplitudes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sp_validation.nz import modes as nz_modes

#: Mean chi2 a truncation may lose per bin: DES Y6's threshold "for each galaxy sample".
#: Over their four source bins it comes to 0.1; they accept 0.14 (arXiv:2510.23566).
CHI2_PER_BIN = 0.025


def nz_fisher(likelihood_vector, params, tracers, z, nodes, free=()):
    """Fisher matrix of a data vector on the values of n(z) at ``nodes``.

    ``params`` is the parameter point, ``tracers`` the bins (``"G0"``, ``"L0"``, ...)
    whose n(z) varies, and ``nodes`` redshifts on the grid ``z``: each parameter adds a
    triangle that peaks at one node, for one bin. The matrix is over (bin, node).
    What the parameters ``free``, such as lens bias, can absorb is projected out.
    """
    from copy import copy

    import jax
    import jax.numpy as jnp

    from sp_validation.cloe.likelihood import Likelihood
    from sp_validation.cloe.systematics import NzModes

    basis = np.array([np.interp(z, nodes, e) for e in np.eye(len(nodes))])
    names = [f"node_{i}_{j}" for i in range(len(tracers)) for j in range(len(nodes))]
    directions = np.einsum("ab,jz->ajbz", np.eye(len(tracers)), basis)
    vector = copy(likelihood_vector)
    vector.nz_modes = NzModes(
        tuple(names), tuple(tracers), z, directions.reshape(-1, len(tracers), len(z))
    )
    names += free
    fixed = {k: v for k, v in params.items() if k not in free}
    at = jnp.array([0.0] * (len(names) - len(free)) + [params[k] for k in free])
    _, push = jax.linearize(Likelihood(vector, names, fixed=fixed).model, at)
    jacobian = np.stack([np.asarray(push(e)) for e in jnp.eye(len(names))], axis=1)
    fisher = jacobian.T @ np.linalg.solve(vector.cov, jacobian)
    n = len(names) - len(free)
    cross = fisher[:n, n:]
    return fisher[:n, :n] - cross @ np.linalg.solve(fisher[n:, n:], cross.T)


def compress(z, draws, fisher, nodes, *, n_modes=None):
    """Modes of ``draws`` ``(n_draw, n_bin, n_z)`` under the matrix of :func:`nz_fisher`,
    as many as keep the chi2 lost below :data:`CHI2_PER_BIN` per bin, or ``n_modes``."""
    at = np.abs(z[:, None] - np.asarray(nodes)).argmin(axis=0)

    def metric(mean, directions):
        a = directions[:, :, at].reshape(len(directions), -1)
        return a @ fisher @ a.T

    return nz_modes.fit(
        z, draws, metric, n_modes=n_modes, chi2_max=CHI2_PER_BIN * draws.shape[1]
    )


def save_modes(path, bins, modes, *, m_mean, m_cov, amplitudes=None, m_draws=None):
    """Write the modes and their joint prior with the shear biases.

    ``m_mean`` and ``m_cov`` are the prior of m per source bin. ``m_draws``
    ``(n_draw, n_source)``, where the same simulations calibrated m and n(z), are the m
    that belong to each realization, whose mode ``amplitudes`` come along: their
    covariance enters the prior, and that of ``m_draws`` adds to ``m_cov``.
    """
    n_mode, n_source = modes.n_modes, len(m_mean)
    mean = np.r_[np.zeros(n_mode), m_mean]
    cov = np.eye(n_mode + n_source)
    cov[n_mode:, n_mode:] = m_cov
    if m_draws is not None:
        mean[n_mode:] += m_draws.mean(axis=0)
        joint = np.cov(np.c_[amplitudes, m_draws], rowvar=False)
        cov[n_mode:, n_mode:] += joint[n_mode:, n_mode:]
        cov[:n_mode, n_mode:] = joint[:n_mode, n_mode:]
        cov[n_mode:, :n_mode] = joint[n_mode:, :n_mode]
    names = [f"u_{k}" for k in range(n_mode)] + [f"m_{i}" for i in range(n_source)]
    path = Path(path)
    np.savez_compressed(
        path,
        z=modes.z,
        bins=np.array(bins),
        mean=modes.mean,
        directions=modes.decoder,
        param_names=np.array(names),
        prior_mean=mean,
        prior_cov=cov,
    )
    return path
