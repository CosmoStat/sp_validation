"""n(z) realizations as a few modes with a Gaussian prior, for the 3x2pt likelihood.

Many ways an n(z) can vary change no observable. Following DES Y6 (Bernstein et al.,
arXiv:2506.00758), the realizations of all bins are compressed to the few linear
combinations ``u`` that move the data vector: with ``C_n`` their covariance and ``F``
the Fisher matrix of the data on n(z), the modes are the leading eigenvectors of
``C_n^(1/2) F C_n^(1/2)``, whose eigenvalues are the mean chi2 lost by dropping each.
The amplitudes have zero mean and unit covariance over the realizations.

:func:`save_modes` writes the file ``sp_validation.cloe.systematics.NzModes`` reads,
with the shear biases m in the same Gaussian as the amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def nz_fisher(data_vector, params, tracers, z, nodes):
    """Fisher matrix of ``data_vector`` on n(z) amplitudes at ``nodes``.

    ``params`` is the parameter point, ``tracers`` the bins (``"G0"``, ``"L0"``, ...)
    whose n(z) varies, and ``nodes`` redshifts on the grid ``z``: each parameter adds a
    triangle that peaks at one node, for one bin. Returns ``(fisher, basis)`` with
    ``fisher`` over (bin, node) and ``basis`` ``(n_node, n_z)``.
    """
    from copy import copy

    import jax
    import jax.numpy as jnp

    from sp_validation.cloe.likelihood import Likelihood
    from sp_validation.cloe.systematics import NzModes

    basis = np.array([np.interp(z, nodes, e) for e in np.eye(len(nodes))])
    names = [f"node_{i}_{j}" for i in range(len(tracers)) for j in range(len(nodes))]
    directions = np.einsum("ab,jz->ajbz", np.eye(len(tracers)), basis)
    modes = NzModes(
        tuple(names), tuple(tracers), z, directions.reshape(-1, len(tracers), len(z))
    )
    vector = copy(data_vector)
    vector.nz_modes = modes
    model = Likelihood(vector, names, fixed=params).model
    _, push = jax.linearize(model, jnp.zeros(len(names)))
    jacobian = np.stack([np.asarray(push(e)) for e in jnp.eye(len(names))], axis=1)
    return jacobian.T @ np.linalg.solve(vector.cov, jacobian), basis


@dataclass
class Modes:
    """Compressed n(z) realizations: ``n = mean + sum_k u_k directions[k]``."""

    mean: np.ndarray  # (n_bin, n_z)
    directions: np.ndarray  # (n_mode, n_bin, n_z)
    amplitudes: np.ndarray  # (n_draw, n_mode)
    chi2: np.ndarray  # mean chi2 of every mode, kept ones first

    @property
    def chi2_lost(self) -> float:
        """Mean chi2 between a realization's data vector and its compressed copy's."""
        return float(self.chi2[len(self.directions) :].sum())


def compress(draws, fisher, basis, *, chi2_max=0.025, n_modes=None) -> Modes:
    """Compress ``draws`` ``(n_draw, n_bin, n_node)``, the realizations at the nodes of
    ``basis``, to the fewest modes that lose less than ``chi2_max`` per bin on average,
    or to ``n_modes``.

    The default is DES Y6's threshold "for each galaxy sample" (arXiv:2506.00758); over
    their four source bins it comes to 0.1, where they accept 0.14 (arXiv:2510.23566)."""
    n_draw, n_bin, n_node = draws.shape
    flat = np.asarray(draws, float).reshape(n_draw, -1)
    mean = flat.mean(axis=0)
    delta = flat - mean
    lam, vec = np.linalg.eigh(delta.T @ delta / n_draw)
    keep = lam > 1e-10 * lam[-1]
    root = vec[:, keep] * np.sqrt(lam[keep])  # C_n = root root^T
    whiten = vec[:, keep] / np.sqrt(lam[keep])
    chi2, rot = np.linalg.eigh(root.T @ fisher @ root)
    chi2, rot = np.clip(chi2[::-1], 0, None), rot[:, ::-1]
    if n_modes is None:
        lost = chi2.sum() - np.cumsum(chi2)
        n_modes = int(np.argmax(lost < chi2_max * n_bin)) + 1
    rot = rot[:, :n_modes]
    return Modes(
        mean=mean.reshape(n_bin, n_node) @ basis,
        directions=(root @ rot).T.reshape(n_modes, n_bin, n_node) @ basis,
        amplitudes=delta @ whiten @ rot,
        chi2=chi2,
    )


def save_modes(path, z, bins, modes: Modes, *, m_mean, m_cov, m_draws=None) -> Path:
    """Write the modes and their joint prior with the shear biases.

    ``m_mean`` and ``m_cov`` are the prior of m per source bin. ``m_draws``
    ``(n_draw, n_source)``, where the same simulations calibrated m and n(z), are the m
    that belong to each realization: their covariance with the amplitudes enters the
    prior, and their own covariance adds to ``m_cov``.
    """
    n_mode, n_source = len(modes.directions), len(m_mean)
    mean = np.r_[np.zeros(n_mode), m_mean]
    cov = np.eye(n_mode + n_source)
    cov[n_mode:, n_mode:] = m_cov
    if m_draws is not None:
        mean[n_mode:] += m_draws.mean(axis=0)
        joint = np.cov(np.c_[modes.amplitudes, m_draws], rowvar=False)
        cov[n_mode:, n_mode:] += joint[n_mode:, n_mode:]
        cov[:n_mode, n_mode:] = joint[:n_mode, n_mode:]
        cov[n_mode:, :n_mode] = joint[n_mode:, :n_mode]
    path = Path(path)
    np.savez_compressed(
        path,
        z=z,
        bins=np.array(bins),
        mean=modes.mean,
        directions=modes.directions,
        param_names=np.array(
            [f"u_{k}" for k in range(n_mode)] + [f"m_{i}" for i in range(n_source)]
        ),
        prior_mean=mean,
        prior_cov=cov,
    )
    return path
