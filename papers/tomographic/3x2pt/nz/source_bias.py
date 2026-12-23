"""Freedom for source bias to depart from a power law in 1 + z.

Clustering measures n(z) times galaxy bias, so a smooth error in the bias is an error of
the same shape in n(z). The clustering fit gives each bin's bias an amplitude and a slope.
Within one bin the galaxies change with redshift in ways that no power law follows: red
galaxies drop out, and the survey keeps only ever more luminous ones.
"""

import numpy as np

#: Relative scatter of the bias about its power law, and the redshift over which it is
#: coherent. In source bin 4, bias models with a steepening or with red galaxies dropping
#: out move the mean redshift by up to 0.012, as this does.
SCATTER = 0.17
LENGTH = 0.25


def bend_source_bias(z, sources, scatter=SCATTER, length=LENGTH, seed=0):
    """Source realizations ``(n_draw, n_bin, n_z)``, each divided by a smooth random bias."""
    rng = np.random.default_rng(seed)
    cov = np.exp(-0.5 * ((z[:, None] - z) / length) ** 2)
    lam, vec = np.linalg.eigh(cov)
    keep = lam > 1e-8 * lam[-1]
    root = vec[:, keep] * np.sqrt(lam[keep])
    bend = rng.standard_normal((*sources.shape[:-1], keep.sum())) @ root.T
    out = sources * np.exp(-scatter * bend)
    return out / np.trapezoid(out, z)[..., None]
