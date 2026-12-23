"""Redshifts of our own sources in other fields: the source n(z) conditioned on them.

The calibrating spectra come from one field, EGS, and carry its structure. Each file in
``fields/`` holds, for every source bin, the histogram below z 1.5 of our own sources in
one more field, and its covariance, which includes that field's structure:

- ``goods_n.json``: 3D-HST redshifts, 0.04 deg2;
- ``elais_n1.json``: 4.8 deg2, with redshifts of the COSMOS galaxies nearest in magnitude
  and colors (CLAUDS and HSC, u to y). Its covariance includes COSMOS's own structure,
  which stays inside the range of redshifts that a galaxy's colors allow.

Each bin is conditioned on its own histogram alone. The structure is shared, so one bin's
histogram says something about the others, but only as far as a Gaussian describes it, and
bin 3 holds a concentration in GOODS-N at z 0.45 that is 3.7 sigma: shared, it moves bin 4
by -0.01.
"""

import json
from pathlib import Path

import numpy as np

FIELD_FILES = sorted((Path(__file__).parent / "fields").glob("*.json"))


def shares(z, n, edges):
    """Share of each n(z) ``(..., n_z)`` in the bins of ``edges``, over their range."""
    cell = np.searchsorted(edges, z, "right") - 1
    s = np.stack([n[..., cell == k].sum(-1) for k in range(len(edges) - 1)], axis=-1)
    return s / s.sum(-1, keepdims=True)


def with_field(z, sources, field, seed=0):
    """Source realizations ``(n_draw, n_bin, n_z)`` conditioned on one field.

    The realizations' own covariance is the prior, and each one is compared with the
    field's histogram plus a draw of its noise, so that the result is a sample of the
    Gaussian posterior. Clipped at zero and normalized.
    """
    f = json.loads(Path(field).read_text())
    rng = np.random.default_rng(seed)
    seen, noise = np.array(f["shares"]), np.array(f["covariance"])
    model = shares(z, sources, np.array(f["z_edges"]))
    n_draw, n_bin, n_share = model.shape
    out = np.empty_like(sources)
    for k in range(n_bin):
        cov = noise[k * n_share :, k * n_share :][:n_share, :n_share]
        lam, vec = np.linalg.eigh(cov)
        root = vec * np.sqrt(np.clip(lam, 0, None))
        draw = rng.standard_normal((n_draw, n_share)) @ root.T
        residual = seen[k] + draw - model[:, k]
        a, b = (x - x.mean(0) for x in (sources[:, k], model[:, k]))
        total = b.T @ b / (n_draw - 1) + cov
        solved = np.linalg.pinv(total, rcond=1e-9, hermitian=True) @ residual.T
        out[:, k] = sources[:, k] + (a.T @ (b @ solved) / (n_draw - 1)).T
    out = np.clip(out, 0, None)
    return out / np.trapezoid(out, z, axis=-1)[..., None]


def with_other_fields(z, sources, fields=FIELD_FILES):
    """Source realizations conditioned on each field in turn."""
    for seed, field in enumerate(fields):
        sources = with_field(z, sources, field, seed)
    return sources
