"""A second calibration field: the source n(z) conditioned on redshifts measured in it.

The calibrating spectra come from one field, EGS, and carry its structure. The file
``second_field.json`` holds, for each source bin, the histogram below z 1.5 of our own
sources that have a 3D-HST redshift in GOODS-N, and the covariance of all of them:
galaxy numbers, and the structure of that field, which every bin shares.
"""

import json
from pathlib import Path

import numpy as np

FIELD_FILE = Path(__file__).parent / "second_field.json"


def shares(z, n, edges):
    """Share of each n(z) ``(..., n_z)`` in the bins of ``edges``, over their range."""
    cell = np.searchsorted(edges, z, "right") - 1
    s = np.stack([n[..., cell == k].sum(-1) for k in range(len(edges) - 1)], axis=-1)
    return s / s.sum(-1, keepdims=True)


def with_second_field(z, sources, field=FIELD_FILE, seed=0):
    """Source realizations ``(n_draw, n_bin, n_z)`` conditioned on the field.

    The realizations' own covariance is the prior, and each one is compared with the
    field's histogram plus a draw of its noise, so that the result is a sample of the
    Gaussian posterior. Clipped at zero and normalized.
    """
    f = json.loads(Path(field).read_text())
    rng = np.random.default_rng(seed)
    seen = np.ravel(f["shares"])
    noise = np.array(f["covariance"])
    model = shares(z, sources, np.array(f["z_edges"])).reshape(len(sources), -1)
    state = sources.reshape(len(sources), -1)
    a, b = state - state.mean(0), model - model.mean(0)
    n = len(sources) - 1
    lam, vec = np.linalg.eigh(noise)
    root = vec * np.sqrt(np.clip(lam, 0, None))
    draw = rng.standard_normal(model.shape) @ root.T
    residual = seen + draw - model
    solved = (
        np.linalg.pinv(b.T @ b / n + noise, rcond=1e-9, hermitian=True) @ residual.T
    )
    out = (state + (a.T @ (b @ solved) / n).T).reshape(sources.shape)
    out = np.clip(out, 0, None)
    return out / np.trapezoid(out, z, axis=-1)[..., None]
