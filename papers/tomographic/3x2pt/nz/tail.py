"""The high-redshift tail of the source bins that the calibrating spectra miss.

Optical spectra rarely give a redshift above 1.5, where [O II] leaves the band, so a
calibration on them holds too few such galaxies. ``high_z_tail.json`` holds each source
bin's share above that redshift, its error and the tail's shape, measured on our own
sources that have a 3D-HST redshift in GOODS-N and EGS.
"""

import json
from pathlib import Path

import numpy as np

TAIL_FILE = Path(__file__).parent / "high_z_tail.json"


def with_high_z_tail(z, sources, tail=TAIL_FILE, seed=0):
    """Source realizations ``(n_draw, n_bin, n_z)`` holding the measured tail.

    Each draw takes its share above ``z_min`` from a gamma distribution with the
    measured mean and error; below ``z_min`` it keeps its shape.
    """
    t = json.loads(Path(tail).read_text())
    share, error, edges = (np.array(t[k]) for k in ("share", "share_error", "z_edges"))
    rng = np.random.default_rng(seed)
    f = rng.gamma((share / error) ** 2, error**2 / share, (len(sources), len(share)))
    f = f[..., None]
    inside = (z >= edges[0]) & (z < edges[-1])
    shape = np.zeros((len(share), len(z)))
    shape[:, inside] = (np.array(t["tail"]) / np.diff(edges))[
        :, np.searchsorted(edges, z[inside], "right") - 1
    ]
    shape /= np.trapezoid(shape, z)[:, None]
    core = sources * (z < t["z_min"])
    core = core / np.trapezoid(core, z, axis=-1)[..., None]
    return (1 - f) * core + f * shape
