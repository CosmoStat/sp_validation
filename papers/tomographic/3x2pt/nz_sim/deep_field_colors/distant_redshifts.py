"""Redshift distribution beyond z = 1.5 of each source bin, borrowed from the COSMOS neighbors of deep-field galaxies.

`missing_band_factors.py` says how many of a bin's galaxies are that distant. This says where they are, for each choice of
COSMOS redshift in `reference_redshifts.py`. Fields count equally.
"""

import argparse

import numpy as np
import pandas as pd

from .missing_band_factors import N_FIELDS
from .reference_redshifts import Z_SPLIT, corrected

EDGES = np.array([1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 6.0])


def redshift_sets(ref):
    """Two photo-z codes, raw and corrected by nearby spectra; a galaxy with a spectrum always uses it."""
    z_a, z_b, z_spec = (ref[c].to_numpy(float) for c in ("z_a", "z_b", "z_spec"))
    colors = ref[[c for c in ref if c.startswith("x_")]].to_numpy()
    z = {
        "a": z_a,
        "a_corrected": corrected(z_a, z_spec, colors),
        "b_corrected": corrected(z_b, z_spec, colors),
        "b": z_b,
    }
    usable = np.isfinite(z_a) & np.isfinite(z_b)
    return {k: np.where(np.isfinite(z_spec), z_spec, v) for k, v in z.items()}, usable


def reference_weight(tomo, weight, field, near, usable):
    """Weight each reference galaxy carries in each source bin, [bin, reference]; each bin sums to 1."""
    n = usable[near].sum(1)
    weight = np.where(n > 0, weight, 0)
    k = tomo * N_FIELDS + field
    total = np.bincount(k, weight, 5 * N_FIELDS)
    out = np.zeros((4, len(usable)))
    for b in range(1, 5):
        s = np.flatnonzero((tomo == b) & (weight > 0))
        w = weight[s] / total[k[s]] / N_FIELDS / n[s]
        for j in range(near.shape[1]):
            out[b - 1] += np.bincount(near[s, j], w, len(usable))
    return out * usable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bins", help="per deep-field galaxy: field, weight, bin (0 if none)")
    p.add_argument("reference", help="as in reference_redshifts.py")
    p.add_argument("neighbors", help="[galaxy, 10] rows of the reference (.npy)")
    p.add_argument("out")
    a = p.parse_args()
    t = pd.read_parquet(a.bins)
    z, usable = redshift_sets(pd.read_parquet(a.reference))
    use = reference_weight(
        t.bin.to_numpy(),
        t.weight.to_numpy(),
        t.field.to_numpy(),
        np.load(a.neighbors),
        usable,
    )
    rows = []
    for name, x in z.items():
        far = (x > Z_SPLIT) & (x < EDGES[-1])
        for b, w in enumerate(use):
            hist = np.histogram(x[far], EDGES, weights=w[far])[0] / w[far].sum()
            mean = np.average(x[far], weights=w[far])
            row = dict(redshifts=name, bin=b + 1, share=w[far].sum(), mean=mean)
            rows.append(row | {f"z{e:g}": h for e, h in zip(EDGES, hist)})
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
