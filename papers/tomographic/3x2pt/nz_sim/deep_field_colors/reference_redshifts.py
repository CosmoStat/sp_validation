"""Probability that each deep-field galaxy lies beyond z = 1.5, for several choices of COSMOS redshift.

Every deep-field galaxy borrows from its nearest COSMOS galaxies, so an error in the COSMOS photo-z enters all fields
and draws alike. This writes the probability for two photo-z codes, for the two calibrated with spectra, and for each
corrected by the spectra nearest in color, magnitude and photo-z. Add one of the columns to the galaxy table of
`missing_band_factors.py` as `p_beyond` to get its factors with the same bins and gold cut.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

Z_SPLIT = 1.5
R_EDGES = [23, 24]


def calibrated(z_a, z_b, z_spec, r):
    """Fraction of spectra beyond Z_SPLIT among galaxies that both codes and r place alike."""
    cell = np.digitize(r, R_EDGES) * 4 + (z_a > Z_SPLIT) * 2 + (z_b > Z_SPLIT)
    s = np.isfinite(z_spec) & np.isfinite(z_a) & np.isfinite(z_b)
    n = np.bincount(cell[s], minlength=12)
    far = np.bincount(cell[s], z_spec[s] > Z_SPLIT, 12)
    return (far / np.maximum(n, 1))[cell]


def corrected(z, z_spec, scaled_colors, k=20, max_offset=0.15):
    """Photo-z plus the mean residual of the k nearest spectra, never the galaxy's own."""
    x = np.column_stack([scaled_colors, z / (0.05 * (1 + z))])
    ok = np.isfinite(x).all(1)
    spec = np.flatnonzero(ok & np.isfinite(z_spec))
    query = np.flatnonzero(ok)
    near = spec[cKDTree(x[spec]).query(x[query], k=k + 1)[1]]
    residual = z_spec[near] - z[near]
    residual[np.abs(residual) > max_offset * (1 + z[near])] = np.nan
    own = near == query[:, None]
    residual[own] = np.nan
    residual[~own.any(1), k] = np.nan
    n = np.isfinite(residual).sum(1)
    out = z.copy()
    out[query] += np.nansum(residual, 1) / np.maximum(n, 1)
    return out


def choices(ref):
    z_a, z_b, z_spec = (ref[c].to_numpy(float) for c in ("z_a", "z_b", "z_spec"))
    colors = ref[[c for c in ref if c.startswith("x_")]].to_numpy()
    p = {
        "a": z_a > Z_SPLIT,
        "b": z_b > Z_SPLIT,
        "calibrated": calibrated(z_a, z_b, z_spec, ref.r.to_numpy()),
        "a_corrected": corrected(z_a, z_spec, colors) > Z_SPLIT,
        "b_corrected": corrected(z_b, z_spec, colors) > Z_SPLIT,
    }
    has_spec = np.isfinite(z_spec)
    usable = np.isfinite(z_a) & np.isfinite(z_b)
    return {k: np.where(has_spec, z_spec > Z_SPLIT, v) for k, v in p.items()}, usable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", help="per COSMOS galaxy: r, z_a, z_b, z_spec, x_*")
    p.add_argument("neighbors", help="[galaxy, 10] rows of the reference (.npy)")
    p.add_argument("out")
    a = p.parse_args()
    prob, usable = choices(pd.read_parquet(a.reference))
    near = np.load(a.neighbors)
    n = usable[near].sum(1)
    out = {
        k: np.where(usable, v, 0)[near].sum(1) / np.maximum(n, 1)
        for k, v in prob.items()
    }
    pd.DataFrame(out).to_parquet(a.out)


if __name__ == "__main__":
    main()
