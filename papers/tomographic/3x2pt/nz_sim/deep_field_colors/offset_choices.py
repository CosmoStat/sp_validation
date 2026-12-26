"""Mean redshift of each source bin in a deep field, borrowed from COSMOS, for several ways of matching the colors.

Each input table has ra, dec, r (total), and fluxes in uJy corrected for Galactic dust: f_<band> from the catalog magnitudes
and a_<band> from a wider aperture scaled to the same r flux. The reference also has z; the field also has bin (0 for none)
and weight, and zspec where a DESI redshift exists (NaN elsewhere).

Usage: python -m nz_sim.deep_field_colors.offset_choices reference.parquet field.parquet out.csv
"""

import sys

import numpy as np
import pandas as pd

from .matching import BANDS, color_offsets, features, neighbor_redshifts

EDGES = np.array([18, 20, 21, 22, 22.5, 23, 23.5, 24, 24.9])


def colors(table, prefix):
    return features({b: table[prefix + b] for b in BANDS})


def main(reference, field, out):
    ref, tab = pd.read_parquet(reference), pd.read_parquet(field)
    x, x_wide, y, y_wide = (colors(t, p) for t in (tab, ref) for p in ("f_", "a_"))
    z_ref = ref.z.to_numpy()

    def median_loss(a, b, r):
        return np.array(
            [np.median((a - b)[(r >= lo) & (r < hi)], 0) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        )

    loss = median_loss(x, x_wide, tab.r.to_numpy()) - median_loss(y, y_wide, ref.r.to_numpy())
    loss[:, 5] = 0
    center = (EDGES[1:] + EDGES[:-1]) / 2
    seeing = np.column_stack([np.interp(tab.r, center, loss[:, i]) for i in range(6)])

    s = np.flatnonzero(tab.zspec.notna() & (tab.r < 23))
    c = ((ref.r < 23) & (ref.z < 1.6)).to_numpy()
    z_spec = tab.zspec.to_numpy()[s]
    d = color_offsets(x[s], z_spec, y[c], z_ref[c])
    d_wide = color_offsets(x_wide[s], z_spec, y_wide[c], z_ref[c])
    choices = {
        "one offset": (x - d, y),
        "offset follows magnitude": (x - d - (seeing - np.median(seeing[s], 0)), y),
        "wider aperture": (x_wide - d_wide, y_wide),
        "no offset": (x, y),
    }
    rows = []
    for name, (a, b) in choices.items():
        for k in range(1, 5):
            use = (tab.bin == k).to_numpy()
            z = neighbor_redshifts(a[use], b, z_ref)
            rows.append(dict(choice=name, bin=k, n=use.sum(), mean=np.average(z.mean(1), weights=tab.weight[use])))
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
