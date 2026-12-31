#!/usr/bin/env python
"""The five LSx v0.92 UNIONS lens bins' n(z) from the release's per-shell spectroscopic n(z)
(LSx_v0.92_nz_r2.csv: DESI/SDSS/GAMA/6dF/2MRS redshifts reweighted to the weighted sample), each bin
the two shells' n(z) weighted by their galaxy counts inside the UNIONS overlap (lsx_bin_slopes.json).
Writes a table z, n_L1 .. n_L5 (bin centres, unit integral), the format of the sources' nz_tomo.txt.

Usage: python lsx_lens_nz.py lsx_bin_slopes.json OUT.txt
"""

import json
import sys

import numpy as np

CSV = "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_nz_r2.csv"
skip = sum(
    1 for line in open(CSV) if line.startswith("#")
)  # the header comment, then the column names
t = np.genfromtxt(CSV, delimiter=",", skip_header=skip, names=True)
z = 0.5 * (t["z_lo"] + t["z_hi"])
dz = float(np.median(np.diff(z)))
z_out = np.append(z, z[-1] + dz)
counts = json.load(open(sys.argv[1]))["shells_overlap"]
cols = [z_out]
for k in range(5):
    a, b = 2 * k, 2 * k + 1
    na, nb = counts[str(a)]["n"], counts[str(b)]["n"]
    n = (na * t[f"shell{a}"] + nb * t[f"shell{b}"]) / (na + nb)
    n_out = np.append(n, 0.0)
    n_out = n_out / np.trapezoid(n_out, z_out)
    lo, hi = 0.05 + 0.1 * k, 0.15 + 0.1 * k
    inside = np.trapezoid(np.where((z_out >= lo) & (z_out < hi), n_out, 0), z_out)
    print(
        f"L{k + 1}: mean z {np.trapezoid(n_out * z_out, z_out):.3f}, outside its edges {1 - inside:.3f}"
    )
    cols.append(n_out)
np.savetxt(
    sys.argv[2],
    np.column_stack(cols),
    fmt="%.6g",
    header="z n_L1 n_L2 n_L3 n_L4 n_L5 -- LSx v0.92 release spectroscopic n(z), shells weighted by overlap counts",
)
