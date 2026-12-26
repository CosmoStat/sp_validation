"""Move COSMOS2020 Farmer colors to the CLAUDS + HSC scale, which removes their drift with brightness.

    python -m nz_sim.cosmos_depth.correct_colors truth.parquet cosmos2020_color_correction.csv corrected.parquet

The table (cailmdaley/narcissus, branch epona/population-colors, validation/results/) gives COSMOS2020 minus CLAUDS in
u, g, i and z against r, by r magnitude. The r fluxes are left alone.
"""

import sys

import numpy as np
import pandas as pd


def correct(truth, table):
    out = truth.copy()
    for b in "ugiz":
        shift = np.interp(truth.rmag, table["r_mag"], table[f"{b}_minus_r"])
        out[f"f_{b}"] = truth[f"f_{b}"] * 10 ** (0.4 * shift)
    return out


if __name__ == "__main__":
    source, table, target = sys.argv[1:]
    correct(pd.read_parquet(source), pd.read_csv(table, comment="#")).to_parquet(target)
