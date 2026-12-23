"""Rows seen in r and not in g or i are flagged, and a mask config cuts them."""

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from sp_validation import masks, seen_only_in_r
from sp_validation.sample import pipeline

# r flux, g and i fluxes, their error, observed in g: an asteroid, a galaxy,
# a red galaxy seen in i, a faint row g and i are too shallow for, one g has no
# data for, and one without r flux.
R = np.array([10.0, 10, 10, 1, 10, -1])
G = np.array([0.1, 6, 0.5, 0, 0, 0])
I_FLUX = np.array([-0.2, 12, 14, 0, 0, 0])
ERROR = np.full(6, 0.5)
IN_G = np.array([1, 1, 1, 1, 0, 1], bool)
ONLY = np.array([1, 0, 0, 0, 0, 0], bool)


def rows(own):
    """The rows above in ShapePipe's photometry, or in PhotoPipe's."""
    flux, seen = dict(g=G, r=R, i=I_FLUX), dict(g=IN_G, r=IN_G | True, i=IN_G | True)
    out = {}
    for b in "gri":
        if own:
            out |= {
                f"FLUX_SW_{b}": flux[b],
                f"FLUXERR_SW_{b}": ERROR,
                f"OK_{b}": seen[b],
            }
            continue
        extinction = dict(g=0.4, r=0.25, i=0.2)[b]
        unit = 10 ** (0.4 * (seen_only_in_r.ZEROPOINT[b] - extinction))
        out |= {
            f"FLUX_GAAP_{b}": flux[b] * unit,
            f"FLUXERR_GAAP_{b}": ERROR * unit,
            f"FLAG_GAAP_{b}": np.where(seen[b], 0, 1),
            f"EXTINCTION_{b}": np.full(6, extinction),
        }
    return out


@pytest.mark.parametrize("own", [True, False])
def test_flag(own):
    npt.assert_array_equal(seen_only_in_r.flag(rows(own)), ONLY)


@pytest.mark.parametrize("own", [True, False])
def test_a_mask_config_cuts_on_it(own):
    cut = dict(col_name="SEEN_ONLY_IN_R", label="", kind="equal", value=False)
    config = dict(
        dat=[cut],
        metacal=dict(
            gal_snr_min=7,
            gal_snr_max=500,
            gal_rel_size_min=0.2,
            gal_rel_size_max=9,
            gal_size_corr_ell=False,
        ),
    )
    data = rows(own)
    npt.assert_array_equal(masks.catalogue_selection(config, pd.DataFrame(data)), ~ONLY)
    read = pipeline.source_columns(config, list(data))
    assert set(data) <= set(read) and "SEEN_ONLY_IN_R" not in read
