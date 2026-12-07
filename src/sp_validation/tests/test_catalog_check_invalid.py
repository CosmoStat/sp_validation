"""check_invalid reports invalid-object counts as a percentage."""

import io

import numpy as np

from sp_validation import catalog


def test_check_invalid_percentage():
    dd = np.zeros(8, dtype=[("PSF_G1", "f8")])
    dd["PSF_G1"][:2] = -10
    stats = io.StringIO()

    catalog.check_invalid(dd, ["PSF_G1"], [-10], stats, name=["PSF"])

    assert stats.getvalue() == "Invalid PSF found for 2/8 = 25.000% objects\n"
