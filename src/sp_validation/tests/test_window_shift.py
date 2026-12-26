"""The clustering-style shift fit of nz_sim.cosmos_depth recovers known shifts and ignores what lies outside its window."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "papers" / "tomographic" / "3x2pt")
)

from nz_sim.cosmos_depth.window_shift import WINDOWS, window_shift  # noqa: E402

DZ = 0.02
Z = np.arange(0.01, 2.0, DZ)


def gauss(mean, sigma=0.1):
    return np.exp(-0.5 * ((Z - mean) / sigma) ** 2)


@pytest.mark.parametrize("weights", ["even", "poisson"])
@pytest.mark.parametrize("shift", [-0.01, 0.01])
def test_recovers_a_known_shift(shift, weights):
    fitted = window_shift(gauss(0.45 + shift), gauss(0.45), DZ, WINDOWS[1], weights)
    assert fitted == pytest.approx(shift, abs=1.5e-3)


def test_a_distant_tail_moves_the_mean_but_not_the_fit():
    n0 = gauss(0.28)
    n1 = n0 + 0.2 * gauss(1.6)
    assert np.average(Z, weights=n1) - np.average(Z, weights=n0) > 0.1
    assert window_shift(n1, n0, DZ, WINDOWS[0]) == pytest.approx(0, abs=1e-6)
