# /// script
# requires-python = ">=3.11"
# dependencies = ["FlamingoBaryonResponseEmulator==1.1.0"]
# ///
"""Baryonic suppression of the matter power spectrum in the FLAMINGO simulations
(Schaller et al. 2024, arXiv:2410.17109), as a table for ``unions.py``.

    uv run flamingo_response.py flamingo_response.npz

``k`` in h/Mpc, ``z``, and one array (z, k) of P_hydro / P_gravity-only per model:
the calibrated one, and cluster gas fractions 8 sigma below and 2 sigma above it."""

import sys

import numpy as np
from FlamingoBaryonResponseEmulator import FlamingoBaryonResponseEmulator

MODELS = {"fiducial": 0.0, "strong": -8.0, "weak": 2.0}

emulator = FlamingoBaryonResponseEmulator()
k, z = np.geomspace(0.03, 30, 90), np.linspace(0, 3, 16)
np.savez(
    sys.argv[1],
    k=k,
    z=z,
    **{
        name: np.array([emulator.predict(k, float(v), gas, 0.0, 0.0) for v in z])
        for name, gas in MODELS.items()
    },
)
