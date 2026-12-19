"""Unit and parity tests for jax_nlbias.py FAST-PT b3nl co-evolution normalisation."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

LENS_DIR = Path(__file__).resolve().parent
if str(LENS_DIR) not in sys.path:
    sys.path.insert(0, str(LENS_DIR))

from jax_nlbias import coevolution_bias, eft_galaxy_power_spectra  # noqa: E402


def test_coevolution_bias_fastpt_normalisation() -> None:
    """In FAST-PT sig3nl normalisation (sig3nl = 64/315 * sigma_3^2 * P_L),
    local Lagrangian co-evolution requires b3nl = b1 - 1 (NOT 32/315 * (b1 - 1))."""
    b1 = jnp.asarray([1.0, 1.35, 1.5, 2.1], dtype=jnp.float64)
    bs2, b3nl = coevolution_bias(b1)
    np.testing.assert_allclose(np.asarray(bs2), -(4.0 / 7.0) * (np.asarray(b1) - 1.0), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(b3nl), np.asarray(b1) - 1.0, rtol=1e-14)


def test_eft_galaxy_power_spectra_matches_saito2014_normalisation() -> None:
    """Verify P_gg and P_gm with FAST-PT sig3nl and b3nl = b1 - 1 match Saito+14's
    2 b1 b3nl_Saito sigma_3^2 P_L and b3nl_Saito sigma_3^2 P_L (b3nl_Saito = 32/315 (b1 - 1))
    identically to machine precision."""
    rng = np.random.default_rng(7)
    nk = 32
    k = jnp.geomspace(1e-2, 1.0, nk)
    D_z = jnp.asarray([1.0, 0.85], dtype=jnp.float64)
    P_dd = jnp.asarray(rng.uniform(10.0, 1000.0, size=(2, nk)), dtype=jnp.float64)
    # Saito+14 sigma_3^2(k) * P_L(k)
    sigma3_sq_Pl = jnp.asarray(rng.uniform(-50.0, -1.0, size=(nk,)), dtype=jnp.float64)
    # FAST-PT sig3nl absorbs the factor 64/315 = 2 * 32/315
    fastpt_sig3nl = (64.0 / 315.0) * sigma3_sq_Pl
    zeros = jnp.zeros((nk,), dtype=jnp.float64)
    kernels = {
        "Pd1d2": zeros,
        "Pd2d2": zeros,
        "Pd1s2": zeros,
        "Pd2s2": zeros,
        "Ps2s2": zeros,
        "sig3nl": fastpt_sig3nl,
        "sig4": jnp.asarray(0.0, dtype=jnp.float64),
    }

    b1 = jnp.asarray(1.65, dtype=jnp.float64)
    b2 = jnp.asarray(0.0, dtype=jnp.float64)
    P_gg, P_gm = eft_galaxy_power_spectra(
        P_dd, kernels, D_z, k, b1=b1, b2=b2, coevolution=True
    )

    b3nl_saito = (32.0 / 315.0) * (b1 - 1.0)
    D4 = (D_z**4)[:, None]
    expected_P_gg = (b1**2) * P_dd + 2.0 * b1 * b3nl_saito * D4 * sigma3_sq_Pl[None, :]
    expected_P_gm = b1 * P_dd + b3nl_saito * D4 * sigma3_sq_Pl[None, :]

    np.testing.assert_allclose(np.asarray(P_gg), np.asarray(expected_P_gg), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(P_gm), np.asarray(expected_P_gm), rtol=1e-14, atol=1e-14)
