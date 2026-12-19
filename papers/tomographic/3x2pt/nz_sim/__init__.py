"""End-to-end forward simulation of the UNIONS 3x2pt redshift and weak-lensing pipeline.

Generates correlated UNIONS-like sources, LSx-like lenses, and DESI-like spectroscopic
reference catalogues from a single narcissus dark-matter lightcone, then pushes them
through SOM + clustering-redshift (w_ur) calibration, NaMaster 3x2pt C_ell estimation,
and CLOE-JAX / Nautilus cosmological inference.
"""

from .config import INJECTIONS, InjectionSpec, SimConfig

__all__ = ["INJECTIONS", "InjectionSpec", "SimConfig"]
