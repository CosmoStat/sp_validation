"""The CLOE JAX theory: angular power spectra from cloelib, under jit, vmap and grad.

Vendored, byte for byte, from ``likelihood/euclid_spt_like/`` of the Euclid x SPT
6x2pt likelihood (``cailmdaley/euclid-spt-6x2pt``, private) at commit 9e1905c2
(6 Dec 2026). Every CLOE-generic piece (the traced background and CosmoPower-JAX
P(k) table, HMcode-2020's feedback response, the Limber gather and projection)
lives in cloelib itself, on the ``cmbx`` branch of Cail Daley's fork
``cailmdaley/cloelib`` that the ``cloe`` extra pins
(:mod:`cloelib.cosmology.cosmopower_jax_traced`). Only theory is vendored: no
Euclid or SPT data, data-vector reader or configuration.

- ``cloe``: cloelib's grids, engines and CAMB background (:class:`~.cloe.Grid`).
- ``jax_vector``: :class:`~.jax_vector.JaxVector`, the theory of a data vector
  (n(z) shifts and regrid, cloelib's tracers and Limber sum, bands, chi^2) as
  pure JAX functions on cloelib's traced classes.
- ``vector``: :func:`~.vector.sparse_ells` and :func:`~.vector.interpolation_matrix`,
  the multipole nodes and their spline onto every ell. Its ``EuclidVector`` (the
  source's release reader) is not used here: :mod:`sp_validation.cloe.vector`
  reads SACC.

The files are kept identical to their source, so ``diff`` against it shows any
local change, and ruff skips this directory (``pyproject.toml``). Importing
``jax_vector`` enables JAX's 64-bit mode process-wide. The CosmoPower-JAX networks
are fetched by :mod:`sp_validation.cloe.networks`.
"""
