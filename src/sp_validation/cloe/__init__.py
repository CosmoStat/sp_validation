"""UNIONS likelihoods on CLOE's theory in JAX: differentiable, batched, fast.

- :mod:`.theory`: the vendored CLOE JAX theory (cloelib traced by JAX, with the
  separable :mod:`.theory.cloelib_patches`).
- :mod:`.vector`: data vectors as linear maps of C_ell (SACC bandpower windows,
  xi+-, gamma_t, w, COSEBIs), :class:`~.vector.Theory`, :func:`~.vector.predict`,
  :func:`~.vector.box_edge_fraction`, and scale cuts.
- :mod:`.probe`: the likelihood of a SACC as a cloerun probe (nested sampling).
- :mod:`.survey`, :mod:`.covariance`, :mod:`.forecast`: a harmonic 3x2pt survey,
  its coupled-bandpower covariance, and the forecast steps
  (``workflow/cloe/Snakefile``).
- :mod:`.networks`: the CosmoPower-JAX networks, fetched by checksum.

GLASS 3x2pt mocks of a survey are :mod:`sp_validation.mocks.glass_3x2pt`.
"""

__all__ = ["Theory", "Vector", "box_edge_fraction", "cut", "predict"]


def __getattr__(name):
    if name in __all__:
        from . import vector

        return getattr(vector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
