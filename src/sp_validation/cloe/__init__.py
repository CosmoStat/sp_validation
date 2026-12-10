"""UNIONS likelihoods on CLOE's theory in JAX: differentiable, batched, fast.

- :mod:`.theory`: the vendored CLOE JAX theory, a thin data-vector layer on the
  traced classes of the pinned cloelib fork.
- :mod:`.vector`: data vectors as linear maps of C_ell (SACC bandpower windows,
  xi+-, gamma_t, w, COSEBIs), :class:`~.vector.Theory`, :func:`~.vector.predict`,
  :func:`~.vector.box_edge_fraction`, and scale cuts.
- :mod:`.probe`: the likelihood of a SACC as a cloerun probe (nested sampling).
- :mod:`.networks`: the CosmoPower-JAX networks, fetched by checksum.
"""

__all__ = ["Theory", "Vector", "box_edge_fraction", "cut", "predict"]


def __getattr__(name):
    if name in __all__:
        from . import vector

        return getattr(vector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
