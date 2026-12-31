"""Pure-JAX CLOE theory and likelihood stack for UNIONS cosmic shear and 3x2pt.

Modules form a strict one-way dependency DAG:

- :mod:`.networks`: checksum-verified CosmoPower-JAX emulator weights.
- :mod:`.operators`: pure-NumPy linear ``C_ell`` maps (splines, Wigner-d, Hankel, COSEBIs).
- :mod:`.priors`: correlated Gaussian prior transforms (:class:`~.priors.GaussianTransform`).
- :mod:`.systematics`: redshift shifts (:class:`~.systematics.NzShiftModel`) and
  composable additive systematics (:class:`~.systematics.PsfLeakage`).
- :mod:`.data`: :class:`~.data.DataVector`, :class:`~.data.Block`, :func:`~.data.cut`,
  and the two-point statistic registry (:data:`~.data.STATISTICS`).
- :mod:`.theory`: :class:`~.theory.CloeTheory`, :func:`~.theory.predict`,
  :func:`~.theory.predict_cl`, and :func:`~.theory.in_emulator_box`.
- :mod:`.likelihood`: :class:`~.likelihood.Likelihood`, :class:`~.likelihood.ParameterSpace`,
  :func:`~.likelihood.reads`, and :func:`~.likelihood.box_edge_fraction`.
- :mod:`.probe`: ``cloerun`` external-probe interface for nested sampling.
- :mod:`.survey`: harmonic 3x2pt forecast survey specification.
- :mod:`.covariance`: NaMaster Gaussian and ``pyccl`` SSC harmonic 3x2pt covariance.
"""

from importlib import import_module

_EXPORTS = {
    "Block": ".data",
    "DataVector": ".data",
    "POINT_MASS_MODES": ".data",
    "cut": ".data",
    "point_mass_geometric_weights": ".data",
    "point_mass_icov": ".data",
    "point_mass_templates": ".data",
    "BARYON_PRIOR_PRESETS": ".priors",
    "GaussianTransform": ".priors",
    "LSX_BARYON_PRIOR": ".priors",
    "WIDE_GAS_BARYON_PRIOR": ".priors",
    "NonlinearBiasEngine": ".nlbias",
    "TATTEngine": ".tatt",
    "ClusteringSlope": ".systematics",
    "PsfLeakage": ".systematics",
    "CloeTheory": ".theory",
    "in_emulator_box": ".theory",
    "predict": ".theory",
    "predict_cl": ".theory",
    "Likelihood": ".likelihood",
    "ParameterSpace": ".likelihood",
    "box_edge_fraction": ".likelihood",
    "reads": ".likelihood",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        mod = import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
