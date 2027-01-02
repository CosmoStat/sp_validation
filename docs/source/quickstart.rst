Quickstart
==========

This page outlines a first run; each stage links to its full guide.
It assumes ``sp_validation`` is installed (see :doc:`installation`) and that you have a
ShapePipe shear catalogue to validate.

Validation proceeds in four stages (see :doc:`stages`).

#. **Assemble.** Build the v2 HATS collection from a ShapePipe snapshot and
   PhotoPipe photometry (``workflow/rules/assemble.smk``).
#. **Calibrate.** Select, weight, and metacalibrate the shear sample from a
   recipe (``config/calibration/sample/v2.yaml``), measure tomographic n(z)
   and per-bin responses, and check multiplicative bias on image simulations.
   See :doc:`post_processing` and :doc:`response_calibration`.
#. **Validate.** Measure two-point statistics, PSF systematics, B-mode nulls,
   and covariances via ``workflow/Snakefile`` and ``cosmo_val/cat_config.yaml``.
#. **Infer.** Run the CosmoSIS / OneCovariance pipeline in ``cosmo_inference/`` to
   derive cosmological constraints.

The **User Guide** in the sidebar expands each stage, and the **API Reference** documents
the library modules you call from your own scripts and notebooks.
