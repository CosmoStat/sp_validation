"""Patch scorecards: a stack's ShapePipe run against the release, on the same sky.

``catalogues`` builds patch catalogues (a stack's products calibrated the way
the release is; the release cut to the patch), ``measure`` turns one into its
data vectors (blind), ``score`` sets two side by side with the paired view of
matched galaxies, and ``figures`` draws them. ``workflow/rules/scorecard.smk``
runs the chain; see ``workflow/scorecard/README.md``.
"""
