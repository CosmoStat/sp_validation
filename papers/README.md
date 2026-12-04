# papers/ — final-figure assembly

Per-paper directories (`papers/<series>/<paper>/`) for turning analysis products into the
figures that go into a manuscript. Presentation, not analysis: PDF output,
colour, layout, panel composition — all tied to one paper.

What belongs here:

- **Final-figure assembly** that reads finished products from `results/` and
  emits publication-ready figures. A paper may compose the shared `workflow/`
  rules (with its own config and output `prefix`), or it may never touch
  Snakemake at all.
- **Paper-specific config and presentation code** that only makes sense for this
  one manuscript.

What does *not* belong here:

- **The analysis itself** — producing catalogues, correlation functions,
  covariances, chains, and diagnostic plots — lives in `workflow/`. The boundary
  is the inputs to a figure: everything up to that point is analysis.
- **Exploratory or one-off work** lives in `scratch/<you>/`.

## Layout

Papers are grouped by analysis series, and each paper keeps its scripts,
config and notebooks beside it.

```
papers/
  non_tomographic/      the v1.4 catalogue papers
    bmodes/             B-modes (Paper III)
    catalog/            v1.4 catalogue paper
    consistency/        internal consistency
    cosmo_val/          catalogue cosmology-validation suite
    harmonic/           harmonic-space cosmic shear
    realspace/          configuration-space cosmic shear
  tomographic/          the 5000 deg² tomographic analysis
    catalog/            tomographic catalogue paper
    3x2pt/              3×2pt paper
```
