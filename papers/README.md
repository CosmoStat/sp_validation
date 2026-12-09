# papers/ — one analysis per paper

Per-paper directories (`papers/<series>/<paper>/`). A tomographic paper's
directory holds its analysis: an `astra.yaml` whose outputs are everything the
paper turns into a product, a plot or a number, with the config and
presentation code only that paper needs.

What belongs here:

- **The paper's `astra.yaml`** and its sections (`analyses/<section>/`), whose
  recipes call the package, the repository's scripts or the shared `workflow/`
  rules.
- **Paper-specific config and figure code** that only makes sense for this one
  manuscript.

What does *not* belong here:

- **Reusable code** lives in `src/sp_validation/` and the shared rules in
  `workflow/`; a paper imports and composes them.
- **Decisions no one paper owns** (fiducial cosmology, blinding) and the
  universes are in the top-level `astra.yaml`.
- **Exploratory or one-off work** lives in `scratch/<you>/`.

The `non_tomographic/` papers predate this layout: they hold figure scripts
and, for `bmodes/`, a Snakemake workflow of its own.

## Layout

Papers are grouped by analysis series, and each paper keeps its scripts,
config and notebooks beside it.

```
papers/
  non_tomographic/      the v1.4 catalogue papers
    bmodes/             B-modes (Paper III)
    catalog/            v1.4 catalogue paper
    consistency/        internal consistency
    harmonic/           harmonic-space cosmic shear
    realspace/          configuration-space cosmic shear
  tomographic/          the 5000 deg² tomographic analysis
    catalog/            tomographic catalogue paper
    3x2pt/              3×2pt paper
```
