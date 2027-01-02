# Errors from neighbors in the forced Pan-STARRS photometry

Zero-flux fake sources beside real neighbors, measured with the pipeline's own functions: what comes back is the error.

1. `cells.txt` lists skycells; `get.sh` fetches the i and z stacks, `legacy.py` the Legacy DR9 sources with their shapes.
2. `measure.py SKYCELL [FITSDIR] [OUTDIR]` (20 s, under 3 GB) writes real sources and fakes. `near` is 0 for fakes away from any source, 1 beside a fitted neighbor, 2 beside a bright neighbor outside the stamp. `PSF_PIX` and `STAMP_MIN` change the PSF and stamp sizes.
3. `analyse.py OUTDIR`, then `outside_the_stamp.py OUTDIR`; `catalog_cut.py` tests the recommended cut, `check_against_production.py` compares with `process_skycell`, `figure.py` draws the figure.

Needs `ps1_tractor_jax.py` (`calumhrmurray/unions_3x2pt`, branch `epona/ps1-position-offset`) and its renderer on `PYTHONPATH`, and the CLAUDS + HSC catalog of ELAIS-N1. Paths at the top of each file are those of the machine it ran on.

Until 2 January 2027 `measure.py` used the Legacy shapes without conversion, as the release did: long galaxies were turned by 90 degrees and too large. The conversion follows `pixel_frame_shapes` in the pipeline and holds away from the pole.

## `without_bright_sources/`

The same sources and fakes, fitted after bright sources are taken out of the image.

- `clean.py`: removes every source brighter than a limit with its own ring profile (about 10 s per band and skycell). Use the cleaned image only for faint sources near a bright one: it moves the zero level of empty sky by 0.01 to 0.02 nMgy.
- `measure.py SKYCELL FITSDIR OUTDIR`: `LIM` is the magnitude limit (0 switches the cleaning off), `SIGN=1 CIRC=0` gives the shapes of the release, `INJ=2` adds sources of known flux before the cleaning. It reads the sources and fakes written by `../measure.py`.
- `cmp.py`, `chk.py`, `cutset.py`, `shape.py`: comparisons. `shape_direction.py`: Legacy ellipticities against image moments.
