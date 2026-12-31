# Flux errors shared by neighboring sources in the forced Pan-STARRS photometry

Isolated Gaia stars on public PS1 3pi stacks: Gaussian-aperture flux, as the pipeline measures it, over a 3 arcsec aperture flux on the same image.

1. `pick.py` draws skycells, `get.sh` and `gaia.sh` fetch the stacks (about 140 MB per skycell for i and z) and the stars.
2. `measure.py SKYCELL BAND` writes one table per image (3 s). It executes the PSF, sky and aperture functions of the pipeline file `ps1_tractor_jax.py` (set `SRC`).
   Columns `Cstar_3` etc. are measured at the catalog position, as the pipeline does; `star_3` etc. at the star's own center.
3. `analyse.py` gives the covariance of star pairs against separation; `calib.py` the zero points against the Gaia color sequence; `checks.py` the rest; `figure.py` the figure.

**Always use the catalog position to judge the pipeline.** Stack coordinates are 0.2 arcsec off Gaia, and centering on each star makes the aperture correction look 4 to 5% too large.
