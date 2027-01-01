# Forced photometry on single Pan-STARRS exposures (warps) against the stacks

Star fluxes in i on four skycells. On the stack they scatter by 3.2% around the Gaia color sequence; measured on every warp with its own PSF and averaged, by 0.9%. The public DR2 `forced_mean` PSF fluxes reach 0.8%.

Run in order, from a directory beside the ones of the parent folder (paths to the Gaia tables, skycell list and certificate are at the top of each script):

1. `list.sh` lists the public warps, `get.sh SKYCELL...` fetches them with their masks (about 0.75 GB per skycell).
2. `measure.py SKYCELL` measures stars and blank positions on the stack and every warp (1 minute, under 3 GB). It executes the PSF, sky and aperture functions of the pipeline file `ps1_tractor_jax.py` (set `SRC`).
3. `analyse.py` combines the warps and gives scatter, error shared by neighbors, and noise; `why_the_stack_is_worse.py` relates the stack error to the exposures covering each star; `stack_inputs.py` compares the stack's input list with the public warps.
4. `catalog.sh` and `public_catalog.py` test the public catalogs on the same stars; `figure.py` draws the figure.

Warp masks: use the defect bits only. The `CONV.BAD` and `CONV.POOR` bits concern PSF-matched images and would discard good stars.
