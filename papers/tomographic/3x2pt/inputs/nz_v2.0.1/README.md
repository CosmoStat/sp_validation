# Redshift distributions of UNIONS v2.0.1 sources and LSx v0.92 lenses

Made by `nz/run_unions_lsx.py` and `nz/write_modes.py`: the color map calibrated with clustering against DESI DR1, sources with the measured share above z 1.5 (`nz/tail.py`) and conditioned on the deep redshifts of a second field, GOODS-N. The three files go together, since the modes are deviations about the two tables.

- `nz_sources.txt`, `nz_lenses.txt`: redshift, then one column per bin.
- `nz_modes.npz`: nine modes that move every bin's n(z), with a unit Gaussian prior (`probe.nz_modes`). They replace the priors on each bin's shift and width. Lens widths can move by 4 to 5% (2% in the first bin, whose width the data do not see), since a simulated sky with photo-z as good as LSx's missed one by 8% (`nz/lens_error.py`).

Calibrated on v2.0.0's galaxies. v2.0.1 drops 0.2% of them, evenly across the bins.
