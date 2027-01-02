# Does one magnification slope for every reference galaxy bias the DES Y6 clustering redshifts?

Public data only: the published points of arXiv:2510.23565 (`points.json`, read from its vector figure) and DES's
released source n(z) samples (`desy6_source_redshift.h5`, 390 MB, y6a2 data release). No UNIONS data.

    export DES_Y6_SOURCE_NZ=/path/to/desy6_source_redshift.h5
    python checks.py       # magnification terms against CCL (0.4%)
    python correlation.py  # correlation between source bins preferred by the points (0.4 galaxies, 0.6 quasars)
    python planted.py      # bias of the mean redshifts for data made with known slopes; the result to quote
    python excess.py       # the excess at z > 0.8 in bins 1 and 2, with and without magnification
    python modes.py        # reweighting on the real points; see the warning
    python dump.py && python figure.py

`elg_slices.py` is a second test: DESI emission-line galaxies cause the low offset of the clustering-alone estimator on
DES. It also needs DES_WZ, the folder with our DES x DESI pair counts.

`core.py` of the parent folder is imported, so HSC_DESI_REPO must be set as explained there.

**Warning on `modes.py`:** the released samples include the clustering selection and the blending correction, and this
likelihood does not reproduce the upward shift DES reports. Use `planted.py` for the size of the bias.

The DESI numbers in the third panel of `figure.py` come from the same figure of the paper and from our own pair counts.
Environment: numpy, scipy, pandas, pyarrow, h5py, pyccl, matplotlib. Seconds to a minute per script, under 3 GB.
