# Do the HSC Y3 x DESI clustering redshifts carry the ELG fiber deficit?

DESI gives fibers to red galaxies first, so ELGs near a red galaxy are often not observed, and sources at the redshift of
the red galaxies seem to avoid ELGs. The size is taken from the DES Y6 source bins (DESI DR1), scaled by the overlap of each
source bin with the red galaxies, and fitted to the HSC points, which use DR2 ELGs. Public data only, no UNIONS data.

    export HSC_DESI_REPO=...      # absolute path, see the README of the parent folder
    export DES_Y6_SOURCE_NZ=...   # desy6_source_redshift.h5, y6a2 data release
    python deficit.py   # deficit on DES, amplitude in HSC bins 3 and 4, mean redshift with and without ELGs; one minute
    python errors.py    # scatter of the released points against their errors where a bin holds no galaxies
    python figure.py

`des_x_elg.json`: correlation w of the four DES source bins with DR1 ELGs at 1.1 < z < 1.6, errors e, angles th in arcmin.
`lrg_dr1_nz.txt`: redshift, weighted count of DR1 LRGs in the north per 0.05 in redshift.
