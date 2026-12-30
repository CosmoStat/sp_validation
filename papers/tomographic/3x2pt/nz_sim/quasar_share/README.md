# Can DESI quasars measure the share of source galaxies beyond z = 1.5?

Correlates galaxy positions with DESI DR1 quasars in redshift slices. No shear is read.

Environment: numpy, healpy, pyccl, astropy. Run from a working folder, two threads:

    export QUASAR_SHARE_SURVEY=survey.json
    python maps.py       # 20 s
    python spectra.py    # low-redshift galaxies x quasars, 24 jackknife regions, 5 min
    python fit.py        # magnification amplitude
    python plant.py      # plants known shares of quasars and recovers them, 30 s
    python forecast.py   # error on the share for each source bin, seconds

`survey.json` holds values that are not public and must not be committed: `footprint` (nside-64 mask), `galaxies`
(ra, dec, z, w), `quasars`, `quasar_randoms` (DESI DR1 LSS v1.5), `source_nz` (z, core below 1.5, tail above), `share`,
`share_error` (points), `density_arcmin2`, `source_bias`, `overlap_deg2`, `full_area_deg2`.

Approximations: Gaussian errors, Limber, halofit, one bias for the distant sources, fixed redshift shape of the tail.
