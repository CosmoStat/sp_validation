# MzLS z in the UNIONS aperture

Measures MzLS z on Legacy Surveys DR9 coadds in a Gaussian aperture at known positions, and compares the photo-z of galaxies
without a z band with the present method (Legacy z scaled by r / Legacy r). Field: ELAIS-N1. No shear is read.

    export MZLS_SCALING_CONFIG=config.json PYTHONPATH=..       # predict.py and the config of ../README.md
    python prep.py                          # sources, sizes, Legacy match
    python aperture.py z BRICK ...          # 5 s and under 1 GB per brick; also r
    python psf_correction.py BRICK ...      # needed: one PSF per brick leaves 5% errors shared over an arcminute
    python calibrate.py                     # aperture to total, real errors
    python photoz.py 0                      # about 2 min per draw of 16,000 galaxies
    python score.py
    python r_filter_test.py mega 0          # same test with MegaCam r in place of HSC r; about 2 min per draw

Extra config entries: `deep_fits` (CLAUDS + HSC catalogue), `filters.megacam_r` (CFHT MegaCam r curve) and `matched` (output of `../match.py`). DR9 north coadds go in
`coadd/`: image, invvar and psfsize in z and r, and maskbits. Use bricks fully inside the deep field.
