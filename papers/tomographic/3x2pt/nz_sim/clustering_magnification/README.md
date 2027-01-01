# Is the magnification correction of the HSC Y3 x DESI clustering redshifts complete?

Uses only public data: the measurements released with arXiv:2511.18133 and COSMOS2020. No UNIONS data.

Environment: numpy, scipy, pandas, pyarrow, pyccl, matplotlib. Two threads, seconds to a minute per script.

    curl -L https://github.com/JeanCHDJdev/desi-y3-hsc/archive/HEAD.tar.gz | tar xz && mv desi-y3-hsc-* desi-y3-hsc
    export HSC_DESI_REPO=desi-y3-hsc
    python reproduce.py      # the released correction, reproduced to better than 1%
    python against_ccl.py    # magnification terms against CCL's own tracers
    python known_answer.py   # simulated bins: no, released and full correction
    python source_slopes.py  # count slopes at i = 24.5; needs cosmos_i.csv (query below)
    python shifts_and_s8.py  # change of the mean redshifts and of S8
    python figure.py

`cosmos_i.csv`, from the IRSA TAP service: SELECT id,hsc_i_flux_auto,hsc_i_flux_aper2,hsc_i_flux_aper3,flag_combined,
lp_type,lp_zbest,ez_z_phot FROM cosmos2020c WHERE hsc_i_flux_auto>0.33 AND flag_combined=0

`full.py` holds the complete correction: every redshift of the source n(z) enters, and foreground matter is taken at the
angle of the measurement. `core.py` holds the released one and its inputs.

Approximations: Limber, halofit, linear bias in the magnification terms; positive splines imitate the paper's fit.
