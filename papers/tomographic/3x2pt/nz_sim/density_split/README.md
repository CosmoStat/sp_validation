# Can splitting the sky by source density fake a redshift trend?

Simulated skies in which every part of the sky has the same source n(z). Sources are split into classes of
observed density, correlated with DESI-like references inside each class, and fitted with a shifted n(z).
The spread of the fitted slopes is the error of the real test; their mean is its bias.

Environment: numpy, scipy, healpy, numba, camb, astropy. Run from a working folder, two threads:

    export DENSITY_SPLIT_SURVEY=survey.json
    python setup_skies.py                              # needs desi_ran64.npy, writes foot.npz, shells.npz
    python references.py                               # needs desi/*.npy, writes refs.npz: the real DESI density and pattern
    python simulate.py 0 120 out/null                  # about 30 s per sky, 8 GB
    python simulate.py 200 230 out/inj SLOPE1 SLOPE2   # with a known trend
    python slopes.py

Control test: the same split on real galaxies measured without our photometry, weighted to source bin 1's n(z).

    python control_real.py && python control_fit.py    # needs control.npz (ra, dec, z, w) and desi/*.npy
    python simulate.py 0 150 out/control               # with `control_density` set in survey.json
    python control_paired.py SLOPE ERROR DIRECT        # bin 1 against the control, sky by sky

`survey.json` holds survey values that are not public and must not be committed: `density_edges` (classes, per deg2),
`mean_density`, `class_densities`, `control_density` (per deg2, control runs only), `area_deg2`, `class_areas_deg2`, `stretch_density` (seven values), `tiles` (path to per-tile densities), `source_histograms`
(n(z) counts from `cosmos_depth`) and `measured_slopes`. `desi_ran64.npy` is the count of DESI DR1 QSO randoms per nside-64 pixel.

Approximations: lognormal density, linear exponents for galaxy bias, no redshift-space distortions, no magnification.
