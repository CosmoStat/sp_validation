# Does the color offset between two deep fields bias redshifts borrowed from COSMOS?

Redshifts for our sources in a deep field come from the COSMOS galaxies nearest in magnitude and color, after an offset
per color measured with DESI galaxies. In the public CLAUDS + HSC catalogs most of that offset is seeing loss in small
apertures, not calibration, so it depends weakly on magnitude and size.

- `matching.py`: colors, the offset from galaxies with spectra, neighbor redshifts.
- `offset_choices.py`: mean redshift per bin with one offset, an offset that follows magnitude, and a wider aperture.
  About one minute on two cores.

Input: CLAUDS + HSC catalogs (Desprez et al. 2023) and DESI DR1 redshifts, both public. When checking such offsets with
stars, use i > 19.3: brighter stars are saturated in HSC i.
