# Does the color offset between two deep fields bias redshifts borrowed from COSMOS?

Redshifts for our sources in a deep field come from the COSMOS galaxies nearest in magnitude and color, after an offset
per color measured with DESI galaxies. In the public CLAUDS + HSC catalogs most of that offset is seeing loss in small
apertures, not calibration, so it depends weakly on magnitude and size.

- `matching.py`: colors, the offset from galaxies with spectra, neighbor redshifts.
- `offset_choices.py`: mean redshift per bin with one offset, an offset that follows magnitude, and a wider aperture.
  About one minute on two cores.

Input: CLAUDS + HSC catalogs (Desprez et al. 2023) and DESI DR1 redshifts, both public. When checking such offsets with
stars, use i > 19.3: brighter stars are saturated in HSC i.

## Galaxies missing a band

How many of a source bin's galaxies lie beyond z = 1.5 when u, g or z is missing, relative to five-band galaxies.

- `contamination.py`: flags stars, blends, mask edges and odd colors that pass the catalogs' own masks.
- `missing_band_factors.py`: photo-z, bins, gold cut and distant share for each class, one row per draw, field and bin.
  About 4 minutes and 6 GB per draw for 1.5 million galaxies.

    python -m nz_sim.deep_field_colors.missing_band_factors galaxies.parquet weights.json SED/ filters.json out.csv --seeds 701 702

**Use several draws.** One draw of noise and calibration galaxies moves a factor by 5 to 15%, more than the four fields
differ from each other within a draw, because all fields share the calibration.

`galaxies.parquet` has one row per deep-field galaxy: `r`, `field` (0 to 3), total fluxes `f_u` to `f_z` in uJy with COSMOS
colors, `z_ref` and `z_spec` (COSMOS only, else NaN), and `n0` to `n9`, the redshifts of its ten nearest COSMOS galaxies.
`weights.json` is as in `cosmos_depth`, with the gold sources' histogram in `gold`.

### Which COSMOS redshifts?

All fields and draws borrow the same COSMOS redshifts, so an error there never shows in the scatter. `reference_redshifts.py`
gives each deep-field galaxy its probability of lying beyond z = 1.5 under five choices: two photo-z codes, both
calibrated with spectra, and each corrected by nearby spectra. Pass one as the column `p_beyond`, with the same seeds, and
compare the factors.

    python -m nz_sim.deep_field_colors.reference_redshifts reference.parquet neighbors.npy p_beyond.parquet

### Where are the distant galaxies?

`distant_redshifts.py` gives the redshift distribution beyond z = 1.5 of each source bin, for two photo-z codes, raw and
corrected by nearby spectra. Its table has one row per deep-field galaxy: `field`, `weight` and `bin` (0 if none).

    python -m nz_sim.deep_field_colors.distant_redshifts bins.parquet reference.parquet neighbors.npy out.csv
