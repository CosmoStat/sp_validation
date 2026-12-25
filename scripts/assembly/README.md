# Assembly scripts

The assemble stage: the scripts that bring ShapePipe and PhotoPipe outputs
together into the catalogues calibrate reads. See `docs/source/stages.md`.

## The v2 collection (ShapePipe v2 + PhotoPipe DR6)

The v2 catalogue is one HATS collection: the shapes as the primary catalogue,
an index on the DR6 object ID, and two extensions, PhotoPipe's photometry and
the spectroscopic redshifts PhotoPipe matched to DR6 objects. A recipe names
its inputs and the collection (`config/assembly/v2.yaml`), and two commands
build it:

```bash
# login node: extract PhotoPipe's columns on CANFAR, stage them and the spec-z
# inputs under the directory the recipe's ${unions_data} names
CANFAR_USER=<canfar user> scripts/assembly/fetch_photopipe.sh /project/rrg-kyi/cdaley/unions/data
# compute node, in the image: shapes with OBJECT_ID, PhotoPipe, spec-z, index
python scripts/assembly/build_collection.py config/assembly/v2.yaml --workers 60
```

`fetch_photopipe.sh` needs a CADC proxy at `~/.ssl/cadcproxy.pem`; its
extract runs `extract_photopipe.py` in a CANFAR headless session beside the
tile tree, about 100 minutes from cold, and skips tiles whose files are
unchanged. For a smaller extract, name the columns. This one serves ShapePipe's
PSF color term (`bpz_dir`): ten minutes on CANFAR, 37 GB.

```bash
COLUMNS="SeqNr ALPHA_J2000 DELTA_J2000 Z_B T_B NBPZ_FILT MAG_GAAP_u MAG_GAAP_g MAG_GAAP_r MAG_GAAP_i MAG_GAAP_z MAG_GAAP_z2 EXTINCTION" \
    STAGES="extract stage" CANFAR_USER=<canfar user> scripts/assembly/fetch_photopipe.sh DIR
```

PhotoPipe's magnitudes are corrected for Galactic dust; the light as it arrives is
`MAG_GAAP_x + R_x * EXTINCTION`, with R = 4.239, 3.303, 2.285, 1.698 and 1.263 in
u, g, r, i and z.

`build_collection.py` takes about ten minutes at 60 workers and
300 GiB; the same build is the Snakemake rule `collection`
(`snakemake --profile workflow/profiles/default -s workflow/assemble/Snakefile -j 60`).
It keeps each part already on disk (`shapes/`, `photopipe/`, `specz/`) and
rebuilds the index, so a PhotoPipe rerun is: remove `photopipe/` and `specz/`
(and `collection.properties`, for the Snakemake rule), build again; the shapes
stay. A changed input never rewrites a part on its own. A new ShapePipe or
PhotoPipe version is a new recipe.

```
COLLECTION/
├── shapes/                 primary: the shape catalogue with OBJECT_ID
├── shapes_OBJECT_ID/       index: OBJECT_ID -> pixel, the default index
├── photopipe/              extension data, a collection of its own
│   ├── photopipe/          one row per shape row: _healpix_29, OBJECT_ID, the
│   │                       shape coordinates and every PhotoPipe column
│   ├── collection.properties
│   └── BUILD.json, match_by_tile.parquet, photopipe_sources.parquet
├── specz/                  extension data
│   ├── specz/              one row per shape object with a spectrum: the keys,
│   │                       Z_SPEC, Z_SPEC_ERR, Z_SPEC_CONFIDENCE, Z_SPEC_SURVEY,
│   │                       Z_SPEC_RA, Z_SPEC_DEC
│   ├── collection.properties
│   └── BUILD.json
├── photopipe.properties    the extensions, each joined to the primary on OBJECT_ID
├── specz.properties
└── collection.properties
```

The layout is the one `hats_import`'s extension split writes.

`OBJECT_ID` is the DR6 object ID in one int64,
`10**6 * tile + NUMBER` with the tile as the integer `XXXYYY`
(194.248 and `NUMBER` 32402 give 194248032402), null where `NUMBER` < 0
(`sp_validation.assembly.object_id`).

How the shapes and an extension relate:

1. **Join on the object key within the pixel.** Each extension file is on a
   pixel of the shapes, and an object is in the same pixel in both; that much
   HATS guarantees. The key is `OBJECT_ID`, which `<extension>.properties`
   names, with the join style `left`: a shape row without an extension row
   takes nulls. `sp_validation.io` and `lsdb` both join this way.
2. **PhotoPipe is dense, spec-z sparse.** A PhotoPipe pixel file holds a
   row for every row of the shape file. A spec-z file holds only the objects
   with a spectrum, and a pixel without one has no file: 4.7M rows against
   the shapes' 773M. Written dense, spec-z would repeat the four key columns
   on every shape row to carry a few columns on 0.6% of them.
3. **Row alignment is a write-side optimisation.** The build writes each
   extension file in the shape file's row order, because it builds them from
   `shapes/`. `sp_validation.io` then reads a PhotoPipe row at the same
   position as its shape row (16 s for a column over the catalogue, against
   91 s through the join), after checking the keys agree; where they do not,
   it joins (`tables.JoinedFile`). Nothing relies on the order.

**PhotoPipe.** The join is exact because ShapePipe v2 and this PhotoPipe run both number
objects with Stephen Gwyn's DR6 IDs. The `_SP_ugriz` PhotoPipe files ran on
other detections, with their own numbering, and are not used.
`PHOTOPIPE_STATUS` is 0 for a joined row, 1 when the tile has no row with that
ID, 2 when the tile has no PhotoPipe file; `MATCH_SEP_ARCSEC` records each
joined pair's separation as a check. PhotoPipe's `SeqNr` becomes
`PHOTOPIPE_SEQNR`, and the PhotoPipe columns whose names the shapes already
use take the prefix `PHOTOPIPE_` (`MAG_AUTO`, `MAGERR_AUTO`, `FLUX_RADIUS`).

**Spec-z.** PhotoPipe matched DR6 objects to a compilation of spectra on
every tile; `${unions_data}/photopipe-dr6-specz-all/` holds the result, the
per-tile `UNIONS.<tile>_ugriz_photoz_ext_specz.cat` files concatenated in tile
order into `UNIONS_DR6_ugriz_specz.cat` (4,746,631 rows, the PhotoPipe columns
of each object and the spectrum's position and redshift; from
`UNIONS_DR6_QC/` beside the tile tree), and the compilation itself,
`asc/UNIONS.<tile>_redshifts-20261019.asc` (`ra dec zspec zspec_err wspec
ref`). The table has no tile column and its `SeqNr` renumbers rows; the
object's DR6 number is `Pair_0_spec`. The build finds each row in the PhotoPipe
extension by that number and its exact position, which gives `OBJECT_ID`, and
takes the survey (`ref`) and confidence (`wspec`) from the compilation by the
spectrum's exact position. Rows pairing several objects (`N_0` > 1) or several
spectra (`N_1` > 1) average them and are left out (5,469). Of the rest,
4,733,015 are shape objects; a spectrum in a tile overlap is on the object in
each tile (4,515,100 distinct spectra).

Reading: `sp_validation.io.read_catalogue(COLLECTION, columns)` takes shape,
PhotoPipe and spec-z columns by name; a spec-z column is NaN (None for
`Z_SPEC_SURVEY`) where the object has no spectrum. `lsdb.open_catalog(COLLECTION)`
opens the primary, `catalog.load_extension("specz")` (or `"photopipe"`) joins
an extension, and `catalog.id_search(values={"OBJECT_ID": [...]})` reads only
the pixels holding those IDs (open it with `OBJECT_ID` among the columns).
`lsdb.read_hats` on an extension's properties file raises
`NotImplementedError`; `photopipe/` and `specz/` also open with
`lsdb.open_catalog` as catalogues of their own.

## Star and PSF catalogues (`build_stars.py`)

Single-exposure star detections (ShapePipe's `full_starcat_latest.hdf5`, or a
HATS star catalogue) carry no DR6 `OBJECT_ID`, which belongs to stacked-tile
detections. `build_stars.py` (`sp_validation.assembly.stars.build`) cross-matches
each star row once to the collection's shapes catalogue within 0.5″ through LSDB
and writes both release catalogues with the same LSDB HATS writer
(`sp_validation.hats.write_hats`):

```bash
python scripts/assembly/build_stars.py \
    /path/to/run1-snap3/full_starcat_latest.hdf5 \
    /path/to/run1-snap3-collection \
    /path/to/v2.0.1 \
    --snapshot /path/to/run1-snap3 \
    --ccd-list config/calibration/psf_ccds_run1.csv \
    --workers 32
```

`--ccd-list` names the CCDs whose PSF model is not used (`sp_validation.ccds`,
the list the calibrated sample's `MASK_PSF_CCD` cut reads): their star rows are
left out of `catalogs/stars/`, and an object with a used epoch on one is left
out of `catalogs/psf/`, as a galaxy is left out of the calibrated sample.

- `catalogs/stars/`: the stars held out of the PSF fit as a test (`GAIA_BINARY` 0,
  where the catalogue has that column: 1 is a binary, 2 a star not certainly
  single), with all star columns plus `EXPOSURE` and `OBJECT_ID` (nullable
  int64, null where no DR6 object lies within 0.5″). Because the shapes
  catalogue carries no margin cache, cross-matching stays within each order-5
  HEALPix pixel (~46 of 11.2M detections across the full sky sit within 0.5″ of
  a border and receive null `OBJECT_ID`).
- `catalogs/psf/`: unique matched DR6 objects passing the PSF star quality and
  structural-mask cuts (`RA`, `Dec`, `e1`, `e2`, `OBJECT_ID`). Whole-sky
  matching avoids the cross-batch tile-overlap duplicates (~2.6%) produced by
  per-campaign `extract_info.py` runs.

Both catalogues record `snapshot_name`, `snapshot_tiles`,
`snapshot_manifest_sha256` and `code_commit` in `hats.properties`.

### Joining PhotoPipe colours for galaxies and stars

Once both `catalogs/calibrated/` and `catalogs/stars/` carry `OBJECT_ID` on the
same order-5 pixels as the collection's PhotoPipe extension, colours reach
galaxies (1-to-1) and stars (many star rows per object) with the same ID join
(matched stars share their order-5 pixel with their PhotoPipe row; the few
unmatched detections — including pixel-border misses — stay null):

```python
import lsdb

phot = lsdb.open_catalog(
    "run1-snap3-collection/photopipe/photopipe",
    columns=["OBJECT_ID", "PHOTOPIPE_STATUS", "MAG_GAAP_g", "MAG_GAAP_r", "MAG_GAAP_i"],
)

# Calibrated galaxies + PhotoPipe colours (one-to-one on OBJECT_ID)
gal = lsdb.open_catalog(
    "v2.0.0/catalogs/calibrated",
    columns=["RA", "Dec", "e1", "e2", "w_des", "OBJECT_ID"],
)
gal_with_colours = gal.join(
    phot,
    left_on="OBJECT_ID",
    right_on="OBJECT_ID",
    how="left",
    suffixes=("", "_phot"),
    suffix_method="overlapping_columns",
)

# Single-exposure stars + PhotoPipe colours (many star rows to one OBJECT_ID)
stars = lsdb.open_catalog(
    "v2.0.0/catalogs/stars",
    columns=["RA", "DEC", "EXPOSURE", "HSM_G1_PSF", "HSM_G2_PSF", "OBJECT_ID"],
)
stars_with_colours = stars.join(
    phot,
    left_on="OBJECT_ID",
    right_on="OBJECT_ID",
    how="left",
    suffixes=("", "_phot"),
    suffix_method="overlapping_columns",
)
```
