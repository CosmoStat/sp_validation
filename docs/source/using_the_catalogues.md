# Using the weak-lensing catalogues

This tutorial shows how to *use* a public UNIONS/CFIS ShapePipe weak-lensing
catalogue from a downstream analysis: how to open it, inspect its contents,
measure a shear–shear correlation function, and — for the extended catalogue —
how to apply the metacalibration corrections yourself.

> **Author:** Martin Kilbinger \<martin.kilbinger@cea.fr\>
>
> The ShapePipe core team: Axel Guinot, Sam Farrens, Tobias Liaudat.
>
> ShapePipe is publicly available at <https://github.com/CosmoStat/shapepipe>.
> See [arXiv:2204.04798](https://arxiv.org/abs/2204.04798) for the analysis of
> an earlier version of the catalogue.

```{note}
The examples below target catalogue **v1.0** (April 2022), which is distributed
as FITS. From ShapePipe catalogue **v1.4.1** onward the comprehensive catalogue
ships as one HDF5 file holding two row-aligned datasets, `data` and `data_ext`.
Open it with `h5py`, or read it as one table with
{func}`sp_validation.io.read_catalogue`, which joins the two datasets and
presents the columns under the current ShapePipe names. The cut catalogues of
those releases remain FITS, and the same function reads them. The calibration
recipe is unchanged. [Catalogue columns](catalogue_columns.md) lists the
columns sp_validation reads and how to read a catalogue with other names.
```

Two catalogues are released for each version, and they are used very
differently:

- a **base** catalogue, already calibrated and meant to be used *as is*;
- an **extended** catalogue, which carries the metacalibration information and
  must be *calibrated before use* (and may be cut beforehand).

```python
# Required python libraries and settings
import numpy as np
from astropy.io import fits
import matplotlib.pylab as plt

plt.rcParams["font.size"] = 20

# Optional: to compute the example shear–shear correlation functions
import treecorr

# Catalogue name base and version
cat_base = "unions_shapepipe"
year = 2022
version = "v1.0"
```

## 1. Base calibrated catalogue

This catalogue should be used **as is**. The shear estimates are calibrated for
the entire catalogue, so:

- do **not** match it to another sample (e.g. spectroscopic galaxies, or a
  LensFit catalogue);
- do **not** apply property-dependent cuts (e.g. in magnitude).

Selections that do *not* correlate with galaxy properties — spatial sub-areas,
regions around clusters, and so on — are fine. If you need property-dependent
cuts, recalibrate using the extended catalogue (Section 2).

Tomographic bins are property-dependent samples, and each has its own response.
In v2.0.0+, the catalogue carries whole-sample calibrated `e1`, `e2` on disk,
while its HATS header (`calibration` property, exposed on `cat.record` by
`sp_validation.io.open_catalogue` and on
`lsdb.open_catalog(path).hc_structure.catalog_info.model_extra["calibration"]`)
stores the whole-sample response `R`, the weight scheme (`weights`; weight
column `w_<weights>`), the 20 × 20 weight table, and each tomographic bin's
response under `bins.records["k"]`. Recalibrate each tomographic bin at
measurement with `sp_validation.response.calibrated_shear` (which calls
`response.recalibrate` and subtracts the bin's weighted mean, as `cosmo_val`
does; see [Response per sample](response_calibration.md#response-per-sample)).

### Open the file and inspect it

```python
cat_name = f"{cat_base}_{year}_{version}.fits"
print(f"Opening base catalogue {cat_name}...")
hdu_list = fits.open(cat_name)
data = hdu_list[1].data

data.dtype.names  # column names
len(data)  # number of objects
hdu_list[0].header  # primary header (global calibration quantities)
hdu_list[1].header  # table header (column units)
```

### Example 1: magnitude distribution

```python
plt.hist(data["mag"], bins=100, range=(19, 26))
plt.xlabel("$r$-band magnitude")
_ = plt.ylabel("frequency")
```

### Example 2: shear–shear correlation function

Build a TreeCorr configuration, taking the coordinate units straight from the
FITS header so RA and Dec are interpreted correctly:

```python
coord_unit = hdu_list[1].header["TUNIT1"]
if coord_unit != hdu_list[1].header["TUNIT2"]:
    raise ValueError("Units for RA and Dec should be equal")

sep_unit = "arcmin"
TreeCorrConfig = {
    "ra_units": coord_unit,
    "dec_units": coord_unit,
    "min_sep": "1",
    "max_sep": "200",
    "sep_units": sep_unit,
    "nbins": 20,
}
```

Create the catalogue and correlation objects, then process (this can take a few
minutes):

```python
cat_gal = treecorr.Catalog(
    ra=data["RA"],
    dec=data["Dec"],
    g1=data["e1"],
    g2=data["e2"],
    w=data["w"],
    ra_units=coord_unit,
    dec_units=coord_unit,
)
gg = treecorr.GGCorrelation(TreeCorrConfig)
gg.process(cat_gal, cat_gal)
```

```python
plt.figure(figsize=(14, 8))
plt.errorbar(gg.meanr, gg.xip, yerr=np.sqrt(gg.varxip), label=r"$\xi_+$")
plt.errorbar(gg.meanr, gg.xim, yerr=np.sqrt(gg.varxim), label=r"$\xi_-$")
plt.loglog()
plt.legend()
plt.xlabel(rf"$\theta$ [{sep_unit}]")
_ = plt.ylabel(r"$\xi_\pm(\theta)$")
```

## 2. Extended catalogue

This catalogue must be **calibrated before use**.
A cut catalogue holding per-object R_g and one global selection response cannot recalibrate a changed sample or weight scheme: the selection response of the new population needs the five metacal branches.
Moreover, appending the 35 five-branch metacalibration columns to the `NOSHEAR`-selected rows of `catalogs/calibrated/` still cannot reproduce the pipeline response: omitting the +2.7% (`v2.0.0`) to +2.9% (`candidate_995`) of rows that pass a sheared branch while failing `NOSHEAR` shifts `R_joint` by −3.9% on `v2.0.0` (halving `R_selection`) and by +3.1% on `candidate_995`.
Keeping the five-branch union of rows plus those 35 columns grows the zstd-3 Parquet calibrated catalogue 4.29× on `v2.0.0` (16.0 GB → 68.6 GB in native `float64`; 46.7 GB or 2.92× in `float32`/`int16`) and 3.93× on `candidate_995` (2.28× in `float32`/`int16`), mixes ~3% non-`NOSHEAR` rows into the use-as-is catalogue, and still cannot recalibrate looser cuts.
Calibrate custom selections from the parent five-branch comprehensive HATS catalogue — whose columnar Parquet layout lets LSDB read only the needed columns — with {func}`sp_validation.response.calibrate_catalogue`, with the cuts of the new sample and `weight_scheme: des` (or `iv`).
See [Response definitions](response_calibration.md).
The recipe below explains the released columns; its reuse of a global R_s after new cuts is not a valid new calibration.

### Open the file

```python
cat_ext_name = f"{cat_base}_extended_{year}_{version}.fits"
print(f"Opening catalogue {cat_ext_name}...")
hdu_list_ext = fits.open(cat_ext_name)
data_ext = hdu_list_ext[1].data

data_ext.dtype.names  # column names
len(data_ext)  # number of objects
```

### Step 1 — Select the (sub-)sample

The calibration depends on the properties of the galaxy sample, so it must be
carried out *after* selecting the sample. The dummy example below keeps
everything; uncomment a line to apply a real selection.

```python
mask = np.full(len(data_ext), True)

# Other examples:
# mask = data_ext['mask_extern'] == 0  # LensFit-unmasked regions
# mask = data_ext['patch'] == 3        # objects in patch P3
# mask = data_ext['mag'] < 23.5        # r-band magnitude cut

n_kept, n_all = np.count_nonzero(mask), len(data_ext)
print(f"Keeping {n_kept}/{n_all} = {n_kept / n_all * 100:.1f}% objects")
data_ext_sub = data_ext[mask]
```

### Step 2 — Compute the biases

**Additive bias.** For a survey as large as UNIONS/CFIS the mean shear over the
observed area is an excellent approximation to zero, so the additive bias is the
weighted mean of the uncalibrated ellipticities (also stored in the FITS header
for the full sample):

```python
c = np.empty(2)
for comp in (0, 1):
    c[comp] = np.average(data_ext_sub[f"e{comp + 1}_uncal"], weights=data_ext_sub["w"])

print("Additive bias")
for comp in (0, 1):
    print(f"c_{comp + 1} = {c[comp]:.3g}")
```

**Multiplicative bias.** In metacalibration this is a 2×2 matrix
$R = R_g + R_\mathrm{s}$, the sum of the shear response $R_g$ and the selection
response $R_\mathrm{s}$. Both are also stored in the header for the full sample.

The per-galaxy shear response is part of the extended catalogue, so the
ensemble $R_g$ is computed *after* the sub-sample selection:

```python
R_g = np.empty((2, 2))
for idx in (0, 1):
    for jdx in (0, 1):
        R_g[idx, jdx] = np.average(
            data_ext_sub[f"R_g{idx + 1}{jdx + 1}"], weights=data_ext_sub["w"]
        )

print("Shear response matrix R_g =")
print(np.matrix(R_g))
```

The selection response was pre-computed for the *entire* sample and cannot be
obtained per galaxy.
Do not reuse it for a new selection or weight identity: its small magnitude does not bound the error introduced by doing so.
The following arithmetic is valid only for the original, unchanged population with matching calibration weights.

```python
R_s = np.empty((2, 2))
for idx in (0, 1):
    for jdx in (0, 1):
        R_s[idx][jdx] = hdu_list_ext[0].header[f"R_S{idx + 1}{jdx + 1}"]

print("Selection response matrix R_s =")
print(np.matrix(R_s))

R = R_g + R_s
print("Total response matrix R =")
print(np.matrix(R))
```

### Step 3 — Apply the calibration

The observed and true shear are related by $\gamma^\mathrm{obs} = R\,\gamma + c$.
Subtract the additive term and multiply by the inverse total response:

```python
e_uncal_minus_c = np.array(
    [
        data_ext_sub["e1_uncal"] - c[0],
        data_ext_sub["e2_uncal"] - c[1],
    ]
)
e_cal = np.linalg.inv(R).dot(e_uncal_minus_c)
```

As a cross-check (valid *only* when no cut was applied), the first calibrated
shears computed by hand should match those in the base catalogue:

```python
print(e_cal[:, 0:3])
print(data["e1"][0:3], data["e2"][0:3])
```

## 3. v2 HATS catalogues and PhotoPipe colours

ShapePipe v2 catalogues are [HATS](https://hats.readthedocs.io) directories
partitioned on HEALPix order 5 and keyed by the DR6 integer `OBJECT_ID`
(`10**6 * tile_key + NUMBER`). Every derived catalogue (`catalogs/calibrated`,
`catalogs/stars`, `catalogs/psf`) is written through LSDB on the same pixels as
the v2 collection (`shapes` + `photopipe` + `specz`).

### Joining PhotoPipe colours to galaxies and stars

Because `catalogs/calibrated` and `catalogs/stars` both carry `OBJECT_ID` (for
stars, assigned once at assembly by a 0.5″ cross-match to the stacked DR6
objects; null where unmatched, including the ~4×10⁻⁶ of detections whose
nearest object lies across an order-5 pixel border because `shapes` has no
margin cache), attaching PhotoPipe GAaP photometry uses the
same `OBJECT_ID` join for galaxies (one-to-one) and stars (many single-exposure
detections per DR6 object):

```python
import lsdb

phot = lsdb.open_catalog(
    "run1-snap3-collection/photopipe/photopipe",
    columns=[
        "OBJECT_ID",
        "PHOTOPIPE_STATUS",
        "MAG_GAAP_u",
        "MAG_GAAP_g",
        "MAG_GAAP_r",
        "MAG_GAAP_i",
        "MAG_GAAP_z",
    ],
)

# Galaxies (one row per DR6 object)
gal = lsdb.open_catalog(
    "v2.0.0/catalogs/calibrated",
    columns=["RA", "Dec", "e1", "e2", "w_des", "OBJECT_ID"],
)
gal_phot = gal.join(
    phot,
    left_on="OBJECT_ID",
    right_on="OBJECT_ID",
    how="left",
    suffixes=("", "_phot"),
    suffix_method="overlapping_columns",
)

# Stars (many single-exposure rows per DR6 object; unmatched rows have null OBJECT_ID)
stars = lsdb.open_catalog(
    "v2.0.0/catalogs/stars",
    columns=["RA", "DEC", "EXPOSURE", "HSM_G1_PSF", "HSM_G2_PSF", "OBJECT_ID"],
)
stars_phot = stars.join(
    phot,
    left_on="OBJECT_ID",
    right_on="OBJECT_ID",
    how="left",
    suffixes=("", "_phot"),
    suffix_method="overlapping_columns",
)
```

For bulk column reads into NumPy inside validation pipelines, use
{func}`sp_validation.io.read_catalogue` (pyarrow); use `lsdb` for spatial
queries, cross-matches, remote VOSpace reads, and writing derived HATS
catalogues.

### Exporting HATS catalogues to FITS

`hats-to-fits` writes a whole HATS catalogue, a sky region, or a subset of
columns as FITS, reading pixel by pixel from a local directory or straight from
VOSpace (with a CADC proxy certificate from `cadc-get-cert`).
Without sp_validation, copy the one file `src/sp_validation/hats_to_fits.py` and
write `uv run hats_to_fits.py` for `hats-to-fits`; uv installs what it needs.

```bash
# List every column in a released catalogue
hats-to-fits calibrated --list-columns

# Export one sky box and a chosen set of columns to a single FITS file
hats-to-fits calibrated cutout.fits \
    --columns RA,Dec,e1,e2,w_des,SNR,SIZE_RATIO \
    --box 195 200 35 40

# Export a cone around a position, or filter rows with a pandas query
hats-to-fits /path/to/catalogs/calibrated cluster.fits \
    --cone 195.3 36.5 0.5 --where "SNR > 15"

# Export the full catalogue (all columns) in 5M-row FITS chunks
hats-to-fits /path/to/catalogs/calibrated fits_out/ --rows-per-file 5000000
```

Pass `--root` to point bare names (`calibrated`, `comprehensive`, `psf`,
`stars`) at a different release URL, or pass a `vos:` URI or HTTPS URL
directly. Missing values are written as `NaN` in float columns and FITS nulls
in integer or boolean columns.
