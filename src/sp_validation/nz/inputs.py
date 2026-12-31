"""Inputs of the SOM n(z): source photometry and the spectroscopic calibrators.

Both come from one shape catalogue, so sources and calibrators share one
photometry: PhotoPipe's run on Stephen Gwyn's DR6 detections (the v2
collection, shapes with their PhotoPipe extension,
:mod:`sp_validation.assembly.hats_collection`), or ShapePipe's own on its own
detections, columns of the shapes themselves (:func:`row_photometry`). Sources are
the rows of a calibrated shear catalogue; each takes its photometry from the
shape catalogue by its object ID. Calibrators are the objects of the same
collection that its spec-z extension gives a spectrum from the recipe's
surveys.

@sc [decision:redshifts.photometry_as_delivered]
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..assembly.object_id import OBJECT_ID, SLOT, object_ids, row_ids
from ..io import Catalogue, weight_column
from ..response import SUFFIX
from . import calibration as nz

BANDS = ("u", "g", "r", "i", "z", "z2")
MAGS = [f"MAG_GAAP_{band}" for band in BANDS]
#: ShapePipe's own photometry: Tractor fluxes in one shape-weighted aperture per
#: object, dereddened, in µJy, and whether each band has data. ``Z_PHOT`` is
#: fitted to these fluxes.
FLUXES = [f"FLUX_SW_{band}" for band in BANDS]
USABLE = [f"OK_{band}" for band in BANDS]
FLUX_ERRORS = [f"FLUXERR_SW_{band}" for band in BANDS]
#: Each galaxy's own photometry on each metacal image, where ShapePipe measured
#: it (its module ``aperture_photometry``): the same fluxes, NaN without data, and
#: the redshift fitted to them.
OF_IMAGE = [
    "Z_PHOT_{0}",
    *(f"FLUX_AP_{band}_{{0}}" for band in BANDS),
    *(f"FLUXERR_AP_{band}_{{0}}" for band in BANDS),
]
#: Flux over error from which a band other than u counts as detected.
MIN_SNR = 1
MICROJANSKY = 23.9
#: ``status`` of a source the photometry was not looked up for or lacks.
NO_ID, UNMATCHED = -2, -1


def of_each_image(available):
    """Whether a catalogue with the columns ``available`` holds the photometry of
    each metacal image."""
    return OF_IMAGE[0].format(SUFFIX["ns"]) in available


def photometry_columns(available, branch="ns"):
    """Return the columns :func:`row_photometry` reads from a catalogue whose
    columns are ``available``: that of the metacal image ``branch`` where each
    image has its own, else PhotoPipe's where it has them, else ShapePipe's of the
    tile."""
    if of_each_image(available):
        return [name.format(SUFFIX[branch]) for name in OF_IMAGE]
    if MAGS[0] in available:
        return ["Z_B", *MAGS]
    return ["Z_PHOT", *FLUXES, *FLUX_ERRORS, *USABLE]


def add_photometry_beside(data, path):
    """Add to ``data``, the columns of a tile's ``final_cat``, the photometry of
    ShapePipe's ``aperture_phot`` table ``path``, joined on ``OBJECT_ID`` and
    ``NGMIX_SLOT``; NaN in rows the table lacks."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)

    def key(rows):
        return np.asarray(rows[OBJECT_ID], np.int64) * 10000 + np.asarray(
            rows[SLOT], np.int64
        )

    there, wanted = key(table), key(data)
    order = np.argsort(there)
    at = order[np.clip(np.searchsorted(there[order], wanted), 0, len(order) - 1)]
    matched = there[at] == wanted
    for column in table.column_names:
        if column not in (OBJECT_ID, SLOT):
            values = table[column].to_numpy().astype(np.float32)
            data[column] = np.where(matched, values[at], np.float32(np.nan))


def ensure_photometry_of_each_image(data, path):
    """Add to ``data``, columns of the ``final_cat`` at ``path``, the photometry of
    each metacal image from the ``aperture_phot`` table beside it, unless ``data``
    holds it."""
    if of_each_image(data):
        return
    path = Path(path)
    beside = path.with_name(path.name.replace("final_cat", "aperture_phot"))
    beside = beside.with_suffix(".parquet")
    if not beside.is_file():
        raise FileNotFoundError(
            f"{path} lacks per-image photometry (Z_PHOT_NOSHEAR) and sibling "
            f"{beside} does not exist"
        )
    add_photometry_beside(data, beside)


def row_photometry(data, branch="ns"):
    """Return the ugriz and z2 magnitudes and the photometric redshift of the
    rows of ``data``, a structured array or a dict of columns, on the metacal
    image ``branch``. Only :func:`of_each_image` differs between images.

    Magnitudes are PhotoPipe's GAaP ones as delivered, or AB magnitudes of
    ShapePipe's fluxes (:func:`_detected_fluxes`), NaN in an undetected band.

    @sc [decision:redshifts.source_photometry_join]
    """
    available = data.dtype.names if hasattr(data, "dtype") else data
    names = photometry_columns(available, branch)
    photoz = np.array(data[names[0]], dtype=np.float64)
    if names[0] == "Z_B":
        return np.column_stack([data[m] for m in MAGS]).astype(np.float32), photoz
    flux, _ = _detected_fluxes(data, names)
    return (MICROJANSKY - 2.5 * np.log10(flux)).astype(np.float32), photoz


def cut_on_r(data, limit, branches=tuple(SUFFIX)):
    """Flag in ``data``, a dict of columns, the rows whose r magnitude is not below
    ``limit``, on each metacal image by the magnitude measured there."""
    for branch in branches:
        mag = row_photometry(data, branch)[0][:, BANDS.index("r")]
        flags = f"NGMIX_FLAGS_{SUFFIX[branch]}"
        data[flags] = np.where(mag < limit, data[flags], 1)


def _detected_fluxes(data, names):
    """Return ShapePipe's fluxes and errors, NaN where a band is undetected, from
    the columns ``names`` (:func:`photometry_columns`).

    A band is detected with data and a flux of at least its error. Asteroids,
    bright in r and elsewhere absent, fail this in g, i or z, which keeps them
    out of the bins. u needs only data: a flux below its error is raised to it,
    an upper limit that gives a map of colors a finite magnitude.
    """
    _, *names = names
    flux = np.column_stack([data[f] for f in names[:6]]).astype(np.float64)
    error = np.column_stack([data[e] for e in names[6:12]]).astype(np.float64)
    flux[:, 0] = np.maximum(flux[:, 0], MIN_SNR * error[:, 0])
    seen = (error > 0) & (flux >= MIN_SNR * error)
    for band, usable in enumerate(names[12:]):
        seen[:, band] &= np.asarray(data[usable], dtype=bool)
    return np.where(seen, flux, np.nan), np.where(seen, error, np.nan)


def magnitude_errors(data):
    """Return the errors of the magnitudes of ShapePipe's fluxes that
    :func:`row_photometry` gives, NaN where it gives none."""
    names = photometry_columns(data.dtype.names if hasattr(data, "dtype") else data)
    flux, error = _detected_fluxes(data, names)
    return (2.5 / np.log(10) * error / flux).astype(np.float32)


def calibrators(photometry, surveys, field, z_min, offset, workers=1):
    """Return the calibration sample: spectra from ``surveys`` in ``field`` with
    complete ugriz.

    ``photometry`` is the collection, whose spec-z extension gives each object
    its matched spectrum (``Z_SPEC``, ``Z_SPEC_SURVEY``, and the spectrum's own
    position ``Z_SPEC_RA``, ``Z_SPEC_DEC``). ``field`` bounds that position,
    ``{"ra": [min, max], "dec": [min, max]}`` in degrees: a survey can observe
    several fields, selected differently. The photometry
    (:func:`row_photometry`) comes from the same collection (the reader joins
    its extensions on ``OBJECT_ID``). A spectrum matched to several objects, as in
    overlapping tiles, is kept once, at the lowest ``OBJECT_ID``; the copies
    are told apart by their position, which the extension carries bit for bit
    from the compilation. Missing z is filled from z2 + ``offset``, as for
    sources. Rows come in ``OBJECT_ID`` order.

    @sc [decision:redshifts.calibrator_set]
    """
    spectrum = ["Z_SPEC", "Z_SPEC_SURVEY", "Z_SPEC_RA", "Z_SPEC_DEC"]

    def select(view):
        survey = view.read(["Z_SPEC_SURVEY"])["Z_SPEC_SURVEY"]
        rows = np.flatnonzero(np.isin(survey.astype(str), surveys))
        return view.read(columns, rows) if len(rows) else None

    with Catalogue(photometry) as collection, ThreadPoolExecutor(workers) as pool:
        phot = photometry_columns(collection.whole.dtype.names)
        columns = [OBJECT_ID, *spectrum, *phot]
        parts = [p for p in pool.map(select, collection.chunks.values()) if p]
    data = {name: np.concatenate([p[name] for p in parts]) for name in columns}
    mag, photoz = row_photometry({name: data[name] for name in phot})
    mag, _ = nz.z_magnitudes(mag, offset)
    ra, dec = data["Z_SPEC_RA"], data["Z_SPEC_DEC"]
    keep = (
        nz.detected(mag).all(1)
        & np.isfinite(photoz)
        & (data["Z_SPEC"] > z_min)
        & (ra >= field["ra"][0])
        & (ra <= field["ra"][1])
        & (dec >= field["dec"][0])
        & (dec <= field["dec"][1])
    )
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(data[OBJECT_ID][rows])]
    position = np.column_stack([data["Z_SPEC_RA"][rows], data["Z_SPEC_DEC"][rows]])
    rows = rows[np.sort(np.unique(position, axis=0, return_index=True)[1])]
    return dict(
        z=data["Z_SPEC"][rows].astype("f8"),
        photoz=photoz[rows],
        mag=mag[rows],
        survey=data["Z_SPEC_SURVEY"][rows].astype(str),
        object_id=data[OBJECT_ID][rows],
        ra=data["Z_SPEC_RA"][rows],
        dec=data["Z_SPEC_DEC"][rows],
    )


def sources(catalogue, photometry, workers=1, errors=False):
    """Return the photometry, photometric redshift and weight of every catalogue row.

    ``catalogue`` is a calibrated shear catalogue with ``TILE_ID``, ``NUMBER``
    and its weight (:func:`sp_validation.io.weight_column`); ``photometry`` is
    the shape catalogue holding ``OBJECT_ID`` and the photometry
    (:func:`row_photometry`). ``status`` is PhotoPipe's join state for the
    object (0 photometry, 1 its tile has PhotoPipe but not the object, 2 its
    tile has no PhotoPipe), 0 for ShapePipe's own photometry, which covers
    every object; ``NO_ID`` for a row with no ID and ``UNMATCHED`` for an ID
    the photometry lacks, both with NaN photometry. ``errors`` adds
    ``mag_err``, the magnitudes' errors, for ShapePipe's own photometry.

    @sc [decision:redshifts.source_photometry_join] photometry-is-the-rows
    A row takes the photometry of the same row of the shape catalogue
    (:func:`.assembly.object_id.row_ids`). Where that is the tile object's, the
    galaxies found on the metacal images of one object all repeat it.

    @sc [label:convention] sources-row-aligned
    Every returned array is in the catalogue's row order, rows without
    photometry included: ``tom_bin.parquet`` is written in this order, and row
    order is the only key it has for rows with no ``OBJECT_ID``.
    """
    weight = weight_column(catalogue)
    with Catalogue(catalogue) as shear:
        slot = {SLOT} & set(shear.whole.dtype.names)
        own = {OBJECT_ID} & set(shear.whole.dtype.names)
        shear = shear.read(["TILE_ID", "NUMBER", weight, *own, *slot])
    ids = np.asarray(object_ids(shear).fill_null(-1))
    keys, row = np.unique(row_ids(ids, shear), return_inverse=True)
    n = len(keys)
    mag = np.full((n, len(BANDS)), np.nan, np.float32)
    photoz = np.full(n, np.nan)
    mag_err = np.full_like(mag, np.nan) if errors else None
    status = np.where(keys < 0, NO_ID, UNMATCHED).astype(np.int8)

    def match(view):
        part = view.read(columns)
        theirs = row_ids(part[OBJECT_ID], part)
        at = np.minimum(np.searchsorted(keys, theirs), n - 1)
        found = (keys[at] == theirs) & (theirs >= 0)
        part = {name: values[found] for name, values in part.items()}
        if errors:
            mag_err[at[found]] = magnitude_errors(part)
        return at[found], part.get("PHOTOPIPE_STATUS", 0), row_photometry(part)

    with Catalogue(photometry) as collection, ThreadPoolExecutor(workers) as pool:
        available = collection.whole.dtype.names
        columns = [OBJECT_ID, *slot, *photometry_columns(available)]
        columns += {"PHOTOPIPE_STATUS"} & set(available)
        for at, state, (magnitudes, redshifts) in pool.map(
            match, collection.chunks.values()
        ):
            status[at], mag[at], photoz[at] = state, magnitudes, redshifts
    return dict(
        object_id=ids,
        weight=shear[weight].astype("f8"),
        mag=mag[row],
        photoz=photoz[row],
        status=status[row],
        **{SLOT: shear[SLOT] for _ in slot},
        **(dict(mag_err=mag_err[row]) if errors else {}),
    )


def match_report(status, mag, weight):
    """Return where the shear weight without complete photometry is lost.

    Fractions of the total shear weight, exclusive and in this order: rows
    with no object ID, IDs absent from the photometry, objects in a tile
    without PhotoPipe, objects PhotoPipe lacks in a tile it has, and objects
    with photometry but a band undetected (``incomplete``); the rest is
    ``complete``. ``undetected`` gives, of the total, the weight of objects
    with photometry undetected in each band (an object can miss several);
    ``z`` there is z and z2 both.
    """
    total = weight.sum()

    def share(rows):
        return float(weight[rows].sum() / total)

    seen = nz.detected(mag)
    seen = np.column_stack([seen[:, :4], seen[:, 4] | seen[:, 5]])
    joined = status == 0
    return dict(
        no_object_id=share(status == NO_ID),
        unmatched_by_id=share(status == UNMATCHED),
        tile_without_photopipe=share(status == 2),
        object_without_photopipe=share(status == 1),
        incomplete=share(joined & ~seen.all(1)),
        complete=share(joined & seen.all(1)),
        undetected={
            band: share(joined & ~seen[:, k]) for k, band in enumerate(BANDS[:5])
        },
    )
