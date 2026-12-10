"""Read survey statistics (area, n_eff, sigma_e) from a catalogue tree.

Stdlib-only so host Snakemake (``workflow/common.py``) and the package share
one implementation. Inline ``cov_th`` values are returned as written; when a
catalogue entry omits them, the numbers are read from the calibrated HATS
catalogue's ``calibration`` property in ``hats.properties`` or, failing that,
from a sibling ``survey.json`` / ``survey_tomo.json`` (or an explicit
``cov_th.survey`` / ``cov_th.tomo.survey`` path).

:func:`select_full_sample` makes an entry describe the full sample a run
measures: every calibrated galaxy, or the union of the tomographic bins.
"""

import copy
import json
import math
import os
import re
from pathlib import Path

CALIBRATION_PROPERTY = "calibration"
_BIN_KEY = re.compile(r"^bin(\d+)$")
FULL_SAMPLES = ("every_calibrated_galaxy", "union_of_bins")


def select_full_sample(entry, option):
    """``entry`` with ``option`` as its non-tomographic sample.

    ``every_calibrated_galaxy`` is the whole catalogue on the entry's ``mask``,
    with the whole sample's response. ``union_of_bins`` is the galaxies in a
    tomographic bin, each bin with its own response, on the bins' footprint
    ``cov_th.tomo.mask``: the galaxies the bins' summed n(z) describes. The
    choice is kept as ``shear.full_sample``, which :func:`measures_union` reads.
    An entry without tomographic bins has one sample and is returned as it is.

    @sc [decision:data_vectors.full_sample] full-sample-of-an-entry
    """
    if option not in FULL_SAMPLES:
        raise ValueError(f"full_sample is one of {FULL_SAMPLES}, not {option!r}")
    if "tomo_bin_col" not in (entry.get("shear") or {}):
        return entry
    entry = copy.deepcopy(entry)
    entry["shear"]["full_sample"] = option
    if option == "union_of_bins":
        entry["mask"] = entry["cov_th"]["tomo"]["mask"]
    return entry


def measures_union(shear):
    """Whether a ``shear`` block's full sample is the union of its bins."""
    return shear.get("full_sample") == "union_of_bins"


def _properties(path):
    with open(path) as handle:
        return dict(
            line.strip().split("=", 1)
            for line in handle
            if "=" in line and not line.startswith("#")
        )


def _hats_dir(path):
    path = os.fspath(path)
    collection = os.path.join(path, "collection.properties")
    if os.path.isfile(collection):
        path = os.path.join(path, _properties(collection)["hats_primary_table_url"])
    return path if os.path.isfile(os.path.join(path, "hats.properties")) else None


def _shear_path(entry):
    shear = entry.get("shear") or {}
    raw = shear.get("path")
    if not raw:
        return None
    raw = str(raw)
    if os.path.isabs(raw) or raw.startswith(("${", "vos:")):
        return raw
    subdir = entry.get("subdir", "")
    return f"{subdir.rstrip('/')}/{raw}" if subdir else raw


def _sibling(path, filename):
    if path.startswith("vos:"):
        parent = path.rstrip("/").rsplit("/", 1)[0]
        return f"{parent}/{filename}"
    return str(Path(path).parent / filename)


def _bins(samples):
    """The ``bin<k>`` samples of a survey record, ``{k: sample}`` in bin order."""
    bins = {
        int(m.group(1)): sample
        for key, sample in samples.items()
        if (m := _BIN_KEY.match(key)) is not None
    }
    if not bins:
        raise ValueError("tomographic survey record has no 'bin<k>' entries")
    return dict(sorted(bins.items()))


def _extract_survey(data, tomo):
    samples = data["samples"]
    area = float(data["area_deg2"])
    if not tomo:
        sample = samples["all"]
        return {
            "A": area,
            "n_e": float(sample["n_eff"]),
            "sigma_e": float(sample["sigma_e"]),
        }
    bins = _bins(samples).values()
    result = {
        "A": area,
        "n_e": [float(sample["n_eff"]) for sample in bins],
        "sigma_e": [float(sample["sigma_e"]) for sample in bins],
    }
    if "full_area_deg2" in data:
        result["full_area_deg2"] = float(data["full_area_deg2"])
    return result


def _union_survey(data, response):
    """Area, n_eff and per-component sigma_e of the union of a tomographic
    record's bins, each bin calibrated with its own response.

    The record's sigma_e are of the catalogue's shear as stored, which carries
    the whole sample's response ``R``; a bin's own calibration scales its shear
    by ``R / R_k``. Σw and Σw² add over the bins, and sigma_e² is their
    Σw²-weighted mean.
    """

    def mean_response(record):
        return (record["R"][0][0] + record["R"][1][1]) / 2

    area = float(data["area_deg2"])
    bins = _bins(data["samples"])
    sum_w = sum(sample["sum_w"] for sample in bins.values())
    sum_w2 = sum(sample["sum_w2"] for sample in bins.values())
    own = response["bins"]["records"]
    variance = sum(
        sample["sum_w2"]
        * (sample["sigma_e"] * mean_response(response) / mean_response(own[str(k)]))
        ** 2
        for k, sample in bins.items()
    )
    return {
        "A": area,
        "n_e": sum_w**2 / sum_w2 / (area * 3600),
        "sigma_e": math.sqrt(variance / sum_w2),
    }


def _header_record(shear_path):
    """``(calibration record, hats.properties path)`` of a local HATS
    catalogue whose header carries one; ``(None, None)`` otherwise."""
    if not shear_path.startswith("vos:"):
        directory = _hats_dir(shear_path)
        if directory is not None:
            path = os.path.join(directory, "hats.properties")
            properties = _properties(path)
            if CALIBRATION_PROPERTY in properties:
                return json.loads(properties[CALIBRATION_PROPERTY]), path
    return None, None


def _read_sibling(shear_path, filename, local):
    """``(record, path)`` of the JSON file beside the catalogue, or Nones."""
    path = _sibling(shear_path, filename)
    if path.startswith("vos:"):
        if local is None:
            return None, None
        path = local(path)
    if not os.path.isfile(path):
        return None, None
    with open(path) as handle:
        return json.load(handle), path


def _from_file(entry, tomo, *, local=None):
    union = not tomo and measures_union(entry.get("shear") or {})
    kind = "survey_tomo" if tomo or union else "survey"
    cov_th = entry.get("cov_th") or {}
    section = cov_th if kind == "survey" else cov_th.get("tomo") or {}
    shear_path = _shear_path(entry)
    header = _header_record(shear_path)[0] if shear_path else None

    explicit = section.get("survey")
    if explicit:
        source = local(explicit) if local else str(explicit)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"survey record not found: {source}")
        with open(source) as handle:
            data = json.load(handle)
    elif not shear_path:
        return None, None
    elif header is not None and kind in header:
        data, source = header[kind], _header_record(shear_path)[1]
    else:
        data, source = _read_sibling(shear_path, f"{kind}.json", local)
        if data is None:
            return None, None

    if union:
        response = header or _read_sibling(shear_path, "response.json", local)[0]
        return _union_survey(data, response), source
    return _extract_survey(data, tomo), source


def survey_source(entry, tomo=False):
    """Return the local file path supplying ``entry``'s survey numbers, or ``None``.

    Returns ``None`` when the entry carries inline ``sigma_e`` and ``n_e``, or
    when no local file exists yet (e.g. a remote ``vos:`` tree before fetch).
    """
    cov_th = entry.get("cov_th") or {}
    tomo = tomo or measures_union(entry.get("shear") or {})
    section = (cov_th.get("tomo") or {}) if tomo else cov_th
    if "sigma_e" in section and "n_e" in section:
        return None
    explicit = section.get("survey")
    if explicit:
        path = str(explicit)
        return None if path.startswith("vos:") else path
    shear_path = _shear_path(entry)
    if not shear_path or shear_path.startswith("vos:"):
        return None
    kind = "survey_tomo" if tomo else "survey"
    header, properties = _header_record(shear_path)
    if header is not None and kind in header:
        return properties
    sibling = _sibling(shear_path, f"{kind}.json")
    return sibling if os.path.isfile(sibling) else None


def read_survey(entry, tomo=False, *, version="", local=None):
    """Return ``{"A", "n_e", "sigma_e", "source"}`` for ``entry``.

    Inline ``cov_th`` (or ``cov_th.tomo`` when ``tomo`` is true) wins when
    present. Otherwise the values are read from the catalogue's HATS
    ``calibration`` header property or sibling ``survey*.json``; those of a
    full sample that is the union of the bins always are
    (:func:`_union_survey`).
    """
    prefix = f"{version}: " if version else ""
    cov_th = entry.get("cov_th") or {}
    tomo_cfg = cov_th.get("tomo") or {}
    section = tomo_cfg if tomo else cov_th
    union = not tomo and measures_union(entry.get("shear") or {})

    if "sigma_e" in section and "n_e" in section and not union:
        if tomo and ("A" in tomo_cfg) != ("mask" in tomo_cfg):
            raise ValueError(
                f"{prefix}cov_th.tomo sets A and mask together: the binned "
                "sample's area and the footprint it is measured on"
            )
        area = section["A"] if "A" in section else cov_th["A"]
        return {
            "A": float(area),
            "n_e": section["n_e"],
            "sigma_e": section["sigma_e"],
            "source": None,
        }

    loaded, source = _from_file(entry, tomo, local=local)
    if loaded is not None:
        if tomo:
            full_area = loaded.get("full_area_deg2")
            differs = full_area is not None and abs(loaded["A"] - full_area) > 1e-6
            if differs and "mask" not in tomo_cfg:
                raise ValueError(
                    f"{prefix}cov_th.tomo sets A and mask together: the binned "
                    "sample's area and the footprint it is measured on"
                )
        return {
            "A": loaded["A"],
            "n_e": loaded["n_e"],
            "sigma_e": loaded["sigma_e"],
            "source": source,
        }

    if tomo and "sigma_e" in cov_th and "n_e" in cov_th:
        if "tomo_bin_col" in (entry.get("shear") or {}):
            raise ValueError(
                f"{prefix}a tomographic covariance needs per-bin n_e and sigma_e "
                "in cov_th.tomo (or survey_tomo.json)"
            )
        return {
            "A": float(cov_th["A"]),
            "n_e": cov_th["n_e"],
            "sigma_e": cov_th["sigma_e"],
            "source": None,
        }

    kind = "survey_tomo.json" if tomo else "survey.json"
    if tomo and "tomo_bin_col" in (entry.get("shear") or {}):
        raise ValueError(
            f"{prefix}a tomographic covariance needs per-bin n_e and sigma_e "
            f"in cov_th.tomo or {kind}"
        )
    raise FileNotFoundError(
        f"{prefix}no inline cov_th values and no {kind} or calibration header "
        "found beside the shear catalogue"
    )
