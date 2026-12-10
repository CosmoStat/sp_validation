"""Read survey statistics (area, n_eff, sigma_e) from a catalogue tree.

Stdlib-only so host Snakemake (``workflow/common.py``) and the package share
one implementation. Inline ``cov_th`` values are returned as written; when a
catalogue entry omits them, the numbers are read from the calibrated HATS
catalogue's ``calibration`` property in ``hats.properties`` or, failing that,
from a sibling ``survey.json`` / ``survey_tomo.json`` (or an explicit
``cov_th.survey`` / ``cov_th.tomo.survey`` path). An entry with tomographic
bins (``shear.tomo_bin_col``) measures the union of its bins as its
non-tomographic sample, so that sample's numbers are the union of the
tomographic record's bins (:func:`_union`).
"""

import json
import math
import os
import re
from pathlib import Path

CALIBRATION_PROPERTY = "calibration"
_BIN_KEY = re.compile(r"^bin(\d+)$")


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
    bins = _bins(data)
    result = {
        "A": area,
        "n_e": [float(b["n_eff"]) for b in bins],
        "sigma_e": [float(b["sigma_e"]) for b in bins],
    }
    if "full_area_deg2" in data:
        result["full_area_deg2"] = float(data["full_area_deg2"])
    return result


def _bins(data):
    """The ``bin<k>`` samples of a survey record, in bin order."""
    bins = sorted(
        (int(m.group(1)), sample)
        for key, sample in data["samples"].items()
        if (m := _BIN_KEY.match(key)) is not None
    )
    if not bins:
        raise ValueError("tomographic survey record has no 'bin<k>' entries")
    return [sample for _, sample in bins]


def _union(data):
    """Area, n_eff and per-component sigma_e of the union of a tomographic
    record's bins over the record's area.

    Σw and Σw² add over the bins, and sigma_e² is the Σw²-weighted mean of
    the bins' sigma_e², each bin's shear calibrated with its own response:
    the numbers :func:`sp_validation.survey.effective_survey_stats` gives on
    the union's rows.

    @sc [decision:data_vectors.full_sample] full-sample-survey-of-bins
    """
    bins = _bins(data)
    area = float(data["area_deg2"])
    sum_w = sum(b["sum_w"] for b in bins)
    sum_w2 = sum(b["sum_w2"] for b in bins)
    var = sum(b["sum_w2"] * b["sigma_e"] ** 2 for b in bins) / sum_w2
    return {
        "A": area,
        "n_e": sum_w**2 / sum_w2 / (area * 3600),
        "sigma_e": math.sqrt(var),
    }


def _binned(entry):
    return "tomo_bin_col" in (entry.get("shear") or {})


def _from_file(entry, tomo, *, local=None):
    """The survey numbers of ``entry`` from its record file, and the file.

    A non-tomographic sample of a binned entry reads the tomographic record
    and takes the union of its bins.
    """
    tomographic = tomo or _binned(entry)

    def extract(data):
        return _union(data) if tomographic and not tomo else _extract_survey(data, tomo)

    cov_th = entry.get("cov_th") or {}
    section = (cov_th.get("tomo") or {}) if tomographic else cov_th
    explicit = section.get("survey")
    if explicit:
        path = local(explicit) if local else str(explicit)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"survey record not found: {path}")
        with open(path) as handle:
            return extract(json.load(handle)), path

    shear_path = _shear_path(entry)
    if not shear_path:
        return None, None

    key = "survey_tomo" if tomographic else "survey"
    if not shear_path.startswith("vos:"):
        directory = _hats_dir(shear_path)
        if directory is not None:
            props_path = os.path.join(directory, "hats.properties")
            props = _properties(props_path)
            if CALIBRATION_PROPERTY in props:
                record = json.loads(props[CALIBRATION_PROPERTY])
                if key in record:
                    return extract(record[key]), props_path

    sibling = _sibling(shear_path, f"{key}.json")
    if sibling.startswith("vos:"):
        if local is None:
            return None, None
        sibling = local(sibling)
    if os.path.isfile(sibling):
        with open(sibling) as handle:
            return extract(json.load(handle)), sibling
    return None, None


def survey_source(entry, tomo=False):
    """Return the local file path supplying ``entry``'s survey numbers, or ``None``.

    Returns ``None`` when the entry carries inline ``sigma_e`` and ``n_e``, or
    when no local file exists yet (e.g. a remote ``vos:`` tree before fetch).
    """
    cov_th = entry.get("cov_th") or {}
    section = (cov_th.get("tomo") or {}) if tomo else cov_th
    if "sigma_e" in section and "n_e" in section:
        return None
    tomographic = tomo or _binned(entry)
    explicit = ((cov_th.get("tomo") or {}) if tomographic else cov_th).get("survey")
    if explicit:
        path = str(explicit)
        return None if path.startswith("vos:") else path
    shear_path = _shear_path(entry)
    if not shear_path or shear_path.startswith("vos:"):
        return None
    key = "survey_tomo" if tomographic else "survey"
    directory = _hats_dir(shear_path)
    if directory is not None:
        props_path = os.path.join(directory, "hats.properties")
        props = _properties(props_path)
        if CALIBRATION_PROPERTY in props:
            record = json.loads(props[CALIBRATION_PROPERTY])
            if key in record:
                return props_path
    sibling = _sibling(shear_path, f"{key}.json")
    return sibling if os.path.isfile(sibling) else None


def read_survey(entry, tomo=False, *, version="", local=None):
    """Return ``{"A", "n_e", "sigma_e", "source"}`` for ``entry``.

    Inline ``cov_th`` (or ``cov_th.tomo`` when ``tomo`` is true) wins when
    present. Otherwise the values are read from the catalogue's HATS
    ``calibration`` header property or sibling ``survey*.json``.
    """
    prefix = f"{version}: " if version else ""
    cov_th = entry.get("cov_th") or {}
    tomo_cfg = cov_th.get("tomo") or {}
    section = tomo_cfg if tomo else cov_th

    if "sigma_e" in section and "n_e" in section:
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
