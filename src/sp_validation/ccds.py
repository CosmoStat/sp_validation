"""Exposure CCDs on a list, and the catalogue rows that lie on them.

A CCD list is a CSV with columns ``exp`` and ``ccd`` (``ccd`` = -1 names the
whole exposure) and any others that say why each row is there;
``config/calibration/psf_ccds_run1.csv`` lists the CCDs of ShapePipe run 1
whose PSF model is not used. A row lies on a listed CCD when it is

- a single-exposure detection (the star catalogue: ``EXPOSURE``, or ``EXP_ID``
  in ShapePipe's HATS star catalogue, and ``CCD_NB``) on that CCD, or
- a multi-epoch object (the shape catalogue: ``EXP_ID_k``, ``CCD_k`` and
  ``HSM_FLAG_PSF_k`` for k = 1..12) with an epoch its shape used,
  ``HSM_FLAG_PSF_k == 0``, on that CCD. ngmix fits the used epochs of an
  object jointly, so its shape carries the PSF of every one of them.

A mask config names a list under ``ccds`` to cut on it
(:class:`sp_validation.masks.CCDColumns`).
"""

import functools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Run 1's CCDs whose PSF model is not used (v2.0.1's MASK_PSF_CCD list).
RUN1 = "config/calibration/psf_ccds_run1.csv"

EPOCHS = range(1, 13)
EPOCH_COLUMNS = tuple(
    f"{name}_{k}" for k in EPOCHS for name in ("EXP_ID", "CCD", "HSM_FLAG_PSF")
)
STAR_COLUMNS = ("EXPOSURE", "CCD_NB")


def _key(exposure, ccd):
    return np.asarray(exposure, dtype=np.int64) * 100 + np.asarray(ccd, np.int64)


@functools.lru_cache(maxsize=4)
def read(path):
    """The sorted keys of the list at ``path`` (relative to the repository
    root, or absolute), for :func:`listed`."""
    table = pd.read_csv(ROOT / path, comment="#", usecols=["exp", "ccd"])
    return np.unique(_key(table["exp"], table["ccd"]))


def listed(keys, exposure, ccd):
    """Whether CCD ``ccd`` of ``exposure``, or the whole exposure, is listed."""
    return np.isin(_key(exposure, ccd), keys) | np.isin(_key(exposure, -1), keys)


def _has(data, name):
    try:
        data[name]
    except (KeyError, ValueError, IndexError):
        return False
    return True


def on_list(data, keys):
    """True for each row of ``data`` that lies on a CCD of ``keys``: a star by
    its ``EXPOSURE`` or ``EXP_ID`` and its ``CCD_NB``, otherwise an object by
    its used epochs."""
    for name in ("EXPOSURE", "EXP_ID"):
        if _has(data, name):
            return listed(keys, data[name], data["CCD_NB"])
    hit = np.zeros(len(data["EXP_ID_1"]), dtype=bool)
    for k in EPOCHS:
        used = np.asarray(data[f"HSM_FLAG_PSF_{k}"]) == 0
        hit |= used & listed(keys, data[f"EXP_ID_{k}"], data[f"CCD_{k}"])
    return hit
