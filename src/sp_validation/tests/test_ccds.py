"""CCD lists: which stars and which multi-epoch objects lie on a listed CCD."""

import numpy as np
import numpy.testing as npt
import pandas as pd

from sp_validation import ccds, masks

LIST = "exp,ccd,reason\n100,3,one CCD\n200,-1,whole exposure\n"


def write_list(tmp_path):
    path = tmp_path / "ccds.csv"
    path.write_text("# CCDs for a test\n" + LIST)
    return path


def galaxies():
    """Six objects, two epochs each (k = 1, 2), the rest of the twelve empty."""
    exposure = [(100, 101), (101, 100), (100, 101), (300, 200), (300, 301), (100, -1)]
    ccd = [(3, 3), (3, 3), (4, 3), (0, 17), (0, 0), (3, -1)]
    flag = [(0, 0), (0, 0), (0, 0), (0, 1), (0, 0), (1, 1)]
    data = {}
    for k in ccds.EPOCHS:
        data[f"EXP_ID_{k}"] = np.full(6, -1)
        data[f"CCD_{k}"] = np.full(6, -1)
        data[f"HSM_FLAG_PSF_{k}"] = np.ones(6, dtype=np.int16)
    for k in (1, 2):
        data[f"EXP_ID_{k}"] = np.array([e[k - 1] for e in exposure])
        data[f"CCD_{k}"] = np.array([c[k - 1] for c in ccd])
        data[f"HSM_FLAG_PSF_{k}"] = np.array([f[k - 1] for f in flag], dtype=np.int16)
    return pd.DataFrame(data)


def test_a_star_is_on_its_ccd_or_its_whole_exposure(tmp_path):
    keys = ccds.read(write_list(tmp_path))
    stars = pd.DataFrame(
        {"EXPOSURE": [100, 100, 200, 300, 101], "CCD_NB": [3, 4, 17, 3, 3]}
    )
    npt.assert_array_equal(ccds.on_list(stars, keys), [1, 0, 1, 0, 0])


def test_a_star_of_shapepipes_hats_catalogue_names_its_exposure_by_exp_id(tmp_path):
    keys = ccds.read(write_list(tmp_path))
    stars = pd.DataFrame({"EXP_ID": ["100", "100", "200"], "CCD_NB": [3, 4, 17]})
    npt.assert_array_equal(ccds.on_list(stars, keys), [1, 0, 1])


def test_an_object_is_on_the_list_through_an_epoch_its_shape_used(tmp_path):
    keys = ccds.read(write_list(tmp_path))
    # 0: first epoch on (100, 3); 1: second epoch on it; 2: CCD 4 of 100 is not
    # listed; 3: exposure 200 is listed whole, but that epoch was not used;
    # 4: nothing listed; 5: (100, 3) but not used.
    npt.assert_array_equal(ccds.on_list(galaxies(), keys), [1, 1, 0, 0, 0, 0])


def test_a_mask_config_cuts_on_a_ccd_list(tmp_path):
    config = {
        "ccds": {"MASK_PSF_CCD": str(write_list(tmp_path))},
        "dat": [
            {
                "col_name": "MASK_PSF_CCD",
                "label": "PSF",
                "kind": "equal",
                "value": False,
            }
        ],
    }
    keep = masks.catalogue_selection(config, galaxies().to_records(index=False))
    npt.assert_array_equal(keep, [0, 0, 1, 1, 1, 1])

    # An existing column wins over the CCD list, matching MapColumns.
    flagged = pd.DataFrame({"MASK_PSF_CCD": [False, True, False]})
    npt.assert_array_equal(masks.catalogue_selection(config, flagged), [1, 0, 1])


def test_the_run1_list_names_each_ccd_once():
    table = pd.read_csv(ccds.ROOT / "config/calibration/psf_ccds_run1.csv", comment="#")
    assert len(ccds.read("config/calibration/psf_ccds_run1.csv")) == len(table) == 606
    assert table["reason"].notna().all()
