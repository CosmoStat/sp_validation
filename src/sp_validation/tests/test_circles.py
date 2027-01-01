"""Sky circle lists: which positions fall inside listed bright-star or cluster masks."""

import importlib.util

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from sp_validation import circles, masks
from sp_validation.sample import pipeline

pytestmark = pytest.mark.fast

LIST = (
    "ra,dec,radius_arcmin,reason,name\n"
    "193.508178,55.959785,7.50,bright_star,77Eps UMa\n"
    "359.980000,45.000000,3.00,bright_star,ra_wrap_test\n"
)


def write_list(tmp_path):
    path = tmp_path / "circles.csv"
    path.write_text("# Circles for a test\n" + LIST)
    return path


def test_inside_handles_radius_and_ra_zero_wrap(tmp_path):
    sky = circles.read(write_list(tmp_path))
    # 0: at Alioth; 1: 6' north of Alioth (inside 7.5'); 2: 9' north (outside);
    # 3: across RA=0 from (359.98, 45.0) at sep ~1.27' (inside 3'); 4: far away.
    ra = [193.508178, 193.508178, 193.508178, 0.010000, 120.0]
    dec = [55.959785, 56.059785, 56.109785, 45.000000, 45.0]
    npt.assert_array_equal(circles.inside(ra, dec, sky), [1, 1, 0, 1, 0])
    npt.assert_array_equal(circles.inside([], [], sky), [])


def test_a_mask_config_cuts_on_a_circle_list(tmp_path):
    config = {
        "circles": {"MASK_BRIGHT_STARS": str(write_list(tmp_path))},
        "dat": [
            {
                "col_name": "MASK_BRIGHT_STARS",
                "label": "bright stars",
                "kind": "equal",
                "value": False,
            }
        ],
    }
    galaxies = pd.DataFrame(
        {
            "RA": [193.508178, 193.508178, 0.01, 120.0],
            "Dec": [55.959785, 56.109785, 45.0, 45.0],
        }
    )
    npt.assert_array_equal(masks.catalogue_selection(config, galaxies), [0, 1, 0, 1])

    # An existing column wins over the circle list, matching MapColumns and CCDColumns.
    flagged = pd.DataFrame(
        {"RA": [120.0, 120.0], "Dec": [45.0, 45.0], "MASK_BRIGHT_STARS": [False, True]}
    )
    npt.assert_array_equal(masks.catalogue_selection(config, flagged), [1, 0])

    stripped = masks.without_cut(config, "MASK_BRIGHT_STARS")
    assert stripped["dat"] == []
    assert stripped["circles"] == {}


def test_source_columns_skips_circle_list_columns():
    import yaml

    sel = yaml.safe_load(
        (circles.ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    cols = pipeline.source_columns(sel, ["NGMIX_SLOT", "RA", "DEC"])
    assert "MASK_BRIGHT_STARS" not in cols
    assert "RA" in cols and "DEC" in cols


def test_the_dr6_list_is_valid_and_covers_alioth_ngc2419_draco_and_theta_pegasi():
    table = pd.read_csv(circles.ROOT / circles.BRIGHT_STARS_DR6, comment="#")
    sky = circles.read(circles.BRIGHT_STARS_DR6)
    assert len(sky) == len(table) > 1000
    stream = table["reason"] == "stellar_stream"
    galaxy = table["reason"] == "nearby_galaxy"
    assert table["radius_arcmin"][~stream & ~galaxy].between(1.5, 30).all()
    assert table["radius_arcmin"][galaxy].between(0.5, 30).all()
    assert table["reason"].notna().all()
    # Alioth (tile 216.292), HIP62641 (tile 306.255), and NGC 2419 outer halo at 6.5'
    # and 8.5', Draco at 11' and 13', theta Pegasi (tile 661.192) at 13' and 15',
    # M31's stream (tile 020.255) and the tile four rows south of it
    ra = [193.508178, 192.544127, 114.535417, 114.535417, 260.0522, 260.0522]
    ra += [332.55114, 332.55114, 12.6, 12.3, 19.1242, 19.1242, 149.8602, 149.8602]
    dec = [
        55.959785,
        37.517063,
        38.881944 + 6.5 / 60.0,
        38.881944 + 8.5 / 60.0,
        57.9153 + 11 / 60.0,
        57.9153 + 13 / 60.0,
        6.197967 + 13 / 60.0,
        6.197967 + 15 / 60.0,
        37.5,
        35.5,
        33.4192 + 11.0 / 60.0,
        33.4192 + 13.0 / 60.0,
        30.7464 + 5.0 / 60.0,
        30.7464 + 7.0 / 60.0,
    ]
    npt.assert_array_equal(
        circles.inside(ra, dec, sky), [1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    )


def test_detection_checks_masked_respects_circle_lists(tmp_path):
    from sp_validation import detection_checks as dc

    path = str(write_list(tmp_path))
    ra = np.array([193.508178, 120.0])
    dec = np.array([55.959785, 45.0])
    npt.assert_array_equal(dc.masked({}, ra, dec, {"MASK_BRIGHT_STARS": path}), [1, 0])


def test_open_share_of_a_galaxy_follows_its_position_angle(tmp_path, monkeypatch):
    script = circles.ROOT / "workflow/scripts/bright_star_circles.py"
    spec = importlib.util.spec_from_file_location("bright_star_circles", script)
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    monkeypatch.setattr(masks, "on_map", lambda mask, ra, dec: np.zeros(len(ra), bool))
    # A thin galaxy 10' long that points north-east (position angle 45 degrees), and
    # circles 3' from its center to the north-east and to the north-west.
    galaxy = pd.DataFrame(dict(ra=[180.0], dec=[40.0], diameter=10.0, ba=0.2, pa=45.0))
    off = 3 / 2**0.5 / 60
    shares = []
    for side in (1, -1):
        path = tmp_path / f"{side}.csv"
        ra = 180 + side * off / np.cos(np.radians(40))
        path.write_text(f"ra,dec,radius_arcmin\n{ra},{40 + off},1.5\n")
        shares.append(make.open_share(galaxy, None, circles.read(path))[0])
    # a 3' by 2' piece of an ellipse of 15.7 arcmin2, and nothing
    assert shares[0] == pytest.approx(1 - 5 / 15.7, abs=0.05)
    assert shares[1] == 1
