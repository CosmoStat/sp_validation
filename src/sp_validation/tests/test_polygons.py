"""Sky polygon lists: which positions fall inside misplaced Subaru chip quads."""

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from sp_validation import masks, polygons
from sp_validation.sample import pipeline

pytestmark = pytest.mark.fast

LIST = (
    "band,visit,ccd,offset_mas,ra0,dec0,ra1,dec1,ra2,dec2,ra3,dec3,coadds\n"
    "g,322230,28,2950.0,150.00,40.00,150.10,40.00,150.10,40.20,150.00,40.20,280_251\n"
    "z,269578,96,499.9,359.95,30.00,0.05,30.00,0.05,30.10,359.95,30.10,186_284\n"
)


def write_list(tmp_path):
    path = tmp_path / "polygons.csv"
    path.write_text("# Polygons for a test\n" + LIST)
    return path


def test_inside_handles_quad_and_ra_zero_wrap(tmp_path):
    sky = polygons.read(write_list(tmp_path))
    # 0: inside first quad; 1: just outside first quad;
    # 2: inside RA=0 wrapping quad on west side; 3: inside on east side;
    # 4: just north of wrapping quad; 5: far away.
    ra = [150.05, 150.12, 359.98, 0.02, 0.00, 210.0]
    dec = [40.10, 40.10, 30.05, 30.05, 30.12, 45.0]
    npt.assert_array_equal(polygons.inside(ra, dec, sky), [1, 0, 1, 1, 0, 0])
    npt.assert_array_equal(polygons.inside([], [], sky), [])


def test_empty_polygon_list(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("band,visit,ccd,offset_mas,ra0,dec0,ra1,dec1,ra2,dec2,ra3,dec3,coadds\n")
    sky = polygons.read(path)
    assert len(sky) == 0
    npt.assert_array_equal(polygons.inside([150.0], [40.0], sky), [0])


def test_a_mask_config_cuts_on_a_polygon_list(tmp_path):
    config = {
        "polygons": {"MASK_MISPLACED_SUBARU": str(write_list(tmp_path))},
        "dat": [
            {
                "col_name": "MASK_MISPLACED_SUBARU",
                "label": "misplaced Subaru chip",
                "kind": "equal",
                "value": False,
            }
        ],
    }
    galaxies = pd.DataFrame(
        {
            "RA": [150.05, 150.12, 0.02, 120.0],
            "Dec": [40.10, 40.10, 30.05, 45.0],
        }
    )
    npt.assert_array_equal(masks.catalogue_selection(config, galaxies), [0, 1, 0, 1])

    # An existing column wins over the polygon list, matching CircleColumns and MapColumns.
    flagged = pd.DataFrame(
        {
            "RA": [120.0, 120.0],
            "Dec": [45.0, 45.0],
            "MASK_MISPLACED_SUBARU": [False, True],
        }
    )
    npt.assert_array_equal(masks.catalogue_selection(config, flagged), [1, 0])

    stripped = masks.without_cut(config, "MASK_MISPLACED_SUBARU")
    assert stripped["dat"] == []
    assert stripped["polygons"] == {}


def test_source_columns_skips_polygon_list_columns():
    import yaml

    sel = yaml.safe_load(
        (polygons.ROOT / "config/calibration/mask_per_image_detection.yaml").read_text()
    )
    cols = pipeline.source_columns(sel, ["NGMIX_SLOT", "RA", "DEC"])
    assert "MASK_MISPLACED_SUBARU" not in cols
    assert "RA" in cols and "DEC" in cols


def test_detection_checks_masked_respects_polygon_lists(tmp_path):
    from sp_validation import detection_checks as dc

    path = str(write_list(tmp_path))
    ra = np.array([150.05, 120.0])
    dec = np.array([40.10, 45.0])
    npt.assert_array_equal(
        dc.masked({}, ra, dec, polygon_lists={"MASK_MISPLACED_SUBARU": path}),
        [1, 0],
    )


def test_the_misplaced_subaru_list_is_valid():
    csv_path = polygons.ROOT / polygons.MISPLACED_SUBARU_CHIPS
    table = pd.read_csv(csv_path, comment="#")
    sky = polygons.read(polygons.MISPLACED_SUBARU_CHIPS)
    assert len(sky) == len(table) > 0
    assert set(table["band"]).issubset({"g", "z"})
    assert (table["offset_mas"] >= 200.0).all()
    # Every polygon must be bounded inside one CFIS tile (max radius < 0.45 deg).
    assert np.degrees(2.0 * np.arcsin(np.clip(sky.max_chord / 2.0, 0.0, 1.0))) < 0.45
    # Known severe misplaced g chip: visit 322230 CCD 28 on 280_251
    row = table[(table["band"] == "g") & (table["visit"] == 322230) & (table["ccd"] == 28)]
    assert len(row) >= 1
    r0 = row.iloc[0]
    if "vertices" in table.columns:
        pts = np.fromstring(r0["vertices"], sep=" ", dtype=np.float64).reshape(-1, 2)
        ra_c, dec_c = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    else:
        ra_c = float(np.mean([r0["ra0"], r0["ra1"], r0["ra2"], r0["ra3"]]))
        dec_c = float(np.mean([r0["dec0"], r0["dec1"], r0["dec2"], r0["dec3"]]))
    assert polygons.inside([ra_c], [dec_c], sky)[0]


def test_variable_vertex_polygons_and_high_dec(tmp_path):
    path = tmp_path / "poly_var.csv"
    path.write_text(
        "band,visit,ccd,offset_mas,vertices,coadds\n"
        "z,0,-1,4935.0,278.00 77.30 280.50 77.30 280.50 77.80 278.00 77.80,116_335\n"
        "g,322230,28,1200.0,150.00 40.00 150.10 40.00 150.12 40.05 150.10 40.10 150.00 40.10,280_251\n"
    )
    sky = polygons.read(path)
    assert len(sky) == 2
    assert len(sky.vx[1]) == 5
    npt.assert_array_equal(
        polygons.inside([279.25, 279.25, 150.05, 150.11], [77.55, 78.20, 40.05, 40.05], sky),
        [1, 0, 1, 1],
    )
