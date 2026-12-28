"""Fixtures shared across test modules.

Scientific dependencies are imported inside their fixtures so lightweight
workflow-DAG test environments can collect ``test_plot_workflow.py`` without
installing the full package.
"""

from pathlib import Path

import pytest

PURE_EB_XI = Path(__file__).parent / "data" / "pure_eb_xi_fixture.npz"


@pytest.fixture
def pure_eb_xi():
    """Committed fine-grid ξ± of the synthetic coherent-shear catalogue.

    Exact-binning integration grid [1, 300]′ in 600 bins with its pair weights
    and edges, and the requested edges of a [15, 70]′ reporting grid in 6 bins,
    keyed by ``b_modes.calculate_pure_eb_correlation``'s parameters.
    """
    import numpy as np

    with np.load(PURE_EB_XI) as npz:
        return {k: (v.item() if v.ndim == 0 else v) for k, v in npz.items()}


@pytest.fixture(scope="session")
def star_light(tmp_path_factory):
    """The mask that no catalogue carries as a column: a small map, in the place
    where the selection's own would be fetched to, on 50 galaxies of
    ``test_sample.shapes``."""
    import healsparse as hsp
    import yaml
    from test_sample import shapes

    from sp_validation.sample import pipeline

    config = pipeline.ROOT / "config/calibration/mask_per_image_detection.yaml"
    source = yaml.safe_load(config.read_text())["maps"]["MASK_STAR_LIGHT"]
    path = tmp_path_factory.mktemp("masks") / source.split(":", 1)[1]
    path.parent.mkdir(parents=True)
    data = shapes()[:50]
    sky_map = hsp.HealSparseMap.make_empty(128, 131072, bool, bit_packed=True)
    at = data["XWIN_WORLD"], data["YWIN_WORLD"]
    sky_map.update_values_pos(*at, True, lonlat=True)
    sky_map.write(str(path))
    cache = str(path).removesuffix(source.split(":", 1)[1])
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SP_VALIDATION_MASK_CACHE", cache)
        yield
