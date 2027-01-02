"""The figures of ``compare_b_modes.py`` show each entry's measurement in sigma."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as npt
from scipy.stats import chi2

SCRIPTS = Path(__file__).parents[3] / "papers/non_tomographic/bmodes/scripts"


def _entry(rng):
    """A synthetic entry, and (value - mean of the skies) / error of its statistics."""
    expected = {}

    def statistic(key, n):
        value, mean, error = (
            rng.normal(size=n),
            rng.normal(size=n),
            rng.uniform(1, 2, n),
        )
        expected[key] = (value - mean) / error
        return {
            "value": value.tolist(),
            "skies_mean": mean.tolist(),
            "error": error.tolist(),
            "cov": np.diag(error**2).tolist(),
        }

    entry = {
        "skies": 50,
        "ell": [20.0, 60.0, 120.0, 200.0],
        "ell_edges": [8.0, 40.0, 90.0, 160.0, 250.0],
        "theta": [2.0, 10.0, 50.0],
        **{key: statistic(key, 4) for key in ("bb", "eb")},
        **{key: statistic(key, 3) for key in ("xip_B", "xim_B")},
        "cosebis": {cut: statistic(cut, 5) for cut in ("1_250", "1_12")},
    }
    return entry, expected


def test_points_and_error_bars_are_the_measurements_in_sigma(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(plt.rcParams, "text.usetex", plt.rcParams["text.usetex"])
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import compare_b_modes

    rng = np.random.default_rng(1)
    entries, expected = zip(*(_entry(rng) for _ in range(3)))
    del entries[1]["cosebis"]
    path = tmp_path / "entries.json"
    path.write_text(json.dumps(dict(zip("abc", entries))))

    panels = {
        "bmodes-cosebis-versions.png": ("1_250", "1_12"),
        "bmodes-pure-eb-versions.png": ("xip_B", "xim_B"),
        "bmodes-cl-versions.png": ("bb", "eb"),
    }
    with plt.rc_context({"text.usetex": False}):
        loaded = compare_b_modes.load([f"{key}, $r<24$={path}:{key}" for key in "abc"])
        figures = dict(compare_b_modes.draw(loaded))

    assert set(figures) == set(compare_b_modes.FIGURES)
    assert "bmodes-cosebis-versions.png: without b, $r<24$" in capsys.readouterr().out
    for filename, keys in panels.items():
        shown = [
            e for i, e in enumerate(expected) if "cosebis" not in filename or i != 1
        ]
        for ax, key in zip(figures[filename].axes, keys, strict=True):
            for container, values in zip(ax.containers, shown, strict=True):
                points, _, (bars,) = container
                npt.assert_allclose(points.get_ydata(), values[key])
                ends = np.array([segment[:, 1] for segment in bars.get_segments()])
                npt.assert_allclose(ends, values[key][:, None] + [-1, 1])
    plt.close("all")


def test_an_analytic_covariance_has_no_correction_for_the_number_of_skies(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import compare_b_modes

    entry, expected = _entry(np.random.default_rng(2))
    entry["xip_B"]["skies"] = None
    corrections = {
        "xip_B": 1,
        "xim_B": (50 - 3 - 2) / (50 - 1),
        "bb": (50 - 4 - 2) / (50 - 1),
    }
    for key, correction in corrections.items():
        n = len(expected[key])
        whole_range = compare_b_modes.pte_matrix(entry, key)[0, -1]
        npt.assert_allclose(
            whole_range, chi2.sf(correction * np.sum(expected[key] ** 2), n)
        )
