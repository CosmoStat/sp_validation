"""D and X of a small mock sky against a count of its pairs one by one."""

import numpy as np
import pytest

from sp_validation import preferred_axis

GRIDS = ((5 / 60, 1.5, (3, 5, 8, 12, 20)), (0.5, 3.0, (20, 35, 60)))


@pytest.fixture(scope="module")
def sky():
    """5,000 galaxies across ra = 0, whose e1 varies over about a degree."""
    rng = np.random.default_rng(1)
    n = 5000
    ra, dec = rng.uniform(-3, 3, n), rng.uniform(58.5, 61.5, n)
    e1 = 0.03 * np.sin(2 * ra) + 0.02 * np.cos(5 * dec) + 0.01 * rng.normal(size=n)
    e2 = 0.01 * np.sin(4 * dec + ra) + 0.01 * rng.normal(size=n)
    w, label = rng.uniform(0.5, 1.5, n), rng.integers(-1, 2, n)
    return dict(ra=ra % 360, dec=dec, e1=e1, e2=e2, w=w, bin=label)


def one_by_one(sky, edges, first, second):
    """D and X over the pairs of a galaxy of ``first`` with one of ``second``."""
    a, d = np.radians(sky["ra"]), np.radians(sky["dec"])
    at = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    chord = np.linalg.norm(at[first][:, None] - at[second], axis=2)
    ring = np.digitize(np.degrees(2 * np.arcsin(chord / 2)) * 60, edges) - 1
    shapes = [
        [sky[k][m] - np.average(sky[k][m], weights=sky["w"][m]) for k in ("e1", "e2")]
        for m in (first, second)
    ]
    w = np.outer(sky["w"][first], sky["w"][second])
    (a1, a2), (b1, b2) = shapes
    products = (
        np.outer(a1, b1) - np.outer(a2, b2),
        np.outer(a1, b2) + np.outer(a2, b1),
    )
    keep = (ring >= 0) & (ring < len(edges) - 1)

    def rings(v):
        return np.bincount(ring[keep], v[keep], len(edges) - 1)

    return [rings(w * p) / rings(w) for p in products]


def test_matches_the_pairs_counted_one_by_one(sky):
    result = preferred_axis.measure(sky, grids=GRIDS, parts=4, workers=2)
    assert result["edges"] == [3, 5, 8, 12, 20, 35, 60]
    assert [p["bins"] for p in result["pairs"]] == [None, [0, 0], [0, 1], [1, 1]]
    everyone = np.ones(len(sky["ra"]), bool)
    for p in result["pairs"]:
        sides = [
            everyone if p["bins"] is None else sky["bin"] == p["bins"][s]
            for s in (0, 1)
        ]
        D, X = one_by_one(sky, result["edges"], *sides)
        # the grid moves a galaxy by up to half a pixel: 2% of the signal here
        np.testing.assert_allclose(p["D"], D, atol=1e-5)
        np.testing.assert_allclose(p["X"], X, atol=1e-5)
        assert np.linalg.eigvalsh(p["covariance_D"]).min() > -1e-15
    assert result["pairs"][0]["D"][0] > 3e-4  # e1 alone is coherent here


def test_command_writes_table_and_figure(sky, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(preferred_axis, "GRIDS", GRIDS)
    monkeypatch.setitem(preferred_axis.measure.__kwdefaults__, "grids", GRIDS)
    monkeypatch.setitem(preferred_axis.measure.__kwdefaults__, "parts", 4)
    np.savez(tmp_path / "sources.npz", blind="unions", **sky)
    out, png = tmp_path / "axis.json", tmp_path / "axis.png"
    preferred_axis.main(
        [str(tmp_path / "sources.npz"), "--out", str(out), "--figure", str(png)]
    )
    assert "0 x 1" in capsys.readouterr().out
    assert out.stat().st_size > 0 and png.stat().st_size > 0
