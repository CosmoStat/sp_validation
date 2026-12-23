"""``fields`` and ``measure_real`` return the raw 3x2pt signal, so they take no
catalogue that is declared to a blind."""

import numpy as np
import pytest

pytest.importorskip("treecorr")
pytest.importorskip("pymaster")

from sp_validation import measure_3x2pt as m3  # noqa: E402
from sp_validation.tests.test_measure_3x2pt import _survey, _uniform  # noqa: E402


@pytest.mark.parametrize("space", ["harmonic", "real"])
def test_raw_signal_is_measured_from_open_sources_only(space, tmp_path):
    """The same galaxies are measured when they declare ``none``, and refused when they
    declare a blind or nothing at all. Naming the blind does not open it either:
    ``write_vector``, which conceals what it returns, is the way in."""
    rng = np.random.default_rng(1)
    survey = _survey(tmp_path)
    survey.recipe["lmax"] = 60

    def catalogue(n, **columns):
        ra, dec = _uniform(n, 10.0, rng)
        return dict(ra=ra, dec=dec, w=np.ones(n), bin=np.zeros(n, int), **columns)

    e1, e2 = 0.2 * rng.standard_normal((2, 2000))
    galaxies, lenses = catalogue(2000, e1=e1, e2=e2), catalogue(200)
    measure, sky = {
        "harmonic": (m3.fields, np.ones(12 * 32**2)),
        "real": (m3.measure_real, catalogue(1000)),
    }[space]

    def signal(declared, **options):
        return measure(survey, dict(galaxies, **declared), lenses, sky, **options)

    assert signal(dict(blind="none"))
    for declared in (dict(blind="toy"), {}):
        with pytest.raises(ValueError, match="declares blind"):
            signal(declared)
    with pytest.raises((TypeError, ValueError)):
        signal(dict(blind="toy"), blind="toy")
