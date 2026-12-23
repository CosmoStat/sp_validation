"""What the 3x2pt measurement gives out unblinded holds no signal of a catalogue that is
declared to a blind."""

import numpy as np
import pytest

pytest.importorskip("treecorr")
pytest.importorskip("pymaster")

from sp_validation import blinding  # noqa: E402
from sp_validation import measure_3x2pt as m3  # noqa: E402
from sp_validation.cloe.survey import Survey  # noqa: E402
from sp_validation.tests.test_3x2pt_small_sky import _recipe  # noqa: E402
from sp_validation.tests.test_measure_3x2pt import _survey, _uniform  # noqa: E402


@pytest.mark.parametrize("space", ["harmonic", "real"])
def test_raw_signal_is_measured_from_open_sources_only(space, tmp_path):
    """``fields`` and ``measure_real`` return raw signal. They measure galaxies that
    declare ``none``, and refuse the same ones declared to a blind or to nothing. Naming
    the blind does not open it: ``write_vector``, which conceals what it returns, does."""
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


def test_the_saved_b_modes_have_the_masks_leak_taken_out(tmp_path):
    """The masks turn part of the E modes into B modes, and the B modes are saved in the
    open beside a blinded vector: the file holds them less that part, whose amplitude is
    the signal's."""
    import healpy as hp

    survey = Survey.load(_recipe(tmp_path))
    mask = hp.read_map(tmp_path / "footprint.fits")
    rng = np.random.default_rng(1)

    def catalogue(n, **columns):
        dec = np.degrees(np.arcsin(rng.uniform(0.7, 1, n)))
        place = dict(ra=360 * rng.random(n), dec=dec, bin=rng.integers(0, 2, n))
        return dict(place, w=np.ones(n), **columns)

    e1, e2 = 0.2 * rng.standard_normal((2, 4000))
    galaxies, lenses = catalogue(4000, e1=e1, e2=e2, blind="none"), catalogue(1000)
    vector, nulls = tmp_path / "vector.sacc", tmp_path / "nulls.npz"
    m3.write_vector(
        survey, galaxies, lenses, mask, vector, blind=blinding.NONE, nulls=nulls
    )
    f = m3.fields(survey, galaxies, lenses, mask)
    _, norm, leak = m3.windows(survey, f)
    close = m3.close_pairs(survey, galaxies)
    whole, clean = (
        m3.nulls_harmonic(survey, f, norm, part, close)["BB"]
        for part in (0 * leak, leak)
    )
    saved = np.load(nulls)["BB"]
    np.testing.assert_allclose(saved, clean)
    assert np.abs(whole - clean).max() > 1e-3 * np.abs(clean).max()
