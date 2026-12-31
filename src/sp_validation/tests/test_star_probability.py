"""The star probability and the selection's cut on it."""

import numpy as np
import numpy.testing as npt
import pytest

from sp_validation import response, star_probability
from sp_validation.sample import pipeline

CUTS = response.Cuts(7.0, 500.0, 0.2, 9.0, False, "NGMIX_SNR", "both")
# AB magnitudes in u, g, r, i, z, z2 of an M dwarf and of a galaxy at z = 0.5
STAR = (24.6, 22.2, 20.8, 19.5, 18.9, 18.9)
GALAXY = (23.0, 22.4, 21.4, 20.9, 20.6, 20.6)


def rows(mags, size, size_err=0.02, snr=80.0):
    """Columns of all five images for objects of ``mags`` [n, 6] and sizes over a
    PSF area of 0.2."""
    mags = np.atleast_2d(np.asarray(mags, float))
    n = len(mags)
    flux = 10 ** (0.4 * (star_probability.MICROJANSKY - mags))
    out = {f"EXTINCTION_{q}": np.zeros(n) for q in star_probability.BANDS}
    for s in response.SUFFIX.values():
        for i, q in enumerate(star_probability.BANDS):
            out[f"FLUX_AP_{q}_{s}"] = flux[:, i]
            out[f"FLUXERR_AP_{q}_{s}"] = flux[:, i] / 50
        out[f"NGMIX_T_{s}"] = np.broadcast_to(size, n) * 0.2
        out[f"NGMIX_T_ERR_{s}"] = np.full(n, size_err * 0.2)
        out[f"NGMIX_T_PSF_RECONV_{s}"] = np.full(n, 0.2)
        out[f"NGMIX_SNR_{s}"] = np.full(n, snr)
        out[f"NGMIX_FLAGS_{s}"] = np.zeros(n, int)
        out[f"NGMIX_G1_{s}"] = out[f"NGMIX_G2_{s}"] = np.zeros(n)
    return out


def probability(data):
    columns = response.branch_columns(data, "ns", snr="NGMIX_SNR")
    return star_probability.probability(columns["star_features"])


def test_a_point_is_a_star_and_a_resolved_galaxy_is_not():
    p = probability(rows([STAR, GALAXY], [0.0, 1.5]))
    assert p[0] > 0.9
    assert p[1] < 0.01


def test_no_probability_beyond_the_training():
    faint = np.array(STAR) + star_probability.MAG_MAX - STAR[2]
    p = probability(rows([faint - 0.01, faint + 0.01], 0.0))
    npt.assert_array_equal(np.isnan(p), [False, True])


def test_a_missing_band_is_nan_whether_zero_or_absent():
    zero, absent = rows([STAR, GALAXY], 0.3), rows([STAR, GALAXY], 0.3)
    zero["FLUX_AP_u_NOSHEAR"] = np.zeros(2)
    del absent["FLUX_AP_u_NOSHEAR"], absent["FLUXERR_AP_u_NOSHEAR"]
    npt.assert_array_equal(probability(zero), probability(absent))


def test_a_noisy_color_does_not_make_a_faint_galaxy_a_star():
    """At the border of the i and z images their errors are above the flux of a
    galaxy of r = 24, and its color is anything."""
    n = 41
    faint = rows(np.tile(np.array(GALAXY) + 2.6, (n, 1)), 0.8, size_err=0.25, snr=12.0)
    for q, seed in (("i", 1), ("z2", 2)):
        noise = np.random.default_rng(seed).normal(0, 1.3, n)
        faint[f"FLUX_AP_{q}_NOSHEAR"] = faint[f"FLUX_AP_{q}_NOSHEAR"] + noise
        faint[f"FLUXERR_AP_{q}_NOSHEAR"] = np.full(n, 1.3)
    for q in ("g", "z"):
        faint[f"FLUX_AP_{q}_NOSHEAR"] = np.zeros(n)
    assert (probability(faint) < 0.05).mean() > 0.9


def test_the_cut_drops_stars_and_keeps_what_has_no_probability():
    faint = np.array(STAR) + 5
    data = rows([STAR, GALAXY, faint], [0.25, 1.5, 0.25])
    columns = response.branch_columns(data, "ns", snr="NGMIX_SNR")
    cut = CUTS._replace(star_prob_max=0.05)
    npt.assert_array_equal(response.select(columns, CUTS), [True, True, True])
    npt.assert_array_equal(response.select(columns, cut), [False, True, True])
    # each image by its own photometry
    for i, q in enumerate(star_probability.BANDS):
        data[f"FLUX_AP_{q}_1P"] = data[f"FLUX_AP_{q}_1P"][[1, 1, 2]]
    data["NGMIX_T_1P"] = data["NGMIX_T_1P"][[1, 1, 2]]
    columns = response.branch_columns(data, "p1", snr="NGMIX_SNR")
    npt.assert_array_equal(response.select(columns, cut), [True, True, True])


def test_rows_sliced_first_or_last_are_selected_alike():
    data = rows([STAR, GALAXY, STAR, GALAXY], [0.25, 1.5, 0.3, 0.9])
    pick = np.array([0, 3])
    table = np.rec.fromarrays(list(data.values()), names=list(data))
    for source in (data, table):
        whole = response.branch_columns(source, "ns", snr="NGMIX_SNR")
        part = response.branch_columns(source, "ns", snr="NGMIX_SNR", selection=pick)
        for name in part:
            npt.assert_array_equal(part[name], whole[name][pick])


def test_the_cut_needs_the_photometry():
    data = rows([STAR], 0.25)
    del data["FLUX_AP_r_NOSHEAR"]
    columns = response.branch_columns(data, "ns", snr="NGMIX_SNR")
    response.select(columns, CUTS)
    with pytest.raises(ValueError, match="gal_star_prob_max"):
        response.select(columns, CUTS._replace(star_prob_max=0.05))


def test_the_build_reads_what_the_cut_needs():
    selection = pipeline.load_yaml(
        pipeline.ROOT / "config/calibration/mask_per_image_detection.yaml"
    )
    data = rows([STAR, GALAXY], [0.25, 1.5])
    read = pipeline.source_columns(selection, ["NGMIX_SLOT", *data])
    assert set(star_probability.photometry_columns("2M")) <= set(read)
    del selection["metacal"]["gal_star_prob_max"]
    read = pipeline.source_columns(selection, ["NGMIX_SLOT", *data])
    assert not any(name.startswith("FLUX_AP") for name in read)
