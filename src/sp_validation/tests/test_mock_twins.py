"""Known answers of mock twins (sp_validation.mocks.twins)."""

import numpy as np
import pandas as pd

from sp_validation.mocks import twins


def _patch(n=500, seed=0):
    rng = np.random.default_rng(seed)
    e = 0.3 * rng.random(n) * np.exp(2j * np.pi * rng.random(n))
    p = 0.02 * np.exp(2j * np.pi * rng.random(n))
    return pd.DataFrame(
        dict(
            RA=150 + rng.random(n),
            Dec=2 + rng.random(n),
            w=rng.random(n) + 0.5,
            TOM_BIN_ID=rng.integers(0, 5, n),
            e1=e.real,
            e2=e.imag,
            g1=e.real,
            g2=e.imag,
            e1_PSF=p.real,
            e2_PSF=p.imag,
        )
    )


def _twin(n, k=2, seed=1):
    rng = np.random.default_rng(seed)
    z = np.zeros((k, n), np.float32)
    return dict(
        s1=z,
        s2=z,
        b1=z + 0.01,
        b2=z - 0.02,
        phi=rng.uniform(0, np.pi, (k, n)).astype(np.float32),
    )


def test_unsheared_twin_keeps_each_modulus():
    gal = _patch()
    out = twins.compose(gal, _twin(len(gal)), 0)
    np.testing.assert_allclose(
        np.hypot(out.e1, out.e2), np.hypot(gal.e1, gal.e2), rtol=1e-6
    )


def test_injections_add_alpha_psf_and_scaled_b():
    gal, tw = _patch(), _twin(500)
    base = twins.compose(gal, tw, 1)
    out = twins.compose(gal, tw, 1, alpha=0.03, b_scale=0.5)
    np.testing.assert_allclose(
        out.e1 - base.e1, 0.03 * gal.e1_PSF + 0.5 * 0.01, atol=1e-7
    )
    np.testing.assert_allclose(
        out.e2 - base.e2, 0.03 * gal.e2_PSF - 0.5 * 0.02, atol=1e-7
    )


def test_g_has_zero_weighted_mean_per_bin():
    gal = _patch()
    out = twins.compose(gal, _twin(len(gal)), 0, alpha=0.1)
    for _, b in out.groupby("TOM_BIN_ID"):
        assert abs(np.average(b.g1 + 1j * b.g2, weights=b.w)) < 1e-12


def test_placements_are_separated():
    gal = _patch()
    rot, radius = twins.placements(
        gal.RA.to_numpy(), gal.Dec.to_numpy(), 8, seed=3, gap=5.0
    )
    from sp_validation.mocks.painted import _unit_vectors

    vec, _, _ = _unit_vectors(gal.RA.to_numpy(), gal.Dec.to_numpy())
    c = vec.mean(0) / np.linalg.norm(vec.mean(0))
    centres = rot @ c
    sep = np.degrees(np.arccos(np.clip(centres @ centres.T, -1, 1)))
    assert np.all(sep[~np.eye(8, dtype=bool)] >= 2 * radius + 5.0 - 1e-9)


def test_shared_angle_turns_the_paired_difference():
    old, new = _patch(seed=0), _patch(seed=3)
    tw = _twin(len(old))
    a, b = twins.compose(old, tw, 0), twins.compose(new, tw, 0)
    turn = np.exp(2j * tw["phi"][0].astype(float))
    real = (new.e1 - old.e1) + 1j * (new.e2 - old.e2)
    np.testing.assert_allclose(
        (b.e1 - a.e1) + 1j * (b.e2 - a.e2), real * turn, atol=1e-6
    )


def test_pair_summary_quantiles_and_empirical_pte():
    from sp_validation.scorecard.twins import summarise_pairs

    x = np.linspace(-1, 1, 101)
    runs = [
        dict(
            samples=dict(
                all=dict(delta_alpha=float(v), bmodes=dict(chi2_B=float(abs(v))))
            )
        )
        for v in x
    ]
    data = dict(
        paired=dict(samples=dict(all=dict(delta_alpha=0.9, bmodes=dict(chi2_B=0.5))))
    )
    s = summarise_pairs(runs, data)["stats"]
    assert s["samples/all/delta_alpha"]["q"][2] == 0
    np.testing.assert_allclose(
        s["samples/all/delta_alpha"]["empirical_pte"], np.mean(np.abs(x) >= 0.9)
    )
    np.testing.assert_allclose(
        s["samples/all/bmodes/chi2_B"]["empirical_pte"], np.mean(np.abs(x) >= 0.5)
    )
