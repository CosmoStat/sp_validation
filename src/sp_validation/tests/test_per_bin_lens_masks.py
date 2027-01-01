"""Tests for per-bin lens masks in covariance and 3x2pt measurement.

Verifies that ``catalogue_masks``, ``random_power``, ``random_pair_noise``,
``measure_3x2pt.fields``, and ``measure_3x2pt.windows`` accept either a single
HEALPix lens mask array (legacy behavior, unchanged to rounding) or a
``{field: mask}`` mapping giving each lens bin its own footprint.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from sp_validation import measure_3x2pt as m3
from sp_validation.cloe.survey import Survey


def _ensure_healpy_and_pymaster(monkeypatch):
    """Use real ducc0/healpy/pymaster if installed, else deterministic in-memory stubs."""
    try:
        import ducc0  # noqa: F401
    except ImportError:
        ducc0 = types.ModuleType("ducc0")
        ducc0.misc = types.SimpleNamespace(
            GL_thetas=lambda n: np.linspace(0.01, np.pi - 0.01, n),
            GL_weights=lambda n, _: np.ones(n) / n,
        )
        monkeypatch.setitem(sys.modules, "ducc0", ducc0)
    try:
        import healpy as hp
    except ImportError:
        hp = types.ModuleType("healpy")
        hp.UNSEEN = -1.6375e30
        maps: dict[str, np.ndarray] = {}

        def nside2npix(nside):
            return 12 * int(nside) ** 2

        def npix2nside(npix):
            n = int(round(np.sqrt(int(npix) / 12)))
            assert 12 * n * n == int(npix), f"invalid npix {npix}"
            return n

        def nside2pixarea(nside):
            return 4.0 * np.pi / nside2npix(nside)

        def write_map(path, m, **kw):
            maps[str(path)] = np.asarray(m, dtype=float).copy()
            Path(path).write_bytes(b"FAKE_HEALPIX")

        def read_map(path, dtype=float, **kw):
            return np.asarray(maps[str(path)], dtype=dtype).copy()

        def ang2pix(nside, ra, dec, lonlat=True):
            ra = np.asarray(ra, dtype=float) % 360.0
            dec = np.clip(np.asarray(dec, dtype=float), -90.0, 90.0)
            # Deterministic 1-to-1 bucketing into [0, npix)
            ix = np.floor(ra / 360.0 * (4 * nside)).astype(int) % (4 * nside)
            iy = np.floor((dec + 90.0) / 180.0 * (3 * nside)).astype(int)
            iy = np.clip(iy, 0, 3 * nside - 1)
            return iy * (4 * nside) + ix

        def ring2nest(nside, ipix):
            return np.asarray(ipix, dtype=int)

        def nest2ring(nside, ipix):
            return np.asarray(ipix, dtype=int)

        def ud_grade(m, nside_out):
            m = np.asarray(m, dtype=float)
            n_in = npix2nside(len(m))
            if n_in == nside_out:
                return m.copy()
            if n_in > nside_out:
                ratio = (n_in // nside_out) ** 2
                return m.reshape(-1, ratio).mean(axis=1)
            ratio = (nside_out // n_in) ** 2
            return np.repeat(m, ratio)

        def map2alm(m, lmax=None, iter=0):
            m = np.asarray(m, dtype=float)
            nside = npix2nside(len(m))
            lmax = 3 * nside - 1 if lmax is None else int(lmax)
            # Encode mean in ell=0 and higher moments deterministically
            alm = np.zeros(lmax + 1, dtype=float)
            alm[0] = np.sqrt(4.0 * np.pi) * float(np.mean(m))
            if lmax >= 1:
                alm[1] = float(np.std(m))
            return alm

        def alm2cl(a, b=None):
            a = np.asarray(a, dtype=float)
            b = a if b is None else np.asarray(b, dtype=float)
            if len(a) != len(b):
                raise ValueError(f"alm2cl size mismatch: {len(a)} != {len(b)}")
            return a * b

        hp.nside2npix = nside2npix
        hp.npix2nside = npix2nside
        hp.nside2pixarea = nside2pixarea
        hp.write_map = write_map
        hp.read_map = read_map
        hp.ang2pix = ang2pix
        hp.ring2nest = ring2nest
        hp.nest2ring = nest2ring
        hp.ud_grade = ud_grade
        hp.map2alm = map2alm
        hp.alm2cl = alm2cl
        monkeypatch.setitem(sys.modules, "healpy", hp)

    try:
        import pymaster as nmt
    except ImportError:
        nmt = types.ModuleType("pymaster")

        class _NmtField:
            def __init__(self, mask, maps, spin=0, lmax=None):
                self.mask = np.asarray(mask, dtype=float).copy()
                self.lmax = lmax
                self.Nw = 0.0

            def get_mask_alms(self):
                return hp.map2alm(self.mask, lmax=3 * hp.npix2nside(len(self.mask)) - 1)

        class _NmtFieldCatalog:
            def __init__(self, pos, w, field, lmax, lmax_mask=None, spin=2, lonlat=True):
                self.w = np.asarray(w, dtype=float)
                self.lmax = lmax
                self.lmax_mask = lmax_mask or lmax
                self.Nw = float(np.sum(self.w**2)) / (4.0 * np.pi)
                # length and type as this healpy's own, real or stand-in
                self._alm = np.zeros_like(hp.map2alm(np.zeros(hp.nside2npix(1)), lmax=self.lmax_mask))
                self._alm[0] = float(np.sum(self.w)) / np.sqrt(4.0 * np.pi)

            def get_mask_alms(self):
                return self._alm.copy()

        class _NmtFieldCatalogClustering:
            def __init__(self, pos, w, rpos, rw, lmax, mask=None, lonlat=True):
                self.pos = pos
                self.w = np.asarray(w, dtype=float)
                self.mask = np.asarray(mask, dtype=float).copy()
                self.lmax = lmax
                self.Nw = 0.0

            def get_mask_alms(self):
                return hp.map2alm(self.mask, lmax=3 * hp.npix2nside(len(self.mask)) - 1)

        class _NmtBin:
            @classmethod
            def from_lmax_linear(cls, lmax, nlb):
                return SimpleNamespace(lmax=lmax, nlb=nlb)

        class _NmtWorkspace:
            def __init__(self, fa, fb):
                self.fa, self.fb = fa, fb

            @classmethod
            def from_fields(cls, fa, fb, bins):
                return cls(fa, fb)

            def get_coupling_matrix(self):
                lmax = self.fa.lmax
                n = lmax + 1
                wa = float(self.fa.get_mask_alms()[0].real)
                wb = float(self.fb.get_mask_alms()[0].real)
                scale = wa * wb / (4.0 * np.pi)
                if isinstance(self.fa, _NmtFieldCatalog) and isinstance(
                    self.fb, _NmtFieldCatalog
                ):
                    return np.eye(4 * n) * scale
                return np.eye(n) * scale

        from types import SimpleNamespace

        nmt.NmtField = _NmtField
        nmt.NmtFieldCatalog = _NmtFieldCatalog
        nmt.NmtFieldCatalogClustering = _NmtFieldCatalogClustering
        nmt.NmtBin = _NmtBin
        nmt.NmtWorkspace = _NmtWorkspace
        monkeypatch.setitem(sys.modules, "pymaster", nmt)

    return hp, nmt


def _make_survey(tmp_path: Path, hp, n_lens: int = 2, n_source: int = 1, nside: int = 8):
    npix = hp.nside2npix(nside)
    mask_full = np.zeros(npix, dtype=float)
    mask_full[: npix // 2] = 1.0  # f_sky = 0.50
    mask_sub = np.zeros(npix, dtype=float)
    mask_sub[: npix // 4] = 1.0  # f_sky = 0.25 (half of mask_full)

    fp_path = tmp_path / "footprint.fits"
    hp.write_map(fp_path, mask_full)

    z = np.linspace(0.01, 1.5, 50)
    nz_src = np.column_stack([z] + [np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2)] * n_source)
    nz_lens = np.column_stack([z] + [np.exp(-0.5 * ((z - 0.3) / 0.1) ** 2)] * n_lens)
    (tmp_path / "nz_src.txt").write_text(
        "\n".join(" ".join(f"{v:.6f}" for v in row) for row in nz_src) + "\n"
    )
    (tmp_path / "nz_lens.txt").write_text(
        "\n".join(" ".join(f"{v:.6f}" for v in row) for row in nz_lens) + "\n"
    )
    record = tmp_path / "survey.json"
    record.write_text(
        json.dumps(
            {
                "samples": {
                    f"bin{i + 1}": {"n_eff": 1.0, "sigma_e_per_component": 0.25}
                    for i in range(n_source)
                }
            }
        )
    )
    sv = Survey(
        dict(
            lmax=12,
            nside=nside,
            bands=dict(ell_min=2, ell_max=12, n=2),
            theta=dict(min_arcmin=10.0, max_arcmin=60.0, nbins=3),
            sources=dict(
                survey=str(record),
                nz=str(tmp_path / "nz_src.txt"),
                footprint=str(fp_path),
            ),
            lenses=dict(
                nz=str(tmp_path / "nz_lens.txt"),
                footprint=str(fp_path),
                bias=[1.5] * n_lens,
                count=1_000_000,
                area_deg2=1000.0,
                fractions=[1.0 / n_lens] * n_lens,
            ),
        )
    )
    return sv, mask_full, mask_sub


def _make_catalogues(n_lens=2, n_source=1, seed=0):
    rng = np.random.default_rng(seed)
    n_src = 400
    sources = dict(
        ra=rng.uniform(0, 360, n_src),
        dec=rng.uniform(-90, 0, n_src),
        e1=0.2 * rng.standard_normal(n_src),
        e2=0.2 * rng.standard_normal(n_src),
        w=rng.uniform(0.5, 1.5, n_src),
        bin=rng.integers(0, n_source, n_src),
        blind="none",
    )
    n_len = 600
    lenses = dict(
        ra=rng.uniform(0, 360, n_len),
        dec=rng.uniform(-90, 90, n_len),
        w=rng.uniform(0.5, 1.5, n_len),
        bin=rng.integers(0, n_lens, n_len),
    )
    n_ran = 2000
    randoms = dict(
        ra=rng.uniform(0, 360, n_ran),
        dec=rng.uniform(-90, 90, n_ran),
        w=np.ones(n_ran),
    )
    return sources, lenses, randoms


def test_catalogue_masks_per_bin_lens_masks_and_single_mask_backcompat(
    tmp_path, monkeypatch
):
    hp, _ = _ensure_healpy_and_pymaster(monkeypatch)
    from sp_validation.cloe import covariance as cv
    sv, mask_full, mask_sub = _make_survey(tmp_path, hp, n_lens=2, n_source=1)
    sources, _, _ = _make_catalogues(n_lens=2, n_source=1)

    # 1. Single array still works and returns shared "g" key
    m_single, bias_single, norm_single, spec_single = cv.catalogue_masks(
        sv, sources, mask_full, nside=8, coarse=8
    )
    assert "g" in m_single and "g0" not in m_single
    assert norm_single["g0", "g0"] == pytest.approx(norm_single["g1", "g1"])

    # 2. Per-bin dict with distinct masks produces distinct g0, g1 keys & norms
    m_per, bias_per, norm_per, spec_per = cv.catalogue_masks(
        sv, sources, {"g0": mask_full, "g1": mask_sub}, nside=8, coarse=8
    )
    assert "g0" in m_per and "g1" in m_per and "g" not in m_per
    assert np.mean(m_per["g0"]) == pytest.approx(0.5)
    assert np.mean(m_per["g1"]) == pytest.approx(0.25)
    # Normalization <W_g^2> for binary masks scales with f_sky (0.25 vs 0.50 -> ratio 0.5)
    assert norm_per["g1", "g1"] < norm_per["g0", "g0"]
    assert ("g0", "g1") in spec_per

    # 3. Per-bin dict with identical masks matches single-mask norms & noise bias
    m_same, bias_same, norm_same, _ = cv.catalogue_masks(
        sv, sources, {"g0": mask_full, "g1": mask_full}, nside=8, coarse=8
    )
    for k in bias_single:
        assert bias_same[k] == pytest.approx(bias_single[k], rel=1e-12)
    for pair in norm_single:
        assert norm_same[pair] == pytest.approx(norm_single[pair], rel=1e-12)

    # 4. Missing lens bin key without "g" fallback raises KeyError
    with pytest.raises(KeyError):
        cv.catalogue_masks(sv, sources, {"g0": mask_full}, nside=8, coarse=8)


def test_random_power_and_random_pair_noise_per_bin_lens_masks(tmp_path, monkeypatch):
    hp, _ = _ensure_healpy_and_pymaster(monkeypatch)
    from sp_validation.cloe import covariance as cv
    sv, mask_full, mask_sub = _make_survey(tmp_path, hp, n_lens=2, n_source=1)
    _, _, randoms = _make_catalogues(n_lens=2, n_source=1)

    # Per-bin randoms with distinct masks: g1 lives on half the area, so its
    # random shot-noise power uses mask_sub (different from mask_full)
    ran_binned = dict(randoms, bin=np.arange(len(randoms["ra"])) % 2)
    rp_single = cv.random_power(sv, ran_binned, mask_full)
    rp_per = cv.random_power(sv, ran_binned, {"g0": mask_full, "g1": mask_sub})
    assert rp_per["g0", "g0"] == pytest.approx(rp_single["g0", "g0"], rel=1e-14)
    # g1 has half the area and ~half the randoms inside mask_sub -> ~same n_R,
    # wait: area_1 ~ 0.5 area_0 and N_1 ~ 0.5 N_0 so area/N is similar, whereas
    # if we weight randoms outside mask_sub differently, g1 must exclude them!
    w_outside = np.where(m3.inside(mask_sub, ran_binned["ra"], ran_binned["dec"]), 1.0, 10.0)
    ran_weighted = dict(ran_binned, w=w_outside)
    rp_w_single = cv.random_power(sv, ran_weighted, mask_full)
    rp_w_per = cv.random_power(sv, ran_weighted, {"g0": mask_full, "g1": mask_sub})
    # g1 under mask_sub excludes the w=10 randoms outside mask_sub
    assert rp_w_per["g1", "g1"] == pytest.approx(rp_per["g1", "g1"], rel=1e-14)
    assert rp_w_per["g1", "g1"] != pytest.approx(rp_w_single["g1", "g1"], rel=1e-2)

    # Shared randoms (no 'bin' column): cross term (g0, g1) uses overlap mask
    rp_shared = cv.random_power(sv, randoms, {"g0": mask_full, "g1": mask_sub})
    assert ("g0", "g1") in rp_shared and rp_shared["g0", "g1"] > 0

    # Disjoint lens masks have zero cross random power
    mask_disjoint = np.zeros_like(mask_full)
    mask_disjoint[len(mask_full) // 2 :] = 1.0
    rp_disjoint = cv.random_power(sv, randoms, {"g0": mask_full, "g1": mask_disjoint})
    assert rp_disjoint["g0", "g1"] == 0.0

    # random_pair_noise with per-bin masks: non-overlapping masks give zero
    # cross-covariance between g0 and g1, and same-mask dict equals single-mask
    class _FakeGeom:
        def __init__(self, masks):
            self.masks = masks

        def annuli(self, p, q, edges):
            mp = np.prod([self.masks[k] for k in p], axis=0)
            mq = np.prod([self.masks[k] for k in q], axis=0)
            val = float(np.mean(mp * mq))
            return np.full(len(edges) - 1, val)

    masks_same = {"g0": mask_full, "g1": mask_full, "l": mask_full}
    masks_single = {"g": mask_full, "l": mask_full}
    rp_same = cv.random_power(sv, randoms, {"g0": mask_full, "g1": mask_full})
    rp_one = cv.random_power(sv, randoms, mask_full)
    nb_same = cv.noise(sv, masks_same)
    nb_one = cv.noise(sv, masks_single)
    cov_same = cv.random_pair_noise(sv, masks_same, _FakeGeom(masks_same), nb_same, rp_same)
    cov_one = cv.random_pair_noise(sv, masks_single, _FakeGeom(masks_single), nb_one, rp_one)
    np.testing.assert_allclose(cov_same, cov_one, rtol=1e-13, atol=1e-15)

    # Disjoint g0 / g1 masks: cross-block between w(g0) and w(g1) must be 0
    masks_disj = {"g0": mask_full, "g1": mask_disjoint, "l": np.ones_like(mask_full)}
    nb_disj = cv.noise(sv, masks_disj)
    cov_disj = cv.random_pair_noise(sv, masks_disj, _FakeGeom(masks_disj), nb_disj, rp_disjoint)
    n_th = len(sv.theta_edges) - 1
    w_idx = [k for k, (_, st, _, _) in enumerate(sv.real_blocks) if st == "w"]
    s0, s1 = slice(w_idx[0] * n_th, (w_idx[0] + 1) * n_th), slice(
        w_idx[1] * n_th, (w_idx[1] + 1) * n_th
    )
    np.testing.assert_allclose(cov_disj[s0, s1], 0.0, atol=1e-15)
    assert np.all(np.diag(cov_disj[s0, s0]) > 0)
    assert np.all(np.diag(cov_disj[s1, s1]) > 0)


def test_measure_3x2pt_fields_and_windows_per_bin_lens_masks(tmp_path, monkeypatch):
    hp, _ = _ensure_healpy_and_pymaster(monkeypatch)
    sv, mask_full, mask_sub = _make_survey(tmp_path, hp, n_lens=2, n_source=1)
    sources, lenses, _ = _make_catalogues(n_lens=2, n_source=1)

    # Single mask still works
    f_single = m3.fields(sv, sources, lenses, mask_full)
    assert set(f_single) == {"g0", "g1", "l0"}
    np.testing.assert_array_equal(f_single["g0"].mask, mask_full)
    np.testing.assert_array_equal(f_single["g1"].mask, mask_full)

    # Per-bin masks: g1 gets mask_sub and only lenses inside mask_sub
    f_per = m3.fields(sv, sources, lenses, {"g0": mask_full, "g1": mask_sub})
    np.testing.assert_array_equal(f_per["g0"].mask, mask_full)
    np.testing.assert_array_equal(f_per["g1"].mask, mask_sub)
    count = {
        k: len(m3.lens_bin(sv, lenses, 1, m)[0])
        for k, m in (("full", mask_full), ("sub", mask_sub))
    }
    assert 0 < count["sub"] < count["full"]
    assert f_per["g0"].Nf == f_single["g0"].Nf
    assert f_per["g1"].Nf != f_single["g1"].Nf

    # windows() must NOT conflate g1's mask with g0's mask
    op_per, norm_per, _ = m3.windows(sv, f_per)
    idx_g0 = sv.pairs.index(("g0", "g0"))
    idx_g1 = sv.pairs.index(("g1", "g1"))
    assert norm_per[idx_g1] < norm_per[idx_g0]
    # And the g0-g0 window matches the single-mask g0-g0 window
    op_single, norm_single, _ = m3.windows(sv, f_single)
    np.testing.assert_allclose(op_per[idx_g0], op_single[idx_g0], rtol=1e-13)
    np.testing.assert_allclose(norm_per[idx_g0], norm_single[idx_g0], rtol=1e-13)


def test_fractional_and_mixed_nside_per_bin_lens_masks(tmp_path, monkeypatch):
    """Fractional per-bin masks keep random_pair_noise symmetric, PSD, and
    identical to single-mask when bins share one fractional mask; mixed-nside
    per-bin masks upgrade cleanly without alm2cl length mismatches."""
    hp, _ = _ensure_healpy_and_pymaster(monkeypatch)
    from sp_validation.cloe import covariance as cv

    sv, _, _ = _make_survey(tmp_path, hp, n_lens=2, n_source=1, nside=8)
    sources, lenses, randoms = _make_catalogues(n_lens=2, n_source=1)

    npix8 = hp.nside2npix(8)
    m_frac = np.zeros(npix8, dtype=float)
    m_frac[: npix8 // 4] = 0.2
    m_frac[npix8 // 4 : npix8 // 2] = 1.0

    m_frac_2 = np.zeros(npix8, dtype=float)
    m_frac_2[: npix8 // 4] = 0.8
    m_frac_2[npix8 // 4 : 3 * npix8 // 8] = 0.4

    class _FakeGeom:
        def __init__(self, masks):
            self.masks = masks

        def annuli(self, p, q, edges):
            mp = np.prod([self.masks[k] for k in p], axis=0)
            mq = np.prod([self.masks[k] for k in q], axis=0)
            return np.full(len(edges) - 1, float(np.mean(mp * mq)))

    # 1. Identical fractional masks in dict must match single-mask exactly
    rp_one = cv.random_power(sv, randoms, m_frac)
    rp_same = cv.random_power(sv, randoms, {"g0": m_frac, "g1": m_frac})
    for pair in rp_one:
        assert rp_same[pair] == pytest.approx(rp_one[pair], rel=1e-13)
    masks_one = {"g": m_frac, "l": m_frac}
    masks_same = {"g0": m_frac, "g1": m_frac, "l": m_frac}
    cov_one = cv.random_pair_noise(
        sv, masks_one, _FakeGeom(masks_one), cv.noise(sv, masks_one), rp_one
    )
    cov_same = cv.random_pair_noise(
        sv, masks_same, _FakeGeom(masks_same), cv.noise(sv, masks_same), rp_same
    )
    np.testing.assert_allclose(cov_same, cov_one, rtol=1e-13, atol=1e-15)
    assert np.min(np.linalg.eigvalsh(0.5 * (cov_same + cov_same.T))) >= -1e-15

    # 2. Distinct fractional masks must stay symmetric and PSD
    rp_diff = cv.random_power(sv, randoms, {"g0": m_frac, "g1": m_frac_2})
    masks_diff = {"g0": m_frac, "g1": m_frac_2, "l": np.ones(npix8)}
    cov_diff = cv.random_pair_noise(
        sv, masks_diff, _FakeGeom(masks_diff), cv.noise(sv, masks_diff), rp_diff
    )
    np.testing.assert_allclose(cov_diff, cov_diff.T, rtol=1e-13, atol=1e-15)
    assert np.min(np.linalg.eigvalsh(cov_diff)) >= -1e-15

    # 3. Mixed-nside per-bin masks (nside=8 and nside=4) must not crash alm2cl
    npix4 = hp.nside2npix(4)
    m_nside4 = np.zeros(npix4, dtype=float)
    m_nside4[: npix4 // 2] = 1.0
    m_mix, _, norm_mix, _ = cv.catalogue_masks(
        sv, sources, {"g0": m_frac, "g1": m_nside4}, nside=8, coarse=8
    )
    assert len(m_mix["g0"]) == len(m_mix["g1"]) == npix8
    assert norm_mix["g0", "g1"] > 0
    f_mix = m3.fields(sv, sources, lenses, {"g0": m_frac, "g1": m_nside4})
    op_mix, wn_mix, _ = m3.windows(sv, f_mix)
    assert np.all(np.isfinite(op_mix)) and np.all(np.isfinite(wn_mix))
