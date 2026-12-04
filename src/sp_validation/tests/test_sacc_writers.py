"""Tests for :mod:`sp_validation.cosmo_val.sacc_writers`.

Synthetic and fast: each ``*_to_sacc`` writer is exercised with in-memory
arrays, round-tripped through ``tmp_path``, and checked against the SACC layout
contract (data types, tags, ordering, covariance alignment). The analysis-file
assembler is verified to produce a single ``BlockDiagonalCovariance`` covering every
point with each per-statistic block correctly placed. One real small-nside
NaMaster round-trip proves the pseudo-Cℓ window survives the writer path.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sp_validation import sacc_io as sio
from sp_validation.blinding import NONE
from sp_validation.cosmo_val import sacc_writers as sw


def _nz(seed=0, n=40):
    rng = np.random.default_rng(seed)
    return np.linspace(0.01, 2.0, n), rng.uniform(0.1, 1.0, n)


def _spd(n, seed):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _theta(n=6):
    return np.geomspace(1.0, 100.0, n)


def _roundtrip(s, tmp_path, name):
    p = tmp_path / f"{name}.sacc"
    sio.save(s, str(p), blind=NONE)
    return sio.load(str(p))


META = {"catalogue_version": "vSYNTH", "npatch": 1}


# --------------------------------------------------------------------------- #
# Per-writer parts
# --------------------------------------------------------------------------- #
def test_xi_to_sacc_reporting(tmp_path):
    theta = _theta()
    xip, xim = np.arange(6) * 1e-5, np.arange(6) * 2e-5
    s = sw.xi_to_sacc(
        {0: _nz()}, META, theta, xip, xim, grid="reporting", theta_nom=theta * 1.01
    )
    s2 = _roundtrip(s, tmp_path, "xic")
    th, p, m = sio.get_xi(s2, (0, 0), grid="reporting")
    assert np.array_equal(th, theta)
    assert np.array_equal(p, xip) and np.array_equal(m, xim)
    assert s2.covariance is None  # reporting part has no cov until assembly


def test_xi_to_sacc_integration_diagonal(tmp_path):
    theta = np.geomspace(0.5, 300.0, 30)
    xip, xim = np.arange(30) * 1e-5, np.arange(30) * 2e-5
    varxip, varxim = np.arange(1, 31) * 1e-12, np.arange(1, 31) * 2e-12
    s = sw.xi_to_sacc(
        {0: _nz()},
        META,
        theta,
        xip,
        xim,
        grid="integration",
        variances=np.concatenate([varxip, varxim]),
    )
    assert type(s.covariance).__name__ == "DiagonalCovariance"
    s2 = _roundtrip(s, tmp_path, "xif")
    th, p, _ = sio.get_xi(s2, (0, 0), grid="integration")
    assert np.array_equal(th, theta) and np.array_equal(p, xip)
    assert np.array_equal(
        np.diag(s2.covariance.dense), np.concatenate([varxip, varxim])
    )


def test_pseudo_cl_to_sacc_window_and_rows(tmp_path):
    ell = np.array([30.0, 60.0, 90.0, 120.0])
    nbp = len(ell)
    # NaMaster (4, nbp): EE, EB, BE, BB.
    cl_all = np.vstack(
        [
            np.arange(nbp) * 1e-9,
            np.arange(nbp) * 2e-9,
            np.zeros(nbp),
            np.arange(nbp) * 3e-9,
        ]
    )

    class _Wsp:
        """Stand-in workspace: (n_cl_out, nbp, n_cl_in, nell) window array."""

        def __init__(self, nbp, nell):
            w = np.zeros((4, nbp, 4, nell))
            col = np.zeros((nbp, nell))
            for b in range(nbp):
                col[b, b * 3 : b * 3 + 3] = 1.0
            for out in range(4):
                w[out, :, out, :] = col
            self._w = w

        def get_bandpower_windows(self):
            return self._w

    s = sw.pseudo_cl_to_sacc(
        {0: _nz()},
        META,
        [((0, 0), {"ell_eff": ell, "cl_all": cl_all, "wsp": _Wsp(nbp, 24)})],
    )
    s2 = _roundtrip(s, tmp_path, "cl")
    ell_r, ee, bb, eb, window = sio.get_pseudo_cl(s2, (0, 0))
    assert np.array_equal(ell_r, ell)
    assert np.array_equal(ee, cl_all[0])  # EE row
    assert np.array_equal(bb, cl_all[3])  # BB row (index 3, not 2=BE)
    assert np.array_equal(eb, cl_all[1])  # EB row
    assert window.weight.shape == (24, nbp)


def _paper_pseudo_cl_reader():
    # A paper script, not a package module: load it by path.
    path = (
        Path(__file__).resolve().parents[3]
        / "papers/non_tomographic/bmodes/scripts/pseudo_cl_io.py"
    )
    spec = importlib.util.spec_from_file_location("pseudo_cl_io", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_pseudo_cl_data


def test_paper_pseudo_cl_reader(tmp_path):
    """The B-mode paper's reader maps NaMaster's EE/EB/BE/BB rows by name."""
    ell = np.array([30.0, 60.0, 90.0])
    cl_all = np.vstack(
        [np.arange(3) * 1e-9, np.arange(3) * 2e-9, np.zeros(3), np.arange(3) * 3e-9]
    )

    class _Workspace:
        def get_bandpower_windows(self):
            window = np.zeros((4, 3, 4, 12))
            for component in range(4):
                for band in range(3):
                    window[component, band, component, band * 4 : (band + 1) * 4] = 1.0
            return window

    part = sw.pseudo_cl_to_sacc(
        {0: _nz()},
        META,
        [((0, 0), {"ell_eff": ell, "cl_all": cl_all, "wsp": _Workspace()})],
    )
    path = tmp_path / "pseudo_cl.sacc"
    sio.save(part, str(path), blind=NONE)

    data = _paper_pseudo_cl_reader()(path)
    assert np.array_equal(data["ELL"], ell)
    assert np.array_equal(data["EE"], cl_all[0])
    assert np.array_equal(data["EB"], cl_all[1])
    assert np.array_equal(data["BB"], cl_all[3])


def test_pseudo_cl_to_sacc_real_namaster_pixel_window(tmp_path):
    """The SACC window gains pw²(ℓ) only when a map nside is supplied."""
    pytest.importorskip("pymaster")
    import healpy as hp

    from sp_validation.pseudo_cl import get_pseudo_cls_map

    nside = 32
    mask = np.ones(12 * nside**2)
    rng = np.random.default_rng(0)
    shear = (
        rng.normal(size=12 * nside**2) + 1j * rng.normal(size=12 * nside**2)
    ) * 1e-2
    ell_eff, cl_all, wsp = get_pseudo_cls_map(shear, mask, nside, "linear", ell_step=8)
    s = sw.pseudo_cl_to_sacc(
        {0: _nz()}, META, [((0, 0), {"ell_eff": ell_eff, "cl_all": cl_all, "wsp": wsp})]
    )
    s2 = _roundtrip(s, tmp_path, "clreal")
    ell_r, ee, bb, eb, window = sio.get_pseudo_cl(s2, (0, 0))
    assert np.array_equal(ell_r, ell_eff)
    assert np.array_equal(ee, cl_all[0]) and np.array_equal(bb, cl_all[3])
    # With nside unset, the workspace window carries no pixel window.
    assert window.weight.shape[1] == len(ell_eff)

    mapped = sw.pseudo_cl_to_sacc(
        {0: _nz()},
        META,
        [((0, 0), {"ell_eff": ell_eff, "cl_all": cl_all, "wsp": wsp, "nside": nside})],
    )
    mapped_window = mapped.get_bandpower_windows(mapped.indices(sio.CL_EE))
    pw2 = hp.pixwin(nside, lmax=window.weight.shape[0] - 1) ** 2
    nonzero = np.abs(window.weight) > 1e-20
    np.testing.assert_allclose(
        mapped_window.weight[nonzero] / window.weight[nonzero],
        np.broadcast_to(pw2[:, None], window.weight.shape)[nonzero],
        rtol=1e-12,
    )


def test_cosebis_to_sacc(tmp_path):
    En, Bn = np.arange(1, 11) * 1e-6, np.arange(1, 11) * 1e-7
    result = {"En": En, "Bn": Bn, "cov": _spd(20, 7)}
    s = sw.cosebis_to_sacc(
        {0: _nz()}, META, [((0, 0), result)], (1.0, 100.0), covariance=result["cov"]
    )
    s2 = _roundtrip(s, tmp_path, "co")
    n, E, B = sio.get_cosebis(s2, (0, 0))
    assert np.array_equal(n, np.arange(1, 11))
    assert np.array_equal(E, En) and np.array_equal(B, Bn)
    assert type(s2.covariance).__name__ == "FullCovariance"
    assert np.array_equal(s2.covariance.dense, result["cov"])


def test_pure_eb_to_sacc(tmp_path):
    theta = _theta()
    eb = {key: np.arange(6) * (i + 1) * 1e-6 for i, key in enumerate(sio.PURE_KEYS)}
    cov = _spd(6 * len(theta), 9)
    s = sw.pure_eb_to_sacc(
        {0: _nz()}, META, [((0, 0), {"theta": theta, **eb})], covariance=cov
    )
    s2 = _roundtrip(s, tmp_path, "eb")
    th, back = sio.get_pure_eb(s2, (0, 0))
    assert np.array_equal(th, theta)
    for key in sio.PURE_KEYS:
        assert np.array_equal(back[key], eb[key])
    assert np.array_equal(s2.covariance.dense, cov)


def _rho_tau_tables(nth=6, seed=0):
    rng = np.random.default_rng(seed)
    theta = _theta(nth)
    rho = {"theta": theta}
    for k in sw.RHO_K:
        for suffix in ("p", "m"):
            rho[f"rho_{k}_{suffix}"] = rng.normal(size=nth) * 1e-6
            rho[f"varrho_{k}_{suffix}"] = rng.uniform(1e-14, 1e-13, nth)
    tau = {"theta": theta}
    for k in sw.TAU_K:
        for suffix in ("p", "m"):
            tau[f"tau_{k}_{suffix}"] = rng.normal(size=nth) * 1e-6
            tau[f"vartau_{k}_{suffix}"] = rng.uniform(1e-14, 1e-13, nth)
    return rho, tau, theta


def test_rho_tau_to_sacc_diagonal(tmp_path):
    rho, tau, theta = _rho_tau_tables()
    s = sw.rho_tau_to_sacc({0: _nz()}, META, rho, [(0, tau)])
    s2 = _roundtrip(s, tmp_path, "rt")
    for k in sw.RHO_K:
        th, p, m = sio.get_rho(s2, k)
        assert np.array_equal(th, theta)
        assert np.array_equal(p, rho[f"rho_{k}_p"])
        assert np.array_equal(m, rho[f"rho_{k}_m"])
    for k in sw.TAU_K:
        th, p, m = sio.get_tau(s2, (0, 0), k)
        assert np.array_equal(p, tau[f"tau_{k}_p"])
    assert type(s2.covariance).__name__ == "DiagonalCovariance"


def test_rho_tau_to_sacc_tau_theory_block(tmp_path):
    """The (3·nbin) plus-only CovTauTh block scatters into the τ-plus rows/cols;
    τ-minus keeps a vartau diagonal, and cross plus↔minus stays zero."""
    rho, tau, theta = _rho_tau_tables()
    nbin = len(theta)
    n_plus = len(sw.TAU_K) * nbin  # τ-plus points (k-major, one component per k)
    tau_cov_th = _spd(n_plus, 11)
    s = sw.rho_tau_to_sacc(
        {0: _nz()}, META, rho, [(0, tau)], tau_cov_th_by_bin=[(0, tau_cov_th)]
    )
    assert type(s.covariance).__name__ == "FullCovariance"
    tr = ("source_0", sio.PSF_TRACER)
    tau_plus = np.concatenate(
        [s.indices(sio.TAU_PLUS.format(k=k), tr) for k in sw.TAU_K]
    )
    tau_minus = np.concatenate(
        [s.indices(sio.TAU_MINUS.format(k=k), tr) for k in sw.TAU_K]
    )
    s2 = _roundtrip(s, tmp_path, "rttau")
    dense = s2.covariance.dense
    # τ-plus sub-block equals the supplied theory covariance (scatter is correct).
    assert np.allclose(dense[np.ix_(tau_plus, tau_plus)], tau_cov_th)
    # τ-minus is diagonal from vartau; plus↔minus cross is zero.
    tau_minus_var = np.concatenate([np.asarray(tau[f"vartau_{k}_m"]) for k in sw.TAU_K])
    assert np.allclose(np.diag(dense[np.ix_(tau_minus, tau_minus)]), tau_minus_var)
    assert np.allclose(dense[np.ix_(tau_plus, tau_minus)], 0.0)


def test_rho_tau_to_sacc_tau_cov_shape_mismatch():
    rho, tau, _ = _rho_tau_tables()
    with pytest.raises(ValueError, match="tau_cov_th shape"):
        sw.rho_tau_to_sacc(
            {0: _nz()}, META, rho, [(0, tau)], tau_cov_th_by_bin=[(0, _spd(3, 1))]
        )


# --------------------------------------------------------------------------- #
# Analysis-file assembly
# --------------------------------------------------------------------------- #
def _make_parts(nz):
    theta = _theta()
    ell = np.array([30.0, 60.0, 90.0])

    class _Wsp:
        def get_bandpower_windows(self):
            w = np.zeros((4, 3, 4, 20))
            for out in range(4):
                for b in range(3):
                    w[out, b, out, b * 6 : b * 6 + 6] = 1.0
            return w

    xi = sw.xi_to_sacc(
        nz, META, theta, np.arange(6) * 1e-5, np.arange(6) * 2e-5, grid="reporting"
    )
    xi.add_covariance(_spd(len(xi.mean), 1))
    cl_all = np.vstack(
        [np.arange(3) * 1e-9, np.arange(3) * 2e-9, np.zeros(3), np.arange(3) * 3e-9]
    )
    cl = sw.pseudo_cl_to_sacc(
        nz,
        META,
        [((0, 0), {"ell_eff": ell, "cl_all": cl_all, "wsp": _Wsp()})],
        covariance=_spd(9, 2),
    )
    co = sw.cosebis_to_sacc(
        nz,
        META,
        [((0, 0), {"En": np.arange(1, 6) * 1e-6, "Bn": np.arange(1, 6) * 1e-7})],
        (1.0, 100.0),
        covariance=_spd(10, 3),
    )
    return [xi, cl, co]


def test_assemble_analysis_sacc_block_diagonal_covariance(tmp_path):
    nz = {0: _nz()}
    parts = _make_parts(nz)
    s = sw.assemble_analysis_sacc(parts)
    assert type(s.covariance).__name__ == "BlockDiagonalCovariance"
    assert s.covariance.dense.shape == (len(s.mean), len(s.mean))
    # every point covered; blocks placed and cross-blocks zero
    tr = ("source_0", "source_0")
    xi_idx = np.concatenate([s.indices(sio.XI_PLUS, tr), s.indices(sio.XI_MINUS, tr)])
    cl_idx = np.concatenate(
        [s.indices(sio.CL_EE, tr), s.indices(sio.CL_BB, tr), s.indices(sio.CL_EB, tr)]
    )
    co_idx = np.concatenate(
        [s.indices(sio.COSEBI_EE, tr), s.indices(sio.COSEBI_BB, tr)]
    )
    assert len(xi_idx) + len(cl_idx) + len(co_idx) == len(s.mean)
    dense = s.covariance.dense
    assert np.array_equal(dense[np.ix_(xi_idx, xi_idx)], parts[0].covariance.dense)
    assert np.array_equal(dense[np.ix_(cl_idx, cl_idx)], parts[1].covariance.dense)
    assert np.array_equal(dense[np.ix_(co_idx, co_idx)], parts[2].covariance.dense)
    assert np.array_equal(
        dense[np.ix_(xi_idx, cl_idx)], np.zeros((len(xi_idx), len(cl_idx)))
    )
    # round-trips
    s2 = _roundtrip(s, tmp_path, "analysis")
    assert type(s2.covariance).__name__ == "BlockDiagonalCovariance"
    assert np.allclose(s2.covariance.dense, s.covariance.dense)


def test_assemble_analysis_sacc_requires_covariance():
    nz = {0: _nz()}
    parts = _make_parts(nz)
    parts.append(
        sw.xi_to_sacc(
            nz,
            META,
            _theta(),
            np.arange(6) * 1e-5,
            np.arange(6) * 2e-5,
            grid="reporting",
        )
    )  # no covariance
    with pytest.raises(ValueError, match="own covariance block"):
        sw.assemble_analysis_sacc(parts)


def test_assemble_from_reloaded_parts(tmp_path):
    """Parts written to disk then reloaded assemble identically (the DAG path)."""
    nz = {0: _nz()}
    parts = _make_parts(nz)
    reloaded = []
    for i, part in enumerate(parts):
        sio.save(part, str(tmp_path / f"part{i}.sacc"), blind=NONE)
        reloaded.append(sio.load(str(tmp_path / f"part{i}.sacc")))
    s = sw.assemble_analysis_sacc(reloaded)
    assert type(s.covariance).__name__ == "BlockDiagonalCovariance"
    assert s.covariance.dense.shape == (len(s.mean), len(s.mean))


def test_xi_part_carries_a_dense_covariance(tmp_path):
    """A grid measured with patches puts its jackknife block in the part."""
    theta = _theta()
    cov = _spd(2 * len(theta), 41)
    s = sw.xi_to_sacc(
        {0: _nz()},
        META,
        theta,
        np.arange(6) * 1e-5,
        np.arange(6) * 2e-5,
        grid="cosebis",
        covariance=cov,
    )
    s2 = _roundtrip(s, tmp_path, "xi_cov")
    assert np.allclose(s2.covariance.dense, cov)


def test_xi_part_rejects_two_covariances():
    """Dense block and variances are alternatives, not a merge."""
    theta = _theta()
    with pytest.raises(ValueError, match="not both"):
        sw.xi_to_sacc(
            {0: _nz()},
            META,
            theta,
            np.zeros(6),
            np.zeros(6),
            grid="reporting",
            covariance=_spd(12, 42),
            variances=np.ones(12),
        )


# --------------------------------------------------------------------------- #
# Tomographic ξ± and the OneCovariance covariance
# --------------------------------------------------------------------------- #
def _tomo_xi_part(nbin=2, ntheta=4):
    """A pair-major ξ± part over every pair of ``nbin`` bins, values labelled."""
    theta = _theta(ntheta)
    pairs = [(i, j) for i in range(nbin) for j in range(i, nbin)]
    measured = [
        (
            bins,
            {
                "theta": theta,
                "xip": 1e-5 * (10 * k + np.arange(ntheta)),
                "xim": -1e-5 * (10 * k + np.arange(ntheta)),
            },
        )
        for k, bins in enumerate(pairs)
    ]
    nz = {i: _nz(seed=i) for i in range(nbin)}
    return sw.xi_pairs_to_sacc(nz, META, measured, grid="reporting"), pairs, theta


def test_xi_pairs_to_sacc_writes_every_pair_pair_major(tmp_path):
    """Each pair goes in as [ξ+; ξ−], pairs in the order given, one tracer per bin."""
    s, pairs, theta = _tomo_xi_part(nbin=3)
    s2 = _roundtrip(s, tmp_path, "xitomo")
    assert {sio.source_name(i) for i in range(3)} <= set(s2.tracers)
    assert len(s2.mean) == len(pairs) * 2 * len(theta)
    for k, bins in enumerate(pairs):
        th, p, m = sio.get_xi(s2, bins, grid="reporting")
        np.testing.assert_array_equal(th, theta)
        np.testing.assert_allclose(p, 1e-5 * (10 * k + np.arange(len(theta))))
        block = slice(k * 2 * len(theta), (k + 1) * 2 * len(theta))
        np.testing.assert_allclose(s2.mean[block], np.concatenate([p, m]))


def test_onecov_xi_covariance_reorders_type_major_to_pair_major():
    """OneCovariance's [all ξ+; all ξ−] matrix lands on the part's pair-major points."""
    s, pairs, theta = _tomo_xi_part(nbin=2, ntheta=4)
    part_order = [(t, b, n) for b in pairs for t in (0, 1) for n in range(len(theta))]
    onecov_order = sorted(part_order)  # type, then pair, then θ
    expected = _spd(len(part_order), seed=7)
    position = {label: k for k, label in enumerate(part_order)}
    take = [position[label] for label in onecov_order]
    onecov = expected[np.ix_(take, take)]

    np.testing.assert_array_equal(sw.onecov_xi_covariance(s, onecov), expected)


def test_onecov_xi_covariance_is_the_identity_for_one_bin():
    """For the single (0, 0) pair OneCovariance's order already is the part's."""
    theta = _theta()
    s = sw.xi_to_sacc({0: _nz()}, META, theta, theta * 0, theta * 0, grid="reporting")
    cov = _spd(2 * len(theta), seed=3)
    np.testing.assert_array_equal(sw.onecov_xi_covariance(s, cov), cov)


def test_onecov_xi_covariance_refuses_a_mismatched_matrix():
    """A matrix from another binning or tomography is refused, not truncated."""
    s, _, _ = _tomo_xi_part(nbin=2, ntheta=4)
    with pytest.raises(ValueError, match="binning and tomography"):
        sw.onecov_xi_covariance(s, np.eye(len(s.mean) - 2))
