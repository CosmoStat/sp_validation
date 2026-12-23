"""What a blind shifts, how its hidden point is drawn, and what the
catalogue config may declare.

Small SACCs exercise both record schemas: the posterior draw with the CLOE
theory, and the envelope record of the v2.0.0 ``unions`` blind with pyccl and
Smokescreen. The ``up`` fixture is an envelope record raising S8 above the
fiducial for the E/B response tests.
"""

import functools
import json

import numpy as np
import pytest

from sp_validation import b_modes
from sp_validation import blinding as bd
from sp_validation import sacc_io as sio


@pytest.fixture(scope="module")
def up(tmp_path_factory):
    path = tmp_path_factory.mktemp("blinds") / "up.blind.json"
    path.write_text(
        json.dumps(
            {"seed": "s", "envelope": {"S8": [0.05, 0.06]}, "fiducial": bd.fiducial()}
        )
    )
    return bd.Blind("up", path)


def _sacc():
    z = np.linspace(0.0, 3.0, 200)
    return sio.new_sacc({0: (z, np.exp(-0.5 * ((z - 0.7) / 0.2) ** 2))})


@pytest.mark.slow
def test_a_blind_shifts_xi_and_cl_ee_and_leaves_bb_eb(up):
    s = _sacc()
    theta = np.geomspace(2.0, 200.0, 6)
    sio.add_xi(s, (0, 0), theta, 0 * theta, 0 * theta, grid="reporting")
    ell = np.array([30.0, 80.0, 150.0, 280.0, 450.0])
    w_ell = np.arange(2, 501).astype(float)
    window = np.exp(-0.5 * ((w_ell[:, None] - ell) / 40.0) ** 2)
    zeros = 0 * ell
    sio.add_pseudo_cl(
        s,
        (0, 0),
        ell,
        zeros,
        zeros,
        zeros,
        window_ells=w_ell,
        window_weights=window / window.sum(axis=0),
    )

    sealed = sio.seal(s, up)
    delta = sealed.mean - s.mean
    for data_type in (sio.XI_PLUS, sio.XI_MINUS, sio.CL_EE):
        assert np.all(delta[s.indices(data_type)] > 0), data_type
    for data_type in (sio.CL_BB, sio.CL_EB):
        assert np.all(delta[s.indices(data_type)] == 0), data_type
    assert sio.stamp(sealed) == "up"


@pytest.mark.slow
def test_pure_eb_under_a_blind_shifts_e_and_not_b(up):
    """The pure-E/B operator on the integration-grid ξ± is linear, so a blind
    moves the modes by its response to the shift: E by several σ, B by under
    a tenth of σ (σ: UNIONS shape noise through the operator)."""
    edges_int = np.geomspace(0.08, 300.0, 1001)
    theta_int = np.sqrt(edges_int[:-1] * edges_int[1:])
    s = _sacc()
    sio.add_xi(s, (0, 0), theta_int, 0 * theta_int, 0 * theta_int, grid="integration")
    shifted = sio.xi_correlation(sio.seal(s, up))
    delta = np.r_[shifted.xip, shifted.xim]

    annuli = np.diff(edges_int**2)  # ∝ pair counts on a uniform field
    operator, _, _ = b_modes.pure_eb_operator(
        annuli, edges_int, np.geomspace(1.0, 250.0, 21)
    )
    # Var ξ± = σ_e⁴ / (2 N_pairs), SP_v1.4.6.3's area, n_eff and σ_e.
    n_eff, area, sigma_e = 4.96, 2894.0 * 3600, 0.378
    variance = np.tile(sigma_e**4 / (n_eff**2 * area * np.pi * annuli), 2)
    sigma = np.sqrt(np.einsum("ij,j,ij->i", operator, variance, operator))
    response = operator @ delta / sigma

    n = len(response) // 6  # blocks in _EB_KEYS order: E+, E−, B+, B−, amb
    assert np.max(np.abs(response[: 2 * n])) > 1
    assert np.max(np.abs(response[2 * n : 4 * n])) < 0.1


def _small_xi():
    s = _sacc()
    theta = np.array([10.0, 50.0])
    sio.add_xi(s, (0, 0), theta, 0 * theta, 0 * theta, grid="reporting")
    return s


def test_distinct_blinds_and_determinism(tmp_path):
    catalogues = {"paths": {"blinds": str(tmp_path / "blinds")}}
    a, b = (bd.init(name, catalogues) for name in ("a", "b"))
    s = _small_xi()
    first = bd.conceal(s, a, theory=_linear).mean
    np.testing.assert_array_equal(first, bd.conceal(s, a, theory=_linear).mean)
    assert not np.array_equal(first, bd.conceal(s, b, theory=_linear).mean)
    np.testing.assert_array_equal(s.mean, np.zeros(len(s.mean)))


def test_init_draws_into_a_named_registry(tmp_path, monkeypatch):
    """``--registry`` draws a record a catalogue entry names by path, carrying
    the repository's draw and reference."""
    monkeypatch.chdir(tmp_path)
    bd.main(["init", "mock", "--registry", "blinds"])
    catalogues = {
        "paths": {"blinds": "~/unused"},
        "mock": {"blind": "blinds/mock.blind.json"},
    }
    blind = bd.entry_blind(catalogues, "mock")
    assert blind.name == "mock"
    record, config = blind.record(), json.loads(bd.DRAW.read_text())
    assert record["schema"] == bd.SCHEMA
    assert record["draw"] == config["draw"]
    assert record["reference"] == config["reference"]


def test_smokescreen_draw_stays_in_envelope(up):
    """The v2.0.0 ``unions`` record's schema: Smokescreen draws (S8, Omega_m)
    flat in the envelope around the fiducial."""
    from smokescreen.datavector import concealing_factor

    record = {**up.record(), "envelope": {"S8": 0.075, "Omega_m": 0.1}}
    keys = ("S8", "Omega_m")
    envelope = np.array([0.075, 0.1])
    for seed in [record["seed"], *range(1000)]:
        # An identity theory observes the actual draw, without cosmology work.
        delta = concealing_factor(
            record["fiducial"],
            record["envelope"],
            seed=seed,
            theory_fn=lambda p: np.array([p[k] for k in keys]),
        )
        assert np.all(np.abs(delta) <= envelope)


def _linear(params, s):
    """A theory linear in the drawn parameters, so a shift reads the offset."""
    keys = ("S8", "omch2", "h")
    return np.array([params[k] for k in keys] * (len(s.mean) // 3 + 1))[: len(s.mean)]


def test_offsets_fill_the_ellipsoid_uniformly():
    """Offsets lie inside d^T C^-1 d <= R^2 and are uniform there: the whitened
    radius r has P(r < x) = (x/R)^k, and the shift along any one axis, in that
    axis's sigma, has rms R/sqrt(k+2) (1.34 for R = 3, k = 3)."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + np.eye(3)
    d = bd.offsets("ab12", cov, 3.0, n=40_000)
    r = np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d))
    assert r.max() <= 3.0 + 1e-12
    for x in (1.0, 1.5, 2.5):
        assert np.mean(r < x) == pytest.approx((x / 3) ** 3, abs=0.01)
    along = d / np.sqrt(np.diag(cov))
    np.testing.assert_allclose(np.sqrt(np.mean(along**2, 0)), 3 / np.sqrt(5), rtol=0.02)
    np.testing.assert_allclose(d[0], bd.offsets("ab12", cov, 3.0), rtol=1e-14)


def test_conditional_covariance_is_the_gaussian_conditional():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T + np.eye(5)
    names = ["S8", "omch2", "h", "n_s", "ombh2"]
    drawn, given = [0, 1, 2], [3, 4]
    expected = cov[np.ix_(drawn, drawn)] - cov[np.ix_(drawn, given)] @ np.linalg.solve(
        cov[np.ix_(given, given)], cov[np.ix_(given, drawn)]
    )
    np.testing.assert_allclose(
        bd.conditional_covariance(cov, names, names[:3]), expected, rtol=1e-10
    )


def test_hidden_point_is_seeded_bounded_and_moves_only_drawn_parameters():
    config = json.loads(bd.DRAW.read_text())
    record = {"schema": bd.SCHEMA, "seed": "0" * 63 + "1", **config}
    point = bd.hidden(record)
    assert point == bd.hidden(record)
    assert point != bd.hidden({**record, "seed": "0" * 63 + "2"})
    drawn = config["draw"]["parameters"]
    for name, value in point.items():
        if name in drawn:
            lo, hi = config["draw"]["bounds"][name]
            assert lo <= value <= hi
        else:
            assert value == config["reference"][name]
    d = np.array([point[n] - config["reference"][n] for n in drawn])
    cov = np.asarray(config["draw"]["covariance"])
    assert d @ np.linalg.solve(cov, d) <= config["draw"]["radius"] ** 2
    assert bd.in_emulator_box(point)
    assert not bd.in_emulator_box({**point, "S8": 0.15, "omch2": 0.25})


def _shear_sacc():
    """Two source bins holding xi_pm, pseudo-Cl E/B and COSEBIs E/B."""
    z = np.linspace(0.0, 3.0, 300)
    s = sio.new_sacc(
        {i: (z, np.exp(-0.5 * ((z - c) / 0.2) ** 2)) for i, c in enumerate((0.6, 1.0))}
    )
    theta = np.geomspace(5.0, 100.0, 5)
    ell = np.arange(0.0, 801.0)
    edges = [100, 200, 400, 800]
    w = np.array([(ell >= a) & (ell < b) for a, b in zip(edges[:-1], edges[1:])]).T
    z3 = np.zeros(3)
    for pair in ((0, 0), (0, 1), (1, 1)):
        sio.add_xi(s, pair, theta, 0 * theta, 0 * theta, grid="reporting")
        sio.add_pseudo_cl(
            s,
            pair,
            [150.0, 300.0, 600.0],
            z3,
            z3,
            z3,
            window_ells=ell,
            window_weights=w / w.sum(0),
        )
        sio.add_cosebis(s, pair, np.zeros(4), (10.0, 100.0), Bn=np.zeros(4))
    return s


@pytest.mark.slow
def test_posterior_draw_blind_shifts_e_modes_by_the_cloe_difference(tmp_path):
    """A posterior-draw record conceals by T(hidden) - T(reference) of CLOE:
    every E-mode row moves, no B-mode row does, and the shift is the same
    whatever the order of the rows."""
    blind = bd.init("post", {"paths": {"blinds": str(tmp_path)}})
    record = blind.record()
    s = _shear_sacc()
    shift = bd.conceal(s, blind).mean - s.mean
    theory = functools.partial(bd.cloe, **record["theory"])
    expected = theory(bd.hidden(record), s) - theory(record["reference"], s)
    np.testing.assert_allclose(shift, expected, rtol=1e-12, atol=0)
    for kind in (sio.XI_PLUS, sio.XI_MINUS, sio.CL_EE, sio.COSEBI_EE):
        assert np.all(shift[s.indices(kind)] != 0), kind
    for kind in (sio.CL_BB, sio.CL_EB, sio.COSEBI_BB):
        assert np.all(shift[s.indices(kind)] == 0), kind
    reversed_ = s.copy()
    reversed_.reorder(np.arange(len(s.mean))[::-1])
    np.testing.assert_allclose(
        bd.conceal(reversed_, blind).mean, shift[::-1], rtol=1e-12, atol=1e-30
    )


def _lens_sacc(space):
    """One lens and two source bins, every probe, in one space; zero signal."""
    from sp_validation.cloe.data import STATISTICS  # noqa: F401  (needs the extra)

    z = np.linspace(0.0, 3.0, 300)

    def nz(c, w):
        return z, np.exp(-0.5 * ((z - c) / w) ** 2)

    s = sio.new_sacc({0: nz(0.6, 0.2), 1: nz(1.0, 0.2)})
    s.add_tracer("NZ", "lens_0", *nz(0.4, 0.05))
    pairs = {
        "shear": [("source_0", "source_1"), ("source_1", "source_1")],
        "lensing": [("lens_0", "source_1")],
        "clustering": [("lens_0", "lens_0")],
    }
    if space == "real":
        kinds = {
            "shear": (sio.XI_PLUS, sio.XI_MINUS),
            "lensing": (sio.GAMMA_T,),
            "clustering": (sio.W_THETA,),
        }
        for probe, types in kinds.items():
            for t in types:
                for pair in pairs[probe]:
                    for x in (10.0, 30.0, 90.0):
                        s.add_data_point(t, pair, 0.0, theta=x, grid="reporting")
        return s
    import sacc

    ell = np.arange(0.0, 801.0)
    w = np.array([(ell >= a) & (ell < 2 * a) for a in (100, 200, 400)]).T
    window = sacc.BandpowerWindow(ell, w / w.sum(0))
    kinds = {"shear": sio.CL_EE, "lensing": sio.CL_GE, "clustering": sio.CL_GG}
    for probe, t in kinds.items():
        for pair in pairs[probe]:
            for k, x in enumerate((150.0, 300.0, 600.0)):
                s.add_data_point(t, pair, 0.0, ell=x, window=window, window_ind=k)
    return s


CLUSTERING = {"real": sio.W_THETA, "harmonic": sio.CL_GG}


@pytest.mark.slow
@pytest.mark.parametrize("space", ["real", "harmonic"])
def test_3x2pt_blind_holds_clustering_and_hides_a_consistent_universe(space, tmp_path):
    """The blind leaves clustering alone and moves the rest to the hidden point with
    ``b sigma8`` held, where linear clustering is nearly the reference's own."""
    blind = bd.init("b", {"paths": {"blinds": str(tmp_path)}})
    record = blind.record()
    s = _lens_sacc(space)
    theory = functools.partial(bd.cloe, **record["theory"])
    reference = theory(record["reference"], s)
    moved = bd.hold_clustering(bd.hidden(record), record["reference"])
    target = theory(moved, s)
    shift = bd.conceal(s, blind).mean
    gg = np.isin(np.arange(len(shift)), s.indices(CLUSTERING[space]))
    assert np.all(shift[gg] == 0) and np.all(shift[~gg] != 0)
    np.testing.assert_allclose(shift[~gg], (target - reference)[~gg], rtol=1e-12)
    # the smallest scale of the three is nonlinear, where sigma8 enters by itself
    large = slice(1, None) if space == "real" else slice(None, -1)
    np.testing.assert_allclose(target[gg][large], reference[gg][large], rtol=0.05)


def _hidden(record):
    """The hidden point, drawn beside the module under test."""
    from smokescreen.datavector import draw_param_shifts

    shifts = draw_param_shifts(record["envelope"], record["seed"])
    return {k: v + shifts.get(k, 0.0) for k, v in record["fiducial"].items()}


@pytest.mark.slow
@pytest.mark.parametrize("space", ["real", "harmonic"])
def test_envelope_blind_is_the_shear_blind_with_lensing_beside_it(space, up):
    """The shear rows of a 3x2pt vector are shifted to the bit as they are alone,
    whatever rows stand between them; lensing moves to the same hidden point with
    ``b sigma8`` held; clustering stays as measured."""
    blind = up
    s = _lens_sacc(space)
    # interleave the probes, so a wrong order of the rows shows
    s.data = s.data[::2] + s.data[1::2]
    shift = bd.conceal(s, blind).mean
    kind = np.array([dp.data_type for dp in s.data])
    clustering = np.isin(kind, (sio.W_THETA, sio.CL_GG))
    lensing = np.isin(kind, (sio.GAMMA_T, sio.CL_GE))
    cosmic = ~clustering & ~lensing
    assert np.all(shift[clustering] == 0) and np.all(shift[~clustering] != 0)

    alone = s.copy()
    alone.data = [dp for dp, keep in zip(s.data, cosmic) if keep]
    np.testing.assert_array_equal(shift[cosmic], bd.conceal(alone, blind).mean)

    record = blind.record()
    fid, hidden = record["fiducial"], _hidden(record)
    here = [bd.lenses(p, s, fiducial=fid) for p in (fid, hidden)]
    np.testing.assert_allclose(shift[lensing], (here[1] - here[0])[lensing], rtol=1e-6)
    # a hidden point in S8 alone, at held b sigma8, moves linear clustering little
    s8 = bd.lenses({**fid, "S8": fid["S8"] + 0.05}, s, fiducial=fid)
    np.testing.assert_allclose(s8[clustering], here[0][clustering], rtol=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("space", ["real", "harmonic"])
def test_reconceal_is_a_birth_with_the_new_redshifts(space, tmp_path):
    blind = bd.init("b", {"paths": {"blinds": str(tmp_path)}})
    s = _lens_sacc(space)
    for dp in s.data:
        dp.value = 1e-6
    z = s.tracers["source_1"].z
    new = {"source_1": (z, np.exp(-0.5 * ((z - 1.1) / 0.25) ** 2))}
    moved = bd.reconceal(sio.seal(s, blind), blind, new)
    for name, (zz, nz) in new.items():
        s.tracers[name].z, s.tracers[name].nz = zz, nz
    np.testing.assert_allclose(moved.mean, sio.seal(s, blind).mean, rtol=1e-10)
    assert sio.stamp(moved) == "b"
    with pytest.raises(ValueError):
        bd.reconceal(s, blind, new)


def test_multitracer_shift_matches_single_pair_theories(up, monkeypatch):
    import pyccl as ccl
    from smokescreen.datavector import draw_param_shifts

    record = up.record()
    shifts = draw_param_shifts(record["envelope"], record["seed"])
    fid = record["fiducial"]
    hidden = {k: value + shifts.get(k, 0.0) for k, value in fid.items()}
    z = np.linspace(0.0, 3.0, 100)
    s = sio.new_sacc(
        {
            i: (z, np.exp(-0.5 * ((z - centre) / 0.2) ** 2))
            for i, centre in enumerate((0.5, 1.1))
        }
    )
    pairs = ((0, 0), (0, 1), (1, 1))
    for pair in pairs:
        theta = np.array([10.0, 50.0])
        sio.add_xi(s, pair, theta, 0 * theta, 0 * theta, grid="reporting")
        ell = np.array([50.0, 100.0, 200.0])
        sio.add_pseudo_cl(
            s,
            pair,
            ell,
            0 * ell,
            0 * ell,
            0 * ell,
            window_ells=ell,
            window_weights=np.eye(3),
        )
    # Observe CCL's actual inputs independently of blinding's pair selection.
    make_tracer, angular_cl = ccl.WeakLensingTracer, ccl.angular_cl
    nz_by_tracer, seen = {}, []

    def tracer(*args, **kwargs):
        result = make_tracer(*args, **kwargs)
        nz_by_tracer[id(result)] = np.asarray(kwargs["dndz"][1]).copy()
        return result

    def spectrum(cosmo, a, b, ell, **kwargs):
        seen.append((nz_by_tracer[id(a)], nz_by_tracer[id(b)]))
        return angular_cl(cosmo, a, b, ell, **kwargs)

    monkeypatch.setattr(ccl, "WeakLensingTracer", tracer)
    monkeypatch.setattr(ccl, "angular_cl", spectrum)
    shifted = bd.conceal(s, up)
    for a, b in pairs:
        nz_a, nz_b = s.tracers[f"source_{a}"].nz, s.tracers[f"source_{b}"].nz
        # Each pair reaches angular_cl at fiducial and hidden points, for ξ and Cℓ.
        assert (
            sum(np.array_equal(x, nz_a) and np.array_equal(y, nz_b) for x, y in seen)
            == 4
        )
    for a, b in pairs:
        rows = s.indices(tracers=(f"source_{a}", f"source_{b}"))
        single = s.copy()
        single.keep_indices(rows)
        expected = bd.shear(hidden, single) - bd.shear(fid, single)
        np.testing.assert_allclose(
            shifted.mean[rows] - s.mean[rows], expected, rtol=1e-12, atol=0
        )
        for kind in (sio.XI_PLUS, sio.XI_MINUS, sio.CL_EE):
            assert np.any(expected[single.indices(kind)] != 0)


def test_saved_blind_is_secret_free(tmp_path, capfd):
    s = _small_xi()
    path = tmp_path / "sealed.sacc"
    blind = bd.init("secret-free", {"paths": {"blinds": str(tmp_path / "blinds")}})
    written = sio.save(s, path, blind=blind, theory=_linear)
    record = blind.record()
    hidden = bd.hidden(record)
    captured = capfd.readouterr()
    secrets = [record["seed"]]
    for key in record["draw"]["parameters"]:
        value = hidden[key]
        secrets.extend((repr(value), f"{value:.4f}", f"{value:.3f}"))
    for secret in secrets:
        assert secret.encode() not in path.read_bytes()
        assert secret not in captured.out + captured.err
    stamps = {"blind": blind.name, "blind_record": blind.digest()}
    assert written.metadata == {**s.metadata, **stamps}
    loaded = sio.load(path)
    assert loaded.metadata == written.metadata
    np.testing.assert_array_equal(loaded.mean, written.mean)


def test_a_failing_theory_names_only_the_exception_type(tmp_path):
    blind = bd.init("fails", {"paths": {"blinds": str(tmp_path)}})

    def theory(params, s):
        raise ValueError(f"leaky {params['S8']!r}")

    with pytest.raises(bd.BlindingError) as err:
        bd.conceal(_small_xi(), blind, theory=theory)
    assert str(err.value) == "the theory failed under blind fails (ValueError)"
    assert err.value.__cause__ is None and err.value.__context__ is None


def test_seal_refuses_a_sacc_already_stamped():
    sealed = sio.seal(_sacc(), bd.NONE)
    with pytest.raises(ValueError, match="already carries a blind stamp"):
        sio.seal(sealed, bd.NONE)


def test_a_part_without_a_stamp_is_refused(tmp_path):
    s = _small_xi()
    s.save_fits(str(tmp_path / "bare.sacc"))
    with pytest.raises(ValueError, match="no blind stamp"):
        sio.load(tmp_path / "bare.sacc", blind="none")


def test_another_record_of_the_same_name_is_refused(tmp_path):
    """The stamp carries the record's hash, through derivations too, and a record
    path stands for its name."""
    one, two = (
        bd.init("b", {"paths": {"blinds": str(tmp_path / d)}}) for d in ("one", "two")
    )
    part = sio.save(_small_xi(), tmp_path / "p.sacc", blind=one, theory=_linear)
    derived = sio.save(_small_xi(), tmp_path / "d.sacc", derived_from=[part])
    sio.save_npz({"x": np.ones(2)}, tmp_path / "d.npz", derived_from=[part])
    for blind in (one, "b", str(one.path)):
        sio.expect(part, blind)
        sio.expect(derived, blind)
        assert list(sio.load_npz(tmp_path / "d.npz", blind=blind)) == ["x"]
    for blind in (two, str(two.path)):
        with pytest.raises(ValueError, match="another record"):
            sio.expect(derived, blind)
        with pytest.raises(ValueError, match="another record"):
            sio.load_npz(tmp_path / "d.npz", blind=blind)


def test_entries_reading_one_file_declare_one_blind(tmp_path):
    catalogues = {
        "paths": {"blinds": "/blinds"},
        "Y3": {"blind": "y3", "subdir": "/d", "shear": {"path": "y3.fits"}},
        "TWIN": {"blind": "none", "subdir": "/d", "shear": {"path": "twin.fits"}},
    }
    assert bd.blind_of(catalogues, "TWIN") == "none"
    catalogues["TWIN"]["shear"]["path"] = "/d/sub/../y3.fits"
    with pytest.raises(ValueError, match="different blinds"):
        bd.blind_of(catalogues, "TWIN")

    physical = tmp_path / "y3.fits"
    physical.touch()
    alias = tmp_path / "alias.fits"
    alias.symlink_to(physical)
    catalogues["Y3"]["shear"]["path"] = str(physical)
    catalogues["TWIN"]["shear"]["path"] = str(alias)
    with pytest.raises(ValueError, match="different blinds"):
        bd.blind_of(catalogues, "TWIN")
    catalogues["TWIN"]["blind"] = "y3"
    assert bd.blind_of(catalogues, "TWIN") == "y3"


def test_entry_reads_a_shipped_blind_record(tmp_path):
    record = tmp_path / "release" / "blind" / "y3.blind.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    catalogues = {
        "paths": {"blinds": str(tmp_path / "registry")},
        "Y3": {"blind": str(record), "subdir": "/d", "shear": {"path": "y3.fits"}},
        "TWIN": {"blind": "y3", "subdir": "/d", "shear": {"path": "y3.fits"}},
    }
    assert bd.blind_of(catalogues, "Y3") == "y3"
    assert bd.entry_blind(catalogues, "Y3") == bd.Blind("y3", record)
    with pytest.raises(bd.BlindingError, match="cannot read blind y3"):
        bd.entry_blind(catalogues, "TWIN")


# Pre-refactor reference outputs of blinding.shear on a deterministic 2-bin SACC
# (Planck 2018 fiducial with logT_AGN=7.5, A_IA=0, and an S8+0.04 / Om-0.03 offset).
_PINNED_FIDUCIAL = {
    "S8": 0.8231408713507062,
    "Omega_m": 0.30966,
    "Omega_b": 0.04897,
    "h": 0.6766,
    "n_s": 0.9665,
    "m_nu": 0.06,
    "w0": -1.0,
    "wa": 0.0,
    "logT_AGN": 7.5,
    "A_IA": 0.0,
}

_PINNED_V_FID = np.array(
    [
        3.476151308958442e-05,
        9.280132584827477e-06,
        2.333393552289363e-06,
        3.81535184197836e-07,
        6.997850520303184e-06,
        4.918923133668296e-06,
        1.5136285967827577e-06,
        5.517380890773055e-07,
        5.624693646825173e-09,
        7.679441334924018e-10,
        2.0077756349274224e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        5.744436328785318e-05,
        1.5065069783724229e-05,
        3.7380325943962906e-06,
        5.191669145401708e-07,
        1.288221771364527e-05,
        8.330373444346008e-06,
        2.464478997228124e-06,
        9.248358360115054e-07,
        8.778684032940417e-09,
        1.2737153510656098e-09,
        3.2265888133338813e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.00013023093135721144,
        3.490359246458501e-05,
        7.951401971190695e-06,
        7.819583336250324e-07,
        3.586835638871266e-05,
        1.921318849478198e-05,
        5.772450094350671e-06,
        2.1686356829948808e-06,
        1.804392366332208e-08,
        3.0699156508269076e-09,
        7.129397465023968e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)

_PINNED_V_OFF = np.array(
    [
        3.8105263444620104e-05,
        1.0192364776408181e-05,
        2.5600730057821194e-06,
        4.6344925662675905e-07,
        7.333017394344241e-06,
        5.34019040198159e-06,
        1.670305012468046e-06,
        5.895044018253849e-07,
        6.292030334661014e-09,
        8.347150364466884e-10,
        2.2407416699068513e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        6.363348530175183e-05,
        1.6555563484227465e-05,
        4.1693611408907215e-06,
        6.502452083669944e-07,
        1.3589033750566654e-05,
        9.186200262150472e-06,
        2.714213208379994e-06,
        9.992209770362143e-07,
        9.952126327880841e-09,
        1.3823130163689724e-09,
        3.625578862816935e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.00014719098258468325,
        3.862987226641701e-05,
        9.204333704433974e-06,
        1.0429302367481116e-06,
        3.859136995548484e-05,
        2.179546775000808e-05,
        6.354094690275733e-06,
        2.41387341685327e-06,
        2.105847519730696e-08,
        3.350786230331329e-09,
        8.06230303192472e-10,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)


def _pinned_two_bin_sacc():
    z = np.linspace(0.0, 3.0, 151)
    nz0 = np.exp(-0.5 * ((z - 0.5) / 0.15) ** 2)
    nz1 = np.exp(-0.5 * ((z - 1.0) / 0.20) ** 2)
    s = sio.new_sacc({0: (z, nz0), 1: (z, nz1)})
    theta = np.array([2.0, 10.0, 50.0, 200.0])
    ell = np.array([50.0, 200.0, 600.0])
    w_ell = np.arange(2, 801, dtype=float)
    window = np.exp(-0.5 * ((w_ell[:, None] - ell) / 30.0) ** 2)
    window /= window.sum(axis=0)
    for pair in ((0, 0), (0, 1), (1, 1)):
        sio.add_xi(s, pair, theta, 0 * theta, 0 * theta, grid="reporting")
        sio.add_pseudo_cl(
            s,
            pair,
            ell,
            0 * ell,
            0 * ell,
            0 * ell,
            window_ells=w_ell,
            window_weights=window,
        )
    return s


def test_blinding_shear_pinned_values():
    """Frozen blind reference and blind shift stay numerically invariant."""
    fid = bd.fiducial()
    assert fid == _PINNED_FIDUCIAL

    offset = {**fid, "S8": fid["S8"] + 0.04, "Omega_m": fid["Omega_m"] - 0.03}
    s = _pinned_two_bin_sacc()
    v_fid = bd.shear(fid, s)
    v_off = bd.shear(offset, s)

    np.testing.assert_allclose(v_fid, _PINNED_V_FID, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(v_off, _PINNED_V_OFF, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(
        v_off - v_fid, _PINNED_V_OFF - _PINNED_V_FID, rtol=1e-13, atol=0.0
    )
