"""Characterization tests for the narcissus lightcone mock generation core.

Covers:
1. Cosmology reference (CAMB): pins ``build_camb_params`` outputs against the
   committed reference (``data/glass_mock_camb_reference.npz``) so no config
   value can silently drift.
2. Narcissus shell construction, total-matter ``delta_tot`` vs CDM-only
   ``delta_cdm`` CAMB shell spectra, and deterministic map-level synthesis.
3. Regression checks for ``scripts/glass_mock/make_glass_sim.py`` and NLA IA.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sp_validation.mocks.lightcone import (
    MockConfig,
    build_camb_params,
    camb_sigma8,
    ia_convergence,
)

camb = pytest.importorskip("camb")

REFERENCE = Path(__file__).parent / "data" / "glass_mock_camb_reference.npz"

REF_CONFIG = MockConfig(nside=16)

RTOL = 5e-4
ATOL = 0.0


def _camb_pk(pars, config):
    """Small fixed-grid matter P(k) at z=0 — a cosmology-sensitive fingerprint."""
    pars.set_matter_power(redshifts=[0.0], kmax=config.kmax, nonlinear=True)
    kh, _z, pk = camb.get_results(pars).get_matter_power_spectrum(
        minkh=1e-3, maxkh=1.0, npoints=8
    )
    return kh, pk[0]


def test_reference_exists():
    """Guard the guard: a missing reference must fail loudly, not skip."""
    assert REFERENCE.exists(), f"committed reference missing: {REFERENCE}"


def test_config_defaults_are_planck18_fiducial():
    """The config surface holds the exact fiducial values."""
    cfg = MockConfig()
    assert cfg.h == 0.6766
    assert cfg.Om == 0.30966
    assert cfg.Ob == 0.04897
    assert cfg.ns == 0.9665
    assert cfg.sigma8 == 0.8102
    assert cfg.mnu == 0.06
    assert cfg.log_T_AGN == 7.8
    assert cfg.dx == 200.0
    assert cfg.zmax == 3.0
    assert cfg.lmax == cfg.nside
    assert cfg.target == "delta_tot"
    assert cfg.grid == "gl"
    assert cfg.gl_oversample == 1.5
    assert cfg.device == "auto"
    assert np.isclose(cfg.Oc, cfg.Om - cfg.Ob)


def test_camb_params_match_committed_reference():
    """The CAMB cosmology reproduces the committed reference to RTOL."""
    ref = np.load(REFERENCE)
    pars = build_camb_params(REF_CONFIG)
    kh, pk = _camb_pk(pars, REF_CONFIG)

    assert np.allclose(pars.InitPower.As, ref["As_scaled"], rtol=RTOL, atol=ATOL)
    assert np.allclose(camb_sigma8(pars), ref["sigma8"], rtol=RTOL, atol=ATOL)
    assert np.allclose(pars.H0, ref["H0"], rtol=RTOL, atol=ATOL)
    assert np.allclose(pars.omch2, ref["omch2"], rtol=RTOL, atol=ATOL)
    assert np.allclose(pars.ombh2, ref["ombh2"], rtol=RTOL, atol=ATOL)
    assert np.allclose(pars.InitPower.ns, ref["ns"], rtol=RTOL, atol=ATOL)
    assert np.allclose(kh, ref["kh"], rtol=RTOL, atol=ATOL)
    assert np.allclose(pk, ref["pk"], rtol=RTOL, atol=ATOL)


def test_sigma8_rescaling_hits_target():
    """``As`` is rescaled so realized ``sigma8(z=0)`` equals the target."""
    pars = build_camb_params(REF_CONFIG)
    assert np.isclose(camb_sigma8(pars), REF_CONFIG.sigma8, rtol=1e-8)


def test_config_change_breaks_reference():
    """A changed config value must NOT reproduce the reference."""
    ref = np.load(REFERENCE)
    shifted = MockConfig(nside=16, sigma8=0.85)
    pars = build_camb_params(shifted)
    assert not np.allclose(pars.InitPower.As, ref["As_scaled"], rtol=RTOL, atol=0.0)


# --- narcissus map-level self-consistency & delta_tot check ----------------


def test_matter_maps_are_seed_deterministic_and_delta_tot_removes_cdm_excess():
    """Same config + seed -> bit-identical narcissus maps; delta_tot < delta_cdm."""
    from sp_validation.mocks.lightcone import (
        build_shells,
        generate_matter_maps,
        matter_shell_cls,
    )

    cfg = MockConfig(nside=16, dx=400.0, zmax=1.0, seed=7, limber=True)
    pars = build_camb_params(cfg)
    shells = build_shells(cfg, pars)
    cls_tot = matter_shell_cls(cfg, pars, shells, target="delta_tot")
    cls_cdm = matter_shell_cls(cfg, pars, shells, target="delta_cdm")

    assert cls_tot.shape == (len(shells), len(shells), cfg.lmax + 1)
    # Massive neutrinos (mnu=0.06) + baryon lag keep delta_tot strictly below delta_cdm
    assert np.all(cls_tot[1, 1, 5:] < cls_cdm[1, 1, 5:])

    def run():
        return [
            tuple(m.copy() for m in maps)
            for maps in generate_matter_maps(cfg, pars, shells, cls_tot, workers=1)
        ]

    first = run()
    second = run()

    assert len(first) == len(second) == len(shells)
    for (d1, k1, g1a, g2a), (d2, k2, g1b, g2b) in zip(first, second, strict=True):
        assert np.isrealobj(g1a) and np.isrealobj(g2a)
        assert g1a.shape == k1.shape and g2a.shape == k1.shape
        assert np.array_equal(d1, d2)
        assert np.array_equal(k1, k2)
        assert np.array_equal(g1a, g1b)
        assert np.array_equal(g2a, g2b)


# --- regression tests for make_glass_sim.py and NLA IA ---------------------

MAKE_GLASS_SIM = (
    Path(__file__).parents[3] / "scripts" / "glass_mock" / "make_glass_sim.py"
)


def _load_make_glass_sim():
    """Import ``scripts/glass_mock/make_glass_sim.py`` directly (zero GLASS dep)."""
    spec = importlib.util.spec_from_file_location(
        "_test_make_glass_sim", MAKE_GLASS_SIM
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ia_convergence_nla_amplitude():
    """NLA prefactor uses ``G = const.G.cgs`` so C1*rho_crit ~ 0.0139."""
    import astropy.constants as const
    import astropy.units as u

    cfg = MockConfig(ia_bias=1.0)
    kappa_ia = ia_convergence(np.array([1.0]), (0.0, 0.1, 0.0), cfg)

    c1_cgs = (5e-14 * (u.Mpc**3) / u.solMass / cfg.h**2).cgs
    H0 = (100 * cfg.h * u.km / u.s / u.Mpc).to(u.s**-1)
    rho_crit = 3 * H0**2 / (8 * np.pi * const.G.cgs)
    expected = (
        -cfg.ia_bias * (c1_cgs * rho_crit).to_value(u.dimensionless_unscaled) * cfg.Om
    )

    assert np.isclose(kappa_ia[0], expected, rtol=1e-6)
    assert np.isclose(kappa_ia[0], -4.2971e-3, rtol=1e-3)


def test_make_glass_sim_seed_includes_mock_number(monkeypatch, tmp_path):
    """Distinct ``-N`` mock numbers with the same ``-s`` draw distinct RNG streams."""
    import yaml

    nz_file = tmp_path / "nz.txt"
    np.savetxt(nz_file, np.column_stack([np.linspace(0.0, 1.0, 5), np.ones(5)]))
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "nside": 16,
                "nbins": 1,
                "nz_path": str(nz_file),
                "mask_path": str(tmp_path / "mask.fits"),
                "output_path": str(tmp_path / "out"),
                "output_prefix": "mock",
            }
        )
    )

    module = _load_make_glass_sim()
    fake_pars = SimpleNamespace(
        H0=67.66,
        omch2=0.12,
        ombh2=0.022,
        omegam=0.31,
        InitPower=SimpleNamespace(ns=0.9665, As=2.1e-9),
    )
    monkeypatch.setattr(module, "build_camb_params", lambda cfg: fake_pars)
    monkeypatch.setattr(module, "camb_sigma8", lambda pars: 0.8102)

    def make_sky(number, seed=42):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_glass_sim.py",
                "-c",
                str(cfg_file),
                "-s",
                str(seed),
                "-N",
                str(number),
            ],
        )
        return module.Sky()

    sky1 = make_sky(1)
    sky2 = make_sky(2)
    sky1_repeat = make_sky(1)

    assert sky1.sky_seed == sky1_repeat.sky_seed
    assert sky1.sky_seed != sky2.sky_seed
    assert np.array_equal(sky1.rng.random(8), sky1_repeat.rng.random(8))
    assert not np.array_equal(sky1.rng.random(8), sky2.rng.random(8))

    # Distinct sky_seed produces distinct convergence maps for the same -s.
    from dataclasses import replace

    from sp_validation.mocks.lightcone import (
        build_shells,
        generate_convergence,
        matter_shell_cls,
        solve_gaussian_spectra,
    )

    base = MockConfig(nside=8, dx=400.0, zmax=0.6, seed=42, limber=True)
    pars = build_camb_params(base)
    shells = build_shells(base, pars)
    cls = matter_shell_cls(base, pars, shells)
    gls = solve_gaussian_spectra(cls, ncorr=3, workers=1)
    k1 = list(
        generate_convergence(replace(base, seed=sky1.sky_seed), pars, shells, gls)
    )[-1][1]
    k2 = list(
        generate_convergence(replace(base, seed=sky2.sky_seed), pars, shells, gls)
    )[-1][1]
    assert not np.allclose(k1, k2)


def test_make_glass_sim_camb_cls_ell_starts_at_zero(monkeypatch):
    """CAMB source C_ell dict labels 0-indexed spectra with ell = 0..lmax."""
    module = _load_make_glass_sim()

    lmax = 8
    raw_cl = np.arange(lmax + 1, dtype=float) * 1e-7
    fake_results = SimpleNamespace(
        get_source_cls_dict=lambda lmax, raw_cl=True: {
            "W1xW1": np.arange(lmax + 1, dtype=float) * 1e-7
        }
    )
    monkeypatch.setattr(module.camb, "get_results", lambda pars: fake_results)
    monkeypatch.setattr(
        module.camb.sources,
        "SplinedSourceWindow",
        lambda **kwargs: kwargs,
    )

    sky = module.Sky.__new__(module.Sky)
    sky.config = MockConfig(nside=lmax, nbins=1)
    sky.z = np.linspace(0.0, 1.0, 5)
    sky.bin_nz = [np.ones(5)]
    sky.pars = SimpleNamespace()

    dic = sky.get_camb_cls(sav=False)
    assert np.array_equal(dic["ell"], np.arange(lmax + 1))
    assert np.array_equal(dic["0-0"], raw_cl)


def test_make_glass_sim_noise_shear_sign_matches_e2(monkeypatch, tmp_path):
    """Noise-only ``n2`` uses ``-Im(noise_she)``, matching ``e2 = -Im(gal_she)``."""
    fitsio = pytest.importorskip("fitsio")
    hp = pytest.importorskip("healpy")

    shears = np.array([0.10 + 0.25j, -0.05 - 0.15j, 0.03 + 0.08j])
    lons = np.array([10.0, 20.0, 355.0])
    lats = np.array([30.0, 35.0, 40.0])
    zs = np.array([0.2, 0.25, 0.3])

    module = _load_make_glass_sim()
    nside = 16
    npix = hp.nside2npix(nside)
    zeros_map = np.zeros(npix, dtype=np.float64)

    monkeypatch.setattr(
        module,
        "build_shells",
        lambda cfg, pars: [
            SimpleNamespace(
                za=np.array([0.0, 0.25, 0.5]),
                wa=np.array([0.0, 1.0, 0.0]),
                zeff=0.25,
            )
        ],
    )
    monkeypatch.setattr(module, "solve_gaussian_spectra", lambda cls, **kw: cls)
    monkeypatch.setattr(
        module,
        "ensure_positive_definite",
        lambda gls, **kw: (gls, np.ones(gls.shape[-1])),
    )
    monkeypatch.setattr(
        module, "generate_convergence", lambda *a, **kw: [(zeros_map, zeros_map)]
    )
    monkeypatch.setattr(
        module, "_draw_intrinsic_ellipticity", lambda n, s, rng: shears.copy()
    )
    monkeypatch.setattr(
        "narcissus.galaxies.clustering.sample_galaxies",
        lambda *a, **kw: SimpleNamespace(ra=lons.copy(), dec=lats.copy(), z=zs.copy()),
    )

    mask_path = tmp_path / "mask.fits"
    hp.write_map(str(mask_path), np.ones(npix), overwrite=True)
    nz_path = tmp_path / "nz.txt"
    z_grid = np.linspace(0.0, 1.0, 5)
    np.savetxt(nz_path, np.column_stack([z_grid, np.ones_like(z_grid)]))

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    sky = module.Sky.__new__(module.Sky)
    sky.config = MockConfig(
        nside=nside,
        nbins=1,
        zmax=1.0,
        ia_bias=None,
        mask_path=str(mask_path),
        nz_path=str(nz_path),
        output_path=str(out_dir),
        output_prefix="toy",
    )
    key = module._cls_cache_key(sky.config, False)
    np.save(
        out_dir / f"cls_{nside}_limber_False_{key}.npy",
        np.zeros((1, 1, nside + 1)),
    )
    sky.path = str(out_dir)
    sky.root = str(out_dir)
    sky.prefix = "toy"
    sky.path_mask = str(mask_path)
    sky.path_nz = str(nz_path)
    sky.n_sim = "00001"
    sky.limber = False
    sky.camb = False
    sky.validation = False
    sky.pars = SimpleNamespace()
    sky.rng = np.random.default_rng([42, 1])
    sky.z = None
    sky.bin_nz = []
    sky.ngal_per_bin = []
    sky.camb_cls = None

    sky.galaxies_simulation()

    cat = fitsio.FITS(str(out_dir / f"toy_glass_sim_00001_{nside}.fits"))[
        "SOURCE_CATALOGUE"
    ].read()
    assert np.allclose(cat["e1"], shears.real)
    assert np.allclose(cat["e2"], -shears.imag)
    assert np.allclose(cat["n1"], shears.real)
    assert np.allclose(cat["n2"], -shears.imag)
    assert np.allclose(cat["n2"], cat["e2"])


def test_config_takes_As_and_redshift_nodes():
    """With ``As`` set the amplitude is used as given and ``znodes`` define the shells."""
    from sp_validation.mocks.lightcone import build_shells

    config = MockConfig(As=2.0e-9, znodes=(0.0, 0.1, 0.2, 0.3))
    pars = build_camb_params(config)
    assert pars.InitPower.As == 2.0e-9
    shells = build_shells(config)
    assert len(shells) == 2
    assert [float(s.za[-1]) for s in shells] == pytest.approx([0.2, 0.3])


def test_shell_weights_nnls_preserves_narrow_nz_integral_squared():
    """NNLS partitioning onto overlapping triangular shells preserves int n(z)^2 dz."""
    from sp_validation.mocks.lightcone import build_shells, shell_weights

    znodes = tuple(np.arange(0.0, 1.01, 0.02))
    shells = build_shells(MockConfig(znodes=znodes))
    z = np.linspace(0.0, 1.0, 2001)
    nz = np.exp(-0.5 * ((z - 0.35) / 0.04) ** 2)
    nz /= np.trapezoid(nz, z)

    w_nnls = shell_weights(z, nz, shells, method="nnls")
    w_nnls /= w_nnls.sum()
    w_rest = shell_weights(z, nz, shells, method="restrict")
    w_rest /= w_rest.sum()

    basis = np.stack(
        [
            np.interp(z, np.asarray(s.za), np.asarray(s.wa), left=0.0, right=0.0)
            for s in shells
        ]
    )
    basis /= np.trapezoid(basis, z, axis=-1)[:, None]
    n_nnls = w_nnls @ basis
    n_rest = w_rest @ basis

    ref = float(np.trapezoid(nz**2, z))
    assert abs(float(np.trapezoid(n_nnls**2, z)) / ref - 1.0) < 5e-3
    assert float(np.trapezoid(n_rest**2, z)) / ref < 0.99


def test_stream_projected_alms_handles_rank_deficient_clipped_psd():
    """Eigenvalue-clipped rank-deficient PSD spectra stream cleanly with ncorr=None."""
    from sp_validation.mocks.lightcone import (
        clip_gaussian_spectra,
        stream_matter_shells,
        stream_projected_alms,
    )

    lmax = 16
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = 1e-4 / (1.0 + ell) ** 2
    auto[0] = 0.0
    # Construct an indefinite 3x3 spectrum matrix whose clipped version is rank-deficient.
    gls = np.zeros((3, 3, lmax + 1), dtype=np.float64)
    for i in range(3):
        gls[i, i] = auto
    gls[0, 1] = gls[1, 0] = 0.95 * auto
    gls[1, 2] = gls[2, 1] = 0.95 * auto
    gls[0, 2] = gls[2, 0] = -0.5 * auto

    clipped = clip_gaussian_spectra(gls, rtol=1e-12)
    weights = np.array([[0.5, 0.3, 0.2], [0.0, 0.4, 0.6]])
    alms = stream_projected_alms(
        clipped,
        weights,
        seed=11,
        lmax=lmax,
        ncorr=None,
        grid="gl",
        gl_oversample=1.5,
        dtype=np.float64,
        nthreads=1,
        device="cpu",
    )
    assert alms.shape == (2, (lmax + 1) * (lmax + 2) // 2)
    assert np.all(np.isfinite(alms))

    # stream_matter_shells applies the same Cholesky safety net for ncorr=None.
    shells_out = list(
        stream_matter_shells(
            clipped,
            seed=11,
            lmax=lmax,
            nside=8,
            ncorr=None,
            grid="healpix",
            nthreads=1,
            device="cpu",
        )
    )
    assert len(shells_out) == 3
    assert all(np.all(np.isfinite(s)) for s in shells_out)


def test_generate_convergence_constant_memory_matches_dense_born():
    """O(1)-memory separable Born recurrence matches dense W @ delta to 1e-12."""
    from sp_validation.mocks.lightcone import (
        born_matrix,
        build_shells,
        generate_convergence,
        matter_shell_cls,
        solve_gaussian_spectra,
    )

    cfg = MockConfig(nside=8, dx=350.0, zmax=1.0, seed=19, limber=True)
    pars = build_camb_params(cfg)
    shells = build_shells(cfg, pars)
    cls = matter_shell_cls(cfg, pars, shells)
    gls = solve_gaussian_spectra(cls, ncorr=3, workers=1)

    for quadrature in (True, False):
        w_born = born_matrix(pars, shells, quadrature=quadrature)
        pairs = list(
            generate_convergence(
                cfg, pars, shells, gls, ncorr=3, quadrature=quadrature, nthreads=1
            )
        )
        deltas = np.stack([d for d, _ in pairs], axis=0)
        kappas = np.stack([k for _, k in pairs], axis=0)
        expected = w_born @ deltas
        np.testing.assert_allclose(kappas, expected, rtol=1e-12, atol=1e-13)


def test_born_matrix_chi_edges_removes_dz_step_kink():
    """Explicit top-hat chi_edges eliminate the midpoint weight kink across a dz step."""
    from sp_validation.mocks.lightcone import born_matrix, build_tophat_shells

    # Step from dz=0.02 below z=1.0 to dz=0.05 above z=1.0.
    znodes = np.array([0.0, 0.94, 0.96, 0.98, 1.00, 1.05, 1.10, 1.20])
    cfg = MockConfig(nside=8, znodes=tuple(znodes))
    pars = build_camb_params(cfg)
    shells = build_tophat_shells(znodes)
    bg = camb.get_background(pars)
    chi_edges = bg.comoving_radial_distance(znodes) / (299792.458 / float(pars.H0))

    w_exact = born_matrix(pars, shells, quadrature=True, chi_edges=chi_edges)
    w_mid = born_matrix(pars, shells, quadrature=True)
    # Shell 3 spans [0.98, 1.00] (dz=0.02); midpoint cells over-integrate it past z=1.00.
    # For the final source shell, the midpoint weight exceeds the exact top-hat weight by >25%.
    assert w_mid[-1, 3] / w_exact[-1, 3] > 1.25
    # Exact top-hat weights of equal-dz shells [0.96, 0.98] and [0.98, 1.00] vary smoothly.
    assert 0.85 < w_exact[-1, 3] / w_exact[-1, 2] < 1.0


def test_stream_projected_alms_return_maps_consistent():
    """return_maps=True and return_maps=False produce identical alms on GL and HEALPix."""
    from sp_validation.mocks.lightcone import stream_projected_alms

    lmax = 16
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = 1e-4 / (1.0 + ell) ** 2
    auto[0] = 0.0
    gls = np.zeros((2, 2, lmax + 1), dtype=np.float64)
    gls[0, 0] = auto
    gls[1, 1] = auto
    gls[0, 1] = gls[1, 0] = 0.2 * auto
    weights = np.array([[0.6, 0.4]])

    for grid in ("gl", "healpix"):
        alm_only = stream_projected_alms(
            gls,
            weights,
            seed=7,
            lmax=lmax,
            nside=8,
            ncorr=1,
            grid=grid,
            nthreads=1,
            device="cpu",
            return_maps=False,
        )
        alm_with_map, _ = stream_projected_alms(
            gls,
            weights,
            seed=7,
            lmax=lmax,
            nside=8,
            ncorr=1,
            grid=grid,
            nthreads=1,
            device="cpu",
            return_maps=True,
        )
        np.testing.assert_allclose(alm_with_map, alm_only, rtol=1e-12, atol=1e-13)
