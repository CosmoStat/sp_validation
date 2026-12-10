"""Characterization tests for the GLASS mock generation core.

Cail's spec: *a strong test that reproduces the exact same mock so config
values can't shift under us.* The true map level needs GLASS, which is not in
the production container (CAMB/healpy/pyccl are, GLASS is not). So this file
characterizes the mock at two depths:

1. **Cosmology reference (CAMB, no GLASS).** ``build_camb_params`` is the
   cosmological heart of the mock — Planck18 densities, ``sigma8``-rescaled
   ``As``, HMCode AGN feedback. We pin its outputs (rescaled ``As``, realized
   ``sigma8``, ``H0``/``omch2``/``ombh2``/``ns``, and a small CAMB matter
   ``P(k)``) against a committed reference (``data/glass_mock_camb_reference``)
   via ``np.allclose``. *Any* drift in a config value — h, Om, Ob, ns, sigma8,
   mnu, log_T_AGN, kmax — moves the rescaled ``As`` or the spectrum and turns
   this red. This is the load-bearing "config can't shift" guarantee, and it
   runs wherever CAMB is installed.

2. **Map self-consistency (GLASS-gated).** Where GLASS is installed, generate
   the matter/lensing maps for a tiny config + fixed seed and assert
   same-seed → identical maps, plus that the config values flow through to the
   CAMB params unchanged. When a GLASS-capable image lands, promote this to a
   committed-map ``np.allclose`` check against a reference ``.npy``.

The reference was generated in the production container (CAMB 2.0.4); the
tolerance below absorbs cross-version CAMB float drift while still catching a
genuine config change, which moves these numbers by parts in 10⁰–10⁻³.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from sp_validation.mocks.glass import (
    GlassMockConfig,
    build_camb_params,
    camb_sigma8,
    ia_convergence,
)

camb = pytest.importorskip("camb")


def _have(module):
    """True if ``module`` is importable. False if it or a parent is missing."""
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        # find_spec imports the parent package, which raises if it is absent.
        return False


HAVE_GLASS = _have("glass")

# The map path needs more than GLASS itself: build_shells and
# Cosmology_from_camb import ``cosmology.compat.camb``, which ships with the
# ``cosmology`` API package rather than with GLASS. Gate on it separately so a
# missing dependency reports as a skip instead of masquerading as the (real,
# but different) glass/cosmology API incompatibility tracked in the xfail below.
HAVE_COSMOLOGY_CAMB = _have("cosmology.compat.camb")

REFERENCE = Path(__file__).parent / "data" / "glass_mock_camb_reference.npz"

# Reference config: the small, fast realization the reference was built from.
# nside=16 keeps CAMB cheap; cosmology is config-default (UNIONS fiducial).
REF_CONFIG = GlassMockConfig(nside=16)

# Absorbs CAMB version drift and CAMB's process-global AccuracyTarget (which
# pyccl sets to 0), each a few 1e-4, while a real config change moves these
# by >=1e-3.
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
    """The config surface holds the exact fiducial values; freeze them here."""
    cfg = GlassMockConfig()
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
    # CDM density is matter minus baryons (pre-neutrino).
    assert np.isclose(cfg.Oc, cfg.Om - cfg.Ob)


def test_camb_params_match_committed_reference():
    """The CAMB cosmology reproduces the committed reference to RTOL.

    This is the strong characterization: it reproduces the cosmological core of
    the mock and asserts every derived number against a fixed reference, so a
    config drift cannot pass unnoticed.
    """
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
    """A changed config value must NOT reproduce the reference (test has teeth).

    Bumping ``sigma8`` rescales ``As`` and moves the whole spectrum; if this
    still matched the reference, the characterization above would be vacuous.
    """
    ref = np.load(REFERENCE)
    shifted = GlassMockConfig(nside=16, sigma8=0.85)
    pars = build_camb_params(shifted)
    # atol=0: As is O(1e-9), so the np.allclose default atol=1e-8 would call
    # any two such values "close". The characterization above uses atol=0 too.
    assert not np.allclose(pars.InitPower.As, ref["As_scaled"], rtol=RTOL, atol=0.0)


# --- map-level self-consistency (GLASS-gated) -------------------------------


@pytest.mark.skipif(not HAVE_GLASS, reason="GLASS not installed in this image")
@pytest.mark.skipif(
    not HAVE_COSMOLOGY_CAMB,
    reason="cosmology.compat.camb not installed in this image",
)
@pytest.mark.xfail(
    reason=(
        "glass_mock builds its cosmology with cosmology.compat.camb, which an image "
        "built before the lock carried glass 2026.2 + cosmology-compat-camb 0.2.0 "
        "lacks. With those locked pins on the path the test passes; drop this "
        "xfail once it XPASSes in the image built from the current uv.lock."
    ),
    strict=False,
    raises=ModuleNotFoundError,
)
def test_matter_maps_are_seed_deterministic():
    """Same config + seed → bit-identical matter/lensing maps.

    When GLASS lands in the image, replace/augment this with a committed-map
    ``np.allclose`` reference for a full map-level characterization.
    """
    from sp_validation.mocks.glass import (
        build_shells,
        generate_matter_maps,
        matter_shell_cls,
    )

    cfg = GlassMockConfig(nside=16, dx=300.0, zmax=1.0, seed=7)
    pars = build_camb_params(cfg)
    shells = build_shells(cfg, pars)
    cls = matter_shell_cls(cfg, pars, shells)

    def run():
        return [
            tuple(m.copy() for m in maps)
            for maps in generate_matter_maps(cfg, pars, shells, cls)
        ]

    first = run()
    second = run()

    assert len(first) == len(second) > 0
    for (d1, k1, g1a, g2a), (d2, k2, g1b, g2b) in zip(first, second):
        assert np.isrealobj(g1a) and np.isrealobj(g2a)
        assert g1a.shape == k1.shape and g2a.shape == k1.shape
        assert np.array_equal(d1, d2)
        assert np.array_equal(k1, k2)
        assert np.array_equal(g1a, g1b)
        assert np.array_equal(g2a, g2b)


# --- regression tests for #404 ----------------------------------------------

MAKE_GLASS_SIM = (
    Path(__file__).parents[3] / "scripts" / "glass_mock" / "make_glass_sim.py"
)


def _load_make_glass_sim(monkeypatch, glass_stub=None):
    """Import ``scripts/glass_mock/make_glass_sim.py`` with a stub ``glass`` module."""
    if glass_stub is None:
        glass_stub = ModuleType("glass")
    monkeypatch.setitem(sys.modules, "glass", glass_stub)
    spec = importlib.util.spec_from_file_location(
        "_test_make_glass_sim", MAKE_GLASS_SIM
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ia_convergence_nla_amplitude():
    """NLA prefactor uses ``G = const.G.cgs`` so C1*rho_crit ~ 0.0139 (not 1.39e-5)."""
    import astropy.constants as const
    import astropy.units as u

    cfg = GlassMockConfig(ia_bias=1.0)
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

    module = _load_make_glass_sim(monkeypatch)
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

    s1 = make_sky(1).rng.random(8)
    s2 = make_sky(2).rng.random(8)
    s1_repeat = make_sky(1).rng.random(8)

    assert np.array_equal(s1, s1_repeat)
    assert not np.array_equal(s1, s2)


def test_make_glass_sim_camb_cls_ell_starts_at_zero(monkeypatch):
    """CAMB source C_ell dict labels 0-indexed spectra with ell = 0..lmax."""
    module = _load_make_glass_sim(monkeypatch)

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
    sky.config = GlassMockConfig(nside=lmax, nbins=1)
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
    lons = np.array([10.0, 20.0, -5.0])
    lats = np.array([30.0, 35.0, 40.0])

    class _FakeConvergence:
        def __init__(self, cosmo):
            self.kappa = None

        def add_window(self, delta, shell):
            self.kappa = np.zeros_like(delta)

    glass_stub = ModuleType("glass")
    glass_stub.discretized_cls = lambda cls, **kw: cls
    glass_stub.lognormal_fields = lambda shells: ["f0"]
    glass_stub.solve_gaussian_spectra = lambda fields, cls: cls
    glass_stub.generate = lambda fields, gls, nside, **kw: [
        np.zeros(hp.nside2npix(nside))
    ]
    glass_stub.MultiPlaneConvergence = _FakeConvergence
    glass_stub.partition = lambda z, dndz, shells: [np.array([1.0])]
    glass_stub.from_convergence = lambda kappa, *, shear=False, **kw: (
        (np.zeros_like(kappa, dtype=complex),) if shear else ()
    )
    glass_stub.points = SimpleNamespace(
        positions_from_delta=lambda ngal, delta, bias, mask, rng=None: [
            (lons.copy(), lats.copy(), len(lons))
        ]
    )
    glass_stub.redshifts = lambda n, shell, rng=None: np.full(n, 0.3)
    glass_stub.gaussian_phz = lambda z, sigma, rng=None: z
    glass_stub.ellipticity_intnorm = lambda n, sigma, rng=None, xp=None: shears.copy()
    glass_stub.galaxy_shear = lambda lon, lat, ellip, k, g1, g2: ellip.copy()
    glass_stub.galaxies = SimpleNamespace(
        galaxy_shear=lambda lon, lat, ellip, k, g1, g2: ellip.copy()
    )

    module = _load_make_glass_sim(monkeypatch, glass_stub=glass_stub)
    monkeypatch.setattr(module, "build_shells", lambda cfg, pars: [(0.0, 0.5, 0.25)])
    monkeypatch.setattr(module, "Cosmology_from_camb", lambda pars: SimpleNamespace())

    nside = 16
    mask_path = tmp_path / "mask.fits"
    hp.write_map(str(mask_path), np.ones(hp.nside2npix(nside)), overwrite=True)
    nz_path = tmp_path / "nz.txt"
    z_grid = np.linspace(0.0, 1.0, 5)
    np.savetxt(nz_path, np.column_stack([z_grid, np.ones_like(z_grid)]))

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    sky = module.Sky.__new__(module.Sky)
    sky.config = GlassMockConfig(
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
    np.save(out_dir / f"cls_{nside}_limber_False_{key}.npy", np.zeros((1, nside + 1)))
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
    """With ``As`` set the amplitude is used as given (sigma8 is not a target),
    and ``znodes`` are the nodes of the shells."""
    pytest.importorskip("glass")
    from sp_validation.mocks.glass import build_shells

    config = GlassMockConfig(As=2.0e-9, znodes=(0.0, 0.1, 0.2, 0.3))
    pars = build_camb_params(config)
    assert pars.InitPower.As == 2.0e-9
    shells = build_shells(config)
    assert len(shells) == 2
    assert [float(s.za[-1]) for s in shells] == pytest.approx([0.2, 0.3])
