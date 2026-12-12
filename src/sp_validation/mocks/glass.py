"""GLASS mock generation core for UNIONS weak-lensing simulations.

The reproducibility surface of the UNIONS GLASS mocks lives here: the fixed
cosmology (Planck18 + HMCode AGN feedback, ``sigma8``-rescaled CAMB power
spectrum) and the lognormal matter / lensing-map generation that turns a seed
into a sky. Galaxy sampling and catalogue I/O are a thin layer downstream
(``scripts/glass_mock/make_unions_glass_sim.py``), so that the load-bearing
config can be characterized in isolation — see
``tests/test_mocks_glass.py``.

This module also collects the reusable two-point and PSF-leakage helpers the
mock post-processing runners in ``scripts/glass_mock/`` share (configuration-
space ξ±, NaMaster pseudo-Cℓ, harmonic rho/tau, footprint masks).

The ``glass`` dependency is imported lazily inside the map-generation functions
so that this module — and therefore the import guard — resolves in any
environment with CAMB, even one without GLASS installed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..theory import AnalysisCosmology, load_analysis_cosmology, normalize_params

# Cosmology defaults: the analysis cosmology (config/analysis_cosmology.json).
_COSMOLOGY = load_analysis_cosmology()

__all__ = [
    "GlassMockConfig",
    "build_camb_params",
    "camb_sigma8",
    "build_shells",
    "matter_shell_cls",
    "generate_convergence",
    "generate_matter_maps",
    "downgrade_mask",
    "growth_factor",
    "ia_convergence",
    "create_mask_from_catalogue",
    "compute_two_point_xi",
    "compute_two_point_cl",
    "compute_two_point_cl_map",
    "get_n_gal_map",
    "compute_leakage_harmony",
    "TREECORR_CONFIG",
]


@dataclass(frozen=True)
class GlassMockConfig:
    """Fixed configuration for a UNIONS GLASS mock realization.

    Every field here is a value that must not silently drift: the cosmology
    (a Planck18 base with explicit ``ns``/``sigma8``/AGN-feedback choices),
    the shell construction (``dx``, ``zmax``), and the resolution/seed. The
    characterization test pins these against a committed reference.

    Cosmology defaults reproduce the fiducial UNIONS v1.4.6.3 mock. The
    ``Planck18`` matter/baryon densities are read at construction time so the
    dataclass carries concrete numbers (not an astropy object) and round-trips
    cleanly to a reference.
    """

    # --- resolution / sampling ---
    nside: int = 32
    harmonic_lmax: int | None = None
    seed: int = 42
    # --- shell construction ---
    dx: float = 200.0  # comoving shell thickness [Mpc]
    zmax: float = 3.0
    # --- cosmology (the analysis cosmology) ---
    h: float = _COSMOLOGY.h
    Om: float = _COSMOLOGY.Omega_m
    Ob: float = _COSMOLOGY.Omega_b
    ns: float = _COSMOLOGY.n_s
    sigma8: float = _COSMOLOGY.sigma_8
    mnu: float = _COSMOLOGY.m_nu
    log_T_AGN: float = _COSMOLOGY.logT_AGN
    As_init: float = 2.1e-9  # seed As before sigma8 rescaling
    kmax: float = 20.0
    # --- galaxy population (downstream of map generation) ---
    n_arcmin2: float | list = 6.0905
    sigma_e: float | list = 0.2684
    bias: float | list = 1.2  # constant linear galaxy bias b(z)
    phz_sigma_0: float = 0.03
    nbins: int = 1  # number of tomographic bins
    ia_bias: float | None = None
    # --- Runtime options ---
    limber: bool = False
    mask_path: str | None = None
    nz_path: str | None = None
    output_path: str | None = None
    output_prefix: str | None = None

    @classmethod
    def from_cosmology(
        cls,
        cosmology: str | Path | AnalysisCosmology | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> "GlassMockConfig":
        """Build a config from ``analysis_cosmology.json`` or a cosmology mapping.

        Uses :mod:`sp_validation.theory` as the single source of truth. Passing
        ``None`` reads ``config/analysis_cosmology.json``. Raises ``ValueError``
        for non-flat-LCDM (``w0 != -1`` or ``wa != 0``) or redshift-evolving IA
        (``eta_IA != 0``), which GLASS's flat-LCDM + constant-NLA shells do not
        implement.
        """
        if cosmology is None:
            params = load_analysis_cosmology().to_params()
        elif isinstance(cosmology, (str, Path)):
            raw = json.loads(Path(cosmology).read_text())
            params = normalize_params(raw)
        else:
            params = normalize_params(cosmology)

        if not math.isclose(params["w0"], -1.0) or not math.isclose(params["wa"], 0.0):
            raise ValueError(
                f"GlassMockConfig only supports flat LCDM (w0=-1, wa=0); "
                f"got w0={params['w0']}, wa={params['wa']}"
            )
        if not math.isclose(params["eta_IA"], 0.0):
            raise ValueError(
                f"GlassMockConfig NLA model does not support redshift-evolving IA "
                f"(eta_IA={params['eta_IA']} != 0)"
            )
        sigma_8 = params["S8"] / math.sqrt(params["Omega_m"] / 0.3)
        base: dict[str, Any] = {
            "h": params["h"],
            "Om": params["Omega_m"],
            "Ob": params["Omega_b"],
            "ns": params["n_s"],
            "sigma8": sigma_8,
            "mnu": params["m_nu"],
            "log_T_AGN": params["logT_AGN"],
            "ia_bias": None if params["A_IA"] == 0.0 else params["A_IA"],
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_yaml(cls, yaml_config, seed=42) -> "GlassMockConfig":
        """
        Build a config for the GLASS mock generation from a YAML configuration file.

        Reads the dataclass fields from the YAML file. If absent, the field is kept at its default value.
        """
        import yaml

        with open(yaml_config, "r") as f:
            data = yaml.safe_load(f)

        overrides = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**{**overrides, "seed": seed})

    @property
    def lmax(self) -> int:
        """Harmonic ceiling; defaults to ``nside`` for the sampled mocks."""
        return self.nside if self.harmonic_lmax is None else self.harmonic_lmax

    @property
    def Oc(self) -> float:
        """Cold dark matter density (CDM = matter - baryons), pre-neutrino."""
        return self.Om - self.Ob

    def check_consistency(self):
        """Check that the configuration in terms of bins is internally consistent"""
        redshift_distributions = np.loadtxt(self.nz_path)
        if redshift_distributions.shape[1] - 1 != self.nbins:
            raise ValueError(
                f"The number of tomographic bins is inconsistent with the redshift distribution: {redshift_distributions.ndim - 1}."
            )

        if isinstance(self.n_arcmin2, list) and len(self.n_arcmin2) != self.nbins:
            raise ValueError(
                f"Number of elements in n_arcmin2 {len(self.n_arcmin2)} "
                f"does not match number of bins {self.nbins}"
            )

        if isinstance(self.sigma_e, list) and len(self.sigma_e) != self.nbins:
            raise ValueError(
                f"Number of elements in sigma_e {len(self.sigma_e)} "
                f"does not match number of bins {self.nbins}"
            )

        if isinstance(self.bias, list) and len(self.bias) != self.nbins:
            raise ValueError(
                f"Number of elements in bias {len(self.bias)} "
                f"does not match number of bins {self.nbins}"
            )

        print("The number of tomographic bins is consistent across inputs...")


def build_camb_params(config: GlassMockConfig):
    """Build the CAMB parameters for a mock, with ``As`` rescaled to ``sigma8``.

    This is the cosmological heart of the mock and is GLASS-free: it reproduces
    the exact CAMB setup of the production script — Planck18 densities, HMCode
    ``mead2020_feedback`` non-linear model with ``HMCode_logT_AGN``, neutrino
    mass subtracted from CDM, and an iterative ``As`` rescaling so the realized
    ``sigma8(z=0)`` matches ``config.sigma8``.

    Returns the CAMB ``CAMBparams`` object; ``camb_sigma8`` reads the realized
    value back out.
    """
    import camb

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100 * config.h,
        omch2=config.Oc * config.h**2,
        ombh2=config.Ob * config.h**2,
        mnu=config.mnu,
    )
    # Neutrino density steals from CDM; re-set with the corrected omch2.
    Oc = config.Oc - pars.omeganu
    pars.set_cosmology(
        H0=100 * config.h,
        omch2=Oc * config.h**2,
        ombh2=config.Ob * config.h**2,
        mnu=config.mnu,
    )

    pars.InitPower.set_params(As=config.As_init, ns=config.ns)
    pars.WantTransfer = True
    pars.NonLinear = camb.model.NonLinear_both
    pars.NonLinearModel.set_params(
        halofit_version="mead2020_feedback",
        HMCode_logT_AGN=config.log_T_AGN,
    )
    pars.set_matter_power(nonlinear=True, kmax=config.kmax)

    # Rescale As ∝ sigma8^2 so the realized sigma8(z=0) hits the target.
    sigma8_temp = camb.get_results(pars).get_sigma8_0()
    As_scaled = config.As_init * (config.sigma8 / sigma8_temp) ** 2
    init_power = camb.InitialPowerLaw()
    init_power.set_params(As=As_scaled, ns=config.ns)
    pars.InitPower = init_power

    realized = camb_sigma8(pars)
    assert np.isclose(config.sigma8, realized), (
        f"As rescaling missed target sigma8: wanted {config.sigma8}, got {realized}"
    )
    return pars


def camb_sigma8(pars) -> float:
    """Realized ``sigma8(z=0)`` for a CAMB parameter set."""
    import camb

    return float(camb.get_results(pars).get_sigma8_0())


def build_shells(config: GlassMockConfig, pars):
    """Linear-window matter shells on a comoving distance grid.

    Returns the GLASS shell list (``(z, w, zeff)`` windows). Lazily imports
    GLASS; only callable where GLASS is installed.
    """
    import camb
    import glass
    from cosmology.compat.camb import Cosmology

    results = camb.get_background(pars)
    cosmo = Cosmology(results)
    zb = glass.distance_grid(cosmo, 0.0, config.zmax, dx=config.dx)
    return glass.linear_windows(zb)


def matter_shell_cls(config: GlassMockConfig, pars, shells, limber=False):
    """Matter angular power spectra for the shells, from CAMB via GLASS."""
    import glass.ext.camb

    return glass.ext.camb.matter_cls(pars, config.lmax, shells, limber=limber)


def generate_convergence(config: GlassMockConfig, pars, shells, gls):
    """Yield ``(delta, kappa)`` HEALPix maps, shell by shell.

    The seeded core shared by every GLASS mock here: lognormal matter fields
    (``ncorr=3``) drawn from the Gaussian spectra ``gls`` with
    ``default_rng(config.seed)``, accumulated into the convergence at each
    shell's source plane by ``MultiPlaneConvergence``.
    """
    import glass

    rng = np.random.default_rng(config.seed)
    fields = glass.lognormal_fields(shells)
    matter = glass.generate(fields, gls, config.nside, ncorr=3, rng=rng)
    convergence = glass.MultiPlaneConvergence(Cosmology_from_camb(pars))
    for delta_i, shell in zip(matter, shells):
        convergence.add_window(delta_i, shell)
        yield delta_i, convergence.kappa


def generate_matter_maps(config: GlassMockConfig, pars, shells, cls):
    """Yield ``(delta, kappa, gamma1, gamma2)`` HEALPix maps, shell by shell.

    This is the deterministic core of the mock at the map level: the Gaussian
    spectra solved from ``cls`` drive ``generate_convergence``, and each
    shell's shear comes from ``from_convergence(..., shear=True)``. For a fixed
    config + seed the emitted maps are bit-for-bit reproducible within a
    GLASS/NumPy version, which is what the self-consistency test asserts.

    The galaxy sampling that consumes these maps lives in the production script;
    keeping it out of this generator is what makes the map level testable.
    """
    import glass

    gls = glass.solve_gaussian_spectra(glass.lognormal_fields(shells), cls)
    for delta_i, kappa_i in generate_convergence(config, pars, shells, gls):
        (gamma_i,) = glass.from_convergence(kappa_i, shear=True)
        gamma1_i, gamma2_i = gamma_i.real, gamma_i.imag
        yield delta_i, kappa_i, gamma1_i, gamma2_i


def Cosmology_from_camb(pars):
    """Thin indirection so the convergence cosmology is built once, lazily."""
    import camb
    from cosmology.compat.camb import Cosmology

    results = camb.get_background(pars)

    return Cosmology(results)


# --- mask / galaxy-sampling helpers (used by the generation runner) ---------


def downgrade_mask(mask, nside, *, threshold=0.75):
    """Downgrade a HEALPix mask to a lower ``nside``.

    Casts integer/boolean masks to ``float64`` before ``hp.ud_grade`` so
    sub-pixel averaging does not truncate to zero. When ``threshold`` is a
    float (default ``0.75``), pixels with ``< threshold`` become ``0.0`` and
    ``>= threshold`` become ``1.0``; when ``threshold is None``, returns the
    exact fractional visibility mask in ``[0, 1]`` preserving total footprint
    area.
    """
    import healpy as hp

    mask_f = np.asarray(mask, dtype=np.float64)
    nside_mask = hp.get_nside(mask_f)
    if nside_mask == nside:
        return mask_f
    print(f"[!] Downgrading mask from Nside {nside_mask} to Nside {nside}.")
    mask_down = hp.ud_grade(mask_f, nside)
    if threshold is not None:
        print(f"[!] Pixels with values <{threshold} will be set to 0.0")
        print(f"[!] Pixels with values >={threshold} will be set to 1.0")
        mask_down[mask_down < threshold] = 0.0
        mask_down[mask_down >= threshold] = 1.0
    print("[!] Done.")
    return mask_down


def _growth_E_sq(z, om0):
    """Flat-LCDM ``E^2(z) = H^2(z)/H0^2``."""
    return om0 * (1 + z) ** 3 + 1 - om0


def _growth_integrand(z, om0):
    """Growth-factor redshift integrand."""
    return (z + 1) / (_growth_E_sq(z, om0)) ** 1.5


def _growth_factor_single(z, om0):
    """Normalised linear growth factor at a single redshift."""
    import scipy as sp

    first = sp.integrate.quad(_growth_integrand, z, np.inf, args=(om0,))[0]
    second = sp.integrate.quad(_growth_integrand, 0, np.inf, args=(om0,))[0]
    return (_growth_E_sq(z, om0) ** 0.5) * first / second


def growth_factor(z, om0):
    """Normalised linear growth factor ``D(z)`` (scalar or array ``z``)."""
    if isinstance(z, (float, int)):
        return _growth_factor_single(z, om0)
    return np.array([_growth_factor_single(zi, om0) for zi in list(z)])


def ia_convergence(delta, shell, config):
    """Intrinsic-alignment contribution to the convergence (NLA model).

    Mirrors the production NLA prefactor: ``-A_ia * rho_c1 * Om0 / D(z_eff)``
    applied to the matter overdensity ``delta`` of one shell.
    """
    import astropy.constants as const
    import astropy.units as u

    Om0 = config.Om
    A_ia = config.ia_bias
    _, _, z_eff = shell
    c1 = 5e-14 * (u.Mpc**3.0) / u.solMass
    c1_cgs = (c1 * (1.0 / config.h) ** 2.0).cgs
    H0 = (100 * config.h * u.km / u.s / u.Mpc).to(u.s**-1)
    G = const.G.cgs
    rho_crit = 3 * H0**2 / (8 * np.pi * G)
    rho_c1 = (c1_cgs * rho_crit).to_value(u.dimensionless_unscaled)
    prefactor = -A_ia * rho_c1 * Om0
    return prefactor / growth_factor(z_eff, Om0) * delta


def create_mask_from_catalogue(nside, path, output, ra_col="RA", dec_col="DEC"):
    """Write a HEALPix footprint mask from the populated pixels of a catalogue.

    Pixels containing at least one object get 1.0, everything else 0.0.
    """
    import healpy as hp

    from sp_validation.io import read_catalogue

    cat_gal = read_catalogue(path, columns=[ra_col, dec_col])
    ra = cat_gal[ra_col]
    dec = cat_gal[dec_col]

    theta = (90.0 - dec) * np.pi / 180.0
    phi = ra * np.pi / 180.0
    pix = hp.ang2pix(nside, theta, phi)

    _unique_pix, _idx, idx_rep = np.unique(pix, return_index=True, return_inverse=True)
    n_gal = np.zeros(hp.nside2npix(nside))
    n_gal[np.unique(pix)] = np.bincount(idx_rep)
    mask = n_gal != 0

    hp.write_map(output, mask, dtype=np.float32, overwrite=True)


# --- shape noise and number density on mock catalogues ----------------------
def shape_noise(e1, e2, w):
    return np.sqrt(
        0.5
        * (np.sum(e1**2 * w**2) / np.sum(w**2) + np.sum(e2**2 * w**2) / np.sum(w**2))
    )


def number_density(w, area):
    return np.sum(w) ** 2 / np.sum(w**2) / area


def validate_shape_noise(cat, tomo=True, e1_col="e1", e2_col="e2", w_col="w"):
    # First compute and print the non-tomographic shape noise
    e1 = cat[e1_col]
    e2 = cat[e2_col]
    w = cat[w_col]
    sigma_e = shape_noise(e1, e2, w)
    print(f"Non-tomographic shape noise: {sigma_e}")

    if tomo:
        # Now compute and print the tomographic shape noise
        for b in range(1, cat["TOM_BIN_ID"].max() + 1):
            e1_bin = e1[cat["TOM_BIN_ID"] == b]
            e2_bin = e2[cat["TOM_BIN_ID"] == b]
            w_bin = w[cat["TOM_BIN_ID"] == b]
            sigma_e_bin = shape_noise(e1_bin, e2_bin, w_bin)
            print(f"Tomographic shape noise (bin {b}): {sigma_e_bin}")


def validate_number_density(cat, mask, tomo=True, w_col="w"):
    from cs_util.cat import mask_area_deg2

    # First compute and print the non-tomographic shape noise
    w = cat[w_col]
    area = mask_area_deg2(mask) * 60 * 60  # area in arcmin^2
    n_gal = number_density(w, area)
    print(f"Non-tomographic number density: {n_gal}")

    if tomo:
        for b in range(1, cat["TOM_BIN_ID"].max() + 1):
            w_bin = w[cat["TOM_BIN_ID"] == b]
            n_gal_bin = number_density(w_bin, area)
            print(f"Tomographic number density (bin {b}): {n_gal_bin}")


# --- two-point statistics on mock catalogues --------------------------------

# Configuration-space treecorr defaults for the GLASS-mock 2PCF.
TREECORR_CONFIG = {
    "ra_units": "degrees",
    "dec_units": "degrees",
    "min_sep": 1.0,
    "max_sep": 250.0,
    "nbins": 20,
    "sep_units": "arcmin",
    "num_threads": 4,
}


def _mock_powspace_bin(nside, lmin, n_bins):
    """Powspace NaMaster binning for the mock harmonic stats, via the primitive.

    Returns ``(bin, ell_eff, lmax, b_lmax)`` — the 4-tuple the mock harmonic
    helpers consume. The binning itself is the shared
    ``pseudo_cl.make_namaster_bin`` powspace scheme (``power=0.5`` reproduces the
    old square-root spacing exactly); ``lmax = 2 * nside`` / ``b_lmax = lmax - 1``
    come from ``pseudo_cl.pseudo_cl_geometry``. Note the mock's ``lmin`` floor is
    a call argument here, whereas the geometry helper fixes ``lmin = 8``; the two
    coincide for the production default, and this wrapper keeps the override.
    """
    from sp_validation.pseudo_cl import make_namaster_bin, pseudo_cl_geometry

    _lmin, lmax, b_lmax = pseudo_cl_geometry(nside)
    b = make_namaster_bin(lmin, lmax, b_lmax, "powspace", n_ell_bins=n_bins, power=0.5)
    return b, b.get_effective_ells(), lmax, b_lmax


def compute_two_point_xi(cat, config=None):
    """Configuration-space shear 2PCF (treecorr ``GGCorrelation``) for a mock."""
    import treecorr

    treecorr_config = TREECORR_CONFIG if config is None else config
    treecorr_cat = treecorr.Catalog(
        ra=cat["ra"],
        dec=cat["dec"],
        g1=cat["e1"],
        g2=cat["e2"],
        ra_units="degrees",
        dec_units="degrees",
    )
    gg = treecorr.GGCorrelation(treecorr_config)
    gg.process(treecorr_cat)
    return gg


def get_n_gal_map(nside, ra, dec, unique_pix=None, idx=None, idx_rep=None):
    """Galaxy-count HEALPix map, shape ``(npix,)``.

    The unweighted twin of the pseudo-Cl ``get_n_gal_map`` primitive: delegates
    to it with ``weights=None`` (counts), reusing the ``get_pixels`` bookkeeping
    when given. Imported lazily so this module keeps resolving in CAMB-only
    environments without the harmonic stack.
    """
    from sp_validation.pseudo_cl import get_n_gal_map as _get_n_gal_map

    return _get_n_gal_map(
        nside, ra, dec, unique_pix=unique_pix, idx=idx, idx_rep=idx_rep
    )


def compute_two_point_cl(cat, nside=1024, lmin=8, n_bins=32):
    """Catalogue-based NaMaster pseudo-Cl for a mock shear field.

    Returns ``(cl_coupled, cl_all)``, each with the ell axis prepended.

    Deliberately keeps its own ``NmtFieldCatalog`` construction rather than
    delegating to the ``pseudo_cl.get_pseudo_cls_catalog`` primitive: the mock
    field is UNWEIGHTED (``weights = ones``, no per-object shear weight) and this
    function returns the COUPLED pseudo-Cl alongside the decoupled one (both with
    an ell axis prepended), which the primitive's ``(ell_eff, cl_all, wsp)``
    contract does not expose. The shared piece — the powspace binning — is taken
    from ``_mock_powspace_bin`` so the bandpower drift is gone.
    """
    import pymaster as nmt

    e1 = cat["e1"]
    e2 = cat["e2"]
    ra = cat["ra"]
    dec = cat["dec"]
    del cat

    ra[ra < 0] += 360

    b, ell_eff, lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    f_all = nmt.NmtFieldCatalog(
        positions=[ra, dec],
        weights=np.ones_like(e1),
        field=[e1, factor * e2],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )

    wsp = nmt.NmtWorkspace.from_fields(f_all, f_all, b)
    cl_coupled = nmt.compute_coupled_cell(f_all, f_all)
    cl_all = wsp.decouple_cell(cl_coupled)

    # compute_coupled_cell runs over ell = 0..b_lmax, index = ell
    cl_coupled = np.concatenate([np.arange(lmax)[np.newaxis, :], cl_coupled])
    cl_all = np.concatenate([ell_eff[np.newaxis, ...], cl_all])
    return cl_coupled, cl_all


def compute_two_point_cl_map(cat, nside=1024, lmin=8, n_bins=32):
    """Map-based NaMaster pseudo-Cl for a mock shear field.

    Bins the galaxies onto a HEALPix shear map (count-weighted mean per pixel)
    and runs the MCM on the resulting masked field. Returns
    ``(cl_coupled, cl_all)`` with the ell axis prepended.

    Deliberately keeps its own ``NmtField`` construction rather than delegating
    to the ``pseudo_cl.get_pseudo_cls_map`` primitive: the mock shear map is
    built from UNWEIGHTED galaxy counts (the mask is the count map and the
    per-pixel mean divides by counts, not summed shear weights), and this
    function returns the COUPLED pseudo-Cl alongside the decoupled one (both with
    an ell axis prepended), which the primitive's ``(ell_eff, cl_all, wsp)``
    contract does not expose. The shared pieces — the powspace binning and the
    galaxy-count map — come from ``_mock_powspace_bin`` and ``get_n_gal_map``.
    """
    import healpy as hp
    import pymaster as nmt

    from sp_validation.pseudo_cl import get_pixels

    e1 = cat["e1"]
    e2 = cat["e2"]
    ra = cat["ra"]
    dec = cat["dec"]
    del cat

    ra[ra < 0] += 360

    b, ell_eff, lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    unique_pix, idx, idx_rep = get_pixels(ra, dec, nside)
    n_gal_map = get_n_gal_map(
        nside, ra, dec, unique_pix=unique_pix, idx=idx, idx_rep=idx_rep
    )
    mask = n_gal_map > 0

    shear_map_e1 = np.zeros(hp.nside2npix(nside))
    shear_map_e2 = np.zeros(hp.nside2npix(nside))
    shear_map_e1[unique_pix] += np.bincount(idx_rep, weights=e1)
    shear_map_e2[unique_pix] += np.bincount(idx_rep, weights=e2)
    shear_map_e1[mask] /= n_gal_map[mask]
    shear_map_e2[mask] /= n_gal_map[mask]

    f_all = nmt.NmtField(
        mask=n_gal_map,
        maps=[shear_map_e1, factor * shear_map_e2],
        lmax=b_lmax,
    )

    wsp = nmt.NmtWorkspace.from_fields(f_all, f_all, b)
    cl_coupled = nmt.compute_coupled_cell(f_all, f_all)
    cl_all = wsp.decouple_cell(cl_coupled)

    # compute_coupled_cell runs over ell = 0..b_lmax, index = ell
    cl_coupled = np.concatenate([np.arange(lmax)[np.newaxis, :], cl_coupled])
    cl_all = np.concatenate([ell_eff[np.newaxis, ...], cl_all])
    return cl_coupled, cl_all


def compute_leakage_harmony(cat, cat_star, nside=1024, lmin=8, n_bins=32):
    """Harmonic-space PSF-leakage rho_0 / tau_0 from galaxy + star catalogues.

    Returns ``(rho_cl, tau_cl)``: the PSF-PSF (rho_0) and galaxy-PSF (tau_0)
    decoupled pseudo-Cl, each with the effective-ell axis prepended.
    """
    import pymaster as nmt

    e1 = cat["e1"]
    e2 = cat["e2"]
    e1_psf = cat_star["HSM_G1_PSF"]
    e2_psf = cat_star["HSM_G2_PSF"]

    ra = cat["ra"]
    dec = cat["dec"]
    ra_star = cat_star["RA"]
    dec_star = cat_star["DEC"]
    del cat

    ra[ra < 0] += 360
    ra_star[ra_star < 0] += 360

    b, ell_eff, _lmax, b_lmax = _mock_powspace_bin(nside, lmin, n_bins)

    factor = -1
    f_psf = nmt.NmtFieldCatalog(
        positions=[ra_star, dec_star],
        weights=np.ones_like(ra_star),
        field=[e1_psf, factor * e2_psf],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )
    f_gal = nmt.NmtFieldCatalog(
        positions=[ra, dec],
        weights=np.ones_like(ra),
        field=[e1, factor * e2],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True,
    )

    # rho_0: PSF-PSF
    wsp = nmt.NmtWorkspace.from_fields(f_psf, f_psf, b)
    rho_cl = wsp.decouple_cell(nmt.compute_coupled_cell(f_psf, f_psf))
    rho_cl = np.concatenate([ell_eff[np.newaxis, ...], rho_cl])

    # tau_0: galaxy-PSF
    wsp = nmt.NmtWorkspace.from_fields(f_gal, f_psf, b)
    tau_cl = wsp.decouple_cell(nmt.compute_coupled_cell(f_gal, f_psf))
    tau_cl = np.concatenate([ell_eff[np.newaxis, ...], tau_cl])

    return rho_cl, tau_cl
