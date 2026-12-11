"""Paths and measurement settings of the v2.0.0 release-matched GLASS ensemble.

The measurement settings are read from the release's own run configuration,
cosmo_val/config/v2.0.0.yaml, with the options its ASTRA universe selects.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
RELEASE = Path("/scratch/cdaley/unions/data/v2.x/v2.0.0")
ROOT = Path("/scratch/cdaley/unions/analyses/mock-ensemble-release")

sys.path.insert(0, str(REPO / "workflow"))
from common import apply_astra  # noqa: E402

_config = yaml.safe_load((REPO / "cosmo_val/config/v2.0.0.yaml").read_text())
apply_astra(_config)
CV = _config["cosmo_val"]
BINS = (1, 2, 3, 4)
PAIRS = [(a, b) for a in BINS for b in BINS if a <= b]
GRIDS = {
    "reporting": (CV["theta_min"], CV["theta_max"], CV["nbins"]),
    "integration": tuple(CV["integration"][k] for k in ("min_sep", "max_sep", "nbins")),
}
CELL = {key: CV[key] for key in ("nside", "binning", "ell_step", "n_ell_bins", "power")}


def treecorr_config(grid, threads):
    """cosmo_val's unpatched TreeCorr configuration on a named grid."""
    min_sep, max_sep, nbins = GRIDS[grid]
    return dict(
        ra_units="degrees",
        dec_units="degrees",
        sep_units="arcmin",
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
        var_method="shot",
        min_top=6,
        num_threads=threads,
        bin_slop=min(1, CV["b_target"] / (np.log(max_sep / min_sep) / nbins)),
    )


def namaster_bins():
    from sp_validation.pseudo_cl import make_namaster_bin, pseudo_cl_geometry

    kwargs = {k: CELL[k] for k in ("ell_step", "n_ell_bins", "power")}
    return make_namaster_bin(
        *pseudo_cl_geometry(CELL["nside"]), CELL["binning"], **kwargs
    )


def namaster_field(cat, e1, e2):
    """A bin's NaMaster catalogue field, as cosmo_val builds it."""
    import pymaster as nmt

    lmax = namaster_bins().lmax
    return nmt.NmtFieldCatalog(
        positions=[cat["ra"], cat["dec"]],
        weights=cat["w"],
        field=[e1, CV["pol_factor"] * e2],
        lmax=lmax,
        lmax_mask=lmax,
        spin=2,
        lonlat=True,
    )


def glass_config(seed=0):
    """Planck 2018 with HMCode2020 feedback (GlassMockConfig's defaults, equal to
    the analysis cosmology) and the release's four n(z).

    At 120 Mpc the shell ensemble's convergence spectra are within 1% of CAMB's
    for every bin; 200 Mpc shells lose 4-5% in bin 1.
    """
    from sp_validation.mocks.glass import GlassMockConfig

    return GlassMockConfig(
        nside=4096,
        harmonic_lmax=8192,
        seed=seed,
        dx=120.0,
        zmax=3.0,
        limber=True,
        nbins=len(BINS),
        nz_path=str(RELEASE / "nz/nz_tomo.txt"),
    )
