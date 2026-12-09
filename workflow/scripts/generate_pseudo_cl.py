"""Generate pseudo-Cls (data vector only, no covariance).

Dual-mode. Under Snakemake (``script:`` directive) the injected ``snakemake``
object supplies the parameters; as a standalone CLI (argparse) the same compute
runs from explicit flags. Either way the part is born at its final path, as
SACC (EE/BB/EB with a shared bandpower window). The CLI form is what the
lightcone/ASTRA recipe calls, driving the measurement directly (no nested
Snakemake) with lc handling orchestration:

    python generate_pseudo_cl.py \
        --ver SP_v1.4.6.3_leak_corr \
        --cat-config /path/to/cosmo_val/cat_config.yaml \
        --out <output_dir> \
        --binning powspace --nbins 32 --power 0.5

Supports two binning modes:
- Linear binning with configurable nbins for COSEBIS
- Power-space binning with configurable nbins for standard C_ell analysis

See generate_pseudo_cl_cov.py for covariance generation.
"""

import argparse
import json
import os

from sp_validation.cosmo_val import CosmologyValidation


def generate_pseudo_cl(
    version: str,
    out_path: str,
    cat_config: str,
    nside: int = 1024,
    npatch: int = 1,
    cosmo_params: dict = None,
    binning: str = "linear",
    nbins: int = None,
    power: float = 0.5,
    compute_tomography: bool = False,
    cv_params: dict | None = None,
):
    """Generate a pseudo-Cl data vector, born as a SACC part at ``out_path``.

    Parameters
    ----------
    version : str
        Catalog version (e.g., "SP_v1.4.6_leak_corr")
    out_path : str
        Exact destination the SACC part is born at — its final (possibly tagged)
        name.
    cat_config : str
        Path to catalog configuration YAML
    nside : int
        HEALPix nside for map-based estimation
    npatch : int
        Number of jackknife patches
    cosmo_params : dict, optional
        Cosmological parameters. Keys: Omega_m, sigma_8, n_s, h, Omega_b.
        If None, uses Planck 2018 defaults.
    binning : str
        Binning mode: "linear", "logspace", or "powspace"
    nbins : int
        Number of ell bins (required)
    power : float
        Power for powspace binning (0.5 = sqrt spacing)
    compute_tomography : bool
        Measure all tomographic pairs in one part when true.

    Returns
    -------
    str
        ``out_path`` (the SACC part written).
    """
    output_dir = os.path.dirname(out_path)
    os.makedirs(output_dir, exist_ok=True)

    if binning == "linear":
        bin_str = f"nbins={nbins} (linear)"
    elif binning == "logspace":
        bin_str = f"nbins={nbins} (geomspace)"
    else:
        bin_str = f"nbins={nbins}, power={power}"

    print(f"\n{'=' * 60}")
    print(f"Generating pseudo-Cl for {version}")
    print(f"Binning: {binning} ({bin_str})")
    if cosmo_params:
        print(
            f"Cosmology: Om={cosmo_params.get('Omega_m')}, s8={cosmo_params.get('sigma_8')}"
        )
    else:
        print("Cosmology: Planck 2018 defaults")
    print(f"{'=' * 60}\n")

    # Remap config cosmology param aliases to get_cosmo() expected names
    # while preserving mnu, matter_power_spectrum, extra_params, etc. and
    # dropping keys get_cosmo() does not accept (e.g. A_s, Omega_v from PLANCK18).
    if cosmo_params:
        import inspect

        from cs_util.cosmo import get_cosmo

        aliases = {"sigma_8": "sig8", "n_s": "ns", "m_nu": "mnu"}
        accepted = set(inspect.signature(get_cosmo).parameters)
        cosmo_params = {
            aliases.get(k, k): v
            for k, v in cosmo_params.items()
            if aliases.get(k, k) in accepted
        }

    # Build CV kwargs from config defaults (if given) with explicit rule overrides.
    cv_kwargs = dict(cv_params or {})
    cv_kwargs.setdefault("cell_method", "catalog")
    cv_kwargs.setdefault("nrandom_cell", 100)
    cv_kwargs.setdefault("theta_min", 1.0)
    cv_kwargs.setdefault("theta_max", 250.0)
    cv_kwargs.setdefault("nbins", 20)
    cv_kwargs.update(
        versions=[version],
        catalog_config=cat_config,
        output_dir=output_dir,
        binning=binning,
        nside=nside,
        cosmo_params=cosmo_params,
        npatch=npatch,
    )
    if binning == "linear":
        cv_kwargs["ell_step"] = None
        cv_kwargs["n_ell_bins"] = nbins
    else:
        cv_kwargs["n_ell_bins"] = nbins
        cv_kwargs["power"] = power

    cv = CosmologyValidation(**cv_kwargs)

    # Pseudo-Cls only (no covariance), born directly at the final out_path.
    cv.calculate_pseudo_cl(compute_tomography=compute_tomography, out_path=out_path)

    ell = next(iter(cv._pseudo_cls[version].values()))["pseudo_cl"]["ELL"]
    print(f"Generated pseudo-Cl with {len(ell)} ell bins")
    print(f"ell range: [{ell.min():.1f}, {ell.max():.1f}]")
    return out_path


def _from_snakemake(smk):
    p = smk.params
    generate_pseudo_cl(
        version=p["version"],
        out_path=smk.output.pseudo_cl,
        cat_config=p["cat_config"],
        nside=int(p["nside"]),
        npatch=int(p["npatch"]),
        cosmo_params=p.get("cosmo_params", None),
        binning=p["binning"],
        nbins=int(p["nbins"]),
        power=float(p.get("power", 0.5)),
        compute_tomography=p.get("compute_tomography", False),
        cv_params=p.get("cv_params"),
    )


def _from_cli(argv=None):
    ap = argparse.ArgumentParser(
        description="Pseudo-Cl data vector for one catalog version."
    )
    ap.add_argument(
        "--ver",
        required=True,
        help="Catalog version key in cat_config, e.g. SP_v1.4.6.3_leak_corr",
    )
    ap.add_argument(
        "--cat-config", required=True, help="Absolute path to cat_config.yaml"
    )
    ap.add_argument("--out", required=True, help="Output directory (lc {output})")
    ap.add_argument(
        "--nside", type=int, default=1024, help="HEALPix nside for map estimation"
    )
    ap.add_argument(
        "--npatch",
        type=int,
        default=1,
        help="Jackknife patch count (paper fiducial: 1)",
    )
    ap.add_argument(
        "--binning",
        choices=["linear", "logspace", "powspace"],
        default="powspace",
        help="Ell binning mode",
    )
    ap.add_argument("--nbins", type=int, required=True, help="Number of ell bins")
    ap.add_argument(
        "--power",
        type=float,
        default=0.5,
        help="Power for powspace binning (0.5 = sqrt spacing)",
    )
    ap.add_argument(
        "--cosmo-json",
        default=None,
        help="Path to a Planck18-style cosmology JSON; omit for Planck18 defaults",
    )
    a = ap.parse_args(argv)

    cosmo_params = None
    if a.cosmo_json:
        with open(a.cosmo_json) as f:
            cosmo_params = json.load(f)

    # lc/ASTRA path: --out is a per-recipe directory, so the untagged name is
    # unambiguous there.
    out_path = os.path.join(a.out, f"pseudo_cl_{a.ver}.sacc")
    generate_pseudo_cl(
        version=a.ver,
        out_path=out_path,
        cat_config=a.cat_config,
        nside=a.nside,
        npatch=a.npatch,
        cosmo_params=cosmo_params,
        binning=a.binning,
        nbins=a.nbins,
        power=a.power,
    )


if __name__ == "__main__":
    try:
        snakemake  # noqa: F821 — injected by Snakemake's script: directive
    except NameError:
        _from_cli()
    else:
        _from_snakemake(snakemake)  # noqa: F821
