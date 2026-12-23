"""Assemble the terminal ``{version}.sacc`` analysis file from per-statistic parts.

Snakemake's ``assemble_sacc`` rule calls :func:`assemble_sacc`; a Lightcone
recipe calls the command line, one flag per part:

    python -m sp_validation.cosmo_val.assemble SP_v2.0.0 --blind <blind> \\
        --xi-reporting xi.sacc --xi-cov xi_cov.dat ... --out SP_v2.0.0.sacc

Each part is a single-statistic SACC; they load in CANONICAL order and are
rebuilt into one Sacc with a single ``BlockDiagonalCovariance``.

Every part must carry a covariance block. ξ± reporting and pseudo-Cℓ take
theirs from the analytic inputs — the OneCovariance ξ± matrix (``--xi-cov``) and the
NaMaster covariance FITS (``--pseudo-cl-cov``) — which replace any estimate the
part was born with; the pseudo-Cℓ cross-spectrum blocks (EE↔BB, …) are dropped,
matching what the B-mode PTE reads today.
"""

import argparse

from .. import blinding, fetch, sacc_io
from ..blinding import Blind
from . import recipe
from .sacc_writers import (
    assemble_analysis_sacc,
    namaster_cl_covariance,
    onecov_xi_covariance,
)

# Canonical part order — the order points are inserted in, which must match the
# covariance block order. Missing parts are simply skipped.
CANONICAL = ("xi_reporting", "pseudo_cl", "cosebis", "pure_eb", "rho_tau")


# The statistics whose analysis covariance is external, and the input each one
# takes it from. A part of one of these types may be born with an estimate of
# its own — the ξ± reporting part carries the jackknife it was measured with —
# but the analysis file takes the external one, always.
_INJECTED = {"xi_reporting": "xi_cov", "pseudo_cl": "pseudo_cl_cov"}


def _attach_cov(part, name, xi_cov, pseudo_cl_cov):
    """Give ``part`` (mutated in place) the covariance the analysis file uses.

    For the two statistics with an external covariance the supplied block
    replaces whatever the part was born with, loudly; every other part keeps
    its own. Raises if the block a part needs was not supplied.
    """
    if name not in _INJECTED:
        if part.covariance is None:
            raise ValueError(
                f"the {name!r} part carries no covariance and none is injected "
                "for it; its writer must attach one"
            )
        return part

    supplied = xi_cov if name == "xi_reporting" else pseudo_cl_cov
    if supplied is None:
        raise ValueError(
            f"the {name!r} part takes its analysis covariance from "
            f"--{_INJECTED[name].replace('_', '-')}, which was not supplied"
        )
    block = (
        onecov_xi_covariance(part, sacc_io.read_onecov_matrix(supplied))
        if name == "xi_reporting"
        else namaster_cl_covariance(part, supplied)
    )
    if part.covariance is not None:
        print(
            f"{name}: replacing the part's own covariance with {supplied} "
            "(the analysis covariance)"
        )
    part.add_covariance(block, overwrite=True)
    return part


def assemble_sacc(
    version,
    part_paths,
    out_path,
    *,
    blind,
    expected=None,
    xi_cov=None,
    pseudo_cl_cov=None,
):
    """Assemble ``{version}.sacc`` from the per-statistic ``part_paths`` mapping.

    Every part must be stamped with ``blind``, the catalogue's declared blind,
    so a stale part from before a flip is refused.

    Parameters
    ----------
    version : str
        Catalogue version, for error messages.
    part_paths : dict
        ``{statistic: path}`` with statistic in :data:`CANONICAL`. Only present
        statistics are assembled; order is forced to canonical.
    expected : sequence of str, optional
        Statistics that must be present, from the caller's config toggles. A
        typo'd input keyword would otherwise silently drop a statistic.
    blind : str
        The name of the blind ``version`` is declared under.
    xi_cov, pseudo_cl_cov
        Covariance sourcing — see the module docstring.
    """
    if expected is not None:
        unknown = [name for name in expected if name not in CANONICAL]
        if unknown:
            raise ValueError(
                f"expected parts {unknown} are not assemblable statistics; "
                f"valid names are {CANONICAL}"
            )
        missing = [name for name in expected if not part_paths.get(name)]
        if missing:
            raise ValueError(
                f"expected parts {missing} missing from part_paths for {version} "
                f"(got {sorted(part_paths)}); a required statistic would be "
                "silently dropped from the terminal analysis file"
            )
    parts = []
    for name in CANONICAL:
        path = part_paths.get(name)
        if path is None:
            continue
        part = sacc_io.load(path, blind=blind)
        parts.append(_attach_cov(part, name, xi_cov, pseudo_cl_cov))
    if not parts:
        raise ValueError(f"no parts found for {version}: {part_paths}")
    s = sacc_io.save(
        assemble_analysis_sacc(parts), out_path, derived_from=parts, blind=Blind(blind)
    )
    print(f"Assembled {len(parts)} parts -> {out_path}")
    return s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "version",
        help="the catalogue-config entry, e.g. SP_v2.0.1, or 'auto' from --options",
    )
    parser.add_argument(
        "--blind",
        required=True,
        help="the blind every part must carry: its name, record or fetch manifest",
    )
    recipe.add_settings_arguments(parser, options_required=False)
    for name in CANONICAL:
        parser.add_argument(f"--{name.replace('_', '-')}", help=f"{name} part")
    parser.add_argument("--xi-cov", help="OneCovariance ξ± covariance matrix")
    parser.add_argument("--pseudo-cl-cov", help="NaMaster pseudo-Cℓ covariance FITS")
    parser.add_argument("--out", required=True, help="the .sacc to write")
    args = parser.parse_args(argv)
    assemble_sacc(
        version=recipe.version(args),
        part_paths={name: getattr(args, name) for name in CANONICAL},
        out_path=args.out,
        blind=blinding.name_of(fetch.product(args.blind)),
        xi_cov=args.xi_cov,
        pseudo_cl_cov=args.pseudo_cl_cov,
    )


if __name__ == "__main__":
    main()
