"""CLI for the UNIONS 4-rung synthetic-data toolbox.

Subcommands:
  describe   Print the 4-rung contract and dropped-effects table.
  noiseless  Rung 1: build a noiseless theory SACC from a template SACC and
             ``analysis_cosmology.json`` (via ``sp_validation.theory``).
  sky        Generate a tomographic GLASS convergence sky (unconstrained).
  catalogue  Rung 2 (``--source-placement mock``) or Rung 3 (``data``)
             catalogue generator with explicit ``--shape-noise``, ``--shear``,
             and optional per-bin ``--alpha`` / ``--beta`` PSF-leakage injection.
  measure    Measure tomographic xi_pm, pseudo-C_ell, and COSEBIs into SACC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sp_validation import blinding, theory
from sp_validation import sacc_io as sio
from sp_validation.mocks import (
    RUNG_DESCRIPTIONS,
    build_noiseless_sacc,
    chi2_against_theory,
    dropped_effects,
    generate_catalogue,
    measure_catalogue_to_sacc,
)
from sp_validation.mocks.glass import GlassMockConfig
from sp_validation.mocks.painted import generate_lensing_maps


def _scalar_or_list(vals: list[float]) -> float | list[float]:
    return vals[0] if len(vals) == 1 else vals


def main(argv=None) -> int:
    default_cosmo = str(theory.DEFAULT_ANALYSIS_COSMOLOGY_PATH)

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("describe", help="Show the 4-rung ladder and dropped effects")

    p1 = sub.add_parser("noiseless", help="Rung 1: noiseless theory SACC")
    p1.add_argument("--template", required=True, help="Template SACC path")
    p1.add_argument("--output", required=True, help="Output SACC path")
    p1.add_argument(
        "--cosmology",
        default=default_cosmo,
        help="Path to analysis_cosmology.json (default: config/analysis_cosmology.json)",
    )
    p1.add_argument(
        "--statistics",
        nargs="+",
        default=["xi", "pseudo_cl", "cosebis"],
        choices=["xi", "pseudo_cl", "cosebis", "rho_tau"],
    )
    p1.add_argument(
        "--verify", action="store_true", help="Verify chi2 == 0 on read-back"
    )

    psky = sub.add_parser("sky", help="Generate a tomographic GLASS sky")
    psky.add_argument("--nz", required=True)
    psky.add_argument("--output", required=True)
    psky.add_argument("--cache", required=True)
    psky.add_argument("--seed", type=int, required=True)
    psky.add_argument("--cosmology", default=default_cosmo)
    psky.add_argument("--nside", type=int, default=1024)
    psky.add_argument("--lmax", type=int, default=None)
    psky.add_argument("--dx", type=float, default=200.0)
    psky.add_argument("--zmax", type=float, default=3.5)
    psky.add_argument(
        "--shell-transform", choices=["lognormal", "gaussian"], default="lognormal"
    )
    psky.add_argument("--workers", type=int, default=1)

    pcat = sub.add_parser("catalogue", help="Rung 2 (mock) or Rung 3 (data) catalogue")
    pcat.add_argument("--output", required=True)
    pcat.add_argument("--source-placement", choices=["mock", "data"], required=True)
    pcat.add_argument(
        "--shape-noise", choices=["rotated", "drawn", "none"], required=True
    )
    pcat.add_argument("--seed", type=int, required=True)
    pcat.add_argument("--nz", required=True)
    pcat.add_argument("--cache", required=True)
    pcat.add_argument("--cosmology", default=default_cosmo)
    pcat.add_argument("--input-catalogue", default=None)
    pcat.add_argument("--maps", default=None)
    pcat.add_argument("--mask", default=None)
    pcat.add_argument("--n-arcmin2", nargs="+", type=float, default=None)
    pcat.add_argument("--sigma-e", nargs="+", type=float, default=None)
    pcat.add_argument("--bias", nargs="+", type=float, default=[1.0])
    pcat.add_argument("--nside", type=int, default=1024)
    pcat.add_argument("--lmax", type=int, default=None)
    pcat.add_argument("--shear", choices=["gamma", "reduced"], default="gamma")
    pcat.add_argument(
        "--shell-transform", choices=["lognormal", "gaussian"], default="lognormal"
    )
    pcat.add_argument("--tomo-bin-col", default="TOM_BIN_ID")
    pcat.add_argument(
        "--response-path",
        default=None,
        help="Optional response.json for per-bin R_k^-1 R_all recalibration",
    )
    pcat.add_argument("--psf-cols", nargs=2, default=["e1_PSF", "e2_PSF"])
    pcat.add_argument(
        "--alpha",
        nargs="+",
        type=float,
        default=[0.0],
        help="Scalar or per-bin PSF model leakage alpha_b",
    )
    pcat.add_argument(
        "--beta",
        nargs="+",
        type=float,
        default=[0.0],
        help="Scalar or per-bin PSF residual leakage beta_b",
    )
    pcat.add_argument(
        "--psf-residual-cols",
        nargs=2,
        default=None,
        help="Optional catalogue columns (de1, de2) for beta injection",
    )
    pcat.add_argument(
        "--psf-residual-map",
        default=None,
        help="Optional HEALPix (2, npix) RING map (.npz/.fits) for beta injection",
    )
    pcat.add_argument("--workers", type=int, default=1)
    pcat.add_argument("--threads", type=int, default=None)
    pcat.add_argument("--overwrite", action="store_true")

    pmeas = sub.add_parser("measure", help="Measure synthetic catalogue into SACC")
    pmeas.add_argument("--catalogue", required=True)
    pmeas.add_argument("--nz", required=True)
    pmeas.add_argument("--output", required=True)
    pmeas.add_argument("--template-sacc", default=None)
    pmeas.add_argument("--nside-cl", type=int, default=1024)
    pmeas.add_argument("--threads", type=int, default=None)
    pmeas.add_argument("--no-xi", action="store_true")
    pmeas.add_argument("--no-cl", action="store_true")
    pmeas.add_argument("--no-cosebis", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "describe":
        payload = {
            "rungs": RUNG_DESCRIPTIONS,
            "default_cosmology": default_cosmo,
            "example_dropped_effects": {
                "rung2_mock_drawn": dropped_effects(
                    source_placement="mock", shape_noise="drawn"
                ),
                "rung3_data_rotated": dropped_effects(
                    source_placement="data", shape_noise="rotated"
                ),
                "rung4_realsky": dropped_effects(
                    source_placement="data",
                    shape_noise="rotated",
                    conditioning_mode="realsky",
                ),
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "noiseless":
        s = build_noiseless_sacc(
            args.template,
            args.cosmology,
            statistics=args.statistics,
        )
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        sio.save(s, str(out), blind=blinding.NONE)
        report = {"output": str(out), "n_points": len(s.data)}
        if args.verify:
            reloaded = sio.load(str(out), blind="none")
            report["verify"] = chi2_against_theory(reloaded, args.cosmology)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "sky":
        cfg = GlassMockConfig.from_cosmology(
            args.cosmology,
            nside=args.nside,
            harmonic_lmax=2 * args.nside if args.lmax is None else args.lmax,
            seed=args.seed,
            dx=args.dx,
            zmax=args.zmax,
            limber=True,
            nz_path=args.nz,
        )
        meta = generate_lensing_maps(
            cfg,
            args.output,
            args.cache,
            workers=args.workers,
            shell_transform=args.shell_transform,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "catalogue":
        meta = generate_catalogue(
            args.output,
            source_placement=args.source_placement,
            shape_noise=args.shape_noise,
            seed=args.seed,
            nz_path=args.nz,
            cache_dir=args.cache,
            cosmology=args.cosmology,
            input_catalogue=args.input_catalogue,
            maps_dir=args.maps,
            mask_path=args.mask,
            n_arcmin2=args.n_arcmin2,
            sigma_e=args.sigma_e,
            bias=_scalar_or_list(args.bias),
            nside=args.nside,
            lmax=args.lmax,
            shear=args.shear,
            shell_transform=args.shell_transform,
            tomo_bin_col=args.tomo_bin_col,
            response_path=args.response_path,
            psf_cols=tuple(args.psf_cols),
            alpha=_scalar_or_list(args.alpha),
            beta=_scalar_or_list(args.beta),
            psf_residual_cols=None
            if args.psf_residual_cols is None
            else tuple(args.psf_residual_cols),
            psf_residual_map=args.psf_residual_map,
            workers=args.workers,
            nthreads=args.threads,
            overwrite=args.overwrite,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "measure":
        res = measure_catalogue_to_sacc(
            args.catalogue,
            args.nz,
            args.output,
            template_sacc=args.template_sacc,
            nside_cl=args.nside_cl,
            compute_xi=not args.no_xi,
            compute_pseudo_cl=not args.no_cl,
            compute_cosebis=not args.no_cosebis,
            num_threads=args.threads,
        )
        summary = {
            "output_sacc": res.get("output_sacc"),
            "n_points": len(res["sacc"].data),
            "covariance_source": res.get("covariance_source", "diagonal_placeholder"),
            "timings": res["timings"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
