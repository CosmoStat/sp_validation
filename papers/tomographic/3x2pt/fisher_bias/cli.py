"""Command-line interface for the UNIONS 3x2pt Fisher bias desk calculator.

Examples
--------
Score a per-bin multiplicative shear-bias shift in harmonic space::

    python -m fisher_bias.cli shift \\
        --recipe ../config/unions_v2_lsx.yaml \\
        --sacc /mnt/cail/unions-kit/04-3x2pt-real-sys/fir-3x2pt-chains-mocks/catalogue.sacc \\
        --m -0.0469,-0.0375,-0.0492,-0.0502

Print per-nuisance linear response table (dS8/dnu, dOmega_m/dnu)::

    python -m fisher_bias.cli response \\
        --recipe ../config/unions_v2_lsx.yaml \\
        --sacc /mnt/cail/unions-kit/04-3x2pt-real-sys/fir-3x2pt-chains-mocks/catalogue.sacc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sp_validation import sacc_io

from .calculator import (
    FAMILIES,
    FisherBiasCalculator,
    build_real_space_sacc,
    load_survey,
)


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_kv(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _make_calculator(args: argparse.Namespace) -> FisherBiasCalculator:
    sacc_obj = None
    if args.sacc:
        sacc_obj = sacc_io.load(args.sacc, blind="none")
    sv = load_survey(
        args.recipe,
        nz=args.nz,
        survey=args.survey,
        sacc_for_nz=sacc_obj if args.nz is None else None,
        offline=True,
    )
    if sacc_obj is None:
        if args.space != "real":
            raise SystemExit("--sacc is required when --space=harmonic")
        sacc_obj = build_real_space_sacc(sv, lmax=args.lmax)
    families = tuple(x.strip() for x in args.families.split(",") if x.strip())
    return FisherBiasCalculator(
        sv,
        sacc_obj,
        cut=args.cut,
        families=families,
        space=args.space,
        xi_operator=args.xi_operator,
        xi_lmax=args.lmax,
    )


def _normalize_negative_value_args(argv: list[str]) -> list[str]:
    """Rewrite ``--opt -0.02,-0.02`` to ``--opt=-0.02,-0.02`` for numeric-list
    flags so argparse does not mistake negative values for option switches."""
    numeric_flags = {"--m", "--dz-source", "--dz-lens"}
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in numeric_flags and i + 1 < len(argv) and argv[i + 1].startswith("-"):
            out.append(f"{tok}={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv: list[str] | None = None) -> None:
    import sys

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="fisher_bias",
        description="CLOE-JAX linear-response systematic-to-cosmology desk calculator.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--recipe", type=Path, required=True, help="Survey YAML recipe.")
        p.add_argument("--sacc", type=Path, default=None, help="Baseline SACC path.")
        p.add_argument("--nz", type=Path, default=None, help="Source n(z) override.")
        p.add_argument(
            "--survey", type=Path, default=None, help="survey_tomo.json override."
        )
        p.add_argument("--space", choices=("harmonic", "real"), default="harmonic")
        p.add_argument("--cut", default="first", help="Scale cut name from recipe.")
        p.add_argument("--families", default=",".join(FAMILIES))
        p.add_argument(
            "--xi-operator", choices=("angular", "hankel", "points"), default="angular"
        )
        p.add_argument("--lmax", type=int, default=None)
        p.add_argument("--out", type=Path, default=None, help="Write JSON output here.")

    p_shift = sub.add_parser(
        "shift", help="Compute (Delta S8, Delta Omega_m) for a perturbation."
    )
    _add_common(p_shift)
    p_shift.add_argument(
        "--m",
        default=None,
        help="Source m shift(s): scalar or comma-separated per bin.",
    )
    p_shift.add_argument("--dz-source", default=None, help="Source delta_z_L shift(s).")
    p_shift.add_argument("--dz-lens", default=None, help="Lens delta_z_G shift(s).")
    p_shift.add_argument(
        "--param",
        action="append",
        help="Arbitrary nuisance shift key=val (repeatable).",
    )
    p_shift.add_argument(
        "--prior-shift",
        action="append",
        help="Gaussian prior mean shift key=val (repeatable).",
    )
    p_shift.add_argument(
        "--perturbed-sacc", type=Path, default=None, help="Perturbed SACC file."
    )
    p_shift.add_argument(
        "--delta-d",
        type=Path,
        default=None,
        help=".npy file holding cut delta_d vector.",
    )
    p_shift.add_argument("--label", default="", help="Optional label for the result.")

    p_resp = sub.add_parser("response", help="Print per-nuisance sensitivity table.")
    _add_common(p_resp)
    p_resp.add_argument(
        "--mode", choices=("data_shift", "prior_shift"), default="data_shift"
    )
    p_resp.add_argument(
        "--params", default=None, help="Comma-separated parameter names."
    )

    args = ap.parse_args(_normalize_negative_value_args(raw_argv))
    calc = _make_calculator(args)

    if args.cmd == "response":
        params = [x.strip() for x in args.params.split(",")] if args.params else None
        table = calc.response_table(params, mode=args.mode)
        payload = {
            "space": calc.space,
            "cut": calc.cut,
            "families": list(calc.families),
            "fisher_sigma": calc.fisher_sigma,
            "build_seconds": round(calc.build_seconds, 3),
            "mode": args.mode,
            "response": table,
        }
        text = json.dumps(payload, indent=2)
        if args.out:
            args.out.write_text(text)
        else:
            print(text)
        return

    # shift command
    if args.perturbed_sacc is not None:
        pert = sacc_io.load(args.perturbed_sacc, blind="none")
        res = calc.bias_from_sacc(pert, label=args.label or args.perturbed_sacc.name)
    elif args.delta_d is not None:
        dd = np.load(args.delta_d)
        res = calc.bias_from_delta_d(dd, label=args.label or args.delta_d.name)
    elif args.prior_shift:
        res = calc.bias_from_prior_shift(
            _parse_kv(args.prior_shift), label=args.label or "prior_shift"
        )
    else:
        shifts = _parse_kv(args.param)
        if args.m is not None:
            vals = _parse_float_list(args.m)
            if len(vals) == 1:
                shifts["m"] = vals[0]
            else:
                for i, v in enumerate(vals):
                    shifts[f"m_{i}"] = v
        if args.dz_source is not None:
            vals = _parse_float_list(args.dz_source)
            if len(vals) == 1:
                shifts["delta_z_L"] = vals[0]
            else:
                for i, v in enumerate(vals):
                    shifts[f"delta_z_L_{i}"] = v
        if args.dz_lens is not None:
            vals = _parse_float_list(args.dz_lens)
            if len(vals) == 1:
                shifts["delta_z_G"] = vals[0]
            else:
                for i, v in enumerate(vals):
                    shifts[f"delta_z_G_{i}"] = v
        if not shifts:
            raise SystemExit(
                "Specify at least one perturbation: --m, --dz-source, --dz-lens, "
                "--param, --prior-shift, --perturbed-sacc, or --delta-d"
            )
        res = calc.bias_from_nuisance(shifts, label=args.label or "nuisance_shift")

    payload = res.to_dict()
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
