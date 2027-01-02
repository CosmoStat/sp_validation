"""Command-line interface for ``spv-check`` (stdlib-only at import time).

Subcommands:
- ``spv-check tiles RUN_DIR CACHE_DIR`` — reduce each tile/shard once into a
  selection-keyed cache (supports ``--part K/N`` for Slurm arrays).
- ``spv-check page CACHE_DIR -o OUT_DIR`` — aggregate cached shards, calibrate,
  run checks, diff against ``--reference``, and write reports.
- ``spv-check run CATALOG -o OUT_DIR`` (shorthand: ``spv-check CATALOG -o OUT_DIR``)
  — single-command validation for FITS/HDF5/HATS/Parquet/NPZ/``cat_config`` or
  raw survey runs.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from . import PRESETS, resolve_tests
from .config import ValidationConfig, describe_tests_and_presets, load_yaml_overrides
from .slurm import (
    DEFAULT_CPUS,
    DEFAULT_EXCLUDE,
    DEFAULT_MEM,
    DEFAULT_NICE,
    DEFAULT_PARTITION,
    DEFAULT_TIME,
    SlurmSpec,
    submit_slurm,
)

SUBCOMMANDS = frozenset({"tiles", "page", "run"})
_LIST_OR_SPECIAL = frozenset(
    {
        "only",
        "skip",
        "maps",
        "column_map",
        "out_dir",
        "cache_dir",
        "save_sacc",
        "region",
        "scale_cut",
        "cosebis_nmodes_all",
    }
)


def _split_csv(items: list[str] | None) -> tuple[str, ...]:
    return tuple(
        tok.strip() for item in (items or ()) for tok in item.split(",") if tok.strip()
    )


def _parse_kv(items: list[str] | None, flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise SystemExit(f"{flag} expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _default_threads() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 4)


def _add_slurm_args(p: argparse.ArgumentParser) -> None:
    sl = p.add_argument_group("Slurm submission (Candide-safe)")
    for flag, kw in (
        ("--slurm", dict(action="store_true")),
        ("--slurm-dry-run", dict(action="store_true")),
        ("--partition", dict(default=DEFAULT_PARTITION)),
        ("--exclude", dict(default=DEFAULT_EXCLUDE)),
        ("--cpus", dict(type=int, default=DEFAULT_CPUS)),
        ("--mem", dict(default=DEFAULT_MEM)),
        ("--time", dict(default=DEFAULT_TIME)),
        ("--nice", dict(type=int, default=DEFAULT_NICE)),
        ("--job-name", {}),
        ("--container", {}),
        ("--log-dir", {}),
        ("--binds", {}),
        ("--allow-large", dict(action="store_true")),
        ("--slurm-extra", dict(action="append")),
    ):
        sl.add_argument(flag, **kw)


def _add_validation_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-o", "--out", "--out-dir", dest="out_dir", required=True)
    for flag, kw in (
        ("--label", {}),
        ("--preset", dict(choices=sorted(PRESETS), default="default")),
        ("--bmodes", dict(dest="include_bmodes", action="store_true")),
        ("--only", dict(action="append")),
        ("--skip", dict(action="append")),
        (
            "--reference",
            dict(help="Earlier summary.json (spv-check or Shapes) for comparison."),
        ),
        ("--config", dict(dest="config_yaml")),
        ("--skip-existing", dict(action="store_true")),
    ):
        p.add_argument(flag, **kw)

    inp = p.add_argument_group("Inputs & filters")
    inp.add_argument("--stars", "--psf", dest="stars")
    for flag, kw in (
        ("--randoms", {}),
        ("--mask", {}),
        ("--nz", dict(dest="nz_path")),
        ("--maps", dict(action="append", metavar="NAME=PATH")),
        ("--cat-config", {}),
        ("--selection-config", {}),
        ("--star-light", {}),
        ("--tiles", dict(dest="tiles_file")),
        ("--cache-dir", dict(help="Selection-keyed shard cache directory.")),
        ("--col-map", dict(action="append", metavar="V2=RAW")),
        ("--r-limit", dict(type=float)),
        ("--filter", dict(dest="filter_expr")),
        ("--region", dict(nargs=4, type=float, metavar=("RA0", "RA1", "DEC0", "DEC1"))),
        ("--max-rows", dict(type=int)),
    ):
        inp.add_argument(flag, **kw)
    tomo = inp.add_mutually_exclusive_group()
    tomo.add_argument(
        "--tomography", "--tomo", dest="tomography", action="store_true", default=None
    )
    tomo.add_argument("--no-tomography", dest="tomography", action="store_false")

    bl = p.add_argument_group("Blinding & SACC")
    for flag, kw in (
        ("--unblinded-published", dict(action="store_true")),
        ("--mock", dict(dest="is_mock", action="store_true")),
        ("--blind", {}),
        ("--save-sacc", {}),
    ):
        bl.add_argument(flag, **kw)

    est = p.add_argument_group("Estimator & runtime")
    est.add_argument("-j", "--threads", type=int, default=_default_threads())
    for flag, kw in (
        ("--npatch", dict(type=int, default=100)),
        ("--bmodes-cov", dict(choices=("auto", "jackknife", "shot"), default="auto")),
        ("--psf-cov", dict(choices=("auto", "th", "jk"), default="auto")),
        ("--theta-min", dict(type=float, default=1.0)),
        ("--theta-max", dict(type=float, default=250.0)),
        ("--nbins", dict(type=int, default=20)),
        ("--theta-min-int", dict(type=float, default=0.08)),
        ("--theta-max-int", dict(type=float, default=300.0)),
        ("--nbins-int", dict(type=int, default=360)),
        (
            "--scale-cut",
            dict(nargs=2, type=float, default=(12.0, 83.0), metavar=("MIN", "MAX")),
        ),
        ("--nmodes", dict(type=int, default=6)),
        ("--lmax", dict(type=int, default=2048)),
        ("--nrot", dict(type=int, default=20)),
        ("--cl-mode", dict(choices=("catalog", "map"), default="catalog")),
        ("--nside", dict(type=int, default=1024)),
        ("--close-pair-arcsec", dict(type=float, default=5.0)),
        ("--no-figure", dict(action="store_true")),
        ("--no-mcal-2pt", dict(action="store_true")),
        ("--fail-on-red", dict(action="store_true")),
    ):
        est.add_argument(flag, **kw)
    _add_slurm_args(p)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spv-check",
        description="Unified weak-lensing validation CLI (strictly blinded by default).",
    )
    p.add_argument(
        "--list-tests", action="store_true", help="List tests and presets, then exit."
    )
    sub = p.add_subparsers(dest="command")

    pt = sub.add_parser(
        "tiles",
        help="Reduce raw ShapePipe tiles/shards once into a selection-keyed cache.",
    )
    pt.add_argument("run_dir")
    pt.add_argument("cache_dir")
    for flag, kw in (
        ("--selection-config", {}),
        ("--star-light", {}),
        ("--tiles", dict(dest="tiles_file")),
        ("--r-limit", dict(type=float, default=24.5)),
        ("--part", dict(help="Array slice K/N (0-indexed).")),
    ):
        pt.add_argument(flag, **kw)
    pt.add_argument("-j", "--threads", type=int, default=_default_threads())
    _add_slurm_args(pt)

    pp = sub.add_parser(
        "page", help="Aggregate cached shards, calibrate, run checks, and report."
    )
    pp.add_argument("catalog", help="Shard cache directory from 'spv-check tiles'.")
    _add_validation_args(pp)

    pr = sub.add_parser(
        "run", help="Validate a single catalogue or survey run in one command."
    )
    pr.add_argument(
        "catalog",
        help="Catalogue path (FITS/HDF5/HATS/Parquet/NPZ/survey dir) or cat_config version.",
    )
    _add_validation_args(pr)
    return p


def _normalize_argv(raw_argv: list[str]) -> list[str]:
    if (
        not raw_argv
        or raw_argv[0] in SUBCOMMANDS
        or raw_argv[0] in ("-h", "--help", "--list-tests")
    ):
        return raw_argv
    return ["run", *raw_argv]


def _build_config(args: argparse.Namespace) -> ValidationConfig:
    ov = load_yaml_overrides(args.config_yaml) if args.config_yaml else {}
    kw: dict[str, Any] = {}
    for f in fields(ValidationConfig):
        if f.name in _LIST_OR_SPECIAL:
            continue
        cli_v = getattr(args, f.name)
        if isinstance(f.default, bool):
            kw[f.name] = bool(cli_v or ov.get(f.name, False))
        elif f.name == "tomography":
            kw[f.name] = cli_v if cli_v is not None else ov.get(f.name)
        else:
            kw[f.name] = (
                cli_v
                if (cli_v is not None and cli_v != f.default)
                else ov.get(f.name, cli_v)
            )

    sc = (
        tuple(args.scale_cut)
        if tuple(args.scale_cut) != (12.0, 83.0)
        else tuple(ov.get("scale_cut", (12.0, 83.0)))
    )
    kw.update(
        out_dir=Path(args.out_dir),
        only=_split_csv(args.only) or tuple(ov.get("only", ())),
        skip=_split_csv(args.skip) or tuple(ov.get("skip", ())),
        maps={**(ov.get("maps") or {}), **_parse_kv(args.maps, "--maps")},
        column_map={
            **(ov.get("column_map") or {}),
            **_parse_kv(args.col_map, "--col-map"),
        },
        region=tuple(args.region)
        if args.region is not None
        else (tuple(ov["region"]) if "region" in ov else None),
        scale_cut=(float(sc[0]), float(sc[1])),
        cache_dir=Path(args.cache_dir or ov["cache_dir"])
        if (args.cache_dir or ov.get("cache_dir"))
        else None,
        save_sacc=Path(args.save_sacc or ov["save_sacc"])
        if (args.save_sacc or ov.get("save_sacc"))
        else None,
    )
    resolve_tests(
        kw["preset"],
        kw["only"] or None,
        kw["skip"] or None,
        include_bmodes=kw["include_bmodes"],
    )
    return ValidationConfig(**kw)


def _submit_from_args(
    args: argparse.Namespace, norm_argv: list[str], out_dir: Path, label: str
) -> int:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label)[:32]
    submit_slurm(
        SlurmSpec(
            out_dir=out_dir,
            job_name=args.job_name or f"spv-check-{safe}",
            partition=args.partition,
            exclude=args.exclude,
            cpus=args.cpus,
            mem=args.mem,
            time_limit=args.time,
            nice=args.nice,
            container_image=args.container,
            log_dir=Path(args.log_dir) if args.log_dir else None,
            binds=tuple(b.strip() for b in args.binds.split(",") if b.strip())
            if args.binds
            else None,
            allow_large=args.allow_large,
            extra_sbatch=tuple(args.slurm_extra or ()),
        ),
        norm_argv,
        dry_run=args.slurm_dry_run,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    norm_argv = _normalize_argv(list(sys.argv[1:] if argv is None else argv))
    parser = build_parser()
    args = parser.parse_args(norm_argv)
    if args.list_tests:
        print(describe_tests_and_presets())
        return 0
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "tiles":
        cache_dir = Path(args.cache_dir)
        if args.slurm or args.slurm_dry_run:
            return _submit_from_args(
                args, norm_argv, cache_dir, f"tiles-{Path(args.run_dir).name}"
            )
        from .shards import extract_tiles

        st = extract_tiles(
            args.run_dir,
            cache_dir,
            selection_config=args.selection_config,
            star_light=args.star_light,
            tiles_file=args.tiles_file,
            r_limit=float(args.r_limit),
            threads=int(args.threads),
            part=args.part,
        )
        print(
            f"Cached {st['n_tiles']} tiles across {st['n_shards']} shards (extracted={st['n_extracted']}, reused={st['n_cached']}) in {st['cache_dir']} [key={st['selection_fingerprint']}]"
        )
        return 0
    cfg = _build_config(args)
    if args.slurm or args.slurm_dry_run:
        return _submit_from_args(args, norm_argv, cfg.out_dir, cfg.resolved_label())
    from .runner import run_validation

    record = run_validation(cfg, print_summary=True)
    return 2 if (args.fail_on_red and record["overall_status"] == "fail") else 0


if __name__ == "__main__":
    raise SystemExit(main())
