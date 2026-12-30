"""Thin five-band image-simulation bridge invoking ``narcissus.images.five_band``.

Narcissus owns all forward modeling (SKiLLS + COSMOS2020+CANDELS deep counts
and five-band colors, Milky Way dust, bulge+disk morphology, chromatic MegaCam
r PSF with chip g_psf dilution, smooth PSF wings, delivered CFIS r exposures
with cosmic rays and 1/rms^2 weights, offline bright stars, u/g/i/z donor
coadds with lanczos=False and HscCoaddPsf.entry_weight, rotated HSC g+z PSF
archives, and simulated Gaia catalogues).

Usage::

    python -m sp_validation.image_sims.generate generate_config.yaml [-j N] \\
        [--pairs 00 01]
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def load_donors(path: str | Path | None) -> dict[str, dict[str, str]]:
    """Read a ``donors.csv`` mapping ``pair -> row`` (returns ``{}`` when absent)."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    with p.open(newline="") as fh:
        return {row["pair"]: row for row in csv.DictReader(fh)}


def discover_pairs(set_dir: Path, pairs: list[str] | None = None) -> list[str]:
    """Return requested pair IDs, or every ``blocks/<pair>.json`` in ``set_dir``."""
    if pairs:
        return [str(p) for p in pairs]
    found = sorted(p.stem for p in (set_dir / "blocks").glob("*.json"))
    if not found:
        raise FileNotFoundError(f"No block JSON files found under {set_dir / 'blocks'}")
    return found


def _resolve_shapepipe_commit() -> str:
    """Return git HEAD of the loaded ``shapepipe`` checkout, or ``''`` if unavailable."""
    try:
        import shapepipe

        pkg = Path(shapepipe.__file__).resolve().parent
        for root in (pkg.parent, pkg.parent.parent):
            if (root / ".git").exists():
                return subprocess.check_output(
                    ["git", "-C", str(root), "rev-parse", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
    except Exception:
        pass
    return ""


def _sync_images(work_dir: Path, dest_dir: Path, drawn_arms: list[str]) -> None:
    """Sync rendered arm directories and metadata from node scratch, preserving hard links."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    arm_paths = [str(work_dir / arm) for arm in drawn_arms if (work_dir / arm).exists()]
    if arm_paths:
        subprocess.run(["rsync", "-aH", *arm_paths, f"{dest_dir}/"], check=True)
    extras = [
        str(work_dir / name)
        for name in ("truepsf", "arms.txt")
        if (work_dir / name).exists()
    ]
    if extras:
        subprocess.run(["rsync", "-a", *extras, f"{dest_dir}/"], check=True)


def run_pair(
    cfg: dict[str, Any],
    pair: str,
    *,
    bg: str | None = None,
    donors: dict[str, dict[str, str]] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Draw one image-simulation pair (synthetic sky or real-sky Balrog ``bg='real'``)."""
    mode_bg = str(bg if bg is not None else cfg.get("bg", "synthetic"))
    if mode_bg not in ("synthetic", "real", "twin"):
        raise ValueError(f"bg must be 'synthetic', 'real', or 'twin', got {mode_bg!r}")

    set_dir = Path(cfg["set_dir"]).resolve()
    block_path = set_dir / "blocks" / f"{pair}.json"
    if not block_path.is_file():
        raise FileNotFoundError(f"Block config not found: {block_path}")

    scratch_root = cfg.get("work_dir")
    work_dir: Path | None = None
    if scratch_root:
        work_dir = Path(os.path.expandvars(str(scratch_root))) / f"draw-{pair}"
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if mode_bg == "real":
            from .balrog import draw_real_sky_block

            for key in ("real_dir", "uninjected", "gaia_cat", "dust_map"):
                if not cfg.get(key):
                    raise ValueError(f"bg='real' requires {key}")
            result = draw_real_sky_block(
                block_path,
                set_dir,
                pair,
                real_dir=cfg["real_dir"],
                uninjected=str(cfg["uninjected"]).replace("{pair}", pair),
                dust_map=cfg["dust_map"],
                kit_dir=cfg.get("kit_dir"),
                arms=cfg.get("arms"),
                bands=list(cfg.get("bands", ("u", "g", "i", "z", "z2"))),
                shear_amplitude=float(cfg.get("shear_amplitude", 0.025)),
                spacing_arcsec=float(cfg.get("balrog_spacing_arcsec", 18.0)),
                jitter_arcsec=float(cfg.get("balrog_jitter_arcsec", 4.0)),
                mag_range=tuple(cfg.get("balrog_mag_range", (19.0, 25.0))),
                bulge_disk=bool(cfg.get("bulge_disk", True)),
                achromatic=bool(cfg.get("achromatic", False)),
                gaia_cat=cfg["gaia_cat"],
                swarp=str(cfg.get("swarp", "")),
                workers=workers,
                work_dir=work_dir,
                overwrite=not bool(cfg.get("reuse_truth", False)),
            )
        elif mode_bg == "twin":
            from .balrog import draw_twin_sky_block

            for key in ("real_dir", "dust_map"):
                if not cfg.get(key):
                    raise ValueError(f"bg='twin' requires {key}")
            result = draw_twin_sky_block(
                block_path,
                set_dir,
                pair,
                real_dir=cfg["real_dir"],
                dust_map=cfg["dust_map"],
                donor_catalogue=cfg.get("donor_catalogue"),
                truth_source=cfg.get("truth_source"),
                kit_dir=cfg.get("kit_dir"),
                delivered=cfg.get("delivered", ""),
                arms=cfg.get("arms"),
                bands=list(cfg.get("bands", ("u", "g", "i", "z", "z2"))),
                psf_dir=cfg.get("psf_dir"),
                stack5_from_data=bool(cfg.get("stack5_from_data", True)),
                shear_amplitude=float(cfg.get("shear_amplitude", 0.025)),
                spacing_arcsec=float(cfg.get("balrog_spacing_arcsec", 18.0)),
                jitter_arcsec=float(cfg.get("balrog_jitter_arcsec", 4.0)),
                mag_range=tuple(cfg.get("balrog_mag_range", (19.0, 25.0))),
                bulge_disk=bool(cfg.get("bulge_disk", True)),
                bright_stars=bool(cfg.get("bright_stars", True)),
                achromatic=bool(cfg.get("achromatic", False)),
                gaia_cat=cfg.get("gaia_cat"),
                swarp=str(cfg.get("swarp", "")),
                workers=workers,
                work_dir=work_dir,
                overwrite=not bool(cfg.get("reuse_truth", False)),
            )
        else:
            from narcissus.images.five_band import draw_five_band_block

            donor_map = donors if donors is not None else load_donors(
                cfg.get("donors_csv") or (set_dir / "donors.csv")
            )
            donor_row = donor_map.get(pair, {})
            donor_cat = cfg.get("donor_catalogue") or donor_row.get("cat_path")
            for key in ("dust_map", "real_dir"):
                if not cfg.get(key):
                    raise ValueError(f"bg='synthetic' requires {key}")
            if not os.environ.get("SHAPEPIPE_COMMIT"):
                os.environ["SHAPEPIPE_COMMIT"] = _resolve_shapepipe_commit()

            draw_kwargs: dict[str, Any] = dict(
                prior_path=cfg["residual_prior"],
                dust_map=cfg["dust_map"],
                real_dir=cfg["real_dir"],
                donor_catalogue=donor_cat,
                kit_dir=cfg.get("kit_dir"),
                counts=cfg.get("counts"),
                no_counts=bool(cfg.get("no_counts", False)),
                colors=cfg.get("colors"),
                bulge_disk=bool(cfg.get("bulge_disk", True)),
                mode=str(cfg.get("mode", "shears")),
                arms=cfg.get("arms"),
                delivered=cfg.get("delivered", ""),
                smooth_wings=bool(cfg.get("smooth_wings", True)),
                gaia_cat=cfg.get("gaia_cat"),
                bright_stars=bool(cfg.get("bright_stars", True)),
                achromatic=bool(cfg.get("achromatic", False)),
                single_component=bool(cfg.get("single_component", False)),
                swarp=str(cfg.get("swarp", "")),
                workers=workers,
                work_dir=work_dir,
                val_stars_path=cfg.get("val_stars_path"),
                overwrite=not bool(cfg.get("reuse_truth", False)),
            )
            for opt in (
                "lanczos",
                "brighter_fatter_slope",
                "sky_slope",
                "satellite_trail_rate",
                "serial_cti",
                "untrimmed",
                "gaia_bprp_noise",
                "position_errors",
                "color_law_shift",
                "psf_errors",
                "zp_scatter",
                "star_light",
                "binaries",
                "match_real_morphology",
            ):
                if opt in cfg:
                    draw_kwargs[opt] = cfg[opt]
            result = draw_five_band_block(
                block_path,
                set_dir,
                pair,
                **draw_kwargs,
            )
        if work_dir is not None:
            dest_dir = set_dir / "images" / pair
            _sync_images(work_dir, dest_dir, result["arms"])
            result["images_dir"] = dest_dir
        return result
    finally:
        if work_dir is not None and work_dir.exists() and not cfg.get("keep_work_dir"):
            shutil.rmtree(work_dir, ignore_errors=True)


def run(
    cfg: dict[str, Any],
    *,
    pairs: list[str] | None = None,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Draw all requested pairs (and optional set-level Gaia files) for ``cfg``."""
    from narcissus.survey.surveys.stars import write_gaia_dr4_from_truth, write_gaia_from_truth

    set_dir = Path(cfg["set_dir"]).resolve()
    donors = load_donors(cfg.get("donors_csv") or (set_dir / "donors.csv"))
    pair_ids = discover_pairs(set_dir, pairs or cfg.get("pairs"))
    results = [run_pair(cfg, pair, donors=donors, workers=workers) for pair in pair_ids]
    if cfg.get("write_set_gaia", False):
        truth_paths = sorted((set_dir / "truth").glob("*.npz"))
        bright_dir = set_dir / "bright_stars"
        bright_paths = sorted(bright_dir.glob("*.npz")) if bright_dir.is_dir() else []
        seed = int(cfg.get("gaia_seed", 0))
        bprp_noise = bool(cfg.get("gaia_bprp_noise", True))
        write_gaia_from_truth(
            truth_paths,
            set_dir,
            seed=seed,
            bright_stars_paths=bright_paths or None,
            bprp_noise=bprp_noise,
        )
        write_gaia_dr4_from_truth(
            truth_paths,
            set_dir / "gaia_dr4.h5",
            seed=seed,
            bright_stars_paths=bright_paths or None,
            bprp_noise=bprp_noise,
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML config for five-band drawing")
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help="Worker processes (default: SLURM_CPUS_PER_TASK or CPU count)",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Draw only these pair IDs (e.g. 00 01)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text()) or {}
    workers = args.workers
    if workers is None:
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    run(cfg, pairs=args.pairs, workers=workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
