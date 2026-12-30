#!/usr/bin/env python
"""Multiplicative and additive shear bias of UNIONS image simulations.

Delegates directly to :func:`sp_validation.image_sims.score.score_runs`,
carrying the full five-band scoring pipeline (0.5° × 0.5° tile clip,
``R_across / (1 + g²)``, star-body cut ``MASK_NATIVE & 2 == 0``,
``NGMIX_SNR_R`` where ``z`` is fitted, delete-one-pair and delete-one-5'-cell
jackknife errors, splits by magnitude/redshift/S/N/depth, and paired
``--against`` differences).
"""

import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from sp_validation.image_sims import score as im_score


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set", dest="set_dir", required=True, help="Simulation set directory"
    )
    parser.add_argument(
        "--run", required=True, help="Run directory or name under SET/runs/"
    )
    parser.add_argument(
        "--against", default=None, help="Optional second run for paired differences"
    )
    parser.add_argument("--by", choices=[*im_score.BINS, "depth"], default="photoz")
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--tiles", nargs="+", default=None)
    parser.add_argument("--mask", required=True, help="Selection mask YAML")
    parser.add_argument("--z-bin-edges", type=float, nargs="+", default=None)
    parser.add_argument("--z-match", default="brightest")
    parser.add_argument("--shear-amplitude", type=float, default=im_score.G_DEFAULT)
    parser.add_argument("--star-mask", default="mask4")
    parser.add_argument(
        "--no-star-light",
        dest="star_light",
        action="store_const",
        const=False,
        default=None,
        help='Disable 4.5" MASK_STAR_LIGHT cut around simulated 14 < G < 19.5 Gaia stars',
    )
    parser.add_argument(
        "--r-limit",
        type=im_score._parse_r_limit,
        default=im_score.R_LIMIT_DEFAULT,
        help=f"Per-branch r-band magnitude limit (default: {im_score.R_LIMIT_DEFAULT}; 'none' for all)",
    )
    parser.add_argument(
        "--no-r-limit",
        dest="r_limit",
        action="store_const",
        const=None,
        help="Score all magnitudes without the survey r < 24.5 cut",
    )
    parser.add_argument(
        "--no-response-cells",
        dest="response_cells",
        action="store_false",
        default=True,
        help="Use one global response instead of the 32 joint-PSF/g-share/z-fitted response cells",
    )
    parser.add_argument(
        "--matched-only",
        action="store_true",
        help="Score only detections matched to injected truth galaxies (real-sky Balrog)",
    )
    parser.add_argument(
        "--uninjected-dir",
        default=None,
        help="Uninjected baseline run directory; excludes injected positions within --exclude-radius of existing detections",
    )
    parser.add_argument(
        "--exclude-radius",
        type=float,
        default=1.5,
        help="Exclusion radius [arcsec] around uninjected detections when --uninjected-dir is used (default: 1.5)",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
    )
    parser.add_argument("--json", default=None, help="Output score.json path")
    parser.add_argument("--text", default=None, help="Output score.txt path")
    parser.add_argument("-o", "--output", required=True, help="Output results YAML")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs = [args.run] + ([args.against] if args.against else [])
    im_score.score_runs(
        args.set_dir,
        runs,
        by=args.by,
        tiles=args.tiles,
        pairs=args.pairs,
        g_in=args.shear_amplitude,
        mask_config=args.mask,
        z_bin_edges=args.z_bin_edges,
        z_match=args.z_match,
        star_mask=args.star_mask,
        star_light=args.star_light,
        r_limit=args.r_limit,
        response_cells=args.response_cells,
        matched_only=args.matched_only,
        uninjected_dir=args.uninjected_dir,
        exclude_radius_arcsec=args.exclude_radius,
        workers=args.workers,
        json_out=args.json,
        yaml_out=args.output,
        text_out=args.text,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
