#!/usr/bin/env python
"""Accumulate global and optional per-true-z-bin metacalibration sums.

Reads a ShapePipe HDF5 catalogue (``final_cat_{sim}.hdf5``) or a HATS catalogue
directory together with the selection mask config (``--mask-per-image`` for a
catalogue detected on each metacal image), writes per-tile
:class:`sp_validation.response.Sums` for the global sample and the selection it
used, and when
``--z-bin-edges`` is set, matches detections to ``truth.fits`` and writes one
standard :class:`response.Sums` file per bin alongside a YAML match summary.
"""

import argparse
import sys

import yaml

from sp_validation import io
from sp_validation.image_sims import accumulate_simulation
from sp_validation.sample.pipeline import per_image_detection


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalogue", required=True, help="ShapePipe HDF5 file or HATS directory"
    )
    parser.add_argument("--mask", required=True, help="selection mask YAML")
    parser.add_argument(
        "--mask-per-image",
        default=None,
        help="selection mask YAML of a catalogue detected on each metacal image "
        "(it has NGMIX_SLOT); default: --mask",
    )
    parser.add_argument(
        "--selection-out", default=None, help="copy of the selection mask YAML used"
    )
    parser.add_argument(
        "--sums-out", required=True, help="global response_sums_*.npz output"
    )
    parser.add_argument(
        "--truth", default=None, help="truth.fits path (when --z-bin-edges is set)"
    )
    parser.add_argument(
        "--z-bin-edges", type=float, nargs="+", default=None, help="true-z bin edges"
    )
    parser.add_argument("--z-match", default="brightest", help="truth-matching policy")
    parser.add_argument(
        "--max-radius-arcsec", type=float, default=1.0, help="match radius in arcsec"
    )
    parser.add_argument(
        "--skills-glob",
        default=None,
        help="SKiLLS feather glob when truth.fits has SKILLS_INDEX instead of Z_TRUE",
    )
    parser.add_argument(
        "--zbin-out",
        nargs="+",
        default=None,
        help="per-bin response_sums_*_zbinK.npz outputs (one per bin)",
    )
    parser.add_argument(
        "--match-summary-out",
        default=None,
        help="YAML truth-match summary output",
    )
    parser.add_argument(
        "--stars",
        default=None,
        help="simulated stars.fits path for bright-star masking",
    )
    parser.add_argument(
        "--star-mask",
        default="mask4",
        help="bright-star mask preset ('mask4', 'mask124', or 'none')",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mask = args.mask
    if args.mask_per_image:
        with io.Catalogue(args.catalogue) as catalogue:
            if per_image_detection(catalogue.whole.dtype.names):
                mask = args.mask_per_image
    with open(mask) as fh:
        text = fh.read()
    selection = yaml.safe_load(text)
    if args.selection_out:
        with open(args.selection_out, "w") as fh:
            fh.write(text)

    global_sums, bin_sums, summary = accumulate_simulation(
        args.catalogue,
        selection,
        truth_path=args.truth,
        z_bin_edges=args.z_bin_edges,
        z_match=args.z_match,
        max_radius_arcsec=args.max_radius_arcsec,
        skills_glob=args.skills_glob,
        stars_path=args.stars,
        star_mask=args.star_mask,
    )
    global_sums.save(args.sums_out)
    if args.z_bin_edges is not None:
        if not args.zbin_out or not args.match_summary_out:
            raise ValueError(
                "--zbin-out and --match-summary-out are required with --z-bin-edges"
            )
        for b, out_path in zip(sorted(bin_sums), args.zbin_out, strict=True):
            bin_sums[b].save(out_path)
        with open(args.match_summary_out, "w") as fh:
            yaml.safe_dump(summary, fh, sort_keys=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
