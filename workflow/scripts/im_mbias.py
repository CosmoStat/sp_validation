#!/usr/bin/env python
"""Multiplicative and additive shear bias of the image simulations.

For every shear component the manifest pairs a ``+g`` and a ``-g`` simulation;
their per-tile response sums (left by ``im_calibrate.py``) give ``m`` and ``c``
(``response.shear_bias``), and deleting each tile from every simulation at once
gives their covariance (``response.shear_bias_jackknife``). When per-true-z-bin
sums are provided, repeats the exact same estimator and tile jackknife per
true-redshift bin under the shared ``weight_table``.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import yaml

from sp_validation import container, data_roots, response


def git(repo, *args):
    """A git fact of ``repo``, or ``None`` if it is not a checkout."""
    if not repo:
        return None
    try:
        return subprocess.run(
            ["git", "-C", repo, *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def image_revision():
    """``org.opencontainers.image.revision`` of the mounted image."""
    labels_path = "/.singularity.d/labels.json"
    if os.path.isfile(labels_path):
        try:
            with open(labels_path) as fh:
                rev = json.load(fh).get("org.opencontainers.image.revision")
            if rev:
                return str(rev)
        except (OSError, ValueError):
            pass
    path = os.environ.get("APPTAINER_CONTAINER")
    if not path or not os.path.isfile(path):
        return None
    return container.image_revision(path)


def repository(repo):
    if not repo:
        return None
    return {
        "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "commit": git(repo, "rev-parse", "HEAD"),
    }


def _measure_pairs(pairs, g_in, table, estimator, across):
    how = dict(response=estimator, across=across)
    values = response.shear_bias(pairs, g_in, table, **how)
    tiles, _, covariance = response.shear_bias_jackknife(pairs, g_in, table, **how)
    errors = np.sqrt(np.diag(covariance))
    out = {key: float(value) for key, value in values.items()}
    out.update({f"{key}_err": float(e) for key, e in zip(values, errors, strict=True)})
    out["mc_covariance"] = covariance.tolist()
    out["covariance_order"] = list(values)
    return out, tiles


def _parse_kv(entries, flag):
    parsed = {}
    for item in entries:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"{flag}: expected KEY=PATH, got {item!r}")
        parsed[key] = value
    return parsed


def _parse_zbin_sums(entries):
    parsed = {}
    for item in entries:
        key, sep, path = item.partition("=")
        base, sep2, bin_str = key.partition(":")
        if not sep or not sep2:
            raise ValueError(f"--zbin-sums: expected BRANCH:BIN=PATH, got {item!r}")
        parsed.setdefault(base, {})[int(bin_str)] = path
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="manifest.yaml path")
    parser.add_argument("--mask", required=True, help="selection mask YAML")
    parser.add_argument(
        "--response-estimator",
        choices=response.RESPONSE_ESTIMATORS,
        help="calibration response (default: the mask's metacal.response_estimator)",
    )
    parser.add_argument(
        "--sums",
        required=True,
        action="append",
        help="global response sums as BRANCH=PATH (repeatable)",
    )
    parser.add_argument(
        "--zbin-sums",
        action="append",
        default=[],
        help="per-bin response sums as BRANCH:BIN=PATH (repeatable)",
    )
    parser.add_argument(
        "--match-summary",
        action="append",
        default=[],
        help="per-branch truth match YAML as BRANCH=PATH (repeatable)",
    )
    parser.add_argument(
        "--weight-table",
        required=True,
        help="DES weights path/vos: URI, 'self', or 'unit'; score weights "
        "always take the table their mask names",
    )
    parser.add_argument("--des-min-count", type=int, default=3)
    parser.add_argument("-o", "--output", required=True, help="results YAML path")
    parser.add_argument("--sif", default=None)
    parser.add_argument("--shapepipe-repo", default=None)
    parser.add_argument("--sp-validation-repo", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sums_map = _parse_kv(args.sums, "--sums")
    zbin_sums = _parse_zbin_sums(args.zbin_sums) if args.zbin_sums else None
    match_summaries = (
        _parse_kv(args.match_summary, "--match-summary") if args.match_summary else None
    )

    with open(args.manifest, "rb") as fh:
        text = fh.read()
    manifest = yaml.safe_load(text)

    with open(args.mask) as fh:
        mask_config = yaml.safe_load(fh)
    estimator = args.response_estimator or response._check_estimator(
        mask_config.get("metacal", {}).get("response_estimator", "joint")
    )

    pairs = {
        p["component"]: (
            response.Sums.load(sums_map[p["plus"]]),
            response.Sums.load(sums_map[p["minus"]]),
        )
        for p in manifest["pairs"]
    }
    choice = args.weight_table
    # Shapes weighted by their own ellipticity come with their table, and bend at
    # the simulations' shear.
    metacal = mask_config.get("metacal", {})
    across = metacal.get("weight_scheme") == "score"
    if across:
        choice = metacal["weight_table"]
        table = response.Weighting.from_config(metacal).fixed
    elif choice == "self":
        table = response.refit(args.des_min_count)
    elif choice == "unit":
        table = response.unit_table(next(iter(pairs.values()))[0].edges)
    else:
        table = response.read_table(data_roots.local(choice))

    g_in = manifest["shear_amplitude"]
    results, tiles = _measure_pairs(pairs, g_in, table, estimator, across)
    results.update(
        jackknife_tiles=[str(t) for t in tiles],
        weight_table=choice,
        response_estimator=estimator,
        response_across_shear=across,
        shear_amplitude=g_in,
        provenance={
            "manifest_sha256": hashlib.sha256(text).hexdigest(),
            "sp_validation": repository(args.sp_validation_repo),
            "shapepipe": repository(args.shapepipe_repo),
            "container": {"sif": args.sif, "ghcr_revision": image_revision()},
        },
    )

    if zbin_sums:
        summaries = {}
        for base, path in match_summaries.items():
            with open(path) as fh:
                summaries[base] = yaml.safe_load(fh)
        ref_summary = next(iter(summaries.values()))
        edges = ref_summary["z_bin_edges"]
        bins_out = []
        for b in range(1, len(edges)):
            loaded_b = {
                base: response.Sums.load(paths[b]) for base, paths in zbin_sums.items()
            }
            bin_pairs = {
                p["component"]: (loaded_b[p["plus"]], loaded_b[p["minus"]])
                for p in manifest["pairs"]
            }
            branch_counts = {
                base: int(sums_b.total().arrays["count"][0].sum())
                for base, sums_b in loaded_b.items()
            }
            try:
                entry, _ = _measure_pairs(bin_pairs, g_in, table, estimator, across)
            except ValueError as exc:
                entry = {"status": "skipped", "reason": str(exc)}
            entry["bin"] = b
            entry["z_lo"] = float(edges[b - 1])
            entry["z_hi"] = float(edges[b])
            entry["branch_ns_counts"] = branch_counts
            bins_out.append(entry)
        results["z_bins"] = {
            "edges": [float(e) for e in edges],
            "z_match": ref_summary["z_match"],
            "max_radius_arcsec": float(ref_summary["max_radius_arcsec"]),
            "match_summary": {
                base: {
                    "match_fraction": summary["match_fraction"],
                    "blend_fraction": summary["blend_fraction"],
                    "n_matched": summary["n_matched"],
                }
                for base, summary in summaries.items()
            },
            "bins": bins_out,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as fh:
        yaml.safe_dump(results, fh, sort_keys=False)

    print(
        f"weights: {choice}; estimator: {estimator}; {len(tiles)} tiles; g_in = {g_in}"
    )
    for key in results["covariance_order"]:
        print(f"  {key} = {results[key]:+.5f} +- {results[key + '_err']:.5f}")
    if "z_bins" in results:
        print(
            f"per-true-z-bin ({results['z_bins']['z_match']}, "
            f'r <= {results["z_bins"]["max_radius_arcsec"]}"):'
        )
        for b in results["z_bins"]["bins"]:
            if b.get("status") == "skipped":
                print(
                    f"  bin {b['bin']} [{b['z_lo']:.2f}, {b['z_hi']:.2f}): "
                    f"skipped ({b['reason']})"
                )
            else:
                print(
                    f"  bin {b['bin']} [{b['z_lo']:.2f}, {b['z_hi']:.2f}): "
                    f"m1 = {b['m1']:+.5f} +- {b['m1_err']:.5f}, "
                    f"m2 = {b['m2']:+.5f} +- {b['m2_err']:.5f}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
