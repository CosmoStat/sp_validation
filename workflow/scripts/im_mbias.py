"""Multiplicative and additive shear bias of the image simulations.

For every shear component the manifest pairs a ``+g`` and a ``-g`` simulation;
their per-tile response sums (left by ``im_calibrate``) give ``m`` and ``c``
(``response.shear_bias``), and deleting each tile from every simulation at once
gives their covariance (``response.shear_bias_jackknife``). When per-true-z-bin
sums are provided (``z_bin_edges`` configured), repeats the exact same
estimator and tile jackknife per true-redshift bin under the shared
``weight_table``.

``snakemake`` is the global Snakemake's ``script:`` directive injects.
"""

import hashlib
import os
import re
import subprocess

import numpy as np
import yaml

from sp_validation import data_roots, response

params = snakemake.params  # noqa: F821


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
    path = os.environ.get("APPTAINER_CONTAINER")
    if not path or not os.path.isfile(path):
        return None
    pattern = re.compile(
        rb'org\.opencontainers\.image\.revision"?[:=]"?([0-9a-f]{7,40})'
    )
    tail = b""
    with open(path, "rb") as fh:
        while chunk := fh.read(8 << 20):
            if match := pattern.search(tail + chunk):
                return match.group(1).decode()
            tail = chunk[-128:]
    return None


def repository(repo):
    if not repo:
        return None
    return {
        "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "commit": git(repo, "rev-parse", "HEAD"),
    }


def _measure_pairs(pairs, g_in, table):
    values = response.shear_bias(pairs, g_in, table)
    tiles, _, covariance = response.shear_bias_jackknife(pairs, g_in, table)
    errors = np.sqrt(np.diag(covariance))
    out = {key: float(value) for key, value in values.items()}
    out.update({f"{key}_err": float(e) for key, e in zip(values, errors, strict=True)})
    out["mc_covariance"] = covariance.tolist()
    out["covariance_order"] = list(values)
    return out, tiles


with open(snakemake.input.manifest, "rb") as fh:  # noqa: F821
    text = fh.read()
manifest = yaml.safe_load(text)

pairs = {
    p["component"]: (
        response.Sums.load(params.sums[p["plus"]]),
        response.Sums.load(params.sums[p["minus"]]),
    )
    for p in manifest["pairs"]
}
choice = params.weight_table
if choice == "self":
    table = response.refit(params.des_min_count)
elif choice == "unit":
    table = response.unit_table(next(iter(pairs.values()))[0].edges)
else:
    table = response.read_table(data_roots.local(choice))

g_in = manifest["shear_amplitude"]
results, tiles = _measure_pairs(pairs, g_in, table)
results.update(
    jackknife_tiles=[str(t) for t in tiles],
    weight_table=choice,
    shear_amplitude=g_in,
    provenance={
        "manifest_sha256": hashlib.sha256(text).hexdigest(),
        "sp_validation": repository(params.sp_validation_repo),
        "shapepipe": repository(params.shapepipe_repo),
        "container": {"sif": params.sif, "ghcr_revision": image_revision()},
    },
)

if params.zbin_sums:
    summaries = {}
    for base, path in params.match_summaries.items():
        with open(path) as fh:
            summaries[base] = yaml.safe_load(fh)
    ref_summary = next(iter(summaries.values()))
    edges = ref_summary["z_bin_edges"]
    bins_out = []
    for b in range(1, len(edges)):
        loaded_b = {
            base: response.Sums.load(paths[b])
            for base, paths in params.zbin_sums.items()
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
            entry, _ = _measure_pairs(bin_pairs, g_in, table)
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

with open(snakemake.output.results, "w") as fh:  # noqa: F821
    yaml.safe_dump(results, fh, sort_keys=False)

print(f"weights: {choice}; {len(tiles)} tiles; g_in = {g_in}")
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
