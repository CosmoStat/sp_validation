"""Catalogue-characterization and B-mode summary entry points.

Single-file entry points shared by Lightcone recipes and Snakemake rules:

- ``additive_bias``: additive bias ``(c1, c2)`` with shape-noise and
  delete-one-tile jackknife errors from the calibrated catalogue header.
- ``weights``: weight-weighted shear-weight histogram figure (and optional NPZ).
- ``footprint``: full-sky galaxy count map figure (via ``diagnostic_plots``).
- ``bmode_summary``: collect pure-E/B, COSEBIs and pseudo-Cℓ B-mode PTEs into
  ``bmode_summary.json``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from .. import blinding, bundle, fetch, io, sacc_io
from ..b_modes import _get_pte_from_scale_cut, covariance_label
from ..response import additive_bias as measure_additive_bias
from ..statistics import chi2_and_pte
from . import diagnostic_plots, diagnostic_products, recipe
from .catalog_characterization import CatalogCharacterizationMixin
from .core import print_bmode_summary


def _version_style(cat_config, ver):
    import yaml

    cc = yaml.safe_load(Path(cat_config).read_text())
    entry = cc.get(ver, {})
    return {
        "colour": entry.get("colour", "C0"),
        "marker": entry.get("marker", "o"),
        "label": entry.get("label", ver),
    }


def additive_bias_from_catalogue(catalogue_path, version):
    """Extract additive bias ``(c1, c2)`` and per-bin errors from a calibrated catalogue."""
    with io.Catalogue(catalogue_path) as cat:
        rec = cat.record
        w_col = f"w_{rec['weights']}" if rec and "weights" in rec else "w_des"
        data = cat.read(["e1", "e2", w_col])
        e1, e2, w = data["e1"], data["e2"], data[w_col]
    if rec is not None and "c_g" in rec:
        c = np.asarray(rec["c_g"], dtype=float)
        sn = measure_additive_bias([e1, e2], w)["shape_noise"]
        cov = CatalogCharacterizationMixin._record_c_g_covariance(rec)
        jk = np.sqrt(np.diag(cov)) if cov is not None else None
        entry = {
            "c1": float(c[0]),
            "c2": float(c[1]),
            "c1_err_sn": float(sn[0]),
            "c2_err_sn": float(sn[1]),
            "c1_err_jk": float(jk[0]) if jk is not None else None,
            "c2_err_jk": float(jk[1]) if jk is not None else None,
            "covariance": cov.tolist() if cov is not None else None,
            "source": "record",
        }
        if "bins" in rec:
            bin_entries = {}
            for b, brec in rec["bins"].get("records", {}).items():
                bc = np.asarray(brec["c_g"], dtype=float)
                bcov = CatalogCharacterizationMixin._record_c_g_covariance(brec)
                bjk = np.sqrt(np.diag(bcov)) if bcov is not None else None
                bin_entries[b] = {
                    "c1": float(bc[0]),
                    "c2": float(bc[1]),
                    "c1_err_jk": float(bjk[0]) if bjk is not None else None,
                    "c2_err_jk": float(bjk[1]) if bjk is not None else None,
                    "covariance": bcov.tolist() if bcov is not None else None,
                }
            entry["bins"] = bin_entries
    else:
        res = measure_additive_bias([e1, e2], w)
        c = res["c"]
        sn = res["shape_noise"]
        entry = {
            "c1": float(c[0]),
            "c2": float(c[1]),
            "c1_err_sn": float(sn[0]),
            "c2_err_sn": float(sn[1]),
            "c1_err_jk": None,
            "c2_err_jk": None,
            "covariance": None,
            "source": "shape_noise",
        }
    return {version: entry}


def weight_histogram(catalogue_path, nbins=200):
    """Weight-weighted histogram ``(counts, edges)`` of a calibrated catalogue."""
    with io.Catalogue(catalogue_path) as cat:
        rec = cat.record
        w_col = f"w_{rec['weights']}" if rec and "weights" in rec else "w_des"
        w = np.asarray(cat.read([w_col])[w_col], dtype=float)
    return np.histogram(w, bins=nbins, weights=w)


def footprint_count_map(catalogue_path, nside_coverage=32, nside_sparse=2048):
    """Build the sparse HealSparse count map of a calibrated catalogue."""
    with io.Catalogue(catalogue_path) as cat:
        schema = cat.whole.dtype.names
        dec_col = "Dec" if "Dec" in schema else "DEC"
        coords = cat.read(["RA", dec_col])
    return diagnostic_products.footprint_counts(
        coords["RA"],
        coords[dec_col],
        nside_coverage=nside_coverage,
        nside_sparse=nside_sparse,
    )


def summarize_bmodes(
    versions,
    blinds,
    pure_eb_paths,
    cosebis_paths,
    fiducial_scale_cut,
    *,
    pseudo_cl_paths=(),
    pseudo_cl_cov_paths=(),
    include_pseudo_cl=True,
):
    """Collect B-mode PTEs (pure-E/B, COSEBIs, pseudo-Cℓ) across ``versions``."""
    fiducial_scale_cut = tuple(fiducial_scale_cut)
    summary = {}
    cov_methods = set()

    for i, version in enumerate(versions):
        row = {}
        pure_eb = sacc_io.load_npz(pure_eb_paths[i], blind=blinds[i])
        edges = (pure_eb["left_edges"], pure_eb["right_edges"])
        for stat in ("xip_B", "xim_B", "combined"):
            try:
                row[stat] = _get_pte_from_scale_cut(
                    pure_eb[f"pte_matrices_{stat}"], edges, fiducial_scale_cut
                )
            except (KeyError, RuntimeError):
                pass
        npatch = int(pure_eb["npatch"]) if "npatch" in pure_eb else None
        cov_methods.add(f"pure-E/B: {covariance_label(npatch)}")

        cosebis = sacc_io.load_npz(cosebis_paths[i], blind=blinds[i])
        row["COSEBIS"] = float(cosebis["pte_B"])
        cov_methods.add(
            "COSEBIs: analytic (OneCovariance ξ± through the COSEBIs kernel)"
        )

        if include_pseudo_cl and pseudo_cl_paths and pseudo_cl_cov_paths:
            part = sacc_io.load(pseudo_cl_paths[i], blind=blinds[i])
            _ell, _ee, bb, _eb, _window = sacc_io.get_pseudo_cl(part, (0, 0))
            with fits.open(pseudo_cl_cov_paths[i]) as hdul:
                cov_bb = np.asarray(hdul["COVAR_BB_BB"].data, float)
            _chi2, _red, row["C_l_BB"] = chi2_and_pte(bb, cov_bb)
            cov_methods.add("pseudo-Cℓ: Gaussian (NaMaster)")

        summary[version] = row

    print_bmode_summary(summary, fiducial_scale_cut, cov_methods)
    return summary


def _add_version_args(parser):
    parser.add_argument(
        "version",
        nargs="?",
        default="auto",
        help="catalogue version (e.g. SP_v2.0.1) or 'auto' from --options",
    )
    parser.add_argument(
        "--cat-config", default=str(blinding.REPO_CAT_CONFIG), help="catalogue config"
    )
    recipe.add_settings_arguments(parser, options_required=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("additive_bias", help="write additive_bias.json")
    _add_version_args(p_add)
    p_add.add_argument("--catalogue", required=True, help="release dir or .tar")
    p_add.add_argument("--out", required=True, help="output JSON")

    p_w = sub.add_parser("weights", help="render shear-weight histogram figure")
    _add_version_args(p_w)
    p_w.add_argument("--catalogue", required=True, help="release dir or .tar")
    p_w.add_argument("--nbins", type=int, default=200)
    p_w.add_argument("--out", required=True, help="output PNG")
    p_w.add_argument("--out-npz", help="optional cached histogram NPZ")

    p_fp = sub.add_parser("footprint", help="render galaxy count footprint figure")
    _add_version_args(p_fp)
    p_fp.add_argument("--catalogue", required=True, help="release dir or .tar")
    p_fp.add_argument("--region", default="fullsky", choices=("fullsky", "NGC", "SGC"))
    p_fp.add_argument("--nside-sparse", type=int, default=2048)
    p_fp.add_argument("--out", required=True, help="output PNG")

    p_bm = sub.add_parser("bmode_summary", help="write bmode_summary.json")
    _add_version_args(p_bm)
    p_bm.add_argument("--pure-eb", required=True, help="pure_eb_scan .npz")
    p_bm.add_argument("--cosebis", required=True, help="cosebis_scan .npz")
    p_bm.add_argument("--pseudo-cl", help="pseudo_cl .sacc")
    p_bm.add_argument("--pseudo-cl-cov", help="pseudo_cl_cov .fits")
    p_bm.add_argument("--blind", required=True, help="blind manifest or path")
    p_bm.add_argument("--out", required=True, help="output JSON")

    args = parser.parse_args(argv)
    ver = recipe.version(args)

    if args.cmd == "additive_bias":
        with bundle.reading(args.catalogue) as release:
            payload = additive_bias_from_catalogue(
                Path(release) / "catalogs" / "calibrated", ver
            )
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    elif args.cmd == "weights":
        with bundle.reading(args.catalogue) as release:
            counts, edges = weight_histogram(
                Path(release) / "catalogs" / "calibrated", nbins=args.nbins
            )
        if args.out_npz:
            np.savez(
                args.out_npz,
                versions=np.asarray([ver]),
                counts_0=counts,
                edges_0=edges,
            )
        styles = {ver: _version_style(args.cat_config, ver)}
        diagnostic_plots.plot_weights({ver: (counts, edges)}, styles, args.out)
    elif args.cmd == "footprint":
        with bundle.reading(args.catalogue) as release:
            cmap = footprint_count_map(
                Path(release) / "catalogs" / "calibrated",
                nside_sparse=args.nside_sparse,
            )
        diagnostic_plots.plot_footprint(cmap, {args.region: args.out})
    elif args.cmd == "bmode_summary":
        suite = recipe.suite(args)
        blind = blinding.name_of(fetch.product(args.blind))
        summary = summarize_bmodes(
            [ver],
            [blind],
            [args.pure_eb],
            [args.cosebis],
            suite["fiducial_scale_cut"],
            pseudo_cl_paths=[args.pseudo_cl] if args.pseudo_cl else (),
            pseudo_cl_cov_paths=[args.pseudo_cl_cov] if args.pseudo_cl_cov else (),
            include_pseudo_cl=bool(args.pseudo_cl and args.pseudo_cl_cov),
        )
        Path(args.out).write_text(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
