# /// script
# dependencies = ["astropy", "matplotlib", "numpy", "scipy", "seaborn"]
# ///
"""Draw the five figures of the B-modes paper for any catalogs or samples.

    uv run compare_b_modes.py export OUT.json FOLDER
    uv run compare_b_modes.py draw OUT_DIR "NAME=FILE.json" ["NAME=FILE.json" ...]

An entry is a catalog, or a selection of galaxies from one, with its own
measurement and covariance. ``draw`` takes one to six of them and writes

- ``bmodes-cosebis-versions.png``: B_n / sigma at 1-250 and 1-12 arcmin
- ``bmodes-pure-eb-versions.png``: xi_+^B / sigma and xi_-^B / sigma
- ``bmodes-cl-versions.png``: C_ell^BB / sigma and C_ell^EB / sigma
- ``bmodes-pure-eb-pte-matrices.png``: PTE of xi_+^B and xi_-^B for every range
- ``bmodes-cl-pte-matrices.png``: PTE of C_ell^BB for every range

NAME is the entry's label, and may hold LaTeX: ``"survey-4, $r<24.5$"``.
``FILE.json:key`` picks one entry of a file that holds several under keys. Every
point is a measurement less the mean of its simulated skies, in units of their
scatter. An entry without a statistic is left out of that figure. The boxes span
the entries, and their thick line marks the reference: the last entry, or the one
that ``--reference`` names. In a figure without it, they mark the last entry shown.

The JSON file of an entry holds

- ``skies``: number of simulated skies
- ``ell``, ``ell_edges``: effective multipoles and edges of the bands
- ``theta``: centers of the angular bins in arcmin
- ``bb``, ``eb``: C_ell^BB and C_ell^EB
- ``xip_B``, ``xim_B``: pure B-modes of xi_+ and xi_-
- ``cosebis``: B_n under ``1_250`` and ``1_12``, the ranges in arcmin

where each statistic is a dict of ``value`` (the data), ``skies_mean``, ``error``
(standard deviation of the skies) and ``cov`` (their covariance). A statistic whose
covariance doesn't come from the entry's ``skies`` has its own ``skies``: another
number, or null for an analytic covariance, such as that of the shape noise. Its
PTEs then have no correction for a finite number of skies. An entry may lack any of
the statistics.

``export`` makes it from a folder with ``prep.npz`` (``ell``, ``ell_edges``,
``theta``), ``real.npz`` (the data) and one ``sky_*.npz`` per simulated sky. Those
hold ``bb``, ``eb``, ``bn_1_250``, ``bn_1_12`` and ``pure``, whose first 20 elements
are xi_+^B and the next 20 xi_-^B.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from cl_version_comparison import create_cl_version_figure
from config_space_pte_matrices import draw_pte_composite
from cosebis_version_comparison import _create_stacked_bmode_figure
from harmonic_space_pte_matrices import create_npanel_composite
from plotting_utils import compute_pte_matrix
from pure_eb_version_comparison import create_pure_b_figure

# The version boxes of the paper (plotting.version_box in config/config.yaml)
BOX_STYLE = {
    "edge_color": "0.3",
    "edge_linewidth": 0.7,
    "fiducial_line_color": "black",
    "fiducial_line_width": 1.0,
}
REFERENCE_MARKER = ("o", "full")
MARKERS = [("s", "full"), ("D", "none"), ("^", "none"), ("v", "full"), ("P", "none")]


def export(folder):
    """The entry measured in ``folder``."""
    prep, real = np.load(folder / "prep.npz"), np.load(folder / "real.npz")
    skies = [np.load(path) for path in sorted(folder.glob("sky_*.npz"))]

    def statistic(key, part=slice(None)):
        on_skies = np.array([sky[key][part] for sky in skies])
        return {
            "value": real[key][part].tolist(),
            "skies_mean": on_skies.mean(0).tolist(),
            "error": on_skies.std(0, ddof=1).tolist(),
            "cov": np.cov(on_skies.T).tolist(),
        }

    return {
        "skies": len(skies),
        "ell": prep["ell"].tolist(),
        "ell_edges": prep["ell_edges"].tolist(),
        "theta": prep["theta"].tolist(),
        "bb": statistic("bb"),
        "eb": statistic("eb"),
        "xip_B": statistic("pure", slice(0, 20)),
        "xim_B": statistic("pure", slice(20, 40)),
        "cosebis": {cut: statistic(f"bn_{cut}") for cut in ("1_250", "1_12")},
    }


def load(specs, reference=None):
    """Entries of the ``NAME=FILE.json[:key]`` arguments, each with its style."""
    entries = []
    for spec in specs:
        name, _, source = spec.rpartition("=")
        path, _, key = source.partition(":")
        entry = json.loads(Path(path).read_text())
        if key:
            entry = entry[key]
        elif "skies" not in entry:
            sys.exit(f"{path} holds several entries: add one of :{', :'.join(entry)}")
        entries.append({**entry, "label": name})

    names = [entry["label"] for entry in entries]
    reference = reference or names[-1]
    if reference not in names:
        sys.exit(f"--reference {reference} is none of {', '.join(names)}")
    markers = iter(MARKERS)
    # At least the paper's four colors, so that few entries differ as clearly
    for entry, color in zip(entries, sns.husl_palette(max(4, len(entries)), l=0.4)):
        entry["reference"] = entry["label"] == reference
        marker, fillstyle = REFERENCE_MARKER if entry["reference"] else next(markers)
        entry |= dict(color=color, marker=marker, fillstyle=fillstyle, alpha=1.0)
    return entries


def residual(statistic):
    """Data less the mean of the simulated skies."""
    return np.array(statistic["value"]) - np.array(statistic["skies_mean"])


def in_sigma(statistic):
    return residual(statistic) / np.array(statistic["error"])


def pte_matrix(entry, key):
    """PTE of a statistic for every contiguous range of bins."""
    statistic = entry[key]
    return compute_pte_matrix(
        residual(statistic),
        np.array(statistic["cov"]),
        statistic.get("skies", entry["skies"]),
    )


def offsets(n, step, limit):
    """Offsets of ``n`` entries, ``step`` apart and at most ``limit`` from zero."""
    half = min(step * (n - 1) / 2, limit)
    return np.linspace(-half, half, n)


def legend_shape(n):
    """Columns and rows of a legend of ``n`` names."""
    ncol = 2 if n == 4 else min(n, 3)
    return ncol, -(-n // ncol)


def draw_cosebis(entries, fiducial_idx):
    full, small = (
        [{**e, "Bn_normalized": in_sigma(e["cosebis"][cut])} for e in entries]
        for cut in ("1_250", "1_12")
    )
    values = np.concatenate([d["Bn_normalized"] for d in full + small])
    low, high = values.min() - 1, values.max() + 1
    ncol, nrow = legend_shape(len(entries))
    return _create_stacked_bmode_figure(
        small,
        full,
        nmodes=len(full[0]["Bn_normalized"]),
        scale_cuts={"full": (1, 250), "fiducial": (1, 12)},
        fiducial_idx=fiducial_idx,
        # Room for the legend above the points
        y_limits=(
            low - 0.1 * (high - low),
            high + (0.2 + 0.2 * nrow) * (high - low),
        ),
        x_offsets=offsets(len(entries), step=0.16, limit=0.27),
        box_style=BOX_STYLE,
        scale_labels={"full": "Full", "fiducial": "Small scales"},
        legend_loc="upper left",
        legend_ncol=ncol,
    )


def draw_pure_b(entries, fiducial_idx):
    datasets = [
        {
            **entry,
            "theta": np.array(entry["theta"]),
            "xip_B_normalized": in_sigma(entry["xip_B"]),
            "xim_B_normalized": in_sigma(entry["xim_B"]),
        }
        for entry in entries
    ]
    return create_pure_b_figure(
        datasets,
        fiducial_idx,
        x_offset_factors=1 + offsets(len(entries), step=0.06, limit=0.085),
        box_style=BOX_STYLE,
        legend_ncol=legend_shape(len(entries))[0],
    )


def draw_cl(entries, fiducial_idx):
    datasets = [
        {
            **entry,
            "ell": np.array(entry["ell"]),
            "cl_bb_normalized": in_sigma(entry["bb"]),
            "cl_eb_normalized": in_sigma(entry["eb"]),
        }
        for entry in entries
    ]
    n = len(entries)
    ncol, nrow = legend_shape(n)
    fig = create_cl_version_figure(
        datasets,
        fiducial_idx,
        jitter_fraction=min(0.25, 0.7 / max(n - 1, 1)),
        box_style=BOX_STYLE,
        legend_ncol=ncol,
    )
    fig.set_figheight(max(fig.get_figheight(), 0.9 * n))
    # Room for the legend below the points
    low, high = fig.axes[0].get_ylim()
    fig.axes[0].set_ylim(low - 0.2 * nrow * (high - low), high)
    # Room for the first band's leftmost point
    first, second = entries[0]["ell"][:2]
    fig.axes[0].set_xlim(left=first - 0.7 * (second - first))
    return fig


def draw_pure_b_ptes(entries, fiducial_idx):
    rows = [
        [
            (
                pte_matrix(entry, key),
                entry["theta"],
                rf"{entry['label']}: $\xi_{sign}^{{\mathrm{{B}}}}$",
                (None, None),
            )
            for key, sign in (("xip_B", "+"), ("xim_B", "-"))
        ]
        for entry in entries
    ]
    height = 0.8 + 2.13 * len(rows)
    return draw_pte_composite(
        rows,
        figsize=(5.6, height),
        left=0.11,
        right=0.86,
        bottom=0.57 / height,
        top=1 - 0.23 / height,
    )


def draw_cl_ptes(entries, fiducial_idx):
    n = len(entries)
    ncols = n if n <= 4 else 3
    return create_npanel_composite(
        [pte_matrix(entry, "bb") for entry in entries],
        [entry["ell"] for entry in entries],
        [entry["label"] for entry in entries],
        ncols=ncols,
        fig_width=min(7.0, 1.0 + 2.0 * ncols),
    )


# File name of each figure: the statistics that it shows and its drawing
FIGURES = {
    "bmodes-cosebis-versions.png": (["cosebis"], draw_cosebis),
    "bmodes-pure-eb-versions.png": (["xip_B", "xim_B"], draw_pure_b),
    "bmodes-cl-versions.png": (["bb", "eb"], draw_cl),
    "bmodes-pure-eb-pte-matrices.png": (["xip_B", "xim_B"], draw_pure_b_ptes),
    "bmodes-cl-pte-matrices.png": (["bb"], draw_cl_ptes),
}


def draw(entries):
    """Yield the file name and the figure of every figure that has data."""
    for filename, (statistics, draw_figure) in FIGURES.items():
        shown = []
        for entry in entries:
            missing = [key for key in statistics if key not in entry]
            if missing:
                print(f"{filename}: without {entry['label']}, no {', '.join(missing)}")
            else:
                shown.append(entry)
        if not shown:
            print(f"{filename}: not drawn, no entry has data")
            continue
        fiducial_idx = len(shown) - 1
        for i, entry in enumerate(shown):
            if entry["reference"]:
                fiducial_idx = i
        yield filename, draw_figure(shown, fiducial_idx)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export_args = commands.add_parser("export", help="write the entry of a folder")
    export_args.add_argument("out", type=Path)
    export_args.add_argument("folder", type=Path)
    draw_args = commands.add_parser("draw", help="draw the five figures")
    draw_args.add_argument("out_dir", type=Path)
    draw_args.add_argument("entries", nargs="+", metavar="NAME=FILE.json[:key]")
    draw_args.add_argument("--reference", metavar="NAME")
    args = parser.parse_args(argv)

    if args.command == "export":
        args.out.write_text(json.dumps(export(args.folder)))
        return
    warnings.filterwarnings("ignore", message="This figure includes Axes")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, fig in draw(load(args.entries, args.reference)):
        path = args.out_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
