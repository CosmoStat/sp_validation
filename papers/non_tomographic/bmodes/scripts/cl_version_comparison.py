"""Harmonic-space C_ell^BB version comparison.

Compares B-mode power spectra across configured catalog versions.
Visualizes C_ell^BB and C_ell^EB normalized by error bars (C_ell / sigma).
Statistical PTEs reported separately in evidence.json.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Import to register SquareRootScale
import plotting_utils  # noqa: F401
import seaborn as sns
from astropy.io import fits
from plotting_utils import (
    ERRORBAR_DEFAULTS,
    FIG_WIDTH_FULL,
    MARKER_STYLES,
    PAPER_MPLSTYLE,
    compute_chi2_pte,
    draw_normalized_boxes_ell_scale,
    ell_bin_mask,
    find_fiducial_index,
    get_version_alpha,
    version_label,
)

plt.style.use(PAPER_MPLSTYLE)


def _pseudo_cl(results_dir, ver, nbins=32):
    return f"{results_dir}/pseudo_cl_{ver}_powspace_nbins={nbins}.sacc"


def _pseudo_cl_cov(results_dir, ver, nbins=32):
    return f"{results_dir}/pseudo_cl_cov_{ver}_powspace_nbins={nbins}.fits"


def _resolve_pseudo_cl_paths(
    results_dir,
    ver,
    fiducial_version=None,
    fiducial_pseudo_cl_path=None,
    fiducial_pseudo_cl_cov_path=None,
    nbins=32,
):
    """Resolve the pseudo-Cl and covariance paths for one version in the sweep.

    Every version is read from the reconstructed COSMO_VAL pattern, except the
    fiducial version when explicit override paths are supplied: lc-produced
    fiducial SACC spectrum and FITS covariance files have untagged names, so
    pattern reconstruction can't find them and explicit paths are required.
    """
    if (
        ver == fiducial_version
        and fiducial_pseudo_cl_path
        and fiducial_pseudo_cl_cov_path
    ):
        return fiducial_pseudo_cl_path, fiducial_pseudo_cl_cov_path
    return (
        _pseudo_cl(results_dir, ver, nbins),
        _pseudo_cl_cov(results_dir, ver, nbins),
    )


def create_cl_version_figure(
    datasets,
    fiducial_idx,
    scale_cut=None,
    jitter_fraction=0.15,
    box_style=None,
    legend_ncol=4,
):
    """Draw C_ell^BB / sigma (top) and C_ell^EB / sigma (bottom) of every version.

    Each dataset holds ``ell``, ``cl_bb_normalized``, ``cl_eb_normalized``,
    ``label``, ``color``, ``alpha``, ``marker`` and ``fillstyle``.

    Parameters
    ----------
    datasets : list of dict
        The versions, on the same multipole bins.
    fiducial_idx : int
        Index of the version whose value the boxes mark.
    scale_cut : tuple, optional
        (ell_min, ell_max) outside which the panels are shaded.
    jitter_fraction : float
        Distance between neighboring versions in units of the bin width.
    box_style : dict, optional
        Styling for version boxes.
    legend_ncol : int
        Number of columns of the legend.
    """
    fig, (ax_bb, ax_eb) = plt.subplots(
        2, 1, figsize=(FIG_WIDTH_FULL, FIG_WIDTH_FULL * 0.45), sharex=True
    )

    ell_ref = datasets[0]["ell"]
    ell_widths = np.diff(ell_ref)
    ell_widths = np.append(ell_widths, ell_widths[-1])

    # Draw version spread boxes (before data points)
    draw_normalized_boxes_ell_scale(
        ax_bb,
        ell_ref,
        ell_widths,
        datasets,
        y_norm_key="cl_bb_normalized",
        fiducial_idx=fiducial_idx,
        jitter_fraction=jitter_fraction,
        n_versions=len(datasets),
        box_style=box_style,
    )
    draw_normalized_boxes_ell_scale(
        ax_eb,
        ell_ref,
        ell_widths,
        datasets,
        y_norm_key="cl_eb_normalized",
        fiducial_idx=fiducial_idx,
        jitter_fraction=jitter_fraction,
        n_versions=len(datasets),
        box_style=box_style,
    )

    legend_handles = []
    legend_labels = []

    for i, data in enumerate(datasets):
        ell = data["ell"]
        jitter_offset = (i - (len(datasets) - 1) / 2) * jitter_fraction
        ell_jittered = ell + jitter_offset * ell_widths
        color = data["color"]
        label = data["label"]
        alpha = data["alpha"]
        marker = data["marker"]
        fillstyle = data["fillstyle"]
        mfc = color if fillstyle == "full" else "none"

        cl_bb_normalized = data["cl_bb_normalized"]
        cl_eb_normalized = data["cl_eb_normalized"]

        line_bb = ax_bb.errorbar(
            ell_jittered,
            cl_bb_normalized,
            yerr=np.ones_like(cl_bb_normalized),
            fmt=marker,
            color=color,
            alpha=alpha,
            markerfacecolor=mfc,
            markeredgecolor=color,
            **ERRORBAR_DEFAULTS,
            zorder=2,
        )

        ax_eb.errorbar(
            ell_jittered,
            cl_eb_normalized,
            yerr=np.ones_like(cl_eb_normalized),
            fmt=marker,
            color=color,
            alpha=alpha,
            markerfacecolor=mfc,
            markeredgecolor=color,
            **ERRORBAR_DEFAULTS,
            zorder=2,
        )

        # Collect legend handles from BB panel only
        legend_handles.append(line_bb)
        legend_labels.append(label)

    all_ell = np.concatenate([d["ell"] for d in datasets])
    ell_min, ell_max = all_ell.min() * 0.9, all_ell.max() * 1.05

    # Major ticks at squares of multiples of ten, evenly spaced on this axis
    major_ticks = [(10 * i) ** 2 for i in range(1, int(ell_max**0.5 // 10) + 1)]
    minor_ticks = [i * 10 for i in range(1, 10)] + [
        i * 100 for i in range(1, int(ell_max // 100) + 1)
    ]

    for ax, ylabel in [
        (ax_bb, r"$C_\ell^{BB} / \sigma$"),
        (ax_eb, r"$C_\ell^{EB} / \sigma$"),
    ]:
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_xscale("squareroot")
        ax.set_xlim(ell_min, ell_max)

        # Shade excluded regions (matching cl_data_vector)
        if scale_cut is not None:
            ax.axvspan(ell_min, scale_cut[0], alpha=0.1, color="gray", zorder=0)
            ax.axvspan(scale_cut[1], ell_max, alpha=0.1, color="gray", zorder=0)
            ax.set_xlim(ell_min, ell_max)  # Restore limits after shading

        ax.set_xticks(major_ticks)
        ax.set_xticks(minor_ticks, minor=True)
        ax.minorticks_on()
        ax.tick_params(axis="x", which="minor", length=2, width=0.8)
        ax.set_ylabel(ylabel)

    # Legend only on upper panel, at bottom
    ax_bb.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=legend_ncol,
        frameon=True,
        framealpha=0.9,
    )

    ax_eb.set_xlabel(r"$\ell$")
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.08)
    return fig


def main(
    config,
    results_dir,
    out_dir,
    fiducial_version=None,
    fiducial_pseudo_cl_path=None,
    fiducial_pseudo_cl_cov_path=None,
):
    from pseudo_cl_io import load_pseudo_cl_data

    # Scale cuts (Guerrini et al. fiducial ell range)
    ell_min_cut = int(config["cl"]["fiducial_ell_min"])
    ell_max_cut = int(config["cl"]["fiducial_ell_max"])

    plotting_config = config["plotting"]
    version_labels = plotting_config["version_labels"]
    # Leak-corrected versions (matches VERSIONS_LEAK_CORR in figures.smk)
    versions = [v for v in config["versions"] if "_leak_corr" in v and "_ecut" not in v]

    # Which version gets the fiducial reference line in boxes
    fiducial_for_comparison = plotting_config.get(
        "fiducial_for_comparison", config["fiducial"]["version"]
    )
    box_style = plotting_config.get("version_box", {})

    # Load data for all versions
    datasets = []

    # Color/marker assignment: pair by parent version if ecut versions present
    has_ecut = any("_ecut" in v for v in versions)
    if has_ecut:
        # Group by parent: same color, filled=uncut / open=cut
        parents = []
        for v in versions:
            parent = v.split("_ecut")[0].replace("_leak_corr", "")
            if parent not in parents:
                parents.append(parent)
        parent_colors = sns.husl_palette(len(parents), l=0.4)
        parent_color_map = dict(zip(parents, parent_colors))

    for i, version in enumerate(versions):
        if has_ecut:
            parent = version.split("_ecut")[0].replace("_leak_corr", "")
            color = parent_color_map[parent]
            is_cut = "_ecut" in version
            marker = "o" if not is_cut else "D"
            fillstyle = "full" if not is_cut else "none"
        else:
            colors = sns.husl_palette(len(versions), l=0.4)
            color = colors[i]
            marker = MARKER_STYLES[i] if i < len(MARKER_STYLES) else "o"
            fillstyle = "full"

        pseudo_cl_path, pseudo_cl_cov_path = _resolve_pseudo_cl_paths(
            results_dir,
            version,
            fiducial_version,
            fiducial_pseudo_cl_path,
            fiducial_pseudo_cl_cov_path,
        )

        data = load_pseudo_cl_data(pseudo_cl_path)
        ell = data["ELL"]
        cl_bb = data["BB"]
        cl_eb = data["EB"]

        hdu_cov = fits.open(pseudo_cl_cov_path)
        cov_bb = hdu_cov["COVAR_BB_BB"].data
        cov_eb = hdu_cov["COVAR_EB_EB"].data
        hdu_cov.close()

        sigma_bb = np.sqrt(np.diag(cov_bb))
        sigma_eb = np.sqrt(np.diag(cov_eb))

        # Full-range PTEs
        chi2_bb, pte_bb, dof_bb = compute_chi2_pte(cl_bb, cov_bb)
        chi2_eb, pte_eb, dof_eb = compute_chi2_pte(cl_eb, cov_eb)

        # Scale-cut PTEs (bin included only if full ell range within cuts)
        cut_mask = ell_bin_mask(ell, ell_min_cut, ell_max_cut)
        idx = np.where(cut_mask)[0]
        cl_bb_cut = cl_bb[idx]
        cl_eb_cut = cl_eb[idx]
        cov_bb_cut = cov_bb[np.ix_(idx, idx)]
        cov_eb_cut = cov_eb[np.ix_(idx, idx)]
        chi2_bb_cut, pte_bb_cut, dof_bb_cut = compute_chi2_pte(cl_bb_cut, cov_bb_cut)
        chi2_eb_cut, pte_eb_cut, dof_eb_cut = compute_chi2_pte(cl_eb_cut, cov_eb_cut)

        datasets.append(
            {
                "version": version,
                "label": version_label(version, version_labels),
                "color": color,
                "marker": marker,
                "fillstyle": fillstyle,
                "alpha": get_version_alpha(
                    version, fiducial_for_comparison, plotting_config
                ),
                "ell": ell,
                "cl_bb": cl_bb,
                "cl_eb": cl_eb,
                "sigma_bb": sigma_bb,
                "sigma_eb": sigma_eb,
                "pte_bb": pte_bb,
                "chi2_bb": chi2_bb,
                "dof_bb": dof_bb,
                "pte_eb": pte_eb,
                "chi2_eb": chi2_eb,
                "dof_eb": dof_eb,
                "pte_bb_cut": pte_bb_cut,
                "chi2_bb_cut": chi2_bb_cut,
                "dof_bb_cut": dof_bb_cut,
                "pte_eb_cut": pte_eb_cut,
                "chi2_eb_cut": chi2_eb_cut,
                "dof_eb_cut": dof_eb_cut,
            }
        )

    # Normalized values that the figure shows
    for data in datasets:
        data["cl_bb_normalized"] = data["cl_bb"] / data["sigma_bb"]
        data["cl_eb_normalized"] = data["cl_eb"] / data["sigma_eb"]

    fig = create_cl_version_figure(
        datasets,
        find_fiducial_index(datasets, fiducial_for_comparison),
        scale_cut=(ell_min_cut, ell_max_cut),
        box_style=box_style,
    )

    # Save outputs into the lc output directory
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_path = out_dir / "figure.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Saved {fig_path}")

    paper_path = out_dir / "cl_versions.pdf"
    fig.savefig(paper_path, bbox_inches="tight")
    print(f"Saved {paper_path}")

    plt.close(fig)

    # Build evidence
    evidence_versions = {}
    for data in datasets:
        v = data["version"]
        evidence_versions[f"{v}_pte_bb"] = float(data["pte_bb"])
        evidence_versions[f"{v}_chi2_bb"] = float(data["chi2_bb"])
        evidence_versions[f"{v}_dof_bb"] = int(data["dof_bb"])
        evidence_versions[f"{v}_pte_eb"] = float(data["pte_eb"])
        evidence_versions[f"{v}_chi2_eb"] = float(data["chi2_eb"])
        evidence_versions[f"{v}_dof_eb"] = int(data["dof_eb"])
        evidence_versions[f"{v}_pte_bb_cut"] = float(data["pte_bb_cut"])
        evidence_versions[f"{v}_chi2_bb_cut"] = float(data["chi2_bb_cut"])
        evidence_versions[f"{v}_dof_bb_cut"] = int(data["dof_bb_cut"])
        evidence_versions[f"{v}_pte_eb_cut"] = float(data["pte_eb_cut"])
        evidence_versions[f"{v}_chi2_eb_cut"] = float(data["chi2_eb_cut"])
        evidence_versions[f"{v}_dof_eb_cut"] = int(data["dof_eb_cut"])

    evidence_data = {
        "generated": datetime.now().isoformat(),
        "evidence": {
            "versions": evidence_versions,
        },
        "output": {
            "figure": fig_path.name,
        },
    }

    evidence_path = out_dir / "evidence.json"
    with open(evidence_path, "w") as f:
        json.dump(evidence_data, f, indent=2)
    print(f"Saved evidence to {evidence_path}")


def _from_cli(argv=None):
    import yaml

    ap = argparse.ArgumentParser(
        description="Harmonic-space Cl^BB/Cl^EB version-comparison figure (4 leak-corrected catalogs)."
    )
    ap.add_argument(
        "--config", required=True, help="Absolute path to bmodes config.yaml"
    )
    ap.add_argument(
        "--results-dir",
        required=True,
        help=(
            "COSMO_VAL output dir with per-version pseudo_cl_*.sacc and "
            "pseudo_cl_cov_*.fits"
        ),
    )
    ap.add_argument("--out", required=True, help="Output directory (lc {output})")
    ap.add_argument(
        "--fiducial-version",
        default=None,
        help=(
            "Version string whose pseudo-Cl inputs should be read from explicit "
            "override paths instead of the reconstructed COSMO_VAL pattern "
            "(e.g. SP_v1.4.6.3_leak_corr)."
        ),
    )
    ap.add_argument(
        "--fiducial-pseudo-cl-path",
        default=None,
        help=(
            "Explicit path to the fiducial version's pseudo-Cl SACC part (lc output). "
            "Requires --fiducial-version and --fiducial-pseudo-cl-cov-path."
        ),
    )
    ap.add_argument(
        "--fiducial-pseudo-cl-cov-path",
        default=None,
        help=(
            "Explicit path to the fiducial version's pseudo-Cl covariance FITS "
            "(lc output). Requires --fiducial-version and --fiducial-pseudo-cl-path."
        ),
    )
    a = ap.parse_args(argv)
    with open(a.config) as f:
        config = yaml.safe_load(f)
    main(
        config,
        a.results_dir,
        a.out,
        fiducial_version=a.fiducial_version,
        fiducial_pseudo_cl_path=a.fiducial_pseudo_cl_path,
        fiducial_pseudo_cl_cov_path=a.fiducial_pseudo_cl_cov_path,
    )


if __name__ == "__main__":
    _from_cli()
