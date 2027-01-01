"""Shared plotting utilities for the paper figure scripts."""

from pathlib import Path

import matplotlib.scale as mscale
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
import numpy as np
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
from scipy import stats

# Shared constants
# Resolve the paper style relative to this module (.resolve() follows the
# papers/non_tomographic/bmodes/scripts symlink to the real workflow/scripts location, so both
# import paths land on workflow/matplotlib_config/); survives project moves.
PAPER_MPLSTYLE = str(
    Path(__file__).resolve().parent.parent / "matplotlib_config" / "paper.mplstyle"
)
FIG_WIDTH_FULL = 7.24  # Two-column A&A format (textwidth)
FIG_WIDTH_SINGLE = 3.54  # Single-column A&A format (columnwidth)
MARKER_STYLES = ["o", "s", "D", "^"]

# Default errorbar styling for version comparison plots
ERRORBAR_DEFAULTS = {
    "markeredgewidth": 0.5,
    "markersize": 4,
    "capsize": 2,
    "capthick": 0.8,
    "elinewidth": 0.8,
}

# Default version box styling
VERSION_BOX_DEFAULTS = {
    "edge_color": "black",
    "edge_linewidth": 1.8,
    "fiducial_line_color": "black",
    "fiducial_line_width": 2.0,
}


PTE_GRADIENT_LEVELS = 4096
PTE_COLORBAR_TICKS = [0.0, 0.05, 0.5, 0.95, 1.0]
PTE_COLORBAR_TICKLABELS = ["0", "0.05", "0.5", "0.95", "1"]


def make_pte_colormap(
    low=0.05, high=0.95, gradient_range=(0.15, 0.85), n_gradient=PTE_GRADIENT_LEVELS
):
    """Create a discrete PTE colormap with exact threshold breaks.

    Values below `low` and above `high` remain solid colors. The interval
    between them uses a high-resolution gradient so the threshold boundary is
    precise without losing the discrete fail/pass cue.
    """
    vlag = sns.color_palette("vlag", as_cmap=True)
    solid_blue = vlag(0.0)
    solid_red = vlag(1.0)
    g_lo, g_hi = gradient_range
    gradient_colors = [vlag(val) for val in np.linspace(g_lo, g_hi, n_gradient)]
    cmap = ListedColormap(
        [solid_blue] + gradient_colors + [solid_red],
        name="pte_threshold",
    )
    cmap.set_bad(color="lightgray")
    return cmap


def make_pte_norm(low=0.05, high=0.95, n_gradient=PTE_GRADIENT_LEVELS):
    """Create exact threshold normalization for PTE heatmaps."""
    boundaries = np.concatenate(
        (
            [0.0],
            np.linspace(low, high, n_gradient + 1),
            [1.0],
        )
    )
    return BoundaryNorm(boundaries, ncolors=n_gradient + 2, clip=True)


def format_pte_colorbar(cbar):
    """Apply consistent threshold-focused styling to PTE colorbars."""
    cbar.set_ticks(PTE_COLORBAR_TICKS)
    cbar.set_ticklabels(PTE_COLORBAR_TICKLABELS)
    cbar.minorticks_off()
    if cbar.solids is not None:
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0.0)


def compute_chi2_pte(data, covariance, n_samples=None):
    """Compute chi-squared and PTE for null test.

    Parameters
    ----------
    data : array_like
        Data vector (e.g., B-mode signal).
    covariance : array_like
        Covariance matrix.
    n_samples : int, optional
        Number of samples used to estimate the covariance (e.g., MC samples
        or jackknife patches). When provided, the Hartlap correction factor
        (n_samples - n_bins - 2) / (n_samples - 1) is applied to debias the
        inverse covariance estimate. Leave as None for analytical covariances.

    Returns
    -------
    chi2 : float
        Chi-squared value.
    pte : float
        Probability to exceed (survival function).
    dof : int
        Degrees of freedom (length of data).
    """
    chi2 = float(data @ np.linalg.solve(covariance, data))
    dof = len(data)
    if n_samples is not None:
        hartlap_factor = (n_samples - dof - 2) / (n_samples - 1)
        chi2 *= hartlap_factor
    pte = stats.chi2.sf(chi2, dof)
    return chi2, pte, dof


def compute_pte_matrix(data, covariance, n_samples=None):
    """PTE of every contiguous range of at least two bins.

    Element ``[i, j]`` covers bins ``i`` to ``j`` inclusive and is NaN for
    ``j <= i``. ``n_samples`` is passed to :func:`compute_chi2_pte`.
    """
    n_bins = len(data)
    pte_matrix = np.full((n_bins, n_bins), np.nan)
    for i_min in range(n_bins):
        for i_max in range(i_min + 1, n_bins):
            cut = slice(i_min, i_max + 1)
            _, pte_matrix[i_min, i_max], _ = compute_chi2_pte(
                data[cut], covariance[cut, cut], n_samples
            )
    return pte_matrix


def get_powspace_bin_edges(ell_eff, lmin=8, lmax=2048, power=0.5):
    """Reconstruct NaMaster powspace bin edges from effective ells.

    Reproduces the binning logic in CosmologyValidation.get_namaster_bin():
    edges are placed at ell^power linspace, then each multipole is assigned
    to a bin via np.digitize.

    Parameters
    ----------
    ell_eff : array_like
        Effective (mean) ell per bin, as stored in pseudo-Cl FITS files.
    lmin, lmax : int
        Multipole range used in the NaMaster binning.
    power : float
        Exponent for power-law spacing (0.5 = sqrt).

    Returns
    -------
    ell_low : ndarray
        Lower multipole edge (inclusive) for each bin.
    ell_high : ndarray
        Upper multipole edge (inclusive) for each bin.
    """
    n_ell_bins = len(ell_eff)
    ells = np.arange(lmin, lmax + 1)
    start = np.power(lmin, power)
    end = np.power(lmax, power)
    bins_ell = np.power(np.linspace(start, end, n_ell_bins + 1), 1 / power)
    bpws = np.digitize(ells.astype(float), bins_ell) - 1
    bpws[0] = 0
    bpws[-1] = n_ell_bins - 1

    ell_low = np.array([ells[bpws == i][0] for i in range(n_ell_bins)])
    ell_high = np.array([ells[bpws == i][-1] for i in range(n_ell_bins)])
    return ell_low, ell_high


def ell_bin_mask(ell_eff, ell_min, ell_max, **kwargs):
    """Return boolean mask selecting bins fully within [ell_min, ell_max].

    A bin is included only if its lower edge >= ell_min AND its upper
    edge <= ell_max.

    Parameters
    ----------
    ell_eff : array_like
        Effective ell per bin.
    ell_min, ell_max : float
        Scale cut boundaries.
    **kwargs
        Passed to get_powspace_bin_edges.

    Returns
    -------
    mask : ndarray of bool
    """
    ell_low, ell_high = get_powspace_bin_edges(ell_eff, **kwargs)
    return (ell_low >= ell_min) & (ell_high <= ell_max)


def ell_bin_index(ell_eff, ell_min, ell_max, **kwargs):
    """Return (i_min, i_max) indices of first/last bins fully within cut.

    Semantics match the PTE matrix convention: pte_matrix[i_min, i_max]
    uses slice(i_min, i_max + 1), so i_max is inclusive.

    Parameters
    ----------
    ell_eff : array_like
        Effective ell per bin.
    ell_min, ell_max : float
        Scale cut boundaries.
    **kwargs
        Passed to get_powspace_bin_edges.

    Returns
    -------
    i_min, i_max : int
    """
    mask = ell_bin_mask(ell_eff, ell_min, ell_max, **kwargs)
    indices = np.where(mask)[0]
    return int(indices[0]), int(indices[-1])


class SquareRootScale(mscale.ScaleBase):
    """Square root scale for x-axis (matches bandpower binning)."""

    name = "squareroot"

    def __init__(self, axis, **kwargs):
        mscale.ScaleBase.__init__(self, axis, **kwargs)

    def set_default_locators_and_formatters(self, axis):
        axis.set_major_locator(ticker.AutoLocator())
        axis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        axis.set_minor_locator(ticker.NullLocator())
        axis.set_minor_formatter(ticker.NullFormatter())

    def limit_range_for_scale(self, vmin, vmax, minpos):
        return max(0.0, vmin), vmax

    class SquareRootTransform(mtransforms.Transform):
        input_dims = 1
        output_dims = 1
        is_separable = True

        def transform_non_affine(self, a):
            return np.array(a) ** 0.5

        def inverted(self):
            return SquareRootScale.InvertedSquareRootTransform()

    class InvertedSquareRootTransform(mtransforms.Transform):
        input_dims = 1
        output_dims = 1
        is_separable = True

        def transform_non_affine(self, a):
            return np.array(a) ** 2

        def inverted(self):
            return SquareRootScale.SquareRootTransform()

    def get_transform(self):
        return self.SquareRootTransform()


# Register at import time
mscale.register_scale(SquareRootScale)


def version_label(version, version_labels):
    """Get human-readable label for version from config.

    Parameters
    ----------
    version : str
        Version string (e.g., "SP_v1.4.11.2_leak_corr").
    version_labels : dict
        Mapping from version strings to human-readable labels.

    Returns
    -------
    str
        Human-readable label, or cleaned version string if not in mapping.
    """
    return version_labels.get(
        version, version.replace("SP_", "").replace("_leak_corr", "")
    )


def find_fiducial_index(datasets, fiducial_version, key="version"):
    """Find index of fiducial version in datasets list.

    Parameters
    ----------
    datasets : list of dict
        List of dataset dictionaries with version key.
    fiducial_version : str
        Version string to find.
    key : str
        Key to use for matching (default: "version").

    Returns
    -------
    int
        Index of fiducial version, or 0 if not found.
    """
    return next((i for i, d in enumerate(datasets) if d[key] == fiducial_version), 0)


def get_version_alpha(version, fiducial_version, plotting_config):
    """Get alpha value for version based on whether it's fiducial.

    Parameters
    ----------
    version : str
        Version string.
    fiducial_version : str
        Fiducial version string for comparison.
    plotting_config : dict
        Plotting configuration with 'version_alpha' key containing
        'fiducial' and 'comparison' values.

    Returns
    -------
    float
        Alpha value (1.0 for fiducial, 0.5 for others by default).
    """
    version_alpha = plotting_config.get("version_alpha", {})
    if version == fiducial_version:
        return version_alpha.get("fiducial", 1.0)
    return version_alpha.get("comparison", 0.5)


def get_box_style(box_style=None):
    """Get version box styling with defaults.

    Parameters
    ----------
    box_style : dict, optional
        User-provided style overrides.

    Returns
    -------
    dict
        Style dict with keys: edge_color, edge_linewidth,
        fiducial_line_color, fiducial_line_width.
    """
    style = box_style or {}
    return {
        "edge_color": style.get("edge_color", VERSION_BOX_DEFAULTS["edge_color"]),
        "edge_linewidth": style.get(
            "edge_linewidth", VERSION_BOX_DEFAULTS["edge_linewidth"]
        ),
        "fiducial_line_color": style.get(
            "fiducial_line_color", VERSION_BOX_DEFAULTS["fiducial_line_color"]
        ),
        "fiducial_line_width": style.get(
            "fiducial_line_width", VERSION_BOX_DEFAULTS["fiducial_line_width"]
        ),
    }


def draw_normalized_version_box(ax, x_left, x_right, y_vals, fiducial_val, style):
    """Draw a single version box for normalized data.

    Draws a rectangle spanning the range of values +/- 1 sigma (where sigma=1
    by construction for normalized data), with a fiducial reference line.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x_left, x_right : float
        Left and right edges of box.
    y_vals : array-like
        Normalized y values for all versions at this bin.
    fiducial_val : float
        Fiducial version's y value for the reference line.
    style : dict
        Styling dict from get_box_style().
    """
    y_vals = np.asarray(y_vals)
    box_bottom = y_vals.min()
    box_top = y_vals.max()

    rect = Rectangle(
        (x_left, box_bottom),
        x_right - x_left,
        box_top - box_bottom,
        facecolor="none",
        edgecolor=style["edge_color"],
        linewidth=style["edge_linewidth"],
        zorder=1,
    )
    ax.add_patch(rect)

    ax.hlines(
        fiducial_val,
        x_left,
        x_right,
        colors=style["fiducial_line_color"],
        linewidth=style["fiducial_line_width"],
        zorder=1,
    )


def draw_normalized_boxes_log_scale(
    ax, x_centers, datasets, y_norm_key, fiducial_idx, x_offset_range, box_style=None
):
    """Draw version boxes for log-scale x-axis (e.g., theta).

    For each bin, draws a box spanning the range of values across versions,
    with a horizontal line at the fiducial version's value.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x_centers : array-like
        Bin centers (theta values).
    datasets : list of dict
        Dataset dicts containing y_norm_key.
    y_norm_key : str
        Key for normalized y values in datasets.
    fiducial_idx : int
        Index of fiducial version in datasets.
    x_offset_range : tuple
        (min, max) multiplicative offsets for data points. Box covers
        this range plus 10% padding.
    box_style : dict, optional
        Style overrides for boxes.
    """
    style = get_box_style(box_style)
    offset_min, offset_max = x_offset_range
    padding = 0.25 * (offset_max - offset_min)
    box_left_factor = offset_min - padding
    box_right_factor = offset_max + padding

    for i, x_i in enumerate(x_centers):
        y_vals = np.array([data[y_norm_key][i] for data in datasets])
        x_left = x_i * box_left_factor
        x_right = x_i * box_right_factor
        draw_normalized_version_box(
            ax, x_left, x_right, y_vals, y_vals[fiducial_idx], style
        )


def draw_normalized_boxes_linear_scale(
    ax, x_centers, datasets, y_norm_key, fiducial_idx, x_offsets, box_style=None
):
    """Draw version boxes for linear-scale x-axis (e.g., COSEBIS modes).

    For each bin, draws a box spanning the range of values across versions,
    with a horizontal line at the fiducial version's value.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    x_centers : array-like
        Bin centers (mode numbers).
    datasets : list of dict
        Dataset dicts containing y_norm_key.
    y_norm_key : str
        Key for normalized y values in datasets.
    fiducial_idx : int
        Index of fiducial version in datasets.
    x_offsets : array-like
        Array of x-offsets used for jittering data points. Box width covers
        this range plus 25% padding.
    box_style : dict, optional
        Style overrides for boxes.
    """
    style = get_box_style(box_style)
    x_offsets = np.asarray(x_offsets)
    box_half_width = np.max(np.abs(x_offsets)) * 1.7

    for i, x_i in enumerate(x_centers):
        y_vals = np.array([data[y_norm_key][i] for data in datasets])
        x_left = x_i - box_half_width
        x_right = x_i + box_half_width
        draw_normalized_version_box(
            ax, x_left, x_right, y_vals, y_vals[fiducial_idx], style
        )


def draw_normalized_boxes_ell_scale(
    ax,
    ell,
    ell_widths,
    datasets,
    y_norm_key,
    fiducial_idx,
    jitter_fraction,
    n_versions,
    box_style=None,
):
    """Draw version boxes for ell-space plots with variable bin widths.

    For each multipole bin, draws a box spanning the range of values across
    versions, with a horizontal line at the fiducial version's value.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    ell : array-like
        Multipole bin centers.
    ell_widths : array-like
        Width of each ell bin.
    datasets : list of dict
        Dataset dicts containing y_norm_key.
    y_norm_key : str
        Key for normalized y values in datasets.
    fiducial_idx : int
        Index of fiducial version in datasets.
    jitter_fraction : float
        Jitter fraction used for offsetting data points.
    n_versions : int
        Number of versions being plotted.
    box_style : dict, optional
        Style overrides for boxes.
    """
    style = get_box_style(box_style)
    # Max jitter is ((n-1)/2) * jitter_fraction; add 15% padding
    box_half_width_factor = ((n_versions - 1) / 2) * jitter_fraction * 1.4

    for i, ell_i in enumerate(ell):
        y_vals = np.array([data[y_norm_key][i] for data in datasets])
        half_width = ell_widths[i] * box_half_width_factor
        x_left = ell_i - half_width
        x_right = ell_i + half_width
        draw_normalized_version_box(
            ax, x_left, x_right, y_vals, y_vals[fiducial_idx], style
        )


def extract_version_number(version_string):
    """Extract short version number from full version string.

    Examples:
        SP_v1.4.5_leak_corr -> v1.4.5
        SP_v1.4.11.2_leak_corr -> v1.4.11.2
        SP_v1.4.5 -> v1.4.5

    Parameters
    ----------
    version_string : str
        Full version string (e.g., "SP_v1.4.5_leak_corr").

    Returns
    -------
    str
        Short version number (e.g., "v1.4.5").
    """
    import re

    match = re.search(r"(v[\d.]+)", version_string)
    return match.group(1) if match else version_string


def iter_version_figures(version_labels, fiducial_version):
    """Iterate over the 9 figure specs for per-version data vector plots.

    Produces specs for:
    - 1 paper figure: fiducial version, leak-corrected, no title
    - 8 dashboard figures: all versions × (corrected + uncorrected), with titles

    Parameters
    ----------
    version_labels : dict
        Mapping from leak-corrected version strings to human-readable labels.
        E.g., {"SP_v1.4.5_leak_corr": "Initial", ...}
    fiducial_version : str
        Fiducial version string (e.g., "SP_v1.4.11.2_leak_corr").

    Yields
    ------
    dict
        Figure specification with keys:
        - filename: output filename (e.g., "figure_v1.4.5.png")
        - version_leak_corr: leak-corrected version string
        - version_uncorr: uncorrected version string
        - leak_corrected: bool
        - title: title string or None (for paper figure)
        - is_paper_figure: bool
    """
    # Paper figure: fiducial, leak-corrected, no title
    yield {
        "filename": "figure.png",
        "version_leak_corr": fiducial_version,
        "version_uncorr": fiducial_version.replace("_leak_corr", ""),
        "leak_corrected": True,
        "title": None,
        "is_paper_figure": True,
    }

    # Dashboard figures: all versions × (corrected + uncorrected)
    # Sort by version string length descending to ensure proper matching
    for version_lc in sorted(version_labels.keys(), key=lambda v: -len(v)):
        version_num = extract_version_number(version_lc)
        label = version_labels[version_lc]
        version_uncorr = version_lc.replace("_leak_corr", "")

        # Leak-corrected figure
        yield {
            "filename": f"figure_{version_num}.png",
            "version_leak_corr": version_lc,
            "version_uncorr": version_uncorr,
            "leak_corrected": True,
            "title": label,
            "is_paper_figure": False,
        }

        # Uncorrected figure
        yield {
            "filename": f"figure_{version_num}_uncorrected.png",
            "version_leak_corr": version_lc,
            "version_uncorr": version_uncorr,
            "leak_corrected": False,
            "title": f"{label} (uncorrected)",
            "is_paper_figure": False,
        }


def get_version_figure_outputs(version_labels):
    """Get list of all per-version figure filenames for Snakemake outputs.

    Parameters
    ----------
    version_labels : dict
        Mapping from leak-corrected version strings to human-readable labels.

    Returns
    -------
    list of str
        List of 9 filenames (1 paper + 8 dashboard figures).
    """
    filenames = ["figure.png"]
    for version_lc in sorted(version_labels.keys(), key=lambda v: -len(v)):
        version_num = extract_version_number(version_lc)
        filenames.append(f"figure_{version_num}.png")
        filenames.append(f"figure_{version_num}_uncorrected.png")
    return filenames
