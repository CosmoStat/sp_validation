"""The shift of n(z) that a clustering-redshift fit reports, for a changed n(z) known from a mock.

The fit sees one window in redshift per source bin and has a free amplitude, so changes of the
true mean that come from outside the window (a distant tail, for example) do not enter.
"""

import numpy as np

WINDOWS = ((0.05, 0.55), (0.2, 0.75), (0.35, 1.0), (0.55, 1.5))
SLICE = 0.05


def window_shift(changed, reference, dz, window, weights="even"):
    """Fit `changed` with b (n - d n') over `window`, n being `reference`; return d.

    Both histograms start at z = 0 with bins of width `dz`. `weights="even"` gives every
    redshift slice the same error, "poisson" a variance that follows the reference.
    """
    zc = (np.arange(len(reference)) + 0.5) * dz
    kernel = np.exp(-0.5 * np.arange(-3, 4) ** 2)
    kernel /= kernel.sum()

    def smooth(x):
        return np.convolve(x / x.sum() / dz, kernel, "same")

    n0, n1 = smooth(reference), smooth(changed)
    slope = -np.gradient(n0, dz)
    x = np.arange(window[0] + SLICE / 2, window[1], SLICE)
    a, g, y = (np.interp(x, zc, v) for v in (n0, slope, n1))
    w = np.ones(len(x)) if weights == "even" else 1 / (a + 0.1 * n0.max())
    design = np.c_[a, g]
    p = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * y))
    return p[1] / p[0]
