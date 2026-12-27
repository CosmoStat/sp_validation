"""Template photo-z in the manner of BPZ: CWW+SB templates, the Benitez (2000) HDF-N prior, Madau (1995) absorption."""

from pathlib import Path

import numpy as np

BANDS = "ugriz"
Z = np.arange(0.01, 6.0, 0.02)
N_INTERP = 5


def igm_transmission(wave, z):
    """Mean transmission of the intergalactic medium at observed wavelength `wave` (Angstrom)."""
    tau = np.zeros_like(wave)
    for amp, line in (
        (0.0036, 1215.67),
        (0.0017, 1025.72),
        (0.0012, 972.54),
        (0.00093, 949.74),
    ):
        tau += np.where(wave / (1 + z) < line, amp * (wave / line) ** 3.46, 0)
    c = wave / 911.75
    continuum = (c < 1 + z) & (c > 1)
    xe, y = 1 + z, np.where(continuum, c, 1.0)
    tau += np.where(
        continuum,
        0.25 * y**3 * (xe**0.46 - y**0.46)
        + 9.4 * y**1.5 * (xe**0.18 - y**0.18)
        - 0.7 * y**3 * (y**-1.32 - xe**-1.32)
        - 0.023 * (xe**1.68 - y**1.68),
        0,
    )
    return np.exp(-np.clip(tau, 0, 50))


def flux_grid(sed_dir, filter_files):
    """Template fluxes f_nu relative to r, [type, redshift, band], and the type index of each row.

    `sed_dir` is the SED folder of desc-bpz (it holds CWWSB4.list); `filter_files` maps each
    of u, g, r, i, z to a two-column file of wavelength (Angstrom) and transmission.
    """
    sed_dir = Path(sed_dir)
    curves = []
    for b in BANDS:
        wave, trans = np.loadtxt(filter_files[b], unpack=True)[:2]
        fine = np.linspace(wave.min(), wave.max(), 400)
        curves.append((fine, np.interp(fine, wave, trans)))
    templates = []
    for name in (sed_dir / "CWWSB4.list").read_text().split():
        sed_wave, sed = np.loadtxt(sed_dir / name, unpack=True)
        row = np.empty((len(Z), len(BANDS)))
        for j, (wave, trans) in enumerate(curves):
            norm = np.trapezoid(trans / wave, wave)
            for k, z in enumerate(Z):
                flux = np.interp(wave / (1 + z), sed_wave, sed) * igm_transmission(
                    wave, z
                )
                row[k, j] = np.trapezoid(flux * trans * wave, wave) / norm
        templates.append(row / row[:, 2:3].clip(1e-30))
    grid, types = [], []
    for a in range(len(templates) - 1):
        for q in range(N_INTERP):
            grid.append(
                templates[a] * (1 - q / N_INTERP) + templates[a + 1] * q / N_INTERP
            )
            types.append(a + q / N_INTERP)
    grid.append(templates[-1])
    types.append(len(templates) - 1)
    return np.array(grid), np.array(types)


def prior(mag, types):
    """p(z, type | magnitude), Benitez (2000) table 1: one elliptical, two spirals, the rest starbursts."""
    dm = np.clip(mag, 20, 32) - 20
    n_starburst = int(types.max()) + 1 - 3
    shapes = (
        [(2.465, 0.431, 0.0913)]
        + [(1.806, 0.390, 0.0636)] * 2
        + [(0.906, 0.0626, 0.123)] * n_starburst
    )
    fractions = [0.35 * np.exp(-0.45 * dm)] + [0.25 * np.exp(-0.147 * dm)] * 2
    fractions += [(1 - sum(fractions)) / n_starburst] * n_starburst
    per_type = []
    for (alpha, z0, km), frac in zip(shapes, fractions):
        p = Z**alpha * np.exp(-np.clip((Z / (z0 + km * dm)) ** alpha, 0, 700))
        p /= p.sum()
        p[p < 1e-2 / len(Z)] = 0
        per_type.append(p / p.sum() * frac)
    out = np.empty((len(types), len(Z)))
    for i, t in enumerate(types):
        a, q = int(t), t - int(t)
        out[i] = per_type[a] * (1 - q) + (per_type[a + 1] * q if q else 0)
    return out


def photoz(flux, err, mag_r, grid, types, zero_points, floor=0.05, chunk=1500):
    """Redshift at the peak of the posterior. The last axis of all inputs is the band; pass fewer bands to drop some."""
    flux = (flux * zero_points).astype("f8")
    err = np.hypot(err * zero_points, floor * np.abs(flux))
    g = grid.reshape(-1, grid.shape[-1]).astype("f4")
    mag_bin = np.clip(np.round((mag_r - 18) / 0.1).astype(int), 0, 80)
    log_prior = {
        k: np.log(prior(18 + 0.1 * k, types) + 1e-300).ravel().astype("f4")
        for k in np.unique(mag_bin)
    }
    z_peak = np.empty(len(flux))
    order = np.argsort(mag_bin)
    for i in range(0, len(flux), chunk):
        k = order[i : i + chunk]
        w = (1 / err[k] ** 2).astype("f4")
        cross, norm = (w * flux[k].astype("f4")) @ g.T, w @ (g * g).T
        logp = 0.5 * np.where(cross > 0, cross, 0) ** 2 / norm
        logp += np.stack([log_prior[b] for b in mag_bin[k]])
        logp -= logp.max(1, keepdims=True)
        z_peak[k] = Z[np.exp(logp).reshape(len(k), len(types), len(Z)).sum(1).argmax(1)]
    return z_peak


def fit_zero_points(flux, z_spec, grid, n_iter=4):
    """Flux factors per band (r fixed to 1) that bring galaxies with spectra onto the templates."""
    zp = np.ones(len(BANDS))
    template = grid[
        :, np.clip(np.round((z_spec - Z[0]) / 0.02).astype(int), 0, len(Z) - 1), :
    ]
    rows = np.arange(len(z_spec))
    for _ in range(n_iter):
        f = flux * zp
        w = 1 / (0.05 * np.abs(f)) ** 2
        amp = (w * f * template).sum(2) / (w * template**2).sum(2)
        best = (w * (f - amp[..., None] * template) ** 2).sum(2).argmin(0)
        ratio = np.median(amp[best, rows][:, None] * template[best, rows] / f, axis=0)
        zp *= ratio / ratio[2]
    return zp
