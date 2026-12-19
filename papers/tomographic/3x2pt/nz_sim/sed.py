"""Physical 5-band (u, g, r, i, z) galaxy SED model, survey photometry, and template photo-z."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import InjectionSpec

# Band order: u, g, r, i, z (CFHT MegaCam / Pan-STARRS / HSC / UNIONS-like)
BAND_NAMES = ("u", "g", "r", "i", "z")
BAND_CENTERS_A = np.array([3700.0, 4800.0, 6250.0, 7650.0, 8950.0])
BAND_WIDTHS_A = np.array([580.0, 1300.0, 1280.0, 1450.0, 1350.0])
ZP_FLUX = 23.9  # flux in uJy -> mag = 23.9 - 2.5 log10(F)


def _sed_fnu(lam_rest: np.ndarray, t_idx: int) -> np.ndarray:
    """Smooth, physically grounded rest-frame F_nu(lambda) templates [0=E, 1=Sbc, 2=Scd, 3=Im].

    Carries realistic Lyman break (912 A), Lyman-alpha forest step (1216 A),
    Balmer jump (3646 A), 4000 A break (strongest for E, weak for Im), and
    optical/NIR spectral slope.
    """
    lam = np.asarray(lam_rest, dtype=np.float64)
    x = lam / 5500.0

    # Continuum power-law slope in F_nu: red (positive power) for E -> flat/blue for Im
    slopes = (1.65, 0.95, 0.45, -0.05)
    # 4000 A break drop (ratio blue/red across 3850-4150 A)
    d4000_drop = (0.28, 0.52, 0.72, 0.88)
    # Balmer jump at 3646 A
    balmer_drop = (0.55, 0.65, 0.78, 0.90)
    # UV floor below 2800 A
    uv_power = (2.8, 1.3, 0.5, -0.1)

    f = x ** slopes[t_idx]
    # Smooth 4000 A break
    s4000 = 0.5 * (1.0 + np.tanh((lam - 4000.0) / 110.0))
    f *= d4000_drop[t_idx] + (1.0 - d4000_drop[t_idx]) * s4000
    # Balmer jump
    sbalm = 0.5 * (1.0 + np.tanh((lam - 3646.0) / 80.0))
    f *= balmer_drop[t_idx] + (1.0 - balmer_drop[t_idx]) * sbalm
    # UV roll-off below 2800 A
    uv_mask = lam < 2800.0
    if np.any(uv_mask):
        f[uv_mask] *= (lam[uv_mask] / 2800.0) ** uv_power[t_idx]
    # Lyman-alpha IGM absorption step (1216 A) and Lyman limit (912 A)
    slya = 0.5 * (1.0 + np.tanh((lam - 1216.0) / 35.0))
    f *= 0.25 + 0.75 * slya
    slyc = 0.5 * (1.0 + np.tanh((lam - 912.0) / 20.0))
    f *= 0.01 + 0.99 * slyc
    # Mild optical emission lines for late-type/starburst templates ([OII] 3727, Hbeta/OIII 4959/5007, Halpha 6563)
    if t_idx >= 2:
        ew = 0.12 if t_idx == 2 else 0.30
        for line_lam, amp in ((3727.0, 0.7), (5007.0, 1.0), (6563.0, 0.9)):
            f *= 1.0 + ew * amp * np.exp(-0.5 * ((lam - line_lam) / 35.0) ** 2)
    return f


def _calzetti_k(lam_rest: np.ndarray) -> np.ndarray:
    """Smooth Calzetti-like attenuation law k(lambda) normalized near V-band."""
    lam_um = np.clip(lam_rest / 1e4, 0.10, 2.5)
    return np.clip(2.659 * (-1.857 + 1.040 / lam_um) + 4.05, 0.1, 14.0)


@dataclass
class SEDModel:
    """Precomputed 5-band (u,g,r,i,z) colour-redshift lookup tables and template library."""

    z_table: np.ndarray  # (Nz,)
    t_table: np.ndarray  # (Nt,) continuous spectral type in [0, 3]
    ebv_table: np.ndarray  # (Ne,) E(B-V) in [0, 0.45]
    # Colours relative to r-band: m_b - m_r, shape (Nz, Nt, Ne, 5) with index 2 == 0
    colors_rel_r: np.ndarray
    # Template flux library normalized to unit L2 norm for fast MAP photo-z
    tpl_z: np.ndarray  # (K,)
    tpl_t: np.ndarray  # (K,)
    tpl_flux: np.ndarray  # (K, 5) relative F_nu normalized to r=1

    @classmethod
    def build(cls) -> "SEDModel":
        """Precompute synthetic AB colours over (z, T, E(B-V)) in ~0.1 s."""
        z_table = np.linspace(0.0, 2.2, 221)
        t_table = np.linspace(0.0, 3.0, 31)
        ebv_table = np.linspace(0.0, 0.45, 10)

        lam_obs = np.linspace(2800.0, 10800.0, 800)
        # Smooth super-Gaussian filter responses T_b(lam_obs)
        trans = np.zeros((5, len(lam_obs)))
        for b in range(5):
            u = (lam_obs - BAND_CENTERS_A[b]) / (0.5 * BAND_WIDTHS_A[b])
            trans[b] = np.exp(-0.5 * (u**6))
            # AB flux weighting d(ln lam) = dlam / lam
            trans[b] /= np.trapezoid(trans[b] / lam_obs, lam_obs)

        # Base 4 templates on rest wavelength
        colors = np.zeros((len(z_table), len(t_table), len(ebv_table), 5), dtype=np.float32)
        for iz, z in enumerate(z_table):
            lam_rest = lam_obs / (1.0 + z)
            base_fnu = np.stack([_sed_fnu(lam_rest, k) for k in range(4)], axis=0)
            k_dust = _calzetti_k(lam_rest)
            for ie, ebv in enumerate(ebv_table):
                att = 10.0 ** (-0.4 * ebv * k_dust)
                f_att = base_fnu * att[None, :]  # (4, Nlam)
                # Band-integrated AB F_nu for the 4 base templates: (4, 5)
                band_f = np.trapezoid(
                    f_att[:, None, :] * (trans / lam_obs)[None, :, :],
                    lam_obs,
                    axis=-1,
                )
                # Interpolate continuously along spectral type t in [0, 3]
                for it, tval in enumerate(t_table):
                    lo = min(int(np.floor(tval)), 2)
                    frac = tval - lo
                    ft = (1.0 - frac) * band_f[lo] + frac * band_f[lo + 1]
                    ft = np.maximum(ft, 1e-30)
                    mag_rel_r = -2.5 * np.log10(ft / ft[2])
                    colors[iz, it, ie] = mag_rel_r

        # Build compact template library for vectorized template photo-z
        # 60 z nodes x 5 spectral/dust mixes = 300 templates
        tz = np.linspace(0.02, 1.75, 60)
        tt_ebv = [
            (0.0, 0.05),
            (0.7, 0.08),
            (1.4, 0.10),
            (2.1, 0.12),
            (2.8, 0.08),
        ]
        tpl_z_list, tpl_t_list, tpl_f_list = [], [], []
        for z in tz:
            iz = int(np.argmin(np.abs(z_table - z)))
            for tval, ebv in tt_ebv:
                it = int(np.argmin(np.abs(t_table - tval)))
                ie = int(np.argmin(np.abs(ebv_table - ebv)))
                col = colors[iz, it, ie]
                tpl_z_list.append(z)
                tpl_t_list.append(tval)
                tpl_f_list.append(10.0 ** (-0.4 * col))
        return cls(
            z_table=z_table,
            t_table=t_table,
            ebv_table=ebv_table,
            colors_rel_r=colors,
            tpl_z=np.asarray(tpl_z_list, dtype=np.float32),
            tpl_t=np.asarray(tpl_t_list, dtype=np.float32),
            tpl_flux=np.asarray(tpl_f_list, dtype=np.float32),
        )

    def true_magnitudes(
        self,
        z_true: np.ndarray,
        t_type: np.ndarray,
        ebv: np.ndarray,
        mag_r: np.ndarray,
        rng: np.random.Generator,
        *,
        intrinsic_scatter: float = 0.045,
        chunk: int = 500_000,
    ) -> np.ndarray:
        """Compute true 5-band AB magnitudes (N, 5) with linear z/T/E(B-V) interpolation."""
        n = len(z_true)
        out = np.empty((n, 5), dtype=np.float32)
        dz = self.z_table[1] - self.z_table[0]
        dt = self.t_table[1] - self.t_table[0]
        de = self.ebv_table[1] - self.ebv_table[0]
        nz, nt, ne = len(self.z_table), len(self.t_table), len(self.ebv_table)

        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            zf = np.clip((z_true[s:e] - self.z_table[0]) / dz, 0.0, nz - 1.0001)
            tf = np.clip((t_type[s:e] - self.t_table[0]) / dt, 0.0, nt - 1.0001)
            ef = np.clip((ebv[s:e] - self.ebv_table[0]) / de, 0.0, ne - 1.0001)
            iz = zf.astype(np.int32)
            it = tf.astype(np.int32)
            ie = ef.astype(np.int32)
            fz = (zf - iz)[:, None]
            ft = (tf - it)[:, None]
            # Bilinear in (z, T), nearest-ish linear in E(B-V)
            c00 = self.colors_rel_r[iz, it, ie]
            c10 = self.colors_rel_r[iz + 1, it, ie]
            c01 = self.colors_rel_r[iz, it + 1, ie]
            c11 = self.colors_rel_r[iz + 1, it + 1, ie]
            col = (
                (1.0 - fz) * (1.0 - ft) * c00
                + fz * (1.0 - ft) * c10
                + (1.0 - fz) * ft * c01
                + fz * ft * c11
            )
            if intrinsic_scatter > 0:
                col = col + rng.normal(0.0, intrinsic_scatter, col.shape).astype(np.float32)
                col[:, 2] = 0.0
            out[s:e] = mag_r[s:e, None] + col
        return out

    def observe_photometry(
        self,
        mag_true: np.ndarray,
        depth_5sig: np.ndarray,
        zp_offset: np.ndarray,
        rng: np.random.Generator,
        *,
        kappa: np.ndarray | None = None,
        apply_flux_mag: bool = False,
        chunk: int = 500_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert true mags to noisy observed mags, mag errors, and r-band S/N.

        Adds flux-space Gaussian sky noise determined by local 5-sigma depth,
        plus optional zero-point shifts and lensing flux magnification (1 + 2 kappa).
        """
        n = len(mag_true)
        mag_obs = np.empty((n, 5), dtype=np.float32)
        mag_err = np.empty((n, 5), dtype=np.float32)
        snr_r = np.empty(n, dtype=np.float32)
        coef = 2.5 / np.log(10.0)

        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            m_eff = mag_true[s:e].astype(np.float64) + zp_offset[s:e]
            if apply_flux_mag and kappa is not None:
                # mu = (1 - kappa)^(-2) ~ 1 + 2 kappa => dm = -2.5 log10(mu)
                mu = np.clip(1.0 + 2.0 * kappa[s:e], 0.5, 2.0)
                m_eff = m_eff - 2.5 * np.log10(mu)[:, None]
            flux = 10.0 ** (-0.4 * (m_eff - ZP_FLUX))
            sigma_f = 0.2 * (10.0 ** (-0.4 * (depth_5sig[s:e].astype(np.float64) - ZP_FLUX)))
            # Small 1% calibration noise floor so bright galaxies have realistic ~0.01 mag errors
            sigma_f = np.hypot(sigma_f, 0.012 * flux)
            f_obs = flux + rng.normal(0.0, 1.0, flux.shape) * sigma_f
            snr_r[s:e] = (f_obs[:, 2] / sigma_f[:, 2]).astype(np.float32)
            # Soft flux floor at 0.2 sigma_f for undetected bands (Lupton-like finite mags)
            f_safe = np.maximum(f_obs, 0.2 * sigma_f)
            mag_obs[s:e] = (ZP_FLUX - 2.5 * np.log10(f_safe)).astype(np.float32)
            mag_err[s:e] = np.clip(coef * sigma_f / f_safe, 0.005, 1.5).astype(np.float32)
        return mag_obs, mag_err, snr_r

    def estimate_photoz(
        self,
        mag_obs: np.ndarray,
        mag_err: np.ndarray,
        *,
        is_lens: bool = False,
        chunk: int = 200_000,
        nthreads: int = 1,
    ) -> np.ndarray:
        """Fast multithreaded vectorized MAP template-fitting photo-z (BPZ/zsed-like)."""
        from concurrent.futures import ThreadPoolExecutor

        n = len(mag_obs)
        z_phot = np.empty(n, dtype=np.float32)
        T = self.tpl_flux.astype(np.float32)  # (K, 5)
        T2 = T * T  # (K, 5)
        tz = self.tpl_z.astype(np.float32)  # (K,)
        coef = np.float32(2.5 / np.log(10.0))

        def _worker(bounds: tuple[int, int]) -> None:
            s, e = bounds
            m = mag_obs[s:e].astype(np.float32, copy=False)
            me = np.maximum(mag_err[s:e].astype(np.float32, copy=False), np.float32(0.015))
            mr = m[:, 2]
            f = np.power(np.float32(10.0), np.float32(-0.4) * (m - mr[:, None]))
            sf = np.maximum(f * (me / coef), np.float32(0.015))
            ivar = np.float32(1.0) / (sf * sf)

            f_ivar = f * ivar
            num = f_ivar @ T.T
            den = ivar @ T2.T
            f2_ivar = np.sum(f * f_ivar, axis=1, keepdims=True)
            chi2 = f2_ivar - (np.maximum(num, np.float32(0.0)) ** 2) / np.maximum(
                den, np.float32(1e-12)
            )

            if is_lens:
                z_med = np.clip(
                    np.float32(0.06)
                    + np.float32(0.145) * np.maximum(mr - np.float32(17.8), np.float32(0.0)),
                    np.float32(0.05),
                    np.float32(0.65),
                )
                inv_sig2 = np.float32(1.0 / (0.14 * 0.14))
            else:
                z_med = np.clip(
                    np.float32(0.18)
                    + np.float32(0.21) * np.maximum(mr - np.float32(20.4), np.float32(0.0)),
                    np.float32(0.12),
                    np.float32(1.25),
                )
                inv_sig2 = np.float32(1.0 / (0.32 * 0.32))
            dz = tz[None, :] - z_med[:, None]
            logp = np.float32(-0.5) * (chi2 + (dz * dz) * inv_sig2)
            logp -= np.max(logp, axis=1, keepdims=True)
            w = np.exp(np.clip(logp, np.float32(-40.0), np.float32(0.0)))
            w_sum = np.sum(w, axis=1)
            z_phot[s:e] = (w @ tz) / np.maximum(w_sum, np.float32(1e-30))

        ranges = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        workers = min(max(int(nthreads), 1), 16, len(ranges))
        if workers <= 1:
            for r in ranges:
                _worker(r)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_worker, ranges))
        return z_phot


def source_dndz_pdf(z: np.ndarray) -> np.ndarray:
    """UNIONS v2.0.0-like total source redshift distribution on z in [0.02, 1.95]."""
    z = np.asarray(z, dtype=np.float64)
    # Smooth Smail-like profile matching UNIONS v2.0.0 total n(z) (mean ~ 0.57, 4 bins ~ 0.29, 0.46, 0.61, 0.92)
    pdf = (z**1.50) * np.exp(-((z / 0.45) ** 1.42))
    # Smooth cutoff approaching z = 1.95 so 100% of galaxies sit strictly inside lightcone shells (zmax=2.05)
    taper = 0.5 * (1.0 - np.tanh((z - 1.72) / 0.08))
    pdf = np.where((z >= 0.02) & (z <= 1.94), pdf * taper, 0.0)
    norm = np.trapezoid(pdf, z)
    return pdf / norm if norm > 0 else pdf


def lens_dndz_pdf(z: np.ndarray) -> np.ndarray:
    """LSx v0.92-like parent lens redshift distribution covering z in [0.02, 0.72]."""
    z = np.asarray(z, dtype=np.float64)
    pdf = (z**1.65) * np.exp(-((z / 0.31) ** 2.4))
    taper = 0.5 * (1.0 - np.tanh((z - 0.62) / 0.04))
    pdf = np.where((z >= 0.02) & (z <= 0.72), pdf * taper, 0.0)
    norm = np.trapezoid(pdf, z)
    return pdf / norm if norm > 0 else pdf


def sample_source_properties(
    z_true: np.ndarray,
    rng: np.random.Generator,
    inj: InjectionSpec,
    *,
    is_spec_cal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw physical (spectral type T, E(B-V), true r-mag, true angular size arcsec) given z_true."""
    n = len(z_true)
    # Spectral type shifts bluer at higher z
    t_mean = np.clip(0.75 + 1.25 * z_true, 0.35, 2.65)
    t_type = np.clip(t_mean + rng.normal(0.0, 0.60, n), 0.0, 3.0).astype(np.float32)
    ebv = np.clip(rng.gamma(2.0, 0.05, n), 0.0, 0.40).astype(np.float32)
    # Apparent r-band magnitude correlates with z_true (realistic UNIONS depth limit r ~ 24.0)
    mr_mean = 21.85 + 2.65 * np.log10(np.maximum(z_true, 0.05) / 0.40)
    mag_r = np.clip(mr_mean + rng.normal(0.0, 0.65, n), 18.0, 25.2).astype(np.float32)
    # Angular half-light radius in arcsec (resolved UNIONS galaxies)
    ln_r = np.log(0.46) - 0.13 * (mag_r - 22.5) + rng.normal(0.0, 0.22, n)
    size = np.exp(np.clip(ln_r, np.log(0.16), np.log(2.5))).astype(np.float32)
    return t_type, ebv, mag_r, size


def sample_lens_properties(
    z_true: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw physical LSx-like lens (T, E(B-V), true r-mag) given z_true."""
    n = len(z_true)
    # LSx lenses: predominantly red/early-type and early spirals with high S/N
    t_mean = np.clip(0.35 + 0.50 * z_true, 0.1, 1.4)
    t_type = np.clip(t_mean + rng.normal(0.0, 0.35, n), 0.0, 2.4).astype(np.float32)
    ebv = np.clip(rng.gamma(1.6, 0.04, n), 0.0, 0.28).astype(np.float32)
    mr_mean = 19.3 + 3.1 * np.log10(np.maximum(z_true, 0.04) / 0.25)
    mag_r = np.clip(mr_mean + rng.normal(0.0, 0.40, n), 16.5, 21.8).astype(np.float32)
    return t_type, ebv, mag_r


def apply_outlier_colour_confusion(
    z_true: np.ndarray,
    mag_r: np.ndarray,
    t_type: np.ndarray,
    rng: np.random.Generator,
    inj: InjectionSpec,
    *,
    is_lens: bool = False,
    is_spec_cal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (z_for_sed, mag_r_adj, outlier_flag) implementing physical Lyman/Balmer colour degeneracy.

    For Injection 5, a fraction of high-z galaxies emit colours mimicking low-z templates
    (and vice versa for sources), causing BOTH template photo-z AND SOM cells to misplace them
    unless the deep spec-z sample equally represents the degenerate sub-population.
    """
    z_sed = z_true.copy()
    mr_out = mag_r.copy()
    flag = np.zeros(len(z_true), dtype=bool)
    if not inj.outlier_injection:
        return z_sed, mr_out, flag

    rep = inj.outlier_specz_underrep if is_spec_cal else 1.0
    if is_lens:
        # High-z interlopers (z_true > 0.72) masquerading as L2-L4 lenses (z_sed in 0.18-0.44)
        hi = z_true > 0.70
        if np.any(hi) and inj.lens_highz_outlier_frac > 0:
            # High-z lens parent tail was injected in catalogues.py; these all masquerade as lenses
            sel = hi & (rng.random(len(z_true)) < rep)
            z_sed[sel] = rng.uniform(0.18, 0.44, int(np.sum(sel))).astype(np.float32)
            mr_out[sel] = np.clip(
                19.6 + 2.2 * (z_sed[sel] - 0.25) + rng.normal(0.0, 0.25, int(np.sum(sel))),
                18.2,
                21.1,
            ).astype(np.float32)
            flag[sel] = True
    else:
        # Sources: (a) high-z (z > 0.95) galaxies mimicking low-z (z ~ 0.22-0.48)
        hi = z_true > 0.95
        if np.any(hi) and inj.source_highz_outlier_frac > 0:
            p_hi = min(0.65, inj.source_highz_outlier_frac * 2.4) * rep
            sel = hi & (rng.random(len(z_true)) < p_hi)
            z_sed[sel] = rng.uniform(0.20, 0.48, int(np.sum(sel))).astype(np.float32)
            mr_out[sel] = np.clip(
                21.2 + rng.normal(0.0, 0.4, int(np.sum(sel))), 19.5, 22.8
            ).astype(np.float32)
            flag[sel] = True
        # (b) low-z (z < 0.35) dusty galaxies mimicking high-z (z ~ 0.75-1.15)
        lo = z_true < 0.35
        if np.any(lo) and inj.source_lowz_outlier_frac > 0:
            p_lo = min(0.45, inj.source_lowz_outlier_frac * 1.8) * rep
            sel = lo & (~flag) & (rng.random(len(z_true)) < p_lo)
            z_sed[sel] = rng.uniform(0.75, 1.15, int(np.sum(sel))).astype(np.float32)
            mr_out[sel] = np.clip(
                22.7 + rng.normal(0.0, 0.4, int(np.sum(sel))), 21.5, 23.9
            ).astype(np.float32)
            flag[sel] = True
    return z_sed, mr_out, flag
