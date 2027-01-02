"""The scorecard measurement: one patch catalogue in, its data vectors out.

:func:`measure` takes a galaxy table and a star table in the columns of
:mod:`sp_validation.scorecard.catalogues` and returns a JSON-ready dict. It
reads no files and knows nothing of which catalogue it is given, so data (the
release or a stack) and mock twins go through exactly the same code. The CLI
measures one catalogue directory::

    python -m sp_validation.scorecard.measure CATDIR --nz RELEASE/nz \
        --npatch-from RELEASE_PATCH/meta.json --out measured.json

Blinding. With ``blind=True`` (the default; data must always use it) no
galaxy E-mode statistic leaves this module: ξ± are formed inside
:func:`bmodes` only to derive B-mode statistics and are dropped there,
COSEBIs E_n are discarded on return from the transform, and pseudo-Cℓ keep
only the BB spectrum. B-mode statistics are invariant under the UNIONS blind,
which shifts E-type theory rows only. ξ_sys/ξ₊ is a ratio to the *theory* ξ₊
of the release n(z), as in the v2.0.1 leakage measurement. ``blind=False``
(mocks only) also returns ξ±, E_n and EE.
"""

import argparse
import json
import math
from pathlib import Path

import healpy as hp
import numpy as np
import treecorr
from scipy import stats

from sp_validation import ccds

SAMPLES = ("all", "bin1", "bin2", "bin3", "bin4")
# PSF-star magnitudes scored (v2.0.1 selects none fainter than 22.0), the
# clean reference range, and the faint slice a stack may add, kept as a
# purity line.
STAR_MAG = (18.0, 22.0)
STAR_MAG_CLEAN = (19.5, 21.25)
STAR_MAG_FAINT = (22.0, 22.5)
MAG_EDGES = np.array([16.5, 17.5, 18.5, 19.5, 20.5, 21.25, 22.0, 22.5, 23.5])
# Seed of the k-means jackknife regions, so a catalogue's errors and PTEs
# are reproducible.
JACKKNIFE_SEED = 20261213
CCD_NX, CCD_NY = 2048, 4612
STAR_LEAKAGE_PARAMS = {
    "ra_col": "RA",
    "dec_col": "Dec",
    "w_col": "w",
    "e1_col": "e1",
    "e2_col": "e2",
    "ra_PSF_col": "RA",
    "dec_PSF_col": "DEC",
    "e1_PSF_col": "HSM_G1_PSF",
    "e2_PSF_col": "HSM_G2_PSF",
    "e1_star_col": "HSM_G1_STAR",
    "e2_star_col": "HSM_G2_STAR",
    "PSF_size": "HSM_T_PSF",
    "star_size": "HSM_T_STAR",
    "R11": None,
    "R22": None,
    "ra_units": "deg",
    "dec_units": "deg",
}
RHO_NAMES = {
    (0, 0): "rho0",
    (1, 1): "rho1",
    (0, 1): "rho2",
    (2, 2): "rho3",
    (1, 2): "rho4",
    (0, 2): "rho5",
}
COSEBIS_CUTS = (
    (1.0, 250.0),
    (1.0, 12.0),
    (1.0, 20.0),
    (83.0, 250.0),
)
# Pseudo-Cℓ bandpower edges: square-root-like spacing whose unions are the
# B-mode bands of v2.0.1's survey-wide budget (unions/v2-1-0-run/bmode-targets).
CL_EDGES = (
    100,
    200,
    300,
    450,
    650,
    1000,
    1250,
    1500,
    1750,
    2048,
    2374,
    2700,
    3072,
    3584,
    4096,
)
#: Bandpower edges of the tomographic spectra, the range their amplitude averages, and the bin pairs.
PAIR_EDGES = (100, 300, 450, 650, 1000, 1300, 1600, 2048)
PAIR_RANGE = (300, 1600)
BIN_PAIRS = tuple((a, b) for a in range(1, 5) for b in range(a, 5))
# Galaxies that carry B in v2.0.1 whatever their tomographic bin.
BRIGHT_SNR = 45
CL_BANDS = (
    (300, 1000),
    (1000, 1500),
    (1500, 2048),
    (2048, 2700),
    (2700, 4096),
    (1000, 2048),
    (1000, 4096),
)
# Neighbour radii (arcsec) of the close-pair BB floor; at ~11 galaxies per
# arcmin² nearly every galaxy has a neighbour within 15″.
CLOSE_PAIR_RADII = (2.0, 3.0, 5.0)
# Pure-mode ξ_B bins whose B signal v2.0.1 carries survey-wide: ξ_B+ on the
# first, ξ_B− on the third (0.4-dex bins, geomspace(1, 250, 7)).
XIB_SIGNAL = (("xip_B", 0, "1_2.5"), ("xim_B", 2, "6.3_15.8"))


def sample(gal, name):
    """Columns of one sample: ``all`` uses the whole-sample ``e``, ``binK``
    the bin-calibrated ``g`` of bin K."""
    if name == "all":
        m = np.ones(len(gal), bool)
        e1, e2 = gal["e1"].to_numpy()[m], gal["e2"].to_numpy()[m]
    else:
        m = gal["TOM_BIN_ID"].to_numpy() == int(name[3:])
        e1, e2 = gal["g1"].to_numpy()[m], gal["g2"].to_numpy()[m]
    out = {
        c: gal[c].to_numpy()[m].astype(float)
        for c in ("RA", "Dec", "w", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR")
    }
    out.update(
        e1=e1.astype(float), e2=e2.astype(float), TILE_KEY=gal["TILE_KEY"].to_numpy()[m]
    )
    return out


def occupied_area(ra, dec, nside=4096):
    return len(np.unique(hp.ang2pix(nside, ra, dec, lonlat=True))) * hp.nside2pixarea(
        nside, degrees=True
    )


def jackknife(values_by_group):
    """Delete-one jackknife mean and error of per-group (sum, weight) pairs."""
    s, w = values_by_group
    tot = s.sum(axis=0) / w.sum()
    loo = (
        (s.sum(axis=0) - s) / (w.sum() - w)[:, None]
        if s.ndim == 2
        else (s.sum() - s) / (w.sum() - w)
    )
    n = len(w)
    err = np.sqrt((n - 1) / n * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
    return tot, err


def one_point_alpha(e, p, w, tile, loo=False):
    """One-point leakage: the weighted regression slope of shear on the PSF
    ellipticity at each galaxy, both components pooled, means removed, with a
    delete-one-tile jackknife. ``e`` and ``p`` are (2, n). ``loo`` also
    returns the delete-one-tile slopes, by sorted tile."""
    _, g = np.unique(tile, return_inverse=True)
    sums = np.stack(
        [np.bincount(g, w)]
        + [
            np.bincount(g, w * x)
            for x in (
                e[0],
                e[1],
                p[0],
                p[1],
                e[0] * p[0],
                e[1] * p[1],
                p[0] ** 2,
                p[1] ** 2,
            )
        ],
        axis=1,
    )

    def slope(t):
        sw, se1, se2, sp1, sp2, sep1, sep2, spp1, spp2 = t.T
        num = sep1 - se1 * sp1 / sw + sep2 - se2 * sp2 / sw
        den = spp1 - sp1**2 / sw + spp2 - sp2**2 / sw
        return num / den

    a = float(slope(sums.sum(axis=0)[None])[0])
    jk = slope(sums.sum(axis=0) - sums)
    n = len(jk)
    out = dict(
        alpha=a,
        sigma_alpha=float(math.sqrt((n - 1) / n * np.sum((jk - jk.mean()) ** 2))),
    )
    if loo:
        out["loo"] = jk
    return out


def alpha_difference(ea, pa, eb, pb, w, tile):
    """``α_a − α_b`` of two one-point slopes on the same galaxies (each shear
    on its own regressor), with the delete-one-tile jackknife of the
    difference."""
    a = one_point_alpha(ea, pa, w, tile, loo=True)
    b = one_point_alpha(eb, pb, w, tile, loo=True)
    d = a["loo"] - b["loo"]
    n = len(d)
    return dict(
        delta=a["alpha"] - b["alpha"],
        sigma=float(math.sqrt((n - 1) / n * np.sum((d - d.mean()) ** 2))),
    )


# Size classes of the one-point α (T/T_PSF): bin 4's v2.0.x excess sits in
# 3 < T/T_PSF ≤ 9 (unions/psf/leakage/size-bound-9-shifts-alpha-up).
SIZE_SPLITS = (("le3", 0.0, 3.0), ("3_9", 3.0, 9.0), ("gt9", 9.0, np.inf))


def alpha_by_size(e, p, w, tile, size):
    """One-point α per :data:`SIZE_SPLITS` class of ``size`` (T/T_PSF), with
    each class's share of the weight."""
    out = {}
    for name, lo, hi in SIZE_SPLITS:
        m = (size > lo) & (size <= hi)
        if m.sum() < 100:
            continue
        r = one_point_alpha(e[:, m], p[:, m], w[m], tile[m])
        out[name] = dict(
            alpha=r["alpha"],
            sigma_alpha=r["sigma_alpha"],
            weight_fraction=float(w[m].sum() / w.sum()),
            n=int(m.sum()),
        )
    return out


def shear_info(s, area):
    """Counts, n_eff, σ_e, information density, mean shear and the one-point
    leakage slope, with tile jackknife errors."""
    w, e1, e2 = s["w"], s["e1"], s["e2"]
    sw, sw2 = w.sum(), (w**2).sum()
    _, g = np.unique(s["TILE_KEY"], return_inverse=True)
    sums = np.stack([np.bincount(g, w * e1), np.bincount(g, w * e2)], axis=1)
    mean, err = jackknife((sums, np.bincount(g, w)))
    n_eff = sw**2 / sw2 / (area * 3600)
    sigma_e = math.sqrt(np.sum(w**2 * (e1**2 + e2**2)) / (2 * sw2))
    return dict(
        n_gal=int(len(w)),
        area_deg2=area,
        n_eff=n_eff,
        sigma_e=sigma_e,
        information=n_eff / sigma_e**2,
        mean_e1=mean[0],
        mean_e2=mean[1],
        sigma_mean_e1=err[0],
        sigma_mean_e2=err[1],
        n_tiles=int(g.max() + 1),
        mean_snr=float(np.average(s["SNR"], weights=w)),
        mean_size_ratio=float(np.average(s["SIZE_RATIO"], weights=w)),
        one_point=one_point_alpha(
            np.array([e1, e2]), np.array([s["e1_PSF"], s["e2_PSF"]]), w, s["TILE_KEY"]
        ),
    )


def select_stars(st):
    """PSF stars with good HSM moments and |1 - T_PSF/T_star| < 0.3 (the
    v2.0.1 leakage selection)."""
    t_s, t_p = st["HSM_T_STAR"].to_numpy(float), st["HSM_T_PSF"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (
            (st["HSM_FLAG_STAR"].to_numpy() == 0)
            & (st["HSM_FLAG_PSF"].to_numpy() == 0)
            & (t_s > 0)
            & (t_p > 0)
            & (np.abs(1 - t_p / t_s) < 0.3)
            & np.isfinite(
                st["HSM_G1_STAR"].to_numpy(float) + st["HSM_G1_PSF"].to_numpy(float)
            )
        )
    return st[ok].reset_index(drop=True)


def binned(x, y, edges, w=None):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & (x >= a) & (x < b)
        if m.sum() < 30:
            continue
        out.append(
            dict(
                lo=float(a),
                hi=float(b),
                n=int(m.sum()),
                mean=float(np.mean(y[m])),
                median=float(np.median(y[m])),
                se=float(np.std(y[m]) / math.sqrt(m.sum())),
            )
        )
    return out


def star_residuals(st_all):
    """PSF-star counts per CCD and residuals of the PSF model at the stars.

    Everything is measured on the stars of :func:`select_stars` within
    :data:`STAR_MAG`, the magnitudes both v2.0.1 and a stack select, so a
    stack's fainter stars do not enter the comparison; residual summaries
    further drop |δe| ≥ 0.08 or |δT/T| ≥ 0.3 outliers and count them.
    ``clean`` summarises :data:`STAR_MAG_CLEAN`; ``listed_ccds`` the stars on
    the CCDs of ``sp_validation.ccds.RUN1`` (v2.0.1's broken-PSF cut), with their
    outlier fraction; ``faint`` is the purity of
    the :data:`STAR_MAG_FAINT` slice outside the range (outlier fraction and
    δT/T, by exposure seeing). ρ, τ and the star-side slopes take every star
    in range, which is returned."""
    sel_all = select_stars(st_all)
    mag_all = sel_all["MAG"].to_numpy(float)
    d1a, d2a, dTa = _residuals(sel_all)
    core_all = (np.abs(d1a) < 0.08) & (np.abs(d2a) < 0.08) & (np.abs(dTa) < 0.3)
    exp_all = sel_all["EXPOSURE"].to_numpy(np.int64)
    tp_all = sel_all["HSM_T_PSF"].to_numpy(float)
    ue, ie = np.unique(exp_all, return_inverse=True)
    fwhm_all = np.array(
        [2.355 * math.sqrt(np.median(tp_all[ie == i]) / 2) for i in range(len(ue))]
    )[ie]
    fwhm_edges = np.quantile(fwhm_all, np.linspace(0, 1, 7))
    fwhm_edges[-1] += 1e-9

    inr = (mag_all >= STAR_MAG[0]) & (mag_all < STAR_MAG[1])
    sel = sel_all[inr].reset_index(drop=True)
    core = core_all[inr]
    outliers = dict(
        n=int((~core).sum()),
        fraction=float(1 - core.mean()),
        n_dT_over_T_above=int((dTa[inr] >= 0.3).sum()),
        n_dT_over_T_below=int((dTa[inr] <= -0.3).sum()),
    )
    faint = (mag_all >= STAR_MAG_FAINT[0]) & (mag_all < STAR_MAG_FAINT[1])

    def purity(m):
        n = int(m.sum())
        if n < 20:
            return dict(n=n)
        return dict(
            n=n,
            outlier_fraction=float(1 - core_all[m].mean()),
            median_dT_over_T=float(np.median(dTa[m])),
            mean_dT_over_T_core=float(dTa[m & core_all].mean()),
        )

    faint_slice = dict(
        mag=list(STAR_MAG_FAINT),
        fraction_of_selected=float(faint.mean()),
        all=purity(faint),
        by_fwhm=[
            dict(
                lo=float(lo),
                hi=float(hi),
                **purity(faint & (fwhm_all >= lo) & (fwhm_all < hi)),
            )
            for lo, hi in zip(fwhm_edges[:-1], fwhm_edges[1:])
        ],
    )
    st = sel[core].reset_index(drop=True)
    d1, d2, dT = d1a[inr][core], d2a[inr][core], dTa[inr][core]
    mag = st["MAG"].to_numpy(float)
    fwhm = fwhm_all[inr][core]
    p1, p2 = st["HSM_G1_PSF"].to_numpy(float), st["HSM_G2_PSF"].to_numpy(float)
    exp, ccd = st["EXPOSURE"].to_numpy(np.int64), st["CCD_NB"].to_numpy(np.int64)
    unit = exp * 100 + ccd
    _, per_ccd = np.unique(unit, return_counts=True)
    all_units = np.unique(
        st_all["EXPOSURE"].to_numpy(np.int64) * 100
        + st_all["CCD_NB"].to_numpy(np.int64)
    )
    x, y = st["X"].to_numpy(float), st["Y"].to_numpy(float)
    edge = np.minimum(np.minimum(x, CCD_NX - x), np.minimum(y, CCD_NY - y))

    def region(m):
        n = int(m.sum())
        if n < 20:
            return dict(n=n)
        pde = p1[m] * d1[m] + p2[m] * d2[m]
        return dict(
            n=n,
            rms_de=math.sqrt(0.5 * np.mean(d1[m] ** 2 + d2[m] ** 2)),
            mean_de1=float(d1[m].mean()),
            mean_de2=float(d2[m].mean()),
            se_mean_de=float(math.sqrt(0.5 * (d1[m].var() + d2[m].var()) / n)),
            mean_dT_over_T=float(dT[m].mean()),
            median_dT_over_T=float(np.median(dT[m])),
            se_mean_dT_over_T=float(dT[m].std() / math.sqrt(n)),
            rms_dT_over_T=float(math.sqrt(np.mean(dT[m] ** 2))),
            neg_P_dot_de=float(-pde.mean()),
            se_neg_P_dot_de=float(pde.std() / math.sqrt(n)),
        )

    out = dict(
        n_stars_read=int(len(st_all)),
        n_stars_selected=int(len(sel_all)),
        mag_range=list(STAR_MAG),
        n_stars_in_range=int(len(sel)),
        outliers=outliers,
        faint=faint_slice,
        n_stars=int(len(st)),
        n_exposures=int(len(np.unique(exp))),
        n_ccds=int(len(all_units)),
        n_ccds_with_good_stars=int(len(per_ccd)),
        stars_per_ccd_median=float(np.median(per_ccd)),
        stars_per_ccd_mean=float(per_ccd.mean()),
        stars_per_ccd_p10=float(np.percentile(per_ccd, 10)),
        all=region(np.ones(len(st), bool)),
        clean=dict(
            mag=list(STAR_MAG_CLEAN),
            **region((mag >= STAR_MAG_CLEAN[0]) & (mag < STAR_MAG_CLEAN[1])),
        ),
        edge_0_50px=region(edge < 50),
        interior_ge200px=region(edge >= 200),
        de_vs_mag=binned(mag_all[core_all], np.hypot(d1a, d2a)[core_all], MAG_EDGES),
        dT_vs_mag=binned(mag_all[core_all], dTa[core_all], MAG_EDGES),
        dT_vs_edge_px=binned(edge, dT, np.array([0, 50, 100, 200, 500, 1100])),
        de1_vs_edge_px=binned(edge, d1, np.array([0, 50, 100, 200, 500, 1100])),
        dT_vs_fwhm=binned(fwhm, dT, fwhm_edges),
        dT_vs_fwhm_clean=binned(
            fwhm[(mag >= STAR_MAG_CLEAN[0]) & (mag < STAR_MAG_CLEAN[1])],
            dT[(mag >= STAR_MAG_CLEAN[0]) & (mag < STAR_MAG_CLEAN[1])],
            fwhm_edges,
        ),
        de_vs_fwhm=binned(fwhm, np.hypot(d1, d2), fwhm_edges),
        fwhm_median_arcsec=float(np.median(fwhm)),
    )
    keys = ccds.read(ccds.RUN1)
    on_all = ccds.listed(keys, exp_all, sel_all["CCD_NB"].to_numpy(np.int64)) & inr
    if on_all.any():
        out["listed_ccds"] = dict(
            n_ccds=int(
                len(
                    np.unique(
                        exp_all[on_all] * 100
                        + sel_all["CCD_NB"].to_numpy(np.int64)[on_all]
                    )
                )
            ),
            n_stars=int(on_all.sum()),
            outlier_fraction=float(1 - core_all[on_all].mean()),
            **region(ccds.listed(keys, exp, ccd)),
        )
    if "HSM_M4_1_STAR" in st and st["HSM_M4_1_STAR"].notna().any():
        dm1 = (st["HSM_M4_1_STAR"] - st["HSM_M4_1_PSF"]).to_numpy(float)
        dm2 = (st["HSM_M4_2_STAR"] - st["HSM_M4_2_PSF"]).to_numpy(float)
        ok = np.isfinite(dm1 + dm2) & (np.abs(dm1) < 0.5) & (np.abs(dm2) < 0.5)
        out["fourth_moment"] = dict(
            n=int(ok.sum()),
            rms_dM4=float(math.sqrt(0.5 * np.mean(dm1[ok] ** 2 + dm2[ok] ** 2))),
            mean_dM4_1=float(dm1[ok].mean()),
            mean_dM4_2=float(dm2[ok].mean()),
        )
    return out, sel


def _residuals(st):
    """δe₁, δe₂ and δT/T of the PSF model at each star."""
    tp = st["HSM_T_PSF"].to_numpy(float)
    return (
        st["HSM_G1_STAR"].to_numpy(float) - st["HSM_G1_PSF"].to_numpy(float),
        st["HSM_G2_STAR"].to_numpy(float) - st["HSM_G2_PSF"].to_numpy(float),
        (st["HSM_T_STAR"].to_numpy(float) - tp) / tp,
    )


def rho_stats(st, gal_all, npatch, threads):
    """ρ₀–ρ₅ of the PSF stars, star weights matched to the galaxies' sky, with
    jackknife errors."""
    from shear_psf_leakage.rho_tau_cov import star_sky_weights

    ra, dec = st["RA"].to_numpy(float), st["DEC"].to_numpy(float)
    ws = star_sky_weights(
        gal_all["RA"], gal_all["Dec"], gal_all["w"], ra, dec, nside=128, units="deg"
    )
    p = np.array([st["HSM_G1_PSF"], st["HSM_G2_PSF"]], float)
    s = np.array([st["HSM_G1_STAR"], st["HSM_G2_STAR"]], float)
    tp, ts = st["HSM_T_PSF"].to_numpy(float), st["HSM_T_STAR"].to_numpy(float)
    fields = [p, s - p, s * (1 - tp / ts)]
    centres = treecorr.Catalog(
        ra=ra,
        dec=dec,
        ra_units="deg",
        dec_units="deg",
        npatch=npatch,
        rng=np.random.default_rng(JACKKNIFE_SEED),
    ).patch_centers
    cats = [
        treecorr.Catalog(
            ra=ra,
            dec=dec,
            ra_units="deg",
            dec_units="deg",
            w=ws,
            patch_centers=centres,
            g1=f[0] - np.average(f[0], weights=ws),
            g2=f[1] - np.average(f[1], weights=ws),
        )
        for f in fields
    ]
    cfg = dict(
        min_sep=1.0,
        max_sep=250.0,
        nbins=20,
        sep_units="arcmin",
        var_method="jackknife",
        num_threads=threads,
        bin_slop=0.1,
    )
    out = {}
    for (i, j), name in RHO_NAMES.items():
        gg = treecorr.GGCorrelation(cfg)
        gg.process(cats[i], None if i == j else cats[j])
        out[name] = dict(xip=gg.xip.tolist(), sigma=np.sqrt(gg.varxip).tolist())
        out["theta"] = gg.meanr.tolist()
    return out


def xi_theory(z, nz):
    from sp_validation import rho_tau, theory

    return rho_tau.fiducial_xi_pm(z, nz, cosmo=theory.normalize_params(None))


# β, η of the full-survey v2.0.1 τ fit (maximum likelihood, sky-matched; the
# inputs of analyses/v2.0.1-psf-leakage), per sample: the fixed coefficients
# that turn a one-point slope into a galaxy-side α.
BETA_ETA_V201 = {
    "all": (0.9448, 0.8868),
    "bin1": (0.8163, 0.4649),
    "bin2": (0.6478, 0.4470),
    "bin3": (0.9972, 0.6603),
    "bin4": (0.9989, 0.9187),
}


def psf_slopes(s, st):
    """Star-side terms that separate the one-point slope from α. With
    ``e = α p + β (e* − p) + η q``, regressing ``e`` on ``p`` gives
    ``α + β s_de|p + η s_q|p``, where ``s_de|p`` and ``s_q|p`` are the slopes of
    ``e* − p`` and ``q = e*(1 − T_p/T*)`` on ``p`` over the PSF stars, weighted
    to the sample's galaxy density. Also the star-weighted mean δT/T. Errors
    from a delete-one-exposure jackknife."""
    from shear_psf_leakage.rho_tau_cov import star_sky_weights

    ra, dec = st["RA"].to_numpy(float), st["DEC"].to_numpy(float)
    ws = star_sky_weights(s["RA"], s["Dec"], s["w"], ra, dec, nside=128, units="deg")
    p = np.array([st["HSM_G1_PSF"], st["HSM_G2_PSF"]], float)
    es = np.array([st["HSM_G1_STAR"], st["HSM_G2_STAR"]], float)
    tp, ts = st["HSM_T_PSF"].to_numpy(float), st["HSM_T_STAR"].to_numpy(float)
    exp = st["EXPOSURE"].to_numpy()
    keep = ws > 0
    de = one_point_alpha((es - p)[:, keep], p[:, keep], ws[keep], exp[keep])
    q = one_point_alpha((es * (1 - tp / ts))[:, keep], p[:, keep], ws[keep], exp[keep])
    return dict(
        s_de_p=de["alpha"],
        sigma_s_de_p=de["sigma_alpha"],
        s_q_p=q["alpha"],
        sigma_s_q_p=q["sigma_alpha"],
        mean_dT_over_T=float(np.average((ts - tp) / tp, weights=ws)),
    )


def corrected_alpha(a1, sa1, sl, beta, eta):
    """``α_1pt − β s_de|p − η s_q|p`` and its error (β, η held fixed)."""
    a = a1 - beta * sl["s_de_p"] - eta * sl["s_q_p"]
    return a, math.sqrt(
        sa1**2 + (beta * sl["sigma_s_de_p"]) ** 2 + (eta * sl["sigma_s_q_p"]) ** 2
    )


# The τ fit's scales, the same for every catalogue. Beyond ~120′ on a patch
# the analytic V0 is untrustworthy (negative τ₅ variances on the hscz72
# stacks, a near-null mode giving leak-p182 bin 1 χ² 186/55); within it the
# gls σ_α matches the mock-twin scatter to 0–25% (hscz72 twins).
TAU_FIT = dict(theta_max=120.0)


def leakage(s, st, xi_pm, threads, keep_inputs=False, sample_name=None):
    """τ₀,₂,₅ and their α, β, η, c₁, c₂ fit with ξ_sys/ξ₊ against theory ξ₊,
    for one sample. The fit is generalised least squares with the ρ templates
    held fixed (``sp_validation.leakage_fit`` ``gls``): on a single patch the
    templates are noisy enough that the release's ``lsq`` (and a likelihood
    with ``ln det V``) find no stable minimum, while ``gls`` responds linearly
    and without bias to injected α (mock twins). It uses θ ≤ 120′
    (:data:`TAU_FIT`, recorded as ``fit``); ``tau`` and ξ_sys/ξ₊ keep every θ.
    ``one_point`` holds the one-point slope, the star-side slopes of
    :func:`psf_slopes` and the corrected α, with this fit's β, η
    (``alpha_corr``) and with v2.0.1's full-survey ones (``alpha_corr_v201``)."""
    from sp_validation import leakage_fit

    cfg = dict(
        min_sep=1.0,
        max_sep=250.0,
        nbins=20,
        sep_units="arcmin",
        ra_units="deg",
        dec_units="deg",
        min_top=6,
        num_threads=threads,
        bin_slop=min(1.0, 0.01 / (math.log(250.0) / 20)),
    )
    psf = {
        c: st[c].to_numpy(float)
        for c in (
            "RA",
            "DEC",
            "HSM_G1_PSF",
            "HSM_G2_PSF",
            "HSM_G1_STAR",
            "HSM_G2_STAR",
            "HSM_T_PSF",
            "HSM_T_STAR",
        )
    }
    gal = {c: s[c] for c in ("RA", "Dec", "w", "e1", "e2")}
    inp = leakage_fit.measure_sample_inputs(
        gal,
        psf,
        cfg,
        params=STAR_LEAKAGE_PARAMS,
        xi_plus=xi_pm[0],
        xi_minus=xi_pm[1],
        match_rho_sky=True,
        nside=128,
    )
    v0 = inp["v0"]
    ev, U = np.linalg.eigh(v0)
    if ev.min() < 0:
        # The analytic V0 carries eigenvalues down to ~1e-3 of its largest,
        # with rounding of order |most negative|: none below that is trusted.
        v0 = (U * np.maximum(ev, -ev.min())) @ U.T
    tau, X, theta = inp["tau"], inp["design"], inp["theta"]
    m = np.tile(theta <= TAU_FIT["theta_max"], 3)
    f = leakage_fit.fit(tau[m], X[m], v0[np.ix_(m, m)], None, "gls")
    xs, xs_sig, _ = leakage_fit.xi_sys_plus(f["theta"], f["cov"], inp["m_cen"])
    xip_th = np.interp(theta, *xi_pm[0])
    jac = 2.0 * np.einsum("ijb,j->bi", inp["m_cen"], f["theta"][:3])
    c3 = f["cov"][:3, :3]
    bands = {}
    for lo, hi in ((1.0, 250.0), (1.0, 12.0), (83.0, 250.0)):
        band = (theta >= lo) & (theta <= hi)
        grad = np.mean(jac[band] / xip_th[band, None], axis=0)
        bands[f"{lo:g}_{hi:g}"] = dict(
            mean_ratio=float(np.mean(xs[band] / xip_th[band])),
            sigma=float(math.sqrt(max(grad @ c3 @ grad, 0))),
        )
    n = len(theta)
    dof = int(m.sum()) - X.shape[1]
    sig_tau = np.sqrt(np.diag(v0))
    out = {name: float(v) for name, v in zip(leakage_fit.PARAM_NAMES, f["theta"])}
    out.update(
        {
            f"sigma_{name}": float(v)
            for name, v in zip(leakage_fit.PARAM_NAMES, f["sigma"])
        }
    )
    out.update(
        fit=dict(method="gls", **TAU_FIT),
        chi2=f["chi2"],
        dof=dof,
        pte=float(stats.chi2.sf(f["chi2"], dof)),
        cov=np.asarray(f["cov"]).tolist(),
        v0_eigen=dict(min=float(ev.min()), max=float(ev.max())),
        theta=theta.tolist(),
        xi_sys_over_xi_plus=(xs / xip_th).tolist(),
        sigma_xi_sys_over_xi_plus=(xs_sig / xip_th).tolist(),
        bands=bands,
        tau={
            k: dict(
                xip=tau[i * n : (i + 1) * n].tolist(),
                sigma=sig_tau[i * n : (i + 1) * n].tolist(),
            )
            for i, k in enumerate(("tau0", "tau2", "tau5"))
        },
        rho_sky_matched={
            RHO_NAMES[(i, j)]: inp["m_cen"][i, j].tolist() for (i, j) in RHO_NAMES
        },
    )
    a1 = one_point_alpha(
        np.array([s["e1"], s["e2"]]),
        np.array([s["e1_PSF"], s["e2_PSF"]]),
        s["w"],
        s["TILE_KEY"],
    )
    sl = psf_slopes(s, st)
    op = dict(alpha_1pt=a1["alpha"], sigma_alpha_1pt=a1["sigma_alpha"], **sl)
    op["by_size"] = alpha_by_size(
        np.array([s["e1"], s["e2"]]),
        np.array([s["e1_PSF"], s["e2_PSF"]]),
        np.asarray(s["w"]),
        np.asarray(s["TILE_KEY"]),
        np.asarray(s["SIZE_RATIO"]),
    )
    op["alpha_corr"], op["sigma_alpha_corr"] = corrected_alpha(
        a1["alpha"], a1["sigma_alpha"], sl, out["beta"], out["eta"]
    )
    if sample_name in BETA_ETA_V201:
        op["alpha_corr_v201"], op["sigma_alpha_corr_v201"] = corrected_alpha(
            a1["alpha"], a1["sigma_alpha"], sl, *BETA_ETA_V201[sample_name]
        )
    out["one_point"] = op
    if keep_inputs:
        out["inputs"] = {
            k: inp[k] for k in ("tau", "design", "v0", "w", "m_cen", "theta")
        }
    return out


def cosebis_b(theta, xip, xim, cov, nmodes, cut, keep_e, npatch):
    """COSEBIs of ξ± over one scale cut; E_n are dropped unless ``keep_e``.
    χ²_B carries the Hartlap factor of the ``npatch``-region jackknife."""
    from cosmo_numba.B_modes.cosebis import COSEBIS

    from sp_validation.b_modes import _nroots_maxsteps, hartlap_factor

    m = (theta >= cut[0]) & (theta <= cut[1])
    with _nroots_maxsteps():
        c = COSEBIS(
            theta_min=theta[m].min(),
            theta_max=theta[m].max(),
            N_max=nmodes,
            precision=120,
        )
        En, Bn = c.cosebis_from_xipm(theta[m], xip[m], xim[m], parallel=True)
        idx = np.concatenate([np.where(m)[0], np.where(m)[0] + len(theta)])
        cc = c.cosebis_covariance_from_xipm_covariance(theta[m], cov[np.ix_(idx, idx)])
    cb = cc[nmodes:, nmodes:]
    chi2 = float(Bn @ np.linalg.solve(cb, Bn)) * hartlap_factor(npatch, nmodes)
    out = dict(
        Bn=np.asarray(Bn).tolist(),
        sigma_Bn=np.sqrt(np.diag(cb)).tolist(),
        cov_Bn=cb.tolist(),
        chi2_B=chi2,
        pte_B=float(stats.chi2.sf(chi2, nmodes)),
    )
    if keep_e:
        out.update(En=np.asarray(En).tolist(), cov_En=cc[:nmodes, :nmodes].tolist())
    return out


def bmodes(
    s,
    npatch,
    threads,
    *,
    blind=True,
    nmodes=6,
    nrot=20,
    lmax=4096,
    workspace=None,
    close_pairs=False,
):
    """Configuration-space COSEBIs B_n and pure-mode ξ_B, and harmonic
    pseudo-Cℓ BB and EB, of one sample; with ``close_pairs``, also the
    close-pair BB floor (:func:`close_pair_bb`). ``workspace``: see
    :func:`pseudo_cl_bb`."""
    ra, dec, w = s["RA"], s["Dec"], s["w"]
    e1 = s["e1"] - np.average(s["e1"], weights=w)
    e2 = s["e2"] - np.average(s["e2"], weights=w)
    gg = fine_xi(ra, dec, w, e1, e2, npatch, threads)
    out = config_bmodes(
        gg.meanr, gg.xip, gg.xim, gg.weight, gg.cov, npatch, blind=blind, nmodes=nmodes
    )
    del gg
    if nrot:
        out["pseudo_cl"] = pseudo_cl_bb(
            ra, dec, w, e1, e2, lmax, nrot, keep_e=not blind, workspace=workspace
        )
        if close_pairs:
            out["close_pairs"] = close_pair_bb(
                ra, dec, w, e1, e2, lmax, nrot, workspace=workspace
            )
    return out


FINE_XI = dict(
    min_sep=0.5,
    max_sep=300.0,
    nbins=1000,
    sep_units="arcmin",
    var_method="jackknife",
    cross_patch_weight="match",
    min_top=6,
    bin_slop=min(1.0, 0.01 / (math.log(600.0) / 1000)),
)


def fine_xi(ra, dec, w, e1, e2, npatch, threads, patch_centers=None):
    """ξ± on the fine 0.5–300′ grid the B-mode transforms integrate over,
    with jackknife regions (seeded k-means, or ``patch_centers``)."""
    regions = (
        dict(patch_centers=patch_centers)
        if patch_centers is not None
        else dict(npatch=npatch, rng=np.random.default_rng(JACKKNIFE_SEED))
    )
    cat = treecorr.Catalog(
        ra=ra, dec=dec, w=w, g1=e1, g2=e2, ra_units="deg", dec_units="deg", **regions
    )
    gg = treecorr.GGCorrelation(FINE_XI, num_threads=threads)
    gg.process(cat)
    gg.patch_centers = cat.patch_centers
    return gg


def single_exposure_bmodes(gal, epochs, npatch, threads):
    """Configuration-space B modes (:func:`config_bmodes`, blind) of the
    single-exposure shapes of ``gal``: from all pairs (``all_pairs``) and from
    pairs of shapes of different exposures (``different_exposures``), on the
    same galaxies, weights and jackknife regions."""
    from sp_validation.correlation import SingleExposureShapes, different_exposures

    from .single_epoch import calibrated

    shapes = SingleExposureShapes(
        gal["RA"].to_numpy(float),
        gal["Dec"].to_numpy(float),
        **calibrated(gal, epochs),
        npatch=npatch,
        rng=np.random.default_rng(JACKKNIFE_SEED),
    )
    out = dict(n_galaxies=int(shapes.coadd.nobj), n_shapes=len(shapes))
    config = dict(FINE_XI, num_threads=threads)
    every = treecorr.GGCorrelation(config)
    every.process(shapes.coadd)
    for name, gg in (
        ("all_pairs", every),
        ("different_exposures", different_exposures(config, shapes)),
    ):
        out[name] = config_bmodes(gg.meanr, gg.xip, gg.xim, gg.weight, gg.cov, npatch)
    return out


# Scales of the paired shear ratio (arcmin): where ξ₊ is signal at patch
# scale and the PSF terms are small.
SHEAR_RATIO_THETA = (5.0, 100.0)


def shear_ratio(
    ra, dec, w, e_new, e_old, threads, patch_centers, theta=SHEAR_RATIO_THETA
):
    """Shear calibration of new relative to old on matched galaxies:
    the pair-weighted mean of ξ₊(new × old) over that of ξ₊(old × old) at ``theta``,
    which is ``(1 + m_new) / (1 + m_old)``; shared shape noise largely
    cancels in the ratio. Jackknife error over ``patch_centers``. Only the
    ratio leaves, so no E-mode amplitude does."""
    cats = [
        treecorr.Catalog(
            ra=ra,
            dec=dec,
            w=w,
            g1=e[0],
            g2=e[1],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )
        for e in (e_new, e_old)
    ]
    gg = []
    for pair in ((cats[0], cats[1]), (cats[1],)):
        g = treecorr.GGCorrelation(
            min_sep=theta[0],
            max_sep=theta[1],
            nbins=8,
            sep_units="arcmin",
            var_method="jackknife",
            cross_patch_weight="match",
            num_threads=threads,
        )
        g.process(*pair)
        gg.append(g)

    # Pair-weighted mean products: the cross-correlation counts each pair in
    # both orders, the auto-correlation once.
    def ratio(cs):
        return np.array(
            [
                (np.sum(cs[0].xip * cs[0].weight) / np.sum(cs[0].weight))
                / (np.sum(cs[1].xip * cs[1].weight) / np.sum(cs[1].weight))
            ]
        )

    cov = treecorr.estimate_multi_cov(gg, "jackknife", func=ratio)
    return dict(
        value=float(ratio(gg)[0]),
        sigma=float(math.sqrt(cov[0, 0])),
        theta_arcmin=list(theta),
    )


def config_bmodes(theta, xip, xim, weight, cov, npatch, *, blind=True, nmodes=6):
    """COSEBIs B_n over :data:`COSEBIS_CUTS` and pure-mode ξ_B of fine-grid
    ξ± (:func:`fine_xi`) with covariance ``cov``; linear in ξ±, so ξ± may be
    a difference of two catalogues with the covariance of that difference."""
    from sp_validation import b_modes

    out = dict(npatch=npatch, cosebis={})
    for cut in COSEBIS_CUTS:
        out["cosebis"][f"{cut[0]:g}_{cut[1]:g}"] = cosebis_b(
            theta, xip, xim, cov, nmodes, cut, not blind, npatch
        )
    edges = np.geomspace(1.0, 250.0, 7)
    eb = b_modes.calculate_pure_eb_correlation(
        theta,
        xip,
        xim,
        weight,
        np.geomspace(0.5, 300.0, 1001),
        cov,
        edges,
        npatch=npatch,
    )
    nr = len(eb["theta"])
    bb = slice(2 * nr, 4 * nr)
    cov_b = eb["cov"][bb, bb]
    xib = np.concatenate([eb["xip_B"], eb["xim_B"]])
    chi2 = float(xib @ np.linalg.solve(cov_b, xib)) * b_modes.hartlap_factor(
        npatch, 2 * nr
    )
    out["pure_eb"] = dict(
        theta=eb["theta"].tolist(),
        xip_B=eb["xip_B"].tolist(),
        xim_B=eb["xim_B"].tolist(),
        sigma_xip_B=np.sqrt(np.diag(cov_b)[:nr]).tolist(),
        sigma_xim_B=np.sqrt(np.diag(cov_b)[nr:]).tolist(),
        chi2_B=chi2,
        dof=2 * nr,
        pte_B=float(stats.chi2.sf(chi2, 2 * nr)),
        signal_bins={
            f"{k}_{name}": dict(
                value=float(eb[k][i]),
                sigma=float(
                    math.sqrt(cov_b[i + nr * (k == "xim_B"), i + nr * (k == "xim_B")])
                ),
            )
            for k, i, name in XIB_SIGNAL
        },
    )
    fine = b_modes.calculate_pure_eb_correlation(
        theta,
        xip,
        xim,
        weight,
        np.geomspace(0.5, 300.0, 1001),
        cov,
        np.geomspace(1.0, 250.0, 13),
        npatch=npatch,
    )
    nf = len(fine["theta"])
    out["pure_eb_fine"] = dict(
        theta=fine["theta"].tolist(),
        xip_B=fine["xip_B"].tolist(),
        xim_B=fine["xim_B"].tolist(),
        cov_B=fine["cov"][2 * nf : 4 * nf, 2 * nf : 4 * nf].tolist(),
    )
    if not blind:
        out["xi"] = dict(theta=theta.tolist(), xip=xip.tolist(), xim=xim.tolist())
        out["pure_eb"].update(xip_E=eb["xip_E"].tolist(), xim_E=eb["xim_E"].tolist())
    return out


def _cl_bins(lmax):
    import pymaster as nmt

    edges = np.array([e for e in CL_EDGES if e <= lmax])
    return nmt.NmtBin.from_edges(edges[:-1], edges[1:])


def _cl_field(th, ph, w, e1, e2, lmax):
    import pymaster as nmt

    return nmt.NmtFieldCatalog(
        positions=[th, ph],
        weights=w,
        field=[e1, -e2],
        lmax=lmax,
        lmax_mask=lmax,
        spin=2,
    )


def _cl_workspace(f, b, workspace):
    import pymaster as nmt

    workspace = {} if workspace is None else workspace
    if "ws" not in workspace:
        workspace["ws"] = nmt.NmtWorkspace.from_fields(f, f, b)
    return workspace["ws"]


def _bin_lo(b):
    return np.array([b.get_ell_min(i) for i in range(b.get_n_bands())])


def _rotations(n, nrot):
    """``nrot`` sets of per-galaxy (cos, sin) of uniform random angles."""
    rng = np.random.default_rng(20261213)
    for _ in range(nrot):
        a = rng.uniform(0, 2 * np.pi, n)
        yield np.cos(a), np.sin(a)


def bands(lo, cl, sigma):
    """Inverse-variance mean of bandpowers over each of :data:`CL_BANDS`
    (bins whose lower edge ``lo`` lies in the band), the bins taken
    independent: the band's amplitude of a flat spectrum."""
    lo, cl, sigma = map(np.asarray, (lo, cl, sigma))
    out = {}
    for a, b in CL_BANDS:
        m = (lo >= a) & (lo < b)
        if not m.any():
            continue
        iv = 1.0 / sigma[m] ** 2
        out[f"{a}_{b}"] = dict(
            value=float(np.sum(cl[m] * iv) / iv.sum()),
            sigma=float(1.0 / math.sqrt(iv.sum())),
        )
    return out


def _cl_summary(lo, cl, rot):
    """A bandpower vector against the scatter of its random-rotation
    realisations: σ, χ², PTE and the amplitude in each of :data:`CL_BANDS`."""
    sig = rot.std(axis=0, ddof=1)
    chi2 = float(np.sum((cl / sig) ** 2))
    return dict(
        cl=cl.tolist(),
        rotation_mean=rot.mean(axis=0).tolist(),
        sigma_noise_only=sig.tolist(),
        chi2_noise_only=chi2,
        dof=len(cl),
        pte_noise_only=float(stats.chi2.sf(chi2, len(cl))),
        bands=bands(lo, cl, sig),
    )


def _cl_rotated(th, ph, w, e1, e2, b, workspace, nrot, keep=None):
    """Decoupled spectra (EE, EB, BE, BB) of the field and the BB, EB of its
    ``nrot`` random rotations; ``keep`` restricts to a subset of galaxies
    that is turned by the same angles as the full set."""
    import pymaster as nmt

    if keep is not None:
        th, ph, w, e1_, e2_ = th[keep], ph[keep], w[keep], e1[keep], e2[keep]
    else:
        e1_, e2_ = e1, e2
    f = _cl_field(th, ph, w, e1_, e2_, b.lmax)
    ws = _cl_workspace(f, b, workspace)
    cl = ws.decouple_cell(nmt.compute_coupled_cell(f, f))
    del f
    rot = np.empty((nrot, 2, b.get_n_bands()))
    for i, (c, s_) in enumerate(_rotations(len(e1), nrot)):
        if keep is not None:
            c, s_ = c[keep], s_[keep]
        fr = _cl_field(th, ph, w, c * e1_ - s_ * e2_, s_ * e1_ + c * e2_, b.lmax)
        r = ws.decouple_cell(nmt.compute_coupled_cell(fr, fr))
        rot[i] = r[3], 0.5 * (r[1] + r[2])
    return cl, rot


def pseudo_cl_bb(ra, dec, w, e1, e2, lmax, nrot, keep_e=False, workspace=None):
    """Decoupled pseudo-Cℓ BB and EB of a catalogue field (NaMaster, which
    subtracts the catalogue shot noise), with noise-only errors from ``nrot``
    random rotations of the shapes; the rotation mean is kept as a check of
    the shot-noise subtraction (it should scatter about zero).

    The mode coupling depends on positions and weights alone. ``workspace``
    is a dict: an ``NmtWorkspace`` under ``"ws"`` is used as the coupling of
    these positions and weights, and one is computed and stored there if
    absent, so catalogues sharing a geometry (mock twins) compute it once.
    """
    th, ph = np.radians(90.0 - dec), np.radians(ra)
    b = _cl_bins(lmax)
    cl, rot = _cl_rotated(th, ph, w, e1, e2, b, workspace, nrot)
    lo = _bin_lo(b)
    sb = _cl_summary(lo, cl[3], rot[:, 0])
    out = dict(
        ell=b.get_effective_ells().tolist(),
        ell_lo=lo.tolist(),
        cl_bb=sb.pop("cl"),
        noise_bb=sb.pop("rotation_mean"),
        **sb,
        eb=_cl_summary(lo, 0.5 * (cl[1] + cl[2]), rot[:, 1]),
    )
    if keep_e:
        out["cl_ee"] = cl[0].tolist()
    return out


def bin_pair_bb(ra, dec, w, tom, shapes, nrot=20, pairs=BIN_PAIRS):
    """Pseudo-Cℓ BB and EB of each of ``pairs`` of values of ``tom``, averaged
    over :data:`PAIR_RANGE` by number of modes: a small B shared by many points
    shows in an amplitude where a χ² against zero passes.

    ``shapes`` maps a name to ``(g1, g2)`` of the same galaxies, whose weights
    and tomographic bins ``tom`` are shared; with two, ``delta`` is the second
    minus the first. Every name carries ``bb`` and ``eb``, each ``value`` and
    ``sigma`` per pair and ``all``, the mean over pairs weighted by the first
    shapes' BB errors. ``sigma`` is the scatter of ``nrot`` random rotations,
    common to all shapes: noise only."""
    import pymaster as nmt

    b = nmt.NmtBin.from_edges(PAIR_EDGES[:-1], PAIR_EDGES[1:])
    lo, hi = np.array(PAIR_EDGES[:-1]), np.array(PAIR_EDGES[1:])
    use = (lo >= PAIR_RANGE[0]) & (hi <= PAIR_RANGE[1])
    modes = np.where(use, hi**2 - lo**2, 0.0)
    modes /= modes.sum()
    idx = {k: np.flatnonzero(tom == k) for k in sorted({k for p in pairs for k in p})}
    th, ph = np.radians(90.0 - dec), np.radians(ra)
    centred = [
        {
            k: e[:, m] - np.average(e[:, m], axis=1, weights=w[m])[:, None]
            for k, m in idx.items()
        }
        for e in (np.asarray(x, float) for x in shapes.values())
    ]
    ws = {}

    def spectra(turn=None):
        """(shapes, [BB, EB], pair)"""
        out = np.empty((len(centred), 2, len(pairs)))
        for i, sets in enumerate(centred):
            f = {}
            for k, x in sets.items():
                m = idx[k]
                if turn is not None:
                    c, s = turn[0][m], turn[1][m]
                    x = c * x[0] - s * x[1], s * x[0] + c * x[1]
                f[k] = _cl_field(th[m], ph[m], w[m], *x, b.lmax)
            for j, (p, q) in enumerate(pairs):
                fp, fq = f[p], f[q]
                if (p, q) not in ws:
                    ws[p, q] = nmt.NmtWorkspace.from_fields(fp, fq, b)
                cl = ws[p, q].decouple_cell(nmt.compute_coupled_cell(fp, fq))
                out[i, :, j] = cl[3] @ modes, 0.5 * (cl[1] + cl[2]) @ modes
        return out

    names = list(shapes)
    cl = spectra()
    rot = np.array([spectra(t) for t in _rotations(len(ra), nrot)])
    if len(names) == 2:
        names.append("delta")
        cl = np.concatenate([cl, cl[1:] - cl[:1]])
        rot = np.concatenate([rot, rot[:, 1:] - rot[:, :1]], axis=1)
    iv = rot[:, 0, 0].std(axis=0, ddof=1) ** -2
    iv /= iv.sum()
    return {
        n: {
            k: dict(
                value=cl[i, j].tolist(),
                sigma=rot[:, i, j].std(axis=0, ddof=1).tolist(),
                all=dict(
                    value=float(cl[i, j] @ iv),
                    sigma=float((rot[:, i, j] @ iv).std(ddof=1)),
                ),
            )
            for j, k in enumerate(("bb", "eb"))
        }
        for i, n in enumerate(names)
    }


def has_neighbour(ra, dec, radius_arcsec):
    """Whether each galaxy has another within ``radius_arcsec``."""
    from scipy.spatial import cKDTree

    r, d = np.radians(ra), np.radians(dec)
    xyz = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]
    chord = 2 * np.sin(np.radians(radius_arcsec / 3600) / 2)
    pairs = cKDTree(xyz).query_pairs(chord, output_type="ndarray")
    out = np.zeros(len(ra), bool)
    out[pairs.ravel()] = True
    return out


def removal_bb(ra, dec, w, e1, e2, cuts, lmax, nrot, workspace=None):
    """Cℓ^BB of a catalogue with and without subsets of its galaxies:
    ``cuts`` maps a name to a boolean mask of the galaxies removed. Each
    gives the cut sample's own Cℓ^BB and the removal difference
    C(all) − C(cut), with errors from turning both by the same angles."""
    th, ph = np.radians(90.0 - dec), np.radians(ra)
    b = _cl_bins(lmax)
    lo = _bin_lo(b)
    full, rot_full = _cl_rotated(th, ph, w, e1, e2, b, workspace, nrot)
    out = dict(ell=b.get_effective_ells().tolist(), radii={})
    for name, gone in cuts.items():
        cut, rot_cut = _cl_rotated(th, ph, w, e1, e2, b, None, nrot, keep=~gone)
        out["radii"][name] = dict(
            fraction_removed=float(gone.mean()),
            weight_removed=float(w[gone].sum() / w.sum()),
            cut=_cl_summary(lo, cut[3], rot_cut[:, 0]),
            removal=_cl_summary(lo, full[3] - cut[3], rot_full[:, 0] - rot_cut[:, 0]),
        )
    return out


def close_pair_bb(
    ra, dec, w, e1, e2, lmax, nrot, radii=CLOSE_PAIR_RADII, workspace=None
):
    """The white BB floor close galaxy pairs make, blind: :func:`removal_bb`
    of the galaxies that have a neighbour within each radius (arcsec)."""
    cuts = {f"{r:g}": has_neighbour(ra, dec, r) for r in radii}
    return removal_bb(ra, dec, w, e1, e2, cuts, lmax, nrot, workspace)


def paired_pseudo_cl(ra, dec, w, old, new, lmax, nrot):
    """Pseudo-Cℓ BB of two catalogues' shapes on the same galaxies (positions
    and weights shared): ``old`` and ``new`` each catalogue's own, ``delta``
    is C^BB(new) − C^BB(old), the power a
    change of catalogue removes (negative) or adds; ``diff_field`` is
    C^BB of the field d = new − old, the power of the change itself. ``old``,
    ``new``: ``(e1, e2)``. The sky's E→B leakage, common to both, cancels.
    With ``s`` the weighted slope of new shapes on old, ``delta_scaled`` is
    C^BB(new) − s² C^BB(old) and ``diff_field_scaled`` C^BB of new − s·old:
    the same two with a uniform rescaling of shapes (a change of response)
    taken out, since the mask leaks E into B in proportion to s².

    ``sigma_noise_only`` rotates both catalogues' shapes by the same random
    angles, which scrambles d too: it is the scatter when d has no coherent
    pattern, so it tests for a change against none. The error on a removal is
    ``sigma`` of ``delta`` and ``delta_scaled`` (their ``bands`` use it;
    ``bands_noise_only`` keep the other). It includes the chance overlap of
    d's pattern with the shape noise: C(new) − C(old) = C(new + old, d), so
    the sum's rotations against d held fixed give the variance N_sum(N_d +
    C_d)/modes; the part from the noise the sum shares with d (correlation
    ``rho``) is ρ²/(1 + ρ²) of the joint rotations' variance."""
    import pymaster as nmt

    th, ph = np.radians(90.0 - dec), np.radians(ra)
    b = _cl_bins(lmax)
    do, dn = (np.asarray(x, float) for x in (old, new))
    s = float(np.sum(w * (dn * do).sum(0)) / np.sum(w * (do * do).sum(0)))

    def spectra(eo, en):
        fo = _cl_field(th, ph, w, eo[0], eo[1], b.lmax)
        fn = _cl_field(th, ph, w, en[0], en[1], b.lmax)
        fd = _cl_field(th, ph, w, en[0] - eo[0], en[1] - eo[1], b.lmax)
        fs = _cl_field(th, ph, w, en[0] - s * eo[0], en[1] - s * eo[1], b.lmax)
        ws = _cl_workspace(fo, b, cache)
        bb = [cross(ws, f, f) for f in (fo, fn, fd, fs)]
        return (bb[0], bb[1], bb[1] - bb[0], bb[2], bb[1] - s * s * bb[0], bb[3]), (
            fo,
            fn,
            fd,
            fs,
        )

    def cross(ws, f, g):
        return ws.decouple_cell(nmt.compute_coupled_cell(f, g))[3]

    cache = {}
    cls, (_, _, fd, fs) = spectra(do, dn)
    ws = cache["ws"]
    rot = np.empty((nrot, len(cls), len(cls[0])))
    held = np.empty((nrot, 2, len(cls[0])))
    for i, (c, s_) in enumerate(_rotations(do.shape[1], nrot)):
        rot[i], (ro, rn, _, _) = spectra(
            (c * do[0] - s_ * do[1], s_ * do[0] + c * do[1]),
            (c * dn[0] - s_ * dn[1], s_ * dn[0] + c * dn[1]),
        )
        held[i] = (
            cross(ws, ro, fd) + cross(ws, rn, fd),
            s * cross(ws, ro, fs) + cross(ws, rn, fs),
        )
    lo = _bin_lo(b)
    keys = ("old", "new", "delta", "diff_field", "delta_scaled", "diff_field_scaled")
    out = dict(
        ell=b.get_effective_ells().tolist(),
        ell_lo=lo.tolist(),
        shape_slope=s,
        **{k: _cl_summary(lo, cls[i], rot[:, i]) for i, k in enumerate(keys)},
    )
    for j, (k, a) in enumerate((("delta", 1.0), ("delta_scaled", s))):
        u, d = dn + a * do, dn - a * do

        def dot(x, y):
            return np.sum(w**2 * (x * y).sum(0))

        rho2 = float(dot(u, d) ** 2 / (dot(u, u) * dot(d, d)))
        x = out[k]
        null = np.array(x["sigma_noise_only"])
        sig = np.sqrt(held[:, j].var(axis=0, ddof=1) + null**2 * rho2 / (1 + rho2))
        x.update(
            rho=math.sqrt(rho2),
            sigma=sig.tolist(),
            bands_noise_only=x["bands"],
            bands=bands(lo, cls[keys.index(k)], sig),
        )
    return out


def diff_star_cross(ra, dec, w, d, stars, lmax, nrot):
    """Who carries the B modes of the difference field ``d`` (2, n) of matched
    galaxies: per side of ``stars`` (``{"old": df, "new": df}``, each
    catalogue's PSF stars, :func:`select_stars`, weighted to the galaxies'
    sky as in τ), the pseudo-Cℓ cross of ``d`` with that side's residual
    field δe = e_star − e_PSF (BB, EE) and the field's own BB and EE, with
    errors from random rotations of the star residuals (noise-only); the same
    under ``bright`` for the side's brighter half of stars (MAG at or below
    its median, ``mag_split``); and the patch's star context: stars,
    exposures, stars per CCD-exposure, median exposure seeing (FWHM, arcsec),
    stars per deg² of galaxy area."""
    import pymaster as nmt
    from shear_psf_leakage.rho_tau_cov import star_sky_weights

    from .single_epoch import exposure_seeing

    th, ph = np.radians(90.0 - dec), np.radians(ra)
    b = _cl_bins(lmax)
    lo = _bin_lo(b)
    fd = _cl_field(th, ph, w, d[0], d[1], b.lmax)
    area = occupied_area(ra, dec)

    def crosses(s):
        sra, sdec = s["RA"].to_numpy(float), s["DEC"].to_numpy(float)
        sw = star_sky_weights(ra, dec, w, sra, sdec, nside=128, units="deg")
        de = np.array(
            [
                (s["HSM_G1_STAR"] - s["HSM_G1_PSF"]).to_numpy(float),
                (s["HSM_G2_STAR"] - s["HSM_G2_PSF"]).to_numpy(float),
            ]
        )
        de -= np.average(de, axis=1, weights=sw)[:, None]
        sth, sph = np.radians(90.0 - sdec), np.radians(sra)
        fs = _cl_field(sth, sph, sw, de[0], de[1], b.lmax)
        Wx = nmt.NmtWorkspace.from_fields(fd, fs, b)
        Wa = nmt.NmtWorkspace.from_fields(fs, fs, b)
        x = Wx.decouple_cell(nmt.compute_coupled_cell(fd, fs))
        a = Wa.decouple_cell(nmt.compute_coupled_cell(fs, fs))
        xr, ar = [], []
        for c, s_ in _rotations(len(sw), nrot):
            fr = _cl_field(
                sth, sph, sw, c * de[0] - s_ * de[1], s_ * de[0] + c * de[1], b.lmax
            )
            xr.append(Wx.decouple_cell(nmt.compute_coupled_cell(fd, fr)))
            ar.append(Wa.decouple_cell(nmt.compute_coupled_cell(fr, fr)))
        xr, ar = np.array(xr), np.array(ar)
        return dict(
            n_stars=int(len(s)),
            cross_BB=_cl_summary(lo, x[3], xr[:, 3]),
            cross_EE=_cl_summary(lo, x[0], xr[:, 0]),
            auto_BB=_cl_summary(lo, a[3], ar[:, 3]),
            auto_EE=_cl_summary(lo, a[0], ar[:, 0]),
        )

    out = {}
    for side, st in stars.items():
        s = select_stars(st)
        seeing = np.array(list(exposure_seeing(s).values()))
        mag = s["MAG"].to_numpy(float)
        split = float(np.median(mag))
        out[side] = dict(
            n_exposures=int(s["EXPOSURE"].nunique()),
            stars_per_ccd_median=float(
                s.groupby(["EXPOSURE", "CCD_NB"]).size().median()
            ),
            seeing_median=float(np.median(seeing)),
            stars_per_deg2=float(len(s) / area),
            **crosses(s),
            bright=dict(
                mag_split=split, **crosses(s[mag <= split].reset_index(drop=True))
            ),
        )
    return out


def measure(
    gal,
    stars,
    theory,
    *,
    area_deg2=None,
    samples=SAMPLES,
    blind=True,
    threads=32,
    npatch=None,
    nrot=20,
    lmax=4096,
    parts=("shear", "stars", "leakage", "bmodes"),
    workspaces=None,
    keep_inputs=False,
    close_pairs=False,
):
    """Data vectors of one patch catalogue.

    ``gal``, ``stars``: DataFrames in the columns of :mod:`scorecard.catalogues`
    (``stars`` may be None to skip star and leakage parts). ``theory``: sample
    name → ``((θ, ξ₊), (θ, ξ₋))`` fiducial theory of the sample's n(z)
    (:func:`release_theory`). ``area_deg2`` defaults to the occupied area of
    the galaxies on an nside-4096 map. ``npatch`` (jackknife regions) defaults
    to one per ~deg². Samples without galaxies (no tomographic bins outside
    the DR6 photometry footprint) are left out. ``workspaces``: a dict, filled per sample with the
    pseudo-Cℓ mode coupling on first use and reused after (pass the same dict
    for catalogues with the same positions and weights). ``keep_inputs``: each
    leakage sample also returns its fit inputs (τ, templates, V0, W, M_cen) as
    arrays under ``inputs``. ``close_pairs``: all galaxies' B modes also carry
    the close-pair BB floor (:func:`close_pair_bb`). Returns ``{"meta", "shear", "stars", "leakage",
    "bmodes"}``, each sample-keyed where it applies.
    """
    ra_all, dec_all = gal["RA"].to_numpy(float), gal["Dec"].to_numpy(float)
    area = area_deg2 or occupied_area(ra_all, dec_all)
    npatch = npatch or max(20, int(round(area)))
    subs = {name: sample(gal, name) for name in samples}
    subs = {name: v for name, v in subs.items() if len(v["w"])}
    out = dict(
        meta=dict(area_deg2=area, npatch=npatch, blind=blind, samples=list(subs))
    )
    if "shear" in parts:
        out["shear"] = {k: shear_info(v, area) for k, v in subs.items()}
    if stars is not None and ("stars" in parts or "leakage" in parts):
        sres, st = star_residuals(stars)
        if "stars" in parts:
            out["stars"] = sres
            out["stars"]["rho"] = rho_stats(
                st, subs.get("all") or sample(gal, "all"), npatch, threads
            )
        if "leakage" in parts:
            out["leakage"] = {
                k: leakage(v, st, theory[k], threads, keep_inputs, k)
                for k, v in subs.items()
            }
    if "bmodes" in parts:
        workspaces = {} if workspaces is None else workspaces
        out["bmodes"] = {
            k: bmodes(
                v,
                npatch,
                threads,
                blind=blind,
                nrot=nrot,
                lmax=lmax,
                workspace=workspaces.setdefault(k, {}),
                close_pairs=close_pairs and k == "all",
            )
            for k, v in subs.items()
        }
    return out


def release_theory(nz_dir, gal):
    """Fiducial ``((θ, ξ₊), (θ, ξ₋))`` per sample from a release ``nz/``
    directory: the non-tomographic n(z) for ``all``, each bin's for ``binK``."""
    tomo = np.loadtxt(f"{nz_dir}/nz_tomo.txt")
    allz = np.loadtxt(f"{nz_dir}/nz_nontomo.txt")
    out = {"all": xi_theory(allz[:, 0], allz[:, 1])}
    for k in range(1, 5):
        out[f"bin{k}"] = xi_theory(tomo[:, 0], tomo[:, k])
    return out


BLIND_FORBIDDEN = ("xip", "xim", "En", "cov_En", "cl_ee", "xip_E", "xim_E", "xi")


def assert_blind(obj, path=""):
    """No galaxy E-mode key anywhere in a blind scorecard. ρ statistics (star
    × star) and the τ fit (galaxy × star) are exempt wherever they sit."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            star_side = any(f"{x}." in f".{path}" for x in ("stars.rho", "leakage"))
            if k in BLIND_FORBIDDEN and not star_side:
                raise AssertionError(f"blind scorecard holds {path}{k}")
            assert_blind(v, f"{path}{k}.")


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def main(argv=None):
    """Measure ``--parts`` of one patch catalogue directory into ``--out``
    (blind), and the τ-fit inputs, when the leakage is measured, into
    ``leakage_inputs.npz`` beside it."""
    from . import catalogues

    p = argparse.ArgumentParser(description="Measure one patch catalogue (blind).")
    p.add_argument("catalogue", help="patch catalogue directory (scorecard.catalogues)")
    p.add_argument(
        "--nz", required=True, help="release nz/ directory (theory for ξ_sys/ξ₊)"
    )
    p.add_argument(
        "--npatch-from",
        required=True,
        help="meta.json whose area sets the jackknife regions (one per deg²), so both sides of a patch share it",
    )
    p.add_argument("--out", required=True, help="measured.json")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--nrot", type=int, default=20)
    p.add_argument(
        "--parts",
        nargs="+",
        default=["shear", "stars", "leakage", "single_epoch"],
        help="parts to measure: shear stars leakage single_epoch bmodes",
    )
    a = p.parse_args(argv)
    gal, st, _, meta = catalogues.load(a.catalogue)
    npatch = max(
        20, int(round(json.loads(Path(a.npatch_from).read_text())["area_deg2"]))
    )
    m = measure(
        gal,
        st,
        release_theory(a.nz, None),
        area_deg2=meta["area_deg2"],
        threads=a.threads,
        npatch=npatch,
        nrot=a.nrot,
        parts=a.parts,
        keep_inputs=True,
        close_pairs=True,
    )
    epochs = Path(a.catalogue) / "epochs.parquet"
    if "single_epoch" in a.parts:
        import pandas as pd

        from . import single_epoch

        seeing = single_epoch.exposure_seeing(st) if st is not None else None
        if epochs.exists():
            m["single_epoch"] = single_epoch.intra_ccd(pd.read_parquet(epochs), seeing)
            m["bmodes_single_exposure"] = single_exposure_bmodes(
                gal, pd.read_parquet(epochs), npatch, a.threads
            )
        if st is not None:
            m.setdefault("single_epoch", {})["stars"] = single_epoch.star_modes(
                st, seeing
            )
    inputs = {
        f"{s}__{f}": v
        for s, r in m.get("leakage", {}).items()
        for f, v in r.pop("inputs").items()
    }
    m = clean(m)
    assert_blind(m)
    out = Path(a.out)
    if inputs:
        np.savez(out.with_name("leakage_inputs.npz"), **inputs)
    out.write_text(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
