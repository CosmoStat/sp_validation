"""Joint clustering redshifts (w_ur, w_rr) for 3x2pt sources and lenses.

Measures cross-correlations of arbitrary unknown photometric samples (source
bins and lens bins simultaneously) against spectroscopic reference tracers
(e.g. DESI DR1 BGS/LRG/ELG/QSO) on shared spatial jackknife patches.

Key features:
- Single multi-scale TreeCorr pass over ``[r_min, r_max]`` (default 0.45 to
  16.67 Mpc/h in 18 log bins with exact edges at 0.45, 1.5, 5.0, 16.67 Mpc/h)
  enabling zero-recount physical scale-range stability checks.
- Exact delete-one-patch pair-count jackknife directly from TreeCorr's
  ``corr.results`` patch-pair accumulators (avoiding ``cross_patch_weight``
  variance inflation), producing the full joint covariance across all lens
  bins, source bins, and reference slices simultaneously.
- Supports both Landy-Szalay (when unknown randoms are supplied, reusing
  shared random-reference counts across bins) and Davis-Peebles estimators.
- Exact nonlinear Limber dark-matter kernel ``w_mm(z)`` and exact angular-scale
  magnification operators ``(M_r_to_u, M_u_to_r, M_kk)`` evaluated at each
  reference slice's physical angular annulus ``Theta_i``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import j1

from .schema import ClusteringConfig, ReferenceTracer


def make_cosmology(cosmo: Any = None):
    """Return a ``pyccl.Cosmology`` from an existing object, dict, or analysis default."""
    import pyccl as ccl

    if cosmo is None:
        from sp_validation import theory

        return theory.cosmology(theory.load_analysis_cosmology())
    if isinstance(cosmo, ccl.Cosmology):
        return cosmo
    if isinstance(cosmo, dict):
        h = float(cosmo.get("h", 0.6736))
        omega_c = float(
            cosmo["Omega_c"] if "Omega_c" in cosmo else cosmo["omch2"] / (h * h)
        )
        omega_b = float(
            cosmo["Omega_b"] if "Omega_b" in cosmo else cosmo["ombh2"] / (h * h)
        )
        n_s = float(cosmo.get("n_s", 0.9649))
        m_nu = float(cosmo.get("m_nu", 0.06))
        kw: dict[str, Any] = dict(
            Omega_c=omega_c,
            Omega_b=omega_b,
            h=h,
            n_s=n_s,
            m_nu=m_nu,
            matter_power_spectrum="halofit",
        )
        if "sigma8" in cosmo:
            kw["sigma8"] = float(cosmo["sigma8"])
        elif "A_s" in cosmo:
            kw["A_s"] = float(cosmo["A_s"])
        elif "logA" in cosmo:
            kw["A_s"] = float(np.exp(float(cosmo["logA"])) * 1e-10)
        else:
            kw["sigma8"] = 0.811
        return ccl.Cosmology(**kw)
    return cosmo


def radial_edges(r_min: float, r_max: float, n_rad_bins: int) -> np.ndarray:
    """Log-spaced comoving separation edges."""
    return np.geomspace(float(r_min), float(r_max), int(n_rad_bins) + 1)


def select_annulus_bins(
    r_edges: np.ndarray, annulus: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean mask of radial bins inside ``annulus`` and their exact sub-edges."""
    lo, hi = float(annulus[0]), float(annulus[1])
    sel = (r_edges[:-1] >= lo * 0.99) & (r_edges[1:] <= hi * 1.01)
    if not np.any(sel):
        raise ValueError(
            f"No radial bins inside annulus [{lo:g}, {hi:g}] for edges {r_edges[[0, -1]]}"
        )
    idx = np.flatnonzero(sel)
    sub_edges = np.r_[r_edges[idx], r_edges[idx[-1] + 1]]
    return sel, sub_edges


def radial_bin_weights(sub_edges: np.ndarray, r_power: float = -1.0) -> np.ndarray:
    """Normalised weights proportional to integral_{r_lo}^{r_hi} r^{r_power} dr."""
    r_lo, r_hi = sub_edges[:-1], sub_edges[1:]
    if np.isclose(r_power, -1.0):
        raw = np.log(r_hi / r_lo)
    else:
        p1 = r_power + 1.0
        raw = (r_hi**p1 - r_lo**p1) / p1
    return raw / np.sum(raw)


def physical_to_angular_rad(
    cosmo, z: np.ndarray | float, r: np.ndarray | float, scale_unit: str = "Mpc/h"
) -> np.ndarray:
    """Convert transverse separation ``r`` at redshift ``z`` into radians."""
    import pyccl as ccl

    z_arr = np.asarray(z, dtype=np.float64)
    chi_mpc = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_arr.ravel())).reshape(
        z_arr.shape
    )
    if scale_unit == "Mpc/h":
        dist = chi_mpc * float(cosmo["h"])
    elif scale_unit in ("Mpc", "cMpc"):
        dist = chi_mpc
    elif scale_unit == "pMpc":
        dist = chi_mpc / (1.0 + z_arr)
    else:
        raise ValueError(f"Unknown scale_unit '{scale_unit}'")
    return np.asarray(r, dtype=np.float64) / dist


def build_patch_centers(
    ra: np.ndarray,
    dec: np.ndarray,
    n_patches: int,
    *,
    w: np.ndarray | None = None,
    seed: int = 1,
    max_points: int = 500_000,
) -> np.ndarray:
    """Build deterministic k-means spatial jackknife patch centres on the sphere."""
    import treecorr

    n = len(ra)
    rng = np.random.default_rng(seed)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        ra = ra[idx]
        dec = dec[idx]
        w = None if w is None else w[idx]
    cat = treecorr.Catalog(
        ra=np.asarray(ra, dtype=np.float64),
        dec=np.asarray(dec, dtype=np.float64),
        w=None if w is None else np.asarray(w, dtype=np.float64),
        ra_units="deg",
        dec_units="deg",
        npatch=int(n_patches),
        rng=rng,
    )
    return np.asarray(cat.patch_centers, dtype=np.float64)


def extract_jackknife_counts(
    corr, n_patch: int, nbins: int, *, reference_only: bool = False
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact delete-one-patch pair counts from a TreeCorr ``NNCorrelation``.

    Removing patch ``p`` subtracts every patch pair touching ``p`` exactly once, for
    auto-correlations (keys ``i <= j``) and cross-correlations (all keys ``(i, j)``).

    With ``reference_only`` a patch is removed from the second catalogue alone. The
    Davis-Peebles estimator needs this: where a patch is also cut out of the first
    catalogue, reference galaxies along the cut lose neighbours, and the number of
    those galaxies adds noise that the full sample does not have.
    """
    excl_w = np.zeros((n_patch, nbins), dtype=np.float64)
    excl_tot = np.zeros(n_patch, dtype=np.float64)
    for (i, j), sub in corr.results.items():
        excl_w[j] += sub.weight
        excl_tot[j] += sub.tot
        if j != i and not reference_only:
            excl_w[i] += sub.weight
            excl_tot[i] += sub.tot
    w_tot = np.asarray(corr.weight, dtype=np.float64)
    tot_all = float(corr.tot)
    w_jk = w_tot[None, :] - excl_w
    tot_jk = tot_all - excl_tot
    return w_tot, tot_all, w_jk, tot_jk


def combine_counts_to_xi(
    dd_w: np.ndarray,
    dd_tot: np.ndarray | float,
    dr_w: np.ndarray | None,
    dr_tot: np.ndarray | float | None,
    rd_w: np.ndarray | None,
    rd_tot: np.ndarray | float | None,
    rr_w: np.ndarray,
    rr_tot: np.ndarray | float,
    estimator: str = "LS",
) -> np.ndarray:
    """Form binned angular correlation ``xi(r)`` from raw pair counts and totals."""
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_n = (
            dd_w / np.asarray(dd_tot, dtype=np.float64)[..., None]
            if np.ndim(dd_tot)
            else dd_w / float(dd_tot)
        )
        rr_n = (
            rr_w / np.asarray(rr_tot, dtype=np.float64)[..., None]
            if np.ndim(rr_tot)
            else rr_w / float(rr_tot)
        )
        if estimator == "DP":
            return dd_n / rr_n - 1.0
        dr_n = (
            dr_w / np.asarray(dr_tot, dtype=np.float64)[..., None]
            if np.ndim(dr_tot)
            else dr_w / float(dr_tot)
        )
        if rd_w is None:
            rd_n = dr_n
        else:
            rd_n = (
                rd_w / np.asarray(rd_tot, dtype=np.float64)[..., None]
                if np.ndim(rd_tot)
                else rd_w / float(rd_tot)
            )
        return (dd_n - dr_n - rd_n + rr_n) / rr_n


def jackknife_covariance(rows: np.ndarray) -> np.ndarray:
    """Delete-one-patch jackknife covariance of a ``(n_patch, n_dim)`` array."""
    arr = np.asarray(rows, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return np.zeros((arr.shape[1], arr.shape[1]), dtype=np.float64)
    diff = arr - np.nanmean(arr, axis=0, keepdims=True)
    diff = np.where(np.isfinite(diff), diff, 0.0)
    return ((n - 1.0) / n) * (diff.T @ diff)


def jackknife_precision(
    rows: np.ndarray,
    ridge: float = 0.0,
    *,
    full: np.ndarray | None = None,
) -> np.ndarray:
    """Hartlap-corrected inverse jackknife covariance for ``(n_patch, p)`` rows.

    Automatically detects inactive (empty) patches whose delete-one-out rows
    equal the full-sample vector ``full`` (or repeat identically when ``full``
    is omitted) and computes the Hartlap factor from the active patch count
    ``n_active``.
    """
    arr = np.asarray(rows, dtype=np.float64)
    n_tot, p = arr.shape
    if full is not None:
        ref = np.asarray(full, dtype=np.float64)[None, :]
        active = np.any(np.abs(arr - ref) > 1e-12, axis=1)
    else:
        same = np.all(np.abs(arr[:, None, :] - arr[None, :, :]) <= 1e-12, axis=2)
        active = same.sum(axis=1) == 1
    n_eff = int(np.count_nonzero(active))
    if n_eff < 2:
        n_eff = n_tot
        active = np.ones(n_tot, dtype=bool)
    if n_eff <= p + 2:
        raise ValueError(
            f"Full-covariance inversion requires active patches ({n_eff}) > n_dim + 2 ({p + 2})"
        )
    cov = jackknife_covariance(arr[active])
    if ridge > 0:
        cov = cov + ridge * np.diag(np.maximum(np.diag(cov), 1e-30))
    factor = (n_eff - p - 2.0) / (n_eff - 1.0)
    return factor * np.linalg.inv(cov)


@dataclass
class RawTracerPairs:
    """Multi-scale raw xi(r) and delete-one-patch jackknife for one reference tracer."""

    tracer: str
    z_edges: np.ndarray  # (n_slice + 1,)
    r_edges: np.ndarray  # (n_rad + 1,)
    scale_unit: str
    samples: list[str]  # ["auto", sample_1, ...]
    estimators: dict[str, str]  # sample -> "LS" or "DP"
    xi: np.ndarray  # (n_slice, n_sample + 1, n_rad)
    xi_jk: np.ndarray  # (n_patch, n_slice, n_sample + 1, n_rad)
    n_ref_dat: np.ndarray  # (n_slice,)
    n_ref_ran: np.ndarray  # (n_slice,)
    nominal_range: tuple[float, float] | None = None
    mag_c: np.ndarray | None = None  # (n_slice,)

    def save(self, path) -> None:
        np.savez_compressed(
            path,
            tracer=self.tracer,
            z_edges=self.z_edges,
            r_edges=self.r_edges,
            scale_unit=self.scale_unit,
            samples=np.array(self.samples, dtype=str),
            estimators_keys=np.array(list(self.estimators.keys()), dtype=str),
            estimators_vals=np.array(list(self.estimators.values()), dtype=str),
            xi=self.xi,
            xi_jk=self.xi_jk,
            n_ref_dat=self.n_ref_dat,
            n_ref_ran=self.n_ref_ran,
            nominal_range=np.array(
                self.nominal_range
                if self.nominal_range is not None
                else [np.nan, np.nan]
            ),
            mag_c=np.zeros(len(self.z_edges) - 1) if self.mag_c is None else self.mag_c,
        )

    @classmethod
    def load(cls, path) -> RawTracerPairs:
        with np.load(path, allow_pickle=False) as f:
            nom = f["nominal_range"]
            nom_range = (
                None if not np.all(np.isfinite(nom)) else (float(nom[0]), float(nom[1]))
            )
            est = dict(
                zip(f["estimators_keys"].tolist(), f["estimators_vals"].tolist())
            )
            return cls(
                tracer=str(f["tracer"]),
                z_edges=f["z_edges"],
                r_edges=f["r_edges"],
                scale_unit=str(f["scale_unit"]),
                samples=f["samples"].tolist(),
                estimators=est,
                xi=f["xi"],
                xi_jk=f["xi_jk"],
                n_ref_dat=f["n_ref_dat"],
                n_ref_ran=f["n_ref_ran"],
                nominal_range=nom_range,
                mag_c=f["mag_c"],
            )


def correlate_tracer(
    ref: ReferenceTracer | dict[str, Any],
    unknowns: dict[str, dict[str, Any]],
    patch_centers: np.ndarray,
    config: ClusteringConfig,
    cosmo: Any = None,
) -> RawTracerPairs:
    """Measure auto and cross correlations for one reference tracer across all unknown samples.

    Parameters
    ----------
    ref
        :class:`ReferenceTracer` (data + randoms + ``z_edges``).
    unknowns
        Mapping ``sample_name -> {"ra": ..., "dec": ..., "w": ..., "randoms": optional dict}``.
        Samples sharing the exact same ``randoms`` dict object (or explicit
        ``randoms_group`` key) reuse the ``R_u D_r`` and ``R_u R_r`` counts per slice!
    patch_centers
        ``(n_patch, 3)`` array of shared jackknife patch centres.
    config
        :class:`ClusteringConfig`.
    cosmo
        ``pyccl.Cosmology`` or parameter dict.
    """
    import treecorr

    tracer = ReferenceTracer.from_input(ref)
    cosmo = make_cosmology(cosmo)
    r_edges = radial_edges(config.r_min, config.r_max, config.n_rad_bins)
    n_rad = config.n_rad_bins
    n_patch = len(patch_centers)
    z_edges = tracer.z_edges
    n_slice = len(z_edges) - 1

    def _cat(ra, dec, w=None):
        return treecorr.Catalog(
            ra=np.asarray(ra, dtype=np.float64),
            dec=np.asarray(dec, dtype=np.float64),
            w=None if w is None else np.asarray(w, dtype=np.float64),
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )

    sample_names = list(unknowns.keys())
    u_cats = {}
    u_rand_group: dict[str, int | None] = {}
    rand_cats: dict[int, Any] = {}
    estimators: dict[str, str] = {"auto": "LS"}

    for name, u in unknowns.items():
        u_cats[name] = _cat(u["ra"], u["dec"], u.get("w"))
        rand = u.get("randoms")
        want_ls = (config.estimator == "LS") or (
            config.estimator == "auto" and rand is not None
        )
        if want_ls:
            if rand is None:
                raise ValueError(
                    f"estimator='LS' requested for sample '{name}' without randoms"
                )
            gid = u.get("randoms_group", id(rand))
            if gid not in rand_cats:
                rand_cats[gid] = _cat(rand["ra"], rand["dec"], rand.get("w"))
            u_rand_group[name] = gid
            estimators[name] = "LS"
        else:
            u_rand_group[name] = None
            estimators[name] = "DP"

    # Full angular reference random catalogue if ran_z is None
    ran_full_cat = None
    if tracer.ran_z is None:
        ran_full_cat = _cat(tracer.ran_ra, tracer.ran_dec, tracer.ran_w)

    xi = np.full((n_slice, len(sample_names) + 1, n_rad), np.nan, dtype=np.float64)
    xi_jk = np.full(
        (n_patch, n_slice, len(sample_names) + 1, n_rad), np.nan, dtype=np.float64
    )
    n_ref_dat = np.zeros(n_slice, dtype=np.int64)
    n_ref_ran = np.zeros(n_slice, dtype=np.int64)

    for s_idx in range(n_slice):
        lo, hi = float(z_edges[s_idx]), float(z_edges[s_idx + 1])
        z_mid = 0.5 * (lo + hi)
        sd = (
            (tracer.z >= lo) & (tracer.z < hi)
            if s_idx < n_slice - 1
            else (tracer.z >= lo) & (tracer.z <= hi)
        )
        n_ref_dat[s_idx] = int(np.count_nonzero(sd))
        if tracer.ran_z is None:
            R = ran_full_cat
            n_ref_ran[s_idx] = len(tracer.ran_ra)
        else:
            sr = (
                (tracer.ran_z >= lo) & (tracer.ran_z < hi)
                if s_idx < n_slice - 1
                else (tracer.ran_z >= lo) & (tracer.ran_z <= hi)
            )
            n_ref_ran[s_idx] = int(np.count_nonzero(sr))
            if n_ref_ran[s_idx] < 2:
                continue
            R = _cat(tracer.ran_ra[sr], tracer.ran_dec[sr], tracer.ran_w[sr])

        if n_ref_dat[s_idx] < 2:
            continue
        D = _cat(tracer.ra[sd], tracer.dec[sd], tracer.w[sd])

        th_arcmin = (
            np.degrees(
                physical_to_angular_rad(
                    cosmo, z_mid, np.array([r_edges[0], r_edges[-1]]), config.scale_unit
                )
            )
            * 60.0
        )
        kw = dict(
            min_sep=float(th_arcmin[0]),
            max_sep=float(th_arcmin[1]),
            nbins=n_rad,
            sep_units="arcmin",
            bin_slop=config.bin_slop,
            var_method="jackknife",
            num_threads=config.threads,
        )

        # Reference autocorrelation (Landy-Szalay)
        dd, dr, rr = (treecorr.NNCorrelation(**kw) for _ in range(3))
        dd.process(D)
        dr.process(D, R)
        rr.process(R)
        dd_w, dd_t, dd_jk, ddt_jk = extract_jackknife_counts(dd, n_patch, n_rad)
        dr_w, dr_t, dr_jk, drt_jk = extract_jackknife_counts(dr, n_patch, n_rad)
        rr_w, rr_t, rr_jk, rrt_jk = extract_jackknife_counts(rr, n_patch, n_rad)
        xi[s_idx, 0] = combine_counts_to_xi(
            dd_w, dd_t, dr_w, dr_t, None, None, rr_w, rr_t, "LS"
        )
        xi_jk[:, s_idx, 0] = combine_counts_to_xi(
            dd_jk, ddt_jk, dr_jk, drt_jk, None, None, rr_jk, rrt_jk, "LS"
        )

        # Shared unknown-random x reference counts per random group
        rand_cache: dict[int, tuple] = {}
        for gid, R_u in rand_cats.items():
            ru_d = treecorr.NNCorrelation(**kw)
            ru_r = treecorr.NNCorrelation(**kw)
            ru_d.process(R_u, D)
            ru_r.process(R_u, R)
            rand_cache[gid] = (
                extract_jackknife_counts(ru_d, n_patch, n_rad),
                extract_jackknife_counts(ru_r, n_patch, n_rad),
            )

        # Cross-correlations for every unknown sample
        for k, name in enumerate(sample_names):
            U = u_cats[name]
            ud = treecorr.NNCorrelation(**kw)
            ur = treecorr.NNCorrelation(**kw)
            ud.process(U, D)
            ur.process(U, R)
            gid = u_rand_group[name]
            (ud_w, ud_t, ud_jk, udt_jk), (ur_w, ur_t, ur_jk, urt_jk) = (
                extract_jackknife_counts(c, n_patch, n_rad, reference_only=gid is None)
                for c in (ud, ur)
            )
            if gid is not None:
                (rud_w, rud_t, rud_jk, rudt_jk), (rur_w, rur_t, rur_jk, rurt_jk) = (
                    rand_cache[gid]
                )
                xi[s_idx, k + 1] = combine_counts_to_xi(
                    ud_w, ud_t, ur_w, ur_t, rud_w, rud_t, rur_w, rur_t, "LS"
                )
                xi_jk[:, s_idx, k + 1] = combine_counts_to_xi(
                    ud_jk, udt_jk, ur_jk, urt_jk, rud_jk, rudt_jk, rur_jk, rurt_jk, "LS"
                )
            else:
                xi[s_idx, k + 1] = combine_counts_to_xi(
                    ud_w, ud_t, None, None, None, None, ur_w, ur_t, "DP"
                )
                xi_jk[:, s_idx, k + 1] = combine_counts_to_xi(
                    ud_jk, udt_jk, None, None, None, None, ur_jk, urt_jk, "DP"
                )

    mag_c = np.broadcast_to(
        np.asarray(tracer.mag_c, dtype=np.float64), (n_slice,)
    ).copy()
    return RawTracerPairs(
        tracer=tracer.name,
        z_edges=z_edges,
        r_edges=r_edges,
        scale_unit=config.scale_unit,
        samples=["auto", *sample_names],
        estimators=estimators,
        xi=xi,
        xi_jk=xi_jk,
        n_ref_dat=n_ref_dat,
        n_ref_ran=n_ref_ran,
        nominal_range=tracer.nominal_range,
        mag_c=mag_c,
    )


# ---------------------------------------------------------------------------
# Exact Limber dark-matter kernel and exact angular-scale magnification ops
# ---------------------------------------------------------------------------


def _j0_bar(k: np.ndarray, r_lo: np.ndarray, r_hi: np.ndarray) -> np.ndarray:
    """Area-averaged J0(k r) over radial bins [r_lo, r_hi], shape ``(n_bin, n_k)``."""
    kr_lo = r_lo[:, None] * k[None, :]
    kr_hi = r_hi[:, None] * k[None, :]
    num = 2.0 * (r_hi[:, None] * j1(kr_hi) - r_lo[:, None] * j1(kr_lo))
    den = k[None, :] * (r_hi[:, None] ** 2 - r_lo[:, None] ** 2)
    return np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)


def matter_kernel_at_angles(
    cosmo,
    z_lens: np.ndarray,
    theta_edges_rad: np.ndarray,
    weights: np.ndarray,
    *,
    nonlinear: bool = True,
    n_k: int = 2048,
) -> np.ndarray:
    """Compute ``K(z_l) = (H(z_l)/c) sum_b w_b int (k dk/2pi) P(k, z_l) J0_bar(k chi(z_l) theta_b)``.

    Parameters
    ----------
    z_lens : (N_l,)
        Lens redshifts where the matter power spectrum is evaluated.
    theta_edges_rad : (N_rad + 1,) or (N_l, N_rad + 1)
        Angular bin edges in radians.
    weights : (N_rad,)
        Normalised angular bin weights.
    """
    import pyccl as ccl

    z_arr = np.atleast_1d(np.asarray(z_lens, dtype=np.float64))
    z_safe = np.maximum(z_arr, 1e-4)
    a = 1.0 / (1.0 + z_safe)
    chi = ccl.comoving_radial_distance(cosmo, a)  # Mpc
    h = float(cosmo["h"])
    hz_over_c = ccl.h_over_h0(cosmo, a) * (100.0 * h / 299792.458)  # 1/Mpc

    k = np.geomspace(1e-4, 50.0, n_k)  # 1/Mpc
    ln_k = np.log(k)
    th = np.asarray(theta_edges_rad, dtype=np.float64)
    per_z_theta = th.ndim == 2

    out = np.zeros(len(z_arr), dtype=np.float64)
    for i in range(len(z_arr)):
        if z_arr[i] <= 1e-4:
            continue
        pk = (
            ccl.nonlin_matter_power(cosmo, k, a[i])
            if nonlinear
            else ccl.linear_matter_power(cosmo, k, a[i])
        )
        th_i = th[i] if per_z_theta else th
        r_edges_mpc = chi[i] * th_i
        j0b = _j0_bar(k, r_edges_mpc[:-1], r_edges_mpc[1:])
        integ = (k[None, :] ** 2 / (2.0 * np.pi)) * pk[None, :] * j0b
        w_bins = hz_over_c[i] * np.trapezoid(integ, ln_k, axis=1)
        out[i] = float(np.sum(weights * w_bins))
    return out


@dataclass
class WzOperators:
    """Linear Limber projection operators for clustering + exact magnification."""

    z_grid: np.ndarray  # (n_g,)
    z_lo: np.ndarray  # (n_s,)
    z_hi: np.ndarray  # (n_s,)
    z_mid: np.ndarray  # (n_s,)
    dz: np.ndarray  # (n_s,)
    w_mm: np.ndarray  # (n_s,)
    R_mat: np.ndarray  # (n_s, n_g): slice average of any f(z) on z_grid
    M_r_to_u: np.ndarray  # (n_s, n_g): w_{g_r, mu_u} / (c_u b_r) = M_r_to_u @ n_u
    M_u_to_r: np.ndarray  # (n_s, n_g): w_{mu_r, g_u} / c_r = M_u_to_r @ (b_u n_u)
    M_kk: np.ndarray  # (n_s, n_g): w_{mu_r, mu_u} / (c_u c_r) = M_kk @ n_u


def slice_average_matrix(
    z_grid: np.ndarray, z_lo: np.ndarray, z_hi: np.ndarray
) -> np.ndarray:
    """Exact piecewise-linear slice-average matrix ``R``: ``(R @ f)_i = mean_{[lo_i, hi_i]} f(z)``."""
    z_g = np.asarray(z_grid, dtype=np.float64)
    n_g = len(z_g)
    n_s = len(z_lo)
    R = np.zeros((n_s, n_g), dtype=np.float64)
    # Integrate each hat basis function analytically over [lo_i, hi_i]
    for j in range(n_g):
        # Left segment [z_{j-1}, z_j] where hat(z) = (z - z_{j-1}) / (z_j - z_{j-1})
        if j > 0:
            a, b = z_g[j - 1], z_g[j]
            u = np.clip(z_lo, a, b)
            v = np.clip(z_hi, a, b)
            pos = v > u
            R[pos, j] += 0.5 * ((v[pos] - a) ** 2 - (u[pos] - a) ** 2) / (b - a)
        # Right segment [z_j, z_{j+1}] where hat(z) = (z_{j+1} - z) / (z_{j+1} - z_j)
        if j < n_g - 1:
            a, b = z_g[j], z_g[j + 1]
            u = np.clip(z_lo, a, b)
            v = np.clip(z_hi, a, b)
            pos = v > u
            R[pos, j] += 0.5 * ((b - u[pos]) ** 2 - (b - v[pos]) ** 2) / (b - a)
    dz = np.asarray(z_hi, dtype=np.float64) - np.asarray(z_lo, dtype=np.float64)
    return R / dz[:, None]


def build_wz_operators(
    cosmo,
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    z_grid: np.ndarray,
    sub_r_edges: np.ndarray | list[np.ndarray],
    *,
    scale_unit: str = "Mpc/h",
    r_power: float = -1.0,
    nonlinear: bool = True,
    n_k: int = 1024,
) -> WzOperators:
    """Build exact clustering and angular-scale magnification operators on ``z_grid``."""
    import pyccl as ccl

    cosmo = make_cosmology(cosmo)
    z_lo = np.asarray(z_lo, dtype=np.float64)
    z_hi = np.asarray(z_hi, dtype=np.float64)
    z_mid = 0.5 * (z_lo + z_hi)
    dz = z_hi - z_lo
    z_g = np.asarray(z_grid, dtype=np.float64)
    n_s = len(z_mid)
    n_g = len(z_g)

    if isinstance(sub_r_edges, list):
        if len(sub_r_edges) != n_s:
            raise ValueError(
                f"Per-slice sub_r_edges length {len(sub_r_edges)} != n_slice {n_s}"
            )
        slice_r_edges = [np.asarray(e, dtype=np.float64) for e in sub_r_edges]
    else:
        arr_e = np.asarray(sub_r_edges, dtype=np.float64)
        slice_r_edges = [arr_e for _ in range(n_s)]

    slice_weights = [radial_bin_weights(e, r_power=r_power) for e in slice_r_edges]
    theta_slices = [
        physical_to_angular_rad(
            cosmo, z_mid[i], slice_r_edges[i], scale_unit=scale_unit
        )
        for i in range(n_s)
    ]

    # w_mm(z_i): diagonal clustering kernel at each slice's own angular annulus
    w_mm = np.array(
        [
            matter_kernel_at_angles(
                cosmo,
                np.array([z_mid[i]]),
                theta_slices[i],
                slice_weights[i],
                nonlinear=nonlinear,
                n_k=n_k,
            )[0]
            for i in range(n_s)
        ],
        dtype=np.float64,
    )

    # Exact piecewise-linear slice average operator R_mat (n_s, n_g)
    R_mat = slice_average_matrix(z_g, z_lo, z_hi)

    # Trapezoidal quadrature weights on z_grid
    w_trap = np.zeros(n_g, dtype=np.float64)
    dz_g = np.diff(z_g)
    w_trap[:-1] += 0.5 * dz_g
    w_trap[1:] += 0.5 * dz_g

    # Lensing efficiency operator Q_op(z_l, z_s) so q(z_l) = Q_op @ n
    z_safe = np.maximum(z_g, 1e-4)
    a_g = 1.0 / (1.0 + z_safe)
    chi_g = ccl.comoving_radial_distance(cosmo, a_g)
    e_g = ccl.h_over_h0(cosmo, a_g)
    h = float(cosmo["h"])
    omega_m = float(cosmo["Omega_m"])
    pref = 1.5 * omega_m * (100.0 * h / 299792.458)  # 1/Mpc
    geom = np.maximum(
        (chi_g[None, :] - chi_g[:, None]) / np.maximum(chi_g[None, :], 1e-30), 0.0
    )
    L_mat = pref * ((1.0 + z_safe) * chi_g / e_g)[:, None] * geom
    L_mat = np.where(z_g[:, None] > 1e-4, L_mat, 0.0)
    Q_op = L_mat * w_trap[None, :]  # (n_g, n_g)

    # Lensing efficiency of each reference tophat slice n_{r,i}(z):
    # n_{r,i} is represented on z_grid via R_mat[i] / w_trap (integral = 1)
    # Use direct analytical tophat weights for q_{r,i}(z_l)
    q_r = np.zeros((n_s, n_g), dtype=np.float64)
    for i in range(n_s):
        # 5-point Gauss-Legendre inside [z_lo[i], z_hi[i]] for exact q_{r,i}
        gl_x, gl_w = np.polynomial.legendre.leggauss(5)
        z_pts = 0.5 * (z_lo[i] + z_hi[i]) + 0.5 * dz[i] * gl_x
        w_pts = 0.5 * gl_w
        chi_pts = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_pts))
        g_pts = np.maximum(
            (chi_pts[None, :] - chi_g[:, None]) / np.maximum(chi_pts[None, :], 1e-30),
            0.0,
        )
        q_r[i] = pref * ((1.0 + z_safe) * chi_g / e_g) * (g_pts @ w_pts)
    q_r = np.where(z_g[None, :] > 1e-4, q_r, 0.0)

    # Compute exact angular-scale matter kernel K[i, l] = K(Theta_i; z_l) on coarse lens knots
    # and interpolate onto z_g for fast exact Limber integrals!
    k_grid = np.geomspace(1e-4, 50.0, n_k)
    ln_k = np.log(k_grid)
    z_max_needed = min(float(z_g[-1]), float(z_hi.max()))
    z_knots = np.unique(
        np.r_[
            np.geomspace(
                max(float(z_g[z_g > 1e-4][0]), 0.005), min(0.2, z_max_needed), 14
            ),
            np.linspace(min(0.2, z_max_needed), z_max_needed, 36),
        ]
    )
    a_k = 1.0 / (1.0 + z_knots)
    chi_k = ccl.comoving_radial_distance(cosmo, a_k)
    hz_c_k = ccl.h_over_h0(cosmo, a_k) * (100.0 * h / 299792.458)
    pk_knots = np.stack(
        [
            ccl.nonlin_matter_power(cosmo, k_grid, ai)
            if nonlinear
            else ccl.linear_matter_power(cosmo, k_grid, ai)
            for ai in a_k
        ]
    )  # (n_knot, n_k)

    # For each slice i, evaluate K(Theta_i; z_knot) for z_knot <= z_hi[i]
    M_r_to_u = np.zeros((n_s, n_g), dtype=np.float64)
    M_u_to_r = np.zeros((n_s, n_g), dtype=np.float64)
    M_kk = np.zeros((n_s, n_g), dtype=np.float64)

    for i in range(n_s):
        # M_r_to_u: reference at z_i lenses background unknown -> localized at z_i,
        # so K(Theta_i; z) = w_mm[i] across the narrow slice!
        M_r_to_u[i] = w_mm[i] * (R_mat[i] @ Q_op)

        # For foreground lens redshifts z_l < z_hi[i], compute exact K(Theta_i; z_l)
        active = z_knots <= z_hi[i] + 0.05
        K_knots = np.zeros(len(z_knots), dtype=np.float64)
        for m in np.flatnonzero(active):
            r_m = chi_k[m] * theta_slices[i]  # comoving Mpc at lens redshift z_m!
            j0b = _j0_bar(k_grid, r_m[:-1], r_m[1:])
            integ = (k_grid[None, :] ** 2 / (2.0 * np.pi)) * pk_knots[m][None, :] * j0b
            w_bins = hz_c_k[m] * np.trapezoid(integ, ln_k, axis=1)
            K_knots[m] = float(np.sum(slice_weights[i] * w_bins))
        K_grid_i = np.interp(z_g, z_knots, K_knots, left=0.0, right=0.0)
        K_grid_i = np.where(z_g > 1e-4, K_grid_i, 0.0)

        # M_u_to_r[i, l] = q_r[i, l] * K(Theta_i; z_l) * w_trap[l]
        M_u_to_r[i] = q_r[i] * K_grid_i * w_trap
        # M_kk[i, s] = sum_l q_r[i, l] * K(Theta_i; z_l) * w_trap[l] * Q_op[l, s]
        M_kk[i] = M_u_to_r[i] @ Q_op

    return WzOperators(
        z_grid=z_g,
        z_lo=z_lo,
        z_hi=z_hi,
        z_mid=z_mid,
        dz=dz,
        w_mm=w_mm,
        R_mat=R_mat,
        M_r_to_u=M_r_to_u,
        M_u_to_r=M_u_to_r,
        M_kk=M_kk,
    )


@dataclass
class JointClusteringMeasurement:
    """Annulus-integrated joint clustering-redshift measurement across all tracers and bins."""

    annulus: tuple[float, float]
    scale_unit: str
    r_power: float
    samples: list[str]  # ordered unknown sample names (e.g. g0..g4, l0..l3)
    z_lo: np.ndarray  # (n_slice_total,)
    z_hi: np.ndarray  # (n_slice_total,)
    z_mid: np.ndarray  # (n_slice_total,)
    dz: np.ndarray  # (n_slice_total,)
    tracer: list[str]  # (n_slice_total,)
    ref_mag_c: np.ndarray  # (n_slice_total,)
    w_mm: np.ndarray  # (n_slice_total,)
    w_rr: np.ndarray  # (n_slice_total,)
    w_rr_jk: np.ndarray  # (n_patch, n_slice_total)
    b_r: np.ndarray  # (n_slice_total,)
    b_r_err: np.ndarray  # (n_slice_total,)
    w_ur: np.ndarray  # (n_sample, n_slice_total)
    w_ur_jk: np.ndarray  # (n_patch, n_sample, n_slice_total)
    nb: np.ndarray  # (n_sample, n_slice_total): y_i = w_ur / sqrt(w_rr dz w_mm)
    nb_jk: np.ndarray  # (n_patch, n_sample, n_slice_total)
    nb_err: np.ndarray  # (n_sample, n_slice_total)
    joint_cov: np.ndarray  # (n_sample * n_slice_total, n_sample * n_slice_total)
    operators: WzOperators
    overlaps: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_patch(self) -> int:
        return self.nb_jk.shape[0]

    @property
    def n_sample(self) -> int:
        return len(self.samples)

    @property
    def n_slice(self) -> int:
        return len(self.z_mid)

    def sample_cov(
        self, sample_idx: int, slice_mask: np.ndarray | None = None
    ) -> np.ndarray:
        rows = self.nb_jk[:, sample_idx, :]
        if slice_mask is not None:
            rows = rows[:, slice_mask]
        return jackknife_covariance(rows)


def assemble_joint_measurement(
    raw_tracers: list[RawTracerPairs],
    z_grid: np.ndarray,
    annulus: tuple[float, float] = (1.5, 5.0),
    *,
    tracer_annuli: dict[str, tuple[float, float]] | None = None,
    r_power: float = -1.0,
    cosmo: Any = None,
    nonlinear: bool = True,
    overlaps: list[tuple[str, str, float, float]] | None = None,
) -> JointClusteringMeasurement:
    """Integrate raw multi-scale tracer pairs over ``annulus`` and assemble joint covariance.

    Concatenates nominal slices of every tracer into one unified measurement
    vector per sample, preserving shared jackknife patch indices across all
    tracers, lens bins, and source bins. Optional ``tracer_annuli`` overrides
    ``annulus`` per tracer (e.g. restricting DESI ELGs to ``r_p >= 2.5 Mpc/h``
    outside the LRG-on-ELG fiber-assignment patrol radius).
    """
    cosmo = make_cosmology(cosmo)
    if not raw_tracers:
        raise ValueError("raw_tracers must be non-empty")

    samples = raw_tracers[0].samples[1:]
    scale_unit = raw_tracers[0].scale_unit
    r_edges = raw_tracers[0].r_edges
    _, default_sub_edges = select_annulus_bins(r_edges, annulus)

    # First compute per-tracer integrated w_rr and w_ur (on ALL slices for overlap checks)
    per_tracer: dict[str, dict[str, Any]] = {}
    z_lo_all, z_hi_all, tracer_all, mag_c_all = [], [], [], []
    w_rr_all, w_rr_jk_all = [], []
    w_ur_all, w_ur_jk_all = [], []
    slice_sub_edges_all: list[np.ndarray] = []

    for rt in raw_tracers:
        if rt.samples[1:] != samples:
            raise ValueError(
                f"Sample mismatch in tracer {rt.tracer}: {rt.samples[1:]} vs {samples}"
            )
        tr_ann = (
            tracer_annuli[rt.tracer]
            if tracer_annuli is not None and rt.tracer in tracer_annuli
            else annulus
        )
        sel_r, sub_edges_t = select_annulus_bins(r_edges, tr_ann)
        r_weights = radial_bin_weights(sub_edges_t, r_power=r_power)

        # Weighted average over selected radial bins
        w_full = np.sum(
            rt.xi[..., sel_r] * r_weights[None, None, :], axis=-1
        )  # (n_s, 1+n_u)
        w_jk_full = np.sum(
            rt.xi_jk[..., sel_r] * r_weights[None, None, None, :], axis=-1
        )  # (n_p, n_s, 1+n_u)

        z_lo = rt.z_edges[:-1]
        z_hi = rt.z_edges[1:]
        z_mid = 0.5 * (z_lo + z_hi)
        dz = z_hi - z_lo
        th_sl = physical_to_angular_rad(
            cosmo, z_mid[:, None], sub_edges_t[None, :], scale_unit=scale_unit
        )
        w_mm_t = matter_kernel_at_angles(
            cosmo, z_mid, th_sl, r_weights, nonlinear=nonlinear
        )

        w_rr_t = w_full[:, 0]
        w_rr_jk_t = w_jk_full[:, :, 0]
        w_ur_t = w_full[:, 1:].T  # (n_u, n_s)
        w_ur_jk_t = np.transpose(w_jk_full[:, :, 1:], (0, 2, 1))  # (n_p, n_u, n_s)

        denom_t = np.sqrt(np.clip(w_rr_t, 1e-8, None) * dz * w_mm_t)
        denom_jk_t = np.sqrt(
            np.clip(w_rr_jk_t, 1e-8, None) * dz[None, :] * w_mm_t[None, :]
        )
        nb_t = w_ur_t / denom_t[None, :]
        nb_jk_t = w_ur_jk_t / denom_jk_t[:, None, :]

        per_tracer[rt.tracer] = dict(
            z_lo=z_lo,
            z_hi=z_hi,
            z_mid=z_mid,
            dz=dz,
            w_mm=w_mm_t,
            w_rr=w_rr_t,
            w_rr_jk=w_rr_jk_t,
            nb=nb_t,
            nb_jk=nb_jk_t,
        )

        # Select nominal slices for the stitched data vector
        if rt.nominal_range is not None:
            n_lo, n_hi = rt.nominal_range
            nom = (z_lo >= n_lo - 1e-6) & (z_hi <= n_hi + 1e-6)
        else:
            nom = np.ones(len(z_lo), dtype=bool)

        z_lo_all.append(z_lo[nom])
        z_hi_all.append(z_hi[nom])
        n_nom = int(np.count_nonzero(nom))
        tracer_all.extend([rt.tracer] * n_nom)
        slice_sub_edges_all.extend([sub_edges_t] * n_nom)
        mc = np.zeros(len(z_lo)) if rt.mag_c is None else rt.mag_c
        mag_c_all.append(mc[nom])
        w_rr_all.append(w_rr_t[nom])
        w_rr_jk_all.append(w_rr_jk_t[:, nom])
        w_ur_all.append(w_ur_t[:, nom])
        w_ur_jk_all.append(w_ur_jk_t[:, :, nom])

    z_lo = np.concatenate(z_lo_all)
    z_hi = np.concatenate(z_hi_all)
    z_mid = 0.5 * (z_lo + z_hi)
    dz = z_hi - z_lo
    ref_mag_c = np.concatenate(mag_c_all)
    w_rr = np.concatenate(w_rr_all)
    w_rr_jk = np.concatenate(w_rr_jk_all, axis=1)
    w_ur = np.concatenate(w_ur_all, axis=1)
    w_ur_jk = np.concatenate(w_ur_jk_all, axis=2)

    ops = build_wz_operators(
        cosmo,
        z_lo,
        z_hi,
        z_grid,
        slice_sub_edges_all if tracer_annuli else default_sub_edges,
        scale_unit=scale_unit,
        r_power=r_power,
        nonlinear=nonlinear,
    )
    w_mm = ops.w_mm

    b_r = np.sqrt(np.clip(w_rr * dz / w_mm, 1e-8, None))
    b_r_jk = np.sqrt(np.clip(w_rr_jk * dz[None, :] / w_mm[None, :], 1e-8, None))
    b_r_err = np.sqrt(np.maximum(np.diag(jackknife_covariance(b_r_jk)), 0.0))

    denom = np.sqrt(np.clip(w_rr, 1e-8, None) * dz * w_mm)
    denom_jk = np.sqrt(np.clip(w_rr_jk, 1e-8, None) * dz[None, :] * w_mm[None, :])
    nb = w_ur / denom[None, :]
    nb_jk = w_ur_jk / denom_jk[:, None, :]

    # Full joint jackknife covariance across all (sample, slice)
    flat_jk = nb_jk.reshape(nb_jk.shape[0], -1)
    joint_cov = jackknife_covariance(flat_jk)
    nb_err = np.sqrt(np.maximum(np.diag(joint_cov), 0.0)).reshape(
        len(samples), len(z_mid)
    )

    # Cross-tracer overlap consistency checks (e.g. LRG vs ELG on 0.80..1.10)
    overlap_reports: list[dict[str, Any]] = []
    if overlaps:
        from scipy.stats import chi2 as chi2_dist

        for t1, t2, o_lo, o_hi in overlaps:
            if t1 not in per_tracer or t2 not in per_tracer:
                continue
            a, b = per_tracer[t1], per_tracer[t2]
            ia = np.flatnonzero((a["z_lo"] >= o_lo - 1e-6) & (a["z_hi"] <= o_hi + 1e-6))
            ib = np.flatnonzero((b["z_lo"] >= o_lo - 1e-6) & (b["z_hi"] <= o_hi + 1e-6))
            if not len(ia) or len(ia) != len(ib):
                continue
            per_sample = {}
            for k, sname in enumerate(samples):
                diff = a["nb"][k, ia] - b["nb"][k, ib]
                d_jk = a["nb_jk"][:, k, ia] - b["nb_jk"][:, k, ib]
                good = np.isfinite(diff) & np.all(np.isfinite(d_jk), axis=0)
                if np.count_nonzero(good) < 1:
                    continue
                diff_g = diff[good]
                d_jk_g = d_jk[:, good]
                prec = jackknife_precision(d_jk_g, full=diff_g)
                stat = float(diff_g @ prec @ diff_g)
                dof = int(len(diff_g))
                pte = float(chi2_dist.sf(stat, dof))
                per_sample[sname] = dict(
                    nb_first=a["nb"][k, ia].tolist(),
                    nb_second=b["nb"][k, ib].tolist(),
                    diff=diff.tolist(),
                    diff_err=np.sqrt(
                        np.maximum(np.diag(jackknife_covariance(d_jk)), 0.0)
                    ).tolist(),
                    chi2=stat,
                    dof=dof,
                    pte=pte,
                )
            overlap_reports.append(
                dict(
                    tracers=[t1, t2],
                    z_lo=a["z_lo"][ia].tolist(),
                    z_hi=a["z_hi"][ia].tolist(),
                    samples=per_sample,
                )
            )

    return JointClusteringMeasurement(
        annulus=(float(default_sub_edges[0]), float(default_sub_edges[-1])),
        scale_unit=scale_unit,
        r_power=r_power,
        samples=samples,
        z_lo=z_lo,
        z_hi=z_hi,
        z_mid=z_mid,
        dz=dz,
        tracer=tracer_all,
        ref_mag_c=ref_mag_c,
        w_mm=w_mm,
        w_rr=w_rr,
        w_rr_jk=w_rr_jk,
        b_r=b_r,
        b_r_err=b_r_err,
        w_ur=w_ur,
        w_ur_jk=w_ur_jk,
        nb=nb,
        nb_jk=nb_jk,
        nb_err=nb_err,
        joint_cov=joint_cov,
        operators=ops,
        overlaps=overlap_reports,
    )


def forward_predict_nb(
    nz: np.ndarray,
    ops: WzOperators,
    b_r: np.ndarray,
    ref_mag_c: np.ndarray,
    *,
    b0: float = 1.0,
    alpha: float = 0.0,
    z_pivot: float | None = None,
    mag_c_u: float = 0.0,
    use_magnification: bool = True,
) -> np.ndarray:
    """Predict ``nb_i = w_ur(z_i) / (b_r(z_i) w_mm(z_i))`` including exact magnification.

    Separates the prediction into ``b0 * T_lin + T_const`` so callers can
    analytically marginalise or profile ``b0``.
    """
    t_lin, t_const = forward_design_terms(
        nz,
        ops,
        b_r,
        ref_mag_c,
        alpha=alpha,
        z_pivot=z_pivot,
        mag_c_u=mag_c_u,
        use_magnification=use_magnification,
    )
    return b0 * t_lin + t_const


def forward_design_terms(
    nz: np.ndarray,
    ops: WzOperators,
    b_r: np.ndarray,
    ref_mag_c: np.ndarray,
    *,
    alpha: float = 0.0,
    z_pivot: float | None = None,
    mag_c_u: float = 0.0,
    use_magnification: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(T_lin, T_const)`` such that ``nb_model = b0 * T_lin + T_const``.

    Works for a single ``nz`` ``(n_g,)`` or a batch ``(n_draw, n_g)``.
    """
    n_arr = np.asarray(nz, dtype=np.float64)
    z_g = ops.z_grid
    if z_pivot is None:
        z_pivot = float(0.5 * (ops.z_mid[0] + ops.z_mid[-1]))
    tilt = ((1.0 + z_g) / (1.0 + z_pivot)) ** float(alpha)
    bn = n_arr * tilt

    # Leading clustering term: R_mat @ (tilt * n_u)
    t_lin = bn @ ops.R_mat.T
    if not use_magnification:
        return t_lin, np.zeros_like(t_lin)

    inv_wmm = 1.0 / np.maximum(ops.w_mm, 1e-30)
    cr_over_br = ref_mag_c / np.maximum(b_r, 1e-6)

    # Unknown lenses reference: (c_r / b_r) * (M_u_to_r @ (b0 * tilt * n_u)) / w_mm
    t_lin = t_lin + (bn @ ops.M_u_to_r.T) * (cr_over_br * inv_wmm)

    # Reference lenses unknown + kappa x kappa (independent of b0!)
    t_ru = (n_arr @ ops.M_r_to_u.T) * (mag_c_u * inv_wmm)
    t_kk = (n_arr @ ops.M_kk.T) * (mag_c_u * cr_over_br * inv_wmm)
    t_const = t_ru + t_kk
    return t_lin, t_const
