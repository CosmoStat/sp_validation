"""Real-space (configuration-space) Fisher forecast, alongside the harmonic one.

DES-Y6 3x2pt is a real-space analysis: w(theta), gamma_t(theta), xi_pm(theta)
with angular / physical R_min cuts. Our default pipeline (forecast.py) is
harmonic and applies DES-Y6's physical R_min as a per-pair ell_max via a Limber
translation. An ell_max cut and a real-space theta_min cut do NOT remove the
same information, so the harmonic translation is a candidate contributor to the
DES-Y6 fidelity residual (constitution Desired State #5).

This module builds the *same forecast in configuration space* so the cost of the
harmonic approximation becomes a measured number. It shares cosmology, n(z), and
systematics with forecast.py; the only difference is the space the data vector
and the scale cuts live in.

Design — one discrete Hankel transform W, used for BOTH the data vector and the
covariance, so the two paths differ by nothing except the cuts:

  xi_mu^A(theta_i) = (1/2pi) int dl  l J_mu(l theta_i) C_l^A
                   = sum_k W^A[i,k] C^A(l_k),   W^A[i,k] = (dl_k l_k / 2pi) J_mu(l_k theta_i)

  Cov[xi_mu^A(t_i), xi_nu^B(t_j)]
     = (1 / 2pi Omega_s) int dl l J_mu J_nu [C^AC C^BD + C^AD C^BC]
     = sum_k W^A[i,k] W^B[j,k] G^AB(l_k) / ((2 l_k + 1) f_sky dl_k)

The second line is the disconnected Gaussian C_l covariance (diagonal in l, the
same Knox variance forecast.py uses) projected through the very same W. With no
cuts the real-space and harmonic Fishers therefore carry the same information;
applying theta_min instead of ell_max is what makes them differ — which is the
whole point of the comparison.

Non-Gaussian covariance (SSC/cNG) is supported via covariance.model: the smooth
halo-model block M^{AB}(l, l') for each tracer-pair pair is computed on a coarse
ell grid (forecast.nongaussian_blocks), interpolated in log-ell onto the fine
grid, and projected through the SAME W as a double sum,
  Cov_xi_NG[a, b] = sum_{k,k'} W^A[i,k] M^{AB}(l_k, l_k') W^B[j,k'],
then added to the Gaussian term above. The harmonic reference uses the identical
interpolated blocks (no W projection), so real/harm stays the pure cut cost even
under the full covariance — not a cut + covariance-model confound.

theta_min per pair uses the SAME physical R_min as the harmonic pair_ell_max
(scale_cuts.rmin_*): theta_min = R_min / chi_perp(z_eff). So one R_min feeds both
ell_max = prefactor * chi / R_min (harmonic) and theta_min = R_min / chi (real),
isolating exactly the harmonic-vs-real cut translation.

Fidelity of the xi_pm cut (DES-Y6 Section IV C): the published w(theta) and
gamma_t(theta) cuts ARE physical (9 and 6 Mpc/h, linear-bias case) and our
rmin_pp/rmin_ps match them. The published xi_pm cut is a [Delta chi^2]max=5
baryon/nonlinear criterion giving per-bin-pair theta_min DISTINCT for xi_+ and
xi_-; we capture the dominant +/- ASYMMETRY (not the per-pair detail) via the
DES-Y3 first-Bessel-zero relation (arXiv:2203.07128): xi_+ keeps theta_min =
rmin_ss/chi and xi_- is cut at theta_min larger by j_{4,1}/j_{0,1} = 3.1555
(scale_cuts.xim_theta_min_ratio), because xi_- responds to higher ell than xi_+
at the same theta. A single-ell_max harmonic path cannot represent this split,
so it is now part of the real-vs-harmonic cut-translation cost. The remaining
approximation is the per-bin-pair detail of the Delta-chi^2 cut (needs the
[Y6MODEL] companion table); the +/- split, the larger effect, is now applied.

Requires numpy / scipy / pyccl. Run on a compute node like forecast.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import forecast as fc
import numpy as np
import pyccl as ccl
from nz import load_nz
from scipy.special import jv

from config import ForecastConfig, load_config

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)

# Bessel order of each real-space observable (flat-sky Hankel transform of C_l).
#   w(theta)        clustering  (lens x lens)    J_0
#   gamma_t(theta)  GGL         (lens x source)  J_2
#   xi_+(theta)     shear       (source x source) J_0
#   xi_-(theta)     shear       (source x source) J_4
COMPONENTS = {"pp": [("w", 0)], "ps": [("gammat", 2)], "ss": [("xip", 0), ("xim", 4)]}


def pair_theta_min_rad(
    cosmo, cfg: ForecastConfig, tracers, pair, order: int = 0
) -> float:
    """Angular small-scale cut from the same physical R_min as the harmonic ell_max.

    theta_min = R_min / chi_perp(z_eff); the harmonic path instead forms
    ell_max ~ prefactor * chi / R_min from the identical R_min, so the two paths
    cut on one number in their two native spaces.

    For the shear xi_- component (Bessel order 4) the cut is pushed to a larger
    angle by xim_theta_min_ratio = j_{4,1}/j_{0,1}: xi_- responds to higher ell
    than xi_+ at the same theta, so removing a common ell_max requires the larger
    theta_min. This per-component asymmetry (DES-Y3 first-Bessel-zero cuts,
    arXiv:2203.07128) is invisible to the single-ell_max harmonic path."""
    sc = cfg.scale_cuts
    if sc.model == "global_ell":
        # No physical R_min in this mode; map the global ell_max to a theta_min.
        base = math.pi / float(sc.ell_max)
    else:
        family = fc.pair_probe_type(tracers, pair)
        rmin = {"pp": sc.rmin_pp_mpc_h, "ps": sc.rmin_ps_mpc_h, "ss": sc.rmin_ss_mpc_h}[
            family
        ]
        z_scale = max(fc.pair_scale_redshift(tracers, pair), 0.01)
        chi_mpc_h = (
            ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + z_scale)) * cfg.cosmology.h
        )
        base = rmin / chi_mpc_h
    if order == 4:
        base *= sc.xim_theta_min_ratio
    return float(base)


def transform_weights(
    ells: np.ndarray,
    delta_ell: np.ndarray,
    theta_rad: np.ndarray,
    order: int,
    bin_edges: np.ndarray | None = None,
    n_sub: int = 24,
) -> np.ndarray:
    """W[i,k] = (dl_k l_k / 2pi) <J_order(l_k theta)>_bin: the discrete Hankel kernel
    shared by the data vector and the covariance.

    With bin_edges the Bessel function is averaged over each theta bin with weight
    theta. Without it (June 2026) it is evaluated at a point: the white-noise part
    of the covariance then grows like the arbitrary upper ell of the grid, because
    an infinitely narrow theta bin holds no pairs."""
    pref = (delta_ell * ells / (2.0 * math.pi))[None, :]
    if bin_edges is None:
        return jv(order, np.outer(theta_rad, ells)) * pref
    out = np.zeros((len(bin_edges) - 1, len(ells)))
    x, w = np.polynomial.legendre.leggauss(n_sub)
    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        th = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        wt = w * th
        out[i] = (wt[:, None] * jv(order, np.outer(th, ells))).sum(0) / wt.sum()
    return out * pref


def fine_ng_blocks(
    cosmo,
    cfg: ForecastConfig,
    tracers,
    pairs,
    fine_ells,
    f_sky,
    zmax,
    want_ssc,
    want_cng,
):
    """Non-Gaussian (SSC/cNG) covariance blocks on the fine Hankel ell grid.

    The halo-model SSC/cNG covariance couples ell bins but is smooth in log-ell,
    so we compute it once on a coarse grid (realspace_ng_n_ell points) with the
    same forecast.nongaussian_blocks the harmonic path uses, then interpolate
    each (pair, pair') block (2D linear in log-ell) onto the fine grid. The fine
    grid — needed for the oscillatory Bessel data-vector transform — would be far
    too expensive to evaluate the halo-model integrals on directly.

    Returns {(pa_idx, pb_idx): M_fine (n_fine x n_fine)} for all ordered pair
    index combinations (forecast.nongaussian_blocks fills both triangles)."""
    from scipy.interpolate import RegularGridInterpolator

    sc = cfg.scale_cuts
    # The halo-model SSC/cNG Limber integrals converge only over a moderate ell
    # range (the harmonic path runs them on [ell_min, ell_max] ~ [30, 3000]); the
    # full fine range [2, 20000] makes the SSC integrator diverge. Compute the NG
    # blocks on a clamped coarse range and fill 0 outside it: NG is negligible
    # below ~ell=20 (super-sample/trispectrum terms grow with ell) and the scales
    # the theta_min cuts retain sit inside the upper cap, so the truncated tails
    # carry little covariance.
    coarse_min = max(sc.realspace_ell_min, 20.0)
    coarse_max = min(sc.realspace_ell_max, 6000.0)
    coarse = np.geomspace(coarse_min, coarse_max, sc.realspace_ng_n_ell)
    blocks = fc.nongaussian_blocks(
        cosmo, cfg, tracers, pairs, coarse, f_sky, zmax, want_ssc, want_cng
    )
    logc = np.log(coarse)
    logf = np.log(fine_ells)
    fx, fy = np.meshgrid(logf, logf, indexing="ij")
    pts = np.column_stack([fx.ravel(), fy.ravel()])
    n_fine = len(fine_ells)
    fine: dict[tuple[int, int], np.ndarray] = {}
    for key, m in blocks.items():
        interp = RegularGridInterpolator(
            (logc, logc), m, method="linear", bounds_error=False, fill_value=0.0
        )
        fine[key] = interp(pts).reshape(n_fine, n_fine)
    return fine


def _harmonic_fisher(
    fid_cls,
    tracers,
    pairs,
    pair_masks,
    ells,
    delta_ell,
    f_sky,
    derivs,
    all_params,
    ng_blocks,
):
    """Harmonic-reference Fisher on the SAME fine ell grid as the real-space path,
    cut in ell_max (via pair_masks) instead of theta_min. Disconnected Gaussian
    (Knox, diagonal in ell) plus, when ng_blocks is given, the identical
    interpolated SSC/cNG blocks the real-space covariance uses (indexed by fine
    ell). Keeping the covariance model matched makes real/harmonic the pure
    cut-translation cost rather than a cut + covariance-model difference."""
    pair_index = {pair: idx for idx, pair in enumerate(pairs)}
    entries = [(p, k) for p in pairs for k in range(len(ells)) if pair_masks[p][k]]
    n = len(entries)
    ctot = [fc.total_signal_matrix(fid_cls, tracers, k) for k in range(len(ells))]
    cov = np.zeros((n, n))
    for a, (pa, ka) in enumerate(entries):
        ia, ja = pa
        for b, (pb, kb) in enumerate(entries):
            val = 0.0
            if ng_blocks is not None:
                val += ng_blocks[(pair_index[pa], pair_index[pb])][ka, kb]
            if ka == kb:
                ib, jb = pb
                pref = (2.0 * ells[ka] + 1.0) * f_sky * delta_ell[ka]
                cm = ctot[ka]
                val += (cm[ia, ib] * cm[ja, jb] + cm[ia, jb] * cm[ja, ib]) / pref
            cov[a, b] = val
    inv_cov = np.linalg.pinv(cov, rcond=1.0e-12)
    dvecs = [np.array([derivs[p][pp][kk] for (pp, kk) in entries]) for p in all_params]
    fisher = np.zeros((len(all_params), len(all_params)))
    for a in range(len(all_params)):
        for b in range(len(all_params)):
            fisher[a, b] = float(dvecs[a] @ inv_cov @ dvecs[b])
    used = sorted({float(ells[k]) for (_, k) in entries})
    return fisher, used


def _marginalize(fisher: np.ndarray, cfg: ForecastConfig, params, specs):
    """Add the external prior + nuisance priors, invert, return (sigmas, cov)."""
    fisher = fisher.copy()
    fisher[: len(params), : len(params)] += fc.prior_fisher(cfg, params)
    for idx, spec in enumerate(specs, start=len(params)):
        fisher[idx, idx] += 1.0 / spec.prior_sigma**2
    cov = np.linalg.pinv(fisher, rcond=1.0e-12)
    sigmas = {p: math.sqrt(max(cov[i, i], 0.0)) for i, p in enumerate(params)}
    return sigmas, cov


def run_realspace_forecast(
    cfg: ForecastConfig, harmonic_reference: bool = True
) -> dict:
    f_sky = cfg.area_deg2 / fc.FULL_SKY_DEG2
    params = list(cfg.fisher.parameters)
    z = np.linspace(0.001, 2.5, cfg.fisher.z_samples)

    src_table = load_nz(cfg.source.nz_file)
    lens_table = load_nz(cfg.lens.nz_file)
    lens_nz0 = fc.interp_bins(lens_table, z)
    src_nz0 = fc.interp_bins(src_table, z)

    sc = cfg.scale_cuts
    # Fine ell grid for the Hankel transform (NOT the coarse harmonic bands).
    ell_edges = np.geomspace(
        sc.realspace_ell_min, sc.realspace_ell_max, sc.realspace_n_ell + 1
    )
    ells = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    delta_ell = np.diff(ell_edges)

    # theta grid (arcmin -> rad), log-spaced; per-pair theta_min cuts applied below.
    theta_edges = None
    if sc.realspace_bin_average:
        theta_edges = (
            np.geomspace(
                sc.realspace_theta_min_arcmin,
                sc.realspace_theta_max_arcmin,
                sc.realspace_n_theta + 1,
            )
            * ARCMIN_TO_RAD
        )
        theta_rad = np.sqrt(theta_edges[:-1] * theta_edges[1:])
        theta_arcmin = theta_rad / ARCMIN_TO_RAD
    else:
        theta_min_grid = max(0.5, 0.0)  # arcmin floor for the grid itself
        theta_arcmin = np.geomspace(
            theta_min_grid, sc.realspace_theta_max_arcmin, sc.realspace_n_theta
        )
        theta_rad = theta_arcmin * ARCMIN_TO_RAD

    ia_fid = (
        cfg.systematics.intrinsic_alignment.amplitude
        if cfg.systematics.intrinsic_alignment.enabled
        else 0.0
    )
    fid = fc.build_cosmology(cfg)
    tracers = fc.make_tracers(
        fid, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
    )
    pairs = fc.data_pairs(tracers, cfg)
    if not pairs:
        raise ValueError("no tracer pairs selected by the probe configuration")
    fid_cls = fc.compute_cls(fid, tracers, ells)

    # cosmological-parameter derivatives (dC_l/dp on the fine ell grid)
    derivs: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    fp = fc.fiducial_params(cfg)
    for param in params:
        step = fc.COSMO_STEPS[param]
        plus = dict(fp)
        minus = dict(fp)
        plus[param] += step
        minus[param] -= step
        cp = fc.build_cosmology(cfg, **plus)
        cm = fc.build_cosmology(cfg, **minus)
        tp = fc.make_tracers(
            cp, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
        )
        tm = fc.make_tracers(
            cm, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
        )
        clsp = fc.compute_cls(cp, tp, ells)
        clsm = fc.compute_cls(cm, tm, ells)
        derivs[param] = {
            pair: (clsp[pair] - clsm[pair]) / (2.0 * step) for pair in pairs
        }

    specs = fc.nuisance_specs(cfg, tracers, src_table, lens_table)
    derivs.update(
        fc.nuisance_derivatives(
            fid,
            cfg,
            src_table,
            lens_table,
            z,
            lens_nz0,
            src_nz0,
            ells,
            tracers,
            pairs,
            fid_cls,
            specs,
        )
    )
    all_params = params + [s.name for s in specs]

    # ---- assemble real-space data-vector entries (pair, component, theta index) ----
    # Each entry survives only if theta_i >= theta_min(pair). The per-entry W rows
    # transform C_l -> xi and (via the same rows) build the covariance.
    entries: list[dict] = []
    for pair in pairs:
        family = fc.pair_probe_type(tracers, pair)
        for cname, order in COMPONENTS[family]:
            # theta_min is per-component: xi_- (order 4) is cut at a larger angle
            # than xi_+ (order 0) for the same ell_max (Bessel-zero asymmetry).
            tmin = pair_theta_min_rad(fid, cfg, tracers, pair, order)
            keep = np.where(theta_rad >= tmin)[0]
            W = transform_weights(
                ells, delta_ell, theta_rad, order, theta_edges
            )  # (n_theta, n_ell)
            for ti in keep:
                entries.append(
                    {
                        "pair": pair,
                        "comp": cname,
                        "order": order,
                        "theta_i": int(ti),
                        "w": W[ti],
                    }
                )

    n = len(entries)
    if n == 0:
        raise ValueError("all real-space data points removed by theta_min cuts")

    # total (signal+noise) C_l matrix per ell band, for the Gaussian covariance
    ctot = [fc.total_signal_matrix(fid_cls, tracers, k) for k in range(len(ells))]
    ctot = np.array(ctot)  # (n_ell, n_tracer, n_tracer)

    # ---- real-space Gaussian covariance: same Knox variance, projected through W ----
    # g_k coupling per entry-pair uses the four tracers (a1 a2 | b1 b2):
    #   G = C^{a1 b1} C^{a2 b2} + C^{a1 b2} C^{a2 b1}
    # divided by the Knox normalisation (2l+1) f_sky dl, then summed with W rows.
    knox = (2.0 * ells + 1.0) * f_sky * delta_ell  # (n_ell,)
    cov = np.zeros((n, n))
    # Block by tracer pair: the Gaussian coupling G(ell) depends only on the four
    # tracers (a1 a2 | b1 b2), not on the component, so every entry sharing a
    # tracer pair has the same G. Group the entries, then fill each (P,Q) block as
    # a single matmul (Wa * G/knox) @ Wb.T instead of an O(n^2) Python loop.
    by_tracer_pair: dict[tuple[int, int], list[int]] = {}
    for a, e in enumerate(entries):
        by_tracer_pair.setdefault(e["pair"], []).append(a)
    tp_keys = list(by_tracer_pair)
    Wrows = np.array([e["w"] for e in entries])  # (n, n_ell)
    for i, P in enumerate(tp_keys):
        (a1, a2) = P
        A = by_tracer_pair[P]
        for Q in tp_keys[i:]:
            (b1, b2) = Q
            B = by_tracer_pair[Q]
            G = ctot[:, a1, b1] * ctot[:, a2, b2] + ctot[:, a1, b2] * ctot[:, a2, b1]
            block = (Wrows[A] * (G / knox)) @ Wrows[B].T
            cov[np.ix_(A, B)] = block
            if Q != P:
                cov[np.ix_(B, A)] = block.T

    # ---- non-Gaussian (SSC/cNG) contribution, projected through the same W ----
    # The smooth halo-model C_l covariance block M(l, l') for each (pair, pair')
    # is interpolated onto the fine grid and projected: Cov_xi_NG[a,b] =
    # w_a . M . w_b. Unlike the diagonal Gaussian term this couples all (l, l').
    want_ssc = "ssc" in cfg.covariance.model
    want_cng = "cng" in cfg.covariance.model
    cov_model = "gaussian"
    ng_blocks = None
    if want_ssc or want_cng:
        cov_model = cfg.covariance.model
        pair_index = {pair: idx for idx, pair in enumerate(pairs)}
        ng_blocks = fine_ng_blocks(
            fid, cfg, tracers, pairs, ells, f_sky, float(z[-1]), want_ssc, want_cng
        )
        ent_by_pair: dict[int, list[int]] = {}
        for a, e in enumerate(entries):
            ent_by_pair.setdefault(pair_index[e["pair"]], []).append(a)
        for (pa, pb), M in ng_blocks.items():
            A = ent_by_pair.get(pa)
            B = ent_by_pair.get(pb)
            if not A or not B:
                continue
            Wa = np.array([entries[a]["w"] for a in A])  # (|A|, n_ell)
            Wb = np.array([entries[b]["w"] for b in B])  # (|B|, n_ell)
            contrib = Wa @ (M @ Wb.T)  # (|A|, |B|)
            cov[np.ix_(A, B)] += contrib

    cov_cond = float(np.linalg.cond(cov))
    inv_cov = fc.invert_cov(cov, cfg.covariance.scaled_inverse, 1.0e-12)

    # ---- derivative data vectors dxi/dp = W . dC_l/dp ----
    dvecs = {}
    for p in all_params:
        d = np.empty(n)
        for a, e in enumerate(entries):
            d[a] = float(np.sum(e["w"] * derivs[p][e["pair"]]))
        dvecs[p] = d

    fisher = np.zeros((len(all_params), len(all_params)))
    for i in range(len(all_params)):
        for j in range(len(all_params)):
            fisher[i, j] = float(dvecs[all_params[i]] @ inv_cov @ dvecs[all_params[j]])

    sigmas, cov_params = _marginalize(fisher, cfg, params, specs)

    def fom_of(cov_p):
        def fom(pa: str, pb: str):
            if pa not in params or pb not in params:
                return None
            ia, ib = params.index(pa), params.index(pb)
            sub = cov_p[np.ix_([ia, ib], [ia, ib])]
            det = float(np.linalg.det(sub))
            return 1.0 / math.sqrt(det) if det > 0 else None

        return fom

    fom = fom_of(cov_params)

    # ---- harmonic-Gaussian reference on the SAME fine ell grid ----------------
    # Identical fid_cls, derivs, and disconnected-Gaussian covariance; the ONLY
    # difference from the real-space Fisher above is that the scale cut is an
    # ell_max (Limber translation of R_min) instead of a theta_min. So the ratio
    # of the two sigma(S8) is the pure harmonic-vs-real cut-translation cost,
    # with grid, covariance model, n(z) and systematics all held fixed.
    pair_masks = fc.pair_ell_masks(fid, cfg, tracers, pairs, ells)
    if harmonic_reference:
        h_fisher, h_used_ells = _harmonic_fisher(
            fid_cls,
            tracers,
            pairs,
            pair_masks,
            ells,
            delta_ell,
            f_sky,
            derivs,
            all_params,
            ng_blocks,
        )
    else:
        h_fisher, h_used_ells = fisher, []
    h_sigmas, h_cov = _marginalize(h_fisher, cfg, params, specs)
    h_fom = fom_of(h_cov)

    # theta range actually used, per family, for reporting
    theta_used = sorted({float(theta_arcmin[e["theta_i"]]) for e in entries})
    comp_counts: dict[str, int] = {}
    for e in entries:
        comp_counts[e["comp"]] = comp_counts.get(e["comp"], 0) + 1

    src_n_eff = cfg.source.n_eff_total_arcmin2 or src_table.n_eff_total_arcmin2
    lens_n_eff = cfg.lens.n_eff_total_arcmin2 or lens_table.n_eff_total_arcmin2

    return {
        "name": cfg.name,
        "space": "real",
        "area_deg2": cfg.area_deg2,
        "f_sky": f_sky,
        "probes": {
            "clustering": cfg.probes.clustering,
            "ggl": cfg.probes.ggl,
            "cosmic_shear": cfg.probes.cosmic_shear,
        },
        "external_prior": cfg.priors.external,
        "covariance_model": cov_model,
        "sigmas": {p: sigmas[p] for p in params},
        "fom_s8_omega_m": fom("S8", "Omega_m"),
        "fom_w0_wa": fom("w0", "wa"),
        # Harmonic-Gaussian reference on the same fine ell grid (cut in ell, not
        # theta) and the cut-translation cost: real/harmonic ratio per parameter.
        "harmonic_reference": {
            "covariance_model": cov_model,
            "sigmas": h_sigmas,
            "fom_s8_omega_m": h_fom("S8", "Omega_m"),
            "fom_w0_wa": h_fom("w0", "wa"),
            "min_ell_used": min(h_used_ells) if h_used_ells else None,
            "max_ell_used": max(h_used_ells) if h_used_ells else None,
        },
        "real_over_harmonic": {
            p: (sigmas[p] / h_sigmas[p] if h_sigmas[p] > 0 else None) for p in params
        },
        "n_data_points": n,
        "cov_cond": cov_cond,
        "components": comp_counts,
        "min_theta_arcmin": min(theta_used) if theta_used else None,
        "max_theta_arcmin": max(theta_used) if theta_used else None,
        "n_nuisance_params": len(specs),
        "nuisance_params": [s.name for s in specs],
        "source": {
            "nz_file": cfg.source.nz_file,
            "label": src_table.label,
            "n_bins": len(src_table.bins),
            "n_eff_arcmin2": src_n_eff,
            "sigma_e": cfg.source.sigma_e_total or src_table.sigma_e_total,
            "mean_z": [b.mean_z for b in src_table.bins],
        },
        "lens": {
            "nz_file": cfg.lens.nz_file,
            "label": lens_table.label,
            "n_bins": len(lens_table.bins),
            "n_eff_arcmin2": lens_n_eff,
            "mean_z": [b.mean_z for b in lens_table.bins],
        },
    }


def render_summary(result: dict) -> str:
    s = result["sigmas"]
    lines = [
        f"# Real-space forecast: {result['name']}",
        "",
        f"- Area: {result['area_deg2']:,.0f} deg^2 (f_sky={result['f_sky']:.4f})",
        f"- Space: configuration (real); covariance: {result['covariance_model']}",
        f"- Data-vector points: {result['n_data_points']} "
        f"(theta {result['min_theta_arcmin']:.3g}-{result['max_theta_arcmin']:.3g} arcmin)",
        f"- Components: {result['components']}",
        f"- Nuisance parameters marginalized: {result['n_nuisance_params']}",
        "",
        "## Marginalized constraints",
        "",
    ]
    hr = result["harmonic_reference"]
    ror = result["real_over_harmonic"]
    for p, v in s.items():
        hv = hr["sigmas"].get(p)
        ratio = ror.get(p)
        extra = f"   (harmonic {hv:.4g}; real/harm {ratio:.3f})" if hv and ratio else ""
        lines.append(f"- sigma({p}) = {v:.4g}{extra}")
    if result["fom_s8_omega_m"]:
        lines.append(
            f"- S8-Omega_m FoM = {result['fom_s8_omega_m']:.4g} "
            f"(harmonic {hr['fom_s8_omega_m']:.4g})"
        )
    if result["fom_w0_wa"]:
        lines.append(
            f"- w0-wa FoM = {result['fom_w0_wa']:.4g} (harmonic {hr['fom_w0_wa']:.4g})"
        )
    lines.append("")
    lines.append(
        "Harmonic reference is the SAME forecast on the same fine ell grid with the"
    )
    lines.append(
        f"same covariance ({result['covariance_model']}), cut in ell_max instead of"
    )
    lines.append(
        "theta_min — so real/harm is the pure harmonic-vs-real cut-translation cost"
    )
    lines.append(
        "(constitution #5). SSC/cNG blocks (when on) are computed coarse, interpolated"
    )
    lines.append("to the fine grid, and projected through the same Hankel weights W.")
    lines.append("")
    return "\n".join(lines)


def write_outputs(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "forecast_realspace.json").write_text(json.dumps(result, indent=2))
    (out_dir / "summary_realspace.md").write_text(render_summary(result))


if __name__ == "__main__":
    import sys

    cfg = load_config(sys.argv[1])
    res = run_realspace_forecast(cfg)
    print(render_summary(res))
