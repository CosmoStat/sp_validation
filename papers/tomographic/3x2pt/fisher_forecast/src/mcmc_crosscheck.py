"""Fisher-vs-MCMC cross-check for a reproduction config.

The Fisher forecast assumes the posterior is Gaussian: it linearizes the model
data vector d(theta) about the fiducial point and reads sigma off the inverse
Fisher. This script *measures* how good that assumption is by sampling the full
likelihood with emcee and comparing the marginalized sigma to the Fisher sigma.

What is held identical between the two so the comparison is apples-to-apples:
  - the same fiducial covariance C (Gaussian, or Gaussian+SSC+cNG per the config),
    held fixed (a forecast evaluates the covariance once, at the fiducial);
  - the same flat priors (DES-Y6 Table III etc.) -- as Fisher diagonal terms
    sigma=(max-min)/sqrt(12) on one side, as hard top-hat bounds in the MCMC on
    the other (for a *prior-dominated* direction the two give the same width by
    construction, so any disagreement is genuinely in the data-constrained
    directions S8 and Omega_m);
  - the same cosmological parameter set (cfg.fisher.parameters), with the
    nuisance parameters HELD AT FIDUCIAL on both sides.

The only thing that differs is Gaussian-linear (Fisher) vs full-nonlinear (MCMC)
treatment of the parameter -> data-vector map. So sigma_MCMC / sigma_Fisher is
the non-Gaussian (Fisher-linearization) correction, in the cosmology subspace.

Nuisances are fixed (not marginalized) to keep the sampler in ~6 dimensions:
most nuisances (multiplicative shear bias, linear galaxy bias) enter the data
vector *linearly*, so they add no non-Gaussianity -- they would only inflate
both sigmas by the same marginalization factor while making the MCMC
intractable. The measured ratio is therefore the cosmology-subspace correction,
which is where the nonlinear P(k)/growth dependence (hence the curvature the
Fisher misses) lives.

Requires the science stack (numpy/scipy/pyccl) + emcee. Run on a compute node.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import forecast as F
import numpy as np
from nz import load_nz

from config import load_config


def setup(cfg):
    """Build the fixed forecast machinery: tracers, pairs, ell bands, the flat
    fiducial data vector, the (inverse) covariance, and a closure that returns
    the flattened model data vector for a dict of cosmological overrides."""
    f_sky = cfg.area_deg2 / F.FULL_SKY_DEG2
    z = np.linspace(0.001, 2.5, cfg.fisher.z_samples)
    src_table = load_nz(cfg.source.nz_file)
    lens_table = load_nz(cfg.lens.nz_file)
    lens_nz0 = F.interp_bins(lens_table, z)
    src_nz0 = F.interp_bins(src_table, z)

    sc = cfg.scale_cuts
    ell_edges = np.geomspace(sc.ell_min, sc.ell_max, cfg.fisher.n_ell_bins + 1)
    ells = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    delta_ell = np.diff(ell_edges)

    ia_fid = (
        cfg.systematics.intrinsic_alignment.amplitude
        if cfg.systematics.intrinsic_alignment.enabled
        else 0.0
    )
    fid = F.build_cosmology(cfg)
    tracers = F.make_tracers(
        fid, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
    )
    pairs = F.data_pairs(tracers, cfg)
    if not pairs:
        raise ValueError("no tracer pairs selected by the probe configuration")
    pair_masks = F.pair_ell_masks(fid, cfg, tracers, pairs, ells)
    fid_cls = F.compute_cls(fid, tracers, ells)

    entries = [
        (pi, k)
        for pi, pair in enumerate(pairs)
        for k in range(len(ells))
        if pair_masks[pair][k]
    ]

    # Covariance: assemble exactly as forecast.build_fisher_nongaussian /
    # build_fisher_gaussian do, but keep the matrix (don't fold into a Fisher).
    want_ssc = "ssc" in cfg.covariance.model
    want_cng = "cng" in cfg.covariance.model
    ctot = [F.total_signal_matrix(fid_cls, tracers, k) for k in range(len(ells))]
    n = len(entries)
    cov = np.zeros((n, n))
    blocks = None
    if want_ssc or want_cng:
        blocks = F.nongaussian_blocks(
            fid, cfg, tracers, pairs, ells, f_sky, float(z[-1]), want_ssc, want_cng
        )
    for a, (pa, ka) in enumerate(entries):
        ia, ja = pairs[pa]
        for b, (pb, kb) in enumerate(entries):
            val = blocks[(pa, pb)][ka, kb] if blocks is not None else 0.0
            if ka == kb:
                ib, jb = pairs[pb]
                pref = (2.0 * ells[ka] + 1.0) * f_sky * delta_ell[ka]
                cmat = ctot[ka]
                val += (
                    cmat[ia, ib] * cmat[ja, jb] + cmat[ia, jb] * cmat[ja, ib]
                ) / pref
            cov[a, b] = val
    cinv = F.invert_cov(cov, cfg.covariance.scaled_inverse, 1.0e-12)

    def flatten(cls):
        return np.array([cls[pairs[pa]][ka] for (pa, ka) in entries])

    fid_flat = flatten(fid_cls)

    def model_flat(overrides):
        cz = F.build_cosmology(cfg, **overrides)
        tr = F.make_tracers(
            cz, cfg, src_table, lens_table, z, lens_nz0, src_nz0, ia_amp=ia_fid
        )
        cls = F.compute_cls(cz, tr, ells)
        return flatten(cls)

    return {
        "cfg": cfg,
        "ells": ells,
        "entries": entries,
        "cinv": cinv,
        "cov": cov,
        "fid_flat": fid_flat,
        "model_flat": model_flat,
        "n_data": n,
    }


def cosmo_fisher(ctx):
    """Nuisance-fixed cosmology Fisher built from the SAME covariance the MCMC
    uses (central-difference cosmo derivatives + the flat-prior Fisher terms)."""
    cfg = ctx["cfg"]
    params = list(cfg.fisher.parameters)
    model_flat = ctx["model_flat"]
    cinv = ctx["cinv"]
    fp = F.fiducial_params(cfg)
    rows = []
    for p in params:
        step = F.COSMO_STEPS[p]
        plus = dict(fp)
        minus = dict(fp)
        plus[p] += step
        minus[p] -= step
        rows.append((model_flat(plus) - model_flat(minus)) / (2.0 * step))
    J = np.array(rows)  # (nparam, n_data)
    fisher = J @ cinv @ J.T
    fisher += F.prior_fisher(cfg, params)
    fcov = np.linalg.pinv(fisher, rcond=1.0e-12)
    sigma = {p: math.sqrt(max(fcov[i, i], 0.0)) for i, p in enumerate(params)}
    return params, sigma, fcov


# Module-level worker state + log-prob. emcee's multiprocessing.Pool pickles the
# log-prob *by reference* to dispatch tasks, so it must be a module-level
# function (a closure can't be pickled). The heavy state (covariance, model
# closure) is stashed in a module global that the forked workers inherit from
# the parent's address space -- so setup() runs once, not once per worker.
_WORKER: dict = {}


def _install_worker(ctx, params, bounds):
    _WORKER["cinv"] = ctx["cinv"]
    _WORKER["fid_flat"] = ctx["fid_flat"]
    _WORKER["model_flat"] = ctx["model_flat"]
    _WORKER["params"] = list(params)
    _WORKER["lo"] = np.array([bounds[p][0] for p in params])
    _WORKER["hi"] = np.array([bounds[p][1] for p in params])


def _logprob(x):
    w = _WORKER
    if np.any(x < w["lo"]) or np.any(x > w["hi"]):
        return -np.inf
    try:
        r = w["model_flat"](dict(zip(w["params"], x))) - w["fid_flat"]
    except Exception:
        return -np.inf
    return -0.5 * float(r @ w["cinv"] @ r)


def run(cfg_path, out_dir, steps, walkers, burn, thin, nproc, seed):
    import emcee

    cfg = load_config(cfg_path)
    ctx = setup(cfg)
    params, fisher_sigma, _ = cosmo_fisher(ctx)
    ndim = len(params)
    fp = F.fiducial_params(cfg)
    center = np.array([fp[p] for p in params])

    # Bounds: flat priors from the config where present, else a wide box around
    # the data-constrained fiducial (S8 has no flat prior -- it is the sampled
    # lensing amplitude on the KiDS side, data-constrained on the DES side).
    bounds = {}
    for p in params:
        rng = cfg.priors.flat_priors.get(p)
        if rng is not None:
            bounds[p] = (float(rng[0]), float(rng[1]))
        else:
            w = max(8.0 * fisher_sigma[p], 0.05)
            bounds[p] = (center[params.index(p)] - w, center[params.index(p)] + w)

    # Install worker state in the parent BEFORE forking the Pool, so workers
    # inherit it (no re-setup) and the module-level _logprob can read it.
    _install_worker(ctx, params, bounds)

    rng = np.random.default_rng(seed)
    # Initialize a tight Gaussian ball at the fiducial, scaled by the Fisher
    # sigma, clipped into the bounds.
    scale = np.array([fisher_sigma[p] for p in params])
    p0 = center[None, :] + 0.3 * scale[None, :] * rng.standard_normal((walkers, ndim))
    lo = np.array([bounds[p][0] for p in params])
    hi = np.array([bounds[p][1] for p in params])
    p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)

    t0 = time.time()
    if nproc > 1:
        from multiprocessing import Pool

        pool = Pool(nproc)
    else:
        pool = None
    try:
        sampler = emcee.EnsembleSampler(walkers, ndim, _logprob, pool=pool)
        sampler.run_mcmc(p0, steps, progress=False)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    elapsed = time.time() - t0

    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    logp = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    try:
        tau = sampler.get_autocorr_time(tol=0).tolist()
    except Exception:
        tau = None
    acc = float(np.mean(sampler.acceptance_fraction))

    mcmc_mean = {p: float(np.mean(chain[:, i])) for i, p in enumerate(params)}
    mcmc_sigma = {p: float(np.std(chain[:, i], ddof=1)) for i, p in enumerate(params)}
    # 16/50/84 percentiles -> asymmetric error bars (the thing Fisher cannot show)
    pct = {}
    for i, p in enumerate(params):
        q16, q50, q84 = np.percentile(chain[:, i], [16, 50, 84])
        pct[p] = {
            "q16": float(q16),
            "q50": float(q50),
            "q84": float(q84),
            "minus": float(q50 - q16),
            "plus": float(q84 - q50),
        }
    ratio = {
        p: mcmc_sigma[p] / fisher_sigma[p] if fisher_sigma[p] > 0 else None
        for p in params
    }

    result = {
        "config": cfg.name,
        "covariance_model": cfg.covariance.model,
        "params": params,
        "nuisance_treatment": "fixed at fiducial (both Fisher and MCMC)",
        "n_data_points": ctx["n_data"],
        "fisher_sigma": fisher_sigma,
        "mcmc_sigma": mcmc_sigma,
        "ratio_mcmc_over_fisher": ratio,
        "mcmc_mean": mcmc_mean,
        "fiducial": {p: float(fp[p]) for p in params},
        "percentiles": pct,
        "bounds": {p: list(bounds[p]) for p in params},
        "sampler": {
            "walkers": walkers,
            "steps": steps,
            "burn": burn,
            "thin": thin,
            "acceptance_fraction": acc,
            "autocorr_time": tau,
            "n_samples": int(chain.shape[0]),
            "elapsed_sec": elapsed,
        },
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mcmc_crosscheck.json").write_text(json.dumps(result, indent=2))
    np.save(out_dir / "chain.npy", chain)
    np.save(out_dir / "logprob.npy", logp)

    # human-readable summary
    lines = [
        f"# Fisher-vs-MCMC cross-check: {cfg.name}",
        "",
        f"covariance: {cfg.covariance.model}; nuisances fixed at fiducial; "
        f"{ctx['n_data']} data points",
        f"sampler: {walkers} walkers x {steps} steps "
        f"(burn {burn}, thin {thin}); acc={acc:.2f}; "
        f"{result['sampler']['n_samples']} samples; {elapsed / 60:.1f} min",
        "",
        "param      fisher_sigma   mcmc_sigma   MCMC/Fisher",
        "------------------------------------------------------",
    ]
    for p in params:
        lines.append(
            f"{p:<10} {fisher_sigma[p]:>12.5g} {mcmc_sigma[p]:>12.5g} {ratio[p]:>12.3f}"
        )
    if tau is not None:
        lines.append("")
        lines.append(
            "autocorr time: " + ", ".join(f"{p}={t:.0f}" for p, t in zip(params, tau))
        )
    (out_dir / "mcmc_crosscheck.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--walkers", type=int, default=24)
    ap.add_argument("--burn", type=int, default=400)
    ap.add_argument("--thin", type=int, default=5)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(
        args.config,
        args.out,
        args.steps,
        args.walkers,
        args.burn,
        args.thin,
        args.nproc,
        args.seed,
    )
