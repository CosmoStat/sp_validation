"""Sampler interface: the CLOE JAX likelihood as a ``cloerun`` external probe.

``cloerun`` owns the priors, the nested sampler (nautilus), and the chain files;
this module implements its external-probe contract (``cloerun._core.probes``)
over :class:`~.likelihood.Likelihood`::

    probe:
      kind: sp_validation.cloe.probe
      engine: cosmopower_mead2020_feedback
      statistic: xi             # cl | xi | cosebis
      xi_operator: angular      # full sky, averaged over each angular bin (default);
                                # points: full sky at one angle; hankel: flat sky
      psf: true                 # enable PsfLeakage on xi_pm
      psf_use_eta: true         # 3-param (alpha, beta, eta); false for 2-param (alpha, beta)
      psf_include_tau: false    # defaults to false if correlated_priors targets psf_*, else true
      correlated_priors:        # each latent (*_u) must have a unit-Gaussian prior N(0, 1)
        - parameters: [psf_alpha_0, psf_beta_0, psf_eta_0]
          mean: [...]
          cov: [[...], [...], [...]]
      ia_z_pivot: 0.62
      ia_model: NLA             # NLA | TATT
      magnification: true
      nonlinear_bias: false
      nlbias_coevolution: false
      scaled_bias: true         # flat priors on b1 are flat in b1 sigma8
      exact: [GG]               # spectra projected without Limber
      exact_ell_max: 200        # ... up to this multipole
      rsd: true                 # redshift-space distortions in the exact GG
      n_massive_nu: 3           # degenerate massive neutrinos sharing m_nu
      nz_modes: modes.npz       # n(z) modes and their prior (systematics.NzModes)
      point_mass: geometric     # marginalize a point mass per lens bin in gamma_t
                                # (statistic xi; harmonic spectra ignore it)
      white_spectra: [GG, GL, LL]  # marginalize a constant per bin in these
                                # (statistic cl; real space ignores it); GG always
                                # with nonlinear_bias, whose constant is subtracted
      w_constant: true          # marginalize a constant per lens bin in w(theta)
                                # (statistic xi; harmonic spectra ignore it)
      nbody_power: true         # dark matter power of N-body emulators, their
                                # difference the parameter nbody_spread ~ N(0, 1)
      galaxies_trace: cb        # cold matter and baryons; matter (default) is total
      shear_ratio: true         # optional small-scale gamma_t shear-ratio likelihood
                                # (bool or dict; see sp_validation.cloe.shear_ratio)
      reference: {Omega_c: ..., Omega_b: ..., h: ..., n_s: ..., A_s: ..., m_nu: ...}
      threads: 1
      chunk: 1
    data:
      sacc: data.sacc
      expect_blind: none
    scale_cuts: {families: [GG, GL, LL], shear: [300, 1600], ...}
    prune_parameters: true
    sampled_parameters:
      m: {dist: norm, loc: -0.017, scale: 0.005}  # shear bias, all bins; m_<i> for one
      ...

Importing this module sets ``multiprocessing``'s start method to ``spawn`` so
nautilus worker pools never fork after JAX starts its thread pool.
"""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if multiprocessing.current_process()._identity:
    # Cap BLAS/OpenMP pools before numpy loads libopenblas inside a pool worker,
    # overriding any parent-exported thread count (e.g. OMP_NUM_THREADS=64).
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PJRT_NPROC",
    ):
        os.environ[_var] = "1"

import numpy as np

from .. import sacc_io
from .priors import GaussianTransform
from .systematics import NzModes

if TYPE_CHECKING:
    from .data import DataVector
    from .likelihood import Likelihood

multiprocessing.set_start_method("spawn", force=True)


def _configure_worker_threads(threads: int) -> None:
    """Set single-worker thread caps and pin a pool worker to its own core(s)
    before importing JAX/XLA so XLA/LLVM and OpenBLAS do not spawn per-node
    thread pools inside every worker."""
    os.environ["XLA_FLAGS"] = (
        f"--xla_cpu_multi_thread_eigen={str(threads > 1).lower()} "
        f"intra_op_parallelism_threads={threads}"
    )
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PJRT_NPROC",
    ):
        os.environ[var] = str(threads)
    worker = multiprocessing.current_process()._identity  # (k,) in the k-th worker
    if worker and hasattr(os, "sched_setaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        if threads >= 1 and len(cores) > threads:
            first = ((worker[-1] - 1) * threads) % len(cores)
            chosen = [cores[(first + j) % len(cores)] for j in range(threads)]
            os.sched_setaffinity(0, chosen)


def parse_data(data, config_dir):
    """Resolve the SACC path against ``config_dir`` and carry its expected blind stamp."""
    return SimpleNamespace(
        sacc=str(Path(config_dir, data["sacc"])),
        expect_blind=data["expect_blind"],
        config_dir=str(config_dir),
    )


def _load_raw_transforms(probe) -> tuple[GaussianTransform, ...]:
    return tuple(
        item
        if isinstance(item, GaussianTransform)
        else GaussianTransform.from_dict(item)
        for item in probe.get("correlated_priors", ())
    )


def _has_psf_prior(raw_transforms: tuple[GaussianTransform, ...]) -> bool:
    return any(p.startswith("psf_") for t in raw_transforms for p in t.parameters)


def _select_transforms(
    raw_transforms: tuple[GaussianTransform, ...],
    vector: DataVector | tuple[DataVector, ...],
) -> tuple[tuple[GaussianTransform, ...], set[str]]:
    from .likelihood import reads

    vectors = vector if isinstance(vector, tuple) else (vector,)
    kept, dropped_latents = [], set()
    for t in raw_transforms:
        keep_idx = [
            i for i, p in enumerate(t.parameters) if any(reads(v, p) for v in vectors)
        ]
        drop_idx = [i for i in range(len(t.parameters)) if i not in keep_idx]
        dropped_latents.update(t.latent[i] for i in drop_idx)
        if not keep_idx:
            continue
        kept.append(
            t if len(keep_idx) == len(t.parameters) else t.marginalize(keep_idx)
        )
    return tuple(kept), dropped_latents


#: Every key of a probe section; an unknown one is refused.
PROBE_KEYS = frozenset(
    """kind engine statistic threads chunk reference enforce_box
    psf psf_use_eta psf_include_tau correlated_priors nz_modes
    xi_operator xi_lmax cosebis_n_fine cosebis_lmax
    ia_model ia_z_pivot magnification nonlinear_bias nlbias_coevolution
    exact exact_ell_max rsd n_massive_nu galaxies_trace nbody_power
    point_mass point_mass_sigma white_spectra w_constant scaled_bias
    clustering_slope clustering_slope_power keep_stretch
    shear_ratio""".split()
)


def build_model(
    probe,
    scale_cuts,
    s,
    sampled,
    fixed,
    *,
    config_dir: str | None = None,
    expect_blind: str = "none",
) -> Likelihood:
    """Build a :class:`~.likelihood.Likelihood` for SACC ``s`` under ``scale_cuts``."""
    from .data import DataVector, cut
    from .likelihood import Likelihood, reads

    unknown = sorted(set(probe) - PROBE_KEYS)
    if unknown:
        raise ValueError(f"unknown keys of the probe section: {unknown}")
    reference = probe.get("reference")
    raw_transforms = _load_raw_transforms(probe)
    nz_modes = None
    if probe.get("nz_modes"):
        nz_modes, prior = NzModes.load(probe["nz_modes"])
        raw_transforms += () if prior is None else (prior,)
    if probe.get("shear_ratio"):
        from .shear_ratio import (
            JointLikelihood,
            ShearRatioLikelihood,
            _map_dv_rows_to_sacc,
            build_probe_shear_ratio,
            reads_any,
        )

        sr_data, include_cross_cov, standalone, point_mass_sr = build_probe_shear_ratio(
            probe,
            s,
            fixed,
            nz_modes=nz_modes,
            config_dir=config_dir,
            expect_blind=expect_blind,
            default_grid=scale_cuts.get("grid", "reporting"),
        )
        if standalone:
            transforms, dropped_latents = _select_transforms(
                raw_transforms, sr_data.vector
            )
            kw = {}
            if reference is not None:
                kw["correction_reference"] = reference
            if "enforce_box" in probe:
                kw["enforce_box"] = probe["enforce_box"]
            if point_mass_sr:
                kw["point_mass_sr"] = True
                kw["point_mass_sigma"] = probe.get("point_mass_sigma")
            return ShearRatioLikelihood(
                sr_data,
                [
                    n
                    for n in sampled
                    if n not in dropped_latents and reads(sr_data.vector, n)
                ],
                fixed={
                    n: v
                    for n, v in fixed.items()
                    if n not in dropped_latents and reads(sr_data.vector, n)
                },
                transforms=transforms,
                **kw,
            )

    sc = dict(scale_cuts)
    if "statistic" in probe and "statistic" not in sc:
        sc["statistic"] = probe["statistic"]
    psf_include_tau = probe.get(
        "psf_include_tau",
        sc.get("psf_include_tau", not _has_psf_prior(raw_transforms)),
    )
    if probe.get("psf"):
        if "include_psf" not in sc:
            sc["include_psf"] = True
        if "psf_use_eta" in probe and "psf_use_eta" not in sc:
            sc["psf_use_eta"] = probe["psf_use_eta"]
        if "psf_include_tau" not in sc:
            sc["psf_include_tau"] = psf_include_tau
    if reference is not None and (
        sc.get("statistic", "cl") == "cl"
        or (sc.get("statistic") == "xi" and "lens_r_min" in sc)
    ):
        sc.setdefault("reference", reference)
    kept = cut(s, **sc)
    vector_statistic = sc.get("statistic", "cl")
    white = tuple(probe.get("white_spectra", ()))
    if probe.get("nonlinear_bias") and "GG" not in white:
        white += ("GG",)  # one-loop clustering is known up to a constant per bin
    vector = DataVector.from_sacc(
        kept,
        engine=probe["engine"],
        ia_z_pivot=probe.get("ia_z_pivot", 0.62),
        ia_model=probe.get("ia_model", "NLA"),
        magnification=probe.get("magnification", False),
        nonlinear_bias=probe.get("nonlinear_bias", False),
        nlbias_coevolution=probe.get("nlbias_coevolution", False),
        statistic=probe.get("statistic"),
        grid=sc.get("grid", "reporting"),
        xi_operator=probe.get("xi_operator", "angular"),
        xi_lmax=probe.get("xi_lmax", 25000),
        cosebis_n_fine=probe.get("cosebis_n_fine", 1000),
        cosebis_lmax=probe.get("cosebis_lmax", 25000),
        psf=probe.get("psf", False),
        psf_use_eta=probe.get("psf_use_eta", True),
        psf_include_tau=psf_include_tau,
        point_mass=vector_statistic == "xi" and probe.get("point_mass", False),
        point_mass_sigma=probe.get("point_mass_sigma"),
        point_mass_reference=reference,
        exact=tuple(probe.get("exact", ())),
        exact_ell_max=probe.get("exact_ell_max", 200),
        rsd=probe.get("rsd", False),
        n_massive_nu=probe.get("n_massive_nu", 1),
        nz_modes=nz_modes,
        white_spectra=white if vector_statistic == "cl" else (),
        w_constant=vector_statistic == "xi" and probe.get("w_constant", False),
        clustering_slope=vector_statistic == "cl"
        and bool(probe.get("clustering_slope", False)),
        clustering_slope_power=float(probe.get("clustering_slope_power", 1.5)),
        galaxies_trace=probe.get("galaxies_trace", "matter"),
        nbody_power=probe.get("nbody_power", False),
    )
    if probe.get("shear_ratio"):
        vectors = (vector, sr_data.vector)
        transforms, dropped_latents = _select_transforms(raw_transforms, vectors)
        kw = {}
        if reference is not None:
            kw["correction_reference"] = reference
        if "enforce_box" in probe:
            kw["enforce_box"] = probe["enforce_box"]
        if "scaled_bias" in probe:
            kw["scaled_bias"] = probe["scaled_bias"]
        if point_mass_sr:
            kw["point_mass_sr"] = True
            kw["point_mass_sigma"] = probe.get("point_mass_sigma")
        if include_cross_cov:
            kw["include_cross_cov"] = True
            kw["base_sacc"] = s
            kw["base_sacc_rows"] = _map_dv_rows_to_sacc(s, kept, vector)
            kw["point_mass_sigma"] = probe.get("point_mass_sigma")
        return JointLikelihood(
            vector,
            sr_data,
            [n for n in sampled if n not in dropped_latents and reads_any(vectors, n)],
            fixed={
                n: v
                for n, v in fixed.items()
                if n not in dropped_latents and reads_any(vectors, n)
            },
            transforms=transforms,
            **kw,
        )

    transforms, dropped_latents = _select_transforms(raw_transforms, vector)
    kw = {}
    if reference is not None:
        kw["correction_reference"] = reference
    if "enforce_box" in probe:
        kw["enforce_box"] = probe["enforce_box"]
    if "scaled_bias" in probe:
        kw["scaled_bias"] = probe["scaled_bias"]
    return Likelihood(
        vector,
        [n for n in sampled if n not in dropped_latents and reads(vector, n)],
        fixed={
            n: v
            for n, v in fixed.items()
            if n not in dropped_latents and reads(vector, n)
        },
        transforms=transforms,
        **kw,
    )


def build_likelihood(cfg):
    threads = int(cfg.probe["threads"])
    _configure_worker_threads(threads)
    import jax

    worker = multiprocessing.current_process()._identity  # (k,) in the k-th worker
    s = sacc_io.load(cfg.data.sacc, blind=cfg.data.expect_blind)
    model = build_model(
        cfg.probe,
        cfg.scale_cuts,
        s,
        list(cfg.sampled_parameters),
        cfg.fixed_parameters,
        config_dir=getattr(cfg.data, "config_dir", None),
        expect_blind=cfg.data.expect_blind,
    )
    unread = sorted(set(cfg.sampled_parameters) - set(model.names))
    if unread and not cfg.prune_parameters:
        raise ValueError(
            f"sampled parameters {unread} are not read: set prune_parameters: true"
        )
    if unread and not worker:
        print(f"parameters this data vector does not depend on, not sampled: {unread}")
    model.scalar = jax.jit(model.loglike)
    model.scalar_derived = jax.jit(model.derived)
    model.batch = model._batched(model.loglike, cfg.probe["chunk"])
    model.batch_derived = model._batched(model.derived, cfg.probe["chunk"])
    return model


def obs_labels(cfg):
    return []


def vector_parameter_names(likelihood):
    return set()


def parameter_names(likelihood):
    """Sampled and fixed parameters read by the model."""
    return likelihood.names + list(likelihood.fixed)


def _theta(likelihood, parameters):
    import jax.numpy as jnp

    return jnp.stack(
        [jnp.asarray(parameters[n], float) for n in likelihood.names], axis=-1
    )


def loglike(likelihood, parameters):
    return float(likelihood.scalar(_theta(likelihood, parameters)))


def loglike_batch(likelihood, parameters):
    return np.asarray(likelihood.batch(_theta(likelihood, parameters)))


def derived_outputs(likelihood, parameters, names):
    values = np.asarray(likelihood.scalar_derived(_theta(likelihood, parameters)))
    return [float(values[likelihood.derived_names.index(n)]) for n in names]


def derived_outputs_batch(likelihood, parameters, names):
    values = np.asarray(likelihood.batch_derived(_theta(likelihood, parameters)))
    return [values[:, likelihood.derived_names.index(n)] for n in names]


def tracked_packages(cfg):
    return ["sp_validation", "cloelib", "jax", "jaxlib", "camb", "interpax"]
