"""Strictly blinded UNIONS v2.0.1 small-scale shear-ratio chains and diagnostics.

STRICT BLINDING INVARIANTS:
- Reads ONLY sealed ``vector.sacc`` stamped ``blind="unions"``.
- NEVER reads ``~/.sp_validation/blinds`` or computes unblinded gamma_t / xi / w / cosmology.
- Reports ONLY:
  (1) Goodness of fit (chi^2_SR / dof and PTE at blinded MAP / best fit),
  (2) Nuisance parameter posteriors (A_IA_0..3, A_IA, eta_IA, b_TA, A2_IA, Delta z_0..3,
      HMCode_logT_AGN, bias_0..4), and
  (3) Strictly relative cosmology shifts (Delta S8 / sigma_base, Delta Omega_m / sigma_base)
      and error-bar ratios (sigma_SR / sigma_base).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from common import (
    build_cloerun_config,
    compare_chains_relative,
    run_chain_if_needed,
    summarize_chain,
)
from scipy.stats import chi2 as chi2_dist

from sp_validation import sacc_io
from sp_validation.cloe import shear_ratio as sr
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIONS_RECIPE = REPO_ROOT / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
UNIONS_REAL_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/real/vector.sacc"
)
UNIONS_HARM_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/harmonic/vector.sacc"
)
DEFAULT_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/unions_blinded")


def _unions_sr_cfg(
    survey: Survey,
    *,
    sacc_override: str | None = None,
    r_min: float = 2.0,
    r_max: float = 6.0,
    ratios: list[list[int]] | None = None,
    include_cross_cov: bool = False,
    standalone: bool = False,
) -> dict:
    fid = dict(survey.truth)
    fid.setdefault("b_TA", 1.0)
    cfg = {
        "r_min": float(r_min),
        "r_max": float(r_max),
        "lens_bins": [0, 1, 2, 3, 4],
        "ref_source_bin": 3,
        "method": "gls",
        "cov_method": "mc",
        "n_mc": 100_000,
        "mc_seed": 0,
        "fiducial": fid,
        "include_cross_cov": bool(include_cross_cov),
        "standalone": bool(standalone),
    }
    if ratios is not None:
        cfg["ratios"] = [list(r) for r in ratios]
    if sacc_override is not None:
        cfg["sacc"] = str(sacc_override)
    return cfg


def define_runs(cores: int, n_live: int, n_eff: int) -> dict[str, dict]:
    return {
        # 1. Standalone small-scale SR on blinded UNIONS v2.0.1 (per-bin IA + free b_TA)
        "sr_only_pb_freebta": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["GL"],
            with_sr=True,
            standalone=True,
            r_min=2.0,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        # 2. Cosmic shear (LL) alone vs +SR (per-bin IA + free b_TA)
        "shear_pb_freebta": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["LL"],
            with_sr=False,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "shear_pb_freebta_sr": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["LL"],
            with_sr=True,
            r_min=2.0,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        # 3. Real-space 3x2pt: per-bin IA + free b_TA (our leading candidate baseline!)
        "real_pb_freebta": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=False,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "real_pb_freebta_sr": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=True,
            r_min=2.0,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "real_pb_freebta_sr_xcov": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=True,
            r_min=2.0,
            include_cross_cov=True,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "real_pb_freebta_sr_geom": dict(
            model="data_alignment_per_bin_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=True,
            r_min=2.0,
            ratios=[[0, 1, 3], [0, 2, 3], [1, 2, 3], [2, 2, 3]],
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        # 4. Real-space 3x2pt: single-amp TATT + free b_TA
        "real_uni_freebta": dict(
            model="data_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=False,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "real_uni_freebta_sr": dict(
            model="data_free_bta",
            space="real",
            families=["GG", "GL", "LL"],
            with_sr=True,
            r_min=2.0,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        # 5. Harmonic-space 3x2pt + real-space small-scale SR (per-bin IA + free b_TA)
        "harm_pb_freebta": dict(
            model="data_alignment_per_bin_free_bta",
            space="harmonic",
            families=["GG", "GL", "LL"],
            with_sr=False,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
        "harm_pb_freebta_sr": dict(
            model="data_alignment_per_bin_free_bta",
            space="harmonic",
            families=["GG", "GL", "LL"],
            with_sr=True,
            r_min=2.0,
            cores=cores,
            n_live=n_live,
            n_eff=n_eff,
        ),
    }


def evaluate_sr_gof_at_chain_map(
    chain_npz: Path, model_name: str, r_min: float = 2.0, *, standalone: bool = False
) -> dict:
    """Compute exact SR chi^2 / dof, PTE, and geometric-vs-overlapping split consistency
    at the blinded chain's MAP point (strictly blind-safe)."""
    sv = Survey.load(str(UNIONS_RECIPE), model_name)
    s_real = sacc_io.load(str(UNIONS_REAL_SACC), blind="unions")
    nz_modes, prior_nz = NzModes.load(sv["probe"]["nz_modes"])
    fid = dict(sv.truth)
    fid.setdefault("b_TA", 1.0)
    sr_data = sr.build_shear_ratio_data(
        s_real,
        engine=sv["probe"]["engine"],
        reference=sv.reference,
        fiducial=fid,
        fixed=sv.fixed,
        r_min=r_min,
        r_max=6.0,
        lens_bins=[0, 1, 2, 3, 4],
        ref_source_bin=3,
        xi_operator="angular",
        xi_lmax=25000,
        ia_model=sv["probe"].get("ia_model", "TATT"),
        ia_z_pivot=sv["probe"].get("ia_z_pivot", 0.62),
        magnification=sv["probe"].get("magnification", True),
        n_massive_nu=sv["probe"].get("n_massive_nu", 1),
        nz_modes=nz_modes,
        galaxies_trace=sv["probe"].get("galaxies_trace", "matter"),
        nbody_power=sv["probe"].get("nbody_power", False),
        cov_method="mc",
        n_mc=100_000,
        mc_seed=0,
    )
    d = np.load(chain_npz, allow_pickle=False)
    cols = [str(c) for c in d["columns"]]
    samples = np.asarray(d["samples"], float)
    like_col = next(c for c in cols if c.startswith("loglike"))
    loglike_arr = samples[:, cols.index(like_col)]
    logpost_arr = (
        loglike_arr + samples[:, cols.index("logprior")]
        if "logprior" in cols
        else loglike_arr
    )
    map_row = samples[np.argmax(logpost_arr)]
    ml_row = samples[np.argmax(loglike_arr)]
    map_dict = {c: float(map_row[i]) for i, c in enumerate(cols)}
    ml_dict = {c: float(ml_row[i]) for i, c in enumerate(cols)}

    # Evaluate SR chi^2 at MAP using exact SR likelihood
    raw_tr = sv.probe().get("correlated_priors", ())
    from sp_validation.cloe.priors import GaussianTransform

    transforms = tuple(
        t if isinstance(t, GaussianTransform) else GaussianTransform.from_dict(t)
        for t in raw_tr
    )
    if prior_nz is not None:
        transforms = transforms + (prior_nz,)
    kept_tr = []
    dropped = set()
    for t in transforms:
        k_idx = [i for i, p in enumerate(t.parameters) if sr.reads_any((sr_data.vector,), p)]
        d_idx = [i for i in range(len(t.parameters)) if i not in k_idx]
        dropped.update(t.latent[i] for i in d_idx)
        if k_idx:
            kept_tr.append(t if len(k_idx) == len(t.parameters) else t.marginalize(k_idx))

    sampled = [n for n in sv.priors if n not in dropped and sr.reads_any((sr_data.vector,), n)]
    fixed = {n: v for n, v in sv.fixed.items() if n not in dropped and sr.reads_any((sr_data.vector,), n)}
    like_sr = sr.ShearRatioLikelihood(
        sr_data, sampled, fixed=fixed, transforms=tuple(kept_tr), correction_reference=sv.reference
    )
    missing = [n for n in like_sr.names if n not in map_dict]
    if missing:
        raise KeyError(f"chain {chain_npz} is missing SR parameters {missing}")
    theta_map = jnp.asarray([map_dict[n] for n in like_sr.names], float)
    theta_ml = jnp.asarray([ml_dict[n] for n in like_sr.names], float)
    chi2_sr_map = float(like_sr.chi2(theta_map))
    chi2_sr_ml = float(like_sr.chi2(theta_ml))
    r_pred = np.asarray(like_sr.model(theta_map), float)
    pulls = (sr_data.data - r_pred) / np.sqrt(np.diag(sr_data.cov))
    ndof = sr_data.n_ratios

    # Effective constrained parameters (Raveri-Hu / Spiegelhalter p_D = 2 Var(logL))
    # for standalone SR; for joint chains, SR adds n_ratios points with ~1-2 extra constrained modes
    from common import chain_weights

    w = chain_weights(cols, samples)
    ll_mean = float(w @ loglike_arr)
    p_d = float(2.0 * (w @ (loglike_arr - ll_mean) ** 2))
    dof_eff = max(1.0, ndof - p_d) if standalone else float(ndof)

    # Split consistency: geometric (non-overlapping L0:S1/S3, L0:S2/S3, L1:S2/S3, L2:S2/S3)
    # vs overlapping IA-sensitive ratios
    geom_labels = {"L0:S1/S3", "L0:S2/S3", "L1:S2/S3", "L2:S2/S3"}
    geom_idx = [i for i, sp in enumerate(sr_data.specs) if sp.label in geom_labels]
    split = (
        sr.split_consistency(sr_data, r_pred, geom_idx)
        if geom_idx and len(geom_idx) < ndof
        else {}
    )
    return {
        "n_ratios": ndof,
        "dof_eff": dof_eff,
        "p_D": p_d,
        "labels": list(sr_data.labels),
        "chi2_sr_at_map": chi2_sr_map,
        "chi2_sr_at_ml": chi2_sr_ml,
        "chi2_per_dof": chi2_sr_map / dof_eff,
        "pte": float(chi2_dist.sf(chi2_sr_map, df=dof_eff)),
        "pulls_sigma": np.round(pulls, 3).tolist(),
        "split_consistency": split,
        "mc_diagnostics": sr_data.mc_diagnostics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--runs", nargs="*", default=["all"])
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--n-live", type=int, default=1500)
    ap.add_argument("--n-eff", type=int, default=3500)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    specs = define_runs(args.cores, args.n_live, args.n_eff)
    todo = list(specs) if "all" in args.runs else [r for r in args.runs if r in specs]

    for name in todo:
        sp = specs[name]
        sv = Survey.load(str(UNIONS_RECIPE), sp["model"])
        nz_modes_path = sv["probe"]["nz_modes"]
        sacc_path = UNIONS_REAL_SACC if sp["space"] == "real" else UNIONS_HARM_SACC
        sr_cfg = None
        if sp["with_sr"]:
            sr_cfg = _unions_sr_cfg(
                sv,
                sacc_override=str(UNIONS_REAL_SACC) if sp["space"] == "harmonic" else None,
                r_min=sp.get("r_min", 2.0),
                ratios=sp.get("ratios"),
                include_cross_cov=sp.get("include_cross_cov", False),
                standalone=sp.get("standalone", False),
            )
        run_dir = args.out / name
        cfg = build_cloerun_config(
            sv,
            sacc_path,
            "first",
            sp["families"],
            run_dir,
            space=sp["space"],
            xi_operator="angular",
            xi_lmax=25000 if sp["space"] == "real" else None,
            point_mass="geometric" if sp["space"] == "real" else False,
            shear_ratio=sr_cfg,
            n_live=sp["n_live"],
            n_eff=sp["n_eff"],
            cores=sp["cores"],
            seed=1,
            blind="unions",
        )
        print(f"[UNIONS BLINDED] running {name} on {sp['cores']} cores ...", flush=True)
        summ = run_chain_if_needed(
            cfg, run_dir / "chain.npz", nz_modes_path=nz_modes_path, overwrite=args.overwrite
        )
        p = summ["params"]
        bta_str = f"b_TA={p['b_TA']['mean']:+.2f}+/-{p['b_TA']['sd']:.2f}" if "b_TA" in p else ""
        aia_str = (
            f"A_IA_0..3={[round(p[f'A_IA_{i}']['mean'], 2) for i in range(4)]}"
            if "A_IA_0" in p
            else f"A_IA={p['A_IA']['mean']:+.2f}+/-{p['A_IA']['sd']:.2f}"
        )
        print(
            f"  DONE {name} (BLINDED): sig(S8)={p['S8']['sd']:.4f}, sig(Om)={p['Omega_m']['sd']:.4f}, "
            f"{aia_str}, {bta_str}, chi2={summ['chi2_min']:.1f}, wall={summ['wall_s']:.0f}s",
            flush=True,
        )

    if "summarize" in args.runs or "all" in args.runs:
        sv_ref = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
        nz_modes_path = sv_ref["probe"]["nz_modes"]
        out_summary = {"chains": {}, "comparisons": {}, "sr_gof": {}}
        for name, sp in specs.items():
            p = args.out / name / "chain.npz"
            if p.exists():
                out_summary["chains"][name] = summarize_chain(
                    p, nz_modes_path=nz_modes_path, expect_blind="unions"
                )
                if sp["with_sr"] or name in ("real_pb_freebta", "harm_pb_freebta", "real_uni_freebta"):
                    out_summary["sr_gof"][name] = evaluate_sr_gof_at_chain_map(
                        p,
                        sp["model"],
                        r_min=sp.get("r_min", 2.0),
                        standalone=sp.get("standalone", False),
                    )
        for base, alt in [
            ("shear_pb_freebta", "shear_pb_freebta_sr"),
            ("real_pb_freebta", "real_pb_freebta_sr"),
            ("real_pb_freebta", "real_pb_freebta_sr_xcov"),
            ("real_pb_freebta", "real_pb_freebta_sr_geom"),
            ("real_uni_freebta", "real_uni_freebta_sr"),
            ("harm_pb_freebta", "harm_pb_freebta_sr"),
        ]:
            pb, pa = args.out / base / "chain.npz", args.out / alt / "chain.npz"
            if pb.exists() and pa.exists():
                out_summary["comparisons"][f"{alt}_vs_{base}"] = compare_chains_relative(
                    pb, pa, nz_modes_path=nz_modes_path
                )
        (args.out / "unions_blinded_summary.json").write_text(json.dumps(out_summary, indent=2))
        print("Wrote", args.out / "unions_blinded_summary.json")


if __name__ == "__main__":
    main()
