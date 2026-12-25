"""End-to-end validation of the small-scale shear-ratio likelihood on DES Y6 public data.

Reproduces:
1. DES Y6's 2-ratio geometric validation (arXiv:2601.15175 Sec. 7: (L0,S2,S3) & (L1,S2,S3)
   on [2.5', 6 Mpc/h] vs SOMPZ+WZ+BL mode+m prior).
2. Full fast-CLOE nautilus chains on DES Y6 public data (public.sacc) for cosmic shear
   (1x2pt TATT) and 3x2pt (linear bias TATT, fixed and free b_TA) with and without
   small-scale shear ratios (independent and exact cross-covariance + point-mass),
   comparing directly against DES Y6 released chains and DES Y3 SR gains (arXiv:2105.13542).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sacc
from common import (
    build_cloerun_config,
    compare_chains_relative,
    derived_source_dz,
    run_chain_if_needed,
    summarize_chain,
    weighted_stats,
)

from sp_validation.cloe import shear_ratio as sr
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

REPO_ROOT = Path(__file__).resolve().parents[4]
DES_RECIPE = REPO_ROOT / "papers/tomographic/3x2pt/config/des_y6.yaml"
DES_SACC = Path("/n23data1/cdaley/3x2pt/des/y6/public.sacc")
DES_CHAINS_REL = Path("/n17data/cdaley/unions/data/des-y6/chains_release")
DEFAULT_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/des_y6")


def _des_fiducial(survey: Survey) -> dict[str, float]:
    """Theory-fiducial parameter point for DES Y6 weights & covariance (CLOE native basis)."""
    fid = sr._normalize_fiducial_params(
        survey.reference,
        survey.fixed,
        survey.truth,
        gc_bins=list(range(survey.n_lens)),
        wl_bins=list(range(survey.n_source)),
        n_massive_nu=3,
    )
    fid.update(
        {
            "A_IA": 0.45,
            "A2_IA": -0.66,
            "eta_IA": -0.35,
            "eta2_IA": -1.13,
            "b_TA": 1.0,
        }
    )
    return fid


def _sr_cfg(
    survey: Survey,
    lens_bins: list[int],
    *,
    geometric_pairs: list[list[int]] = (),
    include_cross_cov: bool = False,
    standalone: bool = False,
) -> dict:
    return {
        "r_min": 2.0,
        "r_max": 6.0,
        "theta_min_geom": 2.5 if geometric_pairs else None,
        "geometric_pairs": [list(p) for p in geometric_pairs],
        "lens_bins": list(lens_bins),
        "ref_source_bin": 3,
        "method": "gls",
        "cov_method": "mc",
        "n_mc": 100_000,
        "mc_seed": 0,
        "fiducial": _des_fiducial(survey),
        "include_cross_cov": bool(include_cross_cov),
        "standalone": bool(standalone),
    }


def run_geometric_validation(survey: Survey, out_dir: Path) -> dict:
    """Reproduce DES Y6 arXiv:2601.15175 Sec. 7 2-ratio geometric validation."""
    s = sacc.Sacc.load_fits(str(DES_SACC))
    nz_modes, prior_tr = NzModes.load(survey["probe"]["nz_modes"])

    sr_geom = sr.build_shear_ratio_data(
        s,
        engine=survey["probe"]["engine"],
        reference=survey.reference,
        fiducial=_des_fiducial(survey),
        fixed=survey.fixed,
        ratios=[(0, 2, 3), (1, 2, 3)],
        r_min=2.0,
        r_max=6.0,
        theta_min_geom=2.5,
        geometric_pairs=[(0, 2, 3), (1, 2, 3)],
        xi_operator="angular",
        xi_lmax=40000,
        ia_model="TATT",
        ia_z_pivot=0.3,
        magnification=True,
        n_massive_nu=3,
        nz_modes=nz_modes,
        method="gls",
        cov_method="mc",
        n_mc=100_000,
        mc_seed=0,
    )

    # Propagate SOMPZ+WZ+BL prior on (m_2, m_3, u_0..6) + lens modes (u_0_*, u_1_*)
    # via 1000 prior draws through exact CLOE theory (matching 2601.15175 Fig. SR_contour)
    from sp_validation.cloe import probe as cloe_probe

    kept_tr, _ = cloe_probe._select_transforms((prior_tr,), sr_geom.vector)
    produced = {p for t in kept_tr for p in t.parameters}
    latents = [lat for t in kept_tr for lat in t.latent]
    lens_u = [
        f"u_{lb}_{k}"
        for lb in (0, 1)
        for k in range(3)
        if f"u_{lb}_{k}" not in produced
    ]
    sampled = latents + lens_u
    fid_fixed = {
        k: v
        for k, v in _des_fiducial(survey).items()
        if k not in produced
        and k not in sampled
        and sr.reads_any((sr_geom.vector,), k)
    }
    like_geom = sr.ShearRatioLikelihood(
        sr_geom,
        sampled,
        fixed=fid_fixed,
        transforms=kept_tr,
        correction_reference=survey.reference,
    )
    rng = np.random.default_rng(7)
    u_draws = rng.standard_normal((1000, len(like_geom.names)))
    r_prior = np.asarray(like_geom._batched(like_geom.model, 64)(jnp.asarray(u_draws)))

    mu_prior = r_prior.mean(axis=0)
    cov_prior = np.cov(r_prior, rowvar=False)
    cov_tot = sr_geom.cov + cov_prior
    diff = sr_geom.data - mu_prior
    chi2_tot = float(diff @ np.linalg.solve(cov_tot, diff))
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import norm

    pte = float(chi2_dist.sf(chi2_tot, df=2))
    tension_sigma = float(norm.isf(pte / 2.0))

    # Also compute DES Y3-style 9-ratio and DES Y6 no-bin2 9-ratio data vectors & diagnostics
    sr9_nob2 = sr.build_shear_ratio_data(
        s,
        engine=survey["probe"]["engine"],
        reference=survey.reference,
        fiducial=_des_fiducial(survey),
        fixed=survey.fixed,
        lens_bins=[0, 2, 3],
        r_min=2.0,
        r_max=6.0,
        theta_min_geom=2.5,
        geometric_pairs=[(0, 2, 3)],
        xi_operator="angular",
        xi_lmax=40000,
        ia_model="TATT",
        ia_z_pivot=0.3,
        magnification=True,
        n_massive_nu=3,
        nz_modes=nz_modes,
        method="gls",
        cov_method="mc",
        n_mc=100_000,
        mc_seed=0,
    )

    out = {
        "geometric_2ratio": {
            "labels": list(sr_geom.labels),
            "data": sr_geom.data.tolist(),
            "sigma_data": np.sqrt(np.diag(sr_geom.cov)).tolist(),
            "prior_mean": mu_prior.tolist(),
            "prior_sigma": np.sqrt(np.diag(cov_prior)).tolist(),
            "chi2_data_plus_prior": chi2_tot,
            "dof": 2,
            "pte": pte,
            "tension_sigma": tension_sigma,
            "des_y6_published_tension_sigma": 1.59,
            "mc_diagnostics": sr_geom.mc_diagnostics,
        },
        "sr9_L0_L2_L3": {
            "labels": list(sr9_nob2.labels),
            "data": sr9_nob2.data.tolist(),
            "fiducial": sr9_nob2.fiducial_ratios.tolist(),
            "sigma_data": np.sqrt(np.diag(sr9_nob2.cov)).tolist(),
            "mc_diagnostics": sr9_nob2.mc_diagnostics,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "des_y6_sr_validation.json").write_text(json.dumps(out, indent=2))
    print(
        f"[DES Y6 2-ratio geometric] data={np.round(sr_geom.data, 4)} +/- {np.round(np.sqrt(np.diag(sr_geom.cov)), 4)}, "
        f"prior={np.round(mu_prior, 4)} +/- {np.round(np.sqrt(np.diag(cov_prior)), 4)}, "
        f"chi2={chi2_tot:.2f}/2, tension={tension_sigma:.2f}σ (DES Y6 pub: 1.59σ)"
    )
    return out


def summarize_des_released() -> dict:
    """Extract reference summaries from DES Y6 released CosmoSIS chains."""
    out = {}
    for tag, fname in [
        ("des_pub_shear_tatt", "12pt_wolensbin2_lin_lcdm_DV0723_R0723.txt"),
        ("des_pub_3x2pt_lin", "32pt_wolensbin2_lin_lcdm_DV0723_R0723.txt"),
        ("des_pub_3x2pt_nonlin", "fiducial32pt_wolensbin2_nonlin_lcdm_DV0728_R0820.txt"),
    ]:
        p = DES_CHAINS_REL / fname
        with open(p) as f:
            hdr = f.readline().lstrip("#").strip().split()
        arr = np.loadtxt(p)
        lw = arr[:, hdr.index("log_weight")]
        w = np.exp(lw - lw.max())
        w /= w.sum()
        # Filter any NaN rows
        ok = np.isfinite(w) & np.isfinite(arr[:, hdr.index("COSMOLOGICAL_PARAMETERS--S_8")])
        w = w[ok] / w[ok].sum()
        arr = arr[ok]
        rec = {}
        col_map = {
            "S8": "COSMOLOGICAL_PARAMETERS--S_8",
            "Omega_m": "cosmological_parameters--omega_m",
            "sigma8": "COSMOLOGICAL_PARAMETERS--SIGMA_8",
            "A_IA": "intrinsic_alignment_parameters--a1",
            "A2_IA": "intrinsic_alignment_parameters--a2",
            "eta_IA": "intrinsic_alignment_parameters--alpha1",
            "eta2_IA": "intrinsic_alignment_parameters--alpha2",
        }
        for k, col in col_map.items():
            if col in hdr:
                rec[k] = weighted_stats(arr[:, hdr.index(col)], w)
        # Also compute derived source Delta z_i from DES source modes U_0..U_6
        sv = Survey.load(str(DES_RECIPE))
        u_cols = [f"u_{k}" for k in range(7)]
        u_arr = np.column_stack(
            [arr[:, hdr.index(f"SOURCE_PHOTOZ_U--U_{k}")] for k in range(7)]
        )
        dz_map = derived_source_dz(u_cols, u_arr, sv["probe"]["nz_modes"])
        for k, vals in dz_map.items():
            rec[k] = weighted_stats(vals, w)
        out[tag] = rec
    return out


def define_runs(survey: Survey, cores: int, n_live: int, n_eff: int) -> dict[str, dict]:
    """Define the full DES Y6 chain suite."""
    sr9_nob2 = _sr_cfg(survey, [0, 2, 3], geometric_pairs=[[0, 2, 3]])
    sr9_nob2_xcov = _sr_cfg(
        survey, [0, 2, 3], geometric_pairs=[[0, 2, 3]], include_cross_cov=True
    )
    sr6_nob2 = _sr_cfg(survey, [0, 2], geometric_pairs=[[0, 2, 3]])
    sr9_y3 = _sr_cfg(survey, [0, 1, 2], geometric_pairs=[[0, 2, 3], [1, 2, 3]])
    free_bta = {"b_TA": {"dist": "flat", "min": -2.0, "max": 2.0}}

    return {
        "shear_tatt": dict(
            cut="shear", families=["LL"], shear_ratio=None,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "shear_tatt_sr9": dict(
            cut="shear", families=["LL"], shear_ratio=sr9_nob2,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "shear_tatt_sr9_y3": dict(
            cut="shear", families=["LL"], shear_ratio=sr9_y3,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=None,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin_sr9": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=sr9_nob2,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin_sr9_xcov": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=sr9_nob2_xcov,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin_sr6": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=sr6_nob2,
            n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin_freebta": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=None,
            extra_priors=free_bta, n_live=n_live, n_eff=n_eff, cores=cores,
        ),
        "3x2pt_lin_freebta_sr9": dict(
            cut="linear", families=["GG", "GL", "LL"], shear_ratio=sr9_nob2,
            extra_priors=free_bta, n_live=n_live, n_eff=n_eff, cores=cores,
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--runs", nargs="*", default=["geom"])
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--n-live", type=int, default=1500)
    ap.add_argument("--n-eff", type=int, default=3500)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    survey = Survey.load(str(DES_RECIPE))
    nz_modes_path = survey["probe"]["nz_modes"]
    run_specs = define_runs(survey, args.cores, args.n_live, args.n_eff)

    if "geom" in args.runs or "all" in args.runs:
        run_geometric_validation(survey, args.out)
        pub = summarize_des_released()
        (args.out / "des_y6_released_summary.json").write_text(json.dumps(pub, indent=2))

    todo = list(run_specs) if "all" in args.runs else [r for r in args.runs if r in run_specs]
    for name in todo:
        spec = run_specs[name]
        run_dir = args.out / name
        cfg = build_cloerun_config(
            survey,
            DES_SACC,
            spec["cut"],
            spec["families"],
            run_dir,
            space="real",
            xi_operator="angular",
            xi_lmax=40000,
            point_mass="geometric",
            shear_ratio=spec["shear_ratio"],
            extra_priors=spec.get("extra_priors"),
            n_live=spec["n_live"],
            n_eff=spec["n_eff"],
            cores=spec["cores"],
            seed=1,
            blind="none",
        )
        print(f"[DES Y6] running {name} on {spec['cores']} cores ...", flush=True)
        summ = run_chain_if_needed(
            cfg, run_dir / "chain.npz", nz_modes_path=nz_modes_path, overwrite=args.overwrite
        )
        s8 = summ["params"]["S8"]
        om = summ["params"]["Omega_m"]
        a1 = summ["params"]["A_IA"]
        print(
            f"  DONE {name}: S8={s8['mean']:.4f}+/-{s8['sd']:.4f}, "
            f"Om={om['mean']:.4f}+/-{om['sd']:.4f}, "
            f"A1={a1['mean']:+.3f}+/-{a1['sd']:.3f}, "
            f"chi2={summ['chi2_min']:.1f}, wall={summ['wall_s']:.0f}s",
            flush=True,
        )

    if "summarize" in args.runs or "all" in args.runs:
        summary = {"released": summarize_des_released(), "chains": {}, "comparisons": {}}
        for name in run_specs:
            p = args.out / name / "chain.npz"
            if p.exists():
                summary["chains"][name] = summarize_chain(
                    p, nz_modes_path=nz_modes_path, expect_blind="none"
                )
        for base, alt in [
            ("shear_tatt", "shear_tatt_sr9"),
            ("shear_tatt", "shear_tatt_sr9_y3"),
            ("3x2pt_lin", "3x2pt_lin_sr9"),
            ("3x2pt_lin", "3x2pt_lin_sr9_xcov"),
            ("3x2pt_lin", "3x2pt_lin_sr6"),
            ("3x2pt_lin_freebta", "3x2pt_lin_freebta_sr9"),
        ]:
            pb, pa = args.out / base / "chain.npz", args.out / alt / "chain.npz"
            if pb.exists() and pa.exists():
                summary["comparisons"][f"{alt}_vs_{base}"] = compare_chains_relative(
                    pb, pa, nz_modes_path=nz_modes_path
                )
        (args.out / "des_y6_all_summary.json").write_text(json.dumps(summary, indent=2))
        print("Wrote", args.out / "des_y6_all_summary.json")


if __name__ == "__main__":
    main()
