"""CLI entry point for the end-to-end 3x2pt redshift pipeline forward simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import INJECTIONS, SimConfig
from .pipeline import (
    FAMILIES_2X2PT,
    FAMILIES_3X2PT,
    FAMILIES_SHEAR,
    build_fiducial_assets,
    run_inference_chain,
    run_seed_pipeline,
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m nz_sim.run_sim")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_shells = sub.add_parser("shells", help="Compute seed-independent narcissus shells & Gaussian spectra")
    p_shells.add_argument("--work-dir", type=Path, required=True)
    p_shells.add_argument("--processes", type=int, default=32)
    p_shells.add_argument("--nside-sim", type=int, default=2048)

    p_gauss = sub.add_parser("fiducial-gauss", help="Compute Gaussian iNKA covariance (OMP=N for Couplings)")
    p_gauss.add_argument("--recipe", type=Path, required=True)
    p_gauss.add_argument("--masks", type=Path, required=True)
    p_gauss.add_argument("--spectra", type=Path, required=True)
    p_gauss.add_argument("--out", type=Path, required=True)
    p_gauss.add_argument("--processes", type=int, default=32)

    p_ssc = sub.add_parser("fiducial-ssc", help="Compute SSC matrix in fork-safe OMP=1 subprocess")
    p_ssc.add_argument("--recipe", type=Path, required=True)
    p_ssc.add_argument("--gauss", type=Path, required=True)
    p_ssc.add_argument("--out", type=Path, required=True)
    p_ssc.add_argument("--processes", type=int, default=24)

    p_fid = sub.add_parser("fiducial", help="Build shells cache, footprint, and fiducial covariance")
    p_fid.add_argument("--work-dir", type=Path, required=True)
    p_fid.add_argument("--processes", type=int, default=32)
    p_fid.add_argument("--density-scale", type=float, default=1.0)
    p_fid.add_argument("--nside-sim", type=int, default=2048)

    p_run = sub.add_parser("run-seed", help="Run one (injection, seed) through catalogue -> n(z) -> 3x2pt SACC")
    p_run.add_argument("--work-dir", type=Path, required=True)
    p_run.add_argument("--injection", choices=list(INJECTIONS.keys()), required=True)
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--threads", type=int, default=32)
    p_run.add_argument("--density-scale", type=float, default=1.0)
    p_run.add_argument("--nside-sim", type=int, default=2048)
    p_run.add_argument("--max-unknown-wz", type=int, default=1_000_000)

    p_cal = sub.add_parser("calibrate", help="Draw one sky and calibrate it with the nz package, all sources used")
    p_cal.add_argument("--work-dir", type=Path, required=True)
    p_cal.add_argument("--injection", choices=list(INJECTIONS.keys()), required=True)
    p_cal.add_argument("--seed", type=int, required=True)
    p_cal.add_argument("--threads", type=int, default=32)
    p_cal.add_argument("--density-scale", type=float, default=1.0)
    p_cal.add_argument("--nside-sim", type=int, default=2048)

    p_ch = sub.add_parser("chain", help="Run CLOE-JAX + Nautilus chain on a measured SACC")
    p_ch.add_argument("--work-dir", type=Path, required=True)
    p_ch.add_argument("--injection", choices=list(INJECTIONS.keys()), required=True)
    p_ch.add_argument("--seed", type=int, required=True)
    p_ch.add_argument("--variant", choices=("oracle", "som", "som_wz", "som_wz_flat"), required=True)
    p_ch.add_argument("--probe", choices=("3x2pt", "2x2pt", "shear"), required=True)
    p_ch.add_argument("--cut", default="first")
    p_ch.add_argument("--n-live", type=int, default=1500)
    p_ch.add_argument("--n-eff", type=int, default=3000)
    p_ch.add_argument("--cores", type=int, default=32)

    p_nl = sub.add_parser("noiseless-chain", help="Run noiseless fiducial SACC chain (prior-volume calibration)")
    p_nl.add_argument("--work-dir", type=Path, required=True)
    p_nl.add_argument("--probe", choices=("3x2pt", "shear"), required=True)
    p_nl.add_argument("--cut", default="first")
    p_nl.add_argument("--n-live", type=int, default=2000)
    p_nl.add_argument("--n-eff", type=int, default=4000)
    p_nl.add_argument("--cores", type=int, default=32)

    p_sum = sub.add_parser("summarize", help="Aggregate results, plot figures, and build tapestry.html")
    p_sum.add_argument("--work-dir", type=Path, required=True)
    p_sum.add_argument("--tapestry", type=Path, required=True)
    p_sum.add_argument("--commit", default="")

    a = ap.parse_args(argv)

    if a.cmd == "shells":
        from .lightcone import prepare_lightcone_cache

        cfg = SimConfig(nside_sim=a.nside_sim)
        out = a.work_dir / "fiducial" / "shells_gls.npz"
        prepare_lightcone_cache(cfg, out, processes=a.processes)
        print(f"Shells cache ready: {out}", flush=True)
    elif a.cmd == "fiducial-gauss":
        import os
        import tempfile

        import numpy as np

        from sp_validation.cloe import covariance as cv
        from sp_validation.cloe.survey import Survey

        survey = Survey.load(a.recipe)
        masks_d = dict(np.load(a.masks))
        noise_arr = masks_d.pop("noise")
        norm_arr = masks_d.pop("norm")
        shot = json.loads(str(masks_d.pop("shot")))
        bias = dict(zip(survey.fields, noise_arr))
        norm = dict(zip(survey.pairs, norm_arr))
        cl = np.load(a.spectra)["cl"]
        tmp_root = os.environ.get("SLURM_TMPDIR") or str(a.out.parent)
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            couplings = cv.Couplings(masks_d, survey["lmax"], tmp, shot)
            op_cov = cv.operators(survey, masks_d, couplings, norm)
            gauss = cv.gaussian(
                survey,
                masks_d,
                cl,
                couplings,
                processes=a.processes,
                noise_bias=bias,
                norm=norm,
            )
        np.savez(
            a.out,
            gauss=gauss,
            op_cov=op_cov,
            norm=norm_arr,
            noise=noise_arr,
        )
        print(f"Gaussian iNKA covariance written: {a.out}", flush=True)
    elif a.cmd == "fiducial-ssc":
        import numpy as np

        from sp_validation.cloe import covariance as cv
        from sp_validation.cloe.survey import Survey

        survey = Survey.load(a.recipe)
        op_cov = np.load(a.gauss)["op_cov"]
        ssc = cv.super_sample(survey, survey.masks(), op_cov, processes=a.processes)
        np.savez(a.out, ssc=ssc)
        print(f"SSC covariance written: {a.out}", flush=True)
    elif a.cmd == "fiducial":
        cfg = SimConfig(density_scale=a.density_scale, nside_sim=a.nside_sim)
        paths = build_fiducial_assets(cfg, a.work_dir, processes=a.processes)
        print("Fiducial assets ready:", {k: str(v) for k, v in paths.items()}, flush=True)
    elif a.cmd == "run-seed":
        cfg = SimConfig(density_scale=a.density_scale, nside_sim=a.nside_sim)
        out = run_seed_pipeline(
            cfg,
            a.injection,
            a.seed,
            a.work_dir,
            threads=a.threads,
            max_unknown_wz=a.max_unknown_wz if a.max_unknown_wz > 0 else None,
        )
        print(f"Completed {a.injection} seed={a.seed} -> {out}", flush=True)
    elif a.cmd == "calibrate":
        from .nz_bridge import calibrate_sky

        cfg = SimConfig(density_scale=a.density_scale, nside_sim=a.nside_sim)
        print(calibrate_sky(cfg, a.injection, a.seed, a.work_dir, threads=a.threads), flush=True)
    elif a.cmd == "chain":
        run_dir = a.work_dir / "runs" / a.injection / f"seed_{a.seed:03d}"
        recipe = run_dir / f"recipe_{a.variant}.yaml"
        sacc_p = run_dir / f"vector_{a.variant}.sacc"
        out_p = run_dir / f"chain_{a.variant}_{a.probe}.npz"
        fams = (
            FAMILIES_3X2PT
            if a.probe == "3x2pt"
            else (FAMILIES_2X2PT if a.probe == "2x2pt" else FAMILIES_SHEAR)
        )
        probe_offset = {"3x2pt": 1, "shear": 2, "2x2pt": 3}[a.probe]
        summary = run_inference_chain(
            recipe,
            sacc_p,
            out_p,
            cut=a.cut,
            families=fams,
            n_live=a.n_live,
            n_eff=a.n_eff,
            cores=a.cores,
            sampler_seed=a.seed * 10 + probe_offset,
            truth_spectra_path=a.work_dir / "fiducial" / "theory_spectra.npz",
        )
        s8 = summary["params"]["S8"]
        om = summary["params"]["Omega_m"]
        print(
            f"[{a.injection} seed={a.seed} {a.variant} {a.probe}] "
            f"S8={s8['mean']:.4f}+/-{s8['sd']:.4f} (pull={s8.get('pull', 0):+.2f}s), "
            f"Om={om['mean']:.4f}+/-{om['sd']:.4f} (pull={om.get('pull', 0):+.2f}s), "
            f"chi2={summary['chi2_min']:.1f}, n_eff={summary['n_eff']:.0f}, wall={summary['wall']:.0f}s",
            flush=True,
        )
    elif a.cmd == "noiseless-chain":
        fid = a.work_dir / "fiducial"
        fams = FAMILIES_3X2PT if a.probe == "3x2pt" else FAMILIES_SHEAR
        out_p = fid / f"chain_noiseless_{a.probe}.npz"
        summary = run_inference_chain(
            fid / "recipe_fiducial.yaml",
            fid / "noiseless_fiducial.sacc",
            out_p,
            cut=a.cut,
            families=fams,
            n_live=a.n_live,
            n_eff=a.n_eff,
            cores=a.cores,
            sampler_seed=100,
            truth_spectra_path=fid / "theory_spectra.npz",
        )
        print(json.dumps(summary["params"]["S8"], indent=2), flush=True)
    elif a.cmd == "summarize":
        from .analysis import build_tapestry

        rep = build_tapestry(a.work_dir, a.tapestry, commit_sha=a.commit)
        print(f"Summary written -> {a.tapestry} (generated {rep['generated_utc']})", flush=True)


if __name__ == "__main__":
    main()
