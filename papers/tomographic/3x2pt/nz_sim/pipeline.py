"""End-to-end 3x2pt measurement, covariance, SACC assembly, and CLOE-JAX / Nautilus inference."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import yaml

from sp_validation import blinding, measure_3x2pt, sacc_io
from sp_validation.cloe.survey import Survey

from .calibration import calibrate_all, common_z_grid
from .catalogues import generate_correlated_catalogues
from .config import INJECTIONS, SimConfig
from .geometry import SurveyGeometry, build_geometry, write_survey_footprint_and_randoms
from .lightcone import prepare_lightcone_cache

FAMILIES_3X2PT = ("GG", "GL", "LL")
FAMILIES_SHEAR = ("LL",)
DERIVED = ("sigma8", "S8", "Omega_m")
QUANTILES = (0.025, 0.16, 0.50, 0.84, 0.975)


def write_nz_table(path: str | Path, z_grid: np.ndarray, nz_matrix: np.ndarray) -> None:
    """Write whitespace-separated n(z) table [z, bin0, bin1, ...] readable by Survey.load."""
    arr = np.column_stack([z_grid, nz_matrix.T])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), arr, fmt="%.8e")


def write_source_survey_json(
    path: str | Path,
    sources: dict[str, np.ndarray],
    geom: SurveyGeometry,
    n_bins: int,
) -> dict[str, Any]:
    """Write UNIONS survey_tomo.json format from a simulated source catalogue."""
    area_arcmin2 = geom.area_deg2 * 3600.0
    samples = {}
    for b in range(n_bins):
        m = sources["bin"] == b
        w = sources["w"][m].astype(np.float64)
        e1 = sources["e1"][m].astype(np.float64)
        e2 = sources["e2"][m].astype(np.float64)
        sw = float(np.sum(w))
        sw2 = float(np.sum(w * w))
        n_eff = (sw * sw / sw2) / area_arcmin2 if sw2 > 0 else 0.0
        sig_e = float(np.sqrt(0.5 * np.sum((w * w) * (e1 * e1 + e2 * e2)) / max(sw2, 1e-30)))
        samples[f"bin{b + 1}"] = dict(
            n_eff=float(n_eff),
            sigma_e=sig_e,
            sigma_e_per_component=sig_e,
            sum_w=sw,
            sum_w2=sw2,
        )
    payload = dict(
        nside=geom.nside_mask,
        area_deg2=geom.area_deg2,
        full_area_deg2=geom.area_deg2,
        samples=samples,
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))
    return payload


def build_fiducial_assets(
    cfg: SimConfig,
    work_dir: str | Path,
    *,
    processes: int = 32,
    fiducial_seed: int = 9001,
) -> dict[str, Path]:
    """Build seed-independent assets once: lightcone shell cache, footprint, fiducial survey,
    catalogue-mask Gaussian + SSC covariance, and noiseless theory SACC.

    Uses dedicated ``fiducial_seed`` independent of ensemble seeds (roles/modeller hygiene:
    never score a seed with a covariance built from itself).
    """
    from sp_validation import cloe
    from sp_validation.cloe import covariance as cv

    work = Path(work_dir)
    fid_dir = work / "fiducial"
    fid_dir.mkdir(parents=True, exist_ok=True)

    paths = dict(
        cache=fid_dir / "shells_gls.npz",
        footprint=fid_dir / "footprint.fits",
        lens_randoms=fid_dir / "lens_randoms.npz",
        lens_mask=fid_dir / "lens_mask.fits",
        nz_src=fid_dir / "nz_sources_fid.txt",
        nz_lens=fid_dir / "nz_lenses_fid.txt",
        survey_json=fid_dir / "survey_tomo.json",
        recipe=fid_dir / "recipe_fiducial.yaml",
        spectra=fid_dir / "theory_spectra.npz",
        cov=fid_dir / "fiducial_cov.npz",
        noiseless_sacc=fid_dir / "noiseless_fiducial.sacc",
        fisher_json=fid_dir / "fisher_fiducial.json",
    )

    # 1. Seed-independent GLASS shell spectra & lognormal Gaussian spectra
    cache = prepare_lightcone_cache(cfg, paths["cache"], processes=processes)

    # 2. Footprint & LSx-style randoms
    inj_base = INJECTIONS["baseline"]
    geom = build_geometry(cfg, inj_base)
    if not paths["footprint"].exists() or not paths["lens_randoms"].exists():
        write_survey_footprint_and_randoms(
            geom, paths["footprint"], paths["lens_randoms"]
        )

    # 3. Dedicated fiducial baseline catalogue to establish fiducial n(z), densities & catalogue masks
    if not paths["cov"].exists():
        masks_tmp = fid_dir / "masks_cat_tmp.npz"
        op_meas_tmp = fid_dir / "op_meas_tmp.npz"
        if not (
            masks_tmp.exists()
            and paths["recipe"].exists()
            and paths["spectra"].exists()
            and paths["lens_mask"].exists()
        ):
            print(f"[fiducial] Generating dedicated fiducial catalogue (seed={fiducial_seed})...", flush=True)
            cat_fid = generate_correlated_catalogues(
                cfg, inj_base, geom, cache, seed=fiducial_seed, nthreads=processes
            )
            z_grid = common_z_grid(cfg)
            from .calibration import true_nz_from_catalogue

            nz_src_fid = true_nz_from_catalogue(cat_fid["sources"], cfg.n_source_bins, z_grid)
            nz_lens_fid = true_nz_from_catalogue(
                cat_fid["lenses"], len(cfg.lens_bias), z_grid
            )
            write_nz_table(paths["nz_src"], z_grid, nz_src_fid)
            write_nz_table(paths["nz_lens"], z_grid, nz_lens_fid)
            write_source_survey_json(
                paths["survey_json"], cat_fid["sources"], geom, cfg.n_source_bins
            )
            lens_counts = cat_fid["meta"]["lens_counts_per_bin"]
            recipe = cfg.build_survey_recipe(
                source_nz_path=paths["nz_src"],
                lens_nz_path=paths["nz_lens"],
                source_survey_path=paths["survey_json"],
                footprint_path=paths["footprint"],
                lens_randoms_path=paths["lens_randoms"],
                area_deg2=geom.area_deg2,
                lens_counts=lens_counts,
                region_weights=True,
            )
            paths["recipe"].write_text(yaml.safe_dump(recipe, sort_keys=False))
            survey = Survey.load(paths["recipe"])

            # Write lens mask at mock nside (exact match to glass_3x2pt.py lens-mask)
            lens_mask = hp.ud_grade(geom.footprint.astype(float), cfg.nside_sim)
            hp.write_map(str(paths["lens_mask"]), lens_mask, dtype=np.float64, overwrite=True)

            # Fiducial theory spectra from CLOE-JAX
            print("[fiducial] Computing CLOE-JAX theory spectra...", flush=True)
            labels = [tuple(map(survey.label, p)) for p in survey.pairs]
            nz_dict = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
            cl, derived = cloe.predict_cl(
                survey.truth,
                labels,
                nz_dict,
                survey["lmax"],
                ia_z_pivot=survey["probe"]["ia_z_pivot"],
                magnification=survey["probe"]["magnification"],
                engine=survey["probe"]["engine"],
            )
            np.savez(paths["spectra"], cl=cl, **{k: float(v) for k, v in derived.items()})
            print(f"[fiducial] Input cosmology derived truth: {derived}", flush=True)

            print("[fiducial] Extracting catalogue masks and measured windows...", flush=True)
            masks_cat, bias, norm, shot = cv.catalogue_masks(
                survey, cat_fid["sources"], lens_mask
            )
            nmt_f = measure_3x2pt.fields(survey, cat_fid["sources"], cat_fid["lenses"], lens_mask)
            op_meas, _ = measure_3x2pt.windows(survey, nmt_f)
            del nmt_f, cat_fid

            np.savez(
                masks_tmp,
                **masks_cat,
                noise=np.array([bias[f] for f in survey.fields]),
                norm=np.array([norm[p] for p in survey.pairs]),
                shot=json.dumps(shot),
            )
            np.savez(op_meas_tmp, op_meas=op_meas)
        else:
            print("[fiducial] Reusing cached fiducial masks & theory spectra.", flush=True)
            survey = Survey.load(paths["recipe"])
            cl = np.load(paths["spectra"])["cl"]

        import subprocess
        import sys

        gauss_path = fid_dir / "gauss_only.npz"
        if not gauss_path.exists():
            print(
                f"[fiducial] Computing Gaussian iNKA covariance (OMP={processes} for Couplings)...",
                flush=True,
            )
            env_g = dict(
                os.environ,
                OMP_NUM_THREADS=str(processes),
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nz_sim.run_sim",
                    "fiducial-gauss",
                    "--recipe",
                    str(paths["recipe"]),
                    "--masks",
                    str(masks_tmp),
                    "--spectra",
                    str(paths["spectra"]),
                    "--out",
                    str(gauss_path),
                    "--processes",
                    str(processes),
                ],
                env=env_g,
                check=True,
            )

        ssc_path = fid_dir / "ssc_only.npz"
        if not ssc_path.exists():
            print("[fiducial] Computing SSC covariance (OMP=1 fork-safe)...", flush=True)
            env_s = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nz_sim.run_sim",
                    "fiducial-ssc",
                    "--recipe",
                    str(paths["recipe"]),
                    "--gauss",
                    str(gauss_path),
                    "--out",
                    str(ssc_path),
                    "--processes",
                    str(min(processes, 24)),
                ],
                env=env_s,
                check=True,
            )

        g_data = dict(np.load(gauss_path))
        ssc = np.load(ssc_path)["ssc"]
        op_meas = np.load(op_meas_tmp)["op_meas"] if op_meas_tmp.exists() else g_data["op_cov"]
        cov_total = g_data["gauss"] + ssc
        np.savez(
            paths["cov"],
            gauss=g_data["gauss"],
            ssc=ssc,
            cov=cov_total,
            op_cov=g_data["op_cov"],
            op_meas=op_meas,
            norm=g_data["norm"],
            noise=g_data["noise"],
        )
        masks_tmp.unlink(missing_ok=True)
        op_meas_tmp.unlink(missing_ok=True)
        gauss_path.unlink(missing_ok=True)
        ssc_path.unlink(missing_ok=True)

        # Save noiseless fiducial SACC (exact theory-as-data check)
        bands_nl = np.einsum("pbl,pl->pb", op_meas, cl)
        meta = dict(
            origin="noiseless fiducial 3x2pt theory",
            covariance="catalogue-mask Gaussian iNKA + SSC",
            bandpowers="coupled",
        )
        s_nl = survey.sacc(bands_nl, op_meas, cov_total, meta)
        sacc_io.save(s_nl, paths["noiseless_sacc"], blind=blinding.NONE)

        # Fisher forecast widths for both 3x2pt and cosmic shear alone
        fisher_out = {}
        for tag, fams in (("3x2pt", FAMILIES_3X2PT), ("shear", FAMILIES_SHEAR)):
            fisher_out[tag] = compute_fisher(survey, s_nl, cfg.scale_cut, fams)
        paths["fisher_json"].write_text(json.dumps(fisher_out, indent=2))
        print(f"[fiducial] Fisher widths: {json.dumps(fisher_out)}", flush=True)

    return paths


def compute_fisher(
    survey: Survey,
    sacc_obj,
    cut_name: str,
    families: tuple[str, ...] = FAMILIES_3X2PT,
) -> dict[str, Any]:
    """Compute Fisher uncertainties on (sigma8, S8, Omega_m) using CLOE-JAX autodiff."""
    import jax
    import jax.numpy as jnp

    from sp_validation.cloe.probe import build_model

    priors = survey.priors
    model = build_model(
        survey.probe(),
        dict(survey["cuts"][cut_name], families=list(families)),
        sacc_obj,
        list(priors),
        dict(m_nu=survey["cosmology"]["m_nu"]),
    )
    theta = jnp.asarray([survey.truth[n] for n in model.names])
    jac = np.asarray(jax.jacfwd(model.model)(theta))
    # Verify theory-as-data chi2 on noiseless SACC
    chi2_truth = float(-2.0 * model.loglike(theta))

    def width(p):
        return p["scale"] if p["dist"] == "norm" else (p["max"] - p["min"]) / np.sqrt(12.0)

    prior = np.diag([width(priors[n]) ** -2 for n in model.names])
    cov = np.linalg.inv(jac.T @ model.icov @ jac + prior)
    d = np.asarray(jax.jacobian(model.derived)(theta))
    sd = np.sqrt(np.diag(d @ cov @ d.T))
    out = dict(zip(model.DERIVED, [float(v) for v in sd]))
    out["bands"] = int(len(model.data))
    out["chi2_at_truth"] = chi2_truth
    return out


def run_seed_pipeline(
    cfg: SimConfig,
    injection_name: str,
    seed: int,
    work_dir: str | Path,
    *,
    threads: int = 32,
    max_unknown_wz: int | None = 1_000_000,
) -> Path:
    """Run one (injection, seed) end to end:
    correlated lightcone -> catalogues -> SOM + clustering-z calibration ->
    NaMaster 3x2pt measurement -> SACCs (oracle, som, som_wz[, som_wz_flat]).

    Saves compact calibration diagnostics, n(z) tables, recipes, and SACCs under
    ``work_dir/runs/<injection_name>/seed_<seed:03d>/``.
    """
    t0 = time.time()
    inj = INJECTIONS[injection_name]
    work = Path(work_dir)
    fid = work / "fiducial"
    out_dir = work / "runs" / injection_name / f"seed_{seed:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_marker = out_dir / "measurement_done.json"
    if done_marker.exists():
        print(f"[{injection_name} seed={seed}] Already measured, skipping.", flush=True)
        return out_dir

    # Load seed-independent cache, fiducial covariance, and lens mask
    with np.load(fid / "shells_gls.npz") as d:
        cache = {k: d[k] for k in d.files}
    with np.load(fid / "fiducial_cov.npz") as d:
        cov_total = d["cov"]
    lens_mask = hp.read_map(str(fid / "lens_mask.fits"), dtype=np.float64)

    geom = build_geometry(cfg, inj)
    print(f"[{injection_name} seed={seed}] Generating correlated catalogues...", flush=True)
    cat = generate_correlated_catalogues(
        cfg, inj, geom, cache, seed=seed, nthreads=threads
    )
    print(
        f"[{injection_name} seed={seed}] Generated {cat['meta']['n_sources']:,} sources, "
        f"{cat['meta']['n_lenses']:,} lenses, {cat['meta']['n_desi']:,} DESI in {cat['meta']['wall_s']:.1f}s "
        f"(over={cat['meta']['over_counts']})",
        flush=True,
    )

    # Run joint SOM + clustering-z calibration on BOTH sources AND lenses
    print(f"[{injection_name} seed={seed}] Running SOM + DESI clustering-z calibration...", flush=True)
    cal = calibrate_all(
        cfg, cat, threads=threads, max_unknown_wz=max_unknown_wz, seed=seed * 100 + 7
    )
    z_grid = cal["z_grid"]

    # Save survey_tomo.json for this realization & all calibrated n(z) tables
    survey_json = out_dir / "survey_tomo.json"
    write_source_survey_json(survey_json, cat["sources"], geom, cfg.n_source_bins)

    nz_variants: dict[str, tuple[np.ndarray, np.ndarray, list[float], list[float]]] = {
        "oracle": (
            cal["nz_true_sources"],
            cal["nz_true_lenses"],
            [0.024] * cfg.n_source_bins,
            [0.008] * len(cfg.lens_bias),
        ),
        "som": (
            cal["som_sources"]["nz"],
            cal["som_lenses"]["nz"],
            [0.024] * cfg.n_source_bins,
            [0.008] * len(cfg.lens_bias),
        ),
        "som_wz": (
            cal["comb_sources"]["nz_comb"],
            cal["comb_lenses"]["nz_comb"],
            [
                float(max(0.012, min(0.028, s)))
                for s in cal["comb_sources"]["sigma_z_comb"]
            ],
            [
                float(max(0.006, min(0.015, s)))
                for s in cal["comb_lenses"]["sigma_z_comb"]
            ],
        ),
    }
    if injection_name == "inj3_bias_evolution":
        # Also test flat-alpha (unmodelled bias evolution) explicitly for Injection 3
        nz_variants["som_wz_flat"] = (
            cal["comb_sources"]["nz_comb_flat_alpha"],
            cal["comb_lenses"]["nz_comb_flat_alpha"],
            [0.015] * cfg.n_source_bins,
            [0.008] * len(cfg.lens_bias),
        )

    # Measure 3x2pt data vector ONCE using sp_validation.measure_3x2pt (exact NaMaster catalogue fields!)
    # Use oracle recipe to build Survey & measure (fields/bands/windows depend ONLY on positions, weights, shapes!)
    write_nz_table(out_dir / "nz_sources_oracle.txt", z_grid, nz_variants["oracle"][0])
    write_nz_table(out_dir / "nz_lenses_oracle.txt", z_grid, nz_variants["oracle"][1])
    recipe_base = cfg.build_survey_recipe(
        source_nz_path=out_dir / "nz_sources_oracle.txt",
        lens_nz_path=out_dir / "nz_lenses_oracle.txt",
        source_survey_path=survey_json,
        footprint_path=fid / "footprint.fits",
        lens_randoms_path=fid / "lens_randoms.npz",
        area_deg2=geom.area_deg2,
        lens_counts=cat["meta"]["lens_counts_per_bin"],
        region_weights=inj.apply_region_weights,
    )
    (out_dir / "recipe_oracle.yaml").write_text(yaml.safe_dump(recipe_base, sort_keys=False))
    survey_meas = Survey.load(out_dir / "recipe_oracle.yaml")

    print(f"[{injection_name} seed={seed}] Measuring 3x2pt pseudo-C_ell via measure_3x2pt...", flush=True)
    t_m = time.time()
    nmt_f = measure_3x2pt.fields(survey_meas, cat["sources"], cat["lenses"], lens_mask)
    op, norm = measure_3x2pt.windows(survey_meas, nmt_f)
    bands = measure_3x2pt.bands(survey_meas, nmt_f, norm)
    del nmt_f
    print(f"[{injection_name} seed={seed}] Measured 45 3x2pt spectra in {time.time() - t_m:.1f}s.", flush=True)

    # Save identical measured (bands, op, cov) paired with each calibrated n(z) variant
    for vname, (nz_s, nz_l, dz_l_sig, dz_g_sig) in nz_variants.items():
        p_s = out_dir / f"nz_sources_{vname}.txt"
        p_l = out_dir / f"nz_lenses_{vname}.txt"
        write_nz_table(p_s, z_grid, nz_s)
        write_nz_table(p_l, z_grid, nz_l)
        rec = cfg.build_survey_recipe(
            source_nz_path=p_s,
            lens_nz_path=p_l,
            source_survey_path=survey_json,
            footprint_path=fid / "footprint.fits",
            lens_randoms_path=fid / "lens_randoms.npz",
            area_deg2=geom.area_deg2,
            lens_counts=cat["meta"]["lens_counts_per_bin"],
            source_dz_sigma=dz_l_sig,
            lens_dz_sigma=dz_g_sig,
            region_weights=inj.apply_region_weights,
        )
        rec_path = out_dir / f"recipe_{vname}.yaml"
        rec_path.write_text(yaml.safe_dump(rec, sort_keys=False))
        sv = Survey.load(rec_path)
        meta = dict(
            origin=f"nz_sim {injection_name} seed={seed} variant={vname}",
            bandpowers="coupled",
            estimator="sp_validation.measure_3x2pt",
        )
        sacc_obj = sv.sacc(bands, op, cov_total, meta)
        sacc_io.save(sacc_obj, out_dir / f"vector_{vname}.sacc", blind=blinding.NONE)

    # Save compact calibration & clustering-z arrays + JSON summary
    np.savez(
        out_dir / "calibration_products.npz",
        z_grid=z_grid,
        nz_true_sources=cal["nz_true_sources"],
        nz_true_lenses=cal["nz_true_lenses"],
        nz_som_sources=cal["som_sources"]["nz"],
        nz_som_lenses=cal["som_lenses"]["nz"],
        nz_comb_sources=cal["comb_sources"]["nz_comb"],
        nz_comb_lenses=cal["comb_lenses"]["nz_comb"],
        nz_comb_flat_sources=cal["comb_sources"]["nz_comb_flat_alpha"],
        nz_comb_flat_lenses=cal["comb_lenses"]["nz_comb_flat_alpha"],
        wz_z_mid=cal["wz"]["z_mid"],
        wz_z_lo=cal["wz"]["z_lo"],
        wz_z_hi=cal["wz"]["z_hi"],
        wz_b_r=cal["wz"]["b_r"],
        wz_valid=cal["wz"]["valid"],
        bands=bands,
        **{f"wz_nb_{k}": v for k, v in cal["wz"]["nb"].items()},
        **{f"wz_err_{k}": np.sqrt(np.maximum(np.diag(v), 0.0)) for k, v in cal["wz"]["cov_nb"].items()},
    )
    (out_dir / "calibration_summary.json").write_text(json.dumps(cal["summary"], indent=2))

    # Release large catalogue memory explicitly
    del cat

    done_info = dict(
        injection=injection_name,
        seed=seed,
        variants=list(nz_variants.keys()),
        wall_s=float(time.time() - t0),
    )
    done_marker.write_text(json.dumps(done_info, indent=2))
    print(f"[{injection_name} seed={seed}] Pipeline measurement done in {done_info['wall_s']:.1f}s.", flush=True)
    return out_dir


def run_inference_chain(
    recipe_path: str | Path,
    sacc_path: str | Path,
    out_npz: str | Path,
    *,
    cut: str = "first",
    families: tuple[str, ...] = FAMILIES_3X2PT,
    n_live: int = 1500,
    n_eff: int = 3000,
    cores: int = 32,
    sampler_seed: int = 1,
    truth_spectra_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full CLOE-JAX + Nautilus nested sampling chain on a measured SACC.

    Also computes best-fit chi2 and exact posterior summaries for all sampled & derived params.
    """
    from cloerun._core.config import RunConfig
    from cloerun.chain import run_chain

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    if out_npz.exists():
        with np.load(out_npz) as d:
            return json.loads(str(d["summary"]))

    survey = Survey.load(recipe_path)
    priors = dict(survey.priors)
    # Apply exact per-bin delta_z prior widths if recorded in recipe
    per_bin = survey.recipe.get("per_bin_priors", {})
    for i, sc in enumerate(per_bin.get("delta_z_G", [])):
        if f"delta_z_G_{i}" in priors:
            priors[f"delta_z_G_{i}"] = {"dist": "norm", "loc": 0.0, "scale": float(sc)}
    for i, sc in enumerate(per_bin.get("delta_z_L", [])):
        if f"delta_z_L_{i}" in priors:
            priors[f"delta_z_L_{i}"] = {"dist": "norm", "loc": 0.0, "scale": float(sc)}

    tmp_root = os.environ.get("SLURM_TMPDIR") or str(out_npz.parent)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        tmp_p = Path(tmp)
        cfg_dict = dict(
            probe=survey.probe(),
            data=dict(sacc=str(Path(sacc_path).resolve()), expect_blind="none"),
            scale_cuts=dict(survey["cuts"][cut], families=list(families)),
            prune_parameters=True,
            fixed_parameters=dict(m_nu=survey["cosmology"]["m_nu"]),
            sampled_parameters=priors,
            derived_outputs=list(DERIVED),
            sampler=dict(
                kind="nautilus",
                settings=dict(
                    n_live=int(n_live),
                    n_batch=1000,
                    vectorized=True,
                    pool=[int(cores), min(int(cores), 32)],
                    seed=int(sampler_seed),
                    filepath=str(tmp_p / "nautilus.hdf5"),
                    resume=False,
                ),
                run_settings=dict(
                    n_eff=int(n_eff), discard_exploration=True, verbose=True
                ),
            ),
            output=dict(directory=str(tmp_p), name="chain"),
        )
        run_yaml = tmp_p / "run.yaml"
        run_yaml.write_text(yaml.safe_dump(json.loads(json.dumps(cfg_dict, default=float))))
        t0 = time.time()
        result = run_chain(RunConfig.from_yaml(str(run_yaml)))
        wall = time.time() - t0

    columns = list(result.columns)
    samples = np.asarray(result.samples)
    lw = samples[:, columns.index("logweight")]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    like_col = next(c for c in columns if c.startswith("loglike"))
    chi2_min = float(-2.0 * samples[:, columns.index(like_col)].max())
    # Raveri-Hu / Bayesian complexity check: 2 * Var_post(log L)
    ll_vals = samples[:, columns.index(like_col)]
    ll_mean = float(w @ ll_vals)
    p_d = float(2.0 * (w @ ((ll_vals - ll_mean) ** 2)))

    # Optional truth dict for instant pull tracking
    truth_dict: dict[str, float] = dict(survey.truth)
    if truth_spectra_path is not None and Path(truth_spectra_path).exists():
        with np.load(truth_spectra_path) as sp:
            for k in DERIVED:
                if k in sp.files:
                    truth_dict[k] = float(sp[k])

    summary: dict[str, Any] = dict(
        wall=float(wall),
        n_eff=float(1.0 / np.sum(w * w)),
        chi2_min=chi2_min,
        p_d=p_d,
        families=list(families),
        cut=cut,
        params={},
    )
    for col in columns:
        if col in ("logweight", "logprior") or col.startswith("loglike"):
            continue
        x = samples[:, columns.index(col)]
        m = float(w @ x)
        sd = float(np.sqrt(max(float(w @ ((x - m) ** 2)), 0.0)))
        order = np.argsort(x)
        cdf = np.cumsum(w[order]) - 0.5 * w[order]
        qs = [float(v) for v in np.interp(QUANTILES, cdf, x[order])]
        entry = dict(mean=m, sd=sd, quantiles=qs)
        if col in truth_dict:
            entry["truth"] = float(truth_dict[col])
            entry["pull"] = (m - float(truth_dict[col])) / sd if sd > 0 else 0.0
            entry["rank"] = float(w @ (x < float(truth_dict[col])))
        summary["params"][col] = entry

    # Also evaluate exact chi2 at truth (with free nuisances? record raw truth chi2 cleanly)
    np.savez(
        out_npz,
        samples=samples,
        columns=np.array(columns),
        wall=np.array(wall),
        summary=json.dumps(summary),
    )
    out_npz.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary
