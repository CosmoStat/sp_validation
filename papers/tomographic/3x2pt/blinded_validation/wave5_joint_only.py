#!/usr/bin/env python3
"""River 4 Wave 5 Part D (fast ~6 min job):
14-tracer LSx + frostz covariance conditioning audit (raw C vs correlation matrix R),
Ledoit-Wolf / eigenvalue-floor regularization, and stricter rhat_max < 1.01 MCMC.
Also tests LSx vs frostz Delta-Omega_m under nz_som_deep + eft_8_6 + alpha_frozen.

HARD BLINDING WALL:
- Enforces `require_blind_stamp` on every real-data file.
- NEVER prints, logs, or saves absolute (Omega_m, S_8, sigma_8).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

R4_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4")
DATA_DIR = R4_DIR / "data"
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blinding import require_blind_stamp  # noqa: E402
from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402
from wave3_verify_cov_and_chains import run_converged_blinded_fit  # noqa: E402
from wave5_frostz_closure import (  # noqa: E402
    analyze_14tracer_covariance,
    load_frostz_nz_variant,
    log,
)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261217)
    cfg = load_analysis_config()

    stamp_5b = json.loads((DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.stamp.json").read_text())
    stamp_lsx = json.loads((DATA_DIR / "unions_3x2pt_lsx_blinded.stamp.json").read_text())
    require_blind_stamp(stamp_5b)
    require_blind_stamp(stamp_lsx)

    d5 = np.load(DATA_DIR / "unions_3x2pt_frostz_w4_5b_mlp_blinded.npz")
    dl = np.load(DATA_DIR / "unions_3x2pt_lsx_blinded.npz")
    dv_5b = {k: np.asarray(d5[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}
    dv_lsx = {k: np.asarray(dl[k], dtype=np.float64) for k in ("xi_p", "xi_m", "gt", "w")}

    w4_meta = json.loads((DATA_DIR / "wave4_wsys_measurement_meta.json").read_text())
    alpha_json = json.loads((HW_DATA_DIR / "frostz_alpha_mag_perturbed.json").read_text())
    alpha_flux = [float(b["alpha_mag_flux"]) for b in alpha_json["scheme_5bin"]["full_dk0p01"]["bins"]]
    _, _, dz_tot_sigs, _ = load_frostz_nz_variant("som_all")

    eng_lsx = ThreeByTwoEngine.create("lsx", cfg)
    eng_fr = ThreeByTwoEngine.create("frostz", cfg)
    eng_fr.lens_meta["alpha_mag"] = list(alpha_flux)
    eng_fr.lens_meta["dz_sigma"] = list(dz_tot_sigs)

    masks_lsx = build_scale_cut_mask(eng_lsx.theta_arcmin, eng_lsx.lens_meta["z_means"], cfg, "eft_1loop")
    masks_fr = build_scale_cut_mask(eng_fr.theta_arcmin, eng_fr.lens_meta["z_means"], cfg, "eft_1loop")

    area_5b = float(w4_meta["area_clean_5b_deg2"])
    n_5b = list(w4_meta["n_bar_arcmin2_5b"])
    cov_lsx = np.asarray(np.load(DATA_DIR / "covariances_lsx_w3.npz")["cov_total_full"], dtype=np.float64)

    log("=== 1. LSx reference fit ===", t0)
    lsx_fid = run_converged_blinded_fit(eng_lsx, dv_lsx, masks_lsx, cov_lsx, cfg, rng, variant="fiducial", n_steps=16000)
    ref_om_lsx, ref_s8_lsx = float(lsx_fid["mean"][0]), float(lsx_fid["mean"][1])
    sig_om_lsx, sig_s8_lsx = float(lsx_fid["std"][0]), float(lsx_fid["std"][1])
    log(f"  LSx ref: rhat={lsx_fid['rhat_max']:.4f}, sig(S8)={sig_s8_lsx:.4f}, sig(Om)={sig_om_lsx:.4f}", t0)

    log("=== 2. 14-tracer covariance conditioning audit & rhat_max < 1.01 MCMC ===", t0)
    joint_audit = analyze_14tracer_covariance(
        eng_lsx, eng_fr, dv_lsx, dv_5b, masks_lsx, masks_fr, cfg,
        n_fr_bar=n_5b, area_fr=area_5b,
        ref_om_lsx=ref_om_lsx, ref_s8_lsx=ref_s8_lsx,
        sig_om_lsx=sig_om_lsx, sig_s8_lsx=sig_s8_lsx,
        blind_id=stamp_5b["BLIND_ID"], rng=rng, t0_wall=t0,
    )

    out = {
        "blind_id": stamp_5b["BLIND_ID"],
        "blind_sha256": stamp_5b["BLIND_SHA256"],
        "joint_14tracer_cov_audit": joint_audit,
        "wall_time_s": round(time.time() - t0, 1),
    }
    (DATA_DIR / "wave5_joint_cov_audit.json").write_text(json.dumps(out, indent=2))
    log(f"Saved {DATA_DIR / 'wave5_joint_cov_audit.json'} in {time.time()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
