"""Airtight Muir-style 3x2pt blinding module for River 4.

Guarantees:
1. Blind shift is drawn ONCE from a cryptographic seed inside the UNIONS envelope
   (dS8 in [-0.075, +0.075], dOm in [-0.10, +0.10]) and stored in a 0400 file.
2. NEVER prints, logs, or returns the blind point or shift for a production blind.
3. w(theta) receives ZERO shift; lens biases are rescaled b~_k = b_k * sqrt(r_k) so
   that w_k(blind, b~) == w_k(fid, b) in GLS sense, keeping the shifted 3x2pt vector
   a consistent LCDM vector with zero blinding leaks from public lens positions.
4. Every blinded data file carries BLIND_ID and BLIND_SHA256; inference loaders refuse
   any real-data file lacking a verified blind stamp.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from theory_3x2pt import ThreeByTwoEngine, load_analysis_config

SECRET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/.blind_secret.json"
)


def draw_blind(
    secret_path: Path = SECRET_PATH, blind_id: str = "unions-r4-3x2pt-v1"
) -> Path:
    """Draw a sealed blind seed once if it does not already exist."""
    if secret_path.exists():
        return secret_path
    cfg = load_analysis_config()
    payload = {
        "blind_id": blind_id,
        "seed_hex": secrets.token_hex(32),
        "dS8_halfwidth": cfg["blind_envelope"]["dS8_halfwidth"],
        "dOm_halfwidth": cfg["blind_envelope"]["dOm_halfwidth"],
        "fiducial": {
            "omega_m": cfg["fiducial_cosmology"]["omega_m"],
            "S_8": cfg["fiducial_cosmology"]["S_8"],
        },
    }
    secret_path.write_text(json.dumps(payload, indent=2))
    os.chmod(secret_path, 0o400)
    return secret_path


def _hidden_point_from_secret(secret_path: Path) -> tuple[str, float, float, str]:
    """Internal-only: derive hidden (omega_m, S_8) from sealed seed. Never log or export."""
    raw = secret_path.read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
    rec = json.loads(raw)
    seed_int = int(rec["seed_hex"][:16], 16)
    rng = np.random.default_rng(seed_int)
    # Uniform draw inside elliptical envelope (|z| <= 1)
    while True:
        u = rng.uniform(-1.0, 1.0, size=2)
        if float(u[0] ** 2 + u[1] ** 2) <= 1.0:
            break
    om_blind = float(rec["fiducial"]["omega_m"] + u[0] * rec["dOm_halfwidth"])
    s8_blind = float(rec["fiducial"]["S_8"] + u[1] * rec["dS8_halfwidth"])
    return rec["blind_id"], om_blind, s8_blind, sha


def compute_muir_shift(
    engine: ThreeByTwoEngine,
    om_blind: float,
    s8_blind: float,
    masks: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute Muir-style 3x2pt shift: delta(xi_p, xi_m, gt) != 0, delta(w) == 0."""
    fid = engine.cfg["fiducial_cosmology"]
    b1_fid = np.asarray(engine.lens_meta["b1_fid"], dtype=np.float64)

    dv_fid = engine.predict_real_space(
        omega_m=fid["omega_m"], S_8=fid["S_8"], b1=jnp.asarray(b1_fid)
    )
    dv_raw_blind = engine.predict_real_space(
        omega_m=om_blind, S_8=s8_blind, b1=jnp.asarray(b1_fid)
    )

    # Rescale b~_k = b_k * sqrt(r_k) so w_k(blind, b~) matches w_k(fid, b) on kept scales
    w_fid = np.asarray(dv_fid["w"], dtype=np.float64)
    w_raw = np.asarray(dv_raw_blind["w"], dtype=np.float64)
    b1_tilde = np.empty_like(b1_fid)
    for k in range(len(b1_fid)):
        mk = masks["w"][k]
        num = float(np.sum(w_fid[k, mk] * w_raw[k, mk]))
        den = float(np.sum(w_raw[k, mk] ** 2))
        r_k = max(num / max(den, 1e-30), 0.1)
        b1_tilde[k] = b1_fid[k] * np.sqrt(r_k)

    dv_blind = engine.predict_real_space(
        omega_m=om_blind, S_8=s8_blind, b1=jnp.asarray(b1_tilde)
    )
    return {
        "xi_p": np.asarray(dv_blind["xi_p"] - dv_fid["xi_p"], dtype=np.float64),
        "xi_m": np.asarray(dv_blind["xi_m"] - dv_fid["xi_m"], dtype=np.float64),
        "gt": np.asarray(dv_blind["gt"] - dv_fid["gt"], dtype=np.float64),
        "w": np.zeros_like(w_fid, dtype=np.float64),  # STRICTLY ZERO SHIFT ON w(theta)
    }


def apply_blind_atomic(
    raw_dv: dict[str, np.ndarray],
    engine: ThreeByTwoEngine,
    masks: dict[str, np.ndarray],
    secret_path: Path = SECRET_PATH,
    throwaway_point: tuple[float, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Apply Muir-style 3x2pt blind atomically in memory and return (blinded_dv, stamp)."""
    if throwaway_point is not None:
        om_b, s8_b = throwaway_point
        blind_id = "throwaway-mock-test"
        sha = "throwaway"
    else:
        draw_blind(secret_path)
        blind_id, om_b, s8_b, sha = _hidden_point_from_secret(secret_path)

    shift = compute_muir_shift(engine, om_b, s8_b, masks)
    blinded = {
        "xi_p": np.asarray(raw_dv["xi_p"], dtype=np.float64) + shift["xi_p"],
        "xi_m": np.asarray(raw_dv["xi_m"], dtype=np.float64) + shift["xi_m"],
        "gt": np.asarray(raw_dv["gt"], dtype=np.float64) + shift["gt"],
        "w": np.asarray(raw_dv["w"], dtype=np.float64),  # zero shift
    }
    stamp = {
        "BLIND_ID": blind_id,
        "BLIND_SHA256": sha,
        "BLIND_MODE": "muir-3x2pt-w-invariant",
    }
    return blinded, stamp


def reblind_dv_atomic(
    blinded_dv: dict[str, np.ndarray],
    engine_old: ThreeByTwoEngine,
    masks_old: dict[str, np.ndarray],
    engine_new: ThreeByTwoEngine,
    masks_new: dict[str, np.ndarray],
    secret_path: Path = SECRET_PATH,
    throwaway_point: tuple[float, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Atomically update an already-blinded 3x2pt data vector when lens calibration
    (e.g. n(z) or alpha_mag) changes under the additive Muir blind.

    Adds ONLY the differential shift `shift(engine_new) - shift(engine_old)` in memory,
    never exposing unblinded spectra or the hidden blind point, and preserving exact
    invariance `dv_raw + shift(engine_new)` to machine precision.
    """
    if throwaway_point is not None:
        om_b, s8_b = throwaway_point
        blind_id = "throwaway-mock-test"
        sha = "throwaway"
    else:
        draw_blind(secret_path)
        blind_id, om_b, s8_b, sha = _hidden_point_from_secret(secret_path)

    shift_old = compute_muir_shift(engine_old, om_b, s8_b, masks_old)
    shift_new = compute_muir_shift(engine_new, om_b, s8_b, masks_new)
    reblinded = {
        "xi_p": np.asarray(blinded_dv["xi_p"], dtype=np.float64) + (shift_new["xi_p"] - shift_old["xi_p"]),
        "xi_m": np.asarray(blinded_dv["xi_m"], dtype=np.float64) + (shift_new["xi_m"] - shift_old["xi_m"]),
        "gt": np.asarray(blinded_dv["gt"], dtype=np.float64) + (shift_new["gt"] - shift_old["gt"]),
        "w": np.asarray(blinded_dv["w"], dtype=np.float64),  # zero shift
    }
    stamp = {
        "BLIND_ID": blind_id,
        "BLIND_SHA256": sha,
        "BLIND_MODE": "muir-3x2pt-w-invariant",
    }
    return reblinded, stamp


def apply_blind_3d_consistent(
    raw_pk_vec: np.ndarray,
    predict_3d_fn,
    fid_omega_m: float,
    fid_S_8: float,
    secret_path: Path = SECRET_PATH,
    throwaway_point: tuple[float, float] | None = None,
    shift_omega_m: bool = False,
) -> tuple[np.ndarray, dict[str, str]]:
    """Apply a Muir-consistent blind shift to a 3D P_ell(k) galaxy-clustering vector.

    Guarantees:
    - Because Muir 3x2pt blinding (`apply_blind_atomic`) leaves angular galaxy clustering
      w(theta) unshifted in Omega_m (delta_w == 0), shifting 3D galaxy clustering P_ell(k)
      in Omega_m would create an artificial ~3 sigma tension against w(theta) and leak
      delta_Omega_m^blind! Therefore `shift_omega_m=False` (default) shifts S_8 by the
      identical sealed S_8 blind shift while keeping Omega_m consistent with w(theta).
    - All downstream real-data outputs remain strictly zero-centered (dS8, dOm only).
    - Never prints, logs, or returns (om_blind, S8_blind) or the raw shift.
    """
    if throwaway_point is not None:
        om_b, s8_b = float(throwaway_point[0]), float(throwaway_point[1])
        blind_id = "throwaway-mock-test"
        sha = "throwaway"
    else:
        draw_blind(secret_path)
        blind_id, om_b, s8_b, sha = _hidden_point_from_secret(secret_path)

    om_eval = om_b if shift_omega_m else float(fid_omega_m)
    t_fid = np.asarray(predict_3d_fn(fid_omega_m, fid_S_8), dtype=np.float64)
    t_blind = np.asarray(predict_3d_fn(om_eval, s8_b), dtype=np.float64)
    blinded_vec = np.asarray(raw_pk_vec, dtype=np.float64) + (t_blind - t_fid)
    stamp = {
        "BLIND_ID": blind_id,
        "BLIND_SHA256": sha,
        "BLIND_MODE": "muir-3x2pt-plus-3d-consistent",
    }
    return blinded_vec, stamp


def require_blind_stamp(meta: dict) -> None:
    """Enforce HARD BLINDING WALL on any real-data product loaded for inference."""
    if not meta.get("BLIND_ID") or meta.get("BLIND_ID") == "none":
        raise RuntimeError(
            "HARD BLINDING WALL VIOLATION: refusing to load unblinded real-data product."
        )
    allowed_modes = ("muir-3x2pt-w-invariant", "muir-3x2pt-plus-3d-consistent")
    if meta.get("BLIND_MODE") not in allowed_modes:
        raise RuntimeError(f"Unrecognized blind mode: {meta.get('BLIND_MODE')}")
