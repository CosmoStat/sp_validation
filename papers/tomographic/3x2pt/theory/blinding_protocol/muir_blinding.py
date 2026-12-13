"""Exact Muir et al. (2020) / DES-style 3x2pt data-vector blinding transformation.

Implements the UNIONS 3x2pt blinding contract with:
1. Cryptographic one-time blind draw (0400 secret record, SHA-256 stamp, zero
   printing/logging of hidden parameters on production blinds).
2. Two draw modes:
   - ``s8_only`` (recommended default for UNIONS 3x2pt): draws Delta S_8
     uniformly in [-dS8_halfwidth, +dS8_halfwidth] at fixed Omega_m, preserving
     exact subset consistency between cosmic shear, 2x2pt, and 3x2pt even when
     the true cosmology sits 2 sigma off the Planck 2018 reference.
   - ``s8_om_ellipsoid`` (full 2D Muir / DES / UNIONS v2 envelope): draws
     (Delta Omega_m, Delta S_8) uniformly inside the ellipse
     (dOm / dOm_halfwidth)^2 + (dS8 / dS8_halfwidth)^2 <= 1.
3. Exact galaxy-clustering invariance (Delta w(theta) == 0 / Delta C_ell^{gg} == 0):
   lens biases are rescaled b~_k = b_k * sqrt(r_k) in the GLS (C_{gg,k}^{-1})
   metric so w_k(theta_blind, b~_k) matches w_k(theta_ref, b_k) on kept scales,
   preventing public lens positions from leaking the blind while keeping the
   blinded 3x2pt vector a self-consistent LCDM data vector.
4. Optional w-anchored galaxy bias (``anchor_bias_to_data=True``): estimates the
   fiducial bias amplitude directly from the unshifted galaxy clustering block
   before computing the GGL shift, eliminating chi^2 leakage even when the
   assumed fiducial galaxy bias is off by 15-30%.
5. Exact null-test invariance: B-modes (BB, EB, xi_B, COSEBIs B_n), tangential
   cross-shear (gamma_x), PSF rho/tau statistics, boost factors, and split
   differences (half_A - half_B) receive identically zero shift.
6. Hard Blinding Wall enforcement: ``require_blind_stamp`` refuses unblinded
   real-data vectors or covariances re-evaluated at a blinded best-fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import secrets
from typing import Callable, Mapping, Sequence

import numpy as np

BLIND_SCHEMA_VERSION = "unions-3x2pt-muir-v2"
VALID_DRAW_MODES = ("s8_only", "s8_om_ellipsoid")


class BlindingWallError(RuntimeError):
    """Raised whenever a Hard Blinding Wall invariant is violated."""


@dataclass(frozen=True)
class BlindEnvelope:
    """Envelope specification for the UNIONS 3x2pt cosmology-shift blind."""

    omega_m_ref: float = 0.3153
    S_8_ref: float = 0.8315
    dS8_halfwidth: float = 0.075
    dOm_halfwidth: float = 0.10
    draw_mode: str = "s8_only"

    def __post_init__(self) -> None:
        if self.draw_mode not in VALID_DRAW_MODES:
            raise ValueError(
                f"draw_mode must be one of {VALID_DRAW_MODES}, got {self.draw_mode!r}"
            )
        if self.dS8_halfwidth <= 0.0 or self.dOm_halfwidth <= 0.0:
            raise ValueError("Envelope halfwidths must be strictly positive.")
        if self.omega_m_ref - self.dOm_halfwidth <= 0.08:
            raise ValueError("Envelope allows unphysically low Omega_m <= 0.08.")
        if self.S_8_ref - self.dS8_halfwidth <= 0.10:
            raise ValueError("Envelope allows unphysically low S_8 <= 0.10.")

    def ref_hash(self) -> str:
        payload = json.dumps(
            {
                "omega_m_ref": self.omega_m_ref,
                "S_8_ref": self.S_8_ref,
                "dS8_halfwidth": self.dS8_halfwidth,
                "dOm_halfwidth": self.dOm_halfwidth,
                "draw_mode": self.draw_mode,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class DataVector3x2pt:
    """Structured 3x2pt data vector carrying cosmological and null-test blocks."""

    gg: np.ndarray
    gl: np.ndarray
    ll: np.ndarray
    null_tests: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def flat(self) -> np.ndarray:
        return np.concatenate([self.gg, self.gl, self.ll])

    def copy(self) -> DataVector3x2pt:
        return DataVector3x2pt(
            gg=self.gg.copy(),
            gl=self.gl.copy(),
            ll=self.ll.copy(),
            null_tests={k: v.copy() for k, v in self.null_tests.items()},
            meta=dict(self.meta),
        )


def draw_blind_record(
    secret_path: Path,
    blind_id: str = "unions-3x2pt-v2",
    envelope: BlindEnvelope | None = None,
) -> Path:
    """Create a sealed 0400 blind seed record once if it does not already exist."""
    secret_path = Path(secret_path)
    if secret_path.exists():
        return secret_path
    env = envelope if envelope is not None else BlindEnvelope()
    payload = {
        "schema": BLIND_SCHEMA_VERSION,
        "blind_id": blind_id,
        "seed_hex": secrets.token_hex(32),
        "draw_mode": env.draw_mode,
        "dS8_halfwidth": env.dS8_halfwidth,
        "dOm_halfwidth": env.dOm_halfwidth,
        "fiducial": {
            "omega_m": env.omega_m_ref,
            "S_8": env.S_8_ref,
        },
        "ref_sha256": env.ref_hash(),
    }
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(secret_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400
    )
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
    return secret_path


def _derive_hidden_point(
    secret_path: Path,
    expected_envelope: BlindEnvelope | None = None,
) -> tuple[str, float, float, str, str]:
    """Internal-only: deterministically derive hidden (omega_m, S_8) from sealed seed.

    NEVER log, print, or serialize the returned cosmology for a production blind.
    """
    raw = Path(secret_path).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
    rec = json.loads(raw)
    if expected_envelope is not None and rec.get("ref_sha256") != expected_envelope.ref_hash():
        raise BlindingWallError(
            "HARD BLINDING WALL: existing blind record's fiducial/envelope hash "
            f"({rec.get('ref_sha256')!r}) does not match the requested BlindEnvelope "
            f"({expected_envelope.ref_hash()!r})."
        )
    seed_int = int(rec["seed_hex"], 16)
    rng = np.random.default_rng(seed_int)

    om_ref = float(rec["fiducial"]["omega_m"])
    s8_ref = float(rec["fiducial"]["S_8"])
    d_om = float(rec["dOm_halfwidth"])
    d_s8 = float(rec["dS8_halfwidth"])
    mode = str(rec["draw_mode"])

    if mode == "s8_only":
        u_s8 = float(rng.uniform(-1.0, 1.0))
        om_blind = om_ref
        s8_blind = s8_ref + u_s8 * d_s8
    elif mode == "s8_om_ellipsoid":
        while True:
            u = rng.uniform(-1.0, 1.0, size=2)
            if float(u[0] ** 2 + u[1] ** 2) <= 1.0:
                break
        om_blind = om_ref + float(u[0]) * d_om
        s8_blind = s8_ref + float(u[1]) * d_s8
    else:
        raise BlindingWallError(f"Unsupported draw_mode in blind record: {mode!r}")

    return str(rec["blind_id"]), om_blind, s8_blind, sha, mode


def _gls_amplitude_ratio(
    target: np.ndarray,
    model: np.ndarray,
    cov_block: np.ndarray | None = None,
) -> float:
    """GLS-optimal scalar ratio r minimizing (target - r*model)^T C^{-1} (target - r*model)."""
    if cov_block is None:
        num = float(np.dot(target, model))
        den = float(np.dot(model, model))
    else:
        cinv_m = np.linalg.solve(cov_block, model)
        num = float(np.dot(target, cinv_m))
        den = float(np.dot(model, cinv_m))
    if den <= 0.0:
        raise ValueError("Model block has zero norm in GLS ratio.")
    return max(num / den, 0.05)


def compute_muir_rescaled_bias(
    predict_fn: Callable[[float, float, Sequence[float]], Mapping[str, np.ndarray]],
    gg_bin_slices: Sequence[slice],
    bias_ref: Sequence[float],
    omega_m_ref: float,
    S_8_ref: float,
    omega_m_blind: float,
    S_8_blind: float,
    cov_gg: np.ndarray | None = None,
) -> np.ndarray:
    """Return Muir et al. (2020) GLS-rescaled lens biases b~_k matching gg(ref, b_ref)."""
    b_eff = np.asarray(bias_ref, dtype=np.float64).copy()
    if len(gg_bin_slices) != len(b_eff):
        raise ValueError(
            f"Length mismatch: len(gg_bin_slices)={len(gg_bin_slices)} != len(bias_ref)={len(b_eff)}"
        )
    gg_ref = np.asarray(predict_fn(omega_m_ref, S_8_ref, b_eff)["gg"], dtype=np.float64)
    gg_raw = np.asarray(predict_fn(omega_m_blind, S_8_blind, b_eff)["gg"], dtype=np.float64)

    b_tilde = np.empty_like(b_eff)
    for k, sl in enumerate(gg_bin_slices):
        cov_k = cov_gg[sl, sl] if cov_gg is not None else None
        r_k = _gls_amplitude_ratio(gg_ref[sl], gg_raw[sl], cov_k)
        b_tilde[k] = b_eff[k] * np.sqrt(r_k)
    return b_tilde


def compute_muir_shift(
    predict_fn: Callable[[float, float, Sequence[float]], Mapping[str, np.ndarray]],
    gg_bin_slices: Sequence[slice],
    bias_ref: Sequence[float],
    omega_m_ref: float,
    S_8_ref: float,
    omega_m_blind: float,
    S_8_blind: float,
    cov_gg: np.ndarray | None = None,
    observed_gg: np.ndarray | None = None,
    anchor_bias_to_data: bool = False,
    zero_gg_shift: bool = True,
) -> dict[str, np.ndarray]:
    """Compute exact Muir et al. (2020) 3x2pt additive shift.

    Parameters
    ----------
    predict_fn
        Callable ``(omega_m, S_8, bias) -> {"gg": ..., "gl": ..., "ll": ...}``.
    gg_bin_slices
        Slice of each lens bin inside the ``gg`` block.
    bias_ref
        Fiducial linear galaxy bias per lens bin.
    omega_m_ref, S_8_ref
        Reference cosmology parameters.
    omega_m_blind, S_8_blind
        Hidden blinded cosmology parameters.
    cov_gg
        Optional covariance matrix of the ``gg`` block for GLS bias rescaling.
    observed_gg
        Optional unblinded ``gg`` data vector used ONLY when
        ``anchor_bias_to_data=True`` to anchor the fiducial galaxy bias amplitude
        from the unshifted clustering measurement (zero cosmology leak).
    anchor_bias_to_data
        If True, rescale ``bias_ref`` to match ``observed_gg`` on kept scales
        before computing the GGL shift (eliminating bias-mismatch chi^2 leaks).
    zero_gg_shift
        If True (default), enforce ``Delta gg == 0`` identically. If False,
        include the small nonlinear shape adjustment ``gg(blind, b~) - gg(ref, b)``
        while matching amplitudes via GLS bias rescaling.

    Returns
    -------
    dict with keys ``"gg"``, ``"gl"``, and ``"ll"``.
    """
    b_eff = np.asarray(bias_ref, dtype=np.float64).copy()
    if len(gg_bin_slices) != len(b_eff):
        raise ValueError(
            f"Length mismatch: len(gg_bin_slices)={len(gg_bin_slices)} != len(bias_ref)={len(b_eff)}"
        )
    dv_ref_init = predict_fn(omega_m_ref, S_8_ref, b_eff)

    if anchor_bias_to_data:
        if observed_gg is None:
            raise ValueError("observed_gg is required when anchor_bias_to_data=True.")
        gg_ref0 = np.asarray(dv_ref_init["gg"], dtype=np.float64)
        gg_obs = np.asarray(observed_gg, dtype=np.float64)
        for k, sl in enumerate(gg_bin_slices):
            cov_k = cov_gg[sl, sl] if cov_gg is not None else None
            r_data = _gls_amplitude_ratio(gg_obs[sl], gg_ref0[sl], cov_k)
            b_eff[k] *= np.sqrt(r_data)
        dv_ref = predict_fn(omega_m_ref, S_8_ref, b_eff)
    else:
        dv_ref = dv_ref_init

    dv_raw_blind = predict_fn(omega_m_blind, S_8_blind, b_eff)
    gg_ref = np.asarray(dv_ref["gg"], dtype=np.float64)
    gg_raw = np.asarray(dv_raw_blind["gg"], dtype=np.float64)

    # Muir et al. (2020) exact GLS bias rescaling: b~_k = b_k * sqrt(r_k)
    b_tilde = np.empty_like(b_eff)
    for k, sl in enumerate(gg_bin_slices):
        cov_k = cov_gg[sl, sl] if cov_gg is not None else None
        r_k = _gls_amplitude_ratio(gg_ref[sl], gg_raw[sl], cov_k)
        b_tilde[k] = b_eff[k] * np.sqrt(r_k)

    dv_blind = predict_fn(omega_m_blind, S_8_blind, b_tilde)
    gg_shift = (
        np.zeros_like(gg_ref, dtype=np.float64)
        if zero_gg_shift
        else np.asarray(dv_blind["gg"] - dv_ref["gg"], dtype=np.float64)
    )
    return {
        "gg": gg_shift,
        "gl": np.asarray(dv_blind["gl"] - dv_ref["gl"], dtype=np.float64),
        "ll": np.asarray(dv_blind["ll"] - dv_ref["ll"], dtype=np.float64),
    }


def apply_blind_atomic(
    raw_dv: DataVector3x2pt,
    predict_fn: Callable[[float, float, Sequence[float]], Mapping[str, np.ndarray]],
    gg_bin_slices: Sequence[slice],
    bias_ref: Sequence[float],
    envelope: BlindEnvelope | None = None,
    cov_gg: np.ndarray | None = None,
    anchor_bias_to_data: bool = False,
    zero_gg_shift: bool = True,
    secret_path: Path | None = None,
    throwaway_point: tuple[float, float] | None = None,
) -> DataVector3x2pt:
    """Apply Muir-style 3x2pt blinding atomically in memory.

    Guarantees:
    - ``gg`` (galaxy clustering) receives identically zero shift.
    - Every entry in ``raw_dv.null_tests`` receives identically zero shift.
    - ``gl`` and ``ll`` receive the self-consistent Muir shift.
    - Returns a new stamped ``DataVector3x2pt`` carrying ``BLIND_ID``,
      ``BLIND_SHA256``, ``BLIND_MODE``, ``BLIND_SCHEMA``, and
      ``COV_POLICY = "frozen-at-reference"``.
    """
    env = envelope if envelope is not None else BlindEnvelope()
    if throwaway_point is not None:
        om_b, s8_b = float(throwaway_point[0]), float(throwaway_point[1])
        blind_id = "throwaway-validation"
        sha = "throwaway"
        mode = "throwaway"
    else:
        if secret_path is None:
            raise BlindingWallError(
                "Production blinding requires an explicit secret_path."
            )
        draw_blind_record(secret_path, envelope=env)
        blind_id, om_b, s8_b, sha, mode = _derive_hidden_point(
            secret_path, expected_envelope=env
        )

    shift = compute_muir_shift(
        predict_fn=predict_fn,
        gg_bin_slices=gg_bin_slices,
        bias_ref=bias_ref,
        omega_m_ref=env.omega_m_ref,
        S_8_ref=env.S_8_ref,
        omega_m_blind=om_b,
        S_8_blind=s8_b,
        cov_gg=cov_gg,
        observed_gg=raw_dv.gg if anchor_bias_to_data else None,
        anchor_bias_to_data=anchor_bias_to_data,
        zero_gg_shift=zero_gg_shift,
    )

    out = raw_dv.copy()
    out.gg = raw_dv.gg + shift["gg"]  # identically raw_dv.gg
    out.gl = raw_dv.gl + shift["gl"]
    out.ll = raw_dv.ll + shift["ll"]
    # Null tests (B-modes, gamma_x, PSF rho/tau, boosts) remain strictly unshifted
    out.meta.update(
        {
            "BLIND_SCHEMA": BLIND_SCHEMA_VERSION,
            "BLIND_ID": blind_id,
            "BLIND_SHA256": sha,
            "BLIND_MODE": f"muir-3x2pt-{mode}",
            "BLIND_ANCHORED": "true" if anchor_bias_to_data else "false",
            "COV_POLICY": "frozen-at-reference",
            "REF_COSMO_SHA256": env.ref_hash(),
        }
    )
    return out


def apply_shared_blind_to_split(
    half_a: DataVector3x2pt,
    half_b: DataVector3x2pt,
    predict_fn: Callable[[float, float, Sequence[float]], Mapping[str, np.ndarray]],
    gg_bin_slices: Sequence[slice],
    bias_ref: Sequence[float],
    envelope: BlindEnvelope | None = None,
    cov_gg: np.ndarray | None = None,
    anchor_gg: np.ndarray | None = None,
    zero_gg_shift: bool = True,
    secret_path: Path | None = None,
    throwaway_point: tuple[float, float] | None = None,
) -> tuple[DataVector3x2pt, DataVector3x2pt]:
    """Apply the identical blind shift to both halves of a data split.

    Computes the shift once (optionally anchored to a shared full-sample
    ``anchor_gg``) and adds the identical shift to both halves, guaranteeing
    that ``blind_a - blind_b == raw_a - raw_b`` to machine precision while
    keeping each individual half blinded.
    """
    env = envelope if envelope is not None else BlindEnvelope()
    if throwaway_point is not None:
        om_b, s8_b = float(throwaway_point[0]), float(throwaway_point[1])
        blind_id, sha, mode = "throwaway-validation", "throwaway", "throwaway"
    else:
        if secret_path is None:
            raise BlindingWallError(
                "Production blinding requires an explicit secret_path."
            )
        draw_blind_record(secret_path, envelope=env)
        blind_id, om_b, s8_b, sha, mode = _derive_hidden_point(
            secret_path, expected_envelope=env
        )

    shift = compute_muir_shift(
        predict_fn=predict_fn,
        gg_bin_slices=gg_bin_slices,
        bias_ref=bias_ref,
        omega_m_ref=env.omega_m_ref,
        S_8_ref=env.S_8_ref,
        omega_m_blind=om_b,
        S_8_blind=s8_b,
        cov_gg=cov_gg,
        observed_gg=anchor_gg,
        anchor_bias_to_data=anchor_gg is not None,
        zero_gg_shift=zero_gg_shift,
    )
    stamp = {
        "BLIND_SCHEMA": BLIND_SCHEMA_VERSION,
        "BLIND_ID": blind_id,
        "BLIND_SHA256": sha,
        "BLIND_MODE": f"muir-3x2pt-{mode}",
        "BLIND_ANCHORED": "true" if anchor_gg is not None else "false",
        "COV_POLICY": "frozen-at-reference",
        "REF_COSMO_SHA256": env.ref_hash(),
    }

    blind_a = half_a.copy()
    blind_a.gg = half_a.gg + shift["gg"]
    blind_a.gl = half_a.gl + shift["gl"]
    blind_a.ll = half_a.ll + shift["ll"]
    blind_a.meta.update(stamp)

    blind_b = half_b.copy()
    blind_b.gg = half_b.gg + shift["gg"]
    blind_b.gl = half_b.gl + shift["gl"]
    blind_b.ll = half_b.ll + shift["ll"]
    blind_b.meta.update(stamp)
    return blind_a, blind_b


def require_blind_stamp(
    meta: Mapping[str, str],
    expected_blind_id: str | None = None,
    allow_throwaway: bool = False,
) -> None:
    """Enforce the Hard Blinding Wall on any real-data product loaded for inference."""
    blind_id = meta.get("BLIND_ID", "")
    if not blind_id or blind_id.lower() == "none":
        raise BlindingWallError(
            "HARD BLINDING WALL: refusing to load unblinded real-data product."
        )
    if expected_blind_id is not None and blind_id != expected_blind_id:
        raise BlindingWallError(
            f"HARD BLINDING WALL: blind stamp mismatch ({blind_id!r} != {expected_blind_id!r})."
        )
    mode = meta.get("BLIND_MODE", "")
    if not mode.startswith("muir-3x2pt-"):
        raise BlindingWallError(
            f"HARD BLINDING WALL: unrecognized blind mode {mode!r}."
        )
    draw_mode = mode.removeprefix("muir-3x2pt-")
    if draw_mode == "throwaway" or blind_id == "throwaway-validation":
        if not allow_throwaway:
            raise BlindingWallError(
                "HARD BLINDING WALL: refusing throwaway blind in production inference."
            )
    elif draw_mode not in VALID_DRAW_MODES:
        raise BlindingWallError(
            f"HARD BLINDING WALL: unrecognized draw mode {draw_mode!r}."
        )
    if meta.get("COV_POLICY") != "frozen-at-reference":
        raise BlindingWallError(
            "HARD BLINDING WALL: covariance must stay 'frozen-at-reference' while blinded "
            "(re-evaluating covariance at blinded best-fit leaks Delta S_8 into chi^2)."
        )
