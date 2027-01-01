"""Spectrum-by-spectrum parity test for the 7-lens-bin 3x2pt theory vectors.

Compares:
  1. The CLOE-JAX code prediction from ``unions_full_area_lsx_m34.yaml``
  2. The paper draft's synthetic cache (``synthetic_7lens_3x2pt.npz``)
  3. The stored 7-lens linear model (``m34_flat_ia_flat_gas.npz``)

Strictly blind: operates exclusively on noiseless theory vectors and recipes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from sp_validation import cloe, recipe_3x2pt
from sp_validation.cloe.probe import build_model
from sp_validation.cloe.survey import Survey

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE_M34 = REPO_ROOT / "papers/tomographic/3x2pt/config/unions_full_area_lsx_m34.yaml"

DEFAULT_DRAFT_NPZ = Path("/mnt/calum/work/paper_draft_7lens/cache/synthetic_7lens_3x2pt.npz")
DEFAULT_MODEL_NPZ = Path("/mnt/calum/work/far_lenses_bias_mismatch/models/m34_flat_ia_flat_gas.npz")
DEFAULT_NZ_DRAFT = Path("/mnt/calum/work/paper_draft_7lens/cache/nz_lenses_7bin.txt")
DEFAULT_NZ_MODEL = Path("/mnt/calum/work/far_lenses_bias_mismatch/inputs/nz_lenses_7bin.txt")

PERBIN_IA = {"A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01}


def compare_spectra(
    ref: dict[str, np.ndarray],
    other: dict[str, np.ndarray],
    kept: dict[str, np.ndarray],
    *,
    rtol: float = 0.01,
) -> dict[str, float]:
    """Return ``{pair: max_rel_dev}`` over kept bandpowers and raise if any exceeds ``rtol``."""
    devs: dict[str, float] = {}
    bad: list[tuple[str, float]] = []
    for pair, idx in kept.items():
        if pair not in ref or pair not in other:
            continue
        r = np.asarray(ref[pair])[idx]
        o = np.asarray(other[pair])[idx]
        ok = np.isfinite(r) & np.isfinite(o) & (np.abs(r) > 0)
        if not np.any(ok):
            continue
        max_dev = float(np.max(np.abs(o[ok] / r[ok] - 1.0)))
        devs[pair] = max_dev
        if max_dev > rtol:
            bad.append((pair, max_dev))
    if bad:
        bad.sort(key=lambda kv: kv[1], reverse=True)
        summary = ", ".join(f"{p}: {d * 100:.2f}%" for p, d in bad[:8])
        raise AssertionError(
            f"{len(bad)} kept spectra exceed rtol={rtol * 100:.2f}% (worst: {summary})"
        )
    return devs


def _load_m34_survey(nz_path: Path | None = None) -> Survey:
    recipe = recipe_3x2pt.load_recipe(
        RECIPE_M34,
        "full_area_m34",
        load_yaml=lambda p: yaml.safe_load(Path(p).read_text()),
        localise=None,
    )
    if nz_path is not None:
        recipe["lenses"]["nz"] = str(nz_path)
    else:
        # Standalone fallback for CI: 7 synthetic Gaussian lens n(z) bins
        recipe["lenses"].pop("nz", None)
        recipe["lenses"]["edges"] = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85]
        recipe["lenses"]["sigma_z"] = 0.02
        recipe["lenses"]["dndz_z0"] = 0.3
    recipe["probe"]["nz_modes"] = None
    sv = Survey(recipe)
    sv.__dict__["source_survey"] = [
        {"n_eff": 2.0, "sigma_e_per_component": 0.25} for _ in range(4)
    ]
    return sv


def _predict_bandpowers(
    sv: Survey,
    *,
    truth_overrides: dict[str, float] | None = None,
    nbody_power: bool = False,
) -> dict[str, np.ndarray]:
    lmax = int(sv["lmax"])
    B = np.asarray(sv.binning, float)
    truth = dict(sv.truth)
    truth["A2_IA"] = 0.0
    truth["eta2_IA"] = 0.0
    truth["b_TA"] = 0.0
    if truth_overrides:
        truth.update(truth_overrides)

    if not nbody_power:
        labels = [tuple(map(sv.label, p)) for p in sv.pairs]
        nz = {sv.label(f): (sv.z, n) for f, n in sv.nz.items()}
        cl, _ = cloe.predict_cl(
            truth,
            labels,
            nz,
            lmax,
            ia_z_pivot=sv["probe"]["ia_z_pivot"],
            ia_model=sv["probe"].get("ia_model", "TATT"),
            magnification=sv["probe"].get("magnification", True),
            nonlinear_bias=sv["probe"].get("nonlinear_bias", False),
            nlbias_coevolution=sv["probe"].get("nlbias_coevolution", False),
            exact=sv["probe"].get("exact", []),
            rsd=sv["probe"].get("rsd", False),
            galaxies_trace=sv["probe"].get("galaxies_trace", "cb"),
            engine=sv["probe"]["engine"],
        )
        bp = np.asarray(cl, float) @ B.T
        return {f"{a}:{b}": bp[i] for i, (a, b) in enumerate(sv.pairs)}

    # nbody_power=True route via build_model (matches LinearModel / Nautilus likelihood)
    n_p, n_b = len(sv.pairs), B.shape[0]
    ell_eff = B @ np.arange(lmax + 1)
    op = np.broadcast_to(B[None, :, :], (n_p, n_b, lmax + 1))
    sacc_obj = sv.sacc(np.ones((n_p, n_b)), op, cov=np.eye(n_p * n_b))
    probe = sv.probe()
    sc = dict(sv["cuts"]["per_bin"], statistic="cl")
    fixed = dict(sv.fixed)
    for k in sv.priors:
        fixed[k] = sv.point.get(k, 0.0)
    fixed["A2_IA"] = 0.0
    fixed["eta2_IA"] = 0.0
    fixed["b_TA"] = 0.0
    if truth_overrides:
        fixed.update(truth_overrides)
        if "A_IA_0" in truth_overrides:
            fixed.pop("A_IA", None)
            fixed.pop("eta_IA", None)
    fixed.setdefault("nbody_spread", 0.0)
    fixed.pop("logA", None)
    like = build_model(probe, sc, sacc_obj, ["logA"], fixed)
    vals = np.asarray(like.model(np.array([truth["logA"]])), float)

    out = {f"{a}:{b}": np.full(n_b, np.nan) for a, b in sv.pairs}
    for (key, ev), val in zip(like.vector.labels, vals):
        t1, t2 = key.split(":", 1)[1].split("x", 1)
        p = f"{t1.lower()}:{t2.lower()}"
        if p not in out:
            p = f"{t2.lower()}:{t1.lower()}"
        out[p][int(np.argmin(np.abs(ell_eff - float(ev))))] = float(val)
    return out


def test_spectrum_parity_catches_uniform_vs_perbin_ia():
    """Unit test (CI-safe): catches uniform A_IA=0.83 vs per-bin A_IA on M4xS4 and S1xS4."""
    sv = _load_m34_survey(nz_path=None)
    bp_uniform = _predict_bandpowers(sv, nbody_power=False)
    bp_perbin = _predict_bandpowers(sv, truth_overrides=PERBIN_IA, nbody_power=False)

    # Kept band indices 1..10 (ell ~ 20..250) on the diagnostic pairs
    kept = {"l0:l3": np.arange(1, 10), "g6:l3": np.arange(1, 8), "g5:g5": np.arange(1, 8)}

    # Identical vectors pass at 1e-12
    compare_spectra(bp_perbin, bp_perbin, kept, rtol=1e-12)

    # Uniform A_IA=0.83 vs per-bin A_IA is caught immediately (>10% on g6:l3 and l0:l3)
    with pytest.raises(AssertionError, match=r"g6:l3|l0:l3"):
        compare_spectra(bp_perbin, bp_uniform, kept, rtol=0.01)


def _artifact_paths():
    draft = Path(os.environ.get("DRAFT_7LENS_NPZ", DEFAULT_DRAFT_NPZ))
    model = Path(os.environ.get("STORED_7LENS_MODEL_NPZ", DEFAULT_MODEL_NPZ))
    nz_d = Path(os.environ.get("DRAFT_7LENS_NZ", DEFAULT_NZ_DRAFT))
    nz_m = Path(os.environ.get("MODEL_7LENS_NZ", DEFAULT_NZ_MODEL))
    return draft, model, nz_d, nz_m


@pytest.mark.skipif(
    not all(p.exists() for p in _artifact_paths()),
    reason="Local 7-lens draft cache and stored linear model not present",
)
def test_local_artifacts_reproduction_and_parity():
    """Verify exact reproduction of both cached artifacts and flag any drift between them."""
    draft_path, model_path, nz_d_path, nz_m_path = _artifact_paths()
    draft = np.load(draft_path, allow_pickle=True)
    model = np.load(model_path, allow_pickle=True)

    ell_eff = np.asarray(draft["ell_eff"], float)
    pair_labels = [str(x) for x in draft["pair_labels"]]
    kept_mask = np.asarray(draft["kept_mask"], bool)
    bp_draft = {p: np.asarray(draft["bp_theory"][i], float) for i, p in enumerate(pair_labels)}
    kept = {p: np.where(kept_mask[i])[0] for i, p in enumerate(pair_labels) if kept_mask[i].any()}

    bp_model = {p: np.full(len(ell_eff), np.nan) for p in pair_labels}
    for p_str, e_val, d_val in zip(model["pair_labels"], model["ell_vals"], model["d0"]):
        a, b = str(p_str).split("-")
        p = f"{a.lower()}:{b.lower()}"
        if p not in bp_model:
            p = f"{b.lower()}:{a.lower()}"
        bp_model[p][int(np.argmin(np.abs(ell_eff - float(e_val))))] = float(d_val)

    # 1. Exact code reproduction of the draft cache (uniform A_IA=0.83, nbody_power=False)
    sv_d = _load_m34_survey(nz_d_path)
    bp_code_draft = _predict_bandpowers(sv_d, nbody_power=False)
    compare_spectra(bp_draft, bp_code_draft, kept, rtol=1e-6)

    # 2. Exact code reproduction of the stored linear model (per-bin IA, old n(z), nbody_power=True)
    sv_m = _load_m34_survey(nz_m_path)
    bp_code_model = _predict_bandpowers(sv_m, truth_overrides=PERBIN_IA, nbody_power=True)
    compare_spectra(bp_model, bp_code_model, kept, rtol=1e-5)

    # 3. Spectrum-by-spectrum parity between draft, stored model, and headline code
    # (per-bin IA + recommended n(z) + nbody_power=True).
    bp_headline = _predict_bandpowers(sv_d, truth_overrides=PERBIN_IA, nbody_power=True)
    with pytest.raises(AssertionError, match=r"g6:l3"):
        compare_spectra(bp_headline, bp_draft, kept, rtol=0.01)
    with pytest.raises(AssertionError, match=r"g5:g5"):
        compare_spectra(bp_headline, bp_model, kept, rtol=0.01)
