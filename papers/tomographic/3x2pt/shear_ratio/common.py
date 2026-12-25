"""Shared runners, posterior summaries, and blinding guards for small-scale SR studies."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sp_validation import blinding
from sp_validation.cloe.cosmology import Basis
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

COSMO_BLINDED_KEYS = frozenset(
    Basis.all_names()
    | {
        "S8",
        "Omega_m",
        "sigma8",
        "sigma_8",
        "Omega_c",
        "Omega_b",
        "A_s",
        "A_s_1e9",
        "w0",
        "wa",
        "m_nu",
    }
)


def weighted_stats(x: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Weighted mean, standard deviation, and 16/50/84% quantiles."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    mean = float(w @ x)
    sd = float(np.sqrt(max(float(w @ (x - mean) ** 2), 0.0)))
    order = np.argsort(x)
    xs, ws = x[order], w[order]
    cdf = np.cumsum(ws)
    q16, q50, q84 = np.interp([0.158655, 0.5, 0.841345], cdf, xs)
    return {
        "mean": mean,
        "sd": sd,
        "q16": float(q16),
        "median": float(q50),
        "q84": float(q84),
    }


def chain_weights(columns: list[str], samples: np.ndarray) -> np.ndarray:
    lw = samples[:, columns.index("logweight")]
    w = np.exp(lw - np.max(lw))
    return w / np.sum(w)


def derived_source_dz(
    columns: list[str],
    samples: np.ndarray,
    nz_modes_path: str | Path,
) -> dict[str, np.ndarray]:
    """Compute exact realized mean-redshift shifts ``delta_z_L_<i>`` from ``nz_modes``."""
    modes, prior = NzModes.load(str(nz_modes_path))
    z = np.asarray(modes.z, dtype=float)
    src_tracers = [t for t in modes.tracers if t.startswith("L")]
    col_map = {c: i for i, c in enumerate(columns)}

    # Resolve physical mode amplitudes from either direct columns (u_k) or latent
    # correlated-prior columns (u_k_u) mapped via prior.forward().
    resolved_phys: dict[str, np.ndarray] = {}
    if prior is not None and any(lat in col_map for lat in prior.latent):
        keep_idx = [i for i, lat in enumerate(prior.latent) if lat in col_map]
        sub_tr = prior if len(keep_idx) == len(prior.parameters) else prior.marginalize(keep_idx)
        u_lat = np.column_stack([samples[:, col_map[lat]] for lat in sub_tr.latent])
        x_phys = sub_tr.forward(u_lat)
        for j, pname in enumerate(sub_tr.parameters):
            resolved_phys[pname] = x_phys[:, j]

    amps = []
    for k, name in enumerate(modes.names):
        if name in resolved_phys:
            u = resolved_phys[name]
        elif name in col_map:
            u = samples[:, col_map[name]]
        else:
            amps.append(np.zeros(len(samples), dtype=float))
            continue
        if modes.gauss_grid is not None and modes.percentiles is not None:
            a = np.interp(u, modes.gauss_grid, modes.percentiles[k])
        else:
            a = u
        amps.append(a)
    amps_arr = np.asarray(amps, dtype=float)  # (n_mode, n_sample)

    out: dict[str, np.ndarray] = {}
    for tr in src_tracers:
        b_idx = modes.tracers.index(tr)
        dz_per_mode = np.array(
            [
                float(np.trapezoid(z * modes.directions[k, b_idx], z))
                for k in range(len(modes.names))
            ]
        )
        out[f"delta_z_{tr}"] = dz_per_mode @ amps_arr
    return out


def summarize_chain(
    npz_path: str | Path,
    *,
    nz_modes_path: str | Path | None = None,
    expect_blind: str = "none",
) -> dict[str, Any]:
    """Summarize a saved chain npz with strict blinding enforcement.

    When ``expect_blind != 'none'``, cosmological means/medians are omitted and only
    their standard deviations, nuisance posteriors, and goodness of fit are returned.
    """
    d = np.load(npz_path, allow_pickle=False)
    columns = [str(c) for c in d["columns"]]
    samples = np.asarray(d["samples"], dtype=float)
    blind = str(d["blind"])
    if expect_blind != "none" and blind == "none":
        raise ValueError(f"expected blinded chain ({expect_blind}), got unblinded")
    w = chain_weights(columns, samples)
    like_col = next(c for c in columns if c.startswith("loglike"))
    n_eff = float(1.0 / np.sum(w**2))
    chi2_min = float(-2.0 * np.max(samples[:, columns.index(like_col)]))
    is_blinded = blind != "none"

    params: dict[str, Any] = {}
    for i, c in enumerate(columns):
        if c in ("logweight", "logprior") or c.startswith("loglike"):
            continue
        st = weighted_stats(samples[:, i], w)
        if is_blinded and c in COSMO_BLINDED_KEYS:
            params[c] = {"sd": st["sd"]}
        else:
            params[c] = st

    if nz_modes_path is not None:
        dz_map = derived_source_dz(columns, samples, nz_modes_path)
        for k, vals in dz_map.items():
            params[k] = weighted_stats(vals, w)

    return {
        "blind": blind,
        "n_eff": n_eff,
        "chi2_min": chi2_min,
        "wall_s": float(d["wall"]) if "wall" in d else None,
        "params": params,
    }


def compare_chains_relative(
    base_npz: str | Path,
    sr_npz: str | Path,
    *,
    nz_modes_path: str | Path | None = None,
    keys: tuple[str, ...] = ("S8", "Omega_m", "sigma8"),
) -> dict[str, Any]:
    """Blind-safe relative comparison between matched baseline and +SR chains.

    Returns ``delta_in_sigma = (mean_sr - mean_base) / sd_base`` and
    ``sigma_ratio = sd_sr / sd_base`` without ever returning raw blinded cosmology.
    """
    db = np.load(base_npz, allow_pickle=False)
    ds = np.load(sr_npz, allow_pickle=False)
    if str(db["blind"]) != str(ds["blind"]):
        raise ValueError(f"blind mismatch: {db['blind']} vs {ds['blind']}")
    cb, sb = [str(c) for c in db["columns"]], np.asarray(db["samples"], float)
    cs, ss = [str(c) for c in ds["columns"]], np.asarray(ds["samples"], float)
    wb, ws = chain_weights(cb, sb), chain_weights(cs, ss)

    rel: dict[str, Any] = {"blind": str(db["blind"]), "cosmo_relative": {}, "nuisance": {}}
    for k in keys:
        if k in cb and k in cs:
            mb = weighted_stats(sb[:, cb.index(k)], wb)
            ms = weighted_stats(ss[:, cs.index(k)], ws)
            rel["cosmo_relative"][k] = {
                "delta_mean": ms["mean"] - mb["mean"],
                "delta_sigma": (ms["mean"] - mb["mean"]) / mb["sd"],
                "sd_base": mb["sd"],
                "sd_sr": ms["sd"],
                "sigma_ratio": ms["sd"] / mb["sd"],
                "pct_change": 100.0 * (ms["sd"] / mb["sd"] - 1.0),
            }

    # Nuisance parameters (always safe to compare fully)
    all_nuis = sorted(
        (set(cb) & set(cs))
        - COSMO_BLINDED_KEYS
        - {"logweight", "logprior", "loglike"}
    )
    for k in all_nuis:
        if k.startswith("loglike"):
            continue
        mb = weighted_stats(sb[:, cb.index(k)], wb)
        ms = weighted_stats(ss[:, cs.index(k)], ws)
        rel["nuisance"][k] = {
            "base": mb,
            "sr": ms,
            "sigma_ratio": ms["sd"] / mb["sd"] if mb["sd"] > 0 else np.nan,
            "pct_change": 100.0 * (ms["sd"] / mb["sd"] - 1.0) if mb["sd"] > 0 else np.nan,
        }
    if nz_modes_path is not None:
        dz_b = derived_source_dz(cb, sb, nz_modes_path)
        dz_s = derived_source_dz(cs, ss, nz_modes_path)
        for k in dz_b:
            mb = weighted_stats(dz_b[k], wb)
            ms = weighted_stats(dz_s[k], ws)
            rel["nuisance"][k] = {
                "base": mb,
                "sr": ms,
                "sigma_ratio": ms["sd"] / mb["sd"] if mb["sd"] > 0 else np.nan,
                "pct_change": 100.0 * (ms["sd"] / mb["sd"] - 1.0) if mb["sd"] > 0 else np.nan,
            }
    return rel


def build_cloerun_config(
    survey: Survey,
    sacc_path: str | Path,
    cut_name: str,
    families: list[str],
    out_dir: str | Path,
    *,
    space: str = "real",
    xi_operator: str = "angular",
    xi_lmax: int | None = None,
    point_mass: str | bool = "geometric",
    shear_ratio: dict[str, Any] | bool | None = None,
    extra_priors: dict[str, Any] | None = None,
    extra_fixed: dict[str, float] | None = None,
    n_live: int = 2000,
    n_eff: int = 4000,
    cores: int = 16,
    seed: int = 1,
    blind: str = "none",
) -> dict[str, Any]:
    """Assemble a complete ``cloerun`` YAML dict matching ``pipeline_3x2pt.chain``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_kw: dict[str, Any] = {}
    if space == "real":
        probe_kw["statistic"] = "xi"
        probe_kw["xi_operator"] = xi_operator
        if xi_lmax is not None:
            probe_kw["xi_lmax"] = int(xi_lmax)
        if point_mass:
            probe_kw["point_mass"] = point_mass
    probe = survey.probe(**probe_kw)
    if shear_ratio:
        probe["shear_ratio"] = shear_ratio

    key = "real_cuts" if space == "real" else "cuts"
    sc = dict(survey[key][cut_name], families=list(families))
    if space == "real":
        sc.setdefault("statistic", "xi")

    priors = dict(survey.priors)
    fixed = dict(survey.fixed)
    if extra_priors:
        for k, v in extra_priors.items():
            if v is None:
                priors.pop(k, None)
            else:
                priors[k] = v
                fixed.pop(k, None)
    if extra_fixed:
        for k, v in extra_fixed.items():
            fixed[k] = float(v)
            priors.pop(k, None)

    return {
        "probe": probe,
        "data": {
            "sacc": str(Path(sacc_path).resolve()),
            "expect_blind": str(blind),
        },
        "scale_cuts": sc,
        "prune_parameters": True,
        "fixed_parameters": fixed,
        "sampled_parameters": priors,
        "derived_outputs": ["sigma8", "S8", "Omega_m"],
        "sampler": {
            "kind": "nautilus",
            "settings": {
                "n_live": int(n_live),
                "n_batch": 1000,
                "vectorized": True,
                "pool": [int(cores), min(int(cores), 32)],
                "seed": int(seed),
                "filepath": str(out_dir / "nautilus.hdf5"),
                "resume": True,
            },
            "run_settings": {
                "n_eff": int(n_eff),
                "discard_exploration": True,
                "verbose": False,
            },
        },
        "output": {"directory": str(out_dir), "name": "chain"},
    }


def run_chain_if_needed(
    cfg: dict[str, Any],
    out_npz: str | Path,
    *,
    nz_modes_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run ``cloerun`` nautilus chain and save ``out_npz`` + blind-safe ``summary.json``."""
    from cloerun._core.config import RunConfig
    from cloerun.chain import run_chain

    out_npz = Path(out_npz)
    out_dir = out_npz.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_name = blinding.name_of(cfg["data"]["expect_blind"])
    summary_path = out_dir / "summary.json"

    if out_npz.exists() and not overwrite:
        if summary_path.exists():
            return json.loads(summary_path.read_text())
        summ = summarize_chain(
            out_npz, nz_modes_path=nz_modes_path, expect_blind=blind_name
        )
        summary_path.write_text(json.dumps(summ, indent=2))
        return summ

    cfg_path = out_dir / "run.yaml"
    cfg_path.write_text(yaml.safe_dump(json.loads(json.dumps(cfg, default=float))))
    t0 = time.time()
    result = run_chain(RunConfig.from_yaml(str(cfg_path)))
    wall = time.time() - t0
    np.savez(
        out_npz,
        samples=result.samples,
        columns=np.array(list(result.columns)),
        config=cfg_path.read_text(),
        wall=wall,
        blind=blind_name,
    )
    summ = summarize_chain(
        out_npz, nz_modes_path=nz_modes_path, expect_blind=blind_name
    )
    summary_path.write_text(json.dumps(summ, indent=2))
    return summ
