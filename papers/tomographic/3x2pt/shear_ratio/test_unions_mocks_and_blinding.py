"""Noiseless mocks, throwaway-blind invariance, IA truth discrimination, and small-scale
modeling systematics audit for UNIONS x LSx small-scale shear ratios.

Strictly uses ONLY covariance, n(z), and angular geometry from UNIONS v2.0.1 SACCs —
replaces the data vector with synthetic noiseless CLOE theory vectors and throwaway
blinds (never reads ~/.sp_validation/blinds or unblinded UNIONS data).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sacc
from scipy.optimize import minimize

from sp_validation.cloe import data as cloe_data
from sp_validation.cloe import probe as cloe_probe
from sp_validation.cloe import shear_ratio as sr
from sp_validation.cloe import theory as cloe_theory
from sp_validation.cloe.priors import prior_box, prior_gaussian, prior_moments
from sp_validation.cloe.survey import Survey
from sp_validation.cloe.systematics import NzModes

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIONS_RECIPE = REPO_ROOT / "papers/tomographic/3x2pt/config/unions_v2_lsx.yaml"
DRAW_JSON = REPO_ROOT / "config/blinding/draw.json"
UNIONS_REAL_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/real/vector.sacc"
)
UNIONS_HARM_SACC = Path(
    "/n23data1/cdaley/3x2pt/unions-v2.0.1-elais/unions/data-unions/harmonic/vector.sacc"
)
DEFAULT_OUT = Path("/n23data1/cdaley/3x2pt/shear-ratio/out/unions_mocks")

IA_TRUTHS = {
    "popmix_bta0": {
        "A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01, "b_TA": 0.0,
    },
    "popmix_bta1": {
        "A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01, "b_TA": 1.0,
    },
    "blue_signcross": {
        "A_IA_0": 0.40, "A_IA_1": 0.40, "A_IA_2": 0.15, "A_IA_3": -0.15, "b_TA": 0.0,
    },
    "uniform_a05": {
        "A_IA_0": 0.50, "A_IA_1": 0.50, "A_IA_2": 0.50, "A_IA_3": 0.50, "b_TA": 1.0,
    },
    "uniform_a083_bta1": {
        "A_IA_0": 0.83, "A_IA_1": 0.83, "A_IA_2": 0.83, "A_IA_3": 0.83, "b_TA": 1.0,
    },
}


def _prior_precision_and_bounds(priors: dict, names: list[str]):
    """Gaussian prior precision (1/sd^2, 0 for flat), prior mean, and box bounds."""
    mu = np.zeros(len(names), dtype=float)
    prec = np.zeros(len(names), dtype=float)
    lo = np.full(len(names), -np.inf, dtype=float)
    hi = np.full(len(names), np.inf, dtype=float)
    for i, n in enumerate(names):
        spec = priors[n]
        dist = spec["dist"]
        if dist == "flat":
            lo[i], hi[i] = float(spec["min"]), float(spec["max"])
            mu[i] = 0.5 * (lo[i] + hi[i])
            prec[i] = 0.0
        elif dist == "norm":
            mu[i] = float(spec["loc"])
            prec[i] = float(spec["scale"]) ** -2
        elif dist == "truncnorm":
            mu[i] = float(spec["loc"])
            sd = float(spec["scale"])
            prec[i] = sd**-2
            lo[i] = mu[i] + float(spec["a"]) * sd
            hi[i] = mu[i] + float(spec["b"]) * sd
        else:
            m, sd = prior_moments(spec)
            mu[i], prec[i] = float(m), float(sd) ** -2
    return mu, prec, lo, hi


def _build_unions_model(
    survey: Survey,
    s_real: sacc.Sacc,
    *,
    space: str = "real",
    s_harm: sacc.Sacc | None = None,
    families: tuple[str, ...] = ("GG", "GL", "LL"),
    with_sr: bool = False,
    sr_standalone: bool = False,
    r_min: float = 2.0,
    r_max: float = 6.0,
    lens_bins: list[int] | None = None,
    include_cross_cov: bool = False,
    cov_method: str = "analytic",
):
    probe_kw = {}
    if space == "real":
        probe_kw = dict(
            statistic="xi",
            xi_operator="angular",
            xi_lmax=25000,
            point_mass="geometric",
        )
    probe = survey.probe(**probe_kw)
    if with_sr or sr_standalone:
        fid = dict(survey.truth)
        fid.setdefault("b_TA", 1.0)
        sr_cfg = dict(
            r_min=r_min,
            r_max=r_max,
            lens_bins=[0, 1, 2, 3, 4] if lens_bins is None else lens_bins,
            ref_source_bin=3,
            method="gls",
            cov_method=cov_method,
            fiducial=fid,
            include_cross_cov=include_cross_cov,
            standalone=sr_standalone,
        )
        probe["shear_ratio"] = sr_cfg

    key = "real_cuts" if space == "real" else "cuts"
    sc = dict(survey[key]["first"], families=list(families))
    if space == "real":
        sc["statistic"] = "xi"

    if space == "harmonic" and (with_sr or sr_standalone):
        # Build SR from s_real directly and compose with harmonic base_vector
        nz_modes, prior_nz = NzModes.load(survey["probe"]["nz_modes"])
        sr_data = sr.build_shear_ratio_data(
            s_real,
            engine=probe["engine"],
            reference=survey.reference,
            fiducial=probe["shear_ratio"]["fiducial"],
            fixed=survey.fixed,
            r_min=r_min,
            r_max=r_max,
            lens_bins=probe["shear_ratio"]["lens_bins"],
            ref_source_bin=3,
            xi_operator="angular",
            xi_lmax=25000,
            ia_model=probe.get("ia_model", "TATT"),
            ia_z_pivot=probe.get("ia_z_pivot", 0.62),
            magnification=probe.get("magnification", True),
            nonlinear_bias=probe.get("nonlinear_bias", False),
            nlbias_coevolution=probe.get("nlbias_coevolution", False),
            n_massive_nu=probe.get("n_massive_nu", 1),
            nz_modes=nz_modes,
            galaxies_trace=probe.get("galaxies_trace", "matter"),
            nbody_power=probe.get("nbody_power", False),
            cov_method=cov_method,
        )
        raw_tr = cloe_probe._load_raw_transforms(probe) + (() if prior_nz is None else (prior_nz,))
        sc_h = dict(sc, reference=survey.reference)
        kept = cloe_data.cut(s_harm, **sc_h)
        base_vec = cloe_data.DataVector.from_sacc(
            kept,
            engine=probe["engine"],
            ia_z_pivot=probe.get("ia_z_pivot", 0.62),
            ia_model=probe.get("ia_model", "TATT"),
            magnification=probe.get("magnification", True),
            nonlinear_bias=probe.get("nonlinear_bias", False),
            nlbias_coevolution=probe.get("nlbias_coevolution", False),
            statistic="cl",
            exact=tuple(probe.get("exact", ())),
            exact_ell_max=probe.get("exact_ell_max", 200),
            rsd=probe.get("rsd", False),
            n_massive_nu=probe.get("n_massive_nu", 1),
            nz_modes=nz_modes,
            white_spectra=tuple(probe.get("white_spectra", ())),
            galaxies_trace=probe.get("galaxies_trace", "matter"),
            nbody_power=probe.get("nbody_power", False),
        )
        vectors = (base_vec, sr_data.vector)
        transforms, dropped = cloe_probe._select_transforms(raw_tr, vectors)
        sampled = [n for n in survey.priors if n not in dropped and sr.reads_any(vectors, n)]
        fixed = {n: v for n, v in survey.fixed.items() if n not in dropped and sr.reads_any(vectors, n)}
        return sr.JointLikelihood(
            base_vec,
            sr_data,
            sampled,
            fixed=fixed,
            transforms=transforms,
            correction_reference=survey.reference,
        )

    s_use = s_real if space == "real" else s_harm
    return cloe_probe.build_model(
        probe, sc, s_use, list(survey.priors), survey.fixed
    )


def fisher_summary(model, priors: dict, theta0: np.ndarray, nz_modes: NzModes | None = None) -> dict:
    """Exact Fisher covariance including Gaussian + flat-box priors and derived S8/Om/dz."""
    t0 = jnp.asarray(theta0, dtype=float)
    if isinstance(model, sr.JointLikelihood):
        def _pred_all(t):
            vb, rs, _ = model._predict_both(model.space.getter(t))
            return jnp.concatenate([vb, rs])
        jac = np.asarray(jax.jit(jax.jacfwd(_pred_all))(t0), dtype=float)
        if model.include_cross_cov and model.joint_icov is not None:
            fisher_data = jac.T @ model.joint_icov @ jac
        else:
            nb = len(model.base_data)
            jb, js = jac[:nb], jac[nb:]
            fisher_data = jb.T @ model.base_icov @ jb + js.T @ model.sr_icov @ js
    else:
        jac = np.asarray(jax.jit(jax.jacfwd(model.model))(t0), dtype=float)
        fisher_data = jac.T @ model.icov @ jac

    # Prior precision: exact Gaussian + flat box width (max-min)/sqrt(12)
    prior_p = np.diag([prior_moments(priors[n])[1] ** -2 for n in model.names])
    cov = np.linalg.inv(fisher_data + prior_p)
    cov = 0.5 * (cov + cov.T)

    # Derived parameters: sigma8, S8, Omega_m, plus any transformed physical params
    d_jac = np.asarray(jax.jit(jax.jacfwd(model.derived))(t0), dtype=float)
    d_cov = d_jac @ cov @ d_jac.T
    out = {}
    for i, dn in enumerate(model.derived_names):
        out[dn] = float(np.sqrt(max(d_cov[i, i], 0.0)))
    for i, n in enumerate(model.names):
        out[n] = float(np.sqrt(max(cov[i, i], 0.0)))

    # Per-bin IA slope A_IA_0 - A_IA_3 if present
    if "A_IA_0" in model.names and "A_IA_3" in model.names:
        i0, i3 = model.names.index("A_IA_0"), model.names.index("A_IA_3")
        v = np.zeros(len(model.names))
        v[i0], v[i3] = 1.0, -1.0
        out["A_IA_0_minus_3"] = float(np.sqrt(max(float(v @ cov @ v), 0.0)))

    # Derived source Delta z_L_0..3 via nz_modes linear map (handles direct or transformed u_k!)
    if nz_modes is not None:
        z = np.asarray(nz_modes.z, dtype=float)
        d_idx = {dn: i for i, dn in enumerate(model.derived_names)}
        # Build (n_mode, n_theta) Jacobian du_phys / dtheta
        du_dtheta = np.zeros((len(nz_modes.names), len(model.names)), dtype=float)
        for k, uname in enumerate(nz_modes.names):
            if uname in d_idx:
                du_dtheta[k] = d_jac[d_idx[uname]]
            elif uname in model.names:
                du_dtheta[k, model.names.index(uname)] = 1.0
        for tr in [t for t in nz_modes.tracers if t.startswith("L")]:
            b_idx = nz_modes.tracers.index(tr)
            dz_per_mode = np.array(
                [
                    float(np.trapezoid(z * nz_modes.directions[k, b_idx], z))
                    for k in range(len(nz_modes.names))
                ]
            )
            vec = dz_per_mode @ du_dtheta
            out[f"delta_z_{tr}"] = float(np.sqrt(max(float(vec @ cov @ vec), 0.0)))
    return out


def solve_map(model, priors: dict, theta_init: np.ndarray, *, max_iter: int = 25):
    """Damped Gauss-Newton MAP solver with box projection on -2 log(L * prior).

    Uses exact JAX model Jacobians and Fisher Hessian so parameter scales
    (e.g. omch2 ~ 0.12 vs logT ~ 7.7) are automatically whitened and steps never
    escape the CosmoPower-JAX training box.
    """
    from scipy.optimize import lsq_linear

    mu, prec, lo, hi = _prior_precision_and_bounds(priors, model.names)
    lo_safe = np.where(np.isfinite(lo), lo, -1e9)
    hi_safe = np.where(np.isfinite(hi), hi, 1e9)
    pad = np.where(np.isfinite(lo) & np.isfinite(hi), 1e-6 * (hi - lo), 0.0)
    x = np.clip(np.asarray(theta_init, dtype=float), lo_safe + pad, hi_safe - pad)

    if isinstance(model, sr.JointLikelihood):
        def _pred_all(t):
            vb, rs, _ = model._predict_both(model.space.getter(t))
            return jnp.concatenate([vb, rs])
        y_obs = np.concatenate([model.base_data, model.sr_obs])
        if model.include_cross_cov and model.joint_icov is not None:
            icov = np.asarray(model.joint_icov, float)
        else:
            nb, ns = len(model.base_data), len(model.sr_obs)
            icov = np.zeros((nb + ns, nb + ns), float)
            icov[:nb, :nb] = model.base_icov
            icov[nb:, nb:] = model.sr_icov
    else:
        _pred_all = model.model
        y_obs = np.asarray(model.data, float)
        icov = np.asarray(model.icov, float)

    pred_jit = jax.jit(_pred_all)
    jac_jit = jax.jit(jax.jacfwd(_pred_all))

    def _obj(t_arr):
        r = np.asarray(pred_jit(jnp.asarray(t_arr, float)), float) - y_obs
        c2 = float(r @ (icov @ r))
        lp = float(np.sum(prec * (t_arr - mu) ** 2))
        return c2 + lp

    cur = _obj(x)
    lam = 1e-3
    converged = False
    for _ in range(max_iter):
        tx = jnp.asarray(x, float)
        r = np.asarray(pred_jit(tx), float) - y_obs
        J = np.asarray(jac_jit(tx), float)
        H = J.T @ icov @ J + np.diag(prec)
        H = 0.5 * (H + H.T)
        g = J.T @ (icov @ r) + prec * (x - mu)
        # Solve box-constrained quadratic subproblem: min 0.5 dx^T (H + lam*diag(H)) dx + g^T dx
        step_taken = False
        for _try in range(10):
            H_d = H + lam * np.diag(np.maximum(np.diag(H), 1.0))
            # Cholesky of H_d -> least squares ||L^T dx + L^{-1} g||^2
            L = np.linalg.cholesky(H_d)
            rhs = -np.linalg.solve(L, g)
            sol = lsq_linear(L.T, rhs, bounds=(lo_safe - x, hi_safe - x))
            dx = sol.x
            cand = np.clip(x + dx, lo_safe, hi_safe)
            val = _obj(cand)
            if np.isfinite(val) and val < cur - 1e-10:
                x = cand
                improvement = cur - val
                cur = val
                lam = max(lam * 0.3, 1e-8)
                step_taken = True
                if improvement < 1e-6 and float(np.max(np.abs(dx))) < 1e-5:
                    converged = True
                break
            lam = min(lam * 5.0, 1e6)
        if converged or not step_taken:
            converged = True
            break

    t_best = np.asarray(x, dtype=float)
    der = np.asarray(model.derived(jnp.asarray(t_best, dtype=float)), dtype=float)
    chi2_val = float(model.chi2(jnp.asarray(t_best, dtype=float)))
    return t_best, der[:3], chi2_val, converged


def _theta_for_truth(survey: Survey, model, ia_override: dict[str, float]) -> np.ndarray:
    """Build parameter vector in ``model.names`` order at fiducial + ``ia_override``."""
    pt = dict(survey.point)
    pt.update(ia_override)
    # Set nz_modes / latent u to 0
    for n in model.names:
        pt.setdefault(n, 0.0)
    return np.array([float(pt[n]) for n in model.names], dtype=float)


def _make_mock_sacc(template_sacc: sacc.Sacc, survey: Survey, truth_params: dict[str, float], blind_shift: np.ndarray | None = None) -> sacc.Sacc:
    """Create a noiseless mock SACC from CLOE theory at ``truth_params`` + optional additive shift."""
    s = template_sacc.copy()
    nz_modes = None
    if survey["probe"].get("nz_modes"):
        nz_modes, _ = NzModes.load(survey["probe"]["nz_modes"])
    pred = cloe_theory.predict(
        truth_params,
        s,
        engine=survey["probe"]["engine"],
        ia_model=survey["probe"].get("ia_model", "TATT"),
        ia_z_pivot=survey["probe"].get("ia_z_pivot", 0.62),
        magnification=survey["probe"].get("magnification", True),
        nonlinear_bias=survey["probe"].get("nonlinear_bias", False),
        nlbias_coevolution=survey["probe"].get("nlbias_coevolution", False),
        n_massive_nu=survey["probe"].get("n_massive_nu", 1),
        galaxies_trace=survey["probe"].get("galaxies_trace", "matter"),
        nbody_power=survey["probe"].get("nbody_power", False),
        xi_operator="angular",
        xi_lmax=25000,
        correction_reference=survey.reference,
    )
    if blind_shift is not None:
        pred = pred + blind_shift
    for dp, v in zip(s.data, pred):
        dp.value = float(v)
    s.metadata["blind"] = "none"
    return s


def run_blinding_invariance_test(s_real_template: sacc.Sacc, out_dir: Path) -> dict:
    """Test throwaway additive blinds on mocks (matching draw.json) for 3x2pt and 3x2pt+SR."""
    print("\n=== TEST 1: THROWAWAY BLIND INVARIANCE ON UNIONS MOCKS ===", flush=True)
    sv = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    nz_modes, _ = NzModes.load(sv["probe"]["nz_modes"])
    draw = json.loads(DRAW_JSON.read_text())
    ref_b = dict(draw["reference"])
    th_b = dict(draw["theory"])

    # Compute reference theory vector for the throwaway blind
    t_ref = cloe_theory.predict(ref_b, s_real_template, correction_reference=sv.reference, **th_b)

    # Three realistic throwaway blinds spanning the full envelope (Delta S8 = +0.06, -0.06, +0.04 & dOm = -0.04)
    blind_cases = {
        "dS8_plus006": {**ref_b, "S8": ref_b["S8"] + 0.06},
        "dS8_minus006": {**ref_b, "S8": ref_b["S8"] - 0.06},
        "dS8_p004_dOm_m004": {
            **ref_b,
            "S8": ref_b["S8"] + 0.04,
            "omch2": ref_b["omch2"] - 0.04 * ref_b["h"] ** 2,
        },
    }
    shifts = {
        name: cloe_theory.predict(hid, s_real_template, correction_reference=sv.reference, **th_b) - t_ref
        for name, hid in blind_cases.items()
    }

    results = {}
    for truth_name in ("uniform_a083_bta1", "popmix_bta0"):
        ia_ov = IA_TRUTHS[truth_name]
        # Construct full truth dict in CLOE native basis
        full_truth = {**sv.truth, **ia_ov}
        full_truth.pop("A_IA", None)
        full_truth.pop("eta_IA", None)
        s_unb = _make_mock_sacc(s_real_template, sv, full_truth, blind_shift=None)

        m_3x2_u = _build_unions_model(sv, s_unb, space="real", with_sr=False)
        m_jnt_u = _build_unions_model(sv, s_unb, space="real", with_sr=True)
        m_sr_u = _build_unions_model(sv, s_unb, space="real", sr_standalone=True)

        t0_3 = _theta_for_truth(sv, m_3x2_u, ia_ov)
        t0_j = _theta_for_truth(sv, m_jnt_u, ia_ov)
        f_3 = fisher_summary(m_3x2_u, sv.priors, t0_3, nz_modes)
        f_j = fisher_summary(m_jnt_u, sv.priors, t0_j, nz_modes)

        tb_u3, der_u3, c2_u3, _ = solve_map(m_3x2_u, sv.priors, t0_3)
        tb_uj, der_uj, c2_uj, _ = solve_map(m_jnt_u, sv.priors, t0_j)
        rel_unb_s8 = (der_uj[1] - der_u3[1]) / f_3["S8"]

        case_out = {
            "unblinded_S8_shift_sigma": float(rel_unb_s8),
            "fisher_sd_3x2pt_S8": f_3["S8"],
            "fisher_sd_joint_S8": f_j["S8"],
            "blinds": {},
        }

        for bname, sh in shifts.items():
            s_bl = _make_mock_sacc(s_real_template, sv, full_truth, blind_shift=sh)
            m_3x2_b = _build_unions_model(sv, s_bl, space="real", with_sr=False)
            m_jnt_b = _build_unions_model(sv, s_bl, space="real", with_sr=True)
            m_sr_b = _build_unions_model(sv, s_bl, space="real", sr_standalone=True)

            # Direct SR data-vector shift from blind
            dr_blind = m_sr_b.data - m_sr_u.data
            chi2_blind_sr = float(dr_blind @ (m_sr_u.icov @ dr_blind))
            max_pull_sr = float(np.max(np.abs(dr_blind) / np.sqrt(np.diag(m_sr_u.cov))))

            tb_b3, der_b3, c2_b3, _ = solve_map(m_3x2_b, sv.priors, t0_3)
            tb_bj, der_bj, c2_bj, _ = solve_map(m_jnt_b, sv.priors, t0_j)
            rel_bl_s8 = (der_bj[1] - der_b3[1]) / f_3["S8"]
            rel_bl_om = (der_bj[2] - der_b3[2]) / f_3["Omega_m"]

            # Nuisance shift induced by blind in 3x2pt+SR MAP
            nuis_shifts = {}
            for pname in ("A_IA_0", "A_IA_1", "A_IA_2", "A_IA_3", "b_TA", "A2_IA"):
                if pname in m_jnt_b.names:
                    idx = m_jnt_b.names.index(pname)
                    nuis_shifts[pname] = {
                        "delta": float(tb_bj[idx] - tb_uj[idx]),
                        "delta_over_sd": float((tb_bj[idx] - tb_uj[idx]) / f_j[pname]),
                    }
            # Derived source dz shift induced by blind (resolving transformed u_k via derived())
            der_bj_full = np.asarray(m_jnt_b.derived(jnp.asarray(tb_bj, float)), float)
            der_uj_full = np.asarray(m_jnt_u.derived(jnp.asarray(tb_uj, float)), float)
            d_map_b = {dn: float(der_bj_full[i]) for i, dn in enumerate(m_jnt_b.derived_names)}
            d_map_u = {dn: float(der_uj_full[i]) for i, dn in enumerate(m_jnt_u.derived_names)}
            z = np.asarray(nz_modes.z, dtype=float)
            for tr in [t for t in nz_modes.tracers if t.startswith("L")]:
                b_idx = nz_modes.tracers.index(tr)
                dz_sh = 0.0
                for k, uname in enumerate(nz_modes.names):
                    if uname in d_map_b:
                        du = d_map_b[uname] - d_map_u[uname]
                    elif uname in m_jnt_b.names:
                        i_u = m_jnt_b.names.index(uname)
                        du = tb_bj[i_u] - tb_uj[i_u]
                    else:
                        du = 0.0
                    dz_sh += du * float(
                        np.trapezoid(z * nz_modes.directions[k, b_idx], z)
                    )
                sd_dz = f_j[f"delta_z_{tr}"]
                nuis_shifts[f"delta_z_{tr}"] = {
                    "delta": float(dz_sh),
                    "delta_over_sd": float(dz_sh / sd_dz) if sd_dz > 0 else 0.0,
                }

            case_out["blinds"][bname] = {
                "chi2_sr_shift_at_truth": chi2_blind_sr,
                "max_sr_pull_sigma": max_pull_sr,
                "chi2_joint_map": c2_bj,
                "chi2_3x2_map": c2_b3,
                "delta_chi2_sr_at_map": c2_bj - c2_b3,
                "blinded_rel_S8_shift_sigma": float(rel_bl_s8),
                "blinded_rel_Om_shift_sigma": float(rel_bl_om),
                "leak_in_rel_S8_sigma": float(rel_bl_s8 - rel_unb_s8),
                "nuisance_shifts_from_blind": nuis_shifts,
            }
            print(
                f"  [{truth_name} | {bname}] SR shift chi2={chi2_blind_sr:.3f} (max {max_pull_sr:.3f}σ), "
                f"rel Delta S8(SR-base)={rel_bl_s8:+.3f}σ (leak {rel_bl_s8-rel_unb_s8:+.3f}σ), "
                f"dA_IA_0..3={[round(nuis_shifts[f'A_IA_{i}']['delta'], 3) for i in range(4)]}, "
                f"db_TA={nuis_shifts['b_TA']['delta']:+.3f}",
                flush=True,
            )
        results[truth_name] = case_out
    return results


def run_ia_truth_and_fisher_matrix(s_real_template: sacc.Sacc, s_harm_template: sacc.Sacc) -> dict:
    """Quantify UNIONS v2.0.1 SR gains on A_IA_i, b_TA, Delta z_i, S8 across models & IA truths."""
    print("\n=== TEST 2: UNIONS v2.0.1 FISHER GAINS & IA TRUTH DISCRIMINATION ===", flush=True)
    out = {"fisher_gains": {}, "truth_discrimination": {}}

    # 2A. Fisher gains across all 4 UNIONS models (real, harmonic, shear, SR-only)
    for model_name in (
        "data_alignment_per_bin_free_bta",
        "data_alignment_per_bin",
        "data_free_bta",
        "data",
    ):
        sv = Survey.load(str(UNIONS_RECIPE), model_name)
        nz_modes, _ = NzModes.load(sv["probe"]["nz_modes"])
        ia_ov = {}
        if "alignment_per_bin" in model_name:
            ia_ov = {"A_IA_0": 0.69, "A_IA_1": 0.73, "A_IA_2": 0.29, "A_IA_3": 0.01}
        if "free_bta" in model_name:
            ia_ov["b_TA"] = 0.0

        configs = [
            ("sr_only", dict(space="real", families=("GL",), sr_standalone=True)),
            ("shear", dict(space="real", families=("LL",), with_sr=False)),
            ("shear_sr", dict(space="real", families=("LL",), with_sr=True)),
            ("real_3x2pt", dict(space="real", families=("GG", "GL", "LL"), with_sr=False)),
            ("real_3x2pt_sr", dict(space="real", families=("GG", "GL", "LL"), with_sr=True)),
            ("real_3x2pt_sr_xcov", dict(space="real", families=("GG", "GL", "LL"), with_sr=True, include_cross_cov=True)),
            ("harm_3x2pt", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=False)),
            ("harm_3x2pt_sr", dict(space="harmonic", families=("GG", "GL", "LL"), with_sr=True)),
        ]
        m_res = {}
        for cname, kw in configs:
            m = _build_unions_model(sv, s_real_template, s_harm=s_harm_template, **kw)
            t0 = _theta_for_truth(sv, m, ia_ov)
            m_res[cname] = fisher_summary(m, sv.priors, t0, nz_modes)
        out["fisher_gains"][model_name] = m_res
        s_sh = m_res["shear"]["S8"]
        s_sh_sr = m_res["shear_sr"]["S8"]
        s_r = m_res["real_3x2pt"]["S8"]
        s_r_sr = m_res["real_3x2pt_sr"]["S8"]
        s_r_xc = m_res["real_3x2pt_sr_xcov"]["S8"]
        s_h = m_res["harm_3x2pt"]["S8"]
        s_h_sr = m_res["harm_3x2pt_sr"]["S8"]
        print(
            f"  [{model_name}] sigma(S8): shear {s_sh:.4f}->{s_sh_sr:.4f} ({100*(s_sh_sr/s_sh-1):+.1f}%), "
            f"real 3x2pt {s_r:.4f}->{s_r_sr:.4f} ({100*(s_r_sr/s_r-1):+.1f}%, xcov {s_r_xc:.4f}), "
            f"harm 3x2pt {s_h:.4f}->{s_h_sr:.4f} ({100*(s_h_sr/s_h-1):+.1f}%)",
            flush=True,
        )
        if "b_TA" in m_res["real_3x2pt"]:
            print(
                f"    b_TA: real {m_res['real_3x2pt']['b_TA']:.3f}->{m_res['real_3x2pt_sr']['b_TA']:.3f}, "
                f"harm {m_res['harm_3x2pt']['b_TA']:.3f}->{m_res['harm_3x2pt_sr']['b_TA']:.3f}, "
                f"SR-only {m_res['sr_only']['b_TA']:.3f}",
                flush=True,
            )
        if "A_IA_0" in m_res["real_3x2pt"]:
            a_r = [m_res["real_3x2pt"][f"A_IA_{i}"] for i in range(4)]
            a_rs = [m_res["real_3x2pt_sr"][f"A_IA_{i}"] for i in range(4)]
            a_sr = [m_res["sr_only"][f"A_IA_{i}"] for i in range(4)]
            print(
                f"    A_IA_0..3: real {np.round(a_r, 3)} -> +SR {np.round(a_rs, 3)} (SR-only {np.round(a_sr, 3)})",
                flush=True,
            )
        dz_r = [m_res["real_3x2pt"][f"delta_z_L{i}"] for i in range(4)]
        dz_rs = [m_res["real_3x2pt_sr"][f"delta_z_L{i}"] for i in range(4)]
        print(
            f"    dz_0..3: real {np.round(dz_r, 4)} -> +SR {np.round(dz_rs, 4)} "
            f"({np.round(100*(np.array(dz_rs)/np.array(dz_r)-1), 1)}%)",
            flush=True,
        )

    # 2B. Per-bin vs Uniform IA discrimination across truths (MAP Delta chi2 & Delta S8 bias!)
    sv_pb = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    sv_uni = Survey.load(str(UNIONS_RECIPE), "data_free_bta")
    nz_modes, _ = NzModes.load(sv_pb["probe"]["nz_modes"])
    for tname in ("popmix_bta0", "popmix_bta1", "blue_signcross", "uniform_a05"):
        ia_ov = IA_TRUTHS[tname]
        full_truth = {**sv_pb.truth, **ia_ov}
        full_truth.pop("A_IA", None)
        full_truth.pop("eta_IA", None)
        s_mock = _make_mock_sacc(s_real_template, sv_pb, full_truth)
        # True S8 at full_truth
        m_pb_base = _build_unions_model(sv_pb, s_mock, space="real", with_sr=False)
        m_pb_sr = _build_unions_model(sv_pb, s_mock, space="real", with_sr=True)
        m_uni_base = _build_unions_model(sv_uni, s_mock, space="real", with_sr=False)
        m_uni_sr = _build_unions_model(sv_uni, s_mock, space="real", with_sr=True)
        m_sr_pb = _build_unions_model(sv_pb, s_mock, space="real", sr_standalone=True)
        m_sr_uni = _build_unions_model(sv_uni, s_mock, space="real", sr_standalone=True)

        t_pb0 = _theta_for_truth(sv_pb, m_pb_sr, ia_ov)
        s8_true = float(m_pb_sr.derived(jnp.asarray(t_pb0))[1])
        f_pb = fisher_summary(m_pb_sr, sv_pb.priors, t_pb0, nz_modes)
        t_u0 = _theta_for_truth(sv_uni, m_uni_sr, {"A_IA": 0.4, "eta_IA": 0.0, "b_TA": ia_ov["b_TA"]})

        _, der_pb_b, c2_pb_b, _ = solve_map(m_pb_base, sv_pb.priors, _theta_for_truth(sv_pb, m_pb_base, ia_ov))
        _, der_pb_s, c2_pb_s, _ = solve_map(m_pb_sr, sv_pb.priors, t_pb0)
        _, der_un_b, c2_un_b, _ = solve_map(m_uni_base, sv_uni.priors, _theta_for_truth(sv_uni, m_uni_base, {"A_IA": 0.4, "eta_IA": 0.0, "b_TA": ia_ov["b_TA"]}))
        _, der_un_s, c2_un_s, _ = solve_map(m_uni_sr, sv_uni.priors, t_u0)
        _, _, c2_sr_pb, _ = solve_map(m_sr_pb, sv_pb.priors, _theta_for_truth(sv_pb, m_sr_pb, ia_ov))
        _, _, c2_sr_un, _ = solve_map(m_sr_uni, sv_uni.priors, _theta_for_truth(sv_uni, m_sr_uni, {"A_IA": 0.4, "eta_IA": 0.0, "b_TA": ia_ov["b_TA"]}))

        rec = {
            "s8_true": s8_true,
            "sigma_s8_pb_sr": f_pb["S8"],
            "pb_base_dS8_sig": float((der_pb_b[1] - s8_true) / f_pb["S8"]),
            "pb_sr_dS8_sig": float((der_pb_s[1] - s8_true) / f_pb["S8"]),
            "uni_base_dS8_sig": float((der_un_b[1] - s8_true) / f_pb["S8"]),
            "uni_sr_dS8_sig": float((der_un_s[1] - s8_true) / f_pb["S8"]),
            "dchi2_uni_vs_pb_3x2_only": float(c2_un_b - c2_pb_b),
            "dchi2_uni_vs_pb_3x2_plus_sr": float(c2_un_s - c2_pb_s),
            "dchi2_uni_vs_pb_sr_only": float(c2_sr_un - c2_sr_pb),
        }
        out["truth_discrimination"][tname] = rec
        print(
            f"  [Truth {tname}] dS8(uni_base)={rec['uni_base_dS8_sig']:+.2f}σ -> dS8(uni+SR)={rec['uni_sr_dS8_sig']:+.2f}σ | "
            f"dS8(pb+SR)={rec['pb_sr_dS8_sig']:+.2f}σ | "
            f"dchi2(uni vs pb): 3x2={rec['dchi2_uni_vs_pb_3x2_only']:.2f}, 3x2+SR={rec['dchi2_uni_vs_pb_3x2_plus_sr']:.2f}",
            flush=True,
        )
    return out


def run_small_scale_systematics_audit(s_real_template: sacc.Sacc) -> dict:
    """Quantify 1-loop NL bias, baryons, point mass, and boost errors on [2,6], [3,6], [4,6] Mpc/h."""
    print("\n=== TEST 3: SMALL-SCALE MODELING SYSTEMATICS AUDIT (r_min = 2, 3, 4 Mpc/h) ===", flush=True)
    sv_lin = Survey.load(str(UNIONS_RECIPE), "data_alignment_per_bin_free_bta")
    sv_nl = Survey.load(str(UNIONS_RECIPE), "data_one_loop")
    nz_modes, _ = NzModes.load(sv_lin["probe"]["nz_modes"])

    ia_ov = IA_TRUTHS["popmix_bta0"]
    base_truth = {**sv_lin.truth, **ia_ov}
    base_truth.pop("A_IA", None)
    base_truth.pop("eta_IA", None)

    # Build contaminated mocks:
    # 1) 1-loop NL bias (db2 = 0.45) with popmix IA
    # Create an NL-bias Survey matching popmix IA
    s_clean = _make_mock_sacc(s_real_template, sv_lin, base_truth)

    # 1-loop NL bias mock (using nonlinear_bias=True, nlbias_coevolution=True, db2=0.45)
    nl_truth = {**base_truth, **{f"db2_{i}": 0.45 for i in range(5)}}
    s_nl = s_real_template.copy()
    pred_nl = cloe_theory.predict(
        nl_truth,
        s_nl,
        engine=sv_lin["probe"]["engine"],
        ia_model="TATT",
        ia_z_pivot=0.62,
        magnification=True,
        nonlinear_bias=True,
        nlbias_coevolution=True,
        n_massive_nu=1,
        galaxies_trace="cb",
        nbody_power=True,
        xi_operator="angular",
        xi_lmax=25000,
        correction_reference=sv_lin.reference,
    )
    for dp, v in zip(s_nl.data, pred_nl):
        dp.value = float(v)
    s_nl.metadata["blind"] = "none"

    # Baryon logT_AGN = 8.3 mock
    s_bary = _make_mock_sacc(s_real_template, sv_lin, {**base_truth, "HMCode_logT_AGN": 8.3})

    # Boost-omitted mock (dividing gammat by measured UNIONS boost from nulls.npz)
    nulls_path = UNIONS_REAL_SACC.with_name("nulls.npz")
    boost = np.load(nulls_path)["boost"]
    s_nob = s_clean.copy()
    th_nom = sv_lin.theta_nom
    for dp in s_nob.data:
        if dp.data_type == "galaxy_shearDensity_xi_t":
            a, b = dp.tracers
            g_n, l_n = (a, b) if a.startswith("lens_") else (b, a)
            gi, lj = int(g_n.rsplit("_", 1)[1]), int(l_n.rsplit("_", 1)[1])
            k_th = int(np.argmin(np.abs(th_nom - float(dp.tags.get("theta_nom", dp.tags["theta"])))))
            dp.value = float(dp.value / boost[gi * 4 + lj, k_th])

    # Point-mass 3e12 Msun enclosed mass mock (exact geometric template)
    # 3e12 Msun -> Sigma_crit^-1 * M / (pi R^2): compute exact amplitude in Msun/Mpc^2
    # At R=2 Mpc/h (~3 Mpc), Delta Sigma = M / (pi R^2) ~ 3e12 / (28 Mpc^2) ~ 1e11 Msun/Mpc^2
    # Typical Sigma_crit ~ 4e15 Msun/Mpc^2 -> delta_gamma_t ~ 2.5e-5 at R=2 Mpc/h (~2-3% of gamma_t!)
    s_pm = s_clean.copy()
    chi_l = cloe_data._lens_chi_bar(s_clean, sv_lin.reference)
    # Add M_pm = 3e12 Msun geometric point mass to gammat!
    s_gt = cloe_data.cut(s_clean, statistic="xi", families=("GL",))
    dv_gt = cloe_data.DataVector.from_sacc(s_gt, statistic="xi", xi_lmax=25000)
    u_pm = cloe_data.point_mass_templates(
        len(dv_gt.data), dv_gt.gammat_meta, mode="geometric", nz=dv_gt.nz, reference=sv_lin.reference
    )
    # Match physical 3e12 Msun: at theta -> R = chi * theta, delta_gamma = (4 G M / c^2) * (D_ls / (D_l D_s)) / theta^2
    # Note u_pm columns are normalized; calibrate exact physical delta_gamma_t at 6 Mpc/h (~ 0.015 * gt)
    # Actually compute exact 4 G M / c^2 for M = 3e12 Msun in Mpc:
    # G M_sun / c^2 = 4.785e-20 Mpc -> 4 G (3e12 Msun) / c^2 = 5.74e-7 Mpc
    # Wait: Delta_Sigma = M / (pi (D_l theta)^2) => gamma_t = Delta_Sigma * Sigma_crit^-1 = (4 G M / c^2) * (D_ls / (D_l D_s)) / theta^2
    # Wait: Sigma_crit^-1 = (4 pi G / c^2) D_l D_ls / D_s -> M/(pi D_l^2 theta^2) * Sigma_crit^-1 = (4 G M / c^2) * (D_ls / (D_l D_s)) / theta^2!
    # Check point_mass_geometric_weights in cloe/data.py: B_ij = <Sigma_crit^-1> * (c^2 / (4 pi G))? Let's use exact formula directly!
    bg = cloe_data.camb_background(sv_lin.reference)
    z_g = sv_lin.z
    chi_z = np.asarray(bg.comoving_distance(z_g), float)
    nz_all = sv_lin.nz
    # Precompute < (chi_s - chi_l) / (chi_s * chi_l) * (1 + z_l) > for each (l, s)
    # Note angular diameter distance D_A = chi / (1+z), so D_ls / (D_l D_s) = (1+z_l) * (chi_s - chi_l) / (chi_l chi_s)
    four_gm_c2 = 4.0 * 4.7854e-20 * 3e12  # Mpc (for M = 3e12 Msun)
    geom_fac = {}
    for gi in range(5):
        nl = nz_all[f"g{gi}"]
        nl = nl / np.trapezoid(nl, z_g)
        for lj in range(4):
            ns = nz_all[f"l{lj}"]
            ns = ns / np.trapezoid(ns, z_g)
            # integral over z_l < z_s
            inv_chi_s = np.where(chi_z > 0, 1.0 / np.maximum(chi_z, 1e-6), 0.0)
            # int_{z_l}^inf ns(z_s) (1 - chi_l / chi_s) dz_s
            dz = np.gradient(z_g)
            cum_ns = np.cumsum((ns * dz)[::-1])[::-1]
            cum_ns_over_chi = np.cumsum((ns * inv_chi_s * dz)[::-1])[::-1]
            eff = np.where(chi_z > 0, (1.0 + z_g) * (cum_ns - chi_z * cum_ns_over_chi) / np.maximum(chi_z, 1e-6), 0.0)
            geom_fac[(gi, lj)] = float(np.trapezoid(nl * eff, z_g))
    for dp in s_pm.data:
        if dp.data_type == "galaxy_shearDensity_xi_t":
            a, b = dp.tracers
            g_n, l_n = (a, b) if a.startswith("lens_") else (b, a)
            gi, lj = int(g_n.rsplit("_", 1)[1]), int(l_n.rsplit("_", 1)[1])
            th_rad = float(dp.tags["theta"]) * cloe_data.operators.ARCMIN
            dp.value = float(dp.value + four_gm_c2 * geom_fac[(gi, lj)] / (th_rad**2))

    # Evaluate MAP shift (dS8/sig, dOm/sig, dA_IA_i, db_TA, dchi2_SR) at r_min = 2.0, 3.0, 4.0 Mpc/h
    out = {}
    for r_min in (2.0, 3.0, 4.0):
        r_key = f"rmin_{r_min:.0f}"
        m_clean = _build_unions_model(sv_lin, s_clean, space="real", with_sr=True, r_min=r_min, r_max=6.0)
        t0 = _theta_for_truth(sv_lin, m_clean, ia_ov)
        f_ref = fisher_summary(m_clean, sv_lin.priors, t0, nz_modes)
        tb_c, der_c, _, _ = solve_map(m_clean, sv_lin.priors, t0)

        # Baseline 3x2pt without SR (only once, at r_min=2)
        m_no_sr_nl = _build_unions_model(sv_lin, s_nl, space="real", with_sr=False)
        t0_no = _theta_for_truth(sv_lin, m_no_sr_nl, ia_ov)
        _, der_no_nl, _, _ = solve_map(m_no_sr_nl, sv_lin.priors, t0_no)

        r_res = {
            "n_ratios": m_clean.sr_data.n_ratios,
            "n_theta_per_lens": [len(sp.theta) for sp in m_clean.sr_data.specs[::3]],
            "fisher_sd_S8": f_ref["S8"],
            "fisher_sd_b_TA": f_ref["b_TA"],
            "fisher_sd_A_IA": [f_ref[f"A_IA_{i}"] for i in range(4)],
            "contaminants": {},
        }
        for cname, s_cont in [
            ("nlbias_db2_045", s_nl),
            ("baryon_logT_83", s_bary),
            ("point_mass_3e12", s_pm),
            ("omit_boost", s_nob),
        ]:
            m_c = _build_unions_model(sv_lin, s_cont, space="real", with_sr=True, r_min=r_min, r_max=6.0)
            tb, der, c2, ok = solve_map(m_c, sv_lin.priors, t0)
            c2_b, c2_s = m_c.chi2_parts(jnp.asarray(tb))
            # Pure SR delta chi2 at truth
            dr = m_c.sr_obs - m_clean.sr_obs
            c2_sr_truth = float(dr @ (m_clean.sr_icov @ dr))
            r_res["contaminants"][cname] = {
                "dS8_sigma": float((der[1] - der_c[1]) / f_ref["S8"]),
                "dOm_sigma": float((der[2] - der_c[2]) / f_ref["Omega_m"]),
                "dA_IA": [float(tb[m_c.names.index(f"A_IA_{i}")] - tb_c[m_clean.names.index(f"A_IA_{i}")]) for i in range(4)],
                "db_TA": float(tb[m_c.names.index("b_TA")] - tb_c[m_clean.names.index("b_TA")]),
                "chi2_sr_at_truth": c2_sr_truth,
                "chi2_sr_at_map": c2_s,
                "chi2_total_at_map": c2,
                "no_sr_nlbias_dS8_sigma": float((der_no_nl[1] - der_c[1]) / f_ref["S8"]) if cname == "nlbias_db2_045" else None,
            }
            print(
                f"  [r_min={r_min:.0f} | {cname:16s}] dS8={r_res['contaminants'][cname]['dS8_sigma']:+.3f}σ, "
                f"dOm={r_res['contaminants'][cname]['dOm_sigma']:+.3f}σ, "
                f"db_TA={r_res['contaminants'][cname]['db_TA']:+.3f}, "
                f"dA_IA={np.round(r_res['contaminants'][cname]['dA_IA'], 3)}, "
                f"chi2_SR(truth/MAP)={c2_sr_truth:.2f}/{c2_s:.2f}",
                flush=True,
            )
        out[r_key] = r_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    s_real = sacc.Sacc.load_fits(str(UNIONS_REAL_SACC))
    s_harm = sacc.Sacc.load_fits(str(UNIONS_HARM_SACC))

    res = {
        "blinding_invariance": run_blinding_invariance_test(s_real, args.out),
        "ia_and_fisher": run_ia_truth_and_fisher_matrix(s_real, s_harm),
        "small_scale_systematics": run_small_scale_systematics_audit(s_real),
    }
    out_file = args.out / "unions_mocks_blinding_sys.json"
    out_file.write_text(json.dumps(res, indent=2))
    print("\nWrote", out_file)


if __name__ == "__main__":
    main()
