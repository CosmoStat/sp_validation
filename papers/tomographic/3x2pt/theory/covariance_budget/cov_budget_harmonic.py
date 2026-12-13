"""UNIONS 3x2pt harmonic-space covariance budget: Gaussian, SSC, cNG, and mask effects.

Run with an environment providing `pyccl` + `camb` (e.g. `unions_forecasts/.venv/bin/python`).
Requires `out/masks_wl.npz` produced by `masks_and_coupling.py`.

Quantifies for UNIONS v2 (4 source bins, 4,800 deg^2) x LSx v0.92 (5 lens bins, 4,099 deg^2):
  (1a) Impact of G-only vs G+SSC vs G+SSC+cNG on sigma(S_8), sigma(Omega_m), E[chi^2], and
       post-fit E[chi^2_min] across 3x2pt, 2x2pt (GG+GL), and cosmic shear (LL) for the
       `first`, `mid`, and `wide` scale cuts in `config/unions_v2_lsx.yaml`.
  (1b) Impact of survey-mask geometry & mode-coupling: naive f_sky vs curved-sky iNKA
       (equal-area circular cap vs UNIONS-like northern patchy footprint vs fragmented
       Swiss-cheese stress test) on both Gaussian covariance and SSC variance sigma_B^2(z).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyccl as ccl
from scipy.interpolate import CubicSpline
from unions_setup import (
    FIDUCIAL_COSMO,
    PRIOR_SIGMAS,
    build_tracers,
    fast_angular_cl,
    load_survey,
    make_bandpowers,
    make_cosmo,
    scale_cut_mask,
)


def compute_cl_matrix(
    cosmo: ccl.Cosmology, survey, ell: np.ndarray, params: dict | None = None
):
    """Return dict {(a, b): C_ell} for all unique field pairs (including crosses needed for cov)."""
    p = dict(FIDUCIAL_COSMO)
    if params is not None:
        p.update(params)
    tracers = build_tracers(cosmo, survey, p)
    fields = [f"g{i}" for i in range(survey.n_lens)] + [
        f"l{j}" for j in range(survey.n_source)
    ]
    cl_map: dict[tuple[str, str], np.ndarray] = {}
    for i, a in enumerate(fields):
        for j in range(i, len(fields)):
            b = fields[j]
            cl = fast_angular_cl(cosmo, tracers[a], tracers[b], ell)
            # Apply multiplicative shear bias m_j to source legs
            m_fac = 1.0
            if a[0] == "l":
                m_fac *= 1.0 + p.get(f"m_{int(a[1:])}", 0.0)
            if b[0] == "l":
                m_fac *= 1.0 + p.get(f"m_{int(b[1:])}", 0.0)
            cl = cl * m_fac
            cl_map[(a, b)] = cl
            cl_map[(b, a)] = cl
    return cl_map


def compute_active_vector(
    cosmo: ccl.Cosmology,
    survey,
    ell: np.ndarray,
    B: np.ndarray,
    params: dict | None = None,
) -> np.ndarray:
    """Compute binned 3x2pt data vector (n_pairs * n_bands,) for active pairs."""
    p = dict(FIDUCIAL_COSMO)
    if params is not None:
        p.update(params)
    tracers = build_tracers(cosmo, survey, p)
    out = []
    for a, b in survey.pairs:
        cl = fast_angular_cl(cosmo, tracers[a], tracers[b], ell)
        m_fac = 1.0
        if a[0] == "l":
            m_fac *= 1.0 + p.get(f"m_{int(a[1:])}", 0.0)
        if b[0] == "l":
            m_fac *= 1.0 + p.get(f"m_{int(b[1:])}", 0.0)
        out.append(B @ (cl * m_fac))
    return np.concatenate(out)


def compute_jacobian(
    survey, ell: np.ndarray, B: np.ndarray, include_baryons: bool = False
):
    """Compute Jacobian d(data)/d(theta) and derived Jacobian d(S8, Om, s8)/d(theta)."""
    param_names = ["logA", "omch2", "ombh2", "h", "n_s"]
    if include_baryons:
        param_names.append("HMCode_logT_AGN")
    param_names += ["A_IA", "eta_IA"]
    param_names += [f"bias_{i}" for i in range(survey.n_lens)]
    param_names += [f"dz_G_{i}" for i in range(survey.n_lens)]
    param_names += [f"dz_L_{j}" for j in range(survey.n_source)]
    param_names += [f"m_{j}" for j in range(survey.n_source)]

    base_params = dict(FIDUCIAL_COSMO)
    for i in range(survey.n_lens):
        base_params[f"bias_{i}"] = float(survey.bias_lens[i])
        base_params[f"dz_G_{i}"] = 0.0
    for j in range(survey.n_source):
        base_params[f"dz_L_{j}"] = 0.0
        base_params[f"m_{j}"] = 0.0

    steps = {
        "logA": 0.02,
        "omch2": 0.002,
        "ombh2": 0.0005,
        "h": 0.01,
        "n_s": 0.01,
        "HMCode_logT_AGN": 0.10,
        "A_IA": 0.05,
        "eta_IA": 0.10,
    }
    for i in range(survey.n_lens):
        steps[f"dz_G_{i}"] = 0.002
    for j in range(survey.n_source):
        steps[f"dz_L_{j}"] = 0.004

    cosmo0 = make_cosmo(base_params)
    d0 = compute_active_vector(cosmo0, survey, ell, B, base_params)
    n_data = len(d0)
    n_par = len(param_names)
    J = np.zeros((n_data, n_par), dtype=float)
    D_der = np.zeros((3, n_par), dtype=float)  # rows: S8, Omega_m, sigma8

    n_bands = B.shape[0]
    cosmo_params = {"logA", "omch2", "ombh2", "h", "n_s", "HMCode_logT_AGN"}

    def derived(c: ccl.Cosmology) -> np.ndarray:
        s8 = float(ccl.sigma8(c))
        om = float(c["Omega_m"])
        S8 = s8 * np.sqrt(om / 0.3)
        return np.array([S8, om, s8])

    for idx, name in enumerate(param_names):
        if name.startswith("bias_"):
            bi = int(name.split("_")[1])
            b_val = base_params[name]
            for p_idx, (a, b) in enumerate(survey.pairs):
                sl = slice(p_idx * n_bands, (p_idx + 1) * n_bands)
                cnt = (a == f"g{bi}") + (b == f"g{bi}")
                if cnt:
                    J[sl, idx] = cnt * d0[sl] / b_val
        elif name.startswith("m_"):
            mj = int(name.split("_")[1])
            for p_idx, (a, b) in enumerate(survey.pairs):
                sl = slice(p_idx * n_bands, (p_idx + 1) * n_bands)
                cnt = (a == f"l{mj}") + (b == f"l{mj}")
                if cnt:
                    J[sl, idx] = cnt * d0[sl]
        else:
            h_step = steps[name]
            p_plus = dict(base_params, **{name: base_params[name] + h_step})
            p_minus = dict(base_params, **{name: base_params[name] - h_step})
            if name in cosmo_params:
                c_p = make_cosmo(p_plus)
                c_m = make_cosmo(p_minus)
                D_der[:, idx] = (derived(c_p) - derived(c_m)) / (2.0 * h_step)
            else:
                c_p = c_m = cosmo0
            d_p = compute_active_vector(c_p, survey, ell, B, p_plus)
            d_m = compute_active_vector(c_m, survey, ell, B, p_minus)
            J[:, idx] = (d_p - d_m) / (2.0 * h_step)

    # Prior precision diagonal
    prior_sig = []
    for name in param_names:
        if name.startswith("bias_"):
            prior_sig.append(PRIOR_SIGMAS["bias"])
        elif name.startswith("dz_G_"):
            prior_sig.append(PRIOR_SIGMAS["dz_G"])
        elif name.startswith("dz_L_"):
            prior_sig.append(PRIOR_SIGMAS["dz_L"])
        elif name.startswith("m_"):
            prior_sig.append(PRIOR_SIGMAS["m"])
        else:
            prior_sig.append(PRIOR_SIGMAS[name])
    prior_prec = np.diag(1.0 / np.asarray(prior_sig) ** 2)

    return cosmo0, d0, J, D_der, prior_prec, param_names


def gaussian_cov_fsky(
    survey, cl_map: dict, ell: np.ndarray, edges: np.ndarray, B: np.ndarray
):
    """Naive f_sky (Knox formula) Gaussian covariance, diagonal in bandpower."""
    n_pairs = len(survey.pairs)
    n_bands = B.shape[0]
    # Binned signal + noise C_b^{xy}
    cb_tot: dict[tuple[str, str], np.ndarray] = {}
    for (a, b), cl in cl_map.items():
        noise = survey.noise_power(a) if a == b else 0.0
        cb_tot[(a, b)] = B @ (cl + noise)

    # Exact mode count per bandpower: sum_{l in b} (2l + 1)
    n_modes = np.array(
        [np.sum(2.0 * ell[edges[b] : edges[b + 1]] + 1.0) for b in range(n_bands)]
    )

    cov = np.zeros((n_pairs, n_bands, n_pairs, n_bands), dtype=float)
    f_l = survey.f_sky_source
    f_g = survey.f_sky_lens
    for i, (a, b) in enumerate(survey.pairs):
        for j in range(i, n_pairs):
            c, d = survey.pairs[j]
            # Overlap factor <W_a W_b W_c W_d> / (<W_a W_b><W_c W_d>):
            # Since W_g is subset of W_l:
            #   all l -> 1/f_l; (gg or gl) x ll -> f_g/(f_g f_l) = 1/f_l; (gg or gl) x (gg or gl) -> 1/f_g
            has_g_ab = (a[0] == "g") or (b[0] == "g")
            has_g_cd = (c[0] == "g") or (d[0] == "g")
            inv_fsky = (1.0 / f_g) if (has_g_ab and has_g_cd) else (1.0 / f_l)
            diag_vals = (
                (cb_tot[(a, c)] * cb_tot[(b, d)] + cb_tot[(a, d)] * cb_tot[(b, c)])
                * inv_fsky
                / n_modes
            )
            for b_idx in range(n_bands):
                cov[i, b_idx, j, b_idx] = diag_vals[b_idx]
                cov[j, b_idx, i, b_idx] = diag_vals[b_idx]
    return cov.reshape(n_pairs * n_bands, n_pairs * n_bands)


def gaussian_cov_inka(
    survey,
    cl_map: dict,
    edges: np.ndarray,
    B: np.ndarray,
    masks_data: dict,
    geom: str,
    decouple: bool = True,
):
    """Curved-sky iNKA Gaussian covariance using exact bandpower kernels Xi_{bb'}.

    When `decouple=True`, applies the exact band-to-band decoupling matrix M_{bb}^{-1}
    (where M_{bb}[b1, b2] = sum_{l in b2} op_band[b1, l] / f_sky) so the covariance lives
    in the same decoupled bandpower basis as `J`, `G_fsky`, `SSC`, and `cNG`.
    """
    n_pairs = len(survey.pairs)
    n_bands = B.shape[0]
    cb_tot: dict[tuple[str, str], np.ndarray] = {}
    for (a, b), cl in cl_map.items():
        noise = survey.noise_power(a) if a == b else 0.0
        cb_tot[(a, b)] = B @ (cl + noise)

    f_g = float(masks_data[f"{geom}__f_sky_g"])
    f_l = float(masks_data[f"{geom}__f_sky_l"])

    def mask_mean(x: str, y: str) -> float:
        return f_l if (x[0] == "l" and y[0] == "l") else f_g

    def win_key(x: str, y: str) -> str:
        return "".join(sorted((x[0], y[0])))

    def get_xi(u: str, v: str) -> np.ndarray:
        if u <= v:
            return masks_data[f"{geom}__xi_{u}_{v}"]
        return masks_data[f"{geom}__xi_{v}_{u}"]

    # Band-to-band decoupling matrices M_bb^{-1} for gg, gl, ll
    inv_mbb = {}
    for u in ("gg", "gl", "ll"):
        op_b = masks_data[f"{geom}__op_{u}"]  # (n_bands, lmax + 1)
        f_u = f_l if u == "ll" else f_g
        mbb = np.zeros((n_bands, n_bands), dtype=float)
        for b2 in range(n_bands):
            mbb[:, b2] = np.sum(op_b[:, edges[b2] : edges[b2 + 1]], axis=1) / f_u
        inv_mbb[u] = np.linalg.inv(mbb) if decouple else np.eye(n_bands)

    cov = np.zeros((n_pairs, n_bands, n_pairs, n_bands), dtype=float)
    for i, (a, b) in enumerate(survey.pairs):
        wab = mask_mean(a, b)
        t_ab = inv_mbb[win_key(a, b)]
        for j in range(i, n_pairs):
            c, d = survey.pairs[j]
            wcd = mask_mean(c, d)
            t_cd = inv_mbb[win_key(c, d)]
            xi_1 = get_xi(win_key(a, c), win_key(b, d))
            xi_2 = get_xi(win_key(a, d), win_key(b, c))
            u1, v1 = cb_tot[(a, c)], cb_tot[(b, d)]
            u2, v2 = cb_tot[(a, d)], cb_tot[(b, c)]
            block_coup = (
                0.5 * xi_1 * (np.outer(u1, v1) + np.outer(v1, u1))
                + 0.5 * xi_2 * (np.outer(u2, v2) + np.outer(v2, u2))
            ) / (wab * wcd)
            block = t_ab @ block_coup @ t_cd.T
            cov[i, :, j, :] = block
            cov[j, :, i, :] = block.T
    mat = cov.reshape(n_pairs * n_bands, n_pairs * n_bands)
    return 0.5 * (mat + mat.T)


def compute_ssc_and_cng(
    cosmo: ccl.Cosmology,
    survey,
    ell_eff: np.ndarray,
    masks_data: dict,
    geometries: tuple[str, ...] = ("cap", "patchy", "fragmented"),
):
    """Compute exact halo-model SSC (for each mask geometry) and cNG covariances."""
    # Unit-bias tracers for lenses (bias enters via response / trispectrum)
    z = survey.z
    pivot = FIDUCIAL_COSMO["ia_z_pivot"]
    ia_amp = (
        FIDUCIAL_COSMO["A_IA"] * ((1.0 + z) / (1.0 + pivot)) ** FIDUCIAL_COSMO["eta_IA"]
    )
    tracers = {}
    bias = {}
    for i in range(survey.n_lens):
        tracers[f"g{i}"] = ccl.NumberCountsTracer(
            cosmo, has_rsd=False, dndz=(z, survey.nz_lens[i]), bias=(z, np.ones_like(z))
        )
        bias[f"g{i}"] = float(survey.bias_lens[i])
    for j in range(survey.n_source):
        tracers[f"l{j}"] = ccl.WeakLensingTracer(
            cosmo, dndz=(z, survey.nz_source[j]), ia_bias=(z, ia_amp)
        )
        bias[f"l{j}"] = 1.0

    # Halo model setup (matches sp_validation/src/sp_validation/cloe/covariance.py)
    a_arr = np.linspace(1.0 / (1.0 + 4.0), 1.0, 28)
    lk = np.linspace(np.log(1e-4), np.log(50.0), 100)
    k = np.exp(lk)
    md = ccl.halos.MassDef200m
    hmc = ccl.halos.HMCalculator(
        mass_function=ccl.halos.MassFuncTinker08(mass_def=md),
        halo_bias=ccl.halos.HaloBiasTinker10(mass_def=md),
        mass_def=md,
    )
    prof = ccl.halos.HaloProfileNFW(
        mass_def=md,
        concentration=ccl.halos.ConcentrationDuffy08(mass_def=md),
        fourier_analytic=True,
    )
    pl = cosmo.get_linear_power()
    p2 = ccl.halos.Profile2pt()
    r0 = np.zeros((len(a_arr), len(k)))
    phm = np.zeros((len(a_arr), len(k)))
    for ia, a in enumerate(a_arr):
        norm = prof.get_normalization(cosmo, a, hmc=hmc) ** 2
        pk = pl(k, a)
        i1 = hmc.I_1_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        i0 = hmc.I_0_2(cosmo, k, a, prof, prof2=prof, prof_2pt=p2)
        r0[ia] = (47.0 / 21.0 - pl(k, a, derivative=True) / 3.0) * pk + i1 / norm
        phm[ia] = pk + i0 / norm

    def response(a_fld: str, b_fld: str) -> np.ndarray:
        counter = (a_fld[0] == "g") * bias[a_fld] + (b_fld[0] == "g") * bias[b_fld]
        return bias[a_fld] * bias[b_fld] * (r0 - counter * phm)

    # Precompute sigma_B^2(a) for each geometry and mask-pair (u, v)
    a_s2 = np.linspace(1.0 / (1.0 + 4.5), 1.0, 64)
    sigma2_all: dict[str, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]] = {}
    sigma2_summary: dict[str, dict[str, float]] = {}
    for geom in geometries:
        sigma2_all[geom] = {}
        sigma2_summary[geom] = {}
        for u in ("gg", "gl", "ll"):
            for v in ("gg", "gl", "ll"):
                wl = masks_data[f"{geom}__ssc_wl_{u}_{v}"]
                s2 = ccl.sigma2_B_from_mask(cosmo, a_s2, mask_wl=wl)
                sigma2_all[geom][(u, v)] = (a_s2, s2)
        # Record sigma_B^2 at z = 0.2, 0.5, 0.9 for ll and gg
        for tag, key in [
            ("ll", ("ll", "ll")),
            ("gg", ("gg", "gg")),
            ("gl_ll", ("gl", "ll")),
        ]:
            a_g, s2_g = sigma2_all[geom][key]
            for z_ref in (0.2, 0.5, 0.9):
                val = float(np.interp(1.0 / (1.0 + z_ref), a_g, s2_g))
                sigma2_summary[geom][f"{tag}_z{z_ref:.1f}"] = val

    # Multipole nodes for smooth SSC/cNG interpolation to the 40 bandpowers
    nodes = np.geomspace(10.0, 2000.0, 16)
    # Build spline interpolation matrix (n_bands, n_nodes) in l(l+1) space
    interp_mat = np.zeros((len(ell_eff), len(nodes)))
    for n in range(len(nodes)):
        sp = CubicSpline(np.log(nodes), np.eye(len(nodes))[n])
        interp_mat[:, n] = (
            sp(np.log(ell_eff))
            * (nodes[n] * (nodes[n] + 1.0))
            / (ell_eff * (ell_eff + 1.0))
        )

    def win_key(a_fld: str, b_fld: str) -> str:
        return "".join(sorted((a_fld[0], b_fld[0])))

    # Pre-build the 4 Tk3D objects once: response(a, b) = b_a b_b (r0 - counter_ab * phm)
    tk_rr = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=r0, pk2_arr=r0, is_logt=False)
    tk_rp = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=r0, pk2_arr=phm, is_logt=False)
    tk_pr = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=phm, pk2_arr=r0, is_logt=False)
    tk_pp = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=phm, pk2_arr=phm, is_logt=False)

    n_pairs = len(survey.pairs)
    n_bands = len(ell_eff)
    cov_ssc = {g: np.zeros((n_pairs, n_bands, n_pairs, n_bands)) for g in geometries}

    for i, (a, b) in enumerate(survey.pairs):
        c_ab = (a[0] == "g") * bias[a] + (b[0] == "g") * bias[b]
        u = win_key(a, b)
        for j in range(i, n_pairs):
            c, d = survey.pairs[j]
            c_cd = (c[0] == "g") * bias[c] + (d[0] == "g") * bias[d]
            v = win_key(c, d)
            b_prod = bias[a] * bias[b] * bias[c] * bias[d]
            for geom in geometries:
                s2 = sigma2_all[geom][(u, v)]
                mat_nodes = ccl.angular_cl_cov_SSC(
                    cosmo,
                    tracers[a],
                    tracers[b],
                    tracer3=tracers[c],
                    tracer4=tracers[d],
                    ell=nodes,
                    t_of_kk_a=tk_rr,
                    sigma2_B=s2,
                    integration_method="spline",
                ).T
                if c_cd != 0.0:
                    mat_nodes = (
                        mat_nodes
                        - c_cd
                        * ccl.angular_cl_cov_SSC(
                            cosmo,
                            tracers[a],
                            tracers[b],
                            tracer3=tracers[c],
                            tracer4=tracers[d],
                            ell=nodes,
                            t_of_kk_a=tk_rp,
                            sigma2_B=s2,
                            integration_method="spline",
                        ).T
                    )
                if c_ab != 0.0:
                    mat_nodes = (
                        mat_nodes
                        - c_ab
                        * ccl.angular_cl_cov_SSC(
                            cosmo,
                            tracers[a],
                            tracers[b],
                            tracer3=tracers[c],
                            tracer4=tracers[d],
                            ell=nodes,
                            t_of_kk_a=tk_pr,
                            sigma2_B=s2,
                            integration_method="spline",
                        ).T
                    )
                if c_ab != 0.0 and c_cd != 0.0:
                    mat_nodes = (
                        mat_nodes
                        + (c_ab * c_cd)
                        * ccl.angular_cl_cov_SSC(
                            cosmo,
                            tracers[a],
                            tracers[b],
                            tracer3=tracers[c],
                            tracer4=tracers[d],
                            ell=nodes,
                            t_of_kk_a=tk_pp,
                            sigma2_B=s2,
                            integration_method="spline",
                        ).T
                    )
                block = b_prod * (interp_mat @ mat_nodes @ interp_mat.T)
                cov_ssc[geom][i, :, j, :] = block
                cov_ssc[geom][j, :, i, :] = block.T

    cov_ssc_flat = {}
    for g in geometries:
        m = cov_ssc[g].reshape(n_pairs * n_bands, n_pairs * n_bands)
        cov_ssc_flat[g] = 0.5 * (m + m.T)

    # Connected non-Gaussian (cNG) trispectrum via pyccl halo model (1-halo trispectrum)
    # Note: linear galaxy bias b_i scales each lens leg.
    tk_cng = ccl.halos.halomod_Tk3D_cNG(
        cosmo,
        hmc,
        prof,
        a_arr=a_arr,
        lk_arr=np.linspace(np.log(1e-3), np.log(30.0), 48),
    )
    cov_cng = np.zeros((n_pairs, n_bands, n_pairs, n_bands))
    f_l = survey.f_sky_source
    f_g = survey.f_sky_lens
    for i, (a, b) in enumerate(survey.pairs):
        has_g_ab = (a[0] == "g") or (b[0] == "g")
        for j in range(i, n_pairs):
            c, d = survey.pairs[j]
            has_g_cd = (c[0] == "g") or (d[0] == "g")
            fsky_eff = f_g if (has_g_ab and has_g_cd) else f_l
            b_prod = bias[a] * bias[b] * bias[c] * bias[d]
            mat_nodes = ccl.angular_cl_cov_cNG(
                cosmo,
                tracers[a],
                tracers[b],
                tracer3=tracers[c],
                tracer4=tracers[d],
                ell=nodes,
                t_of_kk_a=tk_cng,
                fsky=fsky_eff,
                integration_method="spline",
            ).T
            block = b_prod * (interp_mat @ mat_nodes @ interp_mat.T)
            cov_cng[i, :, j, :] = block
            cov_cng[j, :, i, :] = block.T
    cov_cng_flat = cov_cng.reshape(n_pairs * n_bands, n_pairs * n_bands)
    cov_cng_flat = 0.5 * (cov_cng_flat + cov_cng_flat.T)

    return cov_ssc_flat, cov_cng_flat, sigma2_summary


def fisher_metrics(
    J: np.ndarray,
    D_der: np.ndarray,
    prior_prec: np.ndarray,
    cov_model: np.ndarray,
    cov_true: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Compute Fisher errors under cov_model, true-sampling errors, and E[chi^2] diagnostics."""
    Jm = J[mask]
    Cm = cov_model[np.ix_(mask, mask)]
    Ct = cov_true[np.ix_(mask, mask)]
    n_d = int(np.sum(mask))

    # Drop completely unconstrained columns? Keep full with prior_prec (always invertible).
    iCm = np.linalg.inv(Cm)
    F_model = Jm.T @ iCm @ Jm + prior_prec
    P_model = np.linalg.inv(F_model)

    # Model-claimed parameter errors
    der_cov_model = D_der @ P_model @ D_der.T
    sig_model = np.sqrt(np.diag(der_cov_model))

    # True parameter covariance when fitting with iCm to data drawn from Ct (sandwich formula)
    F_sand = Jm.T @ iCm @ Ct @ iCm @ Jm + prior_prec
    P_true = P_model @ F_sand @ P_model
    sig_true = np.sqrt(np.diag(D_der @ P_true @ D_der.T))

    # Data-space expected chi^2: E[chi^2_truth] = tr(iCm @ Ct)
    chi2_truth = float(np.trace(iCm @ Ct))

    # Post-fit expected chi^2_min (projecting out data-constrained parameters)
    # r = (I - J P_model J^T iCm) n  ->  E[r^T iCm r] = tr(iCm @ Ct) - 2 tr(H @ Ct) + tr(H_2 @ Ct)
    # In the flat-prior limit (P_model @ (Jm^T iCm Jm) = I), this simplifies to tr(Proj @ Ct).
    # Exact general formula with Gaussian priors:
    A_proj = np.eye(n_d) - Jm @ P_model @ Jm.T @ iCm
    chi2_min = float(np.trace(A_proj.T @ iCm @ A_proj @ Ct))
    # Effective degrees of freedom under the same model (when Ct == Cm):
    dof_eff = float(np.trace(A_proj.T @ iCm @ A_proj @ Cm))

    return {
        "n_d": n_d,
        "dof_eff": dof_eff,
        "sigma_S8": float(sig_model[0]),
        "sigma_Om": float(sig_model[1]),
        "sigma_s8": float(sig_model[2]),
        "sigma_S8_sandwich": float(sig_true[0]),
        "sigma_Om_sandwich": float(sig_true[1]),
        "E_chi2_truth": chi2_truth,
        "lambda_truth": chi2_truth / n_d,
        "E_chi2_min": chi2_min,
        "lambda_fit": chi2_min / dof_eff,
    }


def main():
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent / "out"
    masks_data = dict(np.load(out_dir / "masks_wl.npz"))
    survey = load_survey()
    edges, B, ell_eff, d_ell = make_bandpowers(10, 2000, 40)
    ell = np.arange(2001, dtype=float)

    jac_cache = out_dir / "harmonic_jac.npz"
    if jac_cache.exists():
        print("1. Loading cached harmonic Jacobian...")
        jc = np.load(jac_cache)
        cosmo = make_cosmo()
        d0, J, D_der, prior_prec = jc["d0"], jc["J"], jc["D_der"], jc["prior_prec"]
    else:
        print("1. Computing fiducial C_ell and parameter Jacobian (25 params)...")
        cosmo, d0, J, D_der, prior_prec, param_names = compute_jacobian(survey, ell, B)
        np.savez_compressed(jac_cache, d0=d0, J=J, D_der=D_der, prior_prec=prior_prec)
    cl_map = compute_cl_matrix(cosmo, survey, ell)
    print(
        f"   Done in {time.time() - t0:.1f}s (N_pairs={len(survey.pairs)}, N_bands={len(ell_eff)})"
    )

    cov_cache = out_dir / "harmonic_covariances.npz"
    # Always recompute Gaussian covariances (fast: <1s) with exact M_bb decoupling;
    # reuse expensive SSC and cNG from cache if present.
    print(
        "2. Computing Gaussian covariances (f_sky + decoupled iNKA cap/patchy/fragmented)..."
    )
    cov_g_fsky = gaussian_cov_fsky(survey, cl_map, ell, edges, B)
    cov_g_cap = gaussian_cov_inka(
        survey, cl_map, edges, B, masks_data, "cap", decouple=True
    )
    cov_g_patchy = gaussian_cov_inka(
        survey, cl_map, edges, B, masks_data, "patchy", decouple=True
    )
    cov_g_frag = gaussian_cov_inka(
        survey, cl_map, edges, B, masks_data, "fragmented", decouple=True
    )

    if cov_cache.exists():
        print("3. Loading cached halo-model SSC and cNG covariances...")
        cc = np.load(cov_cache)
        cov_ssc = {
            "cap": cc["cov_ssc_cap"],
            "patchy": cc["cov_ssc_patchy"],
            "fragmented": cc["cov_ssc_frag"],
        }
        cov_cng = cc["cov_cng"]
        a_s2 = np.linspace(1.0 / (1.0 + 4.5), 1.0, 64)
        sigma2_summary = {}
        for geom in ("cap", "patchy", "fragmented"):
            sigma2_summary[geom] = {}
            for tag, (u, v) in [
                ("ll", ("ll", "ll")),
                ("gg", ("gg", "gg")),
                ("gl_ll", ("gl", "ll")),
            ]:
                wl = masks_data[f"{geom}__ssc_wl_{u}_{v}"]
                s2_g = ccl.sigma2_B_from_mask(cosmo, a_s2, mask_wl=wl)
                for z_ref in (0.2, 0.5, 0.9):
                    sigma2_summary[geom][f"{tag}_z{z_ref:.1f}"] = float(
                        np.interp(1.0 / (1.0 + z_ref), a_s2, s2_g)
                    )
    else:
        print(
            "3. Computing halo-model SSC (cap/patchy/fragmented) and cNG covariances..."
        )
        t1 = time.time()
        cov_ssc, cov_cng, sigma2_summary = compute_ssc_and_cng(
            cosmo, survey, ell_eff, masks_data
        )
        print(f"   Done in {time.time() - t1:.1f}s")

    # Update cache with decoupled Gaussian covariances
    np.savez_compressed(
        cov_cache,
        ell_eff=ell_eff,
        d0=d0,
        J=J,
        D_der=D_der,
        prior_prec=prior_prec,
        cov_g_fsky=cov_g_fsky,
        cov_g_cap=cov_g_cap,
        cov_g_patchy=cov_g_patchy,
        cov_g_frag=cov_g_frag,
        cov_ssc_cap=cov_ssc["cap"],
        cov_ssc_patchy=cov_ssc["patchy"],
        cov_ssc_frag=cov_ssc["fragmented"],
        cov_cng=cov_cng,
    )

    # Reference truth covariance: curved-sky patchy iNKA + patchy SSC + cNG
    cov_true_patchy = cov_g_patchy + cov_ssc["patchy"] + cov_cng

    variants = {
        "G_fsky": cov_g_fsky,
        "G_iNKA_cap": cov_g_cap,
        "G_iNKA_patchy": cov_g_patchy,
        "G_iNKA_frag": cov_g_frag,
        "G_fsky+SSC_cap": cov_g_fsky + cov_ssc["cap"],
        "G_fsky+SSC_patchy": cov_g_fsky + cov_ssc["patchy"],
        "G_iNKA_patchy+SSC_cap": cov_g_patchy + cov_ssc["cap"],
        "G_iNKA_patchy+SSC_patchy": cov_g_patchy + cov_ssc["patchy"],
        "G_iNKA_patchy+SSC_patchy+cNG": cov_true_patchy,
        "G_fsky+SSC_patchy+cNG": cov_g_fsky + cov_ssc["patchy"] + cov_cng,
        "G_iNKA_cap+SSC_cap+cNG": cov_g_cap + cov_ssc["cap"] + cov_cng,
        "G_iNKA_frag+SSC_frag+cNG": cov_g_frag + cov_ssc["fragmented"] + cov_cng,
    }

    results = {
        "sigma2_B_summary": sigma2_summary,
        "cuts": {},
    }

    for cut_name in ("first", "mid", "wide"):
        results["cuts"][cut_name] = {}
        for fam_label, fams in [
            ("3x2pt", ("GG", "GL", "LL")),
            ("2x2pt", ("GG", "GL")),
            ("LL", ("LL",)),
        ]:
            mask = scale_cut_mask(survey, cosmo, ell_eff, cut_name, fams)
            block_res = {}
            for vname, cmat in variants.items():
                block_res[vname] = fisher_metrics(
                    J, D_der, prior_prec, cmat, cov_true_patchy, mask
                )
            results["cuts"][cut_name][fam_label] = block_res

    out_json = out_dir / "harmonic_budget.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_json} (total {time.time() - t0:.1f}s)")

    # Print crisp summary table
    print("\n=== sigma_B^2(z) mask geometry ratio (patchy / cap, frag / cap) ===")
    for key in ("ll_z0.2", "ll_z0.5", "ll_z0.9", "gg_z0.2", "gg_z0.5"):
        c_val = sigma2_summary["cap"][key]
        p_val = sigma2_summary["patchy"][key]
        f_val = sigma2_summary["fragmented"][key]
        print(
            f"  {key:8s}: cap={c_val:.3e}, patchy/cap={p_val / c_val:.3f}, frag/cap={f_val / c_val:.3f}"
        )

    print("\n=== UNIONS 3x2pt (mid cut) covariance budget ===")
    mid = results["cuts"]["mid"]["3x2pt"]
    ref_g = mid["G_iNKA_patchy"]
    for vname in [
        "G_fsky",
        "G_iNKA_cap",
        "G_iNKA_patchy",
        "G_iNKA_frag",
        "G_iNKA_patchy+SSC_cap",
        "G_iNKA_patchy+SSC_patchy",
        "G_iNKA_patchy+SSC_patchy+cNG",
        "G_fsky+SSC_patchy+cNG",
    ]:
        r = mid[vname]
        ds8 = 100.0 * (r["sigma_S8"] / ref_g["sigma_S8"] - 1.0)
        dom = 100.0 * (r["sigma_Om"] / ref_g["sigma_Om"] - 1.0)
        print(
            f"  {vname:30s} | s(S8)={r['sigma_S8']:.5f} ({ds8:+5.2f}%) "
            f"| s(Om)={r['sigma_Om']:.5f} ({dom:+5.2f}%) "
            f"| lam_tr={r['lambda_truth']:.4f} | lam_fit={r['lambda_fit']:.4f}"
        )


if __name__ == "__main__":
    main()
