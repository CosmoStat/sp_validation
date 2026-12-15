#!/usr/bin/env python
"""River 2 EFTofLSS benchmark: accuracy vs FAST-PT, JAX speed & autodiff, and UNIONS scale-cut / thin-shell physics."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
sys.path.insert(0, "/project/6001537/cmurray/holiday_watershed/river2")
sys.path.insert(0, "/project/6001537/cmurray/holiday_watershed/narcissus/src")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jax_nlbias import JaxOneLoopBias, eft_galaxy_power_spectra
from narcissus import theory

OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    tables_path = OUT_DIR / "fastpt_nlbias_tables.npz"
    T = dict(np.load(tables_path))
    pt = JaxOneLoopBias(T)
    pt_jit = jax.jit(pt)
    k = T["k"]
    sel = (k >= 1e-3) & (k <= 10.0)

    results = {
        "accuracy_vs_fastpt": {},
        "timing": {},
        "autodiff_check": {},
        "physics_scalecuts": {},
    }

    # 1. Machine-precision verification against FAST-PT on 2 cosmologies
    t0 = time.perf_counter()
    out_fid = pt_jit(jnp.asarray(T["fid_plin"]))
    jax.block_until_ready(out_fid)
    t_compile = time.perf_counter() - t0

    for lab in ("fid", "ref0"):
        out = pt_jit(jnp.asarray(T[f"{lab}_plin"]))
        jax.block_until_ready(out)
        acc = {}
        for key, val in out.items():
            a = np.asarray(val)
            b = np.asarray(T[f"{lab}_{key}"])
            if a.ndim == 0:
                rel = float(abs(a - b) / abs(b))
                acc[key] = {"max_rel_err": rel}
            else:
                denom = np.maximum(np.abs(b[sel]), 1e-30)
                rel = float(np.max(np.abs(a[sel] - b[sel]) / denom))
                norm_err = float(
                    np.max(np.abs(a[sel] - b[sel])) / np.max(np.abs(b[sel]))
                )
                acc[key] = {"max_rel_err": rel, "max_abs_over_peak": norm_err}
        results["accuracy_vs_fastpt"][lab] = acc
        print(
            f"Accuracy vs FAST-PT ({lab}): max_abs_over_peak across kernels = "
            f"{max(v.get('max_abs_over_peak', v['max_rel_err']) for v in acc.values()):.2e}"
        )

    # 2. Timing benchmarks: single eval, value_and_grad, batched vmap (100 cosmologies)
    P_fid = jnp.asarray(T["fid_plin"])
    n_rep = 200
    t1 = time.perf_counter()
    for _ in range(n_rep):
        r = pt_jit(P_fid)
        jax.block_until_ready(r)
    t_single = (time.perf_counter() - t1) / n_rep

    # End-to-end differentiable objective: Cosmology -> narcissus linear P(k) -> JaxOneLoopBias -> P_gg(k, z)
    cosmo0 = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.811, A_s=None
    )
    k_j = jnp.asarray(k)

    def e2e_pgg_sum(omega_m, sigma_8, b1, b2, bk2):
        c = theory.Cosmology(
            omega_m=omega_m,
            omega_b=0.0493,
            h=0.6736,
            n_s=0.9649,
            sigma_8=sigma_8,
            A_s=None,
        )
        # Convert k from h/Mpc to 1/Mpc for narcissus, and P from Mpc^3 to (Mpc/h)^3 for FAST-PT conventions
        k_mpc = k_j * c.h
        P_lin_z0_mpc = theory.linear_matter_power(c, k_mpc, jnp.array([0.0]))[0]
        P_lin_z0_h = P_lin_z0_mpc * (c.h**3)
        ker = pt(P_lin_z0_h)
        z_eval = jnp.array([0.35, 0.55, 0.75])
        P_nl_mpc = theory.nonlinear_matter_power(c, k_mpc, z_eval)
        P_nl_h = P_nl_mpc * (c.h**3)
        D_z = theory.linear_growth(c, z_eval)
        P_gg, P_gm = eft_galaxy_power_spectra(
            P_nl_h, ker, D_z, k_j, b1, b2, bk2=bk2, coevolution=True
        )
        # Sum over k in [0.02, 0.30] h/Mpc
        mask = (k_j >= 0.02) & (k_j <= 0.30)
        return jnp.sum(jnp.where(mask[None, :], P_gg + P_gm, 0.0))

    vg_fn = jax.jit(jax.value_and_grad(e2e_pgg_sum, argnums=(0, 1, 2, 3, 4)))
    val0, grads0 = vg_fn(0.3153, 0.811, 1.5, 0.3, -1.0)
    jax.block_until_ready(grads0)

    t2 = time.perf_counter()
    for _ in range(50):
        v, g = vg_fn(0.3153, 0.811, 1.5, 0.3, -1.0)
        jax.block_until_ready(g)
    t_vg = (time.perf_counter() - t2) / 50

    # Batched vmap over 100 cosmologies
    P_batch = P_fid[None, :] * jnp.linspace(0.85, 1.15, 100)[:, None]
    pt_vmap = jax.jit(jax.vmap(pt))
    _ = pt_vmap(P_batch)
    jax.block_until_ready(_)
    t3 = time.perf_counter()
    for _ in range(10):
        rb = pt_vmap(P_batch)
        jax.block_until_ready(rb)
    t_vmap_100 = (time.perf_counter() - t3) / 10

    # Verify autodiff against central finite differences
    eps = 1e-4
    params = [0.3153, 0.811, 1.5, 0.3, -1.0]
    pnames = ["omega_m", "sigma_8", "b1", "b2", "bk2"]
    fd_check = {}
    for idx, name in enumerate(pnames):
        p_plus = list(params)
        p_plus[idx] += eps
        p_minus = list(params)
        p_minus[idx] -= eps
        fd = float((e2e_pgg_sum(*p_plus) - e2e_pgg_sum(*p_minus)) / (2.0 * eps))
        ad = float(grads0[idx])
        rel = abs(ad - fd) / max(abs(fd), 1e-30)
        fd_check[name] = {"autodiff": ad, "finite_diff": fd, "rel_err": rel}
    results["autodiff_check"] = fd_check
    print("Autodiff vs FD max rel err:", max(v["rel_err"] for v in fd_check.values()))

    cpu_bench = json.load(open(OUT_DIR / "fastpt_cpu_bench.json"))
    fastpt_600_ms = [
        r["call_ms"] for r in cpu_bench["grid_benchmarks"] if r["nk"] == 600
    ][0]
    results["timing"] = {
        "nk": int(len(k)),
        "jax_compile_ms": round(1000.0 * t_compile, 2),
        "jax_single_call_ms": round(1000.0 * t_single, 3),
        "jax_e2e_value_and_grad_ms": round(1000.0 * t_vg, 3),
        "jax_vmap_100_total_ms": round(1000.0 * t_vmap_100, 2),
        "jax_vmap_per_cosmo_ms": round(1000.0 * t_vmap_100 / 100.0, 3),
        "fastpt_cpu_600_ms": fastpt_600_ms,
        "speedup_single_vs_fastpt": round(fastpt_600_ms / (1000.0 * t_single), 1),
        "speedup_vmap_vs_fastpt": round(
            fastpt_600_ms / (1000.0 * t_vmap_100 / 100.0), 1
        ),
        "fastpt_cpu_grid_benchmarks": cpu_bench["grid_benchmarks"],
    }
    print(
        f"Timing: JAX single={1e3 * t_single:.3f} ms, vmap/cosmo={1e3 * t_vmap_100 / 100:.3f} ms vs FAST-PT={fastpt_600_ms:.2f} ms "
        f"({results['timing']['speedup_single_vs_fastpt']}x / {results['timing']['speedup_vmap_vs_fastpt']}x)"
    )

    # 3. Physics: 1-loop nonlinear bias fractional impact & Limber vs non-Limber for thin frostz shells
    k_mpc = k_j * cosmo0.h
    P_lin_z0_h = theory.linear_matter_power(cosmo0, k_mpc, jnp.array([0.0]))[0] * (
        cosmo0.h**3
    )
    ker0 = pt_jit(P_lin_z0_h)
    z_shells = np.array([0.30, 0.50, 0.70, 0.90])
    b1_shells = np.array([1.4, 1.6, 1.8, 2.0])
    b2_shells = np.array([0.2, 0.4, 0.7, 1.0])
    P_nl_h = np.asarray(
        theory.nonlinear_matter_power(cosmo0, k_mpc, jnp.asarray(z_shells))
        * (cosmo0.h**3)
    )
    D_z = np.asarray(theory.linear_growth(cosmo0, jnp.asarray(z_shells)))
    chi_h = np.asarray(
        theory.comoving_distance(cosmo0, jnp.asarray(z_shells)) * cosmo0.h
    )  # Mpc/h

    scalecuts = []
    pgg_ratios = {}
    pgm_ratios = {}
    for i, z0 in enumerate(z_shells):
        P_gg_nl, P_gm_nl = eft_galaxy_power_spectra(
            jnp.asarray(P_nl_h[i : i + 1]),
            ker0,
            jnp.asarray([D_z[i]]),
            k_j,
            b1=b1_shells[i],
            b2=b2_shells[i],
            bk2=-0.5,
            coevolution=True,
        )
        P_gg_lin = (b1_shells[i] ** 2) * P_nl_h[i]
        P_gm_lin = b1_shells[i] * P_nl_h[i]
        r_gg = np.asarray(P_gg_nl[0]) / P_gg_lin - 1.0
        r_gm = np.asarray(P_gm_nl[0]) / P_gm_lin - 1.0
        pgg_ratios[f"z={z0:.2f}"] = r_gg
        pgm_ratios[f"z={z0:.2f}"] = r_gm

        # DES Y3/Y6 linear R_min=8 Mpc/h vs nonlinear R_min=4 Mpc/h (k_max ~ 1/R_min or pi/(2 R_min))
        ell_lin_8 = float(chi_h[i] / 8.0)  # k_eff ~ 0.125 h/Mpc
        ell_nl_4 = float(chi_h[i] / 4.0)  # k_eff ~ 0.250 h/Mpc
        # 2D angular modes scale as (ell_max^2 - ell_min^2)
        ell_min = 20.0
        mode_gain = float(
            (ell_nl_4**2 - ell_min**2) / max(ell_lin_8**2 - ell_min**2, 1.0)
        )
        k_5pct = float(k[np.where((k > 0.02) & (np.abs(r_gg) > 0.05))[0][0]])
        scalecuts.append(
            dict(
                z=float(z0),
                chi_Mpch=round(float(chi_h[i]), 1),
                b1=float(b1_shells[i]),
                b2=float(b2_shells[i]),
                ell_max_linear_8Mpch=round(ell_lin_8, 1),
                ell_max_eft_4Mpch=round(ell_nl_4, 1),
                angular_mode_gain_factor=round(mode_gain, 2),
                k_5pct_nlbias_hMpc=round(k_5pct, 3),
                nlbias_frac_at_k0p125=round(float(np.interp(0.125, k, r_gg)), 4),
                nlbias_frac_at_k0p25=round(float(np.interp(0.25, k, r_gg)), 4),
            )
        )
    results["physics_scalecuts"]["per_redshift"] = scalecuts

    # 4. Thin-shell non-Limber vs Limber error as a function of photo-z shell width sigma_z
    # Crop each window's za tightly to its support [z0 - 5*sigma_z, z0 + 5*sigma_z] and use
    # n_quad_seg=64 so narcissus._extract_shell_nodes resolves narrow Gaussians with <0.1% quadrature error.
    shell_widths = [
        0.02,
        0.04,
        0.08,
    ]  # frostz/LSx thin shell vs frostz medium vs DES MagLim broad
    shells_g = []
    for sig_z in shell_widths:
        z_lo = max(0.02, 0.50 - 5.0 * sig_z)
        z_hi = 0.50 + 5.0 * sig_z
        z_grid = np.linspace(z_lo, z_hi, 256)
        w = np.exp(-0.5 * ((z_grid - 0.50) / sig_z) ** 2)
        w /= np.trapezoid(w, z_grid)
        shells_g.append(
            theory.RadialWindow(za=jnp.asarray(z_grid), wa=jnp.asarray(w), zeff=0.50)
        )

    lmax = 300
    cls_exact = np.asarray(
        theory.shell_cls(cosmo0, shells_g, lmax=lmax, method="nonlimber", n_quad_seg=64)
    )
    cls_limber = np.asarray(
        theory.shell_cls(cosmo0, shells_g, lmax=lmax, method="limber", n_quad_seg=64)
    )
    ells = np.arange(lmax + 1)
    limber_summary = []
    for idx, sig_z in enumerate(shell_widths):
        c_ex = cls_exact[idx, idx]
        c_li = cls_limber[idx, idx]
        rel = (c_li[10:] - c_ex[10:]) / c_ex[10:]
        ell_1pct_idx = np.where(np.abs(rel) > 0.01)[0]
        ell_1pct = int(ells[10 + ell_1pct_idx[-1]]) if len(ell_1pct_idx) else 10
        limber_summary.append(
            dict(
                sigma_z=sig_z,
                limber_err_ell20=round(float((c_li[20] - c_ex[20]) / c_ex[20]), 4),
                limber_err_ell50=round(float((c_li[50] - c_ex[50]) / c_ex[50]), 4),
                limber_err_ell100=round(float((c_li[100] - c_ex[100]) / c_ex[100]), 4),
                limber_err_ell250=round(float((c_li[250] - c_ex[250]) / c_ex[250]), 4),
                ell_above_1pct_err_max=ell_1pct,
            )
        )
    results["physics_scalecuts"]["thin_shell_limber_vs_exact"] = limber_summary
    print("Thin-shell Limber summary:", json.dumps(limber_summary))

    with open(OUT_DIR / "eft_benchmark_results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # 5. Plot 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Speed & accuracy
    ax = axes[0]
    labels = [
        "FAST-PT\n(CPU, 600k)",
        "JAX 1-loop\n(single)",
        "JAX 1-loop\n(vmap/100)",
        "JAX e2e\nval+grad",
    ]
    vals = [
        results["timing"]["fastpt_cpu_600_ms"],
        results["timing"]["jax_single_call_ms"],
        results["timing"]["jax_vmap_per_cosmo_ms"],
        results["timing"]["jax_e2e_value_and_grad_ms"],
    ]
    colors = ["#8d99ae", "#2e7d5b", "#1d6f7a", "#3a5a8c"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="#1b263b", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("Wall time per cosmology [ms]")
    ax.set_title("A. 1-Loop Bias Speed (CPU, 600 k-pts)")
    ax.grid(True, axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v * 1.25,
            f"{v:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_ylim(0.1, max(vals) * 3.5)
    max_err = max(
        v.get("max_abs_over_peak", v["max_rel_err"])
        for v in results["accuracy_vs_fastpt"]["ref0"].values()
    )
    ax.text(
        0.03,
        0.94,
        f"vs FAST-PT max err: {max_err:.1e}\nautodiff vs FD: {max(v['rel_err'] for v in fd_check.values()):.1e}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4f8f6", ec="#2e7d5b", alpha=0.9),
    )

    # Panel B: 1-loop nonlinear bias fractional impact vs k
    ax = axes[1]
    k_sel = (k >= 0.02) & (k <= 0.45)
    pal = ["#264653", "#2a9d8f", "#e9a23b", "#c8553d"]
    for (lbl, r_gg), col in zip(pgg_ratios.items(), pal):
        ax.plot(k[k_sel], 100.0 * r_gg[k_sel], label=lbl, color=col, lw=1.8)
    ax.axvspan(
        0.125, 0.25, color="#2e7d5b", alpha=0.10, label="EFT unlock\n(8→4 Mpc/h)"
    )
    ax.axhline(0, color="#333", lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$k\ [h/\mathrm{Mpc}]$")
    ax.set_ylabel(
        r"$(P_{gg}^{\mathrm{1-loop}} - b_1^2 P_{\delta\delta}^{\mathrm{NL}}) / (b_1^2 P_{\delta\delta}^{\mathrm{NL}})$ [%]"
    )
    ax.set_title("B. 1-Loop Nonlinear Bias Signal (coevolution)")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel C: Non-Limber vs Limber error for thin frostz shells
    ax = axes[2]
    ell_p = ells[10:250]
    w_cols = ["#c8553d", "#2e7d5b", "#3a5a8c"]
    w_labs = [
        r"$\sigma_z=0.02$ (frostz/LSx thin)",
        r"$\sigma_z=0.04$ (frostz med)",
        r"$\sigma_z=0.08$ (MagLim broad)",
    ]
    for idx, (col, lab) in enumerate(zip(w_cols, w_labs)):
        rel = (
            100.0
            * (cls_limber[idx, idx, 10:250] - cls_exact[idx, idx, 10:250])
            / cls_exact[idx, idx, 10:250]
        )
        ax.plot(ell_p, rel, color=col, lw=1.8, label=lab)
    ax.axhspan(-1.0, 1.0, color="#888", alpha=0.12, label="±1% band")
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(
        r"$(C_\ell^{\mathrm{Limber}} - C_\ell^{\mathrm{exact}}) / C_\ell^{\mathrm{exact}}$ [%]"
    )
    ax.set_title(r"C. Limber Breakdown at $z=0.50$")
    ax.set_ylim(-2, 20)
    ax.legend(fontsize=7.5, frameon=True, loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "r2_eft_benchmark.png", dpi=160)
    plt.close(fig)
    print(f"Saved figure to {FIG_DIR / 'r2_eft_benchmark.png'}")


if __name__ == "__main__":
    main()
