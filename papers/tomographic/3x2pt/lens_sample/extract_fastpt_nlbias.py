#!/usr/bin/env python
"""Extract FAST-PT one_loop_dd_bias_b3nl FFTLog tables and CPU benchmarks for River 2 JAX EFTofLSS."""

import json
import time
from pathlib import Path

import numpy as np
from fastpt import FASTPT
from scipy.interpolate import InterpolatedUnivariateSpline as intspline

try:
    from fastpt.utils.fastpt_extr import c_window
except ImportError:
    from fastpt.fastpt_extr import c_window

OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
REF_TABLES = Path("/project/6001537/cmurray/lsx_x_desy6/like/jax_fid/fastpt_tables.npz")

C_WINDOW = 0.75
LOW_EXTRAP = -5.0
HIGH_EXTRAP = 3.0


def build_p13_kernel(k_old):
    """Exact discrete convolution kernel f of fastpt.matter_power_spt.P_13_reg."""
    N = k_old.size
    n = np.arange(-N + 1, N)
    dL = np.log(k_old[1]) - np.log(k_old[0])
    s = n * dL
    cut = 7.0
    high_s = s[s > cut]
    low_s = s[s < -cut]
    mid_high_s = s[(s <= cut) & (s > 0)]
    mid_low_s = s[(s >= -cut) & (s < 0)]

    def Z(r):
        return (
            12.0 / r**2
            + 10.0
            + 100.0 * r**2
            - 42.0 * r**4
            + 3.0
            / r**3
            * (r**2 - 1.0) ** 3
            * (7.0 * r**2 + 2.0)
            * np.log((r + 1.0) / np.abs(r - 1.0))
        ) * r

    def Z_low(r):
        return (
            352.0 / 5.0
            + 96.0 / 5.0 / r**2
            - 160.0 / 21.0 / r**4
            - 1376.0 / 1155.0 / r**6
            - 1952.0 / 5005.0 / r**8
        ) * r

    def Z_high(r):
        return (
            928.0 / 5.0 * r**2
            - 4512.0 / 35.0 * r**4
            + 416.0 / 21.0 * r**6
            + 2656.0 / 1155.0 * r**8
        ) * r

    f = np.hstack(
        (
            Z_low(np.exp(-low_s)),
            Z(np.exp(-mid_low_s)),
            80.0,
            Z(np.exp(-mid_high_s)),
            Z_high(np.exp(-high_s)),
        )
    )
    return f


def build_y1_kernel(k_old):
    """Exact discrete convolution kernel f of fastpt.matter_power_spt.Y1_reg_NL (sig3nl)."""
    N = k_old.size
    n = np.arange(-N + 1, N)
    dL = np.log(k_old[1]) - np.log(k_old[0])
    s = n * dL
    cut = 7.0
    high_s = s[s > cut]
    low_s = s[s < -cut]
    mid_high_s = s[(s <= cut) & (s > 0)]
    mid_low_s = s[(s >= -cut) & (s < 0)]

    def Z(r):
        return (
            (1.0 / 126.0)
            * (
                -6.0 / r**2
                + 22.0
                + 22.0 * r**2
                - 6.0 * r**4
                + 3.0 / r**3 * (r**2 - 1.0) ** 4 * np.log((r + 1.0) / np.abs(r - 1.0))
            )
            * r
        )

    def Z_low(r):
        return (
            (1.0 / 126.0)
            * (
                256.0 / 5.0
                - 768.0 / 35.0 / r**2
                + 256.0 / 105.0 / r**4
                + 256.0 / 1155.0 / r**6
                + 256.0 / 5005.0 / r**8
            )
            * r
        )

    def Z_high(r):
        return (
            (1.0 / 126.0)
            * (
                256.0 / 5.0 * r**2
                - 768.0 / 35.0 * r**4
                + 256.0 / 105.0 * r**6
                + 256.0 / 1155.0 * r**8
            )
            * r
        )

    f = np.hstack(
        (
            Z_low(np.exp(-low_s)),
            Z(np.exp(-mid_low_s)),
            32.0 / 126.0,
            Z(np.exp(-mid_high_s)),
            Z_high(np.exp(-high_s)),
        )
    )
    return f


def main():
    ref = dict(np.load(REF_TABLES))
    k_ref = ref["k"]

    def interp_plin(P_ref, k_target):
        return np.exp(intspline(np.log(k_ref), np.log(P_ref))(np.log(k_target)))

    # 1. Benchmark FAST-PT CPU runtime across grid resolutions
    bench = {"grid_benchmarks": []}
    for nk in (200, 400, 600, 800):
        k_grid = np.logspace(-4.0, np.log10(50.0), nk)
        p_test = interp_plin(ref["fid_plin"], k_grid)
        t0 = time.perf_counter()
        fpt_b = FASTPT(
            k_grid,
            to_do=["one_loop_dd"],
            low_extrap=LOW_EXTRAP,
            high_extrap=HIGH_EXTRAP,
            n_pad=nk,
        )
        t_init = time.perf_counter() - t0
        # warmup
        fpt_b.one_loop_dd_bias_b3nl(p_test, P_window=None, C_window=C_WINDOW)
        n_rep = 15
        t1 = time.perf_counter()
        for irep in range(n_rep):
            # Vary P_in per call to avoid FAST-PT's internal input-hash cache
            fpt_b.one_loop_dd_bias_b3nl(
                p_test * (1.0 + 1e-4 * (irep + 1)), P_window=None, C_window=C_WINDOW
            )
        t_call = (time.perf_counter() - t1) / n_rep
        pts_per_dec = nk / np.log10(k_grid[-1] / k_grid[0])
        bench["grid_benchmarks"].append(
            dict(
                nk=nk,
                pts_per_decade=round(float(pts_per_dec), 1),
                init_ms=round(1000.0 * t_init, 2),
                call_ms=round(1000.0 * t_call, 2),
            )
        )
        print(
            f"FAST-PT CPU nk={nk} ({pts_per_dec:.1f}/dec): init={1e3 * t_init:.1f} ms, call={1e3 * t_call:.2f} ms"
        )

    # 2. Build production table at nk=600 (~105 pts/decade on [1e-4, 50] h/Mpc)
    nk = 600
    k = np.logspace(-4.0, np.log10(50.0), nk)
    fpt = FASTPT(
        k,
        to_do=["one_loop_dd"],
        low_extrap=LOW_EXTRAP,
        high_extrap=HIGH_EXTRAP,
        n_pad=nk,
    )
    pf, p, g_m, g_n, two_part_l, h_l = fpt.X_spt
    dL = float(np.log(k[1]) - np.log(k[0]))
    W = c_window(fpt.m, int(C_WINDOW * fpt.N // 2.0))

    # Build extrapolated k_extrap explicitly to match fpt.EK
    k_old = np.asarray(fpt.k_extrap)
    id_extrap = np.asarray(fpt.EK.id_extrap)
    f_p13 = build_p13_kernel(k_old)
    f_y1 = build_y1_kernel(k_old)

    T = dict(
        k=k,
        k_old=k_old,
        k_final=np.asarray(fpt.k_final),
        N=int(fpt.N),
        k_size=int(fpt.k_size),
        m=np.asarray(fpt.m),
        l=np.asarray(fpt.l),
        n_pad=int(fpt.n_pad),
        id_pad=np.asarray(fpt.id_pad),
        id_extrap=id_extrap,
        dL=dL,
        W=np.asarray(W),
        pf=np.asarray(pf, dtype=float),
        p=np.asarray(p, dtype=float),
        g_m=np.asarray(g_m),
        g_n=np.asarray(g_n),
        two_part_l=np.asarray(two_part_l),
        h_l=np.asarray(h_l),
        f_p13=f_p13,
        f_y1=f_y1,
    )

    out_names = (
        "P_1loop",
        "Ps",
        "Pd1d2",
        "Pd2d2",
        "Pd1s2",
        "Pd2s2",
        "Ps2s2",
        "sig4",
        "sig3nl",
    )
    for lab in ("fid", "ref0"):
        P_in = interp_plin(ref[f"{lab}_plin"], k)
        res = fpt.one_loop_dd_bias_b3nl(P_in, P_window=None, C_window=C_WINDOW)
        T[f"{lab}_plin"] = P_in
        for name, val in zip(out_names, res):
            T[f"{lab}_{name}"] = np.asarray(val)

    np.savez(OUT_DIR / "fastpt_nlbias_tables.npz", **T)
    with open(OUT_DIR / "fastpt_cpu_bench.json", "w") as fh:
        json.dump(bench, fh, indent=2)
    print(
        f"Saved {OUT_DIR / 'fastpt_nlbias_tables.npz'} (nk={nk}, N={fpt.N}, n_pad={fpt.n_pad})"
    )


if __name__ == "__main__":
    main()
