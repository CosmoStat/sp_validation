"""Tests for Paper II B-mode version-comparison figures and CLI."""

import numpy as np

from sp_validation import sacc_io
from sp_validation.dashboard import versions


def _toy_bmode_sacc(nbin, seed=0):
    rng = np.random.default_rng(seed)
    z = np.linspace(0.1, 1.5, 10)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.2) ** 2)
    s = sacc_io.new_sacc([(z, nz) for _ in range(nbin)])
    theta = np.geomspace(1.2, 220.0, 20)
    modes = np.arange(1, 21)
    ell = np.linspace(np.sqrt(12.0), np.sqrt(1950.0), 32) ** 2
    pairs = [(i, j) for i in range(nbin) for j in range(i, nbin)]
    for p in pairs:
        tr = (sacc_io.source_name(p[0]), sacc_io.source_name(p[1]))
        for n in modes:
            s.add_data_point(
                sacc_io.COSEBI_BB,
                tr,
                float(rng.normal(0.0, 1e-11)),
                n=int(n),
                theta_min=12.0,
                theta_max=83.0,
            )
        for key in ("xip_B", "xim_B"):
            for th in theta:
                s.add_data_point(
                    sacc_io.PURE_TYPES[key],
                    tr,
                    float(rng.normal(0.0, 1e-6)),
                    theta=float(th),
                    grid="reporting",
                )
        for dt in (sacc_io.CL_BB, sacc_io.CL_EB):
            for el in ell:
                s.add_data_point(
                    dt,
                    tr,
                    float(rng.normal(0.0, 1e-10)),
                    ell=float(el),
                    grid="reporting",
                )
    variances = np.full(len(s.data), 1e-22)
    for idx, dp in enumerate(s.data):
        if dp.data_type in (sacc_io.PURE_TYPES["xip_B"], sacc_io.PURE_TYPES["xim_B"]):
            variances[idx] = 1e-12
        elif dp.data_type in (sacc_io.CL_BB, sacc_io.CL_EB):
            variances[idx] = 1e-20
    s.add_covariance(np.diag(variances))
    return s


def test_versions_non_tomo_and_b_only(tmp_path):
    edges = np.geomspace(1.0, 250.0, 21)
    theta = np.sqrt(edges[:-1] * edges[1:])
    ell_lo = np.geomspace(10, 3200, 24)
    ell_hi = ell_lo * 1.1
    ell = 0.5 * (ell_lo + ell_hi)
    pe_a = {
        "theta": theta,
        "left_edges": edges[:-1],
        "right_edges": edges[1:],
        "xip": np.full(20, 1e-5),
        "xim": np.full(20, 5e-6),
        "sigma_xip": np.full(20, 1e-6),
        "sigma_xim": np.full(20, 1e-6),
        "xip_B": np.zeros(20),
        "xim_B": np.zeros(20),
        "sigma_xip_B": np.full(20, 1e-6),
        "sigma_xim_B": np.full(20, 1e-6),
    }
    pe_b = {**pe_a, "xip_B": np.full(20, 5e-7), "xim_B": np.full(20, -5e-7)}
    versions.pure_eb([("v1", pe_a), ("v2", pe_b)], tmp_path / "pe_full.png", (12, 83))
    versions.pure_eb(
        [("v1", pe_a), ("v2", pe_b)], tmp_path / "pe_b.png", (12, 83), b_only=True
    )
    co_a = {
        "cuts": {
            (1.0, 250.0): {"Bn": np.zeros(20), "sigma_B": np.ones(20)},
            (12.0, 83.0): {"Bn": np.zeros(20), "sigma_B": np.ones(20)},
        },
        "fiducial": (12.0, 83.0),
        "nmodes": 20,
    }
    co_b = {
        "cuts": {
            (1.0, 250.0): {"Bn": np.full(20, 0.5), "sigma_B": np.ones(20)},
            (12.0, 83.0): {"Bn": np.full(20, -0.5), "sigma_B": np.ones(20)},
        },
        "fiducial": (12.0, 83.0),
        "nmodes": 20,
    }
    versions.cosebis([("v1", co_a), ("v2", co_b)], tmp_path / "co.png")
    cl_a = {
        "ell": ell,
        "ell_lo": ell_lo,
        "ell_hi": ell_hi,
        "BB": np.zeros(24),
        "EB": np.zeros(24),
        "sigma_BB": np.ones(24),
        "sigma_EB": np.ones(24),
    }
    cl_b = {**cl_a, "BB": np.full(24, 0.4), "EB": np.full(24, -0.4)}
    versions.cl([("v1", cl_a), ("v2", cl_b)], tmp_path / "cl.png", (300, 1600))
    for name in ("pe_full.png", "pe_b.png", "co.png", "cl.png"):
        assert (tmp_path / name).exists()


def test_versions_cli_1bin(tmp_path):
    p0 = tmp_path / "v0_1bin.sacc"
    p1 = tmp_path / "v1_1bin.sacc"
    _toy_bmode_sacc(1, seed=3).save_fits(str(p0), overwrite=True)
    _toy_bmode_sacc(1, seed=4).save_fits(str(p1), overwrite=True)
    for argv, fname in (
        (["cosebis"], "co_1bin.png"),
        (["pure_eb", "--b-only"], "pe_1bin.png"),
        (["cl"], "cl_1bin.png"),
    ):
        out = tmp_path / fname
        versions.main(
            argv
            + [
                "--version",
                f"v2.0.0={p0}",
                "--version",
                f"v2.0.1={p1}",
                "--out",
                str(out),
            ]
        )
        assert out.exists()


def test_versions_cli_tomographic_and_dedup(tmp_path):
    p0 = tmp_path / "v0.sacc"
    p1 = tmp_path / "v1.sacc"
    _toy_bmode_sacc(2, seed=1).save_fits(str(p0), overwrite=True)
    _toy_bmode_sacc(2, seed=2).save_fits(str(p1), overwrite=True)

    loaded = versions._parse_versions([f"v2.0.0={p0}", f"v2.0.1={p1}", f"release={p1}"])
    assert [lab for lab, _ in loaded] == ["v2.0.0", "v2.0.1"]

    for argv, fname in (
        (["cosebis"], "co_tomo.png"),
        (["pure_eb", "--component", "xip_B"], "xip_tomo.png"),
        (["pure_eb", "--component", "xim_B"], "xim_tomo.png"),
        (["cl", "--component", "BB"], "cl_bb_tomo.png"),
        (["cl", "--component", "EB"], "cl_eb_tomo.png"),
    ):
        out = tmp_path / fname
        versions.main(
            argv
            + [
                "--version",
                f"v2.0.0={p0}",
                "--version",
                f"v2.0.1={p1}",
                "--out",
                str(out),
            ]
        )
        assert out.exists()


def test_scale_cuts_cli_pte_matrices(tmp_path):
    from sp_validation.dashboard import scale_cuts

    p0 = tmp_path / "v0.sacc"
    _toy_bmode_sacc(2, seed=5).save_fits(str(p0), overwrite=True)
    for fig_name in ("config_space", "harmonic"):
        out = tmp_path / f"{fig_name}_pte.png"
        scale_cuts.main([fig_name, str(p0), "--out", str(out)])
        assert out.exists()
