"""Local survey loader for the independent cosmicjellyfish / CAMB cross-check.

Reads every scalar survey parameter from ``results/survey_assumptions.json`` and
loads the tabulated n(z) curves from local data products on epona, checking
each bin's mean redshift <z> against ``survey_assumptions.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

JOINT_DIR = Path(__file__).resolve().parent.parent
ASSUMP_JSON = JOINT_DIR / "results" / "survey_assumptions.json"
UNIONS_MAGLIM_NPZ = JOINT_DIR / "results" / "unions_maglim_nz.npz"

# Local n(z) files on epona
DES_Y6_FITS = Path(
    "/Users/cm280186/Documents/work/des_y6_redo/external/inputs/"
    "3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits"
)
LSX_NZ_TXT = Path(
    "/Users/cm280186/pando/.felt/unions/3x2pt/unions-3x2pt-forecast/"
    "lsx-full-unions-overlap/results/nz_full.txt"
)
UNIONS_NZ_TXT = Path(
    "/Users/cm280186/pando/.felt/unions/3x2pt/unions-3x2pt-forecast/"
    "export-the-unions-v2/nz_tomo.txt"
)

Z_GRID = np.arange(0.005, 3.005, 0.01)


def _normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.clip(np.asarray(nz, dtype=float), 0.0, None)
    norm = np.trapezoid(nz, z)
    return nz / norm if norm > 0 else nz


def _interp_nz(z_src: np.ndarray, nz_src: np.ndarray, z_dst: np.ndarray) -> np.ndarray:
    out = np.interp(z_dst, z_src, nz_src, left=0.0, right=0.0)
    return _normalize_nz(z_dst, out)


def _shift_scale_nz(z: np.ndarray, nz_template: np.ndarray, target_mean_z: float) -> np.ndarray:
    mean0 = np.trapezoid(z * nz_template, z) / np.trapezoid(nz_template, z)
    scale = target_mean_z / mean0
    nz_new = np.interp(z / scale, z, nz_template, left=0.0, right=0.0)
    return _normalize_nz(z, nz_new)


@dataclass
class SourceSample:
    name: str
    area_deg2: float
    n_eff: np.ndarray
    sigma_e: np.ndarray
    nz: np.ndarray
    sigma_dz: np.ndarray
    sigma_m: np.ndarray
    mean_z: np.ndarray = field(init=False)
    nz_source: str = ""

    def __post_init__(self) -> None:
        self.mean_z = np.array(
            [np.trapezoid(Z_GRID * self.nz[i], Z_GRID) for i in range(len(self.n_eff))]
        )


@dataclass
class LensSample:
    name: str
    area_deg2: float
    n_gal: np.ndarray
    nz: np.ndarray
    bias: np.ndarray
    s_mag: np.ndarray
    sigma_s_mag: np.ndarray
    sigma_dz: np.ndarray
    sigma_width: np.ndarray
    labels: tuple[str, ...]
    n_shared: np.ndarray | None = None
    mean_z: np.ndarray = field(init=False)
    nz_source: str = ""

    def __post_init__(self) -> None:
        self.mean_z = np.array(
            [np.trapezoid(Z_GRID * self.nz[i], Z_GRID) for i in range(len(self.n_gal))]
        )


def select_bins(L: LensSample, labels: tuple[str, ...], name: str | None = None) -> LensSample:
    idx = np.array([L.labels.index(k) for k in labels])
    return LensSample(
        name=name or f"{L.name}_{''.join(labels)}",
        area_deg2=L.area_deg2,
        n_gal=L.n_gal[idx],
        nz=L.nz[idx],
        bias=L.bias[idx],
        s_mag=L.s_mag[idx],
        sigma_s_mag=L.sigma_s_mag[idx],
        sigma_dz=L.sigma_dz[idx],
        sigma_width=L.sigma_width[idx],
        labels=tuple(labels),
        nz_source=L.nz_source,
    )


def join_lenses(lsx: LensSample, ml: LensSample, shared: np.ndarray) -> LensSample:
    cat = lambda f: np.concatenate([getattr(lsx, f), getattr(ml, f)])
    n = len(lsx.labels) + len(ml.labels)
    ns = np.zeros((n, n))
    for i, a in enumerate(ml.labels):
        for j, b in enumerate(lsx.labels):
            ns[j, len(lsx.labels) + i] = ns[len(lsx.labels) + i, j] = shared[
                int(a[1:]) - 1, int(b[1:]) - 1
            ]
    return LensSample(
        name=f"{lsx.name}+{ml.name}",
        area_deg2=lsx.area_deg2,
        n_gal=cat("n_gal"),
        nz=np.vstack([lsx.nz, ml.nz]),
        bias=cat("bias"),
        s_mag=cat("s_mag"),
        sigma_s_mag=cat("sigma_s_mag"),
        sigma_dz=cat("sigma_dz"),
        sigma_width=cat("sigma_width"),
        labels=lsx.labels + ml.labels,
        n_shared=ns,
        nz_source=f"{lsx.nz_source} + {ml.nz_source}",
    )


def load_all_local(*, match_unions_mean_z: bool = True) -> dict:
    """Load all surveys from local epona files + survey_assumptions.json."""
    assump = json.loads(ASSUMP_JSON.read_text())
    sv = assump["surveys"]

    # 1. DES Y6 sources & MagLim++ lenses (exact FITS)
    with fits.open(DES_Y6_FITS) as hdul:
        s_tab = hdul["nz_source"].data
        z_s = np.asarray(s_tab["Z_MID"], dtype=float)
        nz_des_s = np.array([_interp_nz(z_s, s_tab[f"BIN{i}"], Z_GRID) for i in range(1, 5)])

        l_tab = hdul["nz_lens"].data
        z_l = np.asarray(l_tab["Z_MID"], dtype=float)
        nz_des_l = np.array([_interp_nz(z_l, l_tab[f"BIN{i}"], Z_GRID) for i in range(1, 7)])

    def _make_src(key: str, nz: np.ndarray, nz_source: str) -> SourceSample:
        s = sv[key]
        return SourceSample(
            name=key,
            area_deg2=float(s["area_deg2"]),
            n_eff=np.asarray(s["n_eff"], dtype=float),
            sigma_e=np.asarray(s["sigma_e"], dtype=float),
            nz=nz,
            sigma_dz=np.asarray(s["sigma_dz"], dtype=float),
            sigma_m=np.asarray(s["sigma_m"], dtype=float),
            nz_source=nz_source,
        )

    def _make_lens(key: str, nz: np.ndarray, nz_source: str) -> LensSample:
        s = sv[key]
        return LensSample(
            name=key,
            area_deg2=float(s["area_deg2"]),
            n_gal=np.asarray(s["n_gal"], dtype=float),
            nz=nz,
            bias=np.asarray(s["bias"], dtype=float),
            s_mag=np.asarray(s["s_mag"], dtype=float),
            sigma_s_mag=np.asarray(s["sigma_s_mag"], dtype=float),
            sigma_dz=np.asarray(s["sigma_dz"], dtype=float),
            sigma_width=np.asarray(s["sigma_width"], dtype=float),
            labels=tuple(s["labels"]),
            nz_source=nz_source,
        )

    des_src = _make_src("des_sources", nz_des_s, f"exact ({DES_Y6_FITS.name})")
    des_ml = _make_lens("des_maglim", nz_des_l, f"exact ({DES_Y6_FITS.name})")

    # 2. DECADE sources (exact recipe from surveys.py: DES Y6 stretched to DECADE <z>)
    target_dec_z = np.array([0.3332, 0.5013, 0.7064, 0.9056])
    nz_dec = np.array([_shift_scale_nz(Z_GRID, nz_des_s[i], target_dec_z[i]) for i in range(4)])
    dec_ngc = _make_src("decade_ngc", nz_dec.copy(), "exact recipe (DES Y6 stretched to DECADE <z>)")
    dec_sgc = _make_src("decade_sgc", nz_dec.copy(), "exact recipe (DES Y6 stretched to DECADE <z>)")

    # 3. DECADE MagLim (exact recipe from surveys.py: DES Y6 MagLim convolved with 0.02(1+z))
    nz_dec_ml = []
    for row in nz_des_l:
        d = (Z_GRID[:, None] - Z_GRID[None, :]) / (0.02 * (1.0 + Z_GRID[None, :]))
        k = np.exp(-0.5 * d**2)
        nz_dec_ml.append(_normalize_nz(Z_GRID, (k / k.sum(axis=0)) @ row))
    dec_ml = _make_lens(
        "decade_maglim",
        np.array(nz_dec_ml),
        "exact recipe (DES Y6 MagLim convolved with 0.02(1+z))",
    )

    # 4. LSx v0.92 (exact match from pando nz_full.txt)
    raw_lsx = np.loadtxt(LSX_NZ_TXT)
    nz_lsx = np.array([_interp_nz(raw_lsx[:, 0], raw_lsx[:, i], Z_GRID) for i in range(1, 6)])
    lsx = _make_lens("lsx", nz_lsx, f"exact ({LSX_NZ_TXT.name})")
    lsx_s = _make_lens("lsx_south", nz_lsx.copy(), f"exact ({LSX_NZ_TXT.name})")

    # 5. UNIONS MagLim (exact match from results/unions_maglim_nz.npz)
    um = np.load(UNIONS_MAGLIM_NPZ)
    nz_uml = np.array([_interp_nz(um["z"], row, Z_GRID) for row in um["nz_total"]])
    unions_ml = _make_lens("unions_maglim", nz_uml, f"exact ({UNIONS_MAGLIM_NPZ.name})")

    # 6. UNIONS v2 sources: local export has slightly older SOM-EGS v2 (<z> differs by 0.006-0.009)
    raw_u = np.loadtxt(UNIONS_NZ_TXT)
    nz_u_raw = np.array([_interp_nz(raw_u[:, 0], raw_u[:, i], Z_GRID) for i in range(1, 5)])
    if match_unions_mean_z:
        target_u_z = np.asarray(sv["unions"]["mean_z"], dtype=float)
        nz_u = np.array([_shift_scale_nz(Z_GRID, nz_u_raw[i], target_u_z[i]) for i in range(4)])
        u_src_note = (
            f"adjusted ({UNIONS_NZ_TXT.name} stretched to match survey_assumptions.json <z>; "
            "raw export <z> differs by 0.006-0.009)"
        )
    else:
        nz_u = nz_u_raw
        u_src_note = f"raw local export ({UNIONS_NZ_TXT.name})"
    unions = _make_src("unions", nz_u, u_src_note)

    return {
        "assumptions": assump,
        "overlaps": assump["overlaps"],
        "shared": {
            k: np.asarray(v, dtype=float)
            for k, v in assump["shared_galaxies_arcmin2"].items()
        },
        "unions": unions,
        "des_sources": des_src,
        "des_maglim": des_ml,
        "decade_ngc": dec_ngc,
        "decade_sgc": dec_sgc,
        "lsx": lsx,
        "lsx_south": lsx_s,
        "decade_maglim": dec_ml,
        "unions_maglim": unions_ml,
    }


if __name__ == "__main__":
    data = load_all_local()
    sv = data["assumptions"]["surveys"]
    for k in [
        "unions",
        "des_sources",
        "decade_ngc",
        "decade_sgc",
        "lsx",
        "lsx_south",
        "des_maglim",
        "unions_maglim",
        "decade_maglim",
    ]:
        obj = data[k]
        ref = np.asarray(sv[k]["mean_z"])
        max_diff = float(np.max(np.abs(obj.mean_z - ref)))
        print(f"{k:14s}: max|<z>-ref|={max_diff:.5f}  [{obj.nz_source}]")
